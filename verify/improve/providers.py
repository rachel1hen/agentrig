"""Provider chain for the improve loop: who judges, who rewrites, who decides.

One OpenAI-compatible chat interface across three runtimes (NVIDIA NIM, a local
llama.cpp server, a local Ollama server). The interesting part is *selection*:
the judge is not the first provider that answers, it is the first provider that
answers the recipe's canary correctly. Every AgentRig manifest already carries a
canary question whose expected answer is false for the real subject, which makes
it a health probe as well as a rubber-stamp probe.

Transport is curl for the same reasons verify/judge_vision.py documents: Node's
http hangs on the NVIDIA host, and a base64 render plus prompt overruns the
Windows command line. Bodies still go to a file.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import sys
import threading
import concurrent.futures
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import judge_vision  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
PROVIDERS_YML = Path(__file__).resolve().parent / "providers.yml"


def _handoff_mod():
    try:
        import cloud_local_handoff as _h  # type: ignore
        return _h
    except ImportError:
        from verify.improve import cloud_local_handoff as _h  # type: ignore
        return _h

# Substrings that mark a model as vision-capable.
VISION_PATTERNS = (
    "vl", "vision", "omni", "kimi", "bolt", "moondream",
    "neva", "pixtral", "paligemma", "vila", "cosmos-reason",
)

# Models the owner works with, as substrings of their ids rather than exact
# slugs. The tier's list is not the list of what it provisions, and a wrong
# exact id is a wasted round, so preference is expressed as ordered patterns
# that match whatever this account can actually reach.
TEXT_PATTERNS = ("deepseek", "qwen", "step", "glm", "minimax", "kimi", "llama", "mistral", "nemotron")
_PARAM_SIZE_RE = re.compile(r"(?:^|[-_/:])(\d+(?:\.\d+)?)([tb])(?:$|[-_/:a-z])", re.I)

def _model_param_billions(slug: str) -> float:
    """Estimate total parameter count in billions from a model slug (0.0 if unknown)."""
    best = 0.0
    for m in _PARAM_SIZE_RE.finditer(str(slug or "")):
        val = float(m.group(1))
        if m.group(2).lower() == "t":
            val *= 1000.0
        # Ignore active-expert MoE suffix when total count was already larger (e.g. a3b in 30b-a3b)
        start = m.start()
        if start > 0 and str(slug)[start - 1 : start + 2].lower().startswith("-a"):
            continue
        best = max(best, val)
    if best == 0.0:
        low = str(slug or "").lower()
        if any(tok in low for tok in ("deepseek-v3", "deepseek-r1", "mistral-large", "kimi-k", "step-5", "glm-5", "nemotron-ultra")):
            return 200.0
        if re.search(r"(?:^|[-_/:])(?:xs|nano|tiny|micro)(?:$|[-_/:0-9.])", low):
            return 4.0
        if re.search(r"(?:^|[-_/:])mini(?:$|[-_/:0-9.])", low):
            return 8.0
        if re.search(r"(?:^|[-_/:])(?:small|lite)(?:$|[-_/:0-9.])", low):
            return 12.0
    if best < 65.0 and "maverick" in str(slug or "").lower():
        return 400.0
    return best


def _is_small_text_model(slug: str, is_local: bool = False) -> bool:
    """Return True for small/fast/local models (<65B) that must never waste tokens on <think> monologues."""
    low = str(slug or "").lower()
    pb = _model_param_billions(slug)
    if pb >= 65.0:
        return False
    if 0.0 < pb < 65.0:
        return True
    if re.search(r"(?:^|[-_/:])(?:mini|small|xs|nano|tiny|lite|flash|lightning|bolt)(?:$|[-_/:0-9.])", low):
        return True
    return bool(is_local)


def _strip_thinking_prose(text: str) -> str:
    """Strip <think>...</think> / <thought> blocks and unclosed thinking headers."""
    raw = (text or "").strip()
    if not raw:
        return ""
    cleaned = judge_vision._strip_think_tags(raw)
    if not cleaned:
        return ""
    cleaned = re.sub(r"\[MODEL_REASONING_DRAFT\].*?\[/MODEL_REASONING_DRAFT\]", " ", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"\[PARTIAL_OUTPUT\]", " ", cleaned, flags=re.I)
    return cleaned.strip()


def _extract_strict_json(text: str) -> str | None:
    """Extract ONE valid raw JSON object (`dict`) with zero thinking tags or surrounding prose."""
    cleaned = _strip_thinking_prose(text)
    if not cleaned:
        return None
    cand = _strip_json_fences(cleaned)
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            return cand
    except Exception:
        pass
    i = cand.find("{")
    if i >= 0:
        dec = json.JSONDecoder()
        try:
            obj, end = dec.raw_decode(cand[i:])
            if isinstance(obj, dict):
                return cand[i : i + end].strip()
        except Exception:
            pass
    return None

# Names that are provably not generative text: calibration probes, embedders,
# rerankers, reward models, OCR/parsers, safety/guard classifiers, audio/diffusion/3d.
NOT_TEXT = ("calibration", "ising", "embed", "rerank", "nvclip", "vila", "guard",
            "safety", "cosmos", "parakeet", "canary", "riva", "reward", "parse",
            "ocr", "retriever", "shield", "neva", "pixtral", "paligemma",
            "diffusion", "flux", "image", "tts", "asr", "3d", "trellis",
            "translate", "starcoder", "detector", "synthetic-video", "pplx-decider", "-decider", "nv-", "NV-")


class ProviderError(Exception):
    def __init__(self, message: str, *, partial_text: str = "") -> None:
        super().__init__(message)
        self.partial_text = str(partial_text or "")


@dataclass
class Provider:
    id: str
    kind: str
    base_url: str
    model: str
    api_key_env: str | None = None
    extra_body: dict | None = None
    note: str = ""
    setup: str = ""
    config: dict = field(default_factory=dict)

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    def api_key(self) -> str:
        """NVIDIA keys come from the environment (CI secret) or a local .env.

        Local servers need no key, but llama-server and Ollama both require
        *something* in the Authorization header when the client always sends one.
        """
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if key:
                return key.strip()
            return judge_vision.load_api_key()
        return "local"


def expand_env(value: str) -> str:
    """Expand ${VAR:-default} so Ollama's rung can be repointed without a rewrite."""
    return re.sub(
        r"\$\{(\w+)(?::-([^}]*))?\}",
        lambda m: os.environ.get(m.group(1)) or m.group(2) or "",
        value,
    )


def _load_yml(path: Path) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_providers(path: Path | None = None) -> dict:
    """Return {"judge": [Provider], "text": {...}, "decider": {...}}."""
    path = path or PROVIDERS_YML
    if not path.exists():
        return {"judge": [], "text": {}, "decider": {}}
    raw = _load_yml(path)
    judges = [
        Provider(
            id=p.get("id", f"judge-{i}"),
            kind=p.get("kind", "openai"),
            base_url=expand_env(p.get("base_url", "")),
            model=p.get("model", ""),
            api_key_env=p.get("api_key_env"),
            extra_body=p.get("extra_body"),
            note=p.get("note", ""),
            setup=p.get("setup", ""),
            config=p,
        )
        for i, p in enumerate(raw.get("judge") or [])
    ]
    return {"judge": judges, "text": raw.get("text") or {}, "decider": raw.get("decider") or {}}


# ------------------------------------------------------------------ model lists


def _curl_json_get(url: str, api_key: str, timeout: int = 30) -> dict:
    judge_vision.acquire_rate_limit(url)
    auth_args, auth_stdin = judge_vision.curl_auth(api_key)
    cmd = ["curl", "-sS", "--max-time", str(timeout), url, *auth_args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, input=auth_stdin)
    except OSError as e:
        raise ProviderError(f"could not run curl: {e}") from e
    if proc.returncode != 0:
        raise ProviderError(f"curl exited {proc.returncode}: {proc.stderr.strip()[:160]}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise ProviderError(f"non-JSON from {url}: {proc.stdout[:160]}") from e


def nvidia_models(provider: Provider) -> list[str]:
    """The models this key can actually call, sorted alphabetically.

    Listing is not provisioning — the owner's tier lists several vision models
    that return 404 on call — so this is only a candidate list, and every
    candidate is still health-probed before use.
    """
    url = provider.base_url.rstrip("/") + "/models"
    try:
        data = _curl_json_get(url, provider.api_key())
    except (judge_vision.JudgeError, ProviderError) as e:
        raise ProviderError(f"could not list models at {url}: {e}") from e
    return sorted(m.get("id", "") for m in data.get("data", []) if m.get("id"))


def ollama_models(provider: Provider) -> list[str]:
    url = provider.base_url.rsplit("/v1", 1)[0] + "/api/tags"
    data = _curl_json_get(url, "local")
    return sorted(m.get("name", "") for m in data.get("models", []) if m.get("name"))


def _vision_candidates(provider: Provider) -> list[str]:
    """Discover vision-capable models from an OpenAI `/v1/models` endpoint."""
    if provider.model != "auto_nvidia":
        return [provider.model]
    prefer = [str(m) for m in (provider.config.get("prefer") or [])]
    patterns = [str(p).lower() for p in (provider.config.get("patterns") or VISION_PATTERNS)]
    exclude = [str(p).lower() for p in (provider.config.get("exclude") or
               ("embed", "nvclip", "guard", "safety", "parakeet", "canary", "riva",
                "reward", "tts", "asr", "diffusion", "flux", "image"))]
    available = nvidia_models(provider)
    matches = [
        m for m in available
        if any(p in m.lower() for p in patterns)
        and not any(bad in m.lower() for bad in exclude)
    ]
    exact = [m for m in prefer if m in available]
    rest = [m for m in matches if m not in exact]
    rest.sort(key=lambda m: (0 if _model_param_billions(m) >= 65 else (1 if _model_param_billions(m) >= 20 else 2), -_model_param_billions(m), m))
    return exact + rest


def resolve_judge_model(provider: Provider) -> str:
    """Resolve `auto` (Ollama) or `auto_nvidia` to a concrete vision model id."""
    if provider.model == "auto_nvidia":
        cands = _vision_candidates(provider)
        if cands:
            return cands[0]
        raise ProviderError("NVIDIA /v1/models returned no vision candidates")
    if provider.model != "auto":
        return provider.model
    names = ollama_models(provider)
    for pattern in VISION_PATTERNS:
        for name in names:
            if pattern in name.lower():
                return name
    if names:
        return names[0]
    raise ProviderError("Ollama is serving no models; `ollama pull qwen2.5vl:3b`")


# ------------------------------------------------------------------ judge chain


def probe(provider: Provider, image: Path, question: str, want,
          timeout: int = judge_vision.TIMEOUT_S,
          *,
          retries: int = 0) -> dict:
    """Ask one question of one provider. Never raises."""
    try:
        model = resolve_judge_model(provider)
    except ProviderError as e:
        return {"id": provider.id, "ok": False, "skipped": True, "error": str(e)}
    try:
        got = judge_vision.ask_image(
            image, question, provider.api_key(), model=model, want=want,
            timeout=timeout, endpoint=provider.endpoint, extra_body=provider.extra_body,
            retries=retries,
        )
        ok, note = judge_vision.answer_matches(got, want)
        return {"id": provider.id, "ok": ok, "model": model, "got": got[:120], "note": note}
    except judge_vision.JudgeError as e:
        return {"id": provider.id, "ok": False, "model": model, "error": str(e)[:200]}
    except Exception as e:  # noqa: BLE001 — a probe must never kill the run
        return {"id": provider.id, "ok": False, "model": model, "error": f"{type(e).__name__}: {e}"[:200]}


def choose_judge(manifest: dict, image: Path, providers: list[Provider] | None = None,
                 timeout: int = judge_vision.TIMEOUT_S,
                 providers_path: Path | None = None,
                 exclude_models: set[str] | None = None) -> tuple[Provider | None, list[dict]]:
    """First provider that answers the manifest canary correctly wins the run.

    Returns (provider_or_None, probe_records). A None provider means no one passed:
    the caller records INCONCLUSIVE rather than trusting an unverified judge.
    """
    if providers is None:
        providers = load_providers(providers_path)["judge"]
    canary = manifest.get("judge_canary")
    probes: list[dict] = []
    excluded = {m.lower() for m in (exclude_models or ())}

    def expand_provider(p: Provider) -> list[Provider]:
        if p.model != "auto_nvidia":
            return [p]
        max_try = int(p.config.get("max_probe") or 4)
        try:
            cands = _vision_candidates(p)[:max_try]
        except ProviderError as e:
            probes.append({"id": p.id, "ok": False, "skipped": True, "error": str(e)[:200]})
            return []
        return [
            Provider(
                id=f"{p.id}:{m.split('/')[-1]}",
                kind=p.kind,
                base_url=p.base_url,
                model=m,
                api_key_env=p.api_key_env,
                extra_body=p.extra_body if "nemotron" in m.lower() else {},
                note=p.note,
                setup=p.setup,
                config=p.config,
            )
            for m in cands
        ]

    candidates = [sub for p in providers for sub in expand_provider(p)]
    seen_probe_keys: set[tuple[str, str]] = set()
    question = "Is this a flat rectangular mechanical plate with circular holes?"
    want = "no"
    if canary:
        question = canary["q"]
        want = canary.get("want", "no")
    for p in candidates:
        if p.model.lower() in excluded:
            continue
        pkey = (p.base_url.rstrip("/"), p.model)
        if pkey in seen_probe_keys:
            continue
        seen_probe_keys.add(pkey)
        if _is_judge_in_cooldown(pkey):
            with _HEALTH_LOCK:
                is_perm = pkey in _JUDGE_PERMANENT_BAD
            probes.append({
                "id": p.id, "ok": False, "skipped": True,
                "model": p.model,
                "error": "cached permanent 404/unprovisioned" if is_perm else "cached remote cooldown",
            })
            continue
        probe_to = min(int(timeout), 25) if judge_vision.is_remote_endpoint(p.base_url) else timeout
        rec = probe(p, image, question, want, probe_to, retries=0)
        if canary:
            rec["canary"] = True
        else:
            rec["note"] = "manifest declares no canary; default probe used"
        probes.append(rec)
        if rec["ok"]:
            return p, probes
        if rec.get("error"):
            _mark_judge_bad(pkey, str(rec["error"]))
    return None, probes


def choose_secondary_judge(manifest: dict, image: Path, primary: Provider,
                           providers: list[Provider] | None = None,
                           timeout: int = judge_vision.TIMEOUT_S,
                           providers_path: Path | None = None) -> tuple[Provider | None, list[dict]]:
    """Find a distinct canary-verified 2nd VLM for tie-breaking and dispute checks."""
    try:
        primary_model = resolve_judge_model(primary)
    except ProviderError:
        primary_model = primary.model
    return choose_judge(
        manifest, image, providers=providers, timeout=timeout,
        providers_path=providers_path, exclude_models={primary_model},
    )


def judge_with(provider: Provider, manifest: dict, renders: list[Path],
               timeout: int = judge_vision.TIMEOUT_S) -> dict:
    """Run a manifest's full question set through one selected provider."""
    model = resolve_judge_model(provider)
    try:
        res = judge_vision.judge_manifest(
            manifest, renders, provider.api_key(),
            model=model, endpoint=provider.endpoint,
            extra_body=provider.extra_body, timeout=timeout,
        )
    except Exception as exc:
        _mark_judge_bad((provider.base_url.rstrip("/"), model), str(exc))
        raise
    canary_note = str(((res.get("canary") or {}).get("note") or ""))
    if res.get("status") == "INCONCLUSIVE" and "judge unreachable:" in canary_note.lower():
        _mark_judge_bad((provider.base_url.rstrip("/"), model), canary_note)
    return res


def diagnose_with(provider: Provider, failed_checks: list[dict], renders: list[Path],
                  timeout: int = judge_vision.TIMEOUT_S) -> dict:
    """Return best-effort visual explanations for failed scaffold checkpoints.

    Diagnostic output is advisory and must never turn a failed build into a pass or
    make an otherwise successful review fail.
    """
    try:
        return judge_vision.diagnose_failed_checkpoints(
            failed_checks, renders, provider.api_key(),
            model=resolve_judge_model(provider), endpoint=provider.endpoint,
            extra_body=provider.extra_body, timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "UNAVAILABLE",
            "diagnostics": [],
            "reason": f"{type(exc).__name__}: {str(exc)[:160]}",
        }


def critique_with(provider: Provider, manifest: dict, renders: list[Path],
                  timeout: int = judge_vision.TIMEOUT_S,
                  part_names: list[str] | None = None) -> dict:
    """Run one open-ended multi-view visual defect + per-part critique through `provider`."""
    try:
        return judge_vision.critique_visual_defects(
            manifest, renders, provider.api_key(),
            model=resolve_judge_model(provider), endpoint=provider.endpoint,
            extra_body=provider.extra_body, timeout=timeout,
            part_names=part_names,
        )
    except Exception:  # noqa: BLE001
        return {"defects": [], "aesthetic_score": None, "craftsmanship_score": None,
                "part_scores": {}, "summary": "", "image": None}


def compare_reference_with(
    provider: Provider,
    ref_img: Path,
    render_imgs: list[Path],
    subject_name: str,
    *,
    brief: str = "",
    out_sheet: Path | None = None,
    timeout: int = judge_vision.TIMEOUT_S,
) -> dict:
    """Compare generated 3D renders side-by-side against `ref_img` via `provider`."""
    try:
        return judge_vision.compare_render_to_reference(
            ref_img,
            render_imgs,
            subject_name,
            provider.api_key(),
            model=resolve_judge_model(provider),
            endpoint=provider.endpoint,
            extra_body=provider.extra_body,
            timeout=timeout,
            brief=brief,
            out_sheet=out_sheet,
        )
    except Exception:  # noqa: BLE001
        return {
            "reference_match_score": None,
            "silhouette_match": None,
            "color_match": None,
            "head_match": None,
            "same_subject_and_style": None,
            "mismatches": [],
            "summary": "",
            "sheet": None,
        }


def vision_complete_with_images(
    provider: Provider,
    system_prompt: str,
    user_prompt: str,
    images: list[Path],
    *,
    max_tokens: int = 8192,
    timeout: int = 120,
    response_format: dict | None = None,
) -> str:
    """Send rendered 3D turnaround image(s) + critic/blueprint prompt to a multimodal Vision Model."""
    import base64

    model_id = resolve_judge_model(provider)
    endpoint = provider.endpoint
    local_ep = not judge_vision.is_remote_endpoint(endpoint)
    eff_timeout = max(timeout, 300) if local_ep else timeout
    eff_tokens = min(max_tokens, 4096) if local_ep else max_tokens

    content_parts: list[dict[str, Any]] = []
    img_blocks: list[dict[str, Any]] = []
    for p in images[:3]:
        if not Path(p).is_file():
            continue
        img_bytes = judge_vision._image_bytes_for_endpoint(
            Path(p),
            endpoint,
            max_dim=(judge_vision.LOCAL_VLM_MAX_DIM if local_ep else 1024),
        )
        b64 = base64.b64encode(img_bytes).decode("ascii")
        img_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    if local_ep:
        content_parts.extend(img_blocks)
        content_parts.append({"type": "text", "text": user_prompt})
    else:
        content_parts.append({"type": "text", "text": user_prompt})
        content_parts.extend(img_blocks)

    extra = dict(provider.extra_body or {})
    if "chat_template_kwargs" in extra and "nemotron" not in model_id.lower() and not local_ep:
        extra.pop("chat_template_kwargs", None)
    payload: dict[str, Any] = dict(
        extra,
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_parts},
        ],
        temperature=0.1,
        max_tokens=eff_tokens,
    )
    if response_format is not None:
        payload["response_format"] = response_format
    if local_ep:
        payload.setdefault("cache_prompt", True)

    api_key = provider.api_key()
    judge_vision.acquire_rate_limit(endpoint)
    resp: dict[str, Any] = {}
    for attempt in range(2):
        try:
            resp = judge_vision._curl_json(payload, api_key, eff_timeout, endpoint)
        except Exception as e:
            low_e = str(e).lower()
            if "response_format" in payload and any(k in low_e for k in ("response_format", "json_object", "unsupported", "unknown field")):
                payload.pop("response_format", None)
                continue
            if _is_capacity(str(e)) and attempt == 0:
                time.sleep(10)
                continue
            raise ProviderError(str(e)) from e
        if isinstance(resp, dict) and (resp.get("error") or resp.get("detail")):
            err_s = json.dumps(resp.get("error") or resp.get("detail"))[:220]
            if "response_format" in payload and any(k in err_s.lower() for k in ("response_format", "json_object", "unsupported")):
                payload.pop("response_format", None)
                continue
            raise ProviderError(err_s)
        break
    try:
        msg = resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise ProviderError(f"unexpected vision response shape: {str(resp)[:240]}") from e
    content = judge_vision._strip_think_tags(msg.get("content") or "")
    if not content:
        content = judge_vision._strip_think_tags(msg.get("reasoning_content") or "")
    if not content:
        raise ProviderError("empty content from vision_complete_with_images")
    return content


# --------------------------------------------------------------------- text side


@dataclass
class TextModel:
    provider: Provider
    model: str

    def complete(self, messages: list[dict], *, temperature: float = 0.25,
                 max_tokens: int = 4096, timeout: int = 120,
                 retries: int = 2, response_format: dict | None = None,
                 stream: bool = True, thinking: bool | None = None) -> str:
        """One chat completion through curl, body to a file.

        Every transport failure becomes a ProviderError, including the ones this
        judge client raises: the tier lists models it does not provision and
        answers a 404 body that is not JSON at all, and an unreachable *text*
        model must cost one rotation rather than kill the run.

        A 503 "queue max_wait_ms limit reached" is the tier being full, not the
        model being wrong, so it is retried in-process before rotation spends a
        different model on the same prompt.
        """
        extra = dict(self.provider.extra_body or {})
        # Only forward inherited `chat_template_kwargs` from a judge hub to Nemotron models,
        # while still allowing explicit `thinking=False` / small-model / JSON thinking suppression below.
        if (
            "chat_template_kwargs" in extra
            and not self.provider.id.endswith("_hub")
            and "nemotron" not in self.model.lower()
        ):
            extra.pop("chat_template_kwargs", None)
        local_ep = not judge_vision.is_remote_endpoint(self.provider.base_url)
        wants_json = isinstance(response_format, dict) and str(response_format.get("type") or "") == "json_object"
        disable_thinking = (
            thinking is False
            or (thinking is None and (_is_small_text_model(self.model, local_ep) or wants_json))
        )
        # Give CPU-only local GGUF models ample generation time (10 min) & room for full JSON blueprints.
        eff_timeout = max(timeout, 600) if local_ep else timeout
        eff_max_tokens = min(max_tokens, 8192) if local_ep else max_tokens
        eff_messages = messages
        if local_ep:
            eff_messages = _handoff_mod().apply_local_worker_instructions(
                list(messages or []), wants_json=wants_json,
            )
        payload = extra
        payload.update(model=self.model, messages=eff_messages,
                       temperature=temperature, max_tokens=eff_max_tokens)
        if disable_thinking:
            ctk = dict(payload.get("chat_template_kwargs") or {}) if isinstance(payload.get("chat_template_kwargs"), dict) else {}
            ctk.setdefault("enable_thinking", False)
            ctk.setdefault("thinking", False)
            payload["chat_template_kwargs"] = ctk
        if response_format:
            payload["response_format"] = response_format
        if stream:
            payload["stream"] = True
        if local_ep:
            payload.setdefault("cache_prompt", True)
        resp: dict | None = None
        ctk_stripped = False
        for attempt in range(retries + 2):
            try:
                resp = self._post(payload, eff_timeout)
                if isinstance(resp, dict) and (
                    resp.get("error")
                    or resp.get("detail")
                    or (resp.get("code") is not None and not str(resp.get("code")).startswith("2"))
                    or (resp.get("status") is not None and not str(resp.get("status")).startswith("2"))
                ):
                    msg_err = json.dumps(
                        resp.get("error") or resp.get("detail") or resp.get("message") or resp
                    )[:300]
                    raise ProviderError(msg_err)
                if not local_ep:
                    with _HEALTH_LOCK:
                        global _CLOUD_TIMEOUTS
                        _CLOUD_TIMEOUTS = 0
                break
            except ProviderError as e:
                low_e = str(e).lower()
                if not local_ep and ("timed out" in low_e or "curl exited 28" in low_e):
                    with _HEALTH_LOCK:
                        _CLOUD_TIMEOUTS += 1
                if (
                    not ctk_stripped
                    and "chat_template_kwargs" in payload
                    and any(k in low_e for k in ("chat_template_kwargs", "enable_thinking", "thinking"))
                    and any(k in low_e for k in ("extra_forbidden", "unknown field", "not supported", "unsupported", "invalid", "400", "422"))
                ):
                    payload.pop("chat_template_kwargs", None)
                    ctk_stripped = True
                    continue
                if (
                    attempt < retries
                    and "response_format" in payload
                    and any(k in low_e for k in ("response_format", "json_object", "extra_forbidden", "unknown field", "not supported", "unsupported"))
                ):
                    payload.pop("response_format", None)
                    self.last_format_downgraded = True
                    print(
                        f"[providers] WARNING: {self.model} rejected response_format=json_object; "
                        "retrying in plain text mode (output format downgraded).",
                        flush=True,
                    )
                    continue
                if (
                    attempt < retries
                    and payload.get("stream")
                    and any(k in low_e for k in ("stream", "sse", "event-stream"))
                ):
                    payload.pop("stream", None)
                    continue
                bad_tokens = (
                    ("not found", "404", "invalid extraction", "not a chat model")
                    if local_ep
                    else ("timed out", "curl exited 28", "not found", "404",
                          "invalid extraction", "not a chat model")
                )
                if any(k in low_e for k in bad_tokens):
                    with _HEALTH_LOCK:
                        _HEALTH[(self.provider.base_url.rstrip("/"), self.model)] = "bad"
                if not _is_capacity(str(e)):
                    raise
                if attempt < retries:
                    time.sleep(20 * (attempt + 1))
                    continue
                raise
        try:
            msg = resp["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response shape: {str(resp)[:300]}") from e
        # Strip <think>...</think> blocks always; in JSON mode emit ONLY strict valid JSON (no prose/thinking garbage).
        raw_content = (msg.get("content") or "").strip()
        content = _strip_thinking_prose(raw_content)
        if wants_json:
            strict = _extract_strict_json(content) if content else None
            if strict:
                return strict
            if content and "{" in content:
                return content[content.find("{") :].strip()
            rc = (msg.get("reasoning_content") or "").strip()
            rc_strict = _extract_strict_json(rc) if rc else None
            if rc_strict:
                return rc_strict
            rc_partial = rc[rc.find("{") :].strip() if "{" in rc else ""
            raise ProviderError(
                "empty content (model spent token budget in reasoning_content without emitting valid JSON)",
                partial_text=rc_partial,
            )
        if not content:
            rc = _strip_thinking_prose(msg.get("reasoning_content") or "")
            if rc:
                content = rc
        if not content:
            raise ProviderError("empty content (model still reasoning?)")
        return content

    def _post(self, payload: dict, timeout: int) -> dict:
        try:
            if payload.get("stream") and judge_vision._curl_json is getattr(judge_vision, "_REAL_CURL_JSON", judge_vision._curl_json):
                local_ep = not judge_vision.is_remote_endpoint(self.provider.base_url)
                idle_to = 180 if local_ep else min(max(timeout, 60), 120)
                max_to = max(timeout, 600) if local_ep else max(timeout, 300)
                resp = judge_vision._curl_stream_chat(
                    payload, self.provider.api_key(),
                    idle_timeout=idle_to, max_time=max_to,
                    endpoint=self.provider.endpoint,
                )
            else:
                resp = judge_vision._curl_json(payload, self.provider.api_key(), timeout,
                                               self.provider.endpoint)
        except judge_vision.JudgeError as e:
            raise ProviderError(
                f"{self.model} unreachable: {e}",
                partial_text=str(getattr(e, "partial_content", "") or ""),
            ) from e
        except json.JSONDecodeError as e:
            raise ProviderError(f"{self.model} returned non-JSON: {e}") from e
        if isinstance(resp, dict) and (resp.get("error") or resp.get("detail")):
            raise ProviderError(json.dumps(resp.get("error") or resp.get("detail"))[:300])
        # A non-2xx status arrives as a JSON body with `code` and no `choices`;
        # surfacing it here is what lets the retry above tell capacity apart
        # from a wrong model.
        code = resp.get("code") if isinstance(resp, dict) else None
        if code is not None and not str(code).startswith("2"):
            raise ProviderError(f"{self.model} returned {code}: "
                                f"{str(resp.get('message') or resp.get('error'))[:200]}")
        return resp

    def health(self, *, timeout: int | None = None) -> str:
        """One tiny call, three answers: "ok", "bad" (not provisioned), "unknown". Records latency."""
        try:
            _is_local = not judge_vision.is_remote_endpoint(self.provider.base_url)
            _to = int(timeout) if timeout is not None else (180 if _is_local else 45)
            t0 = time.monotonic()
            self.complete([{"role": "user", "content": "reply with the word: ok"}],
                          max_tokens=16, timeout=_to, retries=0, stream=False)
            dt = time.monotonic() - t0
            with _HEALTH_LOCK:
                _HEALTH_LATENCY[(self.provider.base_url.rstrip("/"), self.model)] = round(dt, 3)
            return "ok"
        except ProviderError as e:
            message = str(e)
            if _is_capacity(message):
                return "unknown"
            if "404" in message or "not found" in message.lower():
                return "bad"
            # A non-JSON body or an empty reply is the tier refusing this model,
            # which is as bad as a 404 for our purposes.
            return "bad"
        except Exception as e:  # noqa: BLE001 — a probe must never kill the run
            return "unknown" if _is_capacity(str(e)) else "bad"


def _looks_vision(model: str) -> bool:
    """VLM candidates are useless for a text rewrite; exclude them from discovery."""
    return any(p in model.lower() for p in VISION_PATTERNS)


def _is_capacity(message: str) -> bool:
    """True when the tier said "full" rather than "no such model"."""
    return judge_vision._is_capacity(message)


_HEALTH: dict[tuple[str, str], str] = {}


def is_model_healthy(model: Any) -> bool:
    """Return False when `model` has already been marked `bad` (404 / curl-28 timeout) in `_HEALTH`."""
    prov = getattr(model, "provider", None)
    if prov is None:
        return True
    key = (prov.base_url.rstrip("/"), str(getattr(model, "model", "") or ""))
    with _HEALTH_LOCK:
        return _HEALTH.get(key) != "bad"
_HEALTH_LOCK = threading.Lock()
_ACTIVE_TEXT_MODELS: list[Any] = []
_CLOUD_TIMEOUTS: int = 0
_CLOUD_TIMEOUT_THRESHOLD: int = 2
_HEALTH_LATENCY: dict[tuple[str, str], float] = {}
_QUICK_MODEL_CACHE: dict[str, tuple[str, float]] = {}
_JUDGE_BAD_UNTIL: dict[tuple[str, str], float] = {}
_JUDGE_PERMANENT_BAD: set[tuple[str, str]] = set()
JUDGE_COOLDOWN_S: float = 300.0


def _is_permanent_judge_error(reason: str) -> bool:
    low = reason.lower()
    return any(tok in low for tok in (
        "404", "not found", "does not exist", "not a chat model",
        "unsupported model", "no such model", "not provisioned",
        "invalid extraction",
    ))


def reset_judge_health() -> None:
    """Clear cached remote vision-judge cooldown and permanent-404 state."""
    with _HEALTH_LOCK:
        _JUDGE_BAD_UNTIL.clear()
        _JUDGE_PERMANENT_BAD.clear()


def _is_judge_in_cooldown(key: tuple[str, str]) -> bool:
    if not judge_vision.is_remote_endpoint(key[0]):
        return False
    now = time.monotonic()
    with _HEALTH_LOCK:
        if key in _JUDGE_PERMANENT_BAD:
            return True
        until = _JUDGE_BAD_UNTIL.get(key)
        if until is None:
            return False
        if now >= until:
            _JUDGE_BAD_UNTIL.pop(key, None)
            return False
        return True


def _mark_judge_bad(key: tuple[str, str], reason: str = "") -> None:
    if not judge_vision.is_remote_endpoint(key[0]):
        return
    low = reason.lower()
    if _is_permanent_judge_error(low):
        with _HEALTH_LOCK:
            _JUDGE_PERMANENT_BAD.add(key)
            _JUDGE_BAD_UNTIL.pop(key, None)
        return
    if not low or any(tok in low for tok in (
        "429", "500", "502", "503", "timed out", "curl exited",
        "capacity", "busy", "unreachable", "overload",
        "empty content", "temporarily", "unavailable", "screening",
        "rate limit", "service",
    )):
        with _HEALTH_LOCK:
            _JUDGE_BAD_UNTIL[key] = time.monotonic() + JUDGE_COOLDOWN_S

# Verified live fast free NVIDIA NIM models used for quick-cloud smoke test right before local CPU fallback.
QUICK_CLOUD_MODELS: tuple[str, ...] = (
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3.5-bolt-e4b",
    "google/gemma-3-12b-it",
    "minimaxai/minimax-m3.1-flash",
    "google/gemma-3-4b-it",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
)


def _candidates(hub: Provider, cfg: dict) -> list[str]:
    """Ordered model ids for a text role, or a fallback list.

    Preference is expressed as *patterns* rather than exact slugs, because the
    tier's `/v1/models` list is not the list of what it provisions: a wrong
    exact id is a wasted round, while a pattern matches whatever this account
    can actually reach. Names in NOT_TEXT are dropped outright — a calibration
    probe has already answered a rewrite prompt with four lines of prose.
    """
    prefer = [str(m) for m in (cfg.get("prefer") or [])]
    patterns = [str(p).lower() for p in (cfg.get("patterns") or TEXT_PATTERNS)]
    exclude = [str(p).lower() for p in (cfg.get("exclude") or NOT_TEXT)]

    def wanted(model: str) -> bool:
        low = model.lower()
        return not any(bad in low for bad in exclude) and not _looks_vision(low)

    def allowed_prefer(model: str) -> bool:
        low = model.lower()
        return not any(bad in low for bad in exclude)

    available: list[str] = []
    if cfg.get("discover", True):
        try:
            available = nvidia_models(hub)
        except ProviderError:
            available = []
    is_local = not judge_vision.is_remote_endpoint(hub.base_url)
    if not available:
        # Discovery is down or the provider is not NVIDIA; fall back to the
        # declared preference, which the health probe will then sort.
        fb = [m for m in prefer if allowed_prefer(m)] or prefer
        if fb:
            return fb
        if is_local:
            return [hub.model] if hub.model and hub.model != "auto" else ["qwen3-vl"]
        return []

    exact = [m for m in prefer if m in available and allowed_prefer(m)]
    by_pattern = [m for m in available if wanted(m)
                  and any(p in m.lower() for p in patterns)
                  and m not in exact]
    def _pat_rank(m: str) -> tuple[int, int, float, str]:
        pidx = min((i for i, p in enumerate(patterns) if p in m.lower()), default=len(patterns))
        pb = _model_param_billions(m)
        # Rank largest capable parameter tier first (65B+ > 24B-64B > unknown > mini/small),
        # then pattern priority within each tier so flagship DeepSeek/Qwen/Llama aren't crowded out.
        tier = 0 if pb >= 65.0 else (1 if pb >= 24.0 else (2 if pb == 0.0 else 3))
        return (tier, pidx, -pb, m)
    by_pattern.sort(key=_pat_rank)
    rest = [m for m in available if wanted(m) and m not in exact and m not in by_pattern]
    out = exact + by_pattern + rest
    if not out and is_local:
        # Local llama-server serves a single multimodal GGUF (e.g. qwen3-vl) for both vision and text.
        return [m for m in available if allowed_prefer(m)] or available
    return out


def _text_hub(role: str, cfg: dict, judges: list[Provider]) -> Provider | None:
    if cfg.get("base_url"):
        return Provider(
            id=f"{role}_hub",
            kind=str(cfg.get("kind") or "openai"),
            base_url=expand_env(str(cfg["base_url"])),
            model=str(cfg.get("model") or "auto"),
            api_key_env=cfg.get("api_key_env"),
            extra_body=cfg.get("extra_body"),
        )
    keys = [p for p in judges if p.api_key_env]
    if keys:
        return keys[0]
    return judges[0] if judges else None


def text_models(role: str = "text", providers_path: Path | None = None,
                index: int = 0) -> list[TextModel]:
    """Candidate text/decider models for `role`, best first.

    Candidates come from `_candidates` (declared preference, then the owner's
    model patterns matched against what this key can reach, then anything else
    generative), and up to a bounded cap are health-probed, because listing is
    not provisioning — this account has been measured returning 404 for models
    it lists. Healthy models sort first so rotation starts somewhere that
    answers, and `rotate` shifts the starting point per round so one degraded
    model costs one round only.
    """
    loaded = load_providers(providers_path)
    cfg = loaded.get(role) or {}
    judges = loaded["judge"]
    local_fb = cfg.get("local_fallback_url")
    fb_model: TextModel | None = None
    if local_fb:
        fb_hub = Provider(
            id=f"{role}_local_fallback",
            kind="openai",
            base_url=expand_env(str(local_fb)),
            model=str(cfg.get("local_fallback_model") or "qwen3-vl-local"),
            api_key_env=None,
            extra_body={},
        )
        fb_model = TextModel(fb_hub, fb_hub.model)

    hub = _text_hub(role, cfg, judges)
    if hub is None:
        return [fb_model] if fb_model is not None else []
    ordered = _candidates(hub, cfg)
    if not ordered:
        return [fb_model] if fb_model is not None else []
    all_models = _healthy_first([TextModel(hub, m) for m in ordered])
    # Separate verified healthy models from unprobed/bad so rotation stays on working models.
    good_m: list[TextModel] = []
    other_m: list[TextModel] = []
    for m in all_models:
        key = (m.provider.base_url.rstrip("/"), m.model)
        with _HEALTH_LOCK:
            st = _HEALTH.get(key)
        if st == "ok":
            good_m.append(m)
        elif st != "bad":
            other_m.append(m)

    if good_m:
        if index and cfg.get("rotate", True):
            r = index % len(good_m)
            good_m = good_m[r:] + good_m[:r]
        models = good_m + other_m
    elif other_m:
        models = other_m
        if index and cfg.get("rotate", True) and models:
            r = index % len(models)
            models = models[r:] + models[:r]
    elif fb_model is not None:
        # All cloud candidates probed bad: prefer the live local fallback first.
        models = [fb_model]
        fb_model = None
    else:
        models = all_models
    if not cfg.get("rotate", True):
        models = models[:1]
    if fb_model is not None:
        with _HEALTH_LOCK:
            cloud_stalled = _CLOUD_TIMEOUTS >= _CLOUD_TIMEOUT_THRESHOLD
        if cloud_stalled:
            # Multiple cloud timeouts detected: switch immediately to local CPU model first.
            models = [fb_model] + [m for m in models if m.model != fb_model.model]
        else:
            models.append(fb_model)
    _ALT_COMMERCIAL = (
        ("OPENAI_API_KEY", "openai_alt", "https://api.openai.com/v1", "gpt-4o-mini"),
        ("GROQ_API_KEY", "groq_alt", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
        ("MISTRAL_API_KEY", "mistral_alt", "https://api.mistral.ai/v1", "mistral-large-latest"),
        ("OPENROUTER_API_KEY", "openrouter_alt", "https://openrouter.ai/api/v1", "qwen/qwen-2.5-72b-instruct"),
    )
    existing_urls = {getattr(getattr(m, "provider", None), "base_url", "").rstrip("/") for m in models}
    # These send prompts and blueprints to a hosted API that the providers file never named.
    # A key that merely happens to be exported on the machine is not consent, and a
    # local-only configuration must stay local: the owner opts in explicitly.
    alt_allowed = os.environ.get("AGENTRIG_ALLOW_ALT_PROVIDERS", "").strip() == "1"
    for env_key, pid, burl, default_m in _ALT_COMMERCIAL:
        if alt_allowed and os.environ.get(env_key, "").strip() and burl.rstrip("/") not in existing_urls:
            alt_prov = Provider(
                id=pid, kind="openai", base_url=burl,
                api_key_env=env_key, model=default_m,
            )
            models.append(TextModel(provider=alt_prov, model=default_m))
    if models:
        with _HEALTH_LOCK:
            _ACTIVE_TEXT_MODELS[:] = list(models)
    return models


def _tcp_listening(base_url: str, timeout: float = 0.25) -> bool:
    """Fast non-blocking localhost check so unconfigured local ports cost <1ms."""
    try:
        from urllib.parse import urlparse
        u = urlparse(base_url)
        host = u.hostname or "127.0.0.1"
        port = u.port or (443 if u.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def local_worker_models(
    providers_path: Path | None = None,
    *,
    health_probe: bool = True,
) -> list[TextModel]:
    """Return active local OpenAI-compatible execution workers in priority order.

    Discovery order:
      1. `AGENTRIG_NEURALSPLICE_URL` (or running NeuralSplice compositor `:18092/v1`)
      2. Configured `local_fallback_url` (e.g. `llama-server` at `127.0.0.1:8080/v1`)
      3. Local Ollama OpenAI endpoint (`127.0.0.1:11434/v1`) if listening
    """
    loaded = load_providers(providers_path)
    cfg = loaded.get("text") or {}
    cands: list[tuple[str, str, str]] = []
    ns_env = str(os.environ.get("AGENTRIG_NEURALSPLICE_URL") or "").strip()
    ns_url = (ns_env or "http://127.0.0.1:18092/v1").rstrip("/")
    if ns_env or _tcp_listening(ns_url):
        ns_model = str(os.environ.get("AGENTRIG_NEURALSPLICE_MODEL") or "splice").strip()
        cands.append(("neuralsplice_worker", ns_url, ns_model))

    fb_url = str(cfg.get("local_fallback_url") or "http://127.0.0.1:8080/v1").strip().rstrip("/")
    fb_model = str(cfg.get("local_fallback_model") or "qwen3-vl-local").strip()
    if fb_url and _tcp_listening(fb_url):
        cands.append(("llamacpp_worker", fb_url, fb_model))

    ol_url = (str(os.environ.get("AGENTRIG_OLLAMA_URL") or "http://127.0.0.1:11434").strip().rstrip("/") + "/v1")
    if _tcp_listening(ol_url):
        cands.append(("ollama_worker", ol_url, str(os.environ.get("AGENTRIG_OLLAMA_MODEL") or "qwen2.5:7b")))

    out: list[TextModel] = []
    seen: set[str] = set()
    for pid, burl, mod in cands:
        key = f"{burl}|{mod}"
        if key in seen:
            continue
        seen.add(key)
        prov = Provider(
            id=pid,
            kind="openai",
            base_url=burl,
            model=mod,
            api_key_env=None,
            extra_body={"chat_template_kwargs": {"enable_thinking": False, "thinking": False}},
        )
        tm = TextModel(prov, mod)
        if health_probe:
            if tm.health(timeout=15) == "ok":
                out.append(tm)
        else:
            out.append(tm)
    return out


def _healthy_first(models: list[TextModel], *, max_probe: int = 8,
                   stop_after_ok: int = 3) -> list[TextModel]:
    """Answering models first, then unknown, then known-bad — probed in parallel."""
    to_probe: list[TextModel] = []
    cached: dict[tuple[str, str], str] = {}
    for m in models:
        key = (m.provider.base_url.rstrip("/"), m.model)
        with _HEALTH_LOCK:
            st = _HEALTH.get(key)
        if st is None:
            if len(to_probe) < max_probe:
                to_probe.append(m)
        else:
            cached[key] = st
    if len(to_probe) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(to_probe))) as ex:
            futs = {ex.submit(m.health): m for m in to_probe}
            for fut, m in futs.items():
                try:
                    st = fut.result()
                except Exception:
                    st = "unknown"
                key = (m.provider.base_url.rstrip("/"), m.model)
                with _HEALTH_LOCK:
                    _HEALTH[key] = st
                cached[key] = st
    elif len(to_probe) == 1:
        m = to_probe[0]
        st = m.health()
        key = (m.provider.base_url.rstrip("/"), m.model)
        with _HEALTH_LOCK:
            _HEALTH[key] = st
        cached[key] = st

    good: list[TextModel] = []
    unknown: list[TextModel] = []
    bad: list[TextModel] = []
    for m in models:
        key = (m.provider.base_url.rstrip("/"), m.model)
        state = cached.get(key)
        if state is None:
            unknown.append(m)
        elif state == "ok":
            good.append(m)
        elif state == "unknown":
            unknown.append(m)
        else:
            bad.append(m)
    return good + unknown + bad

def smoke_test_quick_model(models: list[TextModel], *, timeout: int = 20,
                           exclude_models: set[str] | None = None) -> TextModel | None:
    """Smoke-test fast free cloud endpoints (e.g. Nemotron Lightning/Bolt, Gemma 3, MiniMax Flash)
    and return the quickest verified responder to use as the last cloud try before local CPU Qwen3-VL-8B."""
    excl = set(exclude_models or ())
    remotes = [
        m for m in models
        if getattr(m, "provider", None)
        and judge_vision.is_remote_endpoint(m.provider.base_url)
        and m.model not in excl
    ]
    if not remotes:
        return None
    # Prioritize verified fast free NIM slugs first, then any lightning/bolt/flash/gemma-3/mini model
    quick_rank = {slug: idx for idx, slug in enumerate(QUICK_CLOUD_MODELS)}
    cands: list[TextModel] = []
    for m in remotes:
        low = m.model.lower()
        if m.model in quick_rank or any(k in low for k in ("lightning", "bolt", "flash", "gemma-3-", "mini", "laguna")):
            cands.append(m)
    if not cands:
        cands = remotes[:4]
    cands.sort(key=lambda m: quick_rank.get(m.model, 999))
    cands = cands[:5]

    # First check if any quick candidate already proved healthy in the startup probe — avoid extra probes.
    verified_ok: list[tuple[float, TextModel]] = []
    for m in cands:
        key = (m.provider.base_url.rstrip("/"), m.model)
        with _HEALTH_LOCK:
            st = _HEALTH.get(key)
            lat = _HEALTH_LATENCY.get(key)
        if st == "ok":
            verified_ok.append((float(lat if lat is not None else 99.0), m))
    if verified_ok:
        verified_ok.sort(key=lambda item: item[0])
        return verified_ok[0][1]

    best: tuple[float, TextModel] | None = None
    for m in cands:
        key = (m.provider.base_url.rstrip("/"), m.model)
        with _HEALTH_LOCK:
            st = _HEALTH.get(key)
            lat = _HEALTH_LATENCY.get(key)
        if st == "bad":
            continue
        if st != "ok" or lat is None:
            st = m.health(timeout=timeout)
            with _HEALTH_LOCK:
                _HEALTH[key] = st
                lat = _HEALTH_LATENCY.get(key, 99.0)
        if st == "ok":
            cand_lat = float(lat if lat is not None else 99.0)
            if best is None or cand_lat < best[0]:
                best = (cand_lat, m)
            # Fast enough (<4s) — stop probing to keep overhead minimal
            if cand_lat <= 4.0:
                break
    return best[1] if best is not None else None


# ---------------------------------------------------------------------------
# LLM Format & Completion Rescue Engine
# ---------------------------------------------------------------------------

JSON_FORMAT_RESCUE_SYSTEM = """You are a strict JSON Formatter & Completion Rescue Engine for AgentRig.
You receive raw, malformed, prose-wrapped, or mid-stream truncated output produced by another LLM (which may have hit a token limit, timed out mid-generation, or emitted syntax errors).
Hard rules:
1. PRESERVE ALL already-authored data, part names, coordinates, sizes, rotations, materials, landmarks, and design intent from the partial input.
2. Repair every syntax error (missing commas, broken quotes, trailing commas, YAML syntax mixed into JSON, stray prose/markdown fences).
3. If the input was cut off / truncated mid-object or mid-array, cleanly complete the truncated final entry and close all remaining arrays/objects so the output is 100% valid, complete JSON matching the requested schema.
4. Output ONLY one complete valid raw JSON object (`{...}`). NO markdown fences, NO commentary, NO explanation."""


def _strip_json_fences(raw: str) -> str:
    txt = (raw or "").strip()
    if "```" in txt:
        parts = txt.split("```")
        for chunk in parts[1::2]:
            c = chunk.strip()
            if c.lower().startswith(("json", "yaml", "yml")):
                c = c.split("\n", 1)[1].strip() if "\n" in c else ""
            if "{" in c:
                txt = c
                break
    i = txt.find("{")
    if i >= 0:
        j = txt.rfind("}")
        if j > i:
            return txt[i : j + 1].strip()
        return txt[i:].strip()
    return txt


def try_deterministic_json_close(raw: str) -> str | None:
    """Fast zero-LLM salvage: strips fences/prose and closes truncated JSON strings/brackets if possible."""
    txt = _strip_json_fences(raw)
    if not txt.startswith("{") or len(txt) < 12:
        return None
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return json.dumps(obj)
    except Exception:
        pass
    candidates = [txt]
    for sep in ("\n", ",", "}", "]"):
        pos = txt.rfind(sep)
        if pos > 20:
            candidates.append(txt[:pos].rstrip(" ,\t\r\n:"))
    for cand in candidates:
        s = cand.rstrip()
        if not s:
            continue
        while s and s[-1] in (",", ":"):
            s = s[:-1].rstrip()
        in_str = False
        esc = False
        stack: list[str] = []
        for ch in s:
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                stack.append("}")
            elif ch == "[":
                stack.append("]")
            elif ch in ("}", "]") and stack and stack[-1] == ch:
                stack.pop()
        if in_str:
            s = s + '"'
        s = s.rstrip(" ,\t\r\n:")
        if stack and stack[-1] == "}":
            m_tail = re.search(r',\s*"[^"]*"\s*$', s)
            if m_tail:
                s = s[: m_tail.start()]
        closed = s + "".join(reversed(stack))
        try:
            obj = json.loads(closed)
            if isinstance(obj, dict) and obj:
                return json.dumps(obj)
        except Exception:
            continue
    return None


def pick_formatter_models(
    models: list[Any],
    *,
    exclude_model: Any = None,
    prefer_local_worker: bool = False,
) -> list[Any]:
    """Order available text models for output rescue & Cloud->Local execution."""
    pool = list(models or [])
    with _HEALTH_LOCK:
        for gm in _ACTIVE_TEXT_MODELS:
            if gm not in pool:
                pool.append(gm)
    models = pool
    if not models:
        return []
    ex_id = (getattr(exclude_model, "model", None) or getattr(exclude_model, "id", None) or "") if exclude_model is not None else ""
    fast_rank = (
        "lightning", "minimax", "qwen3-next", "mistral-small", "llama-3.3",
        "bolt", "flash", "gemma-3-12b", "nemotron-3-ultra", "gemma-3-4b",
    )

    def _score(m: Any) -> tuple[int, int, int, int]:
        mid = str(getattr(m, "model", None) or getattr(m, "id", "") or "").lower()
        is_excluded = 1 if (ex_id and mid == ex_id.lower()) else 0
        prov = getattr(m, "provider", None)
        is_local_bool = bool(prov is not None and not judge_vision.is_remote_endpoint(prov.base_url))
        # When executing after Cloud reasoning (`prefer_local_worker=True`), prioritize local worker first.
        locality_prio = (0 if is_local_bool else 1) if prefer_local_worker else (1 if is_local_bool else 0)
        is_bad = 0
        if prov is not None:
            with _HEALTH_LOCK:
                if _HEALTH.get((prov.base_url.rstrip("/"), getattr(m, "model", ""))) == "bad":
                    is_bad = 1
        rank = len(fast_rank)
        for idx, pat in enumerate(fast_rank):
            if pat in mid:
                rank = idx
                break
        return (is_excluded, is_bad, locality_prio, rank)

    ordered = sorted(models, key=_score)
    non_excluded: list[Any] = []
    excluded_list: list[Any] = []
    seen_ids: set[str] = set()
    for m in ordered:
        mid = str(getattr(m, "model", None) or getattr(m, "id", "") or id(m)).lower()
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        if ex_id and mid == ex_id.lower():
            excluded_list.append(m)
        else:
            non_excluded.append(m)
    return non_excluded if non_excluded else excluded_list


def rescue_and_format_json(
    raw_text: str,
    *,
    schema_hint: str,
    models: list[Any],
    exclude_model: Any = None,
    context_label: str = "output",
    max_chars: int = 24000,
    validate_fn: Any = None,
    prefer_local_worker: bool | None = None,
) -> tuple[str | None, str]:
    """Send malformed, invalid-format, or mid-stream truncated LLM output to a fast text model
    to repair syntax and complete the JSON cleanly so partial work is never wasted.

    Returns `(valid_json_str, source_label)` or `(None, reason)`.
    """
    raw_stripped = judge_vision._strip_think_tags(raw_text or "")
    raw_stripped = re.sub(r"\[PARTIAL_OUTPUT\]", " ", raw_stripped, flags=re.I).strip()
    snippet = raw_stripped
    if "{" in snippet and not snippet.lstrip().startswith("{"):
        tail_json = snippet[snippet.find("{") :].strip()
        if len(tail_json) >= 20:
            snippet = tail_json
    if len(snippet) < 20:
        return None, "partial/raw text too short (or thinking-only) to rescue"
    is_blueprint_ctx = str(context_label or "").lower().startswith(
        ("stage", "station:", "assembly", "blueprint", "scaffold", "vision_improve")
    )
    if is_blueprint_ctx and "{" not in snippet and not re.search(r"^(?:asset|parts|materials):", snippet, re.M):
        return None, "no JSON object or blueprint YAML started in raw/partial text"
    if len(snippet) > max_chars:
        head = snippet[: int(max_chars * 0.30)]
        tail = snippet[-int(max_chars * 0.68) :]
        snippet = head + "\n... [middle truncated for length] ...\n" + tail

    use_local = _handoff_mod().split_cloud_local_enabled() if prefer_local_worker is None else bool(prefer_local_worker)
    formatters = pick_formatter_models(models, exclude_model=exclude_model, prefer_local_worker=use_local)
    user_prompt = (
        f"Context: {context_label}\n"
        f"Target JSON schema requirements:\n{schema_hint}\n\n"
        "Raw / malformed / truncated LLM output to format and complete into ONE valid raw JSON object:\n"
        "<<<RAW_OUTPUT_START>>>\n"
        f"{snippet}\n"
        "<<<RAW_OUTPUT_END>>>\n\n"
        "Return ONLY the repaired, completed, valid raw JSON object."
    )
    last_err = "no formatter models available"
    for fmt_model in formatters[:2]:
        mname = str(getattr(fmt_model, "model", None) or getattr(fmt_model, "id", "formatter"))
        prov = getattr(fmt_model, "provider", None)
        is_local = bool(prov is not None and not judge_vision.is_remote_endpoint(prov.base_url))
        sys_txt = (
            _handoff_mod().build_local_worker_system("json", schema_hint=schema_hint)
            if is_local
            else JSON_FORMAT_RESCUE_SYSTEM
        )
        msgs = [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": user_prompt},
        ]
        eff_tokens = 3072 if is_local else 12288
        print(f"[rescue:{context_label}] formatting & completing {len(snippet)} chars of raw/partial output via {mname}...")
        try:
            try:
                reply = fmt_model.complete(msgs, max_tokens=eff_tokens, temperature=0.1, response_format={"type": "json_object"}, thinking=False)
            except TypeError:
                try:
                    reply = fmt_model.complete(msgs, max_tokens=eff_tokens, temperature=0.1, response_format={"type": "json_object"})
                except TypeError:
                    reply = fmt_model.complete(msgs, max_tokens=min(eff_tokens, 8192))
        except Exception as e:  # noqa: BLE001
            last_err = f"formatter {mname} failed: {e}"
            continue
        cleaned = _strip_json_fences(reply)
        parsed_txt: str | None = None
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                parsed_txt = json.dumps(obj)
        except Exception:
            parsed_txt = try_deterministic_json_close(reply)
        if parsed_txt:
            if validate_fn is not None:
                try:
                    if not validate_fn(parsed_txt):
                        last_err = f"formatter {mname} output did not satisfy schema validation"
                        continue
                except Exception as ve:  # noqa: BLE001
                    last_err = f"formatter {mname} validation error: {ve}"
                    continue
            print(f"[rescue:{context_label}] SUCCESS via {mname}: recovered valid JSON ({len(parsed_txt)} chars)")
            return parsed_txt, f"formatter:{mname}"
        last_err = f"formatter {mname} returned non-JSON"

    det = try_deterministic_json_close(snippet)
    if det:
        if validate_fn is None or validate_fn(det):
            print(f"[rescue:{context_label}] SUCCESS via deterministic JSON closer ({len(det)} chars)")
            return det, "deterministic_json_closer"
    return None, last_err


PYTHON_FORMAT_RESCUE_SYSTEM = """You are a strict Python `mesh.py` Code Formatter & Completion Specialist for AgentRig.
You are given raw, malformed, reasoning-wrapped, or mid-stream timed-out output from another LLM that was editing a Python `verify/meshkit` sculpting script.
Your ONLY job is to:
1. Preserve EVERY valid sculpted part, geometry edit, material, and coordinate already drafted in the partial output.
2. Repair any truncated lines, unclosed brackets/strings, or syntax errors and complete the Python script cleanly (keeping `def main` and `write_glb`).
3. Return ONLY the complete, syntactically valid Python script (no markdown fences, no prose outside Python)."""

TEXT_FORMAT_RESCUE_SYSTEM = """You are a concise Technical Formatter & Completion Specialist.
You are given raw, reasoning-wrapped, or mid-stream timed-out partial text from another LLM.
Extract, repair, and cleanly finish the exact requested response without preamble or filler."""


def rescue_and_format_output(
    raw_text: str,
    *,
    output_kind: str = "json",
    schema_hint: str = "",
    models: list[Any] | None = None,
    exclude_model: Any = None,
    context_label: str = "output",
    max_chars: int = 24000,
    validate_fn: Any = None,
    prefer_local_worker: bool | None = None,
) -> tuple[str | None, str]:
    """Universal partial/malformed LLM output rescue across ALL AgentRig workflows.

    Supports `output_kind`:
      - `"json"`: delegates to `rescue_and_format_json` (JSON Blueprints, specs, decider JSON)
      - `"python"`: repairs & completes Python `mesh.py` scripts (improve loop)
      - `"text"`: distills & completes plain-text summaries/verdicts (decider)
    """
    kind = str(output_kind or "json").strip().lower()
    if kind == "json":
        return rescue_and_format_json(
            raw_text,
            schema_hint=schema_hint,
            models=list(models or []),
            exclude_model=exclude_model,
            context_label=context_label,
            max_chars=max_chars,
            validate_fn=validate_fn,
            prefer_local_worker=prefer_local_worker,
        )

    snippet = (raw_text or "").strip()
    if len(snippet) < 20:
        return None, "partial/raw text too short to rescue"
    if len(snippet) > max_chars:
        head = snippet[: int(max_chars * 0.30)]
        tail = snippet[-int(max_chars * 0.68) :]
        snippet = head + "\n... [middle truncated for length] ...\n" + tail

    use_local = _handoff_mod().split_cloud_local_enabled() if prefer_local_worker is None else bool(prefer_local_worker)
    formatters = pick_formatter_models(list(models or []), exclude_model=exclude_model, prefer_local_worker=use_local)
    if not formatters:
        return None, "no formatter models available"

    sys_map = {
        "python": PYTHON_FORMAT_RESCUE_SYSTEM,
        "text": TEXT_FORMAT_RESCUE_SYSTEM,
    }
    sys_prompt = sys_map.get(kind, TEXT_FORMAT_RESCUE_SYSTEM)
    user_prompt = (
        f"Context: {context_label}\n"
        + (f"Target output requirements:\n{schema_hint}\n\n" if schema_hint else "")
        + f"Raw / partial / timed-out LLM output ({len(raw_text)} chars received) to format and complete into ONE valid {kind} output:\n"
        + "<<<RAW_OUTPUT_START>>>\n"
        + f"{snippet}\n"
        + "<<<RAW_OUTPUT_END>>>\n\n"
        + f"Return ONLY the repaired, completed {kind} output."
    )

    last_err = "no formatter succeeded"
    for fmt_model in formatters[:2]:
        mname = str(getattr(fmt_model, "model", None) or getattr(fmt_model, "id", "formatter"))
        prov = getattr(fmt_model, "provider", None)
        is_local = bool(prov is not None and not judge_vision.is_remote_endpoint(prov.base_url))
        eff_sys = _handoff_mod().build_local_worker_system(kind, schema_hint=schema_hint) if is_local else sys_prompt
        msgs = [
            {"role": "system", "content": eff_sys},
            {"role": "user", "content": user_prompt},
        ]
        eff_tokens = 3072 if is_local else 8192
        print(f"[rescue:{context_label}] formatting & completing {len(snippet)} chars ({kind}) via {mname}...", flush=True)
        try:
            try:
                reply = fmt_model.complete(msgs, max_tokens=eff_tokens, temperature=0.1)
            except TypeError:
                reply = fmt_model.complete(msgs, max_tokens=min(eff_tokens, 8192))
        except Exception as e:  # noqa: BLE001
            last_err = f"formatter {mname} failed: {e}"
            continue
        cleaned = (reply or "").strip()
        if not cleaned:
            last_err = f"formatter {mname} returned empty output"
            continue
        if validate_fn is not None:
            try:
                ok_val = validate_fn(cleaned)
                if not ok_val:
                    last_err = f"formatter {mname} output failed validation"
                    continue
                if isinstance(ok_val, str):
                    cleaned = ok_val
            except Exception as ve:  # noqa: BLE001
                last_err = f"formatter {mname} validation error: {ve}"
                continue
        print(f"[rescue:{context_label}] SUCCESS via {mname}: recovered valid {kind} ({len(cleaned)} chars)", flush=True)
        return cleaned, f"rescued_via:{mname}"
    return None, last_err
