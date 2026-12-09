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
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import judge_vision  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
PROVIDERS_YML = Path(__file__).resolve().parent / "providers.yml"

# Substrings that mark an Ollama model as vision-capable.
VISION_PATTERNS = ("vl", "vision", "moondream")


class ProviderError(Exception):
    pass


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
    cmd = ["curl", "-sS", "--max-time", str(timeout), url,
           "-H", f"Authorization: Bearer {api_key}"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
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
    data = _curl_json_get(url, provider.api_key())
    return sorted(m.get("id", "") for m in data.get("data", []) if m.get("id"))


def ollama_models(provider: Provider) -> list[str]:
    url = provider.base_url.rsplit("/v1", 1)[0] + "/api/tags"
    data = _curl_json_get(url, "local")
    return sorted(m.get("name", "") for m in data.get("models", []) if m.get("name"))


def resolve_judge_model(provider: Provider) -> str:
    """`model: auto` asks Ollama what it has and prefers a vision-capable pull."""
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
          timeout: int = judge_vision.TIMEOUT_S) -> dict:
    """Ask one question of one provider. Never raises."""
    try:
        model = resolve_judge_model(provider)
    except ProviderError as e:
        return {"id": provider.id, "ok": False, "skipped": True, "error": str(e)}
    try:
        got = judge_vision.ask_image(
            image, question, provider.api_key(), model=model, want=want,
            timeout=timeout, endpoint=provider.endpoint, extra_body=provider.extra_body,
        )
        ok, note = judge_vision.answer_matches(got, want)
        return {"id": provider.id, "ok": ok, "model": model, "got": got[:120], "note": note}
    except judge_vision.JudgeError as e:
        return {"id": provider.id, "ok": False, "error": str(e)[:200]}
    except Exception as e:  # noqa: BLE001 — a probe must never kill the run
        return {"id": provider.id, "ok": False, "error": f"{type(e).__name__}: {e}"[:200]}


def choose_judge(manifest: dict, image: Path, providers: list[Provider] | None = None,
                 timeout: int = judge_vision.TIMEOUT_S,
                 providers_path: Path | None = None) -> tuple[Provider | None, list[dict]]:
    """First provider that answers the manifest canary correctly wins the run.

    Returns (provider_or_None, probe_records). A None provider means no one passed:
    the caller records INCONCLUSIVE rather than trusting an unverified judge.
    """
    if providers is None:
        providers = load_providers(providers_path)["judge"]
    canary = manifest.get("judge_canary")
    if not canary:
        # No canary declared: fall back to the first reachable provider, but say so
        # in the probe record — its verdicts then carry no trust signal.
        probes = []
        for p in providers:
            rec = probe(p, image, "Is this a flat rectangular mechanical plate "
                                  "with circular holes?", "no", timeout)
            rec["note"] = "manifest declares no canary; default probe used"
            probes.append(rec)
            if rec["ok"]:
                return p, probes
        return None, probes
    probes = []
    for p in providers:
        rec = probe(p, image, canary["q"], canary.get("want", "no"), timeout)
        rec["canary"] = True
        probes.append(rec)
        if rec["ok"]:
            return p, probes
    return None, probes


def judge_with(provider: Provider, manifest: dict, renders: list[Path],
               timeout: int = judge_vision.TIMEOUT_S) -> dict:
    """Run a manifest's full question set through one selected provider."""
    return judge_vision.judge_manifest(
        manifest, renders, provider.api_key(),
        model=resolve_judge_model(provider), endpoint=provider.endpoint,
        extra_body=provider.extra_body,
    )


# --------------------------------------------------------------------- text side


@dataclass
class TextModel:
    provider: Provider
    model: str

    def complete(self, messages: list[dict], *, temperature: float = 0.25,
                 max_tokens: int = 1600, timeout: int = 240) -> str:
        """One chat completion through curl, body to a file.

        Every transport failure becomes a ProviderError, including the ones this
        judge client raises: the tier lists models it does not provision and
        answers a 404 body that is not JSON at all, and an unreachable *text*
        model must cost one rotation rather than kill the run.
        """
        payload = dict(self.provider.extra_body or {})
        payload.update(model=self.model, messages=messages,
                       temperature=temperature, max_tokens=max_tokens)
        try:
            resp = judge_vision._curl_json(payload, self.provider.api_key(), timeout,
                                           self.provider.endpoint)
        except judge_vision.JudgeError as e:
            raise ProviderError(f"{self.model} unreachable: {e}") from e
        except json.JSONDecodeError as e:
            raise ProviderError(f"{self.model} returned non-JSON: {e}") from e
        if isinstance(resp, dict) and (resp.get("error") or resp.get("detail")):
            raise ProviderError(json.dumps(resp.get("error") or resp.get("detail"))[:300])
        try:
            msg = resp["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response shape: {str(resp)[:300]}") from e
        # Reasoners put the answer in reasoning_content when they ignore
        # thinking:false; take either field rather than failing the round.
        content = (msg.get("content") or "").strip() or (msg.get("reasoning_content") or "").strip()
        if not content:
            raise ProviderError("empty content (model still reasoning?)")
        return content

    def health(self) -> bool:
        try:
            return bool(self.complete([{"role": "user", "content": "reply with the word: ok"}],
                                      max_tokens=16, timeout=60))
        except ProviderError:
            return False


def _looks_vision(model: str) -> bool:
    """VLM candidates are useless for a text rewrite; exclude them from discovery."""
    return any(p in model.lower() for p in VISION_PATTERNS)


_HEALTH: dict[str, bool] = {}


def text_models(role: str = "text", providers_path: Path | None = None,
                index: int = 0) -> list[TextModel]:
    """Candidate text/decider models for `role`, best first.

    `prefer` lists the owner's choices; discovery (`GET /v1/models`) intersects
    them with what the key can actually call; each candidate is then given one
    tiny health call, because listing is not provisioning — this account has
    already been measured returning 404 for models it lists. Healthy models sort
    first so rotation starts somewhere that answers, and `rotate` shifts the
    starting point per round so one degraded model costs one round only.
    """
    cfg = load_providers(providers_path).get(role) or {}
    judges = load_providers(providers_path)["judge"]
    keys = [p for p in judges if p.api_key_env]
    if not keys:
        return []
    hub = keys[0]
    prefer = [str(m) for m in (cfg.get("prefer") or [])]
    available: list[str] = []
    if cfg.get("discover", True):
        try:
            available = nvidia_models(hub)
        except ProviderError:
            available = []
    if available:
        ordered = [m for m in prefer if m in available]
        # Then any other text-looking model the key can reach, so a renamed
        # prefer-entry degrades to a working model instead of a lost round.
        ordered += [m for m in available
                    if m not in ordered and not _looks_vision(m)]
    else:
        ordered = prefer
    if not ordered:
        return []
    ordered = _healthy_first([TextModel(hub, m) for m in ordered])
    if not cfg.get("rotate", True):
        ordered = ordered[:1]
    if index and cfg.get("rotate", True) and ordered:
        index %= len(ordered)
        ordered = ordered[index:] + ordered[:index]
    return ordered


def _healthy_first(models: list[TextModel]) -> list[TextModel]:
    """Sort healthy models ahead of unreachable ones, caching the probe result."""
    healthy: list[TextModel] = []
    sick: list[TextModel] = []
    for m in models:
        key = m.model
        if key not in _HEALTH:
            _HEALTH[key] = m.health()
        (healthy if _HEALTH[key] else sick).append(m)
    return healthy + sick