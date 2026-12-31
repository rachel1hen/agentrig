"""Cloud-Reasoner -> Local-Worker handoff & strict local instruction engine.

Architecture adapted from NeuralSplice's stateless planner-to-worker handoff
protocol (`composer/src/hccomposer/handoff.py` in joshuaswarren/neuralsplice,
Apache-2.0 License):

1. Cloud Reasoner (`planner`): handles complex spatial/3D/diagnostic reasoning
   and writes a concise, actionable implementation plan (exact part names,
   coordinates, primitives, edits, or decision rationale) — never bloated JSON
   or final boilerplate when delegating.
2. Completeness & Context-Fit Gate (`score_plan_for_local_worker` or external
   HTTP scorer such as NeuralSplice /v1/systemone): verifies the Cloud Plan is
   complete, non-truncated, actionable, and fits inside the local GGUF context
   window (`AGENTRIG_LLAMACPP_CTX`, default 4096).
3. Local Execution Worker (`worker` — llama-server `:8080/v1`, NeuralSplice
   OpenAI compositor `:18092/v1`, or Ollama `:11434/v1`): receives strict,
   zero-CoT worker instructions telling it to implement the Cloud Plan verbatim
   and emit ONLY the validated target output (`json`, `blueprint_json`,
   `python`, or `text`).
4. Safe Fallback Invariant: tries at most one local worker and validates its
   output deterministically; on offline worker, low gate confidence, or invalid
   output, falls back cleanly to executing directly on the Cloud Reasoner.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

LOCAL_WORKER_TAG = "[AGENTRIG_LOCAL_WORKER_CONTRACT]"

DEFAULT_LOCAL_CTX_CHARS = 12000


def split_cloud_local_enabled() -> bool:
    """Return True when Cloud-Reasoner -> Local-Worker delegation is opted in."""
    val = str(os.environ.get("AGENTRIG_SPLIT_CLOUD_LOCAL", "") or "").strip().lower()
    return val in ("1", "true", "yes", "on")


def build_local_worker_system(output_kind: str = "json", *, schema_hint: str = "") -> str:
    """Return strict, token-lean execution instructions for a local 4B-class LLM."""
    kind = str(output_kind or "json").strip().lower()
    header = (
        f"{LOCAL_WORKER_TAG}\n"
        "You are the Local Execution Worker for AgentRig. "
        "All high-level reasoning and spatial planning have ALREADY been decided by the Cloud Reasoner.\n"
        "Mandatory execution rules:\n"
        "1. Follow the Cloud Implementation Plan verbatim — preserve every part name, coordinate, "
        "primitive, size, rotation, material, and edit directive.\n"
        "2. Do NOT re-plan, debate, explain, apologize, or invent unrequested parts or fields.\n"
        "3. Emit ZERO <think>, <thought>, chain-of-thought, or conversational preamble.\n"
    )
    if kind in ("json", "blueprint_json"):
        rule4 = (
            "4. Output ONLY ONE valid raw JSON object starting with `{` and ending with `}` "
            "(no markdown ``` fences, no trailing commas, no comments).\n"
        )
        if kind == "blueprint_json":
            rule4 += (
                "5. Keep AgentRig invariants intact: +X forward, +Z up, Z=0 floor contact, "
                "continuous joint/attach_to overlap, and max(rgb) >= 0.24 on dark cloth.\n"
            )
    elif kind == "python":
        rule4 = (
            "4. Output ONLY a complete, syntactically valid Python script "
            "(preserving `def main` and `write_glb`; no markdown ``` fences, no prose).\n"
        )
    else:
        rule4 = (
            "4. Output ONLY the exact concise plain-text deliverable requested "
            "(no markdown headings, no filler, no chain-of-thought).\n"
        )
    hint = f"Target Schema / Constraints:\n{schema_hint.strip()}\n" if str(schema_hint or "").strip() else ""
    return (header + rule4 + hint).strip()


def apply_local_worker_instructions(
    messages: list[dict[str, Any]],
    *,
    wants_json: bool = False,
    output_kind: str | None = None,
) -> list[dict[str, Any]]:
    """Attach concise local-worker discipline to messages sent to a local LLM.

    Leaves messages untouched if they already carry `LOCAL_WORKER_TAG` so explicit
    `CloudLocalHandoff` prompts are never duplicated.
    """
    if not messages:
        return messages
    for m in messages:
        if isinstance(m, dict) and LOCAL_WORKER_TAG in str(m.get("content") or ""):
            return messages

    kind = output_kind or ("json" if wants_json else "text")
    guard = (
        f"{LOCAL_WORKER_TAG} Local Worker Mode: "
        "Do NOT output <think> blocks, chain-of-thought, or commentary. "
        "Execute instructions literally and compactly within context budget."
    )
    if kind in ("json", "blueprint_json"):
        guard += " Reply with ONLY ONE valid raw JSON object (`{...}`) and zero markdown fences."
    elif kind == "python":
        guard += " Reply with ONLY valid Python code and zero prose."

    out = [dict(m) for m in messages if isinstance(m, dict)]
    if out and out[0].get("role") == "system":
        sys_txt = str(out[0].get("content") or "").strip()
        out[0]["content"] = (f"{sys_txt}\n\n{guard}" if sys_txt else guard)
    else:
        out.insert(0, {"role": "system", "content": guard})
    return out




_CAVEMAN_PROTECTED_WORDS = frozenset({
    "not", "no", "never", "none", "nothing", "zero", "must", "always", "only",
    "without", "unless", "except", "before", "after", "above", "below",
    "min", "max", "exact", "exactly", "verbatim", "if", "else", "and", "or",
    "to", "for", "from", "by", "with", "on", "in", "at", "of", "into", "onto",
    "per", "vs", "via", "warn", "error", "fail", "all", "every", "any",
})

_CAVEMAN_PHRASES = (
    (re.compile(r"\bdue to the fact that\b", re.I), "because"),
    (re.compile(r"\bfor the purpose of\b", re.I), "for"),
    (re.compile(r"\bthat can be used to\b", re.I), "to"),
    (re.compile(r"\bit is important to\b", re.I), "must"),
    (re.compile(r"\bkeep in mind that\b", re.I), ""),
    (re.compile(r"\bplease note that\b", re.I), ""),
    (re.compile(r"\bmake sure that\b", re.I), "ensure"),
    (re.compile(r"\bmake sure to\b", re.I), "ensure"),
    (re.compile(r"\bmake sure\b", re.I), "ensure"),
    (re.compile(r"\bbe sure to\b", re.I), ""),
    (re.compile(r"\bin order to\b", re.I), "to"),
    (re.compile(r"\bas well as\b", re.I), "+"),
    (re.compile(r"\bthis means that\b", re.I), "->"),
    (re.compile(r"\b(?:in addition|furthermore|essentially|basically),?", re.I), ""),
    (re.compile(r"\b(?:you should|we should|there are|there is|you are|I will|let us)\s+", re.I), ""),
)

_CAVEMAN_DROP_LITE = frozenset({"please", "just", "really", "quite", "rather", "simply", "actually", "currently", "specifically"})
_CAVEMAN_DROP_FULL = _CAVEMAN_DROP_LITE | frozenset({"the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "that", "which"})
_CAVEMAN_DROP_ULTRA = _CAVEMAN_DROP_FULL | frozenset({"also", "then", "typically", "generally", "overall"})

_SPAN_RE = re.compile(
    r"(```[\s\S]*?```"
    r"|`[^`\n]+`"
    r"|https?://[^\s)\]>\"']+"
    r"|\[(?=[^\]\n]*(?:\d|\"|:|=))[^\]\n]{1,240}\](?!\()"
    r"|\{(?=[^}\n]*(?:\d|\"|:|=))[^}\n]{1,240}\}"
    r"|(?:^|(?<=[\s(=:,]))(?:--[A-Za-z0-9_-]+|[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+|[A-Z0-9_]{4,}|[^\s),;]*\d[^\s),;]*))",
    re.M,
)


def _find_kit_bin() -> Path | None:
    root = Path(__file__).resolve().parent.parent.parent
    for cand in (
        os.environ.get("AGENTRIG_KIT_BIN", ""),
        str(root / "kit" / "target" / "release" / "agentrig-kit"),
        str(root / "kit" / "target" / "debug" / "agentrig-kit"),
        shutil.which("agentrig-kit") or "",
    ):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _caveman_compress_py(text: str, *, mode: str = "full") -> tuple[str, dict[str, Any]]:
    orig_chars = len(text)
    if not text.strip():
        return text, {"mode": mode, "orig_chars": orig_chars, "comp_chars": orig_chars, "saved_pct": 0.0, "engine": "python"}
    prefix = "CVMSPANA"
    while prefix in text:
        prefix += "X"
    spans: list[str] = []

    def _mask(m: re.Match[str]) -> str:
        idx = len(spans)
        spans.append(m.group(0))
        return f"{prefix}{idx}Z"

    masked = _SPAN_RE.sub(_mask, text)
    drop_set = _CAVEMAN_DROP_LITE if mode == "lite" else (_CAVEMAN_DROP_ULTRA if mode == "ultra" else _CAVEMAN_DROP_FULL)

    out_lines: list[str] = []
    prev_blank = False
    for raw_line in masked.splitlines():
        indent_len = len(raw_line) - len(raw_line.lstrip(" \t"))
        indent = raw_line[:indent_len]
        body = raw_line[indent_len:]
        if body.startswith(("|---", "```")):
            out_lines.append(raw_line)
            prev_blank = False
            continue
        for pat, rep in _CAVEMAN_PHRASES:
            body = pat.sub(rep, body)
        tokens = re.split(r"(\s+)", body)
        kept: list[str] = []
        plain_words = [t for t in tokens if t and not t.isspace()]
        wpos = 0
        for tok in tokens:
            if not tok or tok.isspace():
                kept.append(tok)
                continue
            prev = plain_words[wpos - 1] if wpos > 0 else ""
            nxt = plain_words[wpos + 1] if wpos + 1 < len(plain_words) else ""
            wpos += 1
            if prefix in tok:
                kept.append(tok)
                continue
            low = tok.lower()
            if tok == "A":
                at_sent_start = (wpos == 1) or prev.endswith((".", "!", "?", ":"))
                if not (at_sent_start and nxt and nxt[0].islower()):
                    kept.append(tok)
                    continue
            if tok.isalpha() and low not in _CAVEMAN_PROTECTED_WORDS and low in drop_set:
                continue
            if mode == "ultra" and low in ("will", "would", "could", "should", "can") and nxt.lower() not in ("not", "never", "only"):
                continue
            kept.append(tok)
        clean_body = re.sub(r" {2,}", " ", "".join(kept)).strip()
        clean_body = re.sub(r" +([,.;:)])", r"\1", clean_body)
        if not clean_body:
            if not prev_blank and out_lines:
                out_lines.append("")
            prev_blank = True
        else:
            out_lines.append(f"{indent}{clean_body}")
            prev_blank = False
    while out_lines and not out_lines[-1]:
        out_lines.pop()

    restored = "\n".join(out_lines)
    for idx, val in enumerate(spans):
        restored = restored.replace(f"{prefix}{idx}Z", val, 1)

    comp_chars = len(restored)
    saved_pct = round(((orig_chars - comp_chars) / orig_chars) * 100.0, 1) if orig_chars else 0.0
    return restored, {
        "mode": mode,
        "orig_chars": orig_chars,
        "comp_chars": comp_chars,
        "saved_pct": saved_pct,
        "preserved_spans": len(spans),
        "engine": "python",
    }


def caveman_compress_text(text: str, *, mode: str | None = None) -> tuple[str, dict[str, Any]]:
    """Compress AI-to-AI plans/prompts using Caveman rules (Rust fast-path + Python fallback)."""
    eff_mode = str(mode or os.environ.get("AGENTRIG_CAVEMAN_MODE", "full") or "full").strip().lower()
    if eff_mode == "off":
        n = len(text)
        return text, {"mode": "off", "orig_chars": n, "comp_chars": n, "saved_pct": 0.0, "engine": "off"}
    if eff_mode not in ("lite", "full", "ultra"):
        eff_mode = "full"
    kit = _find_kit_bin()
    if kit is not None:
        try:
            proc = subprocess.run(
                [str(kit), "caveman", "--mode", eff_mode, "--json"],
                input=text,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if isinstance(data, dict) and isinstance(data.get("text"), str):
                    st = dict(data.get("stats") or {})
                    st["engine"] = "rust"
                    return data["text"], st
        except Exception:  # noqa: BLE001
            pass
    return _caveman_compress_py(text, mode=eff_mode)


@dataclass(frozen=True)
class HandoffDecision:
    reason: str
    confidence: float
    target: str = "planner"  # "planner" | "local_worker"


def _strip_reasoning(raw: str) -> str:
    txt = str(raw or "").strip()
    txt = re.sub(r"<think>.*?</think>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", txt, flags=re.S | re.I)
    return re.sub(r"\n{3,}", "\n\n", txt).strip()


def _max_local_plan_chars() -> int:
    try:
        ctx = int(os.environ.get("AGENTRIG_LLAMACPP_CTX", "4096") or 4096)
    except ValueError:
        ctx = 4096
    # Reserve ~55% of context window for system + output completion; ~3.5 chars/token
    return max(3200, min(14000, int(ctx * 0.45 * 3.5)))


def _call_external_scorer(
    scorer_url: str,
    user_text: str,
    plan_text: str,
    worker_desc: str,
    timeout_s: float = 5.0,
) -> HandoffDecision | None:
    """Optional NeuralSplice-compatible `/v1/systemone` decision scorer hook."""
    payload = {
        "state": {"messages": [{"role": "user", "content": user_text[:4000]}], "plan": plan_text[:6000]},
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Which model can reliably implement this plan?",
                "criteria": {
                    "planner": "Keep on Cloud Reasoner if the plan is incomplete or needs further reasoning.",
                    "local_worker": worker_desc,
                },
            }
        },
    }
    try:
        req = urllib.request.Request(
            scorer_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        ans = (data.get("answers") or {}).get("route") or data
        choice = str(ans.get("choice") or "planner")
        conf = float(ans.get("confidence") or 0.0)
        if choice not in ("planner", "local_worker"):
            return HandoffDecision("unknown_worker", conf, "planner")
        return HandoffDecision(
            "delegated" if choice == "local_worker" else "keep_planner",
            max(0.0, min(1.0, conf)),
            choice,
        )
    except Exception:
        return None


def score_plan_for_local_worker(
    plan_text: str,
    *,
    output_kind: str = "json",
    threshold: float = 0.75,
    max_plan_chars: int | None = None,
) -> HandoffDecision:
    """Deterministic NeuralSplice-style gate deciding whether the Local Worker can
    execute the Cloud Reasoner's plan cleanly without re-planning.
    """
    cleaned = _strip_reasoning(plan_text)
    if len(cleaned) < 24:
        return HandoffDecision("plan_too_short", 0.0, "planner")

    budget = max_plan_chars if max_plan_chars is not None else _max_local_plan_chars()
    if len(cleaned) > budget:
        return HandoffDecision("plan_exceeds_local_ctx", 0.35, "planner")

    # Detect obvious truncated plan (unclosed code fence or dangling brace/colon at EOF)
    if cleaned.count("```") % 2 == 1:
        return HandoffDecision("plan_truncated_fence", 0.25, "planner")
    if cleaned.endswith((",", ":", "(", "[", "{", "\\")):
        return HandoffDecision("plan_truncated_tail", 0.30, "planner")

    score = 0.85
    if output_kind in ("json", "blueprint_json"):
        # Structured hints (parts, coordinates, bullets, key: value, or JSON snippet) raise confidence
        if any(tok in cleaned for tok in ("{", "part", "at", "primitive", "fix", "step", "- ", "1.")):
            score = 0.92
    elif output_kind == "python":
        if any(tok in cleaned for tok in ("def ", "import ", "part", "edit", "1.", "- ")):
            score = 0.90
    if score < threshold:
        return HandoffDecision("low_confidence", score, "planner")
    return HandoffDecision("delegated", score, "local_worker")


def default_validator(output_kind: str) -> Callable[[str], bool]:
    kind = str(output_kind or "json").strip().lower()
    if kind in ("json", "blueprint_json"):
        def _ok_json(text: str) -> bool:
            txt = _strip_reasoning(text)
            if txt.startswith("```"):
                parts = txt.split("```")
                if len(parts) >= 2:
                    c = parts[1].strip()
                    if c.lower().startswith(("json", "yaml", "yml")):
                        c = c.split("\n", 1)[1].strip() if "\n" in c else ""
                    txt = c
            try:
                obj = json.loads(txt)
                return isinstance(obj, dict)
            except Exception:
                return False
        return _ok_json
    if kind == "python":
        def _ok_py(text: str) -> bool:
            txt = _strip_reasoning(text)
            if "```" in txt:
                parts = txt.split("```")
                for c in parts[1::2]:
                    body = c.split("\n", 1)[1].strip() if "\n" in c and c.lstrip().startswith(("python", "py")) else c.strip()
                    if body:
                        txt = body
                        break
            try:
                ast.parse(txt)
                return bool(txt.strip())
            except SyntaxError:
                return False
        return _ok_py
    return lambda text: bool(_strip_reasoning(text))


class CloudLocalHandoff:
    """Plan once on Cloud Reasoner, gate cleanly, execute once on Local Worker.

    Falls back to direct Cloud Reasoner execution if the gate rejects the plan,
    the local endpoint is unavailable, or deterministic validation fails.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.75,
        plan_tokens: int = 1536,
        worker_tokens: int = 3072,
        scorer_url: str | None = None,
    ) -> None:
        self.threshold = threshold
        self.plan_tokens = plan_tokens
        self.worker_tokens = worker_tokens
        self.scorer_url = scorer_url or (os.environ.get("AGENTRIG_HANDOFF_SCORER_URL") or "").strip() or None

    def execute(
        self,
        *,
        planner: Any,
        local_worker: Any | None,
        task_prompt: str,
        output_kind: str = "json",
        schema_hint: str = "",
        planner_system: str = "",
        worker_tokens: int | None = None,
        validate_fn: Callable[[str], bool] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Execute Cloud Reasoning -> Gate -> Local Worker (with Cloud Fallback)."""
        started = time.perf_counter()
        stages: list[dict[str, Any]] = []
        validator = validate_fn or default_validator(output_kind)
        kind = str(output_kind or "json").strip().lower()
        eff_worker_tokens = int(worker_tokens or self.worker_tokens)
        if local_worker is None:
            decision = HandoffDecision("no_local_worker", 0.0, "planner")
        else:
            # Stage 1: Cloud Reasoning Plan (plan only, not bulky boilerplate)
            plan_sys = (
                (planner_system.strip() + "\n\n") if planner_system.strip() else ""
            ) + (
                "ROLE: Cloud Reasoner & Architect. Write ONLY a terse Caveman-dense "
                "implementation plan (drop articles/filler; KEEP exact part names, "
                "coordinates, sizes, rotations, materials, primitives, and negations verbatim) "
                "so a compact local worker model can serialize the final deliverable cleanly."
            )
            plan_req = (
                f"{task_prompt.strip()}\n\n"
                "Write ONLY the concise concrete implementation plan (not the final file)."
            )
            t0 = time.perf_counter()
            plan_raw = ""
            plan_err = ""
            try:
                plan_raw = planner.complete(
                    [{"role": "system", "content": plan_sys}, {"role": "user", "content": plan_req}],
                    max_tokens=self.plan_tokens,
                    temperature=0.2,
                )
            except Exception as exc:  # noqa: BLE001
                plan_err = f"{type(exc).__name__}: {str(exc)[:140]}"
            stages.append({
                "stage": "cloud_plan",
                "model": getattr(planner, "model", "planner"),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "failed": bool(plan_err),
                **({"error": plan_err} if plan_err else {}),
            })
            plan_raw_clean = _strip_reasoning(plan_raw)
            plan_txt, plan_comp_stats = caveman_compress_text(plan_raw_clean)
            if stages:
                stages[-1]["caveman"] = plan_comp_stats

            # Stage 2: Gate / Scorer
            if plan_err or not plan_txt:
                decision = HandoffDecision("plan_failed", 0.0, "planner")
            else:
                decision = None
                if self.scorer_url:
                    wdesc = f"Local worker {getattr(local_worker, 'model', 'local')} executing strict {kind}"
                    ext = _call_external_scorer(self.scorer_url, task_prompt, plan_txt, wdesc)
                    if ext is not None:
                        if ext.target == "local_worker" and ext.confidence < self.threshold:
                            decision = HandoffDecision("low_confidence", ext.confidence, "planner")
                        else:
                            decision = ext
                if decision is None:
                    decision = score_plan_for_local_worker(
                        plan_txt, output_kind=kind, threshold=self.threshold
                    )

            # Stage 3: Execute on Local Worker if admitted
            if decision.target == "local_worker":
                worker_sys = build_local_worker_system(kind, schema_hint=schema_hint)
                trimmed_task = task_prompt.strip()
                if len(trimmed_task) > 5500:
                    trimmed_task = trimmed_task[:5500] + "\n... [task context trimmed for local 4k ctx]"
                worker_user = (
                    f"Original Task Summary:\n{trimmed_task}\n\n"
                    f"Cloud Implementation Plan (FOLLOW VERBATIM):\n{plan_txt}\n\n"
                    f"Implement the Cloud Implementation Plan literally and emit ONLY the final {kind} output."
                )
                w_msgs = [
                    {"role": "system", "content": worker_sys},
                    {"role": "user", "content": worker_user},
                ]
                t1 = time.perf_counter()
                w_out = ""
                w_err = ""
                try:
                    kwargs: dict[str, Any] = {
                        "max_tokens": min(eff_worker_tokens, 3072),
                        "temperature": 0.05,
                        "thinking": False,
                    }
                    if kind in ("json", "blueprint_json"):
                        kwargs["response_format"] = {"type": "json_object"}
                    try:
                        w_out = local_worker.complete(w_msgs, **kwargs)
                    except TypeError:
                        kwargs.pop("thinking", None)
                        kwargs.pop("response_format", None)
                        w_out = local_worker.complete(w_msgs, **kwargs)
                except Exception as exc:  # noqa: BLE001
                    w_err = f"{type(exc).__name__}: {str(exc)[:140]}"
                w_clean = _strip_reasoning(w_out)
                ok_valid = (not w_err) and bool(w_clean) and bool(validator(w_clean))
                stages.append({
                    "stage": "local_worker",
                    "model": getattr(local_worker, "model", "local_worker"),
                    "latency_ms": round((time.perf_counter() - t1) * 1000.0, 1),
                    "failed": not ok_valid,
                    **({"error": w_err or "validation_failed"} if not ok_valid else {}),
                })
                if ok_valid:
                    meta = {
                        "target": "local_worker",
                        "reason": decision.reason,
                        "confidence": decision.confidence,
                        "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
                        "plan_caveman": plan_comp_stats,
                        "stages": stages,
                    }
                    return w_clean, meta
                decision = HandoffDecision("worker_failed", decision.confidence, "planner")

        # Stage 4: Direct Cloud Fallback
        fb_msgs: list[dict[str, Any]] = []
        if planner_system.strip():
            fb_msgs.append({"role": "system", "content": planner_system.strip()})
        fb_msgs.append({"role": "user", "content": task_prompt.strip()})
        t2 = time.perf_counter()
        fb_kwargs: dict[str, Any] = {"max_tokens": eff_worker_tokens}
        if kind in ("json", "blueprint_json"):
            fb_kwargs["response_format"] = {"type": "json_object"}
        try:
            fb_out = planner.complete(fb_msgs, **fb_kwargs)
        except TypeError:
            fb_kwargs.pop("response_format", None)
            fb_out = planner.complete(fb_msgs, **fb_kwargs)
        stages.append({
            "stage": "cloud_fallback",
            "model": getattr(planner, "model", "planner"),
            "latency_ms": round((time.perf_counter() - t2) * 1000.0, 1),
            "failed": False,
        })
        meta = {
            "target": "planner",
            "reason": decision.reason,
            "confidence": decision.confidence,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "stages": stages,
        }
        return _strip_reasoning(fb_out), meta


def handoff_reason_then_local(
    *,
    planner: Any,
    local_worker: Any | None,
    task_prompt: str,
    output_kind: str = "json",
    schema_hint: str = "",
    planner_system: str = "",
    plan_tokens: int = 1536,
    worker_tokens: int = 3072,
    validate_fn: Callable[[str], bool] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Convenience entrypoint for Cloud-Reasoner -> Local-Worker execution."""
    router = CloudLocalHandoff(plan_tokens=plan_tokens, worker_tokens=worker_tokens)
    return router.execute(
        planner=planner,
        local_worker=local_worker,
        task_prompt=task_prompt,
        output_kind=output_kind,
        schema_hint=schema_hint,
        planner_system=planner_system,
        worker_tokens=worker_tokens,
        validate_fn=validate_fn,
    )
