"""NVIDIA text-model rewrites of a pack script.

The model sees the current script, the judge questions it is failing, and the
engine constraints recorded in recipes/registry.yml — so it cannot re-propose a
pattern the probe experiments already killed (equip() with a custom part,
part_* on a rig, cross-rig joints, untagged walk generators).

Retries are cheap here and expensive on the judge side, because the engine
validates every rewrite: --strict --deny-warnings plus the structural gate, or it
never reaches a model that costs an image call. One repair retry feeds the
engine's own error back in.
"""

from __future__ import annotations

import re
from pathlib import Path

from providers import ProviderError, TextModel

ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY = ROOT / "recipes" / "registry.yml"

DEFAULT_SYSTEM = """You edit AgentRig pack scripts written in the BoneDry .bd rigging DSL.
Rules:
- Reply with ONLY the complete revised script. No prose, no explanation, no markdown fences.
- BoneDry-Pipe syntax: chain every operator with `|` (never `.op()`), always put a leading zero on floats (`0.5`, never `.5`), and NEVER emit `{...}`, `@`, `...` placeholders, or prose outside `//` comments.
- Keep EVERY required structural operator verbatim (such as skeleton(), bind_skin(), rig_from_parts(), bone(), pack_clips(), state_machine()) and keep all existing clips.
- If judge checks are failing, fix those visual issues decisively (larger silhouette contrast, richer armor/mane/saddle detail).
- If all judge checks already pass, upgrade visual craft and richness so this version beats the baseline in a blind A/B comparison (stronger hero silhouette, extra armor/tack detail parts cleanly jointed or bound, dynamic cape/hair/weapon proportions) while keeping strict lint clean.
"""


def registry_constraints(path: Path | None = None) -> str:
    """The engine constraints this repo learned by running it, as prompt context."""
    import yaml

    path = path or REGISTRY
    if not path.exists():
        return "(registry not found)"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    lines = []
    for c in raw.get("constraints") or []:
        for key, text in c.items():
            lines.append(f"- {key}: {str(text).strip()}")
    return "\n".join(lines)


def required_tokens(manifest: dict) -> list[str]:
    """Operators a rewrite must keep or it is not the same rig any more."""
    rig = str(manifest.get("rig", "")).lower()
    tokens = []
    if "rig_from_parts" in rig:
        tokens.append("rig_from_parts")
    elif "skeleton" in rig:
        tokens += ["skeleton(", "bind_skin"]
    if "biped_rig" in rig:
        tokens.append("biped_rig")
    if "quadruped_rig" in rig:
        tokens.append("quadruped_rig")
    return tokens


def parse_script(text: str) -> str:
    """Take the script out of a model reply, fences and reasoning and all.

    The owner's Step-5 is a reasoner that emits its chain of thought as ordinary
    `content` even when instructed not to: a one-word probe answered "The user
    wants me to rep...". A fenced block is taken when present; otherwise the
    reply is cut at the first line that is actually a pack script, which is a
    top-level assignment — so a reasoning preamble cannot end up inside the
    script we hand the engine.
    """
    text = (text or "").strip()
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", text, re.S)
    if blocks:
        script = max(blocks, key=len).strip()
    else:
        lines = text.splitlines()
        start = 0
        for i, line in enumerate(lines):
            if re.match(
                r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*(?:assembly|load|[A-Za-z_][A-Za-z0-9_]*\s*$)",
                line,
            ) or line.lstrip().startswith(("assembly(", "load(", "pack =", "hero =", "horse =")):
                start = i
                break
        script = "\n".join(lines[start:]).strip()

    # Drop trailing LLM commentary after the last DSL statement (e.g. after `| lint(...)`).
    out_lines = script.splitlines()
    last_code = len(out_lines)
    for j in range(len(out_lines) - 1, -1, -1):
        s = out_lines[j].strip()
        if not s or s.startswith("//"):
            continue
        if (
            s.startswith("|")
            or s.endswith((")", "]"))
            or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", s)
        ):
            last_code = j + 1
            break
    script = "\n".join(out_lines[:last_code]).strip()

    # BoneDry's lexer rejects leading-dot floats like `.5` or `-.5` outside strings;
    # normalize only numeric tokens outside quotes/comments (`= .5`, `(.5`, `, .5`, `-.5`).
    fixed_lines: list[str] = []
    for ln in script.splitlines():
        if ln.lstrip().startswith("//"):
            fixed_lines.append(ln)
            continue
        parts = re.split(r'("(?:[^"\\]|\\.)*")', ln)
        for idx in range(0, len(parts), 2):
            parts[idx] = re.sub(r"(?<![\dA-Za-z_])\.(\d+)", r"0.\1", parts[idx])
        fixed_lines.append("".join(parts))
    return "\n".join(fixed_lines)


def judge_feedback(failures: list[dict]) -> str:
    if not failures:
        return "(no judge mismatches — improve what you judge weakest and say nothing else)"
    lines = []
    for f in failures:
        got = f.get("got")
        got_s = f" (model answered: {got!r})" if got else ""
        lines.append(f"- {f.get('id')}: expected {f.get('want')!r}{got_s}")
    return "\n".join(lines)


def build_prompt(pack_text: str, manifest: dict, failures: list[dict],
                 *, repair_error: str | None = None, notes: list[str] | None = None) -> str:
    required = required_tokens(manifest)
    parts = [
        "Current pack script:",
        "```",
        pack_text,
        "```",
        "",
        f"Recipe: {manifest.get('id')} (rig: {manifest.get('rig')}).",
        "The vision judge is failing these questions about the render:",
        judge_feedback(failures),
    ]
    if required:
        parts.append("Required operators you MUST keep verbatim: " + ", ".join(required))
    if notes:
        parts += ["", "The decision model's observations:"] + [f"- {n}" for n in notes]
    if repair_error:
        parts += ["", "Your previous reply was rejected by the engine with this error. "
                      "Fix exactly that and re-emit the whole script:", repair_error]
    parts += ["", "Engine constraints that hold for this repo (each cost a failed run):",
              registry_constraints()]
    return "\n".join(parts)


def propose(pack_text: str, manifest: dict, failures: list[dict], model: TextModel,
            *, notes: list[str] | None = None,
            repair_error: str | None = None) -> tuple[str | None, str]:
    """One rewrite. Returns (script_or_None, why).

    The caller owns retries: it knows the engine's error, which is the only
    feedback a repair pass can act on, and it must not spend a second model call
    on a variant the engine would have rejected anyway.
    """
    required = required_tokens(manifest)
    try:
        reply = model.complete([
            {"role": "system", "content": DEFAULT_SYSTEM},
            {"role": "user", "content": build_prompt(
                pack_text, manifest, failures, repair_error=repair_error, notes=notes)},
        ], max_tokens=4096)
    except ProviderError as e:
        return None, f"model unreachable: {e}"
    script = parse_script(reply)
    if len(script.splitlines()) < 5:
        return None, f"reply too short to be a pack script ({len(script.splitlines())} lines)"
    missing = [t for t in required if t not in script]
    if missing:
        return None, f"reply dropped required operators {missing}"
    if script.strip() == pack_text.strip():
        return None, "reply is identical to the current script"
    return script, "ok"