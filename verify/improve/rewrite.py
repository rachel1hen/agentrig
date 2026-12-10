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

import ast
import os
import re
from pathlib import Path

from providers import ProviderError, TextModel

ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY = ROOT / "recipes" / "registry.yml"
SKILL_DOC = ROOT / "docs" / "agentrig" / "SKILL.md"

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


def skill_craft_context(skill_doc: Path | None = None, skill_state: Path | None = None,
                        extra_lessons: str = "") -> str:
    """Compact generic craft rules (SKILL.md) + accumulated lessons (skills/state.yml)."""
    import yaml

    chunks: list[str] = []
    sdoc = skill_doc or SKILL_DOC
    if sdoc.exists():
        txt = sdoc.read_text(encoding="utf-8", errors="replace")
        marker = "## Authoring Paid-Asset Quality 3D Models"
        end_marker = "## Recipe Contract"
        if marker in txt:
            section = txt.split(marker, 1)[1]
            if end_marker in section:
                section = section.split(end_marker, 1)[0]
            chunks.append("3D craft & modeling contract (from SKILL.md):\n" + section.strip()[:2200])

    state_file = skill_state
    if state_file is None and os.environ.get("AGENTRIG_SKILL_STATE"):
        state_file = Path(os.environ["AGENTRIG_SKILL_STATE"])
    if state_file is None:
        default_state = ROOT / "skills" / "state.yml"
        if default_state.exists():
            state_file = default_state
    lessons: list[str] = []
    if state_file is not None and state_file.exists():
        try:
            st = yaml.safe_load(state_file.read_text(encoding="utf-8")) or {}
            lessons = [str(l) for l in (st.get("lessons") or [])[-12:] if l]
        except Exception:  # noqa: BLE001
            lessons = []
    if extra_lessons:
        for ln in extra_lessons.splitlines():
            s = ln.lstrip("- ").strip()
            if s and s not in lessons:
                lessons.append(s)
    if lessons:
        chunks.append("Proven craft lessons learned across prior assets:\n"
                      + "\n".join(f"- {l}" for l in lessons[-12:]))
    return "\n\n".join(chunks)


def required_tokens(manifest: dict, base_text: str = "") -> list[str]:
    """Operators a rewrite must keep or it is not the same asset/rig any more."""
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
    if not tokens and "pack_clips(" in base_text:
        tokens.append("pack_clips(")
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
                r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*"
                r"(?:assembly|load|skeleton|biped_rig|quadruped_rig|rig_from_parts|"
                r"part_[a-z_]+|[A-Za-z_][A-Za-z0-9_]*\s*$)",
                line,
            ) or line.lstrip().startswith(("assembly(", "load(", "skeleton(", "pack =", "hero =", "horse =")):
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


def judge_feedback(failures: list[dict], defects: list[dict] | None = None) -> str:
    lines: list[str] = []
    for f in failures:
        got = f.get("got")
        got_s = f" (model answered: {got!r})" if got else ""
        lines.append(f"- {f.get('id')}: expected {f.get('want')!r}{got_s}")
    for d in (defects or []):
        sev = d.get("severity", "minor")
        part = d.get("part", "asset")
        issue = d.get("issue", "")
        hint = f" (hint: {d['fix_hint']})" if d.get("fix_hint") else ""
        lines.append(f"- [{sev}] {part}: {issue}{hint}")
    if not lines:
        return "(no judge mismatches — improve silhouette, attachment, and visual craft)"
    return "\n".join(lines)


def build_prompt(pack_text: str, manifest: dict, failures: list[dict],
                 *, defects: list[dict] | None = None,
                 repair_error: str | None = None, notes: list[str] | None = None,
                 skill_lessons: str = "") -> str:
    required = required_tokens(manifest, pack_text)
    parts = [
        "Current pack script:",
        "```",
        pack_text,
        "```",
        "",
        f"Recipe: {manifest.get('id')} (rig: {manifest.get('rig')}).",
        "Visual judge & attachment feedback:",
        judge_feedback(failures, defects=defects),
    ]
    if required:
        parts.append("Required operators you MUST keep verbatim: " + ", ".join(required))
    if notes:
        parts += ["", "The decision model's observations:"] + [f"- {n}" for n in notes]
    if repair_error:
        parts += ["", "Your previous reply was rejected by the engine with this error. "
                      "Fix exactly that and re-emit the whole script:", repair_error]
    craft = skill_craft_context(extra_lessons=skill_lessons)
    if craft:
        parts += ["", craft]
    parts += ["", "Engine constraints that hold for this repo (each cost a failed run):",
              registry_constraints()]
    return "\n".join(parts)


def propose(pack_text: str, manifest: dict, failures: list[dict], model: TextModel,
            *, defects: list[dict] | None = None,
            notes: list[str] | None = None,
            repair_error: str | None = None,
            skill_lessons: str = "") -> tuple[str | None, str]:
    """One rewrite. Returns (script_or_None, why).

    The caller owns retries: it knows the engine's error, which is the only
    feedback a repair pass can act on, and it must not spend a second model call
    on a variant the engine would have rejected anyway.
    """
    required = required_tokens(manifest, pack_text)
    try:
        reply = model.complete([
            {"role": "system", "content": DEFAULT_SYSTEM},
            {"role": "user", "content": build_prompt(
                pack_text, manifest, failures, defects=defects,
                repair_error=repair_error, notes=notes, skill_lessons=skill_lessons)},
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


MESH_SYSTEM = """You edit Python `mesh.py` sculpting scripts built with `verify/meshkit`.
Rules:
- Reply with ONLY the complete revised Python script. No markdown fences or prose outside Python.
- Keep `ROOT` auto-discovery (`verify/meshkit`), CLI `--out`, `write_glb(asm, out_path)`, and canonical bone/joint anchor positions intact so rigging & skinning continue to match.
- Coordinate system: right-handed Z-up meters, `+X` forward, `+Y` left, `-Y` right, `Z = 0` ground.
- Facing contract: `extrude_poly` front is `+Z_local`. Under `rot=(90, 0, rz)`, `+Z_local` faces `(+sin(rz), -cos(rz), 0)` — keep directional plates/emblems/front details facing outward with mounting grips/fasteners behind.
- Fix any reported visual, facing, clipping, contrast, silhouette, or proportion defect decisively while preserving clean multi-part PBR craftsmanship (Primary -> Secondary -> Tertiary detail layering).
"""


def parse_python(text: str) -> str:
    """Extract Python code from an LLM reply and leave out conversational preamble."""
    raw = (text or "").strip()
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", raw, re.S)
    if blocks:
        return max(blocks, key=len).strip()
    lines = raw.splitlines()
    start = 0
    for i, line in enumerate(lines):
        if line.lstrip().startswith(('"""', "from __future__", "import ", "def ")):
            start = i
            break
    return "\n".join(lines[start:]).strip()


def build_mesh_prompt(mesh_text: str, pack_text: str, manifest: dict,
                      failures: list[dict], *, defects: list[dict] | None = None,
                      notes: list[str] | None = None,
                      repair_error: str | None = None,
                      skill_lessons: str = "") -> str:
    parts = [
        f"Recipe: {manifest.get('id')} (`mesh_script`: {manifest.get('mesh_script')}).",
        "Current mesh.py:",
        "```python",
        mesh_text,
        "```",
        "",
        "Companion BoneDry .bd script (read-only context for bone & socket coordinates):",
        "```",
        pack_text,
        "```",
        "",
        "Visual judge & attachment feedback:",
        judge_feedback(failures, defects=defects),
    ]
    if notes:
        parts += ["", "Decision model observations:"] + [f"- {n}" for n in notes]
    if repair_error:
        parts += ["", "Previous mesh.py failed with this error — fix it cleanly:", repair_error]
    craft = skill_craft_context(extra_lessons=skill_lessons)
    if craft:
        parts += ["", craft]
    parts += ["", "Engine & meshkit spatial constraints:", registry_constraints()]
    return "\n".join(parts)


def propose_mesh(mesh_text: str, pack_text: str, manifest: dict, failures: list[dict],
                 model: TextModel, *, defects: list[dict] | None = None,
                 notes: list[str] | None = None,
                 repair_error: str | None = None,
                 skill_lessons: str = "") -> tuple[str | None, str]:
    """Propose one Python mesh.py improvement; validates syntax and required entry points."""
    try:
        reply = model.complete([
            {"role": "system", "content": MESH_SYSTEM},
            {"role": "user", "content": build_mesh_prompt(
                mesh_text, pack_text, manifest, failures,
                defects=defects, notes=notes, repair_error=repair_error,
                skill_lessons=skill_lessons)},
        ], max_tokens=4096)
    except ProviderError as e:
        return None, f"model unreachable: {e}"
    code = parse_python(reply)
    if len(code.splitlines()) < 20:
        return None, f"reply too short to be mesh.py ({len(code.splitlines())} lines)"
    for tok in ("write_glb", "def main"):
        if tok not in code:
            return None, f"reply dropped required symbol {tok!r}"
    try:
        ast.parse(code)
    except SyntaxError as e:
        return None, f"python syntax error: {e.msg} (line {e.lineno})"
    if code.strip() == mesh_text.strip():
        return None, "reply is identical to current mesh.py"
    return code, "ok"