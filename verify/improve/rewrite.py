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

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import perf_log  # noqa: E402
import sandbox_exec  # noqa: E402
from providers import ProviderError, TextModel

ROOT = Path(__file__).resolve().parent.parent.parent
REGISTRY = ROOT / "recipes" / "registry.yml"
SKILL_DOC = ROOT / "docs" / "agentrig" / "SKILL.md"

DEFAULT_SYSTEM = """You edit generic AgentRig game & animation asset configurations cleanly."""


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


MICRO_CRAFT_CARD = """Compact craft & 5-stage workflow card (1B-1T safe):
- 5-Stage Creation Order: (1) Understand appearance & save `design_spec.yml` checkpoints -> (2) Build & review bare `skeleton_blueprint.yml` end-to-end (audit + critic + turnaround render + vision) -> (3) Wrap sculpted mesh volumes locked to approved skeleton anchors -> (4) Polish skin, tone, and PBR material contrast without shifting geometry -> (5) Compare final renders against every Stage-1 saved point and repair misses.
- Syntax: valid agentrig-kit YAML/JSON Blueprint (`version`, `asset`, `materials`, `parts`) or clean Python `meshkit` module.
- Space: Z-up meters, `+X` forward, `+Y` left, `-Y` right, `Z = 0` ground, positive `+Z_local` limb sockets.
- Euler XYZ (`R=Rz*Ry*Rx`) for local `+Z` (`loft`/`cone`/`capsule`/`lathe`): UP `+Z`=[0,0,0], DOWN `-Z`=[0,180,0], FORWARD `+X`=[0,90,0], BACKWARD `-X`=[0,-90,0] (tails/exhausts!), OUTWARD LEFT `+Y`=[-90,0,0] (wings/arms/fins!).
- Skeleton & silhouette: lift legged torsos off ground (`torso_bottom_z >= 0.25*H`), upright biped shoulders are wider along Y than chest depth X while horizontal creatures are longer along X than Y, use `extrude_poly`/`beveled_box` for flat membranes/fins (NEVER `lathe`), and set `mirror_y: true` ONLY on left (`+Y`) parts."""


@perf_log.timed("knowledge")
def skill_craft_context(skill_doc: Path | None = None, skill_state: Path | None = None,
                        extra_lessons: str = "", rig_family: str = "",
                        compact: bool = False) -> str:
    """Compact generic craft rules (SKILL.md) + evolved cross-asset archetypes/part rules (skills/state.yml).

    When ``compact=True`` (used for local CPU GGUF models), trims verbose prose so prompts stay
    fast on CPU prefill while keeping MICRO_CRAFT_CARD, the Euler axis table, and recent lessons.
    """
    import yaml
    import skill_state as sk

    chunks: list[str] = [MICRO_CRAFT_CARD]
    sdoc = skill_doc or SKILL_DOC
    if sdoc.exists():
        txt = sdoc.read_text(encoding="utf-8", errors="replace")
        marker = "## Authoring Paid-Asset Quality 3D Models"
        if marker in txt:
            section = txt.split(marker, 1)[1]
            for end_marker in ("## Rust Companion", "## Recipe Contract"):
                if end_marker in section:
                    section = section.split(end_marker, 1)[0]
                    break
            sec_limit = 2200 if compact else 7500
            chunks.append("3D craft & modeling contract (from SKILL.md):\n" + section.strip()[:sec_limit])
        if not compact:
            evolved = sk.extract_evolved_section(txt)
            if evolved:
                chunks.append("Evolved cross-asset field knowledge (from SKILL.md):\n" + evolved[:2000])

    state_file = skill_state
    if state_file is None and os.environ.get("AGENTRIG_SKILL_STATE"):
        state_file = Path(os.environ["AGENTRIG_SKILL_STATE"])
    if state_file is None:
        default_state = ROOT / "skills" / "state.yml"
        if default_state.exists():
            state_file = default_state

    lessons: list[str] = []
    st: dict = {}
    if state_file is not None and state_file.exists():
        try:
            st = yaml.safe_load(state_file.read_text(encoding="utf-8")) or {}
            lessons = [str(l) for l in (st.get("lessons") or [])[-12:] if l]
        except Exception:  # noqa: BLE001
            st = {}
            lessons = []

    if st and not compact:
        structured = sk.format_prompt_knowledge(st, rig_family=rig_family)
        if structured:
            chunks.append(structured)

    if extra_lessons:
        for ln in extra_lessons.splitlines():
            s = ln.lstrip("- ").strip()
            if s and s not in lessons:
                lessons.append(s)

    if lessons:
        max_l = 6 if compact else 12
        chunks.append("Proven craft lessons learned across prior assets:\n"
                      + "\n".join(f"- {l}" for l in lessons[-max_l:]))
    return "\n\n".join(chunks)


_SAFE_MESH_IMPORTS = frozenset({
    "__future__", "math", "sys", "os", "pathlib", "json", "argparse", "dataclasses",
    "typing", "itertools", "functools", "collections", "random", "copy",
    "re", "struct", "numpy", "verify", "meshkit", "mesh_common",
})
_FORBIDDEN_MESH_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "input",
})
_FORBIDDEN_OS_ATTRS = frozenset({
    "system", "popen", "spawnl", "spawnv", "execv", "execl", "fork",
    "kill", "remove", "unlink", "rmdir", "removedirs", "rename", "replace",
    "chmod", "chown", "environ", "putenv", "unsetenv",
})

def validate_mesh_python_ast(code: str) -> tuple[bool, str]:
    """Validate LLM-authored `mesh.py` via AST: enforce safe import allowlist, block shell/network/exec,
    and require a real `def main(...)` function plus a real `write_glb(...)` call (never comments).
    """
    try:
        tree = ast.parse(code or "")
    except SyntaxError as e:
        return False, f"syntax error: {e.msg} (line {e.lineno})"
    # Same first-pass filter the pipeline applies before it runs the script in the OS sandbox
    # (verify/sandbox_exec.py). It rejects the obvious; the sandbox is the control.
    ok_fp, why_fp = sandbox_exec.first_pass_filter(code, _SAFE_MESH_IMPORTS, extra_attrs=_FORBIDDEN_OS_ATTRS)
    if not ok_fp:
        return False, f"disallowed in LLM mesh script: {why_fp}"

    has_main = False
    has_write_glb_call = False

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            has_main = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = (alias.name or "").split(".", 1)[0]
                if root_mod not in _SAFE_MESH_IMPORTS:
                    return False, f"disallowed import `{alias.name}` in LLM mesh script"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod and mod not in _SAFE_MESH_IMPORTS:
                return False, f"disallowed import-from `{node.module}` in LLM mesh script"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id in _FORBIDDEN_MESH_CALLS:
                    return False, f"disallowed builtin call `{fn.id}()` in LLM mesh script"
                if fn.id == "write_glb":
                    has_write_glb_call = True
            elif isinstance(fn, ast.Attribute):
                if fn.attr == "write_glb":
                    has_write_glb_call = True
                if isinstance(fn.value, ast.Name) and fn.value.id == "os" and fn.attr in _FORBIDDEN_OS_ATTRS:
                    return False, f"disallowed os.{fn.attr} call in LLM mesh script"
                if fn.attr in ("system", "popen", "Popen", "check_output", "check_call"):
                    return False, f"disallowed process call `.{fn.attr}()` in LLM mesh script"
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "os" and node.attr == "environ":
                return False, "disallowed access to `os.environ` in LLM mesh script"

    if not has_main:
        return False, "missing real `def main(...)` function in AST"
    if not has_write_glb_call:
        return False, "missing real `write_glb(...)` call in AST"
    return True, "ok"


def judge_feedback(failures: list[dict], defects: list[dict] | None = None) -> str:
    lines: list[str] = []
    for f in failures:
        got = f.get("got")
        got_s = f" (model answered: {got!r})" if got else ""
        lines.append(f"- {f.get('id')}: expected {f.get('want')!r}{got_s}")
    for d in (defects or []):
        sev = d.get("severity", "minor")
        src_tag = d.get("source") or "visual"
        part = d.get("part", "asset")
        issue = d.get("issue", "")
        hint = f" -> FIX: {d['fix_hint']}" if d.get("fix_hint") else ""
        lines.append(f"- [{src_tag}/{sev}] {part}: {issue}{hint}")
    if not lines:
        return "(no judge mismatches — improve silhouette, attachment, and visual craft)"
    return "\n".join(lines)


MESH_SYSTEM = """You edit Python `mesh.py` sculpting scripts built with `verify/meshkit`.
Rules:
- Reply with ONLY the complete revised Python script. No markdown fences or prose outside Python.
- Keep `ROOT` auto-discovery (`verify/meshkit`), CLI `--out`, `write_glb(asm, out_path)`, and canonical bone/joint anchor positions intact so rigging & skinning continue to match.
- Coordinate system: right-handed Z-up meters, `+X` forward, `+Y` left, `-Y` right, `Z = 0` ground.
- Facing & Anchor contract: `extrude_poly` front is `+Z_local`. Under `rot=(90, 0, rz)`, `+Z_local` faces `(+sin(rz), -cos(rz), 0)` — keep directional plates/emblems/front details facing outward with mounting grips/fasteners behind. Remember `meshkit.cone(..., h=H, at=(x,y,z))` centers `at[2]` at midpoint `[z-H/2..z+H/2]`; use `loft()` from `z=0.0` for directional trunks, branches, poles, and wing spars anchored at one end.
- Fix EVERY reported `[kit_critic]`, `[socket]`, `[score_hint]`, and `[visual]` defect and `FIX:` hint decisively — each directly raises the numeric quality score. Generate crisp `>=512px` PBR maps (no blurry <=256px textures), use `crease_deg=35..55` (crease-aware Loop subdivision `subdiv_levels=1..2`, volume-preserving Taubin smoothing `smooth_passes=2..4`), and overlap child parts 5-10% (`gap <= 0.004m`, zero floating parts).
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
        if line.lstrip().startswith(('"""', "from ", "import ", "def ", "class ")):
            start = i
            break
    return "\n".join(lines[start:]).strip()


_PATCH_BLOCK_RE = re.compile(
    r"(?:<{3,7}\s*SEARCH[^\n]*\n)(.*?)(?:\n={3,7}[^\n]*\n)(.*?)(?:\n>{3,7}\s*REPLACE[^\n]*)",
    re.S,
)


def apply_python_patches(base_code: str, reply: str) -> tuple[str | None, list[str]]:
    """Apply one or more <<<SEARCH ... === ... >>>REPLACE surgical blocks onto `base_code`.

    Returns `(patched_code, notes)` when at least one hunk matches cleanly and modifies
    `base_code`, or `(None, [])` when `reply` does not contain applicable patch blocks.
    """
    raw = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", reply or "", flags=re.S | re.I)
    raw = re.sub(r"<think>.*?</think>", " ", raw, flags=re.S | re.I)
    blocks = _PATCH_BLOCK_RE.findall(raw)
    if not blocks:
        return None, []
    cur = base_code
    applied: list[str] = []
    for idx, (search_blk, replace_blk) in enumerate(blocks, 1):
        if not search_blk.strip():
            continue
        if search_blk in cur:
            cur = cur.replace(search_blk, replace_blk, 1)
            applied.append(f"hunk_{idx}")
            continue
        # Tolerant match: compare right-stripped lines so trailing spaces do not break a patch.
        cur_lines = cur.splitlines(keepends=True)
        s_lines = [ln.rstrip() for ln in search_blk.splitlines()]
        n = len(s_lines)
        matched_at = -1
        for start in range(0, len(cur_lines) - n + 1):
            if [cur_lines[start + k].rstrip() for k in range(n)] == s_lines:
                matched_at = start
                break
        if matched_at >= 0:
            rep_text = replace_blk
            if cur_lines[matched_at + n - 1].endswith("\n") and not rep_text.endswith("\n"):
                rep_text += "\n"
            cur = "".join(cur_lines[:matched_at]) + rep_text + "".join(cur_lines[matched_at + n:])
            applied.append(f"hunk_{idx}_ws")
    if not applied or cur.strip() == base_code.strip():
        return None, []
    return cur, applied


def build_mesh_prompt(mesh_text: str, pack_text: str, manifest: dict,
                      failures: list[dict], *, defects: list[dict] | None = None,
                      notes: list[str] | None = None,
                      repair_error: str | None = None,
                      skill_lessons: str = "",
                      part_directive: str = "") -> str:
    parts = [
        f"Recipe: {manifest.get('id')} (`mesh_script`: {manifest.get('mesh_script')}).",
        "Current mesh.py:",
        "```python",
        mesh_text,
        "```",
        "",
        *(
            ["Companion rig context:", "```", pack_text, "```"]
            if (pack_text or "").strip()
            else []
        ),
        "",
        "Visual judge & attachment feedback:",
        judge_feedback(failures, defects=defects),
    ]
    if part_directive:
        parts += ["", part_directive]
    if notes:
        parts += ["", "Technical Director / Decision Model Structural Guidance (apply EVERY directive below):"] + [f"- {n}" for n in notes]
    if repair_error:
        parts += ["", "Previous mesh.py failed with this error — fix it cleanly:", repair_error]
    craft = skill_craft_context(extra_lessons=skill_lessons, rig_family=str(manifest.get("rig") or str(manifest.get("id") or "").split("/")[0]))
    if craft:
        parts += ["", craft]
    if len(mesh_text) >= 4000 and not repair_error:
        parts += [
            "",
            "SURGICAL PART-EDIT MODE (RECOMMENDED for large mesh.py files):",
            "Instead of rewriting the entire file from scratch, you may reply with 1 to 4 targeted",
            "patch blocks editing ONLY the focus/weak parts while preserving all other parts intact:",
            "<<<SEARCH",
            "<exact existing lines from mesh.py>",
            "===",
            "<improved replacement lines with stronger silhouette/bevels/subdiv/detail>",
            ">>>REPLACE",
            "Or reply with the complete valid Python mesh.py if a structural rewrite is needed.",
        ]
    parts += ["", "Engine & meshkit spatial constraints:", registry_constraints()]
    return "\n".join(parts)


def propose_mesh(mesh_text: str, pack_text: str, manifest: dict, failures: list[dict],
                 model: TextModel, *, defects: list[dict] | None = None,
                 notes: list[str] | None = None,
                 repair_error: str | None = None,
                 skill_lessons: str = "",
                 part_directive: str = "",
                 rescue_models: list[TextModel] | None = None) -> tuple[str | None, str]:
    """Propose one Python mesh.py improvement; validates syntax and required entry points."""
    import providers as _prov

    fmt_pool = list(rescue_models or [model])
    py_hint = (
        f"Complete syntactically valid Python mesh.py script for `{manifest.get('id')}`. "
        "Must contain `def main` and `write_glb` and parse cleanly with Python `ast.parse`."
    )

    def _validate_py(raw_out: str) -> str | bool:
        c = parse_python(raw_out)
        if len(c.splitlines()) < 20:
            return False
        ok_ast, _ = validate_mesh_python_ast(c)
        if not ok_ast:
            return False
        return c

    reply = ""
    code = ""
    rescue_note = ""
    try:
        reply = model.complete([
            {"role": "system", "content": MESH_SYSTEM},
            {"role": "user", "content": build_mesh_prompt(
                mesh_text, pack_text, manifest, failures,
                defects=defects, notes=notes, repair_error=repair_error,
                skill_lessons=skill_lessons, part_directive=part_directive)},
        ], max_tokens=8192)
    except ProviderError as e:
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 80:
            rescued, _rsrc = _prov.rescue_and_format_output(
                partial, output_kind="python", schema_hint=py_hint,
                models=fmt_pool, exclude_model=model,
                context_label=f"improve_mesh:{manifest.get('id')}:timeout_rescue",
                validate_fn=_validate_py,
            )
            if rescued:
                code = rescued
                reply = rescued
                rescue_note = f" ({_rsrc})"
        if not reply:
            return None, f"model unreachable: {e}"

    if not code:
        patched, hunks = apply_python_patches(mesh_text, reply)
        if patched is not None:
            ok_patch, _ = validate_mesh_python_ast(patched)
            if ok_patch:
                code = patched
                rescue_note = f"{rescue_note} (surgical_patch:{len(hunks)})"
    if not code:
        code = parse_python(reply)
    invalid_reason = ""
    if len(code.splitlines()) < 20:
        invalid_reason = f"reply too short to be mesh.py ({len(code.splitlines())} lines)"
    else:
        ok_ast, ast_msg = validate_mesh_python_ast(code)
        if not ok_ast:
            invalid_reason = f"invalid/unsafe mesh.py: {ast_msg}"
    if invalid_reason and len((reply or "").strip()) >= 80:
        rescued, _rsrc = _prov.rescue_and_format_output(
            reply, output_kind="python", schema_hint=py_hint,
            models=fmt_pool, exclude_model=model,
            context_label=f"improve_mesh:{manifest.get('id')}:format_rescue",
            validate_fn=_validate_py,
        )
        if rescued:
            code = rescued
            rescue_note = f" ({_rsrc})"
            invalid_reason = ""
    if invalid_reason:
        return None, invalid_reason
    if code.strip() == mesh_text.strip():
        return None, "reply is identical to current mesh.py"
    return code, f"ok{rescue_note}"

BLUEPRINT_SYSTEM = """You are a 3D asset director improving a strict JSON blueprint for AgentRig's Rust `agentrig-kit` procedural sculptor.
STRICT OUTPUT FORMAT:
- Reply with ONLY one valid raw JSON object: {"version":1,"asset":{...},"materials":{...},"parts":[...]}.
- NO markdown fences (no ```), NO prose, NO commentary, NO comments, NO extra symbols before { or after }.
- Use double quotes on every JSON key and string; no trailing commas; numeric arrays only for vectors (e.g. [0.0, 0.0, 0.25]).
Rules:
- Keep `version: 1`, `asset`, `materials`, and `parts` valid according to the `agentrig-kit` schema.
- Build rich multi-part silhouettes using `loft` (with `flute_count`/`flute_amp` and `squareness`), `lathe`, `beveled_box`, `extrude_poly`, `capsule`, `sphere`, `cone`, `torus`, `mirror_y: true`, and `attach_to` anchors.
- SKELETON-FIRST SILHOUETTE: Fix broken anatomy/proportions BEFORE adding trim. Lift legged torsos clearly off the ground (`torso_bottom_z >= 0.25 * total_height`) with articulated legs spanning down to `Z=0.0` — NEVER bury legs inside a giant round egg belly.
- EXACT EULER XYZ TABLE (`R = Rz * Ry * Rx`, local `+Z` of `loft`/`cone`/`capsule`/`lathe`):
  * UP `+Z`: `[0.0, 0.0, 0.0]` | DOWN `-Z`: `[0.0, 180.0, 0.0]`
  * FORWARD `+X` (torso/prow/snout): `[0.0, 90.0, 0.0]` | UP-FORWARD neck: `[0.0, 55.0, 0.0]`
  * BACKWARD `-X` (tail/exhaust/rudder): `[0.0, -90.0, 0.0]` — NEVER `[0, 90, 0]` on a tail (that shoots it forward into the torso!).
  * OUTWARD LEFT `+Y` (wings/arms/fins/booms): `[-90.0, 0.0, 0.0]` (swept back: `[-90.0, 0.0, -20.0]`) — NEVER Z-only yaw `[0, 0, angle]`!
  * Every `loft` station MUST have BOTH `rx > 0` AND `ry > 0` (never 0).
- PRIMITIVE-TO-FORM & SYMMETRY: Use `extrude_poly` or thin `beveled_box` for flat wing membranes, fins, blades, sails, capes (NEVER `lathe` — `lathe` is a 360-deg revolved cup!). Use `stitched_leather` or `scales_chitin` for creature wings (NEVER `woven_cloth`!). Keep vertical legs (`thigh`, `shin`, `leg`) upright (`rot: [0, 0, 0]`, NEVER `[0, 90, 0]`). Use upper+lower jaw `loft`s for non-bird snouts (never a yellow cone beak). Put `mirror_y: true` ONLY on left (`+Y`) parts — NEVER author both `_L` and `_R` with `mirror_y: true`.
- Layer Primary -> Secondary -> Detail parts with contrasting high-detail PBR material presets (`fur_coat`, `scales_chitin`, `foliage_leaf`, `bone_horn`, `brick_masonry`, `roof_slate`, `forged_steel`, `gilded_gold`, `stitched_leather`, `woven_cloth`, `emissive_accent`, etc.) and `crease_deg: 35..55` for crisp silhouette edges.
- Every child part must declare `attach_to: <parent>` and physically overlap its parent by 5-10% (`gap <= 0.004m`, zero floating components), with the lowest foot/paw/base resting flush on `asset.ground_z` (0.0).
- Use `subdiv_levels: 1..2` and `smooth_passes: 2..4` on organic curved parts, and fix EVERY reported `[blueprint_audit]`, `[kit_critic]`, `[score_hint]`, `[visual]`, and Technical Director directive decisively."""


def kit_schema_context() -> str:
    """Return compact `agentrig-kit` blueprint schema cheat-sheet (from binary or fallback)."""
    import shutil
    import subprocess
    candidates = [
        ROOT / "kit/target/release/agentrig-kit",
        ROOT / "kit/target/release/agentrig-kit.exe",
        ROOT / "kit/target/debug/agentrig-kit",
    ]
    kit = next((str(c) for c in candidates if c.exists()), None) or shutil.which("agentrig-kit")
    if kit:
        try:
            proc = subprocess.run([kit, "schema", "--compact"], capture_output=True, text=True, timeout=10)
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    return (
        "agentrig-kit blueprint v1 (YAML/JSON): top-level keys `version: 1`, `asset: {name, category, ground_z}`, "
        "`materials: {<id>: {preset, tint?, roughness?, metallic?, wear?, tiling?, emissive?}}`, "
        "`parts: [{name, tier, material, at, rot, scale, mirror_y, crease_deg, subdiv_levels (0..2), smooth_passes (0..8), attach_to, primitive, ...}]`. "
        "Primitives: loft(stations:[{z,rx,ry,ox,oy,squareness}],segments,flute_count,flute_amp), "
        "sdf_blend(smooth_k,resolution,ops:[{op:sphere|capsule|box,subtract,at,r,a,b,size}]), "
        "lathe(profile:[[r,z],...],segments,flute_count,flute_amp), extrude_poly(points:[[x,y],...],depth,bevel), "
        "capsule(r,len,axis [centered at 'at'; keep axis='z' with rot, or rot=[0,0,0] with axis='x'|'y'],segments), "
        "sphere(r,segments,rings), cone(r_bottom,r_top,h,segments), torus(major_r,minor_r,segments), beveled_box(size,bevel,segments). "
        "Built-in PBR presets: forged_steel, brushed_titanium, blackened_steel, gilded_gold, chainmail, "
        "stitched_leather, matte_rubber, woven_cloth, cream_tabard, polished_wood, carved_stone, ceramic_gloss, "
        "skin_warm, emissive_accent, fur_coat, scales_chitin, foliage_leaf, bone_horn, brick_masonry, roof_slate."
    )


def _extract_strict_json_blueprint(text: str) -> dict | None:
    """Scan `text` for the largest balanced JSON object representing a blueprint."""
    import json
    cleaned = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", text, flags=re.S | re.I)
    cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.S | re.I)
    candidates: list[dict] = []
    for src in (cleaned.strip(), re.sub(r",\s*([}\]])", r"\1", cleaned.strip())):
        if not src or "{" not in src:
            continue
        dec = json.JSONDecoder()
        pos = 0
        while True:
            idx = src.find("{", pos)
            if idx < 0:
                break
            try:
                obj, end = dec.raw_decode(src, idx)
                if isinstance(obj, dict) and ("parts" in obj or "asset" in obj):
                    candidates.append(obj)
                pos = max(idx + 1, end)
            except Exception:  # noqa: BLE001
                pos = idx + 1
        if candidates:
            break
    if not candidates:
        return None
    candidates.sort(key=lambda d: (
        int(isinstance(d.get("parts"), list) and len(d.get("parts") or []) > 0),
        int(isinstance(d.get("asset"), dict)),
        len(d.get("parts") or []) if isinstance(d.get("parts"), list) else 0,
        len(d),
    ), reverse=True)
    return candidates[0]


def parse_blueprint(text: str) -> str:
    """Extract strict JSON (or legacy YAML) blueprint from an LLM reply, stripping prose/fences/thoughts."""
    import json
    raw = (text or "").strip()
    raw_clean = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", raw, flags=re.S | re.I)
    raw_clean = re.sub(r"<think>.*?</think>", " ", raw_clean, flags=re.S | re.I).strip()
    blocks = re.findall(r"```(?:json|ya?ml)?\s*\n(.*?)```", raw_clean, re.S | re.I)
    for blk in sorted(blocks, key=len, reverse=True):
        obj = _extract_strict_json_blueprint(blk)
        if obj is not None:
            return json.dumps(obj, indent=2)
    obj = _extract_strict_json_blueprint(raw_clean)
    if obj is not None:
        return json.dumps(obj, indent=2)
    if blocks:
        return max(blocks, key=len).strip()
    lines = raw_clean.splitlines()
    for i, line in enumerate(lines):
        ls = line.lstrip()
        if ls.startswith(("version:", "{", "asset:")):
            return "\n".join(lines[i:]).strip()
    return raw_clean


def build_blueprint_prompt(blueprint_text: str, pack_text: str, manifest: dict,
                           failures: list[dict], *, defects: list[dict] | None = None,
                           notes: list[str] | None = None,
                           repair_error: str | None = None,
                           skill_lessons: str = "",
                           part_directive: str = "",
                           coordinate_guidance: str = "",
                           compact: bool = False) -> str:
    import json as _json
    bp_display = blueprint_text
    try:
        import yaml as _yaml
        _bp_obj = _yaml.safe_load(blueprint_text)
        if isinstance(_bp_obj, dict):
            bp_display = (
                _json.dumps(_bp_obj, separators=(",", ":"))
                if compact
                else _json.dumps(_bp_obj, indent=2)
            )
    except Exception:  # noqa: BLE001
        pass
    pack_snippet = pack_text[:500] if compact else pack_text
    schema_ctx = kit_schema_context()[:1400] if compact else kit_schema_context()
    parts = [
        f"Recipe: {manifest.get('id')} (`agentrig-kit` strict JSON blueprint).",
        "Compact blueprint schema reference:",
        schema_ctx,
        "",
        "Current blueprint (strict JSON — reply with ONLY the updated raw JSON object, no markdown fences or prose):",
        bp_display,
        "",
        *(
            ["Companion rig context:", "```", pack_snippet, "```"]
            if pack_snippet.strip()
            else []
        ),
        "",
        "Visual judge & geometric critic feedback:",
        judge_feedback(failures, defects=defects),
    ]
    if coordinate_guidance:
        parts += ["", coordinate_guidance]
    if part_directive:
        parts += ["", part_directive]
    if notes:
        parts += ["", "Decision model observations:"] + [f"- {n}" for n in (notes[:2] if compact else notes)]
    if repair_error:
        parts += ["", "Previous blueprint failed with this error — fix it cleanly:", repair_error[:500] if compact else repair_error]
    craft = skill_craft_context(
        extra_lessons=skill_lessons,
        rig_family=str(manifest.get("rig") or str(manifest.get("id") or "").split("/")[0]),
        compact=compact,
    )
    if craft:
        parts += ["", craft]
    return "\n".join(parts)


LOCAL_CPU_COMPACT_NOTE = (
    "LOCAL CPU COMPACT MODE (keep output short, fast, AND visually detailed): "
    "Output MINIFIED single-line JSON (no indentation or extra whitespace). "
    "Use 10-14 high-impact sculpted parts with `mirror_y: true` on all left/right pairs "
    "(giving 16-22 effective silhouette parts in half the tokens), 3-4 contrasting PBR materials, "
    "and 3-4 stations per loft. Keep every part overlapped >=0.02m and grounded at Z=0.0."
)


def propose_blueprint(blueprint_text: str, pack_text: str, manifest: dict, failures: list[dict],
                      model: TextModel, *, defects: list[dict] | None = None,
                      notes: list[str] | None = None,
                      repair_error: str | None = None,
                      skill_lessons: str = "",
                      part_directive: str = "",
                      coordinate_guidance: str = "",
                      rescue_models: list[TextModel] | None = None) -> tuple[str | None, str]:
    """Propose one `agentrig-kit` YAML/JSON blueprint improvement; validates schema strictly."""
    import judge_vision as _jv
    is_local_cpu = bool(
        getattr(model, "provider", None)
        and not _jv.is_remote_endpoint(model.provider.base_url)
    )
    user_prompt = build_blueprint_prompt(
        blueprint_text, pack_text, manifest, failures,
        defects=defects, notes=notes, repair_error=repair_error,
        skill_lessons=skill_lessons, part_directive=part_directive,
        coordinate_guidance=(coordinate_guidance[:900] if is_local_cpu else coordinate_guidance),
        compact=is_local_cpu,
    )
    if is_local_cpu:
        user_prompt = user_prompt + "\n\n" + LOCAL_CPU_COMPACT_NOTE
        # Keep local 4k-context llama.cpp prompts well under n_ctx=4096 leaving room for completion tokens
        max_chars = max(2400, 7400 - len(BLUEPRINT_SYSTEM))
        if len(user_prompt) > max_chars:
            head_k = int(max_chars * 0.65)
            tail_k = max_chars - head_k
            user_prompt = user_prompt[:head_k].rstrip() + "\n...[trimmed for 4k ctx]...\n" + user_prompt[-tail_k:].lstrip()
    eff_tokens = 3072 if is_local_cpu else 12288
    msgs = [
        {"role": "system", "content": BLUEPRINT_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    import json as _json
    import yaml
    import providers as _prov

    _bp_hint = (
        'Valid agentrig-kit Blueprint JSON object with "asset" ({name, category, units: "m", up: "Z", forward: "+X"}), '
        '"materials" (dict of PBR materials), and non-empty "parts" list.'
    )
    _fmt_pool = list(rescue_models) if rescue_models else [model]
    reply = ""
    try:
        try:
            reply = model.complete(msgs, max_tokens=eff_tokens, response_format={"type": "json_object"})
        except TypeError:
            reply = model.complete(msgs, max_tokens=min(eff_tokens, 8192))
    except ProviderError as e:
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 60:
            rescued, _rsrc = _prov.rescue_and_format_json(
                partial, schema_hint=_bp_hint, models=_fmt_pool, exclude_model=model,
                context_label=f"rewrite:{manifest.get('id', 'asset')}:timeout_rescue",
            )
            if rescued:
                reply = rescued
        if not reply:
            return None, f"model unreachable: {e}"

    def _try_parse_bp(txt: str) -> tuple[dict | None, str, str]:
        rb = parse_blueprint(txt)
        is_j = rb.lstrip().startswith("{")
        if not rb or (not is_j and len(rb.splitlines()) < 6) or len(rb) < 40:
            return None, rb, f"reply too short to be a blueprint ({len(rb.splitlines())} lines)"
        try:
            obj = _json.loads(rb) if is_j else yaml.safe_load(rb)
        except Exception as pe:  # noqa: BLE001
            return None, rb, f"invalid YAML/JSON blueprint: {pe}"
        if not isinstance(obj, dict) or not isinstance(obj.get("parts"), list) or not obj.get("parts"):
            return None, rb, "blueprint must be an object with a non-empty `parts` list"
        if not isinstance(obj.get("asset"), dict):
            return None, rb, "blueprint must declare an `asset` object"
        return obj, rb, "ok"

    parsed, raw_bp, perr = _try_parse_bp(reply)
    if parsed is None and len((reply or "").strip()) >= 40:
        rescued, _rsrc = _prov.rescue_and_format_json(
            reply, schema_hint=_bp_hint, models=_fmt_pool, exclude_model=model,
            context_label=f"rewrite:{manifest.get('id', 'asset')}:format_rescue",
        )
        if rescued:
            parsed, raw_bp, perr = _try_parse_bp(rescued)
    if parsed is None:
        return None, perr

    try:
        import blueprint_scaffold
        asset_name = str((parsed.get("asset") or {}).get("name") or manifest.get("id") or "asset")
        archetype = blueprint_scaffold.classify_archetype(
            asset_name, str(manifest.get("brief") or (parsed.get("asset") or {}).get("category") or "")
        )
        norm = blueprint_scaffold.normalize_blueprint_dict(parsed, name=asset_name, archetype=archetype)
        raw_bp = yaml.safe_dump(norm, sort_keys=False, allow_unicode=True).strip()
    except Exception:  # noqa: BLE001
        pass
    if raw_bp.strip() == blueprint_text.strip():
        return None, "reply is identical to current blueprint"
    return raw_bp, "ok"

