"""The castle benchmark: what the accumulated skill is tested against.

A castle is the graduation test for this repo's `.bd` authoring knowledge. It is
the first target that is NOT a rig: no skeleton, no gait generator, no clips that
have to close a loop — just authored geometry that has to be big, detailed, and
*enterable* (the owner's grading phrase: "the more detailed the better from inside
and outside", with the camera moving through it).

Scoring splits by what can actually see what:

  gate + exports        structural validity, the same gate the packs pass
  vision judge          the exterior silhouette — towers, spires, scale, detail
  Godot measurement     the interior — free volume, headroom, room span
                        (verify/godot/castle_measure.gd; the vision model cannot
                        grade a contact sheet of an exterior render's interior)

The skill pack handed to the authoring model is read from the repo each run, so
what `skill-loop` learned on `skill/auto` is exactly what the castle attempt starts
from — and its failures come back as lessons for the next run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent.parent

# Files the authoring model gets to read, in order: the learned engine
# constraints, the AgentRig craft contract (SKILL.md), and discovered example
# packs so the skill generalizes beyond any two starter packs.
SKILL_SOURCES = [
    ROOT / "recipes" / "registry.yml",
    ROOT / "docs" / "agentrig" / "SKILL.md",
]

BENCHMARK_PRESETS: dict[str, dict] = {
    "castle": {
        "kind": "castle",
        "render_mode": "none",
        "godot_interior": True,
        "required_tokens": ("assembly(", "part_", "pack_clips("),
    },
    "hero_biped": {
        "kind": "hero_biped",
        "render_mode": "character",
        "godot_interior": False,
        "required_tokens": ("skeleton(", "bind_skin", "pack_clips("),
        "brief": (
            "Author one BoneDry `.bd` script for a detailed, game-ready bipedal hero "
            "character (stylized adventurer, ranger, or sci-fi trooper) standing on Z = 0, "
            "facing +X, built from a rich multi-part assembly (torso, layered shoulders, "
            "head/helmet, articulated arms/legs, boots, belt/packs, held tool/weapon) "
            "bound with `skeleton()` + tagged `bone(..., tag=...)` + `bind_skin()`, "
            "with clean `idle` and `walk` clips in `pack_clips([...])` and "
            "`lint(swept_collision=false)`. Keep sockets at positive `at=(0.0, 0.0, +len)`."
        ),
        "clips": ["idle", "walk"],
        "expect": {"clips_count": 2, "animations_min": 2, "rig_mode": "skinned"},
        "judge_questions": [
            {"id": "upright_biped", "view": "beauty",
             "q": "Does the render show a recognizable upright two-legged character standing cleanly on the ground?",
             "want": "yes"},
            {"id": "not_a_mechanical_part", "view": "beauty",
             "q": "Is the subject a single flat mechanical plate or bracket?",
             "want": "no"},
            {"id": "layered_detail", "view": "three_quarter",
             "q": "Does the character show layered silhouette detail (headgear, shoulders, torso, limbs, or carried gear) rather than a plain stick figure?",
             "want": "yes"},
            {"id": "coherent_body", "view": "beauty",
             "q": "Does the character stay one coherent figure without detached floating chunks?",
             "want": "yes"},
        ],
    },
    "mech_walker": {
        "kind": "mech_walker",
        "render_mode": "character",
        "godot_interior": False,
        "required_tokens": ("assembly(", "rig_from_parts", "pack_clips("),
        "brief": (
            "Author one BoneDry `.bd` script for a detailed articulated mechanical walker "
            "or robot (cockpit chassis, armored shoulder pods, twin articulated legs grounded "
            "at Z = 0, twin articulated arms/cannons, rear thrusters, antenna) assembled via "
            "`assembly()` + `rig_from_parts(root=..., density=900.0)` + `joint(...)`, with "
            "an `idle` clip driven by `idle_breathe(amp=0.35)` and `pack_clips([idle]) | "
            "lint(swept_collision=false)` (omit `state_machine()` on a 1-clip rig)."
        ),
        "clips": ["idle"],
        "expect": {"clips_count": 1, "animations_min": 1, "rig_mode": "rigid"},
        "judge_questions": [
            {"id": "mech_silhouette", "view": "beauty",
             "q": "Does the render show a distinct articulated robot or mechanical walker with a chassis and limbs?",
             "want": "yes"},
            {"id": "not_a_flat_plate", "view": "beauty",
             "q": "Is the subject just a single flat rectangular plate?",
             "want": "no"},
            {"id": "mechanical_detail", "view": "three_quarter",
             "q": "Does the asset show multi-part mechanical detail (joints, armor pods, limbs, or turrets)?",
             "want": "yes"},
        ],
    },
    "prop_animated": {
        "kind": "prop_animated",
        "render_mode": "character",
        "godot_interior": False,
        "required_tokens": ("assembly(", "part_", "pack_clips("),
        "brief": (
            "Author one BoneDry `.bd` script for a detailed animated game prop (such as a "
            "wind-swept medieval war banner stand, clockwork lantern post, or arcane obelisk "
            "with orbiting rings/cloth) grounded cleanly at Z = 0, with 15+ distinct styled "
            "parts, one `idle` clip driven by a motion operator (`wind_sway` or `idle_breathe`), "
            "ending with `pack_clips([idle]) | lint(swept_collision=false)` (omit `state_machine()`)."
        ),
        "clips": ["idle"],
        "expect": {"clips_count": 1, "animations_min": 1},
        "judge_questions": [
            {"id": "recognizable_prop", "view": "beauty",
             "q": "Does the render show a cohesive, multi-part game prop or landmark structure?",
             "want": "yes"},
            {"id": "not_a_flat_plate", "view": "beauty",
             "q": "Is the subject just a single flat rectangular plate?",
             "want": "no"},
            {"id": "layered_detail", "view": "three_quarter",
             "q": "Does the prop show layered secondary and tertiary visual details?",
             "want": "yes"},
        ],
    },
}

BRIEF = """Author one BoneDry `.bd` script that builds a castle in the style of a
classic storybook palace: a tall central keep, four or more corner towers with
stepped or pointed roofs, a gatehouse with an arch doorway you could walk through,
crenellated parapets, and thin-walled rooms inside — a great hall with at least
3 metres of head height, so a camera can fly through the interior.

Requirements the grader measures:
- Scale: the whole structure spans roughly 15-30 metres and rises 15 metres.
- Interior: walls are thin boxes (<= 0.5 m thick) around a hollow interior, so
  the free interior volume is hundreds of cubic metres and the largest room has
  at least 3 metres of clear head height.
- Exterior detail: crenellations, arrow slits, stepped spires, banners, a gate
  arch. More distinct parts is better; 60+ parts is a well-detailed castle.
- No skeleton, no skin, no gait: this is a static authored assembly.

The engine's part vocabulary is: part_box, part_cyl, part_capsule, part_gear.
There is no cone and no boolean subtraction, so a spire is a stack of cylinders
of decreasing radius, and a doorway is the gap left between the wall boxes either
side of it. The script must end with pack_clips([...]) over one still clip and
lint(swept_collision=false) — omit state_machine() when there is only one clip
(zero-transition state_machine emits an undeclared SMTrans_0 in .godot.tscn).
The clip still needs a motion operator — wind_sway on a banner is enough — or
pack_clips() will report "3D clip 'idle' not found".
"""

SCORE_WEIGHTS = {"gate": 20, "judge": 30, "passable": 25, "interior": 15, "detail": 10}

MANIFEST = """# Auto-generated castle recipe: one benchmark attempt.
# Produced by verify/improve/castle.py; every attempt is the model's script plus
# this manifest, so the gate and the Godot oracle treat it exactly like a pack.

id: {recipe_id}
script: castle.bd
render_mode: none
fps: 30
clips: [idle]
exports:
  - out/castle.glb
  - out/castle.godot.tscn
  - out/castle.godot.glb
  - out/castle.unity.glb
  - out/castle.ue.glb
  - out/castle.ue.usda
  - out/castle.usda
  - out/castle.contact.png
expect:
  clips_count: 1
  animations_min: 1
judge_canary:
  id: canary_not_a_plate
  q: "Is this a flat rectangular mechanical plate with circular holes?"
  want: "no"
judge_questions:
  - id: castle_silhouette
    view: contact
    q: "Does the render show a tall stone castle with a tall central keep and at least two side towers?"
    want: "yes"
  - id: not_a_mechanical_part
    view: contact
    q: "Is the subject a single machine component such as a flange, bracket, or plate?"
    want: "no"
  - id: spires
    view: contact
    q: "Do the towers have stepped or pointed roofs rather than open tops? Answer yes or no."
    want: "yes"
  - id: detail
    view: contact
    q: "Does the structure show windows, doorways, crenellations or banners? Answer yes or no."
    want: "yes"
  - id: interior_room
    view: great_hall
    q: "Does this interior view show open floor and wall or column space inside a room rather than being completely blocked by a flat solid wall? Answer yes or no."
    want: "yes"
  - id: scale
    view: contact
    q: "Is the structure the size of a large building rather than a handheld object? Answer yes or no."
    want: "yes"
  - id: frames
    view: contact
    q: "How many distinct views or panels does this contact sheet contain? Answer with a single number."
    want: "12"
"""


def _discover_example_scripts(max_examples: int = 3) -> list[Path]:
    """Dynamically gather concise worked examples from recipes/ without hardcoding kinds."""
    recipes_root = ROOT / "recipes"
    if not recipes_root.is_dir():
        return []
    picks: list[Path] = []
    # Prefer highest version per asset kind so new generic recipes feed the skill automatically.
    by_kind: dict[str, list[Path]] = {}
    for man in sorted(recipes_root.glob("*/*/manifest.yml")):
        rdir = man.parent
        by_kind.setdefault(rdir.parent.name, []).append(rdir)
    for kind in sorted(by_kind):
        latest = by_kind[kind][-1]
        for bd in sorted(latest.glob("*.bd")):
            picks.append(bd)
            break
    return picks[:max_examples]


def skill_pack(extra: str = "", *, max_chars: int = 12000) -> str:
    """Compact, 1B-1T-safe skill context: SKILL.md + key constraints + dynamic examples + lessons."""
    parts: list[str] = []
    import skill_state as sk
    sdoc = ROOT / "docs" / "agentrig" / "SKILL.md"
    if sdoc.exists():
        stxt = sdoc.read_text(encoding="utf-8", errors="replace")
        parts.append("=== docs/agentrig/SKILL.md ===\n" + stxt[:4200])
        evolved = sk.extract_evolved_section(stxt)
        if evolved:
            parts.append("=== evolved cross-asset archetypes & part-craft checklist ===\n" + evolved[:2600])
    reg = ROOT / "recipes" / "registry.yml"
    if reg.exists():
        raw = yaml.safe_load(reg.read_text(encoding="utf-8", errors="replace")) or {}
        clines = []
        for c in raw.get("constraints") or []:
            for k, v in c.items():
                clines.append(f"- {k}: {str(v).strip()}")
        if clines:
            parts.append("=== verified engine constraints ===\n" + "\n".join(clines)[:3000])
    for ex in _discover_example_scripts():
        body = ex.read_text(encoding="utf-8", errors="replace")
        parts.append(f"=== worked example: {ex.relative_to(ROOT).as_posix()} ===\n" + body[:1400])
    if extra:
        parts.append("=== lessons learned by the improve loop ===\n" + extra[:2000])
    combined = "\n\n".join(parts)
    return combined[:max_chars]


def resolve_benchmark(target: str = "castle", custom_brief: str = "") -> dict:
    """Build a normalized benchmark spec for any target preset or custom asset brief."""
    key = (target or "castle").strip().lower()
    if key == "castle" and not custom_brief.strip():
        spec = dict(BENCHMARK_PRESETS["castle"])
        spec["brief"] = BRIEF
        spec["is_castle"] = True
        return spec
    if key in BENCHMARK_PRESETS:
        spec = dict(BENCHMARK_PRESETS[key])
        if custom_brief.strip():
            spec["brief"] = custom_brief.strip()
        spec["is_castle"] = (key == "castle")
        return spec
    # Custom asset target name (e.g., "dragon", "sci_fi_drone", "pirate_ship")
    import re
    safe_kind = re.sub(r"[^a-z0-9_]+", "_", key).strip("_") or "custom_asset"
    brief = custom_brief.strip() or (
        f"Author one BoneDry `.bd` script for a detailed, game-ready 3D `{safe_kind}` asset "
        "grounded cleanly at Z = 0, facing +X, with 20+ distinct Primary/Secondary/Tertiary "
        "silhouette parts, clean joint/skeleton structure where appropriate, and at least one "
        "animated clip ending in `pack_clips([...]) | lint(swept_collision=false)`."
    )
    return {
        "kind": safe_kind,
        "render_mode": "character",
        "godot_interior": False,
        "required_tokens": ("pack_clips(",),
        "brief": brief,
        "clips": ["idle"],
        "expect": {"clips_count": 1, "animations_min": 1},
        "judge_questions": [
            {"id": "subject_silhouette", "view": "beauty",
             "q": f"Does the render show a recognizable, cohesive 3D {safe_kind.replace('_', ' ')}?",
             "want": "yes"},
            {"id": "not_a_flat_plate", "view": "beauty",
             "q": "Is the subject just a single flat rectangular plate?",
             "want": "no"},
            {"id": "layered_detail", "view": "three_quarter",
             "q": "Does the asset display layered multi-part visual detail and clean proportions?",
             "want": "yes"},
        ],
        "is_castle": False,
    }


def author(model, *, lessons: str = "", repair_error: str | None = None,
           previous_script: str | None = None,
           target: str = "castle", custom_brief: str = "",
           rescue_models: list | None = None) -> tuple[str | None, str]:
    spec = resolve_benchmark(target, custom_brief)
    import providers as _prov
    import rewrite as _rw

    system = (
        "You author generic BoneDry `.bd` game & animation asset scripts for AgentRig. "
        "Reply with ONLY the complete `.bd` script — no prose, no markdown fences, no explanation. "
        "Syntax laws: pipe `|` only (NEVER dot-method calls like `a.b()`), floats must have digits "
        "on both sides (`0.5`, `2.0` — NEVER `.5` or `2.`), lowercase `true`/`false`, "
        "`//` comments only (no `#` or numbered prose), use parentheses `(...)` for ALL vectors/tuples/ranges "
        "(e.g. `at=(0.0, 0.0, 0.0)`, `range=(-15.0, 15.0)` — NEVER `[...]`), reserve `[...]` strictly for "
        "simple comma-separated lists like `pack_clips([idle])` (never put `|`, `=`, calls, or variable math inside `[...]`), "
        "and end with `pack_clips([...]) | lint(swept_collision=false)`."
    )
    prompt = [spec["brief"], "", "The skill pack — universal rules, engine constraints, "
              "and worked examples from this repo:", "", skill_pack(lessons), ""]
    if repair_error:
        diag_notes = _rw.diagnose_bd_syntax(previous_script) if previous_script else []
        err_text = repair_error
        if diag_notes:
            err_text = err_text + "\nExact line-level DSL syntax check:\n" + "\n".join(f"- {d}" for d in diag_notes)
        prompt += [
            "Your previous script was rejected by the engine with this EXACT error:",
            err_text,
            "",
        ]
        if previous_script:
            prompt += [
                "Rejected script (fix the exact syntax/engine error above and re-emit the complete valid `.bd` script):",
                "```bd",
                previous_script.strip(),
                "```",
                "",
            ]
        else:
            prompt += ["Fix exactly that and re-emit the whole script.", ""]
    prompt.append(f"Write the {spec['kind']} script now.")

    req_toks = tuple(spec.get("required_tokens") or ("pack_clips(",))
    fmt_pool = list(rescue_models or [model])
    bd_hint = (
        f"Complete valid BoneDry `.bd` script for {spec['kind']}. Must include tokens: {list(req_toks)}. "
        "Use `(...)` for tuples like `at=(0.0, 0.0, 0.0)` and keep `[...]` strictly for comma-separated lists like `pack_clips([idle])`."
    )

    def _validate_castle(raw_out: str) -> str | bool:
        sc = _parse(raw_out)
        if len(sc.splitlines()) < 8:
            return False
        if any(tok not in sc for tok in req_toks):
            return False
        if _rw.diagnose_bd_syntax(sc):
            return False
        return sc

    reply = ""
    script = ""
    try:
        try:
            reply = model.complete([{"role": "system", "content": system},
                                    {"role": "user", "content": "\n".join(prompt)}],
                                   max_tokens=8192)
        except TypeError:
            reply = model.complete([{"role": "system", "content": system},
                                    {"role": "user", "content": "\n".join(prompt)}])
    except Exception as e:  # noqa: BLE001 — a failed authoring attempt must not kill the run
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 60:
            rescued, _rsrc = _prov.rescue_and_format_output(
                partial, output_kind="bonedry", schema_hint=bd_hint,
                models=fmt_pool, exclude_model=model,
                context_label=f"castle:{spec['kind']}:timeout_rescue",
                validate_fn=_validate_castle,
            )
            if rescued:
                script = rescued
                reply = rescued
        if not reply:
            return None, f"model unreachable: {e}"
    if not script:
        script = _parse(reply)
    bad = ""
    if len(script.splitlines()) < 8:
        bad = f"reply too short to be a {spec['kind']} script ({len(script.splitlines())} lines)"
    else:
        for token in req_toks:
            if token not in script:
                bad = f"reply lacks {token}"
                break
    syntax_errs = [] if bad else _rw.diagnose_bd_syntax(script)
    if (bad or syntax_errs) and len((reply or "").strip()) >= 60:
        hint_with_diag = bd_hint
        if syntax_errs:
            hint_with_diag += "\nSyntax errors detected:\n" + "\n".join(f"- {d}" for d in syntax_errs)
        rescued, _rsrc = _prov.rescue_and_format_output(
            script if syntax_errs else reply, output_kind="bonedry", schema_hint=hint_with_diag,
            models=fmt_pool, exclude_model=model,
            context_label=f"castle:{spec['kind']}:format_rescue",
            validate_fn=_validate_castle,
        )
        if rescued:
            script = _parse(rescued)
            bad = ""
    if bad:
        return None, bad
    return script, "ok"


def _parse(text: str) -> str:
    import rewrite as rw

    return rw.parse_script(text)


def make_recipe(dest: Path, script: str, recipe_id: str,
                *, target: str = "castle", custom_brief: str = "") -> Path:
    spec = resolve_benchmark(target, custom_brief)
    dest.mkdir(parents=True, exist_ok=True)
    kind = spec["kind"]
    if spec.get("is_castle"):
        (dest / "castle.bd").write_text(script, encoding="utf-8")
        (dest / "manifest.yml").write_text(MANIFEST.format(recipe_id=recipe_id), encoding="utf-8")
        return dest
    script_name = f"{kind}.bd"
    (dest / script_name).write_text(script, encoding="utf-8")
    manifest_obj = {
        "id": recipe_id,
        "script": script_name,
        "render_mode": spec.get("render_mode", "character"),
        "fps": 30,
        "clips": list(spec.get("clips") or ["idle"]),
        "exports": [
            f"out/{kind}.glb",
            f"out/{kind}.godot.tscn",
            f"out/{kind}.godot.glb",
            f"out/{kind}.unity.glb",
            f"out/{kind}.ue.glb",
            f"out/{kind}.ue.usda",
            f"out/{kind}.usda",
            f"out/{kind}.contact.png",
        ],
        "expect": dict(spec.get("expect") or {"clips_count": 1, "animations_min": 1}),
        "judge_canary": {
            "id": "canary_not_a_plate",
            "q": "Is this a flat rectangular mechanical plate with circular holes?",
            "want": "no",
        },
        "judge_questions": list(spec.get("judge_questions") or []),
    }
    (dest / "manifest.yml").write_text(yaml.safe_dump(manifest_obj, sort_keys=False), encoding="utf-8")
    return dest


def score(gate: dict, godot: dict, judge: dict, *, godot_interior: bool = True) -> tuple[int, dict]:
    """0-100 from the oracles, plus the breakdown for the report.

    For enterable architecture (`godot_interior=True`), grades gate + vision judge +
    Godot interior passability/volume + mesh richness. For general rigged/animated
    game assets (`godot_interior=False`), reallocates the interior weights to vision
    craft and structural/animation richness.
    """
    parts: dict = {}
    total = 0
    gate_ok = gate.get("status") == "PASS"
    checks = [c for c in (judge.get("checks") or []) if not c.get("canary")]
    passed = sum(1 for c in checks if c.get("ok"))
    detail = int(gate.get("parts") or gate.get("meshes") or 0)

    if not godot_interior:
        parts["gate"] = 30 if gate_ok else 0
        parts["judge"] = round(50 * passed / len(checks)) if checks else 0
        parts["detail"] = round(20 * min(detail / 25.0, 1.0))
        total = parts["gate"] + parts["judge"] + parts["detail"]
        parts["_facts"] = {
            "gate_ok": gate_ok, "judge_passed": passed,
            "judge_total": len(checks), "parts": detail,
        }
        return total, parts

    parts["gate"] = SCORE_WEIGHTS["gate"] if gate_ok else 0
    total += parts["gate"]

    parts["judge"] = (round(SCORE_WEIGHTS["judge"] * passed / len(checks))
                      if checks else 0)
    total += parts["judge"]

    passable = bool(godot.get("passable"))
    interior = float(godot.get("interior_m3") or 0.0)
    headroom = float(godot.get("headroom_m") or 0.0)
    parts["passable"] = SCORE_WEIGHTS["passable"] if passable else 0
    total += parts["passable"]
    parts["interior"] = round(SCORE_WEIGHTS["interior"] * min(interior / 500.0, 1.0))
    total += parts["interior"]

    parts["detail"] = round(SCORE_WEIGHTS["detail"] * min(detail / 60.0, 1.0))
    total += parts["detail"]

    parts["_facts"] = {"gate_ok": gate_ok, "judge_passed": passed,
                       "judge_total": len(checks), "interior_m3": round(interior, 1),
                       "headroom_m": round(headroom, 2),
                       "largest_room_span_m": godot.get("largest_room_span_m"),
                       "doorway_accessible": godot.get("doorway_accessible"),
                       "extent_m": godot.get("extent_m"),
                       "parts": detail, "vertices": godot.get("vertices")}
    return total, parts


def find_godot() -> str | None:
    """The Godot binary, from env vars or the PATH, or None."""
    import os
    import shutil

    for env_name in ("AGENTRIG_GODOT", "GODOT_BIN"):
        for path in os.environ.get(env_name, "").split(os.pathsep):
            if path and Path(path).exists():
                return path
    for name in ("Godot", "godot", "godot4", "Godot_v4.4-stable_linux.x86_64"):
        path = shutil.which(name)
        if path:
            return path
    return None


def measure_godot(glb: Path, project: Path) -> dict:
    """Import the export into a scratch Godot project and measure it headless.

    Godot cannot screenshot in --headless, so the interior is graded by
    geometry rather than by pixels. Returns {} when no Godot binary is
    available (a laptop without Godot simply gets no interior score, and the
    report says so) rather than inventing numbers.
    """
    import shutil

    godot = find_godot()
    if godot is None:
        return {}
    project = Path(project)
    project.mkdir(parents=True, exist_ok=True)
    (project / "project.godot").write_text(
        'config_version=5\n\n[application]\nconfig/name="AgentRigCastleMeasure"\n\n'
        '[rendering]\nrenderer/rendering_method="gl_compatibility"\n',
        encoding="utf-8")
    assets = project / "assets"
    assets.mkdir(exist_ok=True)
    shutil.copy2(glb, assets / "castle.glb")
    shutil.copy2(ROOT / "verify" / "godot" / "castle_measure.gd",
                 project / "castle_measure.gd")
    env_marker = assets / "castle.glb.import"

    def run(extra: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run([godot, "--headless", "--path", str(project),
                               "--quit-after", "400"] + extra,
                              capture_output=True, text=True, timeout=900)

    if not env_marker.exists():
        proc = run(["--import"])
        if not env_marker.exists():
            print("godot import produced no sidecar; last stderr:\n"
                  + proc.stderr[-500:])
            return {}
    proc = run(["--script", "res://castle_measure.gd", "--",
                "--file", "res://assets/castle.glb", "--out", "res://measure.json"])
    measure = project / "measure.json"
    if not measure.exists():
        print("godot measurement produced no report; last stdout:\n" + proc.stdout[-500:])
        return {}
    try:
        return json.loads(measure.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def views(glb: Path, outdir: Path) -> list[Path]:
    """Named camera views through the export: a labelled sheet plus one PNG per view.

    The engine's own contact sheet is a single exterior render, so without this
    the judge is blind to everything that makes a castle interesting on the
    inside. Returns [] when the three.js lane cannot run, which the caller treats
    as "silhouette judging only" rather than as a failure.
    """
    import shutil

    node = shutil.which("node")
    if node is None:
        return []
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [node, str(ROOT / "verify" / "web" / "castle_shots.mjs"),
         "--file", str(glb), "--outdir", str(outdir),
         "--json", str(outdir / "views.json")],
        cwd=str(ROOT), capture_output=True, text=True, timeout=1800)
    sheet = outdir / "castle.contact.png"
    if not sheet.exists():
        print("castle views produced nothing; last stderr:\n" + proc.stderr[-500:])
        return []
    shots = sorted((outdir / "shots").glob("*.png"))
    print(f"castle views: {len(shots) + 1} images "
          f"(sheet {sheet.name} + {len(shots)} named views)")
    return [sheet] + shots


def lesson(gate: dict, judge: dict, godot: dict, score: int, *, godot_interior: bool = True) -> list[str]:
    """What this attempt should teach the next one."""
    out: list[str] = []
    if gate.get("status") != "PASS":
        for p in (gate.get("problems") or [])[:3]:
            out.append(f"engine rejected the script: {p}")
    for c in (judge.get("checks") or []):
        if c.get("canary") or c.get("ok"):
            continue
        out.append(f"vision judge: {c.get('id')} expected {c.get('want')!r}, "
                   f"got {c.get('got')!r}")
    if not godot_interior:
        return out
    if not godot:
        out.append("godot measurement produced nothing — check the glb exports")
    else:
        if not godot.get("passable"):
            out.append(f"interior not enterable: headroom "
                       f"{godot.get('headroom_m')} m, interior {godot.get('interior_m3')} m3")
        if godot.get("doorway_accessible") is False:
            out.append("no walkable doorway connecting exterior to a >=3m interior room")
        if float(godot.get("interior_m3") or 0) < 500.0:
            out.append(f"interior volume only {godot.get('interior_m3')} m3 — "
                       "walls too thick or the shell is nearly solid")
    return out