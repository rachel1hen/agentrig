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
what the cron learned on `skill/auto` is exactly what the castle attempt starts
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
    ROOT / "recipes" / "biped" / "v2" / "manifest.yml",
    ROOT / "recipes" / "biped" / "v2" / "biped_pack.bd",
    ROOT / "recipes" / "quadruped" / "v2" / "manifest.yml",
    ROOT / "recipes" / "quadruped" / "v2" / "quadruped_pack.bd",
]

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


def skill_pack(extra: str = "") -> str:
    parts = []
    for path in SKILL_SOURCES:
        if path.exists():
            parts.append(f"=== {path.relative_to(ROOT).as_posix()} ===\n"
                         + path.read_text(encoding="utf-8", errors="replace"))
    if extra:
        parts.append("=== lessons learned by the improve loop ===\n" + extra)
    return "\n\n".join(parts)


def author(model, *, lessons: str = "", repair_error: str | None = None) -> tuple[str | None, str]:
    system = ("You author BoneDry `.bd` scripts for the AgentRig recipe library. "
              "Reply with ONLY the complete script: no prose, no markdown fences, "
              "no explanation.")
    prompt = [BRIEF, "", "The skill pack — constraints this repo learned by running "
               "the engine, plus the two proven packs to use as worked examples:",
               "", skill_pack(lessons), ""]
    if repair_error:
        prompt += ["Your previous script was rejected by the engine with this error. "
                   "Fix exactly that and re-emit the whole script:", repair_error, ""]
    prompt.append("Write the castle script now.")
    try:
        reply = model.complete([{"role": "system", "content": system},
                                {"role": "user", "content": "\n".join(prompt)}])
    except Exception as e:  # noqa: BLE001 — a failed authoring attempt must not kill the run
        return None, f"model unreachable: {e}"
    script = _parse(reply)
    if len(script.splitlines()) < 12:
        return None, f"reply too short to be a castle script ({len(script.splitlines())} lines)"
    for token in ("assembly(", "part_", "pack_clips("):
        if token not in script:
            return None, f"reply lacks {token}"
    return script, "ok"


def _parse(text: str) -> str:
    import re

    text = (text or "").strip()
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", text, re.S)
    if blocks:
        text = max(blocks, key=len).strip()
    return text


def make_recipe(dest: Path, script: str, recipe_id: str) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "castle.bd").write_text(script, encoding="utf-8")
    (dest / "manifest.yml").write_text(MANIFEST.format(recipe_id=recipe_id), encoding="utf-8")
    return dest


def score(gate: dict, godot: dict, judge: dict) -> tuple[int, dict]:
    """0-100 from the three oracles, plus the breakdown for the report."""
    parts: dict = {}
    total = 0
    gate_ok = gate.get("status") == "PASS"
    parts["gate"] = SCORE_WEIGHTS["gate"] if gate_ok else 0
    total += parts["gate"]

    checks = [c for c in (judge.get("checks") or []) if not c.get("canary")]
    passed = sum(1 for c in checks if c.get("ok"))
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

    detail = int(gate.get("parts") or gate.get("meshes") or 0)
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


def lesson(gate: dict, judge: dict, godot: dict, score: int) -> list[str]:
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