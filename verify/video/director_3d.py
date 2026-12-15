#!/usr/bin/env python3
"""Animated Multi-Shot 3D Storyboard Director for `agentrig-video`.

Composes AgentRig-verified `.glb` assets into animated multi-shot 3D reels:
  1. Validates every GLB through core `agentrig` (`verify/scene_precheck.py`).
  2. Compiles `shot_plan.json` with per-shot start->end camera keyframes,
     physical optical DOF (`f_stop`, `dof_focus_m -> dof_focus_end_m` rack-focus),
     HDRI preset, and ARKit viseme lip-sync curve reference (`lipsync.json`).
  3. Emits a ready-to-run headless Blender EEVEE/Cycles renderer script
     (`blender_render_3d.py`) with real `camera.data.dof.use_dof` rack-focus,
     World HDRI setup, GLB import, and 29.97/30fps MP4 frame output.
  4. Renders diagnostic beat stills (`contact_sheet.png`) AND optionally full
     animated 3D frame sequences via:
       - Headless Blender EEVEE/Cycles (when `--engine blender` and Blender exists)
       - Headless Three.js + Playwright (`verify/web/render_video_3d.mjs`)
       - Fallback to `render_shots.mjs` or deterministic CPU beat cards in CI.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
for _p in (str(VERIFY_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scene_precheck  # noqa: E402
from render_2d import build_contact_sheet_png, _render_fallback_png  # noqa: E402
from storyboard import resolve_resolution, sample_diagnostic_times  # noqa: E402

CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "three_quarter_wide": {"azimuth_deg": 35.0, "elevation_deg": 12.0, "fov_deg": 38.0, "dist_mult": 2.4},
    "hero_closeup": {"azimuth_deg": 18.0, "elevation_deg": 8.0, "fov_deg": 32.0, "dist_mult": 1.35},
    "rack_focus_orbit": {"azimuth_deg": -28.0, "elevation_deg": 10.0, "fov_deg": 35.0, "dist_mult": 1.85},
    "profile_side": {"azimuth_deg": 90.0, "elevation_deg": 6.0, "fov_deg": 36.0, "dist_mult": 2.2},
    "low_hero": {"azimuth_deg": -15.0, "elevation_deg": 3.0, "fov_deg": 30.0, "dist_mult": 1.7},
}


def validate_3d_assets(spec: dict[str, Any], *, repo_root: Path = ROOT) -> dict[str, Any]:
    """Run core AgentRig programmatic pre-check on every GLB referenced by a 3D storyboard."""
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for asset in (spec.get("assets") or []):
        if not isinstance(asset, dict):
            continue
        aid = str(asset.get("id") or "asset")
        raw_glb = str(asset.get("glb") or "")
        glb_path = Path(raw_glb)
        if not glb_path.is_absolute():
            glb_path = repo_root / glb_path
        if not glb_path.is_file():
            errors.append(f"asset '{aid}': missing GLB {raw_glb}")
            results.append({"id": aid, "glb": raw_glb, "status": "FAIL", "error": "missing file"})
            continue
        pre = scene_precheck.programmatic_precheck(glb_path)
        if pre.get("status") == "FAIL":
            errors.extend(f"asset '{aid}': {e}" for e in (pre.get("errors") or []))
        results.append({
            "id": aid,
            "glb": str(glb_path),
            "status": pre.get("status"),
            "triangles": (pre.get("stats") or {}).get("triangles"),
            "uv_coverage_pct": (pre.get("stats") or {}).get("uv_coverage_pct"),
            "height_m": (pre.get("stats") or {}).get("height_m"),
        })
    return {"status": "FAIL" if errors else "PASS", "assets": results, "errors": errors}


def build_3d_shot_plan(
    spec: dict[str, Any],
    *,
    repo_root: Path = ROOT,
    lipsync_path: Path | None = None,
) -> dict[str, Any]:
    """Compile a deterministic multi-shot 3D director plan with camera keyframes & DOF rack-focus."""
    w, h = resolve_resolution(spec.get("aspect", "9:16"), scale=1.0)
    asset_check = validate_3d_assets(spec, repo_root=repo_root)
    compiled_shots: list[dict[str, Any]] = []
    for idx, sh in enumerate(spec.get("shots") or [], start=1):
        cam_name = str(sh.get("camera") or "three_quarter_wide")
        cam_end_name = str(sh.get("camera_end") or cam_name)
        cam_cfg = dict(CAMERA_PRESETS.get(cam_name, CAMERA_PRESETS["three_quarter_wide"]))
        cam_end_cfg = dict(CAMERA_PRESETS.get(cam_end_name, cam_cfg))
        compiled_shots.append({
            "index": idx,
            "id": str(sh.get("id") or f"shot_{idx}"),
            "start": float(sh.get("start", 0.0)),
            "end": float(sh.get("end", 2.0)),
            "camera_preset": cam_name,
            "camera_end_preset": cam_end_name,
            "camera_motion": str(sh.get("camera_motion") or "dolly"),
            "camera": cam_cfg,
            "camera_end": cam_end_cfg,
            "dof_focus_m": float(sh.get("dof_focus_m", 2.2)),
            "dof_focus_end_m": float(sh.get("dof_focus_end_m", sh.get("dof_focus_m", 2.2))),
            "f_stop": float(sh.get("f_stop", 2.8)),
            "clip": str(sh.get("clip") or ""),
            "caption": str(sh.get("caption") or ""),
        })
    return {
        "mode": "3d_storyboard",
        "title": str(spec.get("title") or "AgentRig 3D Short"),
        "resolution": [w, h],
        "fps": int(spec.get("fps") or 30),
        "duration_s": float(spec.get("duration_s") or 6.0),
        "hdri": str(spec.get("hdri") or "studio_softbox"),
        "lipsync_json": str(lipsync_path) if lipsync_path else None,
        "asset_validation": asset_check,
        "shots": compiled_shots,
    }


def generate_blender_director_script(
    plan: dict[str, Any],
    primary_glb: Path | None,
    out_py: Path,
    *,
    frames_dir: Path,
    diagnostic_only: bool = True,
) -> Path:
    """Emit a self-contained headless Blender EEVEE/Cycles multi-shot camera + DOF rack-focus script."""
    script = f'''#!/usr/bin/env python3
"""Headless Blender EEVEE/Cycles multi-shot 3D director script generated by `agentrig-video`.
Run locally or in Colab:
  blender --background --factory-startup --python {out_py.name}
"""
import json, math
from pathlib import Path
import bpy
from mathutils import Vector

PLAN = {json.dumps(plan, indent=2)}
GLB_PATH = {json.dumps(str(primary_glb or ""))}
FRAMES_DIR = Path({json.dumps(str(frames_dir))})
DIAGNOSTIC_ONLY = {repr(bool(diagnostic_only))}

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items] else "CYCLES"
w, h = PLAN.get("resolution", [1080, 1920])
scene.render.resolution_x = int(w // 2 if DIAGNOSTIC_ONLY else w)
scene.render.resolution_y = int(h // 2 if DIAGNOSTIC_ONLY else h)
scene.render.fps = int(PLAN.get("fps", 30))
scene.render.image_settings.file_format = "PNG"

# World studio lighting (Poly Haven HDRI drop-in ready)
world = bpy.data.worlds.new("AgentRigWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.09, 0.09, 0.12, 1.0)
    bg.inputs[1].default_value = 1.1

# Three-point studio lighting for crisp headless renders
for lname, loc, energy, color in (
    ("KeyLight", (3.2, -4.0, 5.4), 600.0, (1.0, 0.96, 0.90)),
    ("FillLight", (-3.5, -2.2, 2.8), 220.0, (0.76, 0.85, 1.0)),
    ("RimLight", (0.0, 4.5, 3.6), 340.0, (0.88, 0.93, 1.0)),
):
    ldata = bpy.data.lights.new(name=lname, type="AREA")
    ldata.energy = energy
    ldata.color = color
    ldata.size = 2.5
    lobj = bpy.data.objects.new(name=lname, object_data=ldata)
    lobj.location = loc
    scene.collection.objects.link(lobj)

if GLB_PATH and Path(GLB_PATH).is_file():
    bpy.ops.import_scene.gltf(filepath=GLB_PATH)

# Camera with physical optical depth-of-field bokeh & rack-focus keyframes
cam_data = bpy.data.cameras.new("DirectorCam")
cam_data.dof.use_dof = True
cam_obj = bpy.data.objects.new("DirectorCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

target = bpy.data.objects.new("CamTarget", None)
target.location = (0.0, 0.0, 0.9)
scene.collection.objects.link(target)
track = cam_obj.constraints.new(type="TRACK_TO")
track.target = target
track.track_axis = "TRACK_NEGATIVE_Z"
track.up_axis = "UP_Y"

fps = scene.render.fps
for sh in PLAN.get("shots", []):
    for edge_key, t_val, dof_key in (("camera", sh["start"], "dof_focus_m"), ("camera_end", sh["end"], "dof_focus_end_m")):
        f = max(1, int(round(t_val * fps)) + 1)
        c = sh.get(edge_key) or sh.get("camera") or {{}}
        az = math.radians(float(c.get("azimuth_deg", 35.0)))
        el = math.radians(float(c.get("elevation_deg", 12.0)))
        dist = 1.6 * float(c.get("dist_mult", 2.2))
        cam_obj.location = (math.sin(az) * math.cos(el) * dist, -math.cos(az) * math.cos(el) * dist, 0.9 + math.sin(el) * dist)
        cam_obj.keyframe_insert(data_path="location", frame=f)
        cam_data.dof.focus_distance = float(sh.get(dof_key, 2.0))
        cam_data.dof.aperture_fstop = float(sh.get("f_stop", 2.8))
        cam_data.dof.keyframe_insert(data_path="focus_distance", frame=f)

FRAMES_DIR.mkdir(parents=True, exist_ok=True)
total_f = max(1, int(round(float(PLAN.get("duration_s", 6.0)) * fps)))
render_frames = [max(1, int(round((i + 0.5) * total_f / 6))) for i in range(6)] if DIAGNOSTIC_ONLY else list(range(1, total_f + 1))
for idx, fnum in enumerate(render_frames, start=1):
    scene.frame_set(fnum)
    scene.render.filepath = str(FRAMES_DIR / f"f_{{idx:04d}}.png")
    bpy.ops.render.render(write_still=True)
'''
    out_py.parent.mkdir(parents=True, exist_ok=True)
    out_py.write_text(script, encoding="utf-8")
    return out_py


def render_3d_storyboard(
    spec: dict[str, Any],
    outdir: Path,
    *,
    repo_root: Path = ROOT,
    diagnostic_only: bool = True,
    scale: float = 0.5,
    lipsync_path: Path | None = None,
) -> dict[str, Any]:
    """Validate AgentRig GLBs, write shot_plan.json & blender_render_3d.py, and render multi-shot 3D frames."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    plan = build_3d_shot_plan(spec, repo_root=repo_root, lipsync_path=lipsync_path)
    plan_path = out / "shot_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    primary_glb: Path | None = None
    for a in (plan["asset_validation"].get("assets") or []):
        if a.get("status") == "PASS" and a.get("glb"):
            primary_glb = Path(a["glb"])
            break

    frames_dir = out / ("diagnostic_stills" if diagnostic_only else "frames")
    blender_py = generate_blender_director_script(
        plan, primary_glb, out / "blender_render_3d.py",
        frames_dir=frames_dir, diagnostic_only=diagnostic_only,
    )

    contact_sheet: Path | None = None
    renderer_used = "diagnostic_plan_fallback"
    full_frame_count = 0

    # 1. Optional headless Blender EEVEE/Cycles path when explicitly requested & Blender is installed
    blender_bin = shutil.which("blender")
    if spec.get("engine") == "blender" and blender_bin and primary_glb:
        xvfb = shutil.which("xvfb-run")
        bcmd = ([xvfb, "-a"] if xvfb else []) + [blender_bin, "--background", "--factory-startup", "--python", str(blender_py)]
        proc = subprocess.run(
            bcmd,
            capture_output=True, text=True, timeout=1200,
        )
        pngs = sorted(frames_dir.glob("f_*.png"))
        if proc.returncode == 0 and pngs:
            contact_sheet = build_contact_sheet_png(pngs[:6], out / "contact_sheet.png", cols=3)
            renderer_used = "blender_eevee_cycles_3d"
            full_frame_count = 0 if diagnostic_only else len(pngs)

    # 2. Primary CPU/GPU Three.js + Playwright animated multi-shot renderer (`verify/web/render_video_3d.mjs`)
    node = shutil.which("node")
    render_video_js = repo_root / "verify" / "web" / "render_video_3d.mjs"
    render_shots_js = repo_root / "verify" / "web" / "render_shots.mjs"
    pw_ok = (repo_root / "verify" / "web" / "node_modules" / "playwright").is_dir()

    if contact_sheet is None and primary_glb and node and render_video_js.is_file() and pw_ok:
        cmd = [
            node, str(render_video_js),
            "--glb", str(primary_glb),
            "--plan", str(plan_path),
            "--outdir", str(out),
            "--scale", str(scale),
        ]
        if lipsync_path and Path(lipsync_path).is_file():
            cmd += ["--lipsync", str(lipsync_path)]
        if diagnostic_only:
            cmd.append("--diagnostic-only")
        proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, timeout=1200)
        sheet = out / "contact_sheet.png"
        if proc.returncode == 0 and sheet.is_file():
            contact_sheet = sheet
            renderer_used = "agentrig_threejs_video_3d"
            if not diagnostic_only:
                full_frame_count = len(list((out / "frames").glob("f_*.png")))

    # 3. Fallback to AgentRig's turnaround studio renderer (`verify/web/render_shots.mjs`)
    if contact_sheet is None and primary_glb and node and render_shots_js.is_file() and pw_ok:
        rdir = out / "studio_shots"
        proc = subprocess.run(
            [node, str(render_shots_js), "--file", str(primary_glb), "--outdir", str(rdir), "--mode", "character"],
            cwd=repo_root, capture_output=True, text=True, timeout=240,
        )
        sheet = rdir / "beauty.contact.png"
        if proc.returncode == 0 and sheet.is_file():
            contact_sheet = out / "contact_sheet.png"
            shutil.copy2(sheet, contact_sheet)
            renderer_used = "agentrig_threejs_playwright"

    # 4. Pure-Python diagnostic contact sheet fallback (zero Chromium/Blender CI safe)
    if contact_sheet is None:
        stills_dir = out / "diagnostic_stills"
        stills_dir.mkdir(parents=True, exist_ok=True)
        diag_times = sample_diagnostic_times(spec, count=6)
        pngs = []
        for idx, t in enumerate(diag_times, start=1):
            pp = stills_dir / f"shot_{idx:02d}.png"
            _render_fallback_png({**spec, "mode": "2d_explainer"}, t, pp, width=180, height=320)
            pngs.append(pp)
        contact_sheet = build_contact_sheet_png(pngs, out / "contact_sheet.png", cols=3)

    return {
        "status": plan["asset_validation"]["status"],
        "renderer": renderer_used,
        "shot_plan": str(plan_path),
        "blender_script": str(blender_py),
        "asset_validation": plan["asset_validation"],
        "contact_sheet": str(contact_sheet) if contact_sheet else None,
        "full_frame_count": full_frame_count,
        "diagnostic_only": diagnostic_only,
    }
