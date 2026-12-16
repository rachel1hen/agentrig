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
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def _resolve_workers(workers: int | None = None) -> int:
    if workers is not None and int(workers) > 0:
        return max(1, min(4, int(workers)))
    return max(1, min(4, os.cpu_count() or 2))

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
            "track_target": str(sh.get("track_target") or "hero"),
        })

    env_raw = spec.get("environment")
    if isinstance(env_raw, dict) and env_raw.get("biome"):
        env_spec = env_raw
    else:
        import scene_builder as _sb_mod
        env_spec = _sb_mod.build_environment_spec(str(env_raw or "studio"), prompt=str(spec.get("title") or ""))

    actors_out: list[dict[str, Any]] = []
    for a in (spec.get("actors") or []):
        if isinstance(a, dict) and a.get("glb"):
            gp = Path(str(a["glb"]))
            if not gp.is_absolute():
                gp = repo_root / gp
            actors_out.append({**a, "glb": str(gp)})

    return {
        "mode": "3d_storyboard",
        "title": str(spec.get("title") or "AgentRig 3D Short"),
        "resolution": [w, h],
        "fps": int(spec.get("fps") or 30),
        "duration_s": float(spec.get("duration_s") or 6.0),
        "hdri": str(spec.get("hdri") or "studio_softbox"),
        "environment_spec": env_spec,
        "actors": actors_out,
        "impacts": list(spec.get("impacts") or []),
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
    scale: float = 1.0,
    budget_s: float = 600.0,
) -> Path:
    """Emit a self-contained headless Blender EEVEE/Cycles multi-shot camera + DOF rack-focus script."""
    script = f'''#!/usr/bin/env python3
"""Headless Blender EEVEE/Cycles multi-shot 3D director script generated by `agentrig-video`.
Run locally or in Colab:
  blender --background --factory-startup --python {out_py.name}
"""
import json, math, os, sys, time
from pathlib import Path
import bpy
from mathutils import Vector

PLAN = {json.dumps(plan, indent=2)}
GLB_PATH = {json.dumps(str(primary_glb or ""))}
FRAMES_DIR = Path({json.dumps(str(frames_dir))})
DIAGNOSTIC_ONLY = {repr(bool(diagnostic_only))}
SCALE = {round(max(0.15, min(1.0, float(scale))), 3)}
BUDGET_S = {round(max(60.0, float(budget_s)), 1)}
FRAME_START = int(os.environ.get("FRAME_START", "0"))
FRAME_END = int(os.environ.get("FRAME_END", "0"))
BLENDER_THREADS = int(os.environ.get("BLENDER_THREADS", "0"))
BLENDER_WORKERS = max(1, int(os.environ.get("BLENDER_WORKERS", "1")))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
if BLENDER_THREADS > 0:
    scene.render.threads_mode = "FIXED"
    scene.render.threads = BLENDER_THREADS
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items] else "CYCLES"
if scene.render.engine == "BLENDER_EEVEE_NEXT" and hasattr(scene, "eevee"):
    scene.eevee.taa_render_samples = 8 if DIAGNOSTIC_ONLY else 16
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = False
elif scene.render.engine == "CYCLES" and hasattr(scene, "cycles"):
    scene.cycles.samples = 8 if DIAGNOSTIC_ONLY else 16
    scene.cycles.use_denoising = True
w, h = PLAN.get("resolution", [1080, 1920])
eff_scale = min(0.5, SCALE) if DIAGNOSTIC_ONLY else SCALE
scene.render.resolution_x = max(120, int(round(w * eff_scale)) // 2 * 2)
scene.render.resolution_y = max(120, int(round(h * eff_scale)) // 2 * 2)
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
for _act in (PLAN.get("actors") or [])[1:]:
    _aglb = str(_act.get("glb") or "")
    if _aglb and Path(_aglb).is_file():
        bpy.ops.import_scene.gltf(filepath=_aglb)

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
indexed = list(enumerate(render_frames, start=1))
if FRAME_START > 0 and FRAME_END >= FRAME_START:
    indexed = [(idx, fnum) for idx, fnum in indexed if FRAME_START <= idx <= FRAME_END]
t_start = time.monotonic()
for done_n, (idx, fnum) in enumerate(indexed, start=1):
    t0 = time.monotonic()
    scene.frame_set(fnum)
    scene.render.filepath = str(FRAMES_DIR / f"f_{{idx:04d}}.png")
    bpy.ops.render.render(write_still=True)
    dt_frame = time.monotonic() - t0
    if idx == 1 and not DIAGNOSTIC_ONLY and len(render_frames) > 12:
        # make-the-film TOOLING.md Step 3 ("Cost it"): abort early if CPU Blender will exceed budget
        projected_s = dt_frame * (len(render_frames) / float(BLENDER_WORKERS))
        print(f"[blender_cost_gate] frame 1 took {{dt_frame:.2f}}s -> projected {{projected_s:.0f}}s across {{BLENDER_WORKERS}} workers for {{len(render_frames)}} frames (budget={{BUDGET_S:.0f}}s)", flush=True)
        if projected_s > BUDGET_S:
            print(f"[blender_cost_gate] EXCEEDS BUDGET ({{projected_s:.0f}}s > {{BUDGET_S:.0f}}s); handing off to fast Three.js renderer", flush=True)
            sys.exit(42)
    elif done_n % 60 == 0:
        elapsed = time.monotonic() - t_start
        print(f"[blender] rendered {{done_n}}/{{len(indexed)}} shard frames in {{elapsed:.1f}}s", flush=True)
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
    workers: int = 0,
) -> dict[str, Any]:
    """Validate AgentRig GLBs, write shot_plan.json & blender_render_3d.py, and render multi-shot 3D frames."""
    t_render0 = time.monotonic()
    eff_workers = _resolve_workers(workers)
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
    blender_budget_s = 600.0
    blender_py = generate_blender_director_script(
        plan, primary_glb, out / "blender_render_3d.py",
        frames_dir=frames_dir, diagnostic_only=diagnostic_only,
        scale=scale, budget_s=blender_budget_s,
    )

    contact_sheet: Path | None = None
    renderer_used = "diagnostic_plan_fallback"
    full_frame_count = 0
    fallback_reason = ""
    workers_used = 1

    # 1. Optional headless Blender EEVEE/Cycles path when explicitly requested & Blender is installed
    blender_bin = shutil.which("blender")
    if spec.get("engine") == "blender" and blender_bin and primary_glb:
        xvfb = shutil.which("xvfb-run")
        bcmd = ([xvfb, "-a"] if xvfb else []) + [blender_bin, "--background", "--factory-startup", "--python", str(blender_py)]
        total_f = max(1, int(round(float(plan.get("duration_s", 6.0)) * int(plan.get("fps", 30)))))
        use_parallel_blender = (not diagnostic_only) and eff_workers > 1 and total_f > 12
        try:
            if use_parallel_blender:
                per_proc_threads = max(1, (os.cpu_count() or 2) // eff_workers)
                probe_env = {
                    **os.environ,
                    "FRAME_START": "1",
                    "FRAME_END": "1",
                    "BLENDER_THREADS": str(per_proc_threads),
                    "BLENDER_WORKERS": str(eff_workers),
                }
                probe = subprocess.run(
                    bcmd, env=probe_env, capture_output=True, text=True, timeout=180,
                )
                if probe.returncode == 42:
                    fallback_reason = (probe.stdout or "").strip().splitlines()[-1] if (probe.stdout or "").strip() else "blender cost gate exceeded budget"
                    print(f"[director_3d] {fallback_reason}; falling back to parallel Three.js renderer", flush=True)
                elif probe.returncode != 0:
                    fallback_reason = f"blender probe exited rc={probe.returncode}"
                    print(f"[director_3d] {fallback_reason}; falling back to parallel Three.js renderer", flush=True)
                else:
                    # Shard remaining frames 2..total_f across eff_workers parallel Blender processes
                    rem = total_f - 1
                    n_shards = min(eff_workers, max(1, rem))
                    chunk = (rem + n_shards - 1) // n_shards
                    shards: list[tuple[int, int]] = []
                    cur = 2
                    while cur <= total_f:
                        end_f = min(total_f, cur + chunk - 1)
                        shards.append((cur, end_f))
                        cur = end_f + 1

                    def _run_shard(rng: tuple[int, int]) -> subprocess.CompletedProcess[str]:
                        s_env = {
                            **os.environ,
                            "FRAME_START": str(rng[0]),
                            "FRAME_END": str(rng[1]),
                            "BLENDER_THREADS": str(max(1, (os.cpu_count() or 2) // len(shards))),
                            "BLENDER_WORKERS": str(len(shards)),
                        }
                        return subprocess.run(
                            bcmd, env=s_env, capture_output=True, text=True, timeout=int(blender_budget_s) + 120,
                        )

                    shard_ok = True
                    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
                        futs = [pool.submit(_run_shard, rng) for rng in shards]
                        for fut in as_completed(futs):
                            res = fut.result()
                            if res.returncode != 0:
                                shard_ok = False
                                fallback_reason = f"blender shard exited rc={res.returncode}"
                    pngs = sorted(frames_dir.glob("f_*.png"))
                    if shard_ok and len(pngs) >= total_f:
                        step = max(1, len(pngs) // 6)
                        sample_pngs = [pngs[min(len(pngs) - 1, i * step)] for i in range(6)]
                        contact_sheet = build_contact_sheet_png(sample_pngs, out / "contact_sheet.png", cols=3)
                        renderer_used = "blender_eevee_cycles_3d"
                        full_frame_count = len(pngs)
                        workers_used = len(shards)
                    elif not fallback_reason:
                        fallback_reason = f"blender produced {len(pngs)}/{total_f} frames"
                        print(f"[director_3d] {fallback_reason}; falling back to parallel Three.js renderer", flush=True)
            else:
                proc = subprocess.run(
                    bcmd,
                    capture_output=True, text=True, timeout=int(blender_budget_s) + 120,
                )
                pngs = sorted(frames_dir.glob("f_*.png"))
                if proc.returncode == 0 and pngs:
                    contact_sheet = build_contact_sheet_png(pngs[:6], out / "contact_sheet.png", cols=3)
                    renderer_used = "blender_eevee_cycles_3d"
                    full_frame_count = 0 if diagnostic_only else len(pngs)
                    workers_used = 1
                elif proc.returncode == 42:
                    fallback_reason = (proc.stdout or "").strip().splitlines()[-1] if (proc.stdout or "").strip() else "blender cost gate exceeded budget"
                    print(f"[director_3d] {fallback_reason}; falling back to parallel Three.js renderer", flush=True)
                else:
                    fallback_reason = f"blender exited rc={proc.returncode}"
                    print(f"[director_3d] {fallback_reason}; falling back to parallel Three.js renderer", flush=True)
        except subprocess.TimeoutExpired:
            fallback_reason = f"blender timed out after {int(blender_budget_s) + 120}s on CPU"
            print(f"[director_3d] {fallback_reason}; falling back to parallel Three.js renderer", flush=True)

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
            "--workers", str(eff_workers),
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
            workers_used = eff_workers
            try:
                meta = json.loads((proc.stdout or "").strip().splitlines()[-1])
                if isinstance(meta, dict) and meta.get("workers_used"):
                    workers_used = int(meta["workers_used"])
            except Exception:  # noqa: BLE001
                pass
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
        "fallback_reason": fallback_reason,
        "workers_used": workers_used,
        "elapsed_s": round(time.monotonic() - t_render0, 2),
    }
