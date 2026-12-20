#!/usr/bin/env python3
"""Headless CPU Blender BLENDER_WORKBENCH renderer & 1024x1024 composite builder.

Renders three fast geometry-inspection passes on CPU using Blender 4.5's
hardware-free Workbench rasterizer (wrapped in xvfb-run when headless on Linux):
  1. Clay Matcap (`workbench_clay.png`): exposes surface creases, blobs & proportions.
  2. Wireframe (`workbench_wire.png`): exposes edge flow, pole pinching & over-tessellation.
  3. Face Orientation (`workbench_normals.png`): blue = outward normals, red = flipped faces.

Then composes a single 1024x1024 2x2 labeled inspection PNG (`composite_inspection.png`)
combining Three.js PBR color + Workbench Clay Matcap + Wireframe + Face Orientation so
local CPU VLMs (Qwen3-VL-8B-Thinking) run their vision encoder ONCE per model.

Can run Three.js and Blender Workbench IN PARALLEL (`render_hybrid_parallel`) in CI!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def find_blender() -> str | None:
    env = os.environ.get("BONEDRY_BLENDER")
    if env:
        p = Path(env)
        if p.exists():
            return str(p)
        found = shutil.which(env)
        if found:
            return found
    found = shutil.which("blender")
    if found and "blender" in Path(found).name.lower():
        return found
    for cand in (
        "/opt/blender/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender",
        "/usr/local/bin/blender",
    ):
        if Path(cand).exists():
            return cand
    return None


def _detect_physical_cores() -> int:
    try:
        lscpu = shutil.which("lscpu")
        if lscpu:
            proc = subprocess.run([lscpu, "-p=Core,Socket"], capture_output=True, text=True, timeout=5)
            if proc.returncode == 0:
                cores = {ln.strip() for ln in proc.stdout.splitlines() if ln.strip() and not ln.startswith("#")}
                if cores:
                    return max(1, min(8, len(cores)))
    except Exception:
        pass
    cnt = os.cpu_count() or 4
    return max(1, min(8, cnt // 2 if cnt >= 4 else cnt))


def build_workbench_script(
    glb_path: Path,
    outdir: Path,
    *,
    width: int = 512,
    height: int = 512,
    threads: int | None = None,
) -> str:
    """Return a self-contained Blender 4.5 Python script for Clay/Wire/Face-Orientation passes."""
    eff_threads = int(threads or _detect_physical_cores())
    return f"""import json, math, os, sys
import bpy
from mathutils import Vector

GLB_PATH = {json.dumps(str(glb_path))}
OUTDIR = {json.dumps(str(outdir))}
RES_W = {int(width)}
RES_H = {int(height)}
THREADS = {eff_threads}

os.makedirs(OUTDIR, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB_PATH)

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = RES_W
scene.render.resolution_y = RES_H
scene.render.resolution_percentage = 100
scene.render.threads_mode = "FIXED"
scene.render.threads = THREADS
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False
if scene.world is None:
    scene.world = bpy.data.worlds.new("AgentRigWBWorld")
scene.world.color = (0.055, 0.070, 0.098)

meshes = [o for o in scene.objects if o.type == "MESH"]
if not meshes:
    print("WORKBENCH_JSON:" + json.dumps({{"ok": False, "error": "no mesh objects in GLB"}}))
    sys.exit(2)

# Compute combined world-space bounding box
mn = Vector((float("inf"), float("inf"), float("inf")))
mx = Vector((float("-inf"), float("-inf"), float("-inf")))
depsgraph = bpy.context.evaluated_depsgraph_get()
for obj in meshes:
    ev = obj.evaluated_get(depsgraph)
    for corner in ev.bound_box:
        wc = ev.matrix_world @ Vector(corner)
        mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
        mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)

center = (mn + mx) * 0.5
ext = mx - mn
radius = max(0.25, ext.length * 0.5)

cam_data = bpy.data.cameras.new("WBCam")
cam_data.lens = 45.0
cam_obj = bpy.data.objects.new("WBCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

# Three-quarter front-right elevated angle matching AgentRig hero turnaround
view_dir = Vector((0.82, -0.78, 0.42)).normalized()
dist = radius * 2.55
cam_obj.location = center + view_dir * dist
direction = center - cam_obj.location
cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

clay_path = os.path.join(OUTDIR, "workbench_clay.png")
wire_path = os.path.join(OUTDIR, "workbench_wire.png")
norm_path = os.path.join(OUTDIR, "workbench_normals.png")

def _set_workbench_clay():
    scene.render.engine = "BLENDER_WORKBENCH"
    sh = scene.display.shading
    try:
        sh.light = "MATCAP"
    except Exception:
        sh.light = "STUDIO"
    sh.color_type = "SINGLE"
    sh.single_color = (0.76, 0.72, 0.67)
    sh.show_cavity = True
    sh.show_shadows = True
    sh.show_object_outline = True
    sh.object_outline_color = (0.08, 0.10, 0.14)

_set_workbench_clay()
scene.render.filepath = clay_path
bpy.ops.render.render(write_still=True)

def _try_viewport_pass(filepath, *, wire=False, face_orientation=False):
    # Attempt native 3D viewport OpenGL pass (supports wireframe + face orientation overlays directly).
    if not bpy.context.screen:
        return False
    area = next((a for a in bpy.context.screen.areas if a.type == "VIEW_3D"), None)
    if area is None:
        return False
    space = area.spaces.active
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    if space is None or region is None:
        return False
    space.region_3d.view_perspective = "CAMERA"
    space.shading.type = "SOLID"
    space.shading.light = "FLAT" if face_orientation else "STUDIO"
    space.shading.color_type = "SINGLE"
    space.shading.single_color = (0.80, 0.83, 0.88)
    space.overlay.show_overlays = True
    space.overlay.show_floor = False
    space.overlay.show_axis_x = False
    space.overlay.show_axis_y = False
    space.overlay.show_cursor = False
    space.overlay.show_outline_selected = False
    space.overlay.show_wireframes = bool(wire)
    space.overlay.wireframe_threshold = 1.0
    space.overlay.show_face_orientation = bool(face_orientation)
    scene.render.filepath = filepath
    try:
        with bpy.context.temp_override(area=area, region=region):
            bpy.ops.render.opengl(write_still=True)
        return os.path.isfile(filepath) and os.path.getsize(filepath) > 0
    except Exception:
        return False

wire_mode = "opengl"
if not _try_viewport_pass(wire_path, wire=True, face_orientation=False):
    # Pure headless Workbench fallback: add thin non-destructive Wireframe modifier
    wire_mode = "workbench_wire_mod"
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.86, 0.89, 0.94)
    added_mods = []
    for idx, obj in enumerate(meshes):
        mod = obj.modifiers.new(name="__AgentRigWire", type="WIREFRAME")
        mod.thickness = max(0.0015, radius * 0.0035)
        mod.use_replace = False
        mod.use_boundary = True
        added_mods.append((obj, mod))
    scene.render.filepath = wire_path
    bpy.ops.render.render(write_still=True)
    for obj, mod in added_mods:
        obj.modifiers.remove(mod)

norm_mode = "opengl"
if not _try_viewport_pass(norm_path, wire=False, face_orientation=True):
    # Pure headless fallback: Backfacing Geometry shader in EEVEE/Workbench-style flat shading
    norm_mode = "backfacing_shader"
    mat = bpy.data.materials.new("__AgentRigFaceOrient")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    # Blender Face Orientation convention: Blue = outward front face, Red = inverted backface
    mix.inputs[6].default_value = (0.12, 0.42, 0.94, 1.0)
    mix.inputs[7].default_value = (0.94, 0.16, 0.16, 1.0)
    nt.links.new(geom.outputs["Backfacing"], mix.inputs[0])
    nt.links.new(mix.outputs[2], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])
    saved_mats = []
    for obj in meshes:
        saved_mats.append((obj, list(obj.data.materials)))
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    try:
        engines = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_WORKBENCH"
    except Exception:
        scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "FLAT"
    scene.display.shading.color_type = "MATERIAL"
    scene.render.filepath = norm_path
    bpy.ops.render.render(write_still=True)
    for obj, mats in saved_mats:
        obj.data.materials.clear()
        for m in mats:
            obj.data.materials.append(m)

print("WORKBENCH_JSON:" + json.dumps({{
    "ok": True,
    "clay": clay_path,
    "wireframe": wire_path,
    "normals": norm_path,
    "wire_mode": wire_mode,
    "normals_mode": norm_mode,
    "threads": THREADS,
}}))
"""


def render_workbench_passes(
    glb_path: Path,
    outdir: Path,
    *,
    blender_bin: str | None = None,
    width: int = 512,
    height: int = 512,
    timeout: int = 120,
) -> dict[str, Any]:
    """Render Clay Matcap, Wireframe, and Face Orientation PNGs via headless Blender Workbench."""
    t0 = time.monotonic()
    blender = blender_bin or find_blender()
    if not blender:
        return {"ok": False, "skipped": True, "reason": "blender binary not found", "passes": {}}
    glb = Path(glb_path)
    if not glb.is_file():
        return {"ok": False, "skipped": False, "reason": f"GLB not found: {glb}", "passes": {}}

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    script_txt = build_workbench_script(glb.resolve(), out.resolve(), width=width, height=height)
    cfg_dir = tempfile.mkdtemp(prefix="agentrig_wb_cfg_")
    script_file = out / "_wb_render.py"
    script_file.write_text(script_txt, encoding="utf-8")

    env = os.environ.copy()
    env["BLENDER_USER_CONFIG"] = cfg_dir
    env["BLENDER_USER_EXTENSIONS"] = cfg_dir
    cmd: list[str] = []
    xvfb = shutil.which("xvfb-run")
    if os.name != "nt" and not env.get("DISPLAY") and xvfb:
        cmd += [xvfb, "-a"]
    cmd += [blender, "-b", "--factory-startup", "--python", str(script_file)]

    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "skipped": False, "reason": f"blender workbench timed out after {timeout}s", "passes": {}}
    finally:
        shutil.rmtree(cfg_dir, ignore_errors=True)
        try:
            script_file.unlink()
        except OSError:
            pass

    elapsed_s = round(time.monotonic() - t0, 2)
    passes: dict[str, str] = {}
    for key, fname in (("clay", "workbench_clay.png"), ("wireframe", "workbench_wire.png"), ("normals", "workbench_normals.png")):
        fp = out / fname
        if fp.is_file() and fp.stat().st_size > 0:
            passes[key] = str(fp)

    meta: dict[str, Any] = {}
    for ln in (proc.stdout or "").splitlines():
        if ln.startswith("WORKBENCH_JSON:"):
            try:
                meta = json.loads(ln[len("WORKBENCH_JSON:"):])
            except json.JSONDecodeError:
                pass
    ok = bool(passes.get("clay") and passes.get("wireframe") and passes.get("normals"))
    return {
        "ok": ok,
        "skipped": False,
        "elapsed_s": elapsed_s,
        "passes": passes,
        "wire_mode": meta.get("wire_mode"),
        "normals_mode": meta.get("normals_mode"),
        "threads": meta.get("threads"),
        "rc": proc.returncode,
        "stderr_tail": (proc.stderr or "").strip()[-240:] if not ok else "",
    }


def compose_inspection_sheet(
    threejs_shots: list[Path],
    wb_passes: dict[str, Path],
    out_path: Path,
    *,
    size: int = 1024,
) -> Path | None:
    """Assemble ONE crisp `1024x1024` 2x2 inspection composite PNG from Three.js PBR + Workbench passes."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None

    # Build ordered 4-tile candidates:
    # Tile 1: Three.js PBR Hero (three_quarter / hero / contact crop / first shot)
    # Tile 2: Workbench Clay Matcap (or Three.js side_profile fallback)
    # Tile 3: Workbench Wireframe (or Three.js front fallback)
    # Tile 4: Workbench Face Orientation (or Three.js back fallback)
    by_stem = {p.stem.lower(): p for p in threejs_shots if p.is_file()}
    pbr_hero = (
        by_stem.get("three_quarter")
        or by_stem.get("side_profile")
        or by_stem.get("front")
        or (threejs_shots[0] if threejs_shots and threejs_shots[0].is_file() else None)
    )
    fallback_side = by_stem.get("side_profile") or by_stem.get("left") or pbr_hero
    fallback_front = by_stem.get("front") or by_stem.get("three_quarter_back") or pbr_hero
    fallback_back = by_stem.get("back") or by_stem.get("top") or fallback_front

    tiles: list[tuple[str, Path | None]] = [
        ("1 THREEJS PBR COLOR", pbr_hero or wb_passes.get("clay")),
        (
            "2 WORKBENCH CLAY MATCAP" if wb_passes.get("clay") else "2 PBR SIDE PROFILE",
            wb_passes.get("clay") or fallback_side,
        ),
        (
            "3 WORKBENCH WIREFRAME" if wb_passes.get("wireframe") else "3 PBR FRONT VIEW",
            wb_passes.get("wireframe") or fallback_front,
        ),
        (
            "4 FACE ORIENT (BLUE=OUT RED=FLIP)" if wb_passes.get("normals") else "4 PBR BACK VIEW",
            wb_passes.get("normals") or fallback_back,
        ),
    ]
    if not any(p is not None and Path(p).is_file() for _, p in tiles):
        return None

    canvas_sz = max(512, int(size))
    tile_w = canvas_sz // 2
    tile_h = canvas_sz // 2
    label_h = 26
    img_h = tile_h - label_h

    sheet = Image.new("RGB", (canvas_sz, canvas_sz), (13, 17, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    loaded_tiles = 0

    for idx, (label, img_p) in enumerate(tiles):
        col = idx % 2
        row = idx // 2
        x0 = col * tile_w
        y0 = row * tile_h
        if img_p is not None and Path(img_p).is_file():
            try:
                with Image.open(img_p) as im:
                    rgb = im.convert("RGB")
                    scale = min(tile_w / max(1, rgb.width), img_h / max(1, rgb.height))
                    nw = max(1, int(round(rgb.width * scale)))
                    nh = max(1, int(round(rgb.height * scale)))
                    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
                    px = x0 + (tile_w - nw) // 2
                    py = y0 + (img_h - nh) // 2
                    sheet.paste(resized, (px, py))
                    loaded_tiles += 1
            except Exception:
                pass
        draw.rectangle([x0, y0 + img_h, x0 + tile_w - 1, y0 + tile_h - 1], fill=(16, 22, 32))
        draw.text((x0 + 10, y0 + img_h + 7), label[:44], fill=(214, 224, 240), font=font)
        # Thin 1px divider grid
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(34, 44, 62), width=1)

    if loaded_tiles == 0:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)
    return out_path if out_path.is_file() else None


def render_hybrid_parallel(
    glb_path: Path,
    outdir: Path,
    *,
    mode: str = "character",
    repo_root: Path = ROOT,
    timeout: int = 240,
    enable_workbench: bool = True,
) -> dict[str, Any]:
    """Run Three.js PBR rendering and Blender Workbench topology rendering IN PARALLEL on CI/CPU.

    Produces:
      - Three.js `beauty.contact.png` (or `castle.contact.png`) + `shots/*.png`
      - Blender Workbench `workbench_clay.png`, `workbench_wire.png`, `workbench_normals.png`
      - Single `1024x1024` `composite_inspection.png` for single-pass CPU VLM judging
    """
    t0 = time.monotonic()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    glb = Path(glb_path)
    node = shutil.which("node")
    render_js = Path(repo_root) / "verify" / "web" / "render_shots.mjs"
    blender = find_blender() if enable_workbench else None

    def _run_threejs() -> dict[str, Any]:
        if not node or not render_js.is_file() or not glb.is_file():
            return {"ok": False, "rc": 3, "reason": "node/render_shots.mjs unavailable", "shots": [], "sheet": None}
        proc = subprocess.run(
            [
                node,
                str(render_js),
                "--file",
                str(glb),
                "--outdir",
                str(out),
                "--mode",
                mode,
                "--json",
                str(out / "index.json"),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        sheet = out / ("castle.contact.png" if mode == "castle" else "beauty.contact.png")
        shots = sorted((out / "shots").glob("*.png")) if (out / "shots").is_dir() else []
        return {
            "ok": proc.returncode == 0 and (sheet.is_file() or bool(shots)),
            "rc": proc.returncode,
            "sheet": str(sheet) if sheet.is_file() else None,
            "shots": [str(s) for s in shots],
            "stderr_tail": (proc.stderr or "").strip()[-240:],
        }

    def _run_wb() -> dict[str, Any]:
        if not blender or not glb.is_file():
            return {"ok": False, "skipped": True, "reason": "blender unavailable", "passes": {}}
        return render_workbench_passes(glb, out / "workbench", blender_bin=blender, timeout=min(timeout, 150))

    if node and render_js.is_file() and blender:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tj = pool.submit(_run_threejs)
            f_wb = pool.submit(_run_wb)
            tj_res = f_tj.result()
            wb_res = f_wb.result()
    else:
        tj_res = _run_threejs()
        wb_res = _run_wb()

    shots = [Path(s) for s in (tj_res.get("shots") or []) if Path(s).is_file()]
    wb_passes = {k: Path(v) for k, v in (wb_res.get("passes") or {}).items() if Path(v).is_file()}
    sheet_p = Path(tj_res["sheet"]) if tj_res.get("sheet") and Path(tj_res["sheet"]).is_file() else None

    comp_p = compose_inspection_sheet(shots, wb_passes, out / "composite_inspection.png", size=1024)
    # Ordered image list for downstream judges: composite first, then Three.js beauty sheet & individual views
    images: list[Path] = []
    if comp_p is not None:
        images.append(comp_p)
    if sheet_p is not None:
        images.append(sheet_p)
    images.extend(shots)
    for k in ("clay", "wireframe", "normals"):
        if k in wb_passes:
            images.append(wb_passes[k])

    return {
        "ok": bool(images),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "parallel": bool(node and render_js.is_file() and blender),
        "composite_sheet": str(comp_p) if comp_p else None,
        "beauty_sheet": str(sheet_p) if sheet_p else None,
        "threejs": tj_res,
        "workbench": wb_res,
        "images": [str(p) for p in images],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Headless Blender BLENDER_WORKBENCH & hybrid composite renderer.")
    ap.add_argument("--file", required=True, help="Input GLB path")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--mode", default="character", help="Render mode (character|castle|architecture)")
    ap.add_argument("--workbench-only", action="store_true", help="Only run Blender Workbench passes")
    args = ap.parse_args(argv)
    if args.workbench_only:
        res = render_workbench_passes(Path(args.file), Path(args.outdir))
    else:
        res = render_hybrid_parallel(Path(args.file), Path(args.outdir), mode=args.mode)
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
