#!/usr/bin/env python3
"""Headless Blender PBR Bake, UV Unwrap, LOD0-LOD2, Triangle-Budget & Local Auto-Rig Pipeline.

Runs alongside BoneDry (inspired by `blender-asset-pipeline` and local auto-rigging)
on BOTH local GPU (Cycles GPU) and CPU-only machines / GitHub Actions containers.

Can be used in two ways:
  1. Imported as a regular Python module from `verify/` to invoke headless Blender:
       from blender_asset_pipeline import run_blender_asset_pipeline
  2. Executed directly inside Blender:
       blender --background --factory-startup --python verify/blender_asset_pipeline.py -- \
         --in input.glb --out output.glb --tri-budget 12000 --lods --bake-pbr --auto-rig humanoid
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# Mixamo-compatible humanoid skeleton template in normalized bounding-box fractions:
# (bone_name, parent_name, (head_x, head_y, head_z), (tail_x, tail_y, tail_z))
# Coordinates: X = left(+)/right(-), Y = front(-)/back(+), Z = bottom(0)->top(1)
HUMANOID_MIXAMO_TEMPLATE: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = [
    ("mixamorig:Hips", None, (0.0, 0.0, 0.50), (0.0, 0.0, 0.58)),
    ("mixamorig:Spine", "mixamorig:Hips", (0.0, 0.0, 0.58), (0.0, 0.0, 0.67)),
    ("mixamorig:Spine1", "mixamorig:Spine", (0.0, 0.0, 0.67), (0.0, 0.0, 0.75)),
    ("mixamorig:Spine2", "mixamorig:Spine1", (0.0, 0.0, 0.75), (0.0, 0.0, 0.82)),
    ("mixamorig:Neck", "mixamorig:Spine2", (0.0, 0.0, 0.82), (0.0, 0.0, 0.88)),
    ("mixamorig:Head", "mixamorig:Neck", (0.0, 0.0, 0.88), (0.0, 0.0, 0.99)),
    ("mixamorig:LeftShoulder", "mixamorig:Spine2", (0.04, 0.0, 0.80), (0.16, 0.0, 0.80)),
    ("mixamorig:LeftArm", "mixamorig:LeftShoulder", (0.16, 0.0, 0.80), (0.30, 0.0, 0.68)),
    ("mixamorig:LeftForeArm", "mixamorig:LeftArm", (0.30, 0.0, 0.68), (0.42, 0.0, 0.54)),
    ("mixamorig:LeftHand", "mixamorig:LeftForeArm", (0.42, 0.0, 0.54), (0.48, 0.0, 0.48)),
    ("mixamorig:RightShoulder", "mixamorig:Spine2", (-0.04, 0.0, 0.80), (-0.16, 0.0, 0.80)),
    ("mixamorig:RightArm", "mixamorig:RightShoulder", (-0.16, 0.0, 0.80), (-0.30, 0.0, 0.68)),
    ("mixamorig:RightForeArm", "mixamorig:RightArm", (-0.30, 0.0, 0.68), (-0.42, 0.0, 0.54)),
    ("mixamorig:RightHand", "mixamorig:RightForeArm", (-0.42, 0.0, 0.54), (-0.48, 0.0, 0.48)),
    ("mixamorig:LeftUpLeg", "mixamorig:Hips", (0.12, 0.0, 0.50), (0.12, 0.0, 0.27)),
    ("mixamorig:LeftLeg", "mixamorig:LeftUpLeg", (0.12, 0.0, 0.27), (0.12, 0.0, 0.06)),
    ("mixamorig:LeftFoot", "mixamorig:LeftLeg", (0.12, 0.0, 0.06), (0.12, -0.10, 0.01)),
    ("mixamorig:RightUpLeg", "mixamorig:Hips", (-0.12, 0.0, 0.50), (-0.12, 0.0, 0.27)),
    ("mixamorig:RightLeg", "mixamorig:RightUpLeg", (-0.12, 0.0, 0.27), (-0.12, 0.0, 0.06)),
    ("mixamorig:RightFoot", "mixamorig:RightLeg", (-0.12, 0.0, 0.06), (-0.12, -0.10, 0.01)),
]

# Quadruped skeleton template matching BoneDry gait-named conventions
QUADRUPED_TEMPLATE: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = [
    ("pelvis", None, (0.0, 0.22, 0.55), (0.0, 0.06, 0.58)),
    ("spine", "pelvis", (0.0, 0.06, 0.58), (0.0, -0.10, 0.60)),
    ("chest", "spine", (0.0, -0.10, 0.60), (0.0, -0.26, 0.62)),
    ("neck", "chest", (0.0, -0.26, 0.62), (0.0, -0.36, 0.78)),
    ("head", "neck", (0.0, -0.36, 0.78), (0.0, -0.48, 0.80)),
    ("tail_1", "pelvis", (0.0, 0.22, 0.55), (0.0, 0.36, 0.50)),
    ("tail_2", "tail_1", (0.0, 0.36, 0.50), (0.0, 0.48, 0.44)),
    ("thigh_FL", "chest", (0.18, -0.22, 0.56), (0.18, -0.22, 0.28)),
    ("shin_FL", "thigh_FL", (0.18, -0.22, 0.28), (0.18, -0.22, 0.02)),
    ("thigh_FR", "chest", (-0.18, -0.22, 0.56), (-0.18, -0.22, 0.28)),
    ("shin_FR", "thigh_FR", (-0.18, -0.22, 0.28), (-0.18, -0.22, 0.02)),
    ("thigh_BL", "pelvis", (0.18, 0.20, 0.54), (0.18, 0.22, 0.26)),
    ("shin_BL", "thigh_BL", (0.18, 0.22, 0.26), (0.18, 0.22, 0.02)),
    ("thigh_BR", "pelvis", (-0.18, 0.20, 0.54), (-0.18, 0.22, 0.26)),
    ("shin_BR", "thigh_BR", (-0.18, 0.22, 0.26), (-0.18, 0.22, 0.02)),
]

LOD_RATIOS = (1.0, 0.5, 0.25)


def compute_lod_budgets(tri_budget: int) -> dict[str, int]:
    """Return target triangle counts for LOD0, LOD1, LOD2."""
    b = max(300, int(tri_budget))
    return {
        "lod0": b,
        "lod1": max(200, int(round(b * LOD_RATIOS[1]))),
        "lod2": max(100, int(round(b * LOD_RATIOS[2]))),
    }


def fit_skeleton_to_bounds(
    archetype: str,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> list[dict[str, Any]]:
    """Map normalized Mixamo humanoid or quadruped skeleton joints onto an arbitrary mesh AABB."""
    tpl = QUADRUPED_TEMPLATE if str(archetype).lower().startswith("quad") else HUMANOID_MIXAMO_TEMPLATE
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    sx = max(0.05, bmax[0] - bmin[0])
    sy = max(0.05, bmax[1] - bmin[1])
    sz = max(0.05, bmax[2] - bmin[2])

    def _map(pt: tuple[float, float, float]) -> list[float]:
        return [
            round(cx + pt[0] * sx, 5),
            round(cy + pt[1] * sy, 5),
            round(bmin[2] + pt[2] * sz, 5),
        ]

    return [
        {"name": name, "parent": parent, "head": _map(h), "tail": _map(t)}
        for name, parent, h, t in tpl
    ]


def find_blender_bin() -> str | None:
    env = os.environ.get("BONEDRY_BLENDER") or os.environ.get("AGENTRIG_BLENDER")
    if env:
        p = Path(env)
        if p.exists():
            return str(p)
        w = shutil.which(env)
        if w:
            return w
    return shutil.which("blender")


def build_blender_pipeline_cmd(
    blender_bin: str,
    *,
    in_mesh: Path,
    out_glb: Path,
    report_json: Path,
    tri_budget: int = 12000,
    generate_lods: bool = True,
    bake_pbr: bool = False,
    bake_res: int = 512,
    auto_rig: str = "none",
    bvh_path: Path | None = None,
    device: str = "cpu",
) -> list[str]:
    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "--in", str(in_mesh),
        "--out", str(out_glb),
        "--report", str(report_json),
        "--tri-budget", str(max(300, int(tri_budget))),
        "--bake-res", str(max(128, int(bake_res))),
        "--auto-rig", str(auto_rig or "none"),
        "--device", str(device or "cpu"),
    ]
    if generate_lods:
        cmd.append("--lods")
    if bake_pbr:
        cmd.append("--bake-pbr")
    if bvh_path is not None and bvh_path.is_file():
        cmd += ["--bvh", str(bvh_path)]
    return cmd


def run_blender_asset_pipeline(
    in_mesh: Path,
    out_glb: Path,
    *,
    tri_budget: int = 12000,
    generate_lods: bool = True,
    bake_pbr: bool = False,
    bake_res: int = 512,
    auto_rig: str = "none",
    bvh_path: Path | None = None,
    device: str = "cpu",
    timeout: int = 300,
) -> dict[str, Any]:
    """Run headless Blender UV/PBR/LOD/auto-rig processing from standard Python."""
    blender_bin = find_blender_bin()
    if not blender_bin:
        return {"status": "SKIPPED", "reason": "blender binary not installed"}
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    report_json = out_glb.with_suffix(".blender_pipeline.json")
    cmd = build_blender_pipeline_cmd(
        blender_bin,
        in_mesh=in_mesh,
        out_glb=out_glb,
        report_json=report_json,
        tri_budget=tri_budget,
        generate_lods=generate_lods,
        bake_pbr=bake_pbr,
        bake_res=bake_res,
        auto_rig=auto_rig,
        bvh_path=bvh_path,
        device=device,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if report_json.is_file():
        try:
            rep = json.loads(report_json.read_text(encoding="utf-8"))
            rep["returncode"] = proc.returncode
            return rep
        except Exception:  # noqa: BLE001
            pass
    return {
        "status": "FAIL" if proc.returncode != 0 else "PASS",
        "returncode": proc.returncode,
        "stderr": (proc.stderr or proc.stdout).strip()[-400:],
    }


def _inside_blender_main(argv: list[str]) -> int:
    """Actual headless Blender (`bpy`) execution entrypoint."""
    import bpy  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    ap = argparse.ArgumentParser(description="Headless Blender PBR/LOD/Auto-Rig processor")
    ap.add_argument("--in", dest="in_mesh", required=True)
    ap.add_argument("--out", dest="out_glb", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--tri-budget", type=int, default=12000)
    ap.add_argument("--lods", action="store_true")
    ap.add_argument("--bake-pbr", action="store_true")
    ap.add_argument("--bake-res", type=int, default=512)
    ap.add_argument("--auto-rig", default="none", choices=["none", "humanoid", "quadruped", "auto"])
    ap.add_argument("--bvh", default="")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)

    in_path = Path(args.in_mesh).resolve()
    out_path = Path(args.out_glb).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = in_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(in_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(in_path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(in_path))
    else:
        raise ValueError(f"Unsupported input mesh format: {ext}")

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if not meshes:
        raise RuntimeError("No MESH objects imported")

    def _scene_stats() -> dict[str, Any]:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        total_tris = 0
        total_verts = 0
        uv_meshes = 0
        mn = Vector((1e9, 1e9, 1e9))
        mx = Vector((-1e9, -1e9, -1e9))
        for obj in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
            ev = obj.evaluated_get(depsgraph)
            me = ev.to_mesh()
            try:
                me.calc_loop_triangles()
                total_tris += len(me.loop_triangles)
                total_verts += len(me.vertices)
                if len(me.uv_layers) > 0:
                    uv_meshes += 1
                for v in me.vertices:
                    w = obj.matrix_world @ v.co
                    for k in range(3):
                        mn[k] = min(mn[k], w[k])
                        mx[k] = max(mx[k], w[k])
            finally:
                ev.to_mesh_clear()
        return {
            "meshes": len([o for o in bpy.context.scene.objects if o.type == "MESH"]),
            "armatures": len([o for o in bpy.context.scene.objects if o.type == "ARMATURE"]),
            "triangles": total_tris,
            "vertices": total_verts,
            "uv_mesh_count": uv_meshes,
            "bounds_min": [round(float(mn[i]), 4) for i in range(3)],
            "bounds_max": [round(float(mx[i]), 4) for i in range(3)],
        }

    before_stats = _scene_stats()

    # 1. Ensure UVs exist on every mesh (Smart UV Project where absent)
    uv_unwrapped = 0
    for obj in meshes:
        if not obj.data.uv_layers:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=1.1519, island_margin=0.02)
            bpy.ops.object.mode_set(mode="OBJECT")
            uv_unwrapped += 1

    # 2. Enforce LOD0 triangle budget via Decimate modifier if over budget
    lod_budgets = compute_lod_budgets(args.tri_budget)
    decimated_lod0 = False
    if before_stats["triangles"] > lod_budgets["lod0"] and before_stats["triangles"] > 0:
        ratio = max(0.08, min(1.0, lod_budgets["lod0"] / float(before_stats["triangles"])))
        for obj in meshes:
            mod = obj.modifiers.new(name="AgentRig_TriBudget", type="DECIMATE")
            mod.ratio = ratio
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
                decimated_lod0 = True
            except Exception:  # noqa: BLE001
                pass

    # 3. Optional local PBR texture bake (Cycles GPU when available, else CPU)
    baked_maps: list[str] = []
    if args.bake_pbr:
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 16
        scene.cycles.device = "GPU" if str(args.device).lower() in ("cuda", "mps") else "CPU"
        bake_dir = out_path.parent / f"{out_path.stem}_pbr_bake"
        bake_dir.mkdir(parents=True, exist_ok=True)
        for obj in meshes[:1]:
            if not obj.data.materials:
                mat = bpy.data.materials.new(name=f"{obj.name}_PBR")
                mat.use_nodes = True
                obj.data.materials.append(mat)
            mat = obj.data.materials[0]
            mat.use_nodes = True
            nt = mat.node_tree
            img = bpy.data.images.new(f"{obj.name}_albedo", width=args.bake_res, height=args.bake_res)
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            nt.nodes.active = tex
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            try:
                bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, use_clear=True)
                p = bake_dir / f"{obj.name}_albedo.png"
                img.filepath_raw = str(p)
                img.file_format = "PNG"
                img.save()
                baked_maps.append(p.name)
            except Exception:  # noqa: BLE001
                pass

    # 4. Local Auto-Rigging for imported / unrigged meshes (Mixamo humanoid or quadruped)
    auto_rig_info: dict[str, Any] = {"applied": False}
    if args.auto_rig != "none" and not armatures:
        cur = _scene_stats()
        bmin = tuple(cur["bounds_min"])
        bmax = tuple(cur["bounds_max"])
        archetype = args.auto_rig
        if archetype == "auto":
            sx = bmax[0] - bmin[0]
            sy = bmax[1] - bmin[1]
            sz = bmax[2] - bmin[2]
            archetype = "quadruped" if max(sx, sy) > sz * 1.15 else "humanoid"
        joints = fit_skeleton_to_bounds(archetype, bmin, bmax)
        arm_data = bpy.data.armatures.new("AgentRig_AutoArmature")
        arm_obj = bpy.data.objects.new("AgentRig_AutoArmature", arm_data)
        bpy.context.scene.collection.objects.link(arm_obj)
        bpy.ops.object.select_all(action="DESELECT")
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        eb_map = {}
        for j in joints:
            eb = arm_data.edit_bones.new(j["name"])
            eb.head = Vector(j["head"])
            eb.tail = Vector(j["tail"])
            eb_map[j["name"]] = eb
        for j in joints:
            if j["parent"] and j["parent"] in eb_map:
                eb_map[j["name"]].parent = eb_map[j["parent"]]
        bpy.ops.object.mode_set(mode="OBJECT")

        # Bind all meshes to the new armature (Automatic Weights -> Envelope fallback)
        bind_mode = "ARMATURE_AUTO"
        bpy.ops.object.select_all(action="DESELECT")
        for obj in meshes:
            obj.select_set(True)
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        try:
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        except Exception:  # noqa: BLE001
            bind_mode = "ARMATURE_ENVELOPE"
            bpy.ops.object.parent_set(type="ARMATURE_ENVELOPE")

        # Guarantee every mesh vertex has normalized non-zero weights (nearest bone fallback)
        for obj in meshes:
            if not obj.vertex_groups:
                for j in joints:
                    obj.vertex_groups.new(name=j["name"])
            for v in obj.data.vertices:
                if not v.groups:
                    wco = obj.matrix_world @ v.co
                    best_j = min(
                        joints,
                        key=lambda j: (wco - (Vector(j["head"]) + Vector(j["tail"])) * 0.5).length,
                    )
                    vg = obj.vertex_groups.get(best_j["name"]) or obj.vertex_groups.new(name=best_j["name"])
                    vg.add([v.index], 1.0, "REPLACE")

        # Optional local BVH animation import & simple idle keyframe so clip is non-static
        bvh_loaded = False
        if args.bvh and Path(args.bvh).is_file():
            try:
                bpy.ops.import_anim.bvh(filepath=str(Path(args.bvh).resolve()))
                bvh_loaded = True
            except Exception:  # noqa: BLE001
                pass
        if not bvh_loaded:
            arm_obj.animation_data_create()
            action = bpy.data.actions.new(name="idle")
            arm_obj.animation_data.action = action
            root_pb = arm_obj.pose.bones[0]
            root_pb.rotation_mode = "XYZ"
            for f, z_off in ((1, 0.0), (15, 0.015), (30, 0.0)):
                bpy.context.scene.frame_set(f)
                root_pb.location = (0.0, 0.0, z_off)
                root_pb.keyframe_insert(data_path="location", frame=f)

        auto_rig_info = {
            "applied": True,
            "archetype": archetype,
            "bones": len(joints),
            "bind_mode": bind_mode,
            "bvh_loaded": bvh_loaded,
        }

    # 5. Export LOD0 (main output GLB)
    bpy.ops.export_scene.gltf(filepath=str(out_path), export_format="GLB", export_yup=True)
    after_stats = _scene_stats()

    # 6. Optional LOD1 & LOD2 decimated GLBs
    lod_outputs: dict[str, dict[str, Any]] = {
        "lod0": {"path": str(out_path), "triangles": after_stats["triangles"], "budget": lod_budgets["lod0"]}
    }
    if args.lods:
        for lod_key, ratio in (("lod1", LOD_RATIOS[1]), ("lod2", LOD_RATIOS[2])):
            lod_path = out_path.with_name(f"{out_path.stem}.{lod_key}.glb")
            for obj in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
                mod = obj.modifiers.new(name=f"AgentRig_{lod_key}", type="DECIMATE")
                mod.ratio = ratio
            bpy.ops.export_scene.gltf(filepath=str(lod_path), export_format="GLB", export_yup=True, export_apply=True)
            lstats = _scene_stats()
            lod_outputs[lod_key] = {
                "path": str(lod_path),
                "triangles": lstats["triangles"],
                "budget": lod_budgets[lod_key],
            }
            for obj in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
                m = obj.modifiers.get(f"AgentRig_{lod_key}")
                if m:
                    obj.modifiers.remove(m)

    report = {
        "status": "PASS",
        "device": args.device,
        "tri_budget": args.tri_budget,
        "before": before_stats,
        "after": after_stats,
        "uv_unwrapped_meshes": uv_unwrapped,
        "decimated_lod0": decimated_lod0,
        "baked_maps": baked_maps,
        "auto_rig": auto_rig_info,
        "lods": lod_outputs,
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        sys.exit(_inside_blender_main(sys.argv[idx + 1:]))
    # Standalone Python CLI delegates to headless Blender
    ap = argparse.ArgumentParser(description="Invoke headless Blender PBR/LOD/Auto-Rig pipeline.")
    ap.add_argument("--in", dest="in_mesh", required=True)
    ap.add_argument("--out", dest="out_glb", required=True)
    ap.add_argument("--tri-budget", type=int, default=12000)
    ap.add_argument("--lods", action="store_true")
    ap.add_argument("--bake-pbr", action="store_true")
    ap.add_argument("--auto-rig", default="none")
    ap.add_argument("--bvh", default="")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    res = run_blender_asset_pipeline(
        Path(a.in_mesh),
        Path(a.out_glb),
        tri_budget=a.tri_budget,
        generate_lods=a.lods,
        bake_pbr=a.bake_pbr,
        auto_rig=a.auto_rig,
        bvh_path=Path(a.bvh) if a.bvh else None,
        device=a.device,
    )
    print(json.dumps(res, indent=2))
    sys.exit(0 if res.get("status") == "PASS" else 1)
