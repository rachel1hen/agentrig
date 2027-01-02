#!/usr/bin/env python3
"""Headless Blender PBR Bake, UV Unwrap, LOD0-LOD2, Triangle-Budget & Local Auto-Rig Pipeline.

Runs alongside BoneDry (inspired by `blender-asset-pipeline` and local auto-rigging)
on BOTH local GPU (Cycles GPU) and CPU-only machines / GitHub Actions containers,
and also provides a pure-Python glTF 2.0 segment-LBS fallback (`autorig_glb_python_fallback`)
when headless Blender is not installed on bare CI runners.

Can be used in two ways:
  1. Imported as a regular Python module from `verify/` to invoke headless Blender:
       from blender_asset_pipeline import run_blender_asset_pipeline, autorig_glb_python_fallback
  2. Executed directly inside Blender:
       blender --background --factory-startup --python verify/blender_asset_pipeline.py -- \
         --in input.glb --out output.glb --tri-budget 12000 --lods --bake-pbr --auto-rig humanoid
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

AUTO_RIG_CHOICES = ("none", "humanoid", "quadruped", "winged_biped", "mechanical_prop", "auto")

# Mixamo-compatible humanoid skeleton template in normalized bounding-box fractions:
# (bone_name, parent_name, (head_x, head_y, head_z), (tail_x, tail_y, tail_z))
# Canonical template coordinates: X = left(+)/right(-), Y = front(-)/back(+), Z = bottom(0)->top(1)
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
# Note: tail_1 starts slightly behind pelvis so parent->child joint distance > 0 (passes critic zero_length_bone)
QUADRUPED_TEMPLATE: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = [
    ("pelvis", None, (0.0, 0.22, 0.55), (0.0, 0.06, 0.58)),
    ("spine", "pelvis", (0.0, 0.06, 0.58), (0.0, -0.10, 0.60)),
    ("chest", "spine", (0.0, -0.10, 0.60), (0.0, -0.26, 0.62)),
    ("neck", "chest", (0.0, -0.26, 0.62), (0.0, -0.36, 0.78)),
    ("head", "neck", (0.0, -0.36, 0.78), (0.0, -0.48, 0.80)),
    ("tail_1", "pelvis", (0.0, 0.28, 0.55), (0.0, 0.39, 0.50)),
    ("tail_2", "tail_1", (0.0, 0.39, 0.50), (0.0, 0.48, 0.44)),
    ("thigh_FL", "chest", (0.18, -0.22, 0.56), (0.18, -0.22, 0.28)),
    ("shin_FL", "thigh_FL", (0.18, -0.22, 0.28), (0.18, -0.22, 0.02)),
    ("thigh_FR", "chest", (-0.18, -0.22, 0.56), (-0.18, -0.22, 0.28)),
    ("shin_FR", "thigh_FR", (-0.18, -0.22, 0.28), (-0.18, -0.22, 0.02)),
    ("thigh_BL", "pelvis", (0.18, 0.20, 0.54), (0.18, 0.22, 0.26)),
    ("shin_BL", "thigh_BL", (0.18, 0.22, 0.26), (0.18, 0.22, 0.02)),
    ("thigh_BR", "pelvis", (-0.18, 0.20, 0.54), (-0.18, 0.22, 0.26)),
    ("shin_BR", "thigh_BR", (-0.18, 0.22, 0.26), (-0.18, 0.22, 0.02)),
]

WINGED_BIPED_TEMPLATE: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = [
    ("pelvis", None, (0.0, 0.0, 0.44), (0.0, 0.0, 0.54)),
    ("spine", "pelvis", (0.0, 0.0, 0.54), (0.0, 0.0, 0.68)),
    ("chest", "spine", (0.0, 0.0, 0.68), (0.0, 0.0, 0.80)),
    ("neck", "chest", (0.0, 0.0, 0.80), (0.0, -0.05, 0.90)),
    ("head", "neck", (0.0, -0.05, 0.90), (0.0, -0.10, 0.98)),
    ("tail_1", "pelvis", (0.0, 0.06, 0.44), (0.0, 0.24, 0.36)),
    ("tail_2", "tail_1", (0.0, 0.24, 0.36), (0.0, 0.44, 0.26)),
    ("wing_root_L", "chest", (0.08, 0.04, 0.76), (0.28, 0.08, 0.84)),
    ("wing_mid_L", "wing_root_L", (0.28, 0.08, 0.84), (0.48, 0.10, 0.78)),
    ("wing_root_R", "chest", (-0.08, 0.04, 0.76), (-0.28, 0.08, 0.84)),
    ("wing_mid_R", "wing_root_R", (-0.28, 0.08, 0.84), (-0.48, 0.10, 0.78)),
    ("thigh_L", "pelvis", (0.12, 0.0, 0.44), (0.14, 0.0, 0.22)),
    ("shin_L", "thigh_L", (0.14, 0.0, 0.22), (0.14, -0.02, 0.03)),
    ("thigh_R", "pelvis", (-0.12, 0.0, 0.44), (-0.14, 0.0, 0.22)),
    ("shin_R", "thigh_R", (-0.14, 0.0, 0.22), (-0.14, -0.02, 0.03)),
]

MECHANICAL_PROP_TEMPLATE: list[tuple[str, str | None, tuple[float, float, float], tuple[float, float, float]]] = [
    ("root", None, (0.0, 0.0, 0.05), (0.0, 0.0, 0.35)),
    ("chassis", "root", (0.0, 0.0, 0.35), (0.0, 0.0, 0.65)),
    ("articulation_A", "chassis", (0.0, 0.0, 0.65), (0.0, 0.0, 0.92)),
    ("mount_L", "chassis", (0.24, 0.0, 0.50), (0.42, 0.0, 0.50)),
    ("mount_R", "chassis", (-0.24, 0.0, 0.50), (-0.42, 0.0, 0.50)),
]

LOD_RATIOS = (1.0, 0.5, 0.25)


def normalize_auto_rig_archetype(value: str | None) -> str:
    """Normalize manifest/CLI `--auto-rig` strings into a canonical archetype or `'none'`."""
    raw = str(value or "none").strip().lower().replace("-", "_")
    if raw in ("", "none", "rigid", "false", "0", "off"):
        return "none"
    if raw in ("auto", "skinned"):
        return "auto"
    if raw in ("humanoid", "biped", "mixamo", "character_humanoid"):
        return "humanoid"
    if raw in ("quadruped", "quad", "creature_quadruped"):
        return "quadruped"
    if raw in ("winged_biped", "winged", "bird", "dragon", "wyvern"):
        return "winged_biped"
    if raw in ("mechanical_prop", "bust", "head", "prop_creature", "prop", "vehicle"):
        return "mechanical_prop"
    if raw.startswith("quad"):
        return "quadruped"
    if raw.startswith("wing"):
        return "winged_biped"
    if raw.startswith("mech") or raw.startswith("prop"):
        return "mechanical_prop"
    if raw in AUTO_RIG_CHOICES:
        return raw
    return "none"


def compute_lod_budgets(tri_budget: int) -> dict[str, int]:
    """Return target triangle counts for LOD0, LOD1, LOD2."""
    b = max(300, int(tri_budget))
    return {
        "lod0": b,
        "lod1": max(200, int(round(b * LOD_RATIOS[1]))),
        "lod2": max(100, int(round(b * LOD_RATIOS[2]))),
    }


def _rotate_tpl_frac(pt: tuple[float, float, float], forward_axis: str) -> tuple[float, float, float]:
    """Rotate canonical template fraction (`X=left, Y=-front, Z=up`) onto target forward axis (`-y` or `+x`)."""
    fa = str(forward_axis or "-y").strip().lower()
    if fa in ("+x", "x"):
        # Rotate +90 deg around Z: front (-Y_tpl) -> +X_bl, left (+X_tpl) -> +Y_bl
        return (-pt[1], pt[0], pt[2])
    return pt


def fit_skeleton_to_bounds(
    archetype: str,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    forward_axis: str = "-y",
) -> list[dict[str, Any]]:
    """Map normalized skeleton joints onto an arbitrary mesh AABB."""
    norm_arch = normalize_auto_rig_archetype(archetype)
    tpl_map = {
        "humanoid": HUMANOID_MIXAMO_TEMPLATE,
        "quadruped": QUADRUPED_TEMPLATE,
        "winged_biped": WINGED_BIPED_TEMPLATE,
        "mechanical_prop": MECHANICAL_PROP_TEMPLATE,
    }
    tpl = tpl_map.get(norm_arch, HUMANOID_MIXAMO_TEMPLATE)
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    sx = max(0.05, bmax[0] - bmin[0])
    sy = max(0.05, bmax[1] - bmin[1])
    sz = max(0.05, bmax[2] - bmin[2])

    def _map(pt: tuple[float, float, float]) -> list[float]:
        rx, ry, rz = _rotate_tpl_frac(pt, forward_axis)
        return [
            round(cx + rx * sx, 5),
            round(cy + ry * sy, 5),
            round(bmin[2] + rz * sz, 5),
        ]

    return [
        {"name": name, "parent": parent, "head": _map(h), "tail": _map(t)}
        for name, parent, h, t in tpl
    ]


def detect_unirig() -> dict[str, Any]:
    """Detect local open-source UniRig (SIGGRAPH 2025) template-free neural auto-rigger."""
    env_dir = os.environ.get("AGENTRIG_UNIRIG_DIR") or os.environ.get("UNIRIG_DIR") or ""
    cli = shutil.which("unirig") or shutil.which("unirig-predict")
    repo_script = Path(env_dir) / "launch" / "inference" / "generate_skeleton.sh" if env_dir else None
    has_repo = bool(repo_script and repo_script.is_file())
    return {
        "available": bool(cli or has_repo),
        "cli": cli,
        "repo_dir": env_dir if has_repo else None,
        "method": "unirig_neural" if (cli or has_repo) else "morphology_medial_fallback",
    }


def run_unirig_autorig(in_mesh: Path, out_glb: Path, *, timeout_s: int = 300) -> dict[str, Any]:
    """Invoke local UniRig neural auto-rigging when installed (GPU/Colab), else return SKIPPED."""
    info = detect_unirig()
    if not info["available"]:
        return {"status": "SKIPPED", "reason": "UniRig not installed locally; using topology/morphology fallback."}
    if info["cli"]:
        proc = subprocess.run(
            [info["cli"], "--input", str(in_mesh), "--output", str(out_glb)],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if proc.returncode == 0 and Path(out_glb).is_file():
            return {"status": "PASS", "engine": "unirig_neural", "out_glb": str(out_glb)}
        return {"status": "FAIL", "engine": "unirig_neural", "reason": (proc.stderr or proc.stdout)[-300:]}
    return {"status": "SKIPPED", "reason": "UniRig repo detected without CLI entrypoint; run via Colab launch script."}


def _sample_vertices(vertices: list[tuple[float, float, float]], max_samples: int = 6000) -> list[tuple[float, float, float]]:
    if len(vertices) <= max_samples:
        return vertices
    step = max(1, len(vertices) // max_samples)
    return vertices[::step]


def _detect_forward_axis_from_vertices(pts: list[tuple[float, float, float]], hint: str = "auto") -> str:
    h = str(hint or "auto").strip().lower()
    if h in ("+x", "-y"):
        return h
    if not pts:
        return "-y"
    xs = [v[0] for v in pts]
    ys = [v[1] for v in pts]
    zs = [v[2] for v in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    sx = max(1e-4, max_x - min_x)
    sy = max(1e-4, max_y - min_y)
    min_z, sz = min(zs), max(1e-4, max(zs) - min(zs))
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    # Bilateral X-spread with minimal Y depth (canonical Z-up T/A-pose or winged pose) -> -Y forward
    if sy < 0.15 * sx and sx > 0.15 * sz:
        return "-y"
    # Check asymmetric upper snout/chest shift along +X vs -Y
    top = [v for v in pts if v[2] >= min_z + 0.72 * sz]
    if top:
        dx = (sum(v[0] for v in top) / len(top)) - cx
        dy = (sum(v[1] for v in top) / len(top)) - cy
        if dx >= abs(dy) * 0.9 and dx > 0.01:
            return "+x"
        if -dy > abs(dx) * 1.1 and -dy > 0.01:
            return "-y"
    # Default -Y forward unless Y spread clearly exceeds X depth (AgentRig +X forward assets)
    if sy > sx * 1.05:
        return "+x"
    return "-y"


def detect_morphology_archetype(
    vertices: list[tuple[float, float, float]],
    *,
    hint: str = "auto",
    forward_axis: str = "auto",
) -> str:
    """Classify mesh morphology into humanoid, quadruped, winged_biped, or mechanical_prop."""
    norm_hint = normalize_auto_rig_archetype(hint)
    if norm_hint in ("humanoid", "quadruped", "winged_biped", "mechanical_prop"):
        return norm_hint
    if not vertices:
        return "humanoid"
    pts = _sample_vertices(vertices)
    xs = [v[0] for v in pts]
    ys = [v[1] for v in pts]
    zs = [v[2] for v in pts]
    sx = max(1e-4, max(xs) - min(xs))
    sy = max(1e-4, max(ys) - min(ys))
    sz = max(1e-4, max(zs) - min(zs))
    min_z = min(zs)
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    fa = _detect_forward_axis_from_vertices(pts, forward_axis)
    lat_idx = 1 if fa == "+x" else 0
    lat_c = cy if fa == "+x" else cx
    fwd_span = sx if fa == "+x" else sy

    upper_lat = [abs(v[lat_idx] - lat_c) for v in pts if min_z + 0.60 * sz <= v[2] <= min_z + 0.88 * sz]
    lower_lat = [abs(v[lat_idx] - lat_c) for v in pts if min_z + 0.08 * sz <= v[2] <= min_z + 0.35 * sz]
    upper_span = max(upper_lat, default=0.0) * 2.0
    lower_span = max(lower_lat, default=0.0) * 2.0

    # Wide upper wingspan relative to height -> winged_biped
    if upper_span > sz * 1.15 and upper_span > lower_span * 2.1:
        return "winged_biped"
    # Long horizontal body along forward axis relative to height -> quadruped (or bust)
    if fwd_span > sz * 1.12 or (fa == "+x" and sy > sz * 1.12 and upper_span <= max(lower_span, 0.25) * 2.1):
        low_pts = [v for v in pts if v[2] <= min_z + 0.28 * sz]
        core_low = [
            v for v in low_pts
            if abs(v[0] - cx) <= 0.16 * sx and abs(v[1] - cy) <= 0.16 * sy
        ]
        if low_pts and len(core_low) / float(len(low_pts)) > 0.22:
            return "mechanical_prop"
        return "quadruped"
    # Very narrow cylindrical/planar silhouette (sword, staff) -> mechanical_prop
    if sx < sz * 0.24 and sy < sz * 0.24:
        return "mechanical_prop"
    return "humanoid"


def fit_skeleton_to_mesh_vertices(
    archetype: str,
    vertices: list[tuple[float, float, float]],
    *,
    forward_axis: str = "auto",
) -> dict[str, Any]:
    """Topology & morphology-aware skeleton fitting from actual 3D mesh vertices.

    - Supports both AgentRig's canonical `+X forward` meshes (glTF -> Blender Z-up)
      and legacy `-Y forward` meshes (`auto` detects automatically).
    - Computes medial-axis spine centroids across vertical/longitudinal slices.
    - Adapts humanoid arms/legs to true side limb centroids and quadruped legs/head/tail
      to true 4-quadrant leg clusters and rear->front body direction.
    - Guarantees every child->head bone length >= 1% span (never triggers critic `zero_length_bone`).
    """
    if not vertices:
        fa = "+x" if forward_axis == "auto" else forward_axis
        return {
            "archetype": "humanoid",
            "forward_axis": fa,
            "pose_detected": "t_pose",
            "method": "bounds_fallback",
            "joints": fit_skeleton_to_bounds("humanoid", (-0.3, -0.2, 0.0), (0.3, 0.2, 1.8), forward_axis=fa),
        }

    pts = _sample_vertices(vertices)
    xs = [v[0] for v in pts]
    ys = [v[1] for v in pts]
    zs = [v[2] for v in pts]
    bmin = (min(xs), min(ys), min(zs))
    bmax = (max(xs), max(ys), max(zs))
    fa = _detect_forward_axis_from_vertices(pts, forward_axis)
    arch = detect_morphology_archetype(pts, hint=archetype, forward_axis=fa)
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    sx = max(0.05, bmax[0] - bmin[0])
    sy = max(0.05, bmax[1] - bmin[1])
    sz = max(0.05, bmax[2] - bmin[2])

    # Quadruped specialized longitudinal fitting (handles slightly diagonal quadruped stances e.g. unicorn)
    if arch == "quadruped":
        # Upper chest/neck/head front bias
        chest_pts = [v for v in pts if bmin[2] + 0.55 * sz <= v[2] <= bmin[2] + 0.80 * sz]
        upper_head = [v for v in pts if bmin[2] + 0.80 * sz <= v[2]]
        # Forward vector in XY from body center -> head/front chest
        fx = (sum(v[0] for v in upper_head) / len(upper_head) - cx) if upper_head else (1.0 if fa == "+x" else 0.0)
        fy = (sum(v[1] for v in upper_head) / len(upper_head) - cy) if upper_head else (0.0 if fa == "+x" else -1.0)
        flen = math.hypot(fx, fy)
        if flen < 1e-4:
            fx, fy = (1.0, 0.0) if fa == "+x" else (0.0, -1.0)
        else:
            fx, fy = fx / flen, fy / flen
        # Orthogonal left vector: (+Z) x forward = (-fy, fx)
        lx, ly = -fy, fx
        torso_pts = [v for v in pts if bmin[2] + 0.42 * sz <= v[2] <= bmin[2] + 0.72 * sz] or pts
        body_proj = [((v[0] - cx) * fx + (v[1] - cy) * fy, (v[0] - cx) * lx + (v[1] - cy) * ly, v[2]) for v in torso_pts]
        f_vals = [p[0] for p in body_proj]
        f_min, f_max = min(f_vals), max(f_vals)
        f_span = max(0.15, f_max - f_min)
        lat_center = sum(p[1] for p in body_proj) / len(body_proj)

        def _body_pt(f_frac: float, l_offset: float, z_frac: float) -> list[float]:
            ff = f_min + f_frac * f_span
            ll = lat_center + l_offset
            return [
                round(cx + ff * fx + ll * lx, 5),
                round(cy + ff * fy + ll * ly, 5),
                round(bmin[2] + z_frac * sz, 5),
            ]

        rear_torso_z = 0.56
        chest_torso_z = 0.62
        head_tip = _body_pt(0.95, 0.0, 0.84)
        chest_pt = _body_pt(0.64, 0.0, 0.61)
        neck_base = _body_pt(0.76, 0.0, 0.66)
        neck_top = _body_pt(0.86, 0.0, 0.79)
        pelvis_pt = _body_pt(0.24, 0.0, rear_torso_z)
        spine_pt = _body_pt(0.45, 0.0, 0.59)
        # Separate tail_1 start from pelvis so bone length > 0.01m (critic zero_length_bone)
        tail1_h = _body_pt(0.14, 0.0, rear_torso_z)
        tail1_t = _body_pt(0.04, 0.0, 0.48)
        tail2_t = _body_pt(-0.06, 0.0, 0.40)

        # Detect 4 leg anchors in lower 35% of mesh around the body coordinate system
        low_pts = [v for v in pts if bmin[2] + 0.02 * sz <= v[2] <= bmin[2] + 0.35 * sz]
        low_mid_f = 0.5 * (f_min + f_max)

        def _quad_leg(f_sign: float, l_sign: float, default_f: float, default_l: float) -> tuple[list[float], list[float], list[float]]:
            cands = [
                v for v in low_pts
                if (((v[0] - cx) * fx + (v[1] - cy) * fy) - low_mid_f) * f_sign > 0.0
                and (((v[0] - cx) * lx + (v[1] - cy) * ly) - lat_center) * l_sign > 0.0
            ]
            if len(cands) >= 6:
                mx = sum(v[0] for v in cands) / len(cands)
                my = sum(v[1] for v in cands) / len(cands)
            else:
                wp = _body_pt(default_f, l_sign * default_l, 0.28)
                mx, my = wp[0], wp[1]
            hip_z = chest_torso_z - 0.05 if f_sign > 0 else rear_torso_z - 0.03
            knee_z = 0.28
            foot_z = 0.02
            return (
                [round(mx, 5), round(my, 5), round(bmin[2] + hip_z * sz, 5)],
                [round(mx, 5), round(my, 5), round(bmin[2] + knee_z * sz, 5)],
                [round(mx, 5), round(my, 5), round(bmin[2] + foot_z * sz, 5)],
            )

        fl_h, fl_m, fl_t = _quad_leg(+1.0, +1.0, 0.72, 0.14 * max(sx, sy))
        fr_h, fr_m, fr_t = _quad_leg(+1.0, -1.0, 0.72, 0.14 * max(sx, sy))
        bl_h, bl_m, bl_t = _quad_leg(-1.0, +1.0, 0.24, 0.14 * max(sx, sy))
        br_h, br_m, br_t = _quad_leg(-1.0, -1.0, 0.24, 0.14 * max(sx, sy))

        joints = [
            {"name": "pelvis", "parent": None, "head": pelvis_pt, "tail": spine_pt},
            {"name": "spine", "parent": "pelvis", "head": spine_pt, "tail": chest_pt},
            {"name": "chest", "parent": "spine", "head": chest_pt, "tail": neck_top},
            {"name": "neck", "parent": "chest", "head": neck_base, "tail": neck_top},
            {"name": "head", "parent": "neck", "head": neck_top, "tail": head_tip},
            {"name": "tail_1", "parent": "pelvis", "head": tail1_h, "tail": tail1_t},
            {"name": "tail_2", "parent": "tail_1", "head": tail1_t, "tail": tail2_t},
            {"name": "thigh_FL", "parent": "chest", "head": fl_h, "tail": fl_m},
            {"name": "shin_FL", "parent": "thigh_FL", "head": fl_m, "tail": fl_t},
            {"name": "thigh_FR", "parent": "chest", "head": fr_h, "tail": fr_m},
            {"name": "shin_FR", "parent": "thigh_FR", "head": fr_m, "tail": fr_t},
            {"name": "thigh_BL", "parent": "pelvis", "head": bl_h, "tail": bl_m},
            {"name": "shin_BL", "parent": "thigh_BL", "head": bl_m, "tail": bl_t},
            {"name": "thigh_BR", "parent": "pelvis", "head": br_h, "tail": br_m},
            {"name": "shin_BR", "parent": "thigh_BR", "head": br_m, "tail": br_t},
        ]
        return {
            "archetype": arch,
            "forward_axis": fa,
            "pose_detected": "quadruped_stance",
            "method": "morphology_medial_axis",
            "joints": joints,
        }

    # Humanoid, Winged Biped, Mechanical Prop / Bust vertical slice spine + lateral limb fitting
    tpl_map = {
        "humanoid": HUMANOID_MIXAMO_TEMPLATE,
        "winged_biped": WINGED_BIPED_TEMPLATE,
        "mechanical_prop": MECHANICAL_PROP_TEMPLATE,
    }
    tpl = tpl_map.get(arch, HUMANOID_MIXAMO_TEMPLATE)
    lat_is_y = fa == "+x"
    lat_span = sy if lat_is_y else sx
    fwd_span = sx if lat_is_y else sy
    lat_c = cy if lat_is_y else cx

    # Compute 10 vertical slices for medial-axis torso centerline
    slices: list[tuple[float, float]] = []
    for si in range(10):
        z0 = bmin[2] + (si / 10.0) * sz
        z1 = bmin[2] + ((si + 1) / 10.0) * sz
        band = [
            v for v in pts
            if z0 <= v[2] <= z1 and abs((v[1] if lat_is_y else v[0]) - lat_c) <= lat_span * 0.30
        ]
        if band:
            slices.append((sum(v[0] for v in band) / len(band), sum(v[1] for v in band) / len(band)))
        else:
            slices.append((cx, cy))

    def _slice_center(z_norm: float) -> tuple[float, float]:
        idx = max(0, min(9, int(z_norm * 9.99)))
        return slices[idx]

    torso_mid_x, torso_mid_y = _slice_center(0.68)
    torso_lat_c = torso_mid_y if lat_is_y else torso_mid_x

    # Detect humanoid outer-arm height & lateral extent per side
    outer_pts_L = [
        v for v in pts
        if ((v[1] if lat_is_y else v[0]) - torso_lat_c) >= lat_span * 0.24
        and bmin[2] + 0.36 * sz <= v[2] <= bmin[2] + 0.85 * sz
    ]
    outer_pts_R = [
        v for v in pts
        if ((v[1] if lat_is_y else v[0]) - torso_lat_c) <= -lat_span * 0.24
        and bmin[2] + 0.36 * sz <= v[2] <= bmin[2] + 0.85 * sz
    ]
    pose_detected = "t_pose"
    hand_z_L = 0.56
    hand_z_R = 0.56
    if (outer_pts_L or outer_pts_R) and arch == "humanoid":
        comb = outer_pts_L + outer_pts_R
        mean_outer_z = (sum(v[2] for v in comb) / len(comb) - bmin[2]) / sz
        if mean_outer_z < 0.62:
            pose_detected = "relaxed_arms"
        elif mean_outer_z < 0.74:
            pose_detected = "a_pose"
        if outer_pts_L:
            hand_z_L = max(0.42, min(0.80, (sum(v[2] for v in outer_pts_L) / len(outer_pts_L) - bmin[2]) / sz))
        if outer_pts_R:
            hand_z_R = max(0.42, min(0.80, (sum(v[2] for v in outer_pts_R) / len(outer_pts_R) - bmin[2]) / sz))

    def _map_pt(name: str, pt: tuple[float, float, float]) -> list[float]:
        rx, ry, rz = _rotate_tpl_frac(pt, fa)
        scx, scy = _slice_center(rz)
        is_center_bone = abs(pt[0]) < 0.05
        is_lr_mirror = name.endswith(("_L", "_R", ".L", ".R"))
        base_x = scx if is_center_bone else (0.0 if (is_lr_mirror and not lat_is_y) else torso_mid_x)
        base_y = scy if is_center_bone else (0.0 if (is_lr_mirror and lat_is_y) else torso_mid_y)
        x_val = base_x + rx * sx
        y_val = base_y + ry * sy
        z_norm = rz
        if arch == "humanoid" and pose_detected != "t_pose" and ("Arm" in name or "Hand" in name):
            hz = hand_z_L if "Left" in name else hand_z_R
            if "ForeArm" in name:
                z_norm = 0.5 * (0.78 + hz)
            elif "Hand" in name:
                z_norm = hz
        if arch == "humanoid" and ("UpLeg" in name or "Leg" in name or "Foot" in name):
            # Keep leg lateral offsets cleanly inside lower silhouette
            leg_c = torso_lat_c + (0.12 if "Left" in name else -0.12) * lat_span
            if lat_is_y:
                y_val = leg_c
                x_val = torso_mid_x + (0.08 * fwd_span if ("Foot" in name and abs(pt[1]) > 0.04) else 0.0)
            else:
                x_val = leg_c
                y_val = torso_mid_y + (-0.08 * fwd_span if ("Foot" in name and abs(pt[1]) > 0.04) else 0.0)
        return [round(x_val, 5), round(y_val, 5), round(bmin[2] + z_norm * sz, 5)]

    joints = [
        {"name": name, "parent": parent, "head": _map_pt(name, h), "tail": _map_pt(name, t)}
        for name, parent, h, t in tpl
    ]
    return {
        "archetype": arch,
        "forward_axis": fa,
        "pose_detected": pose_detected,
        "method": "morphology_medial_axis",
        "joints": joints,
    }


def _compute_segment_weights(
    verts_zup: list[tuple[float, float, float]],
    joints: list[dict[str, Any]],
) -> tuple[list[tuple[int, int, int, int]], list[tuple[float, float, float, float]]]:
    """Assign normalized top-4 bone weights (`JOINTS_0`, `WEIGHTS_0`) by inverse-square point-to-segment distance."""
    n = len(verts_zup)
    jcnt = len(joints)
    if n == 0 or jcnt == 0:
        return [], []

    try:
        import numpy as np  # type: ignore[import-not-found]

        V = np.asarray(verts_zup, dtype=np.float64)  # (N, 3)
        H = np.asarray([j["head"] for j in joints], dtype=np.float64)  # (J, 3)
        T = np.asarray([j["tail"] for j in joints], dtype=np.float64)  # (J, 3)
        D = T - H
        dd = np.sum(D * D, axis=1)  # (J,)
        dd = np.where(dd < 1e-8, 1e-8, dd)

        # Process in chunks to keep RAM tiny (<30 MB even on 500k vertices)
        chunk = 50000
        out_j = np.zeros((n, 4), dtype=np.uint16)
        out_w = np.zeros((n, 4), dtype=np.float32)
        eps = 1e-5
        for s in range(0, n, chunk):
            Vc = V[s : s + chunk]  # (C, 3)
            # (C, J, 3)
            PV = Vc[:, None, :] - H[None, :, :]
            proj = np.sum(PV * D[None, :, :], axis=2) / dd[None, :]
            proj = np.clip(proj, 0.0, 1.0)
            closest = H[None, :, :] + proj[:, :, None] * D[None, :, :]
            dist2 = np.sum((Vc[:, None, :] - closest) ** 2, axis=2) + eps  # (C, J)
            # Top-4 smallest distances -> largest weights 1 / dist2^2 (sharp smooth falloff)
            raw_w = 1.0 / (dist2 * dist2)
            if jcnt <= 4:
                idx = np.argsort(-raw_w, axis=1)
                w = np.take_along_axis(raw_w, idx, axis=1)
                pad = 4 - jcnt
                if pad > 0:
                    idx = np.pad(idx, ((0, 0), (0, pad)), constant_values=0)
                    w = np.pad(w, ((0, 0), (0, pad)), constant_values=0.0)
            else:
                part = np.argpartition(-raw_w, 3, axis=1)[:, :4]
                pw = np.take_along_axis(raw_w, part, axis=1)
                order = np.argsort(-pw, axis=1)
                idx = np.take_along_axis(part, order, axis=1)
                w = np.take_along_axis(pw, order, axis=1)
            w_sum = np.sum(w, axis=1, keepdims=True)
            w = w / np.where(w_sum > 1e-12, w_sum, 1.0)
            out_j[s : s + chunk] = idx.astype(np.uint16)
            out_w[s : s + chunk] = w.astype(np.float32)

        return (
            [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in out_j],
            [(float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in out_w],
        )
    except ImportError:
        pass

    # Pure-Python fast fallback (no external deps required)
    segs: list[tuple[float, float, float, float, float, float, float]] = []
    for j in joints:
        hx, hy, hz = j["head"]
        tx, ty, tz = j["tail"]
        dx, dy, dz = tx - hx, ty - hy, tz - hz
        dd = dx * dx + dy * dy + dz * dz
        if dd < 1e-8:
            dd = 1e-8
        segs.append((hx, hy, hz, dx, dy, dz, 1.0 / dd))

    out_j_py: list[tuple[int, int, int, int]] = []
    out_w_py: list[tuple[float, float, float, float]] = []
    eps = 1e-5
    for vx, vy, vz in verts_zup:
        top0_w = -1.0; top0_i = 0
        top1_w = -1.0; top1_i = 0
        top2_w = -1.0; top2_i = 0
        top3_w = -1.0; top3_i = 0
        for ji, (hx, hy, hz, dx, dy, dz, inv_dd) in enumerate(segs):
            px, py, pz = vx - hx, vy - hy, vz - hz
            t = (px * dx + py * dy + pz * dz) * inv_dd
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            cx = px - t * dx
            cy = py - t * dy
            cz = pz - t * dz
            d2 = cx * cx + cy * cy + cz * cz + eps
            w = 1.0 / (d2 * d2)
            if w > top0_w:
                top3_w, top3_i = top2_w, top2_i
                top2_w, top2_i = top1_w, top1_i
                top1_w, top1_i = top0_w, top0_i
                top0_w, top0_i = w, ji
            elif w > top1_w:
                top3_w, top3_i = top2_w, top2_i
                top2_w, top2_i = top1_w, top1_i
                top1_w, top1_i = w, ji
            elif w > top2_w:
                top3_w, top3_i = top2_w, top2_i
                top2_w, top2_i = w, ji
            elif w > top3_w:
                top3_w, top3_i = w, ji
        if top1_w < 0.0:
            top1_w = 0.0
        if top2_w < 0.0:
            top2_w = 0.0
        if top3_w < 0.0:
            top3_w = 0.0
        s = top0_w + top1_w + top2_w + top3_w
        if s <= 1e-12:
            out_j_py.append((0, 0, 0, 0))
            out_w_py.append((1.0, 0.0, 0.0, 0.0))
        else:
            inv_s = 1.0 / s
            out_j_py.append((top0_i, top1_i, top2_i, top3_i))
            out_w_py.append((top0_w * inv_s, top1_w * inv_s, top2_w * inv_s, top3_w * inv_s))
    return out_j_py, out_w_py


def _axis_angle_quat_xyzw(ax: float, ay: float, az: float, rad: float) -> tuple[float, float, float, float]:
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-9 or abs(rad) < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    h = 0.5 * rad
    s = math.sin(h) / n
    c = math.cos(h)
    return (ax * s, ay * s, az * s, c)


def _anim_angles_for_joint(joint_name: str, archetype: str, clip_name: str, phase: float) -> tuple[float, float, float]:
    """Return (rx, ry, rz) radians in glTF Y-up space for a joint across cycle phase `[0, 2*pi]`."""
    c = math.sin(phase)
    c2 = math.sin(phase * 2.0)
    jl = joint_name.lower()
    cl = clip_name.lower()
    stride = 1.8 if ("walk" in cl or "run" in cl or "loco" in cl) else 1.0
    if archetype == "humanoid":
        if "spine1" in jl or jl.endswith(":spine"):
            return (0.0, 0.03 * stride * c, 0.04 * stride * c)
        if "neck" in jl or "head" in jl:
            return (0.04 * c2, 0.06 * c, 0.04 * c)
        if "leftarm" in jl:
            return (0.08 * stride * c, 0.0, 0.14 * stride * c)
        if "leftforearm" in jl:
            return (0.0, 0.10 * stride * c, 0.16 * stride * c2)
        if "lefthand" in jl:
            return (0.0, 0.08 * stride * c, 0.10 * c)
        if "rightarm" in jl:
            return (-0.08 * stride * c, 0.0, -0.14 * stride * c)
        if "rightforearm" in jl:
            return (0.0, -0.10 * stride * c, -0.16 * stride * c2)
        if "righthand" in jl:
            return (0.0, -0.08 * stride * c, -0.10 * c)
        if "leftupleg" in jl:
            return (0.0, 0.0, 0.12 * stride * c)
        if "leftleg" in jl:
            return (0.0, 0.0, -0.10 * stride * c)
        if "rightupleg" in jl:
            return (0.0, 0.0, -0.12 * stride * c)
        if "rightleg" in jl:
            return (0.0, 0.0, 0.10 * stride * c)
    elif archetype == "quadruped":
        if "spine" in jl or "chest" in jl:
            return (0.0, 0.03 * c, 0.05 * stride * c2)
        if "neck" in jl or "head" in jl:
            return (0.05 * c, 0.07 * c, 0.08 * c2)
        if "tail_1" in jl or "tail_2" in jl:
            return (0.0, 0.18 * c, 0.10 * c2)
        if "thigh_fl" in jl or "thigh_br" in jl:
            return (0.0, 0.0, 0.15 * stride * c)
        if "thigh_fr" in jl or "thigh_bl" in jl:
            return (0.0, 0.0, -0.15 * stride * c)
        if "shin_" in jl:
            return (0.0, 0.0, 0.12 * stride * c2)
    elif archetype == "winged_biped":
        if "wing_root_l" in jl or "wing_mid_l" in jl:
            return (0.18 * stride * c, 0.0, 0.08 * c)
        if "wing_root_r" in jl or "wing_mid_r" in jl:
            return (-0.18 * stride * c, 0.0, 0.08 * c)
        if "tail_" in jl or "neck" in jl or "head" in jl:
            return (0.05 * c, 0.06 * c, 0.05 * c2)
        if "thigh_" in jl:
            return (0.0, 0.0, 0.10 * stride * c)
    else:  # mechanical_prop / bust
        if "chassis" in jl:
            return (0.02 * c, 0.06 * c, 0.03 * c2)
        if "articulation" in jl:
            return (0.04 * c, 0.10 * c, 0.04 * c2)
        if "mount_l" in jl:
            return (0.12 * c, 0.08 * c2, 0.08 * c)
        if "mount_r" in jl:
            return (-0.12 * c, -0.08 * c2, 0.08 * c)
    return (0.0, 0.0, 0.0)


def autorig_glb_python_fallback(
    in_glb: Path,
    out_glb: Path,
    *,
    auto_rig: str = "auto",
    forward_axis: str = "+x",
    clips: list[str] | None = None,
) -> dict[str, Any]:
    """Pure-Python glTF 2.0 auto-rigging & segment-LBS skinning fallback (used when Blender is absent).

    Reads an unrigged `.glb`, fits the morphology-appropriate skeleton (`humanoid`, `quadruped`,
    `winged_biped`, or `mechanical_prop`), writes `AgentRig_AutoArmature` joint nodes,
    `inverseBindMatrices`, per-vertex `JOINTS_0`/`WEIGHTS_0`, and animated multi-bone rotation clips.
    """
    eff_arch_req = normalize_auto_rig_archetype(auto_rig)
    if eff_arch_req == "none":
        raw = Path(in_glb).read_bytes()
        Path(out_glb).write_bytes(raw)
        return {"status": "SKIPPED", "reason": "auto_rig=none"}

    raw = Path(in_glb).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"{in_glb} is not a valid binary glTF 2.0 (.glb)")
    off = 12
    gltf: dict[str, Any] | None = None
    bin_bytes = b""
    while off + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, off)
        chunk = raw[off + 8 : off + 8 + clen]
        off += 8 + clen
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_bytes = chunk
    if not isinstance(gltf, dict):
        raise ValueError(f"{in_glb} missing JSON chunk")

    if gltf.get("skins"):
        Path(out_glb).write_bytes(raw)
        return {
            "status": "PASS",
            "method": "existing_skin",
            "skins": len(gltf.get("skins") or []),
            "bones": sum(len(s.get("joints") or []) for s in gltf.get("skins") or []),
        }

    accs = gltf.setdefault("accessors", [])
    bvs = gltf.setdefault("bufferViews", [])
    meshes = gltf.get("meshes") or []
    nodes = gltf.setdefault("nodes", [])
    scenes = gltf.setdefault("scenes", [])
    if not meshes or not nodes:
        raise ValueError(f"{in_glb} has no meshes or nodes to auto-rig")
    if not scenes:
        scenes.append({"nodes": [0]})
        gltf.setdefault("scene", 0)
    sc_idx = int(gltf.get("scene", 0) or 0)
    if sc_idx < 0 or sc_idx >= len(scenes):
        sc_idx = 0
        gltf["scene"] = 0

    def _read_vec3_acc(acc_idx: int) -> list[tuple[float, float, float]]:
        acc = accs[acc_idx]
        bv = bvs[acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride") or 12
        cnt = int(acc["count"])
        out: list[tuple[float, float, float]] = []
        for vi in range(cnt):
            out.append(struct.unpack_from("<3f", bin_bytes, start + vi * stride))
        return out

    # Collect world-converted Blender Z-up vertices (x_bl = x_gltf, y_bl = -z_gltf, z_bl = y_gltf)
    # from all target primitives to fit skeleton accurately.
    all_verts_zup: list[tuple[float, float, float]] = []
    prim_records: list[tuple[int, int, dict[str, Any], list[tuple[float, float, float]]]] = []
    for mi, m in enumerate(meshes):
        for pi, pr in enumerate(m.get("primitives") or []):
            pos_idx = (pr.get("attributes") or {}).get("POSITION")
            if pos_idx is None:
                continue
            pts_yup = _read_vec3_acc(pos_idx)
            pts_zup = [(x, -z, y) for (x, y, z) in pts_yup]
            all_verts_zup.extend(pts_zup)
            prim_records.append((mi, pi, pr, pts_zup))

    if not all_verts_zup:
        raise ValueError(f"{in_glb} contains no POSITION vertices")

    fit_info = fit_skeleton_to_mesh_vertices(eff_arch_req, all_verts_zup, forward_axis=forward_axis)
    archetype = fit_info["archetype"]
    joints = fit_info["joints"]

    # Convert joint heads from Blender Z-up back to glTF Y-up: (x_bl, z_bl, -y_bl)
    def _bl_to_gltf(p: list[float] | tuple[float, float, float]) -> tuple[float, float, float]:
        return (float(p[0]), float(p[2]), -float(p[1]))

    joint_world_yup = {j["name"]: _bl_to_gltf(j["head"]) for j in joints}
    joint_node_indices: list[int] = []
    name_to_node: dict[str, int] = {}
    for j in joints:
        jname = j["name"]
        pname = j["parent"]
        wx, wy, wz = joint_world_yup[jname]
        if pname and pname in joint_world_yup:
            px, py, pz = joint_world_yup[pname]
            tx, ty, tz = wx - px, wy - py, wz - pz
        else:
            tx, ty, tz = wx, wy, wz
        idx = len(nodes)
        nodes.append({
            "name": jname,
            "translation": [round(tx, 6), round(ty, 6), round(tz, 6)],
        })
        name_to_node[jname] = idx
        joint_node_indices.append(idx)

    for j in joints:
        pname = j["parent"]
        if pname and pname in name_to_node:
            pnode = nodes[name_to_node[pname]]
            pnode.setdefault("children", []).append(name_to_node[j["name"]])

    root_joint_idx = joint_node_indices[0]
    arm_root_idx = len(nodes)
    nodes.append({
        "name": "AgentRig_AutoArmature",
        "children": [root_joint_idx],
    })

    # Clean up any prior synthetic rigid motion wrapper node & ensure root mesh nodes sit cleanly
    # at scene root alongside the armature root.
    mesh_node_indices: list[int] = []
    clean_scene_nodes: list[int] = []
    for ni, nd in enumerate(nodes):
        if "mesh" in nd and ni < arm_root_idx:
            mesh_node_indices.append(ni)
    old_scene_nodes = list(scenes[sc_idx].get("nodes") or [])
    for ni in old_scene_nodes:
        nd = nodes[ni]
        if nd.get("name") == "AgentRigMotionRoot" and nd.get("children"):
            clean_scene_nodes.extend(nd["children"])
        else:
            clean_scene_nodes.append(ni)
    for ni in mesh_node_indices:
        if ni not in clean_scene_nodes:
            clean_scene_nodes.append(ni)
    if arm_root_idx not in clean_scene_nodes:
        clean_scene_nodes.append(arm_root_idx)
    scenes[sc_idx]["nodes"] = clean_scene_nodes

    bin_pad = bytearray(bin_bytes)

    def _append_bin(data: bytes) -> tuple[int, int]:
        while len(bin_pad) % 4 != 0:
            bin_pad.append(0)
        boff = len(bin_pad)
        bin_pad.extend(data)
        return boff, len(data)

    # 1. inverseBindMatrices (MAT4 column-major pure translation -world_head)
    ibm_chunks = bytearray()
    for j in joints:
        wx, wy, wz = joint_world_yup[j["name"]]
        ibm_chunks.extend(struct.pack(
            "<16f",
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            -wx, -wy, -wz, 1.0,
        ))
    ibm_off, ibm_len = _append_bin(bytes(ibm_chunks))
    ibm_bv = len(bvs)
    bvs.append({"buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len})
    ibm_acc = len(accs)
    accs.append({
        "bufferView": ibm_bv,
        "componentType": 5126,
        "count": len(joints),
        "type": "MAT4",
    })

    # 2. JOINTS_0 & WEIGHTS_0 for each primitive
    for _mi, _pi, pr, pts_zup in prim_records:
        j_tuples, w_tuples = _compute_segment_weights(pts_zup, joints)
        j_bytes = bytearray()
        w_bytes = bytearray()
        for j4 in j_tuples:
            j_bytes.extend(struct.pack("<4H", *j4))
        for w4 in w_tuples:
            w_bytes.extend(struct.pack("<4f", *w4))
        j_off, j_len = _append_bin(bytes(j_bytes))
        j_bv = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": j_off, "byteLength": j_len, "target": 34962})
        j_acc = len(accs)
        accs.append({
            "bufferView": j_bv,
            "componentType": 5123,
            "count": len(pts_zup),
            "type": "VEC4",
        })
        w_off, w_len = _append_bin(bytes(w_bytes))
        w_bv = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": w_off, "byteLength": w_len, "target": 34962})
        w_acc = len(accs)
        accs.append({
            "bufferView": w_bv,
            "componentType": 5126,
            "count": len(pts_zup),
            "type": "VEC4",
        })
        attrs = pr.setdefault("attributes", {})
        attrs["JOINTS_0"] = j_acc
        attrs["WEIGHTS_0"] = w_acc

    skins = gltf.setdefault("skins", [])
    skin_idx = len(skins)
    skins.append({
        "name": "AgentRig_AutoArmature",
        "inverseBindMatrices": ibm_acc,
        "joints": joint_node_indices,
        "skeleton": root_joint_idx,
    })
    for mni in mesh_node_indices:
        nodes[mni]["skin"] = skin_idx

    # 3. Procedural multi-bone rotation clips so limbs/spine/head visibly articulate
    eff_clips = [str(c).strip() for c in (clips or ["idle"]) if str(c).strip()] or ["idle"]
    times = [0.0, 0.3, 0.6, 0.9, 1.2]
    phases = [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi, 2.0 * math.pi]
    t_off, t_len = _append_bin(struct.pack("<5f", *times))
    t_bv = len(bvs)
    bvs.append({"buffer": 0, "byteOffset": t_off, "byteLength": t_len})
    t_acc = len(accs)
    accs.append({
        "bufferView": t_bv,
        "componentType": 5126,
        "count": len(times),
        "type": "SCALAR",
        "min": [0.0],
        "max": [1.2],
    })

    anims: list[dict[str, Any]] = []
    for clip_name in eff_clips:
        samplers: list[dict[str, Any]] = []
        channels: list[dict[str, Any]] = []
        for j in joints:
            jname = j["name"]
            q_samples = []
            has_motion = False
            for ph in phases:
                rx, ry, rz = _anim_angles_for_joint(jname, archetype, clip_name, ph)
                ang = math.sqrt(rx * rx + ry * ry + rz * rz)
                if ang > 1e-5:
                    has_motion = True
                q_samples.append(_axis_angle_quat_xyzw(rx, ry, rz, ang))
            if not has_motion:
                continue
            q_bytes = bytearray()
            for qx, qy, qz, qw in q_samples:
                q_bytes.extend(struct.pack("<4f", qx, qy, qz, qw))
            q_off, q_len = _append_bin(bytes(q_bytes))
            q_bv = len(bvs)
            bvs.append({"buffer": 0, "byteOffset": q_off, "byteLength": q_len})
            q_acc = len(accs)
            accs.append({
                "bufferView": q_bv,
                "componentType": 5126,
                "count": len(q_samples),
                "type": "VEC4",
            })
            si = len(samplers)
            samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": q_acc})
            channels.append({"sampler": si, "target": {"node": name_to_node[jname], "path": "rotation"}})

        # Fallback: guarantee at least one joint rotates even if no template match occurred
        if not channels and joint_node_indices:
            q_bytes = bytearray()
            for ph in phases:
                ang = 0.08 * math.sin(ph)
                q_bytes.extend(struct.pack("<4f", *_axis_angle_quat_xyzw(0.0, 1.0, 0.0, abs(ang))))
            q_off, q_len = _append_bin(bytes(q_bytes))
            q_bv = len(bvs)
            bvs.append({"buffer": 0, "byteOffset": q_off, "byteLength": q_len})
            q_acc = len(accs)
            accs.append({
                "bufferView": q_bv,
                "componentType": 5126,
                "count": len(phases),
                "type": "VEC4",
            })
            samplers.append({"input": t_acc, "interpolation": "LINEAR", "output": q_acc})
            channels.append({"sampler": 0, "target": {"node": joint_node_indices[0], "path": "rotation"}})

        anims.append({"name": clip_name, "samplers": samplers, "channels": channels})

    gltf["animations"] = anims
    while len(bin_pad) % 4 != 0:
        bin_pad.append(0)
    buffers = gltf.setdefault("buffers", [{"byteLength": len(bin_pad)}])
    buffers[0]["byteLength"] = len(bin_pad)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_pad)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total_len))
    out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    out.extend(json_bytes)
    out.extend(struct.pack("<II", len(bin_pad), 0x004E4942))
    out.extend(bin_pad)
    Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
    Path(out_glb).write_bytes(bytes(out))

    return {
        "status": "PASS",
        "method": "python_segment_lbs_fallback",
        "archetype": archetype,
        "forward_axis": fit_info.get("forward_axis", forward_axis),
        "pose_detected": fit_info.get("pose_detected", "unknown"),
        "bones": len(joints),
        "clips": eff_clips,
        "vertices_skinned": len(all_verts_zup),
    }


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
    no_decimate: bool = False,
    forward_axis: str = "auto",
    clips: list[str] | None = None,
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
        "--forward-axis", str(forward_axis or "auto"),
        "--device", str(device or "cpu"),
    ]
    if clips:
        cmd += ["--clips", ",".join(str(c) for c in clips if str(c).strip())]
    if no_decimate:
        cmd.append("--no-decimate")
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
    no_decimate: bool = False,
    forward_axis: str = "auto",
    clips: list[str] | None = None,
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
        no_decimate=no_decimate,
        forward_axis=forward_axis,
        clips=clips,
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
    from mathutils import Euler, Vector  # type: ignore[import-not-found]

    ap = argparse.ArgumentParser(description="Headless Blender PBR/LOD/Auto-Rig processor")
    ap.add_argument("--in", dest="in_mesh", required=True)
    ap.add_argument("--out", dest="out_glb", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--tri-budget", type=int, default=12000)
    ap.add_argument("--no-decimate", action="store_true")
    ap.add_argument("--lods", action="store_true")
    ap.add_argument("--bake-pbr", action="store_true")
    ap.add_argument("--bake-res", type=int, default=512)
    ap.add_argument("--auto-rig", default="none", choices=list(AUTO_RIG_CHOICES))
    ap.add_argument("--forward-axis", default="auto", choices=["auto", "+x", "-y"])
    ap.add_argument("--clips", default="idle")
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

    # Apply transforms cleanly so world vertices match object local vertices before weighting
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    try:
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    except Exception:  # noqa: BLE001
        pass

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

    # 2. Enforce LOD0 triangle budget via Decimate modifier unless disabled
    lod_budgets = compute_lod_budgets(args.tri_budget)
    decimated_lod0 = False
    if not args.no_decimate and before_stats["triangles"] > lod_budgets["lod0"] and before_stats["triangles"] > 0:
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

    # 4. Local Auto-Rigging (ARMATURE_AUTO -> ARMATURE_ENVELOPE -> segment-LBS fallback)
    auto_rig_info: dict[str, Any] = {"applied": False}
    eff_rig = normalize_auto_rig_archetype(args.auto_rig)
    if eff_rig != "none" and not armatures:
        # Clear any leftover rigid placeholder animation on imported meshes before skinning
        for obj in meshes:
            if obj.animation_data:
                obj.animation_data_clear()
        world_verts = [
            tuple(obj.matrix_world @ v.co)
            for obj in meshes
            for v in obj.data.vertices
        ]
        fit_info = fit_skeleton_to_mesh_vertices(eff_rig, world_verts, forward_axis=args.forward_axis)
        archetype = fit_info["archetype"]
        joints = fit_info["joints"]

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
            if (eb.tail - eb.head).length < 1e-4:
                eb.tail = eb.head + Vector((0.0, 0.0, 0.02))
            eb_map[j["name"]] = eb
        for j in joints:
            if j["parent"] and j["parent"] in eb_map:
                eb_map[j["name"]].parent = eb_map[j["parent"]]
        bpy.ops.object.mode_set(mode="OBJECT")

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

        # Fill any unweighted/zero-sum vertices via point-to-segment distances & normalize top-4 to sum=1.0
        for obj in meshes:
            for j in joints:
                if not obj.vertex_groups.get(j["name"]):
                    obj.vertex_groups.new(name=j["name"])
            missing_indices: list[int] = []
            missing_pts: list[tuple[float, float, float]] = []
            for v in obj.data.vertices:
                wsum = sum(g.weight for g in v.groups)
                if wsum <= 1e-6:
                    missing_indices.append(v.index)
                    wco = obj.matrix_world @ v.co
                    missing_pts.append((float(wco.x), float(wco.y), float(wco.z)))
            if missing_pts:
                j_t, w_t = _compute_segment_weights(missing_pts, joints)
                for idx_v, j4, w4 in zip(missing_indices, j_t, w_t):
                    for ji, wi in zip(j4, w4):
                        if wi > 1e-5:
                            obj.vertex_groups[joints[ji]["name"]].add([idx_v], float(wi), "REPLACE")
            try:
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj
                bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
                bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
            except Exception:  # noqa: BLE001
                pass

        # Attach BVH or multi-bone procedural animations for all declared clips
        bvh_loaded = False
        if args.bvh and Path(args.bvh).is_file():
            try:
                bpy.ops.import_anim.bvh(filepath=str(Path(args.bvh).resolve()))
                bvh_loaded = True
            except Exception:  # noqa: BLE001
                pass
        if not bvh_loaded:
            arm_obj.animation_data_create()
            eff_clips = [c.strip() for c in str(args.clips or "idle").split(",") if c.strip()] or ["idle"]
            for cname in eff_clips:
                action = bpy.data.actions.new(name=cname)
                arm_obj.animation_data.action = action
                if hasattr(action, "use_fake_user"):
                    action.use_fake_user = True
                for pb in arm_obj.pose.bones:
                    pb.rotation_mode = "XYZ"
                frames = (1, 10, 20, 30, 40)
                phases = (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi, 2.0 * math.pi)
                for fr, ph in zip(frames, phases):
                    bpy.context.scene.frame_set(fr)
                    for j in joints:
                        pb = arm_obj.pose.bones.get(j["name"])
                        if pb is None:
                            continue
                        rx_g, ry_g, rz_g = _anim_angles_for_joint(j["name"], archetype, cname, ph)
                        # Map glTF Y-up angles (rx, ry_up, rz) -> Blender Z-up Euler (rx, -rz, ry_up)
                        ex, ey, ez = rx_g, -rz_g, ry_g
                        if abs(ex) + abs(ey) + abs(ez) > 1e-5:
                            pb.rotation_euler = Euler((ex, ey, ez), "XYZ")
                            pb.keyframe_insert(data_path="rotation_euler", frame=fr)
                    root_pb = arm_obj.pose.bones[0]
                    root_pb.location = (0.0, 0.0, 0.008 * math.sin(ph))
                    root_pb.keyframe_insert(data_path="location", frame=fr)
            arm_obj.animation_data.action = bpy.data.actions[eff_clips[0]]
            bpy.context.scene.frame_set(1)

        auto_rig_info = {
            "applied": True,
            "archetype": archetype,
            "forward_axis": fit_info.get("forward_axis", args.forward_axis),
            "pose_detected": fit_info.get("pose_detected", "unknown"),
            "bones": len(joints),
            "bind_mode": bind_mode,
            "bvh_loaded": bvh_loaded,
        }

    # 5. Export LOD0 (main output GLB with skins + animations + tangents)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_yup=True,
        export_skins=True,
        export_animations=True,
        export_tangents=True,
    )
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
            bpy.ops.export_scene.gltf(
                filepath=str(lod_path),
                export_format="GLB",
                export_yup=True,
                export_apply=True,
                export_skins=True,
                export_animations=True,
            )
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
    # Standalone Python CLI delegates to headless Blender, or falls back to pure-Python LBS when absent
    ap = argparse.ArgumentParser(description="Invoke headless Blender PBR/LOD/Auto-Rig pipeline.")
    ap.add_argument("--in", dest="in_mesh", required=True)
    ap.add_argument("--out", dest="out_glb", required=True)
    ap.add_argument("--tri-budget", type=int, default=12000)
    ap.add_argument("--no-decimate", action="store_true")
    ap.add_argument("--lods", action="store_true")
    ap.add_argument("--bake-pbr", action="store_true")
    ap.add_argument("--auto-rig", default="none")
    ap.add_argument("--forward-axis", default="auto")
    ap.add_argument("--clips", default="idle")
    ap.add_argument("--bvh", default="")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    clip_list = [c.strip() for c in str(a.clips or "idle").split(",") if c.strip()] or ["idle"]
    res = run_blender_asset_pipeline(
        Path(a.in_mesh),
        Path(a.out_glb),
        tri_budget=a.tri_budget,
        no_decimate=a.no_decimate,
        generate_lods=a.lods,
        bake_pbr=a.bake_pbr,
        auto_rig=a.auto_rig,
        forward_axis=a.forward_axis,
        clips=clip_list,
        bvh_path=Path(a.bvh) if a.bvh else None,
        device=a.device,
    )
    if res.get("status") == "SKIPPED" and normalize_auto_rig_archetype(a.auto_rig) != "none":
        res = autorig_glb_python_fallback(
            Path(a.in_mesh),
            Path(a.out_glb),
            auto_rig=a.auto_rig,
            forward_axis="+x" if a.forward_axis == "auto" else a.forward_axis,
            clips=clip_list,
        )
    print(json.dumps(res, indent=2))
    sys.exit(0 if res.get("status") in ("PASS", "SKIPPED") else 1)
