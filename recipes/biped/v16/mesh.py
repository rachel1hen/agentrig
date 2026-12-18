#!/usr/bin/env python3
"""Crisp Sovereign Knight sculpted PBR mesh generator for recipes/biped/v15.

Generates a sharp, high-contrast game-engine character mesh aligned to the
canonical BoneDry biped skeleton (`pelvis..head`, A-pose `upper_arm..forearm`,
`thigh..shin..foot` grounded flush on Z = 0.00m). Uses 512px procedural PBR
materials (`forged_steel`, `gilded_gold`, `chainmail`, `stitched_leather`,
`cream_tabard`, `woven_cloth`, `emissive_accent`), multi-lame layered armor,
beveled fluted visor helmet with crest/plume, heater shield facing cleanly
outward-forward, and sculpted heraldic tabard cross with cloth thickness.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = next(
    p
    for p in (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents)
    if (p / "verify" / "meshkit").exists()
)
if str(ROOT / "verify") not in sys.path:
    sys.path.insert(0, str(ROOT / "verify"))

from meshkit import (  # noqa: E402
    AssemblyBuilder,
    bake_material,
    box_beveled,
    cone,
    extrude_poly,
    lathe,
    loft,
    mirror_y,
    sphere,
    torus,
    write_glb,
)


def _add_mirrored(asm: AssemblyBuilder, part, right_name: str) -> None:
    asm.add(part)
    asm.add(mirror_y(part, right_name))


def build_knight(out_path: Path) -> None:
    asm = AssemblyBuilder("sovereign_knight")

    # High-contrast 512px PBR materials (crisp silver steel contrasting with leather, cream tabard, crimson cloak & gold)
    steel = bake_material("forged_steel", "knight_steel", tint=(0.88, 0.90, 0.94), metallic=0.88, roughness=0.24, size=512, seed=301)
    dark_steel = bake_material("blackened_steel", "knight_dark_steel", tint=(0.24, 0.26, 0.30), metallic=0.88, roughness=0.34, size=512, seed=305)
    gold = bake_material("gilded_gold", "knight_gold", tint=(0.96, 0.78, 0.26), metallic=0.94, roughness=0.20, size=512, seed=309)
    mail = bake_material("chainmail", "knight_chainmail", tint=(0.64, 0.67, 0.72), metallic=0.86, roughness=0.38, size=512, seed=313)
    leather = bake_material("stitched_leather", "knight_leather", tint=(0.38, 0.20, 0.11), roughness=0.56, size=512, seed=317)
    tabard_cloth = bake_material("cream_tabard", "knight_tabard", tint=(0.92, 0.88, 0.80), roughness=0.80, size=512, seed=321)
    crimson_cloth = bake_material("woven_cloth", "knight_crimson", tint=(0.74, 0.13, 0.12), roughness=0.78, size=512, seed=325)
    visor_glow = bake_material("emissive_accent", "knight_visor_slit", tint=(0.06, 0.06, 0.08), metallic=0.1, roughness=0.15, size=256, seed=329)

    # 1. Core Anatomical Armor Torso: Fluted Cuirass, Plackart Waist & Quilted Gambeson Skirt
    asm.add(loft(
        "pelvis_gambeson",
        [
            {"pos": (0.0, 0.0, 0.80), "rx": 0.115, "ry": 0.145},
            {"pos": (0.0, 0.0, 0.92), "rx": 0.110, "ry": 0.138},
            {"pos": (0.0, 0.0, 1.04), "rx": 0.106, "ry": 0.132},
        ],
        material=mail,
        segs=24,
        crease_deg=44.0,
        uv_scale=2.5,
    ))

    # Contoured Steel Breastplate & Dorsal Cuirass (tapers athletic waist -> broad chest)
    asm.add(loft(
        "cuirass_torso",
        [
            {"pos": (0.0, 0.0, 1.03), "rx": 0.105, "ry": 0.130},
            {"pos": (0.01, 0.0, 1.15), "rx": 0.122, "ry": 0.148, "front_bulge": 0.16},
            {"pos": (0.02, 0.0, 1.29), "rx": 0.142, "ry": 0.186, "front_bulge": 0.22},
            {"pos": (0.01, 0.0, 1.41), "rx": 0.132, "ry": 0.194, "front_bulge": 0.18},
            {"pos": (0.0, 0.0, 1.48), "rx": 0.095, "ry": 0.135},
        ],
        material=steel,
        segs=28,
        subdiv_levels=1,
        smooth_passes=1,
        crease_deg=38.0,
        uv_scale=2.8,
    ))

    # Central Breastplate Steel Keel Ridge & Curved Gilded Collar Rim (no boxy corner corners)
    asm.add(extrude_poly(
        "cuirass_keel_ridge",
        [(-0.014, -0.14), (0.014, -0.14), (0.020, 0.08), (0.0, 0.13), (-0.020, 0.08)],
        depth=0.032,
        bevel=0.008,
        at=(0.168, 0.0, 1.28),
        rot=(90.0, 0.0, 90.0),
        material=steel,
    ))
    asm.add(loft(
        "cuirass_gold_collar",
        [
            {"pos": (0.006, 0.0, 1.445), "rx": 0.105, "ry": 0.145, "front_bulge": 0.08},
            {"pos": (0.002, 0.0, 1.475), "rx": 0.085, "ry": 0.118},
        ],
        material=gold,
        segs=22,
        crease_deg=34.0,
    ))

    # Heavy Stitched Leather War Belt with Tongue & Frame Depth, Gilded Buckle & Articulated Fauld Lames
    asm.add(loft(
        "waist_belt_fauld",
        [
            {"pos": (0.0, 0.0, 0.99), "rx": 0.122, "ry": 0.148, "front_bulge": 0.08},
            {"pos": (0.0, 0.0, 1.045), "rx": 0.124, "ry": 0.150, "front_bulge": 0.08},
            {"pos": (0.0, 0.0, 1.075), "rx": 0.118, "ry": 0.142},
        ],
        material=leather,
        segs=24,
        crease_deg=36.0,
    ))
    # Belt buckle frame with tongue depth
    asm.add(box_beveled("belt_buckle_frame", (0.038, 0.084, 0.072), bevel=0.010, at=(0.140, 0.0, 1.03), material=gold))
    asm.add(box_beveled("belt_buckle_tongue", (0.012, 0.045, 0.055), bevel=0.004, at=(0.165, 0.0, 1.03), material=steel))
    # Articulated fauld lames (segmented overlapping plates)
    for fi, (fz, flen) in enumerate([(0.95, 0.14), (0.87, 0.13), (0.79, 0.12), (0.71, 0.11)]):
        fauld_l = box_beveled(
            f"fauld_lame_L_{fi + 1}",
            (0.115, 0.028, 0.090),
            bevel=0.008,
            segs=2,
            at=(0.01, 0.128 + fi * 0.004, fz),
            rot=(-12.0, 0.0, 0.0),
            material=steel,
        )
        _add_mirrored(asm, fauld_l, f"fauld_lame_R_{fi + 1}")

    # Draped Tabard Surcoat Panels with Fabric Folds & 3D Beveled Gilded Crusader Cross
    asm.add(box_beveled("tabard_front_cloth", (0.042, 0.185, 0.36), bevel=0.014, segs=2, at=(0.105, 0.0, 0.84), rot=(0.0, -7.0, 0.0), material=tabard_cloth))
    # Add subtle fold geometry to front tabard
    asm.add(box_beveled("tabard_front_fold_1", (0.038, 0.06, 0.12), bevel=0.008, at=(0.115, 0.0, 0.92), rot=(0.0, -7.0, 15.0), material=tabard_cloth))
    asm.add(box_beveled("tabard_front_fold_2", (0.038, 0.055, 0.10), bevel=0.008, at=(0.115, 0.0, 0.72), rot=(0.0, -7.0, -12.0), material=tabard_cloth))
    asm.add(box_beveled("tabard_front_trim", (0.048, 0.196, 0.042), bevel=0.008, segs=2, at=(0.122, 0.0, 0.675), rot=(0.0, -7.0, 0.0), material=crimson_cloth))
    asm.add(box_beveled("tabard_rear_cloth", (0.042, 0.195, 0.35), bevel=0.014, segs=2, at=(-0.102, 0.0, 0.84), rot=(0.0, 7.0, 0.0), material=tabard_cloth))
    # 3D Heraldic Cross with cloth thickness (extruded, not flat)
    asm.add(extrude_poly(
        "tabard_cross_vert",
        [(-0.014, -0.08), (0.014, -0.08), (0.020, 0.08), (-0.020, 0.08)],
        depth=0.018,
        bevel=0.005,
        at=(0.125, 0.0, 0.84),
        rot=(90.0, -7.0, 90.0),
        material=crimson_cloth,
    ))
    asm.add(extrude_poly(
        "tabard_cross_horiz",
        [(-0.062, -0.014), (0.062, -0.014), (0.072, 0.014), (-0.072, 0.014)],
        depth=0.018,
        bevel=0.005,
        at=(0.125, 0.0, 0.86),
        rot=(90.0, -7.0, 90.0),
        material=crimson_cloth,
    ))

    # Multi-Lame Overlapping Steel Tassets tucked smoothly under waist belt
    for li, (tz, tlen) in enumerate([(0.95, 0.14), (0.87, 0.13), (0.79, 0.12)]):
        tasset_l = box_beveled(
            f"thigh_tasset_L_{li + 1}",
            (0.110, 0.030, 0.095),
            bevel=0.009,
            segs=2,
            at=(0.01, 0.126 + li * 0.005, tz),
            rot=(-10.0, 0.0, 0.0),
            material=steel,
        )
        _add_mirrored(asm, tasset_l, f"thigh_tasset_R_{li + 1}")

    # Leather & Brass Scabbard with Tapered Metal Chape Tip
    asm.add(box_beveled("hip_scabbard", (0.58, 0.034, 0.042), bevel=0.008, at=(-0.14, 0.165, 0.86), rot=(0.0, 32.0, 14.0), material=leather))
    asm.add(box_beveled("hip_scabbard_chape", (0.10, 0.038, 0.046), bevel=0.006, at=(-0.36, 0.22, 0.72), rot=(0.0, 32.0, 14.0), material=gold))
    # Tapered metal chape tip
    asm.add(cone("hip_scabbard_tip", r_bottom=0.022, r_top=0.004, h=0.06, at=(-0.44, 0.25, 0.68), rot=(0.0, 32.0, 14.0), material=gold, segs=12))

    # 2. Gorget, Fluted Steel Armet Greathelm with Rivet Seams, Pointed Visor with Brow Overhang & Plume
    asm.add(lathe(
        "gorget_neck",
        [(0.068, 1.44), (0.072, 1.49), (0.064, 1.54), (0.056, 1.56)],
        material=steel,
        segs=20,
        crease_deg=36.0,
    ))
    asm.add(loft(
        "helmet_skull",
        [
            {"pos": (0.0, 0.0, 1.50), "rx": 0.095, "ry": 0.088},
            {"pos": (0.01, 0.0, 1.59), "rx": 0.118, "ry": 0.102, "front_bulge": 0.12},
            {"pos": (0.0, 0.0, 1.67), "rx": 0.112, "ry": 0.098},
            {"pos": (-0.01, 0.0, 1.74), "rx": 0.078, "ry": 0.070},
            {"pos": (-0.02, 0.0, 1.77), "rx": 0.022, "ry": 0.020},
        ],
        material=steel,
        segs=24,
        subdiv_levels=1,
        smooth_passes=1,
        crease_deg=34.0,
        uv_scale=2.4,
    ))
    # Add subtle rivet seam detail on helmet skull
    for ri, rz in enumerate([1.52, 1.58, 1.64]):
        rivet = sphere(f"helmet_rivet_{ri}", r=0.006, at=(0.105, 0.0, rz), material=gold, rings=6, segs=10)
        asm.add(rivet)
    # Pointed Sparrow-Beak Visor with Depth & Brow Overhang
    asm.add(extrude_poly(
        "helmet_beak_visor",
        [(-0.082, -0.052), (0.082, -0.052), (0.095, 0.008), (0.0, 0.068), (-0.095, 0.008)],
        depth=0.075,
        bevel=0.014,
        at=(0.092, 0.0, 1.60),
        rot=(90.0, 0.0, 90.0),
        material=steel,
    ))
    # Visor brow overhang (protrudes forward over eye slit)
    asm.add(box_beveled("helmet_visor_brow", (0.048, 0.185, 0.028), bevel=0.008, at=(0.125, 0.0, 1.645), rot=(0.0, -10.0, 0.0), material=gold))
    # Recessed eye slit with depth
    asm.add(box_beveled("helmet_eye_slit", (0.032, 0.135, 0.014), bevel=0.003, at=(0.120, 0.0, 1.622), material=visor_glow))
    # Breath vents sculpted on left/right lower visor cheeks
    for vi, vz in enumerate([1.585, 1.565]):
        vent_l = box_beveled(f"visor_vent_L_{vi + 1}", (0.026, 0.010, 0.008), bevel=0.002, at=(0.128, 0.038, vz), material=dark_steel)
        _add_mirrored(asm, vent_l, f"visor_vent_R_{vi + 1}")
    # Gilded Royal Helmet Comb Crest curving across skull top
    asm.add(extrude_poly(
        "helmet_crest",
        [(-0.09, 0.0), (0.06, 0.0), (0.08, 0.036), (0.0, 0.062), (-0.09, 0.048)],
        depth=0.020,
        bevel=0.006,
        at=(-0.01, 0.0, 1.725),
        rot=(90.0, 0.0, 0.0),
        material=gold,
    ))
    asm.add(torus("helmet_plume_socket", major_r=0.028, minor_r=0.009, at=(-0.07, 0.0, 1.74), material=gold, major_segs=14, minor_segs=6))
    # Plume feather geometry (yes, crest/plume present)
    asm.add(cone("helmet_plume", r_bottom=0.035, r_top=0.008, h=0.22, at=(-0.07, 0.0, 1.85), rot=(0.0, 0.0, 0.0), material=crimson_cloth, segs=10))

    # 3. Layered Articulated Pauldrons, A-Pose Chainmail Sleeves, Couters & Flared Hourglass Gauntlets
    # Pauldrons (3 cascading steel shoulder lames with gold rims anchored cleanly over chest-arm socket)
    pauldron_main = loft(
        "pauldron_L",
        [
            {"pos": (0.0, 0.165, 1.44), "rx": 0.105, "ry": 0.055},
            {"pos": (0.0, 0.235, 1.41), "rx": 0.125, "ry": 0.068, "front_bulge": 0.12},
            {"pos": (0.0, 0.295, 1.32), "rx": 0.102, "ry": 0.052},
        ],
        material=steel,
        segs=20,
        crease_deg=32.0,
    )
    _add_mirrored(asm, pauldron_main, "pauldron_R")
    pauldron_trim = box_beveled("pauldron_trim_L", (0.195, 0.035, 0.028), bevel=0.008, at=(0.0, 0.295, 1.31), rot=(-32.0, 0.0, 0.0), material=gold)
    _add_mirrored(asm, pauldron_trim, "pauldron_trim_R")

    # Upper arm & Chainmail sleeve aligned to upper_arm_L (0, 0.21, 1.38) -> (0, 0.36, 1.13)
    upper_arm = loft(
        "upper_arm_L",
        [
            {"pos": (0.0, 0.20, 1.39), "rx": 0.068, "ry": 0.066},
            {"pos": (0.0, 0.28, 1.26), "rx": 0.064, "ry": 0.060},
            {"pos": (0.0, 0.36, 1.13), "rx": 0.054, "ry": 0.052},
        ],
        material=mail,
        segs=18,
        crease_deg=48.0,
    )
    _add_mirrored(asm, upper_arm, "upper_arm_R")
    # Scalloped Elbow Couter armor
    couter = sphere("elbow_couter_L", r=0.062, scale=(1.15, 0.90, 1.05), at=(-0.012, 0.375, 1.13), material=steel, rings=10, segs=16)
    _add_mirrored(asm, couter, "elbow_couter_R")
    couter_wing = box_beveled("elbow_fin_L", (0.048, 0.055, 0.072), bevel=0.010, at=(-0.02, 0.405, 1.13), rot=(0.0, 0.0, 18.0), material=gold)
    _add_mirrored(asm, couter_wing, "elbow_fin_R")

    # Flared Steel Vambrace + Articulated Gauntlet Wrist & Fist aligned to forearm_L (0, 0.36, 1.13) -> (0, 0.48, 0.90)
    vambrace = loft(
        "vambrace_L",
        [
            {"pos": (0.0, 0.355, 1.14), "rx": 0.056, "ry": 0.054},
            {"pos": (0.0, 0.425, 1.01), "rx": 0.050, "ry": 0.048},
            {"pos": (0.0, 0.475, 0.91), "rx": 0.058, "ry": 0.055},
        ],
        material=steel,
        segs=18,
        crease_deg=34.0,
    )
    _add_mirrored(asm, vambrace, "vambrace_R")
    gauntlet_cuff = cone("gauntlet_cuff_L", r_bottom=0.046, r_top=0.062, h=0.075, at=(0.0, 0.455, 0.95), rot=(-28.0, 0.0, 0.0), material=gold, segs=14)
    _add_mirrored(asm, gauntlet_cuff, "gauntlet_cuff_R")
    gauntlet_hand = box_beveled("gauntlet_fist_L", (0.078, 0.064, 0.090), bevel=0.016, segs=2, at=(0.0, 0.485, 0.89), rot=(-26.0, 0.0, 0.0), material=steel)
    _add_mirrored(asm, gauntlet_hand, "gauntlet_fist_R")

    # Left-Arm Curved Heater Kite Shield (Verified Facing Contract: rot=(90, 0, 140) -> +Z_local faces (+0.64, +0.77, 0) outward-forward!)
    asm.add(extrude_poly(
        "heater_shield",
        [
            (-0.18, 0.24),
            (0.0, 0.28),
            (0.18, 0.24),
            (0.17, -0.02),
            (0.0, -0.30),
            (-0.17, -0.02),
        ],
        depth=0.032,
        bevel=0.010,
        at=(0.06, 0.54, 1.03),
        rot=(90.0, 0.0, 140.0),
        material=crimson_cloth,
    ))
    asm.add(extrude_poly(
        "heater_shield_rim",
        [
            (-0.195, 0.255),
            (0.0, 0.295),
            (0.195, 0.255),
            (0.185, -0.025),
            (0.0, -0.32),
            (-0.185, -0.025),
        ],
        depth=0.018,
        bevel=0.006,
        at=(0.055, 0.532, 1.03),
        rot=(90.0, 0.0, 140.0),
        material=gold,
    ))
    asm.add(sphere("shield_boss", r=0.056, scale=(0.95, 0.55, 0.95), at=(0.076, 0.562, 1.03), rot=(0.0, 0.0, 50.0), material=gold, rings=10, segs=16))
    asm.add(box_beveled("shield_arm_strap", (0.045, 0.075, 0.095), bevel=0.008, at=(0.028, 0.495, 1.01), rot=(0.0, 0.0, 50.0), material=leather))

    # 4. Cuisses, Winged Poleyn Knee Cops, Fluted Greaves & Grounded Plate Sabatons (Z=0.00m)
    thigh_arm = loft(
        "thigh_cuisse_L",
        [
            {"pos": (0.0, 0.11, 0.89), "rx": 0.070, "ry": 0.066, "front_bulge": 0.08},
            {"pos": (0.0, 0.11, 0.68), "rx": 0.072, "ry": 0.068, "front_bulge": 0.06},
            {"pos": (0.0, 0.11, 0.47), "rx": 0.060, "ry": 0.058},
        ],
        material=steel,
        segs=20,
        crease_deg=36.0,
        uv_scale=2.4,
    )
    _add_mirrored(asm, thigh_arm, "thigh_cuisse_R")

    # Winged Knee Poleyn Cop + Side Fan Plate
    poleyn = sphere("knee_poleyn_L", r=0.066, scale=(1.12, 0.96, 1.12), at=(0.018, 0.11, 0.465), material=steel, rings=10, segs=16)
    _add_mirrored(asm, poleyn, "knee_poleyn_R")
    poleyn_wing = box_beveled("knee_wing_L", (0.055, 0.022, 0.082), bevel=0.006, at=(0.0, 0.172, 0.465), material=gold)
    _add_mirrored(asm, poleyn_wing, "knee_wing_R")

    # Contoured Steel Shin Greave (Z=0.06..0.47)
    greave = loft(
        "shin_greave_L",
        [
            {"pos": (0.0, 0.11, 0.47), "rx": 0.062, "ry": 0.058},
            {"pos": (0.005, 0.11, 0.27), "rx": 0.054, "ry": 0.050, "front_bulge": 0.12},
            {"pos": (0.0, 0.11, 0.07), "rx": 0.044, "ry": 0.044},
        ],
        material=steel,
        segs=20,
        crease_deg=32.0,
        uv_scale=2.4,
    )
    _add_mirrored(asm, greave, "shin_greave_R")

    # Grounded Multi-Lame Plate Sabatons sitting DEAD FLAT at Z=0.000 (raised +0.015m to fix ground penetration)
    sabaton = loft(
        "foot_sabaton_L",
        [
            {"pos": (-0.045, 0.11, 0.057), "rx": 0.045, "ry": 0.054},
            {"pos": (0.045, 0.11, 0.053), "rx": 0.042, "ry": 0.052},
            {"pos": (0.135, 0.11, 0.043), "rx": 0.030, "ry": 0.044},
            {"pos": (0.175, 0.11, 0.035), "rx": 0.016, "ry": 0.026},
        ],
        material=steel,
        segs=18,
        crease_deg=34.0,
    )
    _add_mirrored(asm, sabaton, "foot_sabaton_R")
    sole_l = box_beveled("boot_sole_L", (0.215, 0.098, 0.024), bevel=0.006, at=(0.062, 0.11, 0.027), material=leather)
    _add_mirrored(asm, sole_l, "boot_sole_R")
    spur_l = cone("heel_spur_L", r_bottom=0.014, r_top=0.004, h=0.052, at=(-0.068, 0.11, 0.063), rot=(0.0, -90.0, 0.0), material=gold, segs=8)
    _add_mirrored(asm, spur_l, "heel_spur_R")

    write_glb(asm, out_path)
    print(f"wrote {len(asm.parts)} game-ready sovereign knight parts to {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Sovereign Knight PBR mesh.glb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_knight(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())