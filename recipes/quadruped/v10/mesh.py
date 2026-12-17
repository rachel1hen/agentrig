#!/usr/bin/env python3
"""Sculpted & Armored Warhorse mesh generator for recipes/quadruped/v10.

Outputs a crisp 512px PBR-textured GLB aligned in BoneDry Z-up meters to the
15-bone equine skeleton (`pelvis`, `spine`, `chest`, `neck`, `head`, `tail_1`,
`tail_2`, `thigh_FL..shin_BR`) so `bind_skin(..., mode="cor")` deforms cleanly
across all 5 gaits and idle clips with grounded hooves at Z = 0.00m.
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


def _build_leg(
    asm: AssemblyBuilder,
    *,
    tag: str,
    x_hip: float,
    y_hip: float,
    is_hind: bool,
    coat,
    mane_dark,
    hoof_mat,
    steel,
    leather,
) -> None:
    """Build an anatomically sculpted equine leg ending flat at Z = 0.00m."""
    x_knee = x_hip - 0.03 if is_hind else x_hip + 0.01
    x_ankle = x_hip - 0.07 if is_hind else x_hip + 0.01
    x_hoof = x_hip - 0.01 if is_hind else x_hip + 0.04

    upper = loft(
        f"leg_upper_{tag}",
        [
            {"pos": (x_hip + (0.02 if is_hind else 0.01), y_hip * 0.85, 1.04), "rx": 0.145 if is_hind else 0.125, "ry": 0.108 if is_hind else 0.095, "front_bulge": 0.10},
            {"pos": (x_hip, y_hip, 0.80), "rx": 0.110 if is_hind else 0.094, "ry": 0.086 if is_hind else 0.076, "front_bulge": 0.08},
            {"pos": (x_knee, y_hip, 0.54), "rx": 0.068, "ry": 0.060},
            {"pos": (x_knee, y_hip, 0.46), "rx": 0.052, "ry": 0.048},
        ],
        material=coat,
        segs=20,
        subdiv_levels=1,
        smooth_passes=2,
        crease_deg=60.0,
        uv_scale=2.4,
    )
    _add_mirrored(asm, upper, f"leg_upper_{tag[:-1]}R")

    # Sculpted carpal knee / angular equine hock joint (Z=0.45..0.52)
    joint_cap = sphere(
        f"leg_joint_{tag}",
        r=0.054,
        scale=(1.24 if is_hind else 1.05, 0.88, 1.10),
        at=(x_knee - (0.015 if is_hind else 0.0), y_hip, 0.48),
        material=coat,
        rings=10,
        segs=16,
    )
    _add_mirrored(asm, joint_cap, f"leg_joint_{tag[:-1]}R")

    # Slender muscular cannon bone down to fetlock (Z=0.14..0.48)
    cannon = loft(
        f"leg_cannon_{tag}",
        [
            {"pos": (x_knee, y_hip, 0.49), "rx": 0.048, "ry": 0.044},
            {"pos": (x_ankle, y_hip, 0.30), "rx": 0.036, "ry": 0.032},
            {"pos": (x_ankle, y_hip, 0.14), "rx": 0.035, "ry": 0.032},
        ],
        material=coat,
        segs=18,
        crease_deg=55.0,
        uv_scale=2.6,
    )
    _add_mirrored(asm, cannon, f"leg_cannon_{tag[:-1]}R")

    # Angled pastern + fetlock hair feathering (Z=0.06..0.16)
    pastern = loft(
        f"leg_pastern_{tag}",
        [
            {"pos": (x_ankle, y_hip, 0.16), "rx": 0.040, "ry": 0.036},
            {"pos": (0.5 * (x_ankle + x_hoof), y_hip, 0.10), "rx": 0.037, "ry": 0.035},
            {"pos": (x_hoof, y_hip, 0.06), "rx": 0.046, "ry": 0.044},
        ],
        material=mane_dark,
        segs=16,
        crease_deg=48.0,
    )
    _add_mirrored(asm, pastern, f"leg_pastern_{tag[:-1]}R")

    fetlock = cone(
        f"fetlock_tuft_{tag}",
        r_bottom=0.028,
        r_top=0.010,
        h=0.075,
        at=(x_ankle - 0.014, y_hip, 0.085),
        rot=(0.0, -14.0, 0.0),
        material=mane_dark,
        segs=10,
    )
    _add_mirrored(asm, fetlock, f"fetlock_tuft_{tag[:-1]}R")

    # Flat-bottomed keratin warhorse hoof seated flush at Z = 0.000
    hoof = lathe(
        f"hoof_{tag}",
        [
            (0.000, 0.000),
            (0.056, 0.000),
            (0.052, 0.045),
            (0.044, 0.072),
            (0.000, 0.072),
        ],
        at=(x_hoof, y_hip, 0.000),
        oval=(1.12, 0.94),
        material=hoof_mat,
        segs=20,
        crease_deg=34.0,
        uv_scale=2.0,
    )
    _add_mirrored(asm, hoof, f"hoof_{tag[:-1]}R")

    # Contoured wrap-around steel leg vambrace + leather strap on front cannons
    if not is_hind:
        greave = loft(
            f"shin_greave_{tag}",
            [
                {"pos": (x_ankle + 0.006, y_hip, 0.43), "rx": 0.046, "ry": 0.042},
                {"pos": (x_ankle + 0.007, y_hip, 0.30), "rx": 0.042, "ry": 0.038},
                {"pos": (x_ankle + 0.005, y_hip, 0.18), "rx": 0.040, "ry": 0.036},
            ],
            material=steel,
            segs=16,
            crease_deg=38.0,
        )
        _add_mirrored(asm, greave, f"shin_greave_{tag[:-1]}R")
        strap = torus(
            f"shin_strap_{tag}",
            major_r=0.040,
            minor_r=0.007,
            at=(x_ankle + 0.004, y_hip, 0.39),
            material=leather,
            major_segs=16,
            minor_segs=6,
        )
        _add_mirrored(asm, strap, f"shin_strap_{tag[:-1]}R")


def build_warhorse(out_path: Path) -> None:
    asm = AssemblyBuilder("armored_warhorse")

    # Crisp 512px PBR surface materials
    coat = bake_material("fur_coat", "horse_coat", tint=(0.48, 0.26, 0.13), roughness=0.68, size=512, seed=201)
    muzzle_skin = bake_material("skin_warm", "horse_muzzle", tint=(0.24, 0.18, 0.16), roughness=0.60, size=512, seed=205)
    mane_dark = bake_material("fur_coat", "horse_mane", tint=(0.14, 0.11, 0.09), roughness=0.76, size=512, seed=209)
    leather = bake_material("stitched_leather", "saddle_leather", tint=(0.36, 0.19, 0.10), roughness=0.56, size=512, seed=213)
    blanket = bake_material("woven_cloth", "saddle_blanket", tint=(0.70, 0.13, 0.12), roughness=0.82, size=512, seed=217)
    steel = bake_material("forged_steel", "barding_steel", tint=(0.70, 0.74, 0.80), metallic=0.90, roughness=0.25, size=512, seed=221)
    gold = bake_material("gilded_gold", "barding_gold", tint=(0.94, 0.74, 0.24), metallic=0.94, roughness=0.22, size=512, seed=225)
    hoof_mat = bake_material("bone_horn", "horse_hoof", tint=(0.18, 0.16, 0.15), roughness=0.44, size=256, seed=229)
    eye_mat = bake_material("ceramic_gloss", "horse_eye", tint=(0.09, 0.06, 0.05), roughness=0.08, size=256, seed=233)

    # 1. Rounded Muscular Torso Barrel & Croup (smooth rounded hindquarters behind hip)
    asm.add(loft(
        "horse_torso",
        [
            {"pos": (-0.29, 0.0, 0.99), "rx": 0.14, "ry": 0.14},
            {"pos": (-0.18, 0.0, 1.02), "rx": 0.21, "ry": 0.21, "front_bulge": 0.06},
            {"pos": (0.02, 0.0, 1.02), "rx": 0.23, "ry": 0.215},
            {"pos": (0.28, 0.0, 1.01), "rx": 0.24, "ry": 0.22},
            {"pos": (0.50, 0.0, 1.04), "rx": 0.25, "ry": 0.22, "front_bulge": 0.08},
            {"pos": (0.68, 0.0, 1.07), "rx": 0.24, "ry": 0.20, "front_bulge": 0.10},
            {"pos": (0.78, 0.0, 1.08), "rx": 0.14, "ry": 0.13},
        ],
        material=coat,
        segs=28,
        subdiv_levels=1,
        smooth_passes=2,
        crease_deg=60.0,
        uv_scale=3.2,
    ))

    _add_mirrored(
        asm,
        sphere("chest_muscle_L", r=0.125, scale=(1.15, 0.85, 1.10), at=(0.66, 0.09, 1.02), material=coat, rings=10, segs=16),
        "chest_muscle_R",
    )
    _add_mirrored(
        asm,
        sphere("rump_muscle_L", r=0.135, scale=(1.28, 0.90, 1.08), at=(-0.10, 0.095, 1.02), material=coat, rings=10, segs=16),
        "rump_muscle_R",
    )

    # 2. Arched Stallion Neck & Swept Continuous Mane Crest
    asm.add(loft(
        "horse_neck",
        [
            {"pos": (0.62, 0.0, 1.06), "rx": 0.22, "ry": 0.16},
            {"pos": (0.73, 0.0, 1.18), "rx": 0.19, "ry": 0.13, "front_bulge": 0.12},
            {"pos": (0.85, 0.0, 1.32), "rx": 0.16, "ry": 0.105, "front_bulge": 0.10},
            {"pos": (0.95, 0.0, 1.46), "rx": 0.13, "ry": 0.088},
            {"pos": (1.02, 0.0, 1.54), "rx": 0.11, "ry": 0.080},
        ],
        material=coat,
        segs=24,
        subdiv_levels=1,
        smooth_passes=2,
        crease_deg=60.0,
        uv_scale=2.6,
    ))

    # Continuous flowing dorsal mane crest (eliminates separated shark-fin cones)
    asm.add(loft(
        "horse_mane_crest",
        [
            {"pos": (0.58, 0.0, 1.22), "rx": 0.055, "ry": 0.025},
            {"pos": (0.68, 0.0, 1.32), "rx": 0.075, "ry": 0.032, "front_bulge": 0.10},
            {"pos": (0.79, 0.0, 1.44), "rx": 0.078, "ry": 0.034},
            {"pos": (0.90, 0.0, 1.56), "rx": 0.070, "ry": 0.032},
            {"pos": (0.97, 0.0, 1.63), "rx": 0.048, "ry": 0.026},
        ],
        material=mane_dark,
        segs=16,
        subdiv_levels=1,
        smooth_passes=2,
        crease_deg=50.0,
        uv_scale=2.2,
    ))
    asm.add(cone(
        "mane_forelock",
        r_bottom=0.042,
        r_top=0.008,
        h=0.17,
        at=(1.05, 0.0, 1.61),
        rot=(0.0, 52.0, 0.0),
        material=mane_dark,
        segs=10,
    ))

    # 3. Sculpted Horse Head, Muzzle, Nostrils, Visible Eyes, Brows & Pricked Ears
    asm.add(loft(
        "horse_head_cranium",
        [
            {"pos": (0.96, 0.0, 1.54), "rx": 0.115, "ry": 0.090},
            {"pos": (1.08, 0.0, 1.53), "rx": 0.110, "ry": 0.090, "front_bulge": 0.08},
            {"pos": (1.20, 0.0, 1.48), "rx": 0.086, "ry": 0.070},
            {"pos": (1.32, 0.0, 1.42), "rx": 0.068, "ry": 0.056},
        ],
        material=coat,
        segs=22,
        subdiv_levels=1,
        smooth_passes=2,
        crease_deg=55.0,
        uv_scale=2.2,
    ))
    asm.add(loft(
        "horse_muzzle",
        [
            {"pos": (1.26, 0.0, 1.44), "rx": 0.074, "ry": 0.062},
            {"pos": (1.37, 0.0, 1.38), "rx": 0.062, "ry": 0.055},
            {"pos": (1.42, 0.0, 1.35), "rx": 0.044, "ry": 0.042},
        ],
        material=muzzle_skin,
        segs=20,
        subdiv_levels=1,
        smooth_passes=2,
        crease_deg=55.0,
    ))
    _add_mirrored(
        asm,
        sphere("cheek_jowl_L", r=0.058, scale=(1.22, 0.52, 0.90), at=(1.05, 0.044, 1.49), material=coat, rings=10, segs=16),
        "cheek_jowl_R",
    )
    _add_mirrored(
        asm,
        sphere("nostril_L", r=0.017, scale=(1.1, 0.7, 1.2), at=(1.39, 0.036, 1.38), material=mane_dark, rings=8, segs=12),
        "nostril_R",
    )
    _add_mirrored(
        asm,
        sphere("brow_ridge_L", r=0.028, scale=(1.4, 0.78, 0.65), at=(1.12, 0.082, 1.56), material=coat, rings=8, segs=12),
        "brow_ridge_R",
    )
    _add_mirrored(
        asm,
        sphere("horse_eye_L", r=0.022, scale=(1.0, 0.78, 1.0), at=(1.125, 0.086, 1.532), material=eye_mat, rings=10, segs=14),
        "horse_eye_R",
    )
    ear_l = cone(
        "horse_ear_L",
        r_bottom=0.036,
        r_top=0.006,
        h=0.17,
        at=(0.98, 0.062, 1.66),
        rot=(-10.0, 14.0, 0.0),
        material=coat,
        segs=12,
        crease_deg=42.0,
    )
    _add_mirrored(asm, ear_l, "horse_ear_R")
    ear_tip_l = cone(
        "horse_ear_tip_L",
        r_bottom=0.024,
        r_top=0.004,
        h=0.10,
        at=(0.99, 0.065, 1.69),
        rot=(-10.0, 14.0, 0.0),
        material=mane_dark,
        segs=10,
    )
    _add_mirrored(asm, ear_tip_l, "horse_ear_tip_R")

    # Sculpted tail dock curving cleanly backward
    asm.add(loft(
        "horse_tail_dock",
        [
            {"pos": (-0.19, 0.0, 1.04), "rx": 0.058, "ry": 0.052},
            {"pos": (-0.30, 0.0, 0.95), "rx": 0.052, "ry": 0.048},
            {"pos": (-0.39, 0.0, 0.77), "rx": 0.046, "ry": 0.044},
            {"pos": (-0.43, 0.0, 0.56), "rx": 0.032, "ry": 0.030},
        ],
        material=mane_dark,
        segs=16,
        subdiv_levels=1,
        smooth_passes=1,
        crease_deg=48.0,
    ))

    # 4. Four Articulated Equine Legs + Grounded Hooves at Z=0.000
    _build_leg(asm, tag="FL", x_hip=0.60, y_hip=0.150, is_hind=False, coat=coat, mane_dark=mane_dark, hoof_mat=hoof_mat, steel=steel, leather=leather)
    _build_leg(asm, tag="BL", x_hip=-0.07, y_hip=0.145, is_hind=True, coat=coat, mane_dark=mane_dark, hoof_mat=hoof_mat, steel=steel, leather=leather)

    # 5. Royal Crimson Saddle Blanket, War Saddle, Rounded Side Skirts, Stirrups & Armor Barding
    # Contoured gold-bordered under-blanket + crimson caparison hug-fitted onto the back
    asm.add(loft(
        "saddle_blanket_gold_hem",
        [
            {"pos": (0.03, 0.0, 1.11), "rx": 0.145, "ry": 0.232},
            {"pos": (0.28, 0.0, 1.12), "rx": 0.150, "ry": 0.246},
            {"pos": (0.51, 0.0, 1.15), "rx": 0.145, "ry": 0.236},
        ],
        material=gold,
        segs=24,
        crease_deg=38.0,
    ))
    asm.add(loft(
        "saddle_blanket",
        [
            {"pos": (0.05, 0.0, 1.135), "rx": 0.140, "ry": 0.230},
            {"pos": (0.28, 0.0, 1.145), "rx": 0.145, "ry": 0.244},
            {"pos": (0.49, 0.0, 1.175), "rx": 0.140, "ry": 0.234},
        ],
        material=blanket,
        segs=24,
        crease_deg=40.0,
        uv_scale=3.0,
    ))

    # Contoured stitched leather saddle seat, pommel crest & cantle arch
    asm.add(box_beveled("saddle_seat", (0.34, 0.27, 0.065), bevel=0.022, segs=2, at=(0.28, 0.0, 1.255), material=leather))
    asm.add(extrude_poly(
        "saddle_pommel",
        [(-0.11, -0.02), (0.11, -0.02), (0.08, 0.14), (0.0, 0.18), (-0.08, 0.14)],
        depth=0.06,
        bevel=0.014,
        at=(0.45, 0.0, 1.28),
        rot=(90.0, 0.0, 90.0),
        material=leather,
    ))
    asm.add(extrude_poly(
        "saddle_cantle",
        [(-0.14, -0.02), (0.14, -0.02), (0.11, 0.16), (0.0, 0.20), (-0.11, 0.16)],
        depth=0.07,
        bevel=0.016,
        at=(0.12, 0.0, 1.28),
        rot=(90.0, 0.0, 90.0),
        material=leather,
    ))
    asm.add(box_beveled("pommel_gold_crest", (0.04, 0.13, 0.03), bevel=0.008, at=(0.45, 0.0, 1.44), material=gold))

    # Rounded leather saddle side skirts & soft sculpted rear saddlebags
    skirt_l = extrude_poly(
        "saddle_flap_L",
        [(-0.14, 0.08), (0.14, 0.08), (0.13, -0.10), (0.04, -0.20), (-0.08, -0.18), (-0.14, -0.08)],
        depth=0.028,
        bevel=0.010,
        at=(0.29, 0.232, 1.13),
        rot=(90.0, 0.0, 180.0),
        material=leather,
    )
    _add_mirrored(asm, skirt_l, "saddle_flap_R")
    bag_l = loft(
        "saddlebag_L",
        [
            {"pos": (-0.02, 0.215, 1.11), "rx": 0.06, "ry": 0.05},
            {"pos": (0.06, 0.220, 1.12), "rx": 0.07, "ry": 0.055},
            {"pos": (0.14, 0.210, 1.12), "rx": 0.05, "ry": 0.045},
        ],
        material=leather,
        segs=16,
        subdiv_levels=1,
        smooth_passes=1,
        crease_deg=48.0,
    )
    _add_mirrored(asm, bag_l, "saddlebag_R")

    asm.add(torus("girth_belt", major_r=0.228, minor_r=0.018, axis="x", at=(0.35, 0.0, 1.01), material=leather, major_segs=28, minor_segs=10))
    _add_mirrored(
        asm,
        box_beveled("stirrup_strap_L", (0.028, 0.016, 0.28), bevel=0.004, at=(0.31, 0.242, 0.94), material=leather),
        "stirrup_strap_R",
    )
    _add_mirrored(
        asm,
        torus("stirrup_iron_L", major_r=0.046, minor_r=0.009, axis="y", at=(0.31, 0.248, 0.77), material=gold, major_segs=18, minor_segs=8),
        "stirrup_iron_R",
    )

    # Flush-fitted Warhorse Chamfron (curved forehead armor shield + gold nasal ridge) & Peytral Breastplate
    chamfron = loft(
        "armor_chamfron",
        [
            {"pos": (1.03, 0.0, 1.59), "rx": 0.065, "ry": 0.078},
            {"pos": (1.13, 0.0, 1.56), "rx": 0.062, "ry": 0.074},
            {"pos": (1.24, 0.0, 1.50), "rx": 0.050, "ry": 0.056},
        ],
        material=steel,
        segs=18,
        crease_deg=34.0,
    )
    asm.add(chamfron)
    asm.add(box_beveled("chamfron_gold_ridge", (0.20, 0.020, 0.022), bevel=0.006, at=(1.13, 0.0, 1.605), rot=(0.0, 24.0, 0.0), material=gold))

    # Wrap-around sculpted steel peytral chest armor flush across front brisket
    asm.add(loft(
        "armor_peytral",
        [
            {"pos": (0.62, 0.0, 0.99), "rx": 0.145, "ry": 0.210},
            {"pos": (0.72, 0.0, 1.03), "rx": 0.132, "ry": 0.192},
            {"pos": (0.79, 0.0, 1.07), "rx": 0.105, "ry": 0.150},
        ],
        material=steel,
        segs=22,
        crease_deg=36.0,
        uv_scale=2.4,
    ))
    asm.add(sphere("peytral_medallion", r=0.044, scale=(0.45, 1.0, 1.0), at=(0.825, 0.0, 1.06), material=gold, rings=10, segs=16))

    # Crupper, stitched bridle headstall/noseband, gold bit rings & reins
    asm.add(box_beveled("crupper_strap", (0.24, 0.040, 0.024), bevel=0.006, at=(-0.06, 0.0, 1.18), material=leather))
    asm.add(box_beveled("bridle_noseband", (0.045, 0.122, 0.118), bevel=0.012, at=(1.31, 0.0, 1.40), rot=(0.0, 22.0, 0.0), material=leather))
    asm.add(box_beveled("bridle_headstall", (0.042, 0.172, 0.13), bevel=0.010, at=(1.02, 0.0, 1.55), rot=(0.0, 15.0, 0.0), material=leather))
    _add_mirrored(
        asm,
        box_beveled("bridle_cheek_L", (0.28, 0.016, 0.024), bevel=0.004, at=(1.17, 0.072, 1.47), rot=(0.0, 24.0, 0.0), material=leather),
        "bridle_cheek_R",
    )
    _add_mirrored(
        asm,
        torus("bridle_bit_ring_L", major_r=0.024, minor_r=0.006, axis="y", at=(1.34, 0.060, 1.37), material=gold, major_segs=16, minor_segs=8),
        "bridle_bit_ring_R",
    )
    _add_mirrored(
        asm,
        box_beveled("bridle_rein_L", (0.88, 0.016, 0.020), bevel=0.004, at=(0.90, 0.105, 1.35), rot=(-4.0, -4.0, 4.0), material=leather),
        "bridle_rein_R",
    )

    write_glb(asm, out_path)
    print(f"wrote {len(asm.parts)} game-ready warhorse parts to {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build sculpted & armored Warhorse PBR mesh.glb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_warhorse(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
