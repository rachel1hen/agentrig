"""Procedural 3D sculpted + PBR-textured Sovereign Knight mesh builder (`biped/v12`).

Outputs a multi-part `.glb` in glTF RH Y-up coordinates converted from BoneDry's
canonical RH Z-up meters, with every anatomical segment centered on the exact
canonical `biped.rs` bone landmarks so `load() | skeleton() | bind_skin()`
animates cleanly under `--strict --deny-warnings`.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = next(
    (p for p in (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents)
     if (p / "verify" / "meshkit").exists()),
    Path(__file__).resolve().parents[3],
)
sys.path.insert(0, str(ROOT / "verify"))

from meshkit import (  # noqa: E402
    AssemblyBuilder,
    bake_material,
    box_beveled,
    cone,
    extrude_poly,
    lathe,
    loft,
    sphere,
    torus,
    write_glb,
)


def build_knight(out_path: Path) -> None:
    # Bake procedural PBR albedo + metallicRoughness + normal PNG maps cleanly.
    steel = bake_material("forged_steel", "steel_plate", tint=(0.74, 0.79, 0.86), metallic=0.82, roughness=0.30, seed=11)
    dark_steel = bake_material("blackened_steel", "dark_steel", tint=(0.36, 0.40, 0.46), metallic=0.78, roughness=0.38, seed=23)
    gold = bake_material("gilded_gold", "gold_trim", tint=(0.98, 0.78, 0.28), metallic=0.90, roughness=0.24, seed=31)
    mail = bake_material("chainmail", "chainmail_mat", tint=(0.44, 0.47, 0.52), seed=41)
    leather = bake_material("stitched_leather", "leather_harness", tint=(0.35, 0.20, 0.12), seed=53)
    tabard = bake_material("cream_tabard", "heraldic_tabard", tint=(0.88, 0.84, 0.74), double_sided=True, seed=61)
    crimson = bake_material("woven_cloth", "crimson_heraldry", tint=(0.74, 0.15, 0.14), double_sided=True, seed=71)
    skin = bake_material("skin_warm", "skin_mat", tint=(0.80, 0.64, 0.53), seed=83)
    wood = bake_material("polished_wood", "shield_core", tint=(0.36, 0.22, 0.13), seed=97)

    asm = AssemblyBuilder("sovereign_knight")

    # ---- Under-body chainmail & sculpted head (canonical biped bone positions)
    asm.add(loft("torso_mail", [
        {"pos": (0.0, 0.0, 0.82), "rx": 0.115, "ry": 0.145},
        {"pos": (0.0, 0.0, 0.96), "rx": 0.110, "ry": 0.140},
        {"pos": (0.0, 0.0, 1.12), "rx": 0.115, "ry": 0.145},
        {"pos": (0.0, 0.0, 1.32), "rx": 0.145, "ry": 0.180, "front_bulge": 0.08},
        {"pos": (0.0, 0.0, 1.46), "rx": 0.085, "ry": 0.105},
    ], material=mail, segs=24, crease_deg=None, smooth_passes=2))
    asm.add(loft("neck_col", [
        {"pos": (0.0, 0.0, 1.42), "rx": 0.068, "ry": 0.072},
        {"pos": (0.0, 0.0, 1.50), "rx": 0.060, "ry": 0.062},
    ], material=skin, segs=18, crease_deg=None))
    asm.add(sphere("head", r=0.10, scale=(1.05, 0.92, 1.15), at=(0.01, 0.0, 1.56), material=skin, rings=12, segs=22))

    # ---- Sculpted Armet / Barbute Knight Helmet
    asm.add(lathe("helmet_skull", [
        (0.118, -0.02),
        (0.126, 0.015),
        (0.125, 0.055),
        (0.114, 0.095),
        (0.085, 0.130),
        (0.042, 0.152),
        (0.002, 0.160),
    ], material=steel, segs=28, oval=(1.10, 0.95), at=(0.005, 0.0, 1.54), crease_deg=55.0, subdiv_levels=1, smooth_passes=2))
    asm.add(lathe("helmet_brow_band", [
        (0.124, -0.012),
        (0.132, 0.0),
        (0.124, 0.012),
    ], material=gold, segs=28, oval=(1.12, 0.97), at=(0.008, 0.0, 1.565), crease_deg=42.0))
    # Sculpted visor with recessed slit geometry + cheek plates + nasal strip + chin bevor
    asm.add(lathe("helmet_visor", [
        (0.120, -0.045),
        (0.135, -0.045),
        (0.135, 0.045),
        (0.120, 0.045),
    ], material=dark_steel, segs=28, oval=(1.10, 0.95), at=(0.005, 0.0, 1.54), crease_deg=55.0, subdiv_levels=1, smooth_passes=2))
    # Visor slit cutout via thin extrude_poly (recessed grill)
    visor_slit_poly = [(-0.06, -0.012), (0.06, -0.012), (0.06, 0.012), (-0.06, 0.012)]
    asm.add(extrude_poly("helmet_visor_slit", visor_slit_poly, depth=0.008, bevel=0.002,
                         at=(0.135, 0.0, 1.545), rot=(90.0, 0.0, 0.0), material=dark_steel))
    asm.add(box_beveled("helmet_nasal", (0.032, 0.024, 0.110), bevel=0.005, segs=2,
                        at=(0.122, 0.0, 1.545), material=gold))
    asm.add(lathe("helmet_bevor", [
        (0.108, -0.035),
        (0.122, 0.0),
        (0.112, 0.045),
    ], material=steel, segs=24, oval=(1.16, 1.02), at=(0.012, 0.0, 1.465), crease_deg=45.0, smooth_passes=2))
    # Swept heraldic helmet crest with tapered geometry + gilded plume socket
    crest_poly = [
        (-0.11, 0.0), (-0.06, 0.055), (0.01, 0.080), (0.09, 0.068),
        (0.12, 0.020), (0.06, -0.008), (-0.07, -0.015),
    ]
    asm.add(extrude_poly("helmet_crest", crest_poly, depth=0.022, bevel=0.005,
                         at=(0.0, 0.0, 1.675), rot=(90.0, 0.0, 0.0), material=gold))
    # Crest attachment rivets
    asm.add(sphere("crest_rivet_1", r=0.006, at=(0.02, 0.0, 1.68), material=gold, rings=8, segs=12))
    asm.add(sphere("crest_rivet_2", r=0.006, at=(-0.08, 0.0, 1.68), material=gold, rings=8, segs=12))
    asm.add(loft("helmet_plume", [
        {"pos": (0.02, 0.0, 1.73), "rx": 0.024, "ry": 0.024},
        {"pos": (-0.06, 0.0, 1.77), "rx": 0.042, "ry": 0.030},
        {"pos": (-0.16, 0.0, 1.71), "rx": 0.036, "ry": 0.024},
        {"pos": (-0.23, 0.0, 1.60), "rx": 0.014, "ry": 0.012},
    ], material=crimson, segs=16, crease_deg=None, subdiv_levels=1, smooth_passes=2))

    # ---- Sculpted Fluted Cuirass, Gorget, Fauld Skirt & Belt
    asm.add(torus("gorget_ring", major_r=0.105, minor_r=0.024, at=(0.005, 0.0, 1.445), material=gold))
    asm.add(loft("cuirass_shell", [
        {"pos": (0.005, 0.0, 1.155), "rx": 0.132, "ry": 0.158, "front_bulge": 0.08},
        {"pos": (0.008, 0.0, 1.245), "rx": 0.145, "ry": 0.175, "front_bulge": 0.14},
        {"pos": (0.010, 0.0, 1.345), "rx": 0.162, "ry": 0.200, "front_bulge": 0.18},
        {"pos": (0.005, 0.0, 1.430), "rx": 0.135, "ry": 0.182, "front_bulge": 0.08},
    ], material=steel, segs=28, crease_deg=52.0, subdiv_levels=1, smooth_passes=2))
    # Sharpened center keel edge with rivet line
    asm.add(box_beveled("cuirass_keel", (0.045, 0.028, 0.245), bevel=0.006, segs=2,
                        at=(0.158, 0.0, 1.305), rot=(0.0, -7.0, 0.0), material=gold))
    for i in range(5):
        z = 1.18 + i * 0.045
        asm.add(sphere(f"keel_rivet_{i}", r=0.005, at=(0.165, 0.0, z), material=gold, rings=8, segs=12))
    for k, zf in enumerate((1.125, 1.070, 1.015)):
        scale = 1.0 + 0.07 * k
        asm.add(lathe(f"fauld_tier_{k + 1}", [
            (0.148 * scale, -0.028),
            (0.156 * scale, 0.026),
        ], material=steel if k != 1 else dark_steel, segs=26,
           oval=(0.86, 1.16), at=(0.006, 0.0, zf), crease_deg=42.0))
    asm.add(lathe("waist_belt", [
        (0.155, -0.022),
        (0.160, 0.022),
    ], material=leather, segs=26, oval=(0.88, 1.12), at=(0.006, 0.0, 1.158), crease_deg=45.0))
    # Belt buckle with tongue and frame depth
    asm.add(box_beveled("belt_buckle_frame", (0.030, 0.068, 0.056), bevel=0.007, segs=2,
                        at=(0.152, 0.0, 1.158), material=gold))
    asm.add(box_beveled("belt_buckle_tongue", (0.012, 0.028, 0.048), bevel=0.003, segs=2,
                        at=(0.182, 0.0, 1.158), material=steel))
    asm.add(sphere("buckle_rivet", r=0.005, at=(0.152, 0.0, 1.158), material=gold, rings=8, segs=12))

    # Heraldic front & back tabard panels with gilded trim + hem folds
    tab_poly = [(-0.125, 0.20), (0.125, 0.20), (0.145, -0.15), (0.0, -0.24), (-0.145, -0.15)]
    asm.add(extrude_poly("tabard_front", tab_poly, depth=0.020, bevel=0.004,
                         at=(0.148, 0.0, 0.87), rot=(90.0, 0.0, 90.0), material=tabard))
    # Hem fold edge loops via second layer
    hem_poly = [(-0.13, -0.15), (0.13, -0.15), (0.14, -0.24), (-0.14, -0.24)]
    asm.add(extrude_poly("tabard_front_hem", hem_poly, depth=0.012, bevel=0.003,
                         at=(0.148, 0.0, 0.87), rot=(90.0, 0.0, 90.0), material=tabard))
    asm.add(extrude_poly("tabard_back", tab_poly, depth=0.018, bevel=0.004,
                         at=(-0.105, 0.0, 0.87), rot=(90.0, 0.0, 90.0), material=crimson))
    # Faint cross on back for consistency
    asm.add(box_beveled("tabard_back_cross_v", (0.010, 0.024, 0.18), bevel=0.002,
                        at=(-0.105, 0.0, 0.88), material=crimson))
    asm.add(box_beveled("tabard_back_cross_h", (0.010, 0.10, 0.022), bevel=0.002,
                        at=(-0.105, 0.0, 0.94), material=crimson))
    asm.add(box_beveled("tabard_cross_v", (0.014, 0.032, 0.25), bevel=0.003,
                        at=(0.162, 0.0, 0.88), material=gold))
    asm.add(box_beveled("tabard_cross_h", (0.014, 0.14, 0.030), bevel=0.003,
                        at=(0.162, 0.0, 0.94), material=gold))

    # ---- Sculpted Layered Pauldrons + Arms + Fluted Gauntlets (Y-mirrored)
    asm.add_both(lathe("pauldron_cap_L", [
        (0.105, -0.040),
        (0.112, 0.0),
        (0.088, 0.042),
        (0.032, 0.066),
    ], material=steel, segs=24, oval=(1.05, 0.95), at=(0.0, 0.235, 1.430), rot=(18.0, 0.0, 0.0), subdiv_levels=1, smooth_passes=2))
    asm.add_both(box_beveled("pauldron_lame_L", (0.145, 0.040, 0.095), bevel=0.008, segs=2,
                             at=(0.0, 0.285, 1.350), rot=(12.0, 0.0, 0.0), material=gold))
    asm.add_both(loft("upper_arm_L", [
        {"pos": (0.0, 0.21, 1.38), "rx": 0.058, "ry": 0.058},
        {"pos": (0.0, 0.285, 1.255), "rx": 0.056, "ry": 0.056},
        {"pos": (0.0, 0.36, 1.13), "rx": 0.050, "ry": 0.050},
    ], material=mail, segs=18, crease_deg=None, smooth_passes=2))
    asm.add_both(cone("rerebrace_L", r_bottom=0.058, r_top=0.064, h=0.14,
                      at=(0.0, 0.275, 1.27), rot=(-31.0, 0.0, 0.0), material=steel, segs=20))
    asm.add_both(sphere("couter_L", r=0.062, scale=(1.15, 0.95, 1.05),
                        at=(-0.015, 0.36, 1.145), material=gold, rings=10, segs=18))
    asm.add_both(loft("vambrace_L", [
        {"pos": (0.0, 0.36, 1.13), "rx": 0.055, "ry": 0.055},
        {"pos": (0.0, 0.42, 1.015), "rx": 0.052, "ry": 0.050},
        {"pos": (0.0, 0.465, 0.93), "rx": 0.044, "ry": 0.044},
    ], material=steel, segs=20, crease_deg=48.0, smooth_passes=2))
    asm.add_both(box_beveled("gauntlet_L", (0.072, 0.066, 0.115), bevel=0.010, segs=2,
                             at=(0.0, 0.478, 0.89), rot=(-26.0, 0.0, 0.0), material=leather))
    # Gauntlet finger plates
    for i in range(4):
        y_off = 0.478 + (i - 1.5) * 0.018
        asm.add_both(box_beveled(f"gauntlet_finger_{i}_L", (0.055, 0.012, 0.035), bevel=0.003, segs=2,
                                 at=(0.065, y_off, 0.85), rot=(-26.0, 0.0, 0.0), material=steel))

    # ---- Sculpted Cuisses, Winged Poleyns, Greaves & Sabatons (Y-mirrored)
    asm.add_both(loft("thigh_L", [
        {"pos": (0.0, 0.11, 0.88), "rx": 0.088, "ry": 0.084},
        {"pos": (0.005, 0.11, 0.68), "rx": 0.082, "ry": 0.078, "front_bulge": 0.10},
        {"pos": (0.0, 0.11, 0.48), "rx": 0.068, "ry": 0.066},
    ], material=steel, segs=22, crease_deg=55.0, smooth_passes=2))
    asm.add_both(sphere("poleyn_knee_L", r=0.074, scale=(1.15, 0.95, 1.05),
                        at=(0.025, 0.11, 0.465), material=gold, rings=10, segs=20))
    # Winged poleyn side flutes
    asm.add_both(box_beveled("poleyn_wing_L", (0.045, 0.018, 0.085), bevel=0.006, segs=2,
                             at=(0.075, 0.11, 0.465), rot=(0.0, 0.0, -25.0), material=gold))
    asm.add_both(loft("shin_greave_L", [
        {"pos": (0.0, 0.11, 0.46), "rx": 0.072, "ry": 0.070},
        {"pos": (-0.008, 0.11, 0.28), "rx": 0.066, "ry": 0.064},
        {"pos": (0.0, 0.11, 0.08), "rx": 0.052, "ry": 0.050},
    ], material=steel, segs=22, crease_deg=55.0, smooth_passes=2))
    asm.add_both(loft("sabaton_L", [
        {"pos": (-0.03, 0.11, 0.055), "rx": 0.050, "ry": 0.056},
        {"pos": (0.06, 0.11, 0.048), "rx": 0.046, "ry": 0.062},
        {"pos": (0.145, 0.11, 0.036), "rx": 0.032, "ry": 0.042},
    ], material=dark_steel, segs=18, crease_deg=42.0, smooth_passes=2))
    # Grounding fix: ensure feet sit at Z=0
    asm.add_both(box_beveled("sabaton_sole_L", (0.085, 0.055, 0.012), bevel=0.003, segs=2,
                             at=(0.06, 0.11, 0.012), material=leather))

    # ---- Sculpted Beveled Heraldic Heater Shield mounted on Left Forearm
    # Normal for rot=(90, 0, 142) points outward (+Y) and forward (+X): n = (0.616, 0.788, 0),
    # keeping the sculpted shield face forward/outward and gauntlet_L behind the grip.
    shield_poly = [
        (-0.20, 0.25), (0.0, 0.27), (0.20, 0.25),
        (0.19, -0.02), (0.11, -0.22), (0.0, -0.34),
        (-0.11, -0.22), (-0.19, -0.02),
    ]
    shield_rim_poly = [(x * 1.07, y * 1.05) for (x, y) in shield_poly]
    scx, scy, scz = 0.068, 0.545, 0.955
    snx, sny = math.sin(math.radians(142.0)), -math.cos(math.radians(142.0))
    asm.add(extrude_poly("heater_shield", shield_poly, depth=0.030, bevel=0.006, arch_bend_x=-0.10,
                         at=(scx, scy, scz), rot=(90.0, 0.0, 142.0), material=wood))
    asm.add(extrude_poly("shield_rim", shield_rim_poly, depth=0.020, bevel=0.005, arch_bend_x=-0.10,
                         at=(scx - 0.004 * snx, scy - 0.004 * sny, scz), rot=(90.0, 0.0, 142.0), material=gold))
    # Beveled boss with radial depth
    asm.add(lathe("shield_boss", [
        (0.055, -0.015),
        (0.060, 0.0),
        (0.055, 0.015),
        (0.030, 0.025),
        (0.005, 0.020),
    ], material=steel, segs=20, at=(scx + 0.018 * snx, scy + 0.018 * sny, scz + 0.015),
       rot=(0.0, 0.0, 52.0), crease_deg=45.0, subdiv_levels=1, smooth_passes=2))
    asm.add(box_beveled("shield_grip", (0.022, 0.030, 0.14), bevel=0.004,
                        at=(scx - 0.032 * snx, scy - 0.032 * sny, 0.90),
                        rot=(0.0, 0.0, 52.0), material=leather))
    # Shield boss rivets
    for i in range(4):
        ang = i * math.pi / 2
        rx = 0.025 * math.cos(ang)
        ry = 0.025 * math.sin(ang)
        asm.add(sphere(f"shield_boss_rivet_{i}", r=0.005,
                       at=(scx + 0.018 * snx + rx, scy + 0.018 * sny + ry, scz + 0.025),
                       material=gold, rings=8, segs=12))

    write_glb(asm, out_path)
    print(f"wrote {len(asm.parts)} sculpted parts to {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate sculpted Sovereign Knight mesh.glb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_knight(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())