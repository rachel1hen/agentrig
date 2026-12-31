"""Parallel assembly-line 3D blueprint builder.

Instead of asking a single LLM call to emit 15-30 coupled 3D parts and PBR
materials simultaneously, breaks the asset into logical sub-assemblies
(stations), generates and critic-tests each sub-assembly independently in
parallel (with isolated per-station retries), and welds all verified parts
together along deterministic socket anchors before global critic verification.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yaml

import blueprint_scaffold as bs
import providers
import rewrite
import surgical_repair as sr


ASSEMBLY_STATION_SYSTEM = (
    "You are an expert AgentRig 3D component sculptor working on ONE isolated sub-assembly station. "
    "Generate ONLY the parts for this single sub-assembly with rich multi-station `loft` contours, "
    "clean `lathe` profiles (NO duplicate consecutive points, radii >= 0.005), crisp `beveled_box` / "
    "`capsule` / `extrude_poly` geometry, and realistic PBR materials (`max(rgb) >= 0.24` on dark cloth/hats). "
    "NEVER emit <think> tags or reasoning prose. Output ONLY raw valid JSON: {\"materials\": {...}, \"parts\": [...]} (no markdown fences, no prose)."
)


def _has_props(name: str, brief: str, design_spec: dict[str, Any]) -> bool:
    blob = f"{name} {brief} {json.dumps(design_spec.get('structural_parts') or [])}".lower()
    prop_tokens = (
        "broom", "staff", "wand", "sword", "axe", "spear", "shield", "bow",
        "lantern", "torch", "hammer", "scythe", "cane", "cloak", "cape",
        "wing", "pack", "bag", "cauldron", "guitar", "rifle", "book", "quiver", "jetpack",
    )
    return any(tok in blob for tok in prop_tokens)


_LAND_VEHICLE_RE = re.compile(
    r"\b(?:car|lamborghini|ferrari|porsche|bugatti|mclaren|aston_martin|corvette|supercar|hypercar|sports_car|coupe|roadster|race_car|f1|bus|truck|van|tank|jeep|tractor|train|motorcycle|ambulance|firetruck|buggy|rover|wagon|cart|scooter)(?:es|s)?\b",
    re.IGNORECASE,
)
_NONWHEELED_CRAFT_RE = re.compile(
    r"\b(?:ship|boat|yacht|submarine|plane|airplane|jet|fighter|spaceship|starship|rocket|shuttle|helicopter|drone|airship|hovercraft)(?:es|s)?\b",
    re.IGNORECASE,
)


def _is_nonwheeled_craft(name: str, brief: str) -> bool:
    clean_name = str(name or "").replace("_", " ").strip()
    clean_brief = bs._strip_injected_brief_annotations(brief).replace("_", " ").strip()
    filtered_brief = bs._GEOM_PLANE_RE.sub(" ", clean_brief)
    blob = f"{clean_name} {filtered_brief}".strip()
    return bool(_NONWHEELED_CRAFT_RE.search(blob)) and not bool(_LAND_VEHICLE_RE.search(blob))


_GROUNDED_PLAY_RE = re.compile(
    r"\b(?:baby|toddler|infant|crawling|sitting|seated|kneeling|crouching|squatting|"
    r"playing\s+(?:with|in)\s+mud|sandbox|mud\s+puddle)\b",
    re.I,
)
_HARD_SURFACE_SUBJ_RE = re.compile(
    r"\b(?:robot|mech|android|cyborg|golem|minecraft|voxel|crate|chest|cabinet|table|chair|desk|"
    r"house|castle|fortress|tower|building|bridge|car|bus|truck|van|tank|train|ship|boat|plane)\b",
    re.I,
)
_ORGANIC_MESH_PART_RE = re.compile(
    r"(?:^|_)(?:head|skull|face|cheek|jaw|torso|belly|chest|pelvis|diaper|thigh|shin|calf|"
    r"foot|feet|toe|upper_?arm|forearm|arm|hand|finger|ear|nose|tail|neck|snout|muzzle|"
    r"mud|puddle|mound|splash|clump|pile|soil|dirt|water|hair)(?:_|$|\d)",
    re.I,
)


def _is_grounded_play_or_baby(name: str, brief: str) -> bool:
    clean_name = str(name or "").replace("_", " ").strip()
    clean_brief = bs._strip_injected_brief_annotations(brief).replace("_", " ").strip()
    blob = f"{clean_name} {clean_brief}".strip()
    return bool(_GROUNDED_PLAY_RE.search(blob)) and not _LAND_VEHICLE_RE.search(blob) and not _NONWHEELED_CRAFT_RE.search(blob)


def plan_assembly_stations(
    name: str,
    archetype: str,
    brief: str,
    design_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Decompose an asset into focused, parallelizable component stations."""
    spec = design_spec or {}
    clean_brief = bs._strip_injected_brief_annotations(brief)
    low_blob = f"{name} {clean_brief}".lower()
    allow_vehicle_stations = (
        archetype not in ("biped", "quadruped", "architecture")
        or bs._is_vehicle_subject(name, "")
    )

    bounds_m = spec.get("bounds_m") if isinstance(spec.get("bounds_m"), dict) else {}
    spec_hz = bs._as_float(bounds_m.get("height_z"), 0.0)
    if allow_vehicle_stations and bs._is_vehicle_subject(name, clean_brief) and _is_nonwheeled_craft(name, clean_brief):
        cz = max(1.4, min(14.0, spec_hz)) if spec_hz > 0.2 else 1.80
        return [
            {
                "id": "hull_and_keel",
                "label": "Main Hull / Fuselage & Keel",
                "target_z": [0.0, round(cz * 0.62, 2)],
                "guidance": (
                    f"Build the primary central hull/fuselage body of {name} centered at `at[1]=0.0`, facing `+X` forward "
                    "(nose at `+X`, stern/tail at `-X`) using contoured `loft` (with `rot: [0, 90, 0]`) or `beveled_box`."
                ),
                "required_keywords": ("hull", "fuselage", "body", "keel"),
            },
            {
                "id": "cockpit_and_superstructure",
                "label": "Cockpit, Cabin & Bridge",
                "target_z": [round(cz * 0.50, 2), round(cz * 1.05, 2)],
                "guidance": (
                    f"Build the upper cockpit canopy / bridge / superstructure of {name} centered at `at[1]=0.0` with "
                    "forward `+X` windshield/windows and cleanly overlapped base onto hull."
                ),
                "required_keywords": ("cockpit", "canopy", "bridge", "cabin", "superstructure"),
            },
            {
                "id": "wings_and_thrusters",
                "label": "Wings, Stabilizers & Engines",
                "target_z": [round(cz * 0.18, 2), round(cz * 0.85, 2)],
                "guidance": (
                    "Build paired lateral wings/fins/outriggers (`mirror_y: true` on `+Y` side) plus rear `-X` thruster nozzles / rudder/mast "
                    "cleanly overlapped with the hull."
                ),
                "required_keywords": ("wing", "thruster", "engine", "fin", "mast", "sail", "rudder"),
            },
        ]

    if allow_vehicle_stations and bs._is_vehicle_subject(name, clean_brief):
        if bs._is_sports_car_subject(name, clean_brief):
            return [
                {
                    "id": "wheels_and_brakes",
                    "label": "Low Supercar Wheels & Brake Discs",
                    "target_z": [0.0, 0.70],
                    "target_x": [-1.75, 1.80],
                    "guidance": (
                        "Build ONLY 4 wheels & brake hubs via `mirror_y: true`: `wheel_FL` at `at: [1.40, 0.85, 0.0]` (`+X` front) and "
                        "`wheel_RL` at `at: [-1.35, 0.88, 0.0]` (`-X` rear), BOTH using 32-segment `lathe` with `rot: [-90, 0, 0]` "
                        "(tire radius `0.34m`, width `0.28m`, `profile` `[[0.22,-0.14],[0.34,-0.14],[0.34,0.14],[0.22,0.14]]` — NEVER `rot: [0,0,0]` or `beveled_box`), "
                        "plus `brake_caliper_FL` (`[1.40, 0.82, 0.34]`) and `brake_caliper_RL` (`[-1.35, 0.85, 0.34]`) with `mirror_y: true`."
                    ),
                    "required_keywords": ("wheel",),
                },
                {
                    "id": "undertray_and_nose",
                    "label": "Chassis Undertray & Forward Wedge Nose",
                    "target_z": [0.07, 0.54],
                    "target_x": [-2.15, 2.30],
                    "guidance": (
                        "Build ONLY 2 midline parts (`at[1] = 0.0`, `mirror_y: false`): flat `chassis_undertray` (`beveled_box`, `at: [0.0, 0.0, 0.11]`, `size: [4.2, 1.76, 0.08]`) "
                        "and low forward-diving `front_nose` (`loft` with `rot: [0, 90, 0]` sweeping along `+X` from `X=+1.25` to `X=+2.30`, half-width `ry <= 0.86m`, half-height `rx <= 0.22m`, bottom Z~0.14m)."
                    ),
                    "required_keywords": ("undertray", "chassis", "nose"),
                },
                {
                    "id": "main_body_and_hood",
                    "label": "Main Sculpted Body Shell & Sloping Hood",
                    "target_z": [0.14, 0.78],
                    "target_x": [-2.15, 2.05],
                    "guidance": (
                        "Build ONLY 2 midline sculpted body parts (`at[1] = 0.0`, `mirror_y: false`) in glossy `ceramic_gloss` paint: "
                        "`body_shell` (`loft` with `rot: [0, 90, 0]` sweeping from `X=-2.15` to `X=+1.85`, half-width `ry: 0.78..0.94m`, half-height `rx: 0.24..0.34m`) "
                        "and sloping raked `hood_panel` (`loft` with `rot: [0, 90, 0]` or tilted `beveled_box` spanning `X=+0.55..+2.05`, `Y=-0.84..+0.84`, `Z=0.40..0.72`). "
                        "ALL `rx`/`ry` MUST stay in METERS (<= 0.96m)!"
                    ),
                    "required_keywords": ("body", "hood", "shell"),
                },
                {
                    "id": "fenders_and_doors",
                    "label": "Flared Fenders, Doors & Side Intakes",
                    "target_z": [0.14, 0.80],
                    "target_x": [-1.85, 1.85],
                    "guidance": (
                        "Build ONLY paired side body panels (`mirror_y: true`, `at[1] ~ 0.82..0.92`): "
                        "sculpted `front_fender_L` over `+X` wheel arch (`X=+0.80..+1.85, Z=0.22..0.68`), "
                        "muscular flared `rear_fender_L` over `-X` wheel arch (`X=-1.85..-0.55, Z=0.22..0.78`), "
                        "clean `door_side_L` (`X=-0.55..+0.75, Z=0.16..0.70`, half-thickness `<= 0.14m`), and recessed `side_intake_L` (`X=-0.55..-0.05`). "
                        "NEVER set any `rx`/`ry` > 0.95m!"
                    ),
                    "required_keywords": ("fender", "door", "intake"),
                },
                {
                    "id": "cabin_and_glass",
                    "label": "Fastback Canopy, Windshield & Engine Deck",
                    "target_z": [0.64, 1.16],
                    "target_x": [-1.55, 1.05],
                    "guidance": (
                        "Build ONLY upper cabin parts centered on midline (`at[1] = 0.0`, `mirror_y: false`): "
                        "low tapered fastback `cabin_canopy` (`loft` with `rot: [0, 90, 0]` spanning `X=-1.15..+0.65`, `Z=0.70..1.14`, half-width `ry: 0.55..0.74m`, half-height `rx: 0.12..0.22m`, sloping cleanly down toward rear `-X`), "
                        "raked `windshield_raked` in `smoked_glass` (`X=+0.25..+1.05, Z=0.66..1.10`), and slotted `engine_deck` louvers (`X=-1.65..-0.75, Z=0.66..0.82`)."
                    ),
                    "required_keywords": ("cabin", "canopy", "roof", "windshield"),
                },
                {
                    "id": "aero_trim_and_lights",
                    "label": "Front Splitter, Wing, Diffuser & LED Lights",
                    "target_z": [0.07, 0.98],
                    "target_x": [-2.35, 2.38],
                    "guidance": (
                        "Build ONLY crisp aero trim & lights at exact fore/aft ends: "
                        "`front_splitter` (`beveled_box` at `[2.18, 0.0, 0.09]`, `size: [0.36, 1.88, 0.06]`), "
                        "`rear_diffuser` (`beveled_box` at `[-2.15, 0.0, 0.14]`, `size: [0.32, 1.78, 0.16]`), "
                        "`rear_spoiler` (`beveled_box` at `[-1.98, 0.0, 0.88]`, `size: [0.28, 1.72, 0.06]`), "
                        "emissive `headlight_L` (`at: [2.12, 0.64, 0.42]`, `mirror_y: true`), and "
                        "`taillight_L` (`at: [-2.16, 0.62, 0.54]`, `mirror_y: true`)."
                    ),
                    "required_keywords": ("splitter", "spoiler", "diffuser", "light"),
                },
            ]
        return [
            {
                "id": "wheels_and_axles",
                "label": "Wheels & Axles",
                "target_z": [0.0, 0.85],
                "guidance": (
                    "Build grounded front & rear wheel pairs (`wheel_FL`, `wheel_RL`) with `mirror_y: true` on `+Y` left side, "
                    "resting cleanly on Z=0.0 (`at[2] = wheel_radius`). Use `lathe` (`rot: [-90, 0, 0]`) or `capsule(axis='y', rot=[0,0,0])` — NEVER `beveled_box`. "
                    "Inset wheels inside wheelbase (`X ~ +0.36*L` and `-0.34*L`, e.g. `+1.8m` / `-1.7m` for a 5m body). Include `axle_front` / `axle_rear` connecting left/right hubs."
                ),
                "required_keywords": ("wheel",),
            },
            {
                "id": "chassis_and_bumpers",
                "label": "Chassis Frame & Bumpers",
                "target_z": [0.40, 0.90],
                "guidance": (
                    "Build `chassis_frame`, `bumper_front` (`+X`), and `bumper_rear` (`-X`) using `beveled_box` centered at `at[1]=0.0`, "
                    "lifted cleanly above wheel axle height (`bottom Z >= 0.42m`) with metallic/dark-rubber PBR contrast (`max(rgb) >= 0.16`)."
                ),
                "required_keywords": ("chassis",),
            },
            {
                "id": "cabin_and_roof",
                "label": "Cabin Body, Roof & Windows",
                "target_z": [0.80, 2.75],
                "guidance": (
                    "Build main passenger `body_shell`, overhanging `roof_panel`, side `window_side_L` (`mirror_y: true`), and front `windshield` (`ceramic_gloss` blue-tinted glass) "
                    "facing `+X` using `beveled_box`. On hooded buses/trucks, end `body_shell` & `roof_panel` behind the front hood tier."
                ),
                "required_keywords": ("body", "cabin", "shell", "roof"),
            },
            {
                "id": "front_hood_and_lights",
                "label": "Front Hood, Grille & Lights",
                "target_z": [0.75, 1.55],
                "guidance": (
                    "Build protruding lower front `hood` (`+X` ahead of windshield), ribbed `grille`, `headlight_L` (`mirror_y: true`, emissive), "
                    "and `taillight_L` (`mirror_y: true`, `-X`, emissive) at lower bumper/hood height."
                ),
                "required_keywords": ("hood", "grille", "light"),
            },
        ]

    if archetype not in ("quadruped", "architecture") and _is_grounded_play_or_baby(name, brief):
        is_mud_scene = any(w in low_blob for w in ("mud", "puddle", "dirt", "sand", "clay", "splash"))
        seated_stations: list[dict[str, Any]] = [
            {
                "id": "seated_legs_and_pelvis",
                "label": "Seated Pelvis & Chubby Bent Legs",
                "target_z": [0.0, 0.30],
                "guidance": (
                    "Build seated chubby `pelvis` / diaper (`loft` or rounded `sphere` resting cleanly at `Z=0.02..0.18`, `at: [0.0, 0.0, 0.09]`), "
                    "`thigh_L` (chubby contoured `loft` or `capsule(axis='z', rot=[0, 78, 0])` extending FORWARD `+X` along the ground from hip `[0.04, 0.085, 0.09]` to knee `[0.18, 0.12, 0.07]`, `mirror_y: true`), "
                    "`shin_L` (bent chubby `capsule`/`loft` from knee to ankle, `mirror_y: true`), and rounded `foot_L` (`sphere` or sculpted `loft`, `mirror_y: true`, resting on `Z=0.0`). "
                    "NEVER use `beveled_box` or `box`; keep legs chubby and baby-proportioned (`~0.55-0.75m` total character height when seated)."
                ),
                "required_keywords": ("pelvis", "thigh", "leg", "foot", "diaper"),
            },
            {
                "id": "baby_torso_and_arms",
                "label": "Chubby Torso & Reaching Arms",
                "target_z": [0.13, 0.46],
                "guidance": (
                    "Build plump rounded baby `torso` (`loft` at `[0.0, 0.0, 0.14]` with 5-6 smooth stations `z: 0.0..0.24`, chubby belly `rx~0.115, ry~0.125`, `subdiv_levels: 1`, `smooth_passes: 2`, `rot: [0, 12, 0]` leaning slightly forward `+X` toward play area), "
                    "paired `upper_arm_L` + `forearm_L` (`capsule` or contoured `loft`, `mirror_y: true`, `at[1] >= 0.11`) reaching forward and downward toward `X=+0.22..+0.32, Z=0.08..0.22`, "
                    "and rounded chubby `hand_L` (`sphere` or `sdf_blend`, `mirror_y: true` — NEVER `beveled_box`)."
                ),
                "required_keywords": ("torso", "arm", "hand"),
            },
            {
                "id": "baby_head_and_face",
                "label": "Rounded Baby Head, Face & Hair",
                "target_z": [0.33, 0.72],
                "guidance": (
                    "Build short `neck` (`capsule` at `[0.03, 0.0, 0.35]`, `r: 0.042, len: 0.06`), "
                    "large expressive rounded baby `head` (`sphere` or 6-station sculpted `loft` centered ~`[0.05, 0.0, 0.48]`, `r ~ 0.12`, `subdiv_levels: 1`, `smooth_passes: 2`), "
                    "soft rounded `cheek_L` (`sphere`, `mirror_y: true`), rounded `ear_L` (`sphere`/`loft`, `mirror_y: true` on sides of head `at[1] ~ 0.115`), "
                    "small button `nose` (`at[1] = 0.0, +X` front), expressive forward-facing `eye_L` (`sphere`, `mirror_y: true`, `r: 0.016` on `+X` front of face — NEVER bigger than 0.025m), "
                    "and soft `hair_tuft` (`loft`/`sphere` crown curls — NEVER `beveled_box`)."
                ),
                "required_keywords": ("head",),
            },
        ]
        if is_mud_scene:
            seated_stations.insert(0, {
                "id": "mud_and_ground",
                "label": "Sculpted Mud Puddle, Mounds & Splashes",
                "target_z": [0.0, 0.22],
                "guidance": (
                    "Build an organic grounded mud play scene on `Z=0.0` directly in front of the baby (`X ~ +0.16..+0.46`): "
                    "`mud_puddle` (wide organic multi-station `loft` or `lathe` puddle with wavy rim `rx~0.26..0.34, ry~0.30..0.38`, `Z=0.0..0.035`, `subdiv_levels: 1`), "
                    "`mud_mound` (sculpted `sdf_blend` or multi-station `loft` mound at `[0.28, 0.0, 0.01]`, `Z=0.01..0.12`, `subdiv_levels: 1`, `smooth_passes: 2`), "
                    "and `mud_clump_L` (`sphere` / organic `loft`, `mirror_y: true` beside the mound). "
                    "Use rich wet glossy dark-brown mud (`roughness: 0.18..0.28`) vs matte earthy clay (`roughness: 0.85`). "
                    "STRICTLY FORBIDDEN: ZERO `beveled_box` or `box` cubes!"
                ),
                "required_keywords": ("mud", "puddle", "mound", "earth", "dirt"),
            })
        return seated_stations
    if archetype == "biped":
        hat_hint = ""
        if any(w in low_blob for w in ("witch", "wizard", "hat", "mage", "sorcer")):
            hat_hint = (
                " Include signature pointed headwear: `hat_brim` as a thin circular `lathe` (profile `[[0.005, 0.0], [0.26, 0.0], [0.26, 0.03], [0.005, 0.03]]`, NO duplicate consecutive points!) "
                "and tall pointed `hat_cone` (`cone` with `r_bottom: 0.13`, `r_top: 0.01`, `h: 0.38`) overlapping cleanly atop the brim."
            )
        elif any(w in low_blob for w in ("helmet", "knight", "armor", "crown", "king", "queen", "horn", "viking", "samurai", "astronaut", "robot")):
            hat_hint = (
                f" Include the signature helmet/crown/visor/horns matching '{brief or name}' cleanly fitted onto the upper/front `head`."
            )
        stations: list[dict[str, Any]] = [
            {
                "id": "legs_and_feet",
                "label": "Grounded Legs & Boots",
                "target_z": [0.0, 0.88],
                "guidance": (
                    "Build ONLY `foot_L` (contoured `loft` or rounded `capsule` boot/foot at `Z=0.0..0.08`, `at: [0.05, 0.12, 0.04]`, `subdiv_levels: 1`), "
                    "`shin_L` (contoured `loft` `at: [0.0, 0.12, 0.07]`, local `stations[].z: 0.0..0.42`), and "
                    "`thigh_L` (contoured `loft` `at: [0.0, 0.12, 0.46]`, local `stations[].z: 0.0..0.42`). "
                    "ALL three parts MUST set `mirror_y: true` and `at[1] >= 0.11` so left & right legs separate cleanly. "
                    "Keep thigh STRICTLY ABOVE shin, and shin STRICTLY ABOVE foot."
                ),
                "required_keywords": ("thigh", "shin", "foot", "boot"),
            },
            {
                "id": "torso_and_skirt",
                "label": "Pelvis, Torso & Tunic/Robe",
                "target_z": [0.82, 1.46],
                "guidance": (
                    "Build ONLY central midline parts (`at[1] = 0.0`, `mirror_y: false`): `pelvis` (`Z=0.82..0.98`), "
                    "contoured multi-station `torso` / `bodice` `loft` (`at: [0.0, 0.0, 0.94]`, local `stations[].z: 0.0..0.50` tapering at waist and flaring at shoulders `ry=0.18`), "
                    "plus belt/buckle/skirt or cloak collar overlapped cleanly onto pelvis/shoulders. Use `max(rgb) >= 0.24` on dark cloth."
                ),
                "required_keywords": ("torso", "spine", "bodice", "pelvis"),
            },
            {
                "id": "head_and_headwear",
                "label": "Neck, Head, Eyes & Headwear",
                "target_z": [1.43, 2.10],
                "guidance": (
                    "Build ONLY `neck` (`capsule` or `loft` at `[0.0, 0.0, 1.43..1.54]` — NEVER `extrude_poly`), "
                    "sculpted `head` (`loft` or `sphere` centered around `[0.0, 0.0, 1.62]`), and forward-facing `eye_L` "
                    "(`sphere`, `mirror_y: true`, `at: [0.078, 0.042, 1.62]`, `r: 0.022` — strictly `+X > 0` front of head!). "
                    "Mount any hat brim above eye height (`at[2] >= 1.69`) so the face and eyes stay completely visible."
                    + hat_hint
                ),
                "required_keywords": ("head",),
            },
            {
                "id": "arms_and_hands",
                "label": "Arms & Hands",
                "target_z": [0.86, 1.40],
                "guidance": (
                    "Build ONLY paired arm chain (`mirror_y: true` on `+Y` left side, NO separate `hand_left`/`hand_right` clones!): "
                    "`upper_arm_L` anchored at shoulder `[0.0, 0.20, 1.38]` hanging DOWNWARD/FORWARD to elbow `[0.12, 0.22, 1.12]`, "
                    "`forearm_L` from elbow `[0.12, 0.22, 1.12]` reaching forward to wrist `[0.32, 0.16, 0.94]`, and "
                    "`hand_L` (sculpted `sphere` or contoured `loft` — NEVER `beveled_box`) at `[0.35, 0.14, 0.92]`. "
                    "Keep `at[1] >= 0.14` and NEVER put upper arm or forearm above shoulder Z=1.42m!"
                ),
                "required_keywords": ("arm", "hand"),
            },
        ]
        if _has_props(name, brief, spec):
            if "broom" in low_blob:
                prop_guide = (
                    "Build iconic witch's broom at midline `at[1] = 0.0`: `broom_handle` as a long wooden `capsule` with "
                    "`axis: \"z\"`, `rot: [0.0, 90.0, 0.0]`, `at: [0.05, 0.0, 0.92]`, `r: 0.022`, `len: 1.35` (NEVER `axis: \"y\"`!), "
                    "`broom_binding` metallic collar band, and `broom_bristles` (`cone` or flared `loft` rotated along `-X` around `at: [-0.72, 0.0, 0.92]`) overlapping cleanly onto the `-X` end of `broom_handle`."
                )
            else:
                prop_guide = (
                    f"Build the iconic held prop/accessory described in '{brief or name}' around grip height `Z ~ 0.92m` "
                    "(for staves/weapons along X, use `capsule` with `axis: \"z\"` and `rot: [0.0, 90.0, 0.0]`, NEVER `axis: \"y\"`), "
                    "with secondary trim/head/guard parts overlapped cleanly onto the shaft/body."
                )
            stations.append({
                "id": "props_and_accessories",
                "label": "Signature Props & Accessories",
                "target_z": [0.75, 1.25],
                "guidance": prop_guide,
                "required_keywords": (),
            })
        return stations

    if archetype == "quadruped":
        quad_stations: list[dict[str, Any]] = [
            {
                "id": "front_legs",
                "label": "Front Legs & Paws",
                "target_z": [0.0, 0.48],
                "guidance": (
                    "Build `paw_FL`, `forearm_FL`, and `upper_arm_FL` at `+X` front (`at[0] ~ +0.28`, `at[1] ~ 0.11`, `mirror_y: true`), "
                    "stacked bottom-to-top cleanly from `Z=0.0` (paw) up to shoulder `Z=0.48` with upright `rot: [0,0,0]`."
                ),
                "required_keywords": ("paw", "leg", "arm", "shin"),
            },
            {
                "id": "rear_legs",
                "label": "Rear Legs & Paws",
                "target_z": [0.0, 0.48],
                "guidance": (
                    "Build `paw_RL`, `shin_RL`, and `thigh_RL` at `-X` rear (`at[0] ~ -0.28`, `at[1] ~ 0.11`, `mirror_y: true`), "
                    "stacked bottom-to-top cleanly from `Z=0.0` (paw) up to hip `Z=0.48` with upright `rot: [0,0,0]`."
                ),
                "required_keywords": ("paw", "leg", "thigh", "shin"),
            },
            {
                "id": "torso_and_tail",
                "label": "Body Torso & Tail",
                "target_z": [0.28, 0.65],
                "guidance": (
                    "Build midline (`at[1] = 0.0`) `torso` (`loft` oriented fore-and-aft along X via `rot: [0, 90, 0]` spanning `X=-0.35..+0.35` at belly `Z >= 0.30`) "
                    "and `tail` extending behind `-X` (`at[0] < -0.35`, trailing rearward)."
                ),
                "required_keywords": ("torso", "body"),
            },
            {
                "id": "head_and_neck",
                "label": "Neck, Head, Muzzle & Ears",
                "target_z": [0.45, 0.85],
                "guidance": (
                    "Build `neck`, sculpted `head`, forward `muzzle`, `nose` (`at[1]=0.0`, facing `+X`), "
                    "`ear_L` (`mirror_y: true`), and forward `eye_L` (`mirror_y: true`, `at[0] > 0`)."
                ),
                "required_keywords": ("head",),
            },
        ]
        if any(w in low_blob for w in ("wing", "dragon", "griffin", "pegasus", "wyvern", "gargoyle")):
            quad_stations.append({
                "id": "wings_and_crest",
                "label": "Paired Wings & Dorsal Crest",
                "target_z": [0.55, 1.25],
                "guidance": (
                    "Build paired wings (`wing_L` with `mirror_y: true` on `+Y` side using wide `extrude_poly` or `beveled_box` membrane angled outward/upward, NEVER `lathe`) "
                    "and dorsal shoulder ridge cleanly meeting the upper spine."
                ),
                "required_keywords": (),
            })
        return quad_stations

    if bs._is_botanical_tree_subject(name, brief):
        lstyle = bs._infer_leaf_style(name, brief)
        return [
            {
                "id": "roots_and_trunk",
                "label": "Flared Roots & Gnarled Trunk",
                "target_z": [0.0, 2.40],
                "guidance": (
                    f"Build ONLY `trunk_and_roots` for {name} using `primitive: botanical_branch`, `material: trunk_bark` (`preset: tree_bark`), "
                    "`points: [[0.0, 0.0, 0.0, 0.34], [0.04, 0.02, 0.85, 0.22], [0.09, -0.03, 1.75, 0.16], [0.04, 0.02, 2.35, 0.11]]`, "
                    "`segments: 18, flute_count: 6, flute_amp: 0.24, fork_depth: 1, fork_count: 3, subdiv_levels: 1, smooth_passes: 2`. "
                    "NEVER use `beveled_box` or plain `capsule` cylinders."
                ),
                "required_keywords": ("trunk", "root"),
            },
            {
                "id": "primary_boughs_and_twigs",
                "label": "Asymmetric Boughs & Fine Twigs",
                "target_z": [1.55, 3.70],
                "guidance": (
                    f"Build 4-6 asymmetric primary boughs (`bough_front`, `bough_rear`, `bough_left`, `bough_right`, `crown_leader`) for {name} using `primitive: botanical_branch` "
                    "(`segments: 14, fork_depth: 2, fork_count: 3, subdiv_levels: 1, smooth_passes: 2`, `material: branch_wood`). "
                    "Each bough MUST start overlapped inside upper trunk (`z=1.55..2.25m`) and sweep outward & upward along different compass directions (`+X/-X/+Y/-Y`) down to slender `r=0.025m` twigs."
                ),
                "required_keywords": ("bough", "branch"),
            },
            {
                "id": "foliage_leaf_sprays",
                "label": "Sculpted 3D Leaf Sprays & Crown",
                "target_z": [2.25, 4.65],
                "guidance": (
                    f"Build 8-12 layered crown foliage clusters (`leaf_canopy_1`..`leaf_canopy_10`) for {name} using `primitive: leaf_spray` "
                    f"(`leaf_style: '{lstyle}'`, `leaf_count: 160-200`, `spread: [0.62, 0.62, 0.42]`, `leaf_len: 0.13`, `leaf_width: 0.068`, `twig_branches: 5`, `material: foliage_leaf`). "
                    "Anchor each `leaf_spray` overlapping the outer bough & twig tips (`z=2.4..4.3m`) with varied radial XY positions and airy gaps showing inner bark boughs. "
                    "NEVER emit `sphere`, `cone`, or `beveled_box`!"
                ),
                "required_keywords": ("leaf", "foliage", "canopy", "crown"),
            },
        ]

    if archetype == "architecture":
        return [
            {
                "id": "foundation_and_plinth",
                "label": "Foundation Plinth",
                "target_z": [0.0, 0.50],
                "guidance": "Build grounded stone foundation plinth/terrace resting flush on `Z=0.0` (`at[1]=0.0`).",
                "required_keywords": (),
            },
            {
                "id": "walls_and_gate",
                "label": "Curtain Walls & Gatehouse",
                "target_z": [0.45, 2.80],
                "guidance": "Build outer curtain walls, recessed `+X` gatehouse arch/doors, and flanking wall battlements.",
                "required_keywords": (),
            },
            {
                "id": "corner_towers",
                "label": "Corner Towers & Spires",
                "target_z": [0.45, 4.20],
                "guidance": "Build mirrored `tower_L` (`mirror_y: true`) cylinders (`lathe`/`loft`) topped with conical spires.",
                "required_keywords": (),
            },
            {
                "id": "central_keep",
                "label": "Central Keep & Roof",
                "target_z": [0.45, 5.20],
                "guidance": "Build elevated central keep, upper crenellations, roof, and banners centered at `at[1]=0.0`.",
                "required_keywords": (),
            },
        ]

    # Generic fallback: 3 clean vertical/functional tiers scaled dynamically to Stage-1 height
    gz = max(0.25, min(12.0, spec_hz)) if spec_hz > 0.1 else 1.70
    return [
        {
            "id": "base_support",
            "label": "Grounded Base & Support",
            "target_z": [0.0, round(gz * 0.28, 2)],
            "guidance": f"Build ONLY the grounded base/stand/footing of {name} resting cleanly on `Z=0.0`.",
            "required_keywords": (),
        },
        {
            "id": "main_body",
            "label": "Primary Sculpted Body",
            "target_z": [round(gz * 0.23, 2), round(gz * 0.72, 2)],
            "guidance": f"Build ONLY the central sculpted core body, torso/chassis/frame, and main structural silhouettes of {name} above the base.",
            "required_keywords": (),
        },
        {
            "id": "upper_details",
            "label": "Upper Crown & Fine Details",
            "target_z": [round(gz * 0.65, 2), round(gz * 1.05, 2)],
            "guidance": f"Build ONLY the top crown, head/cap/rim, trim, hardware, and signature silhouette details of {name}.",
            "required_keywords": (),
        },
    ]


_STATION_LANDMARK_HINTS: dict[str, tuple[str, ...]] = {
    # Sports cars & supercars
    "wheels_and_brakes": ("wheel", "tire", "brake", "caliper", "hub", "rim"),
    "undertray_and_nose": ("undertray", "chassis", "nose", "front_bumper"),
    "main_body_and_hood": ("body_shell", "body", "hood", "bonnet"),
    "fenders_and_doors": ("fender", "door", "intake", "side_skirt", "quarter"),
    "cabin_and_glass": ("cabin", "canopy", "roof", "windshield", "glass", "engine_deck", "louver"),
    "aero_trim_and_lights": ("splitter", "spoiler", "wing", "diffuser", "headlight", "taillight", "exhaust"),
    # Utility vehicles (trucks, buses, trains, motorcycles)
    "wheels_and_axles": ("wheel", "tire", "axle", "hub", "rim"),
    "chassis_and_bumpers": ("chassis", "frame", "bumper", "bed", "undertray"),
    "cabin_and_roof": ("cabin", "body", "shell", "roof", "window", "windshield", "door"),
    "front_hood_and_lights": ("hood", "grille", "headlight", "taillight", "nose", "light"),
    # Watercraft, aircraft, spacecraft
    "hull_and_keel": ("hull", "fuselage", "keel", "body", "bow", "stern", "deck"),
    "cockpit_and_superstructure": ("cockpit", "canopy", "bridge", "cabin", "superstructure", "tower", "windshield"),
    "wings_and_thrusters": ("wing", "thruster", "engine", "nacelle", "fin", "stabilizer", "mast", "sail", "rudder"),
    # Bipeds & seated characters
    "legs_and_feet": ("foot", "feet", "boot", "shoe", "shin", "calf", "thigh", "leg", "knee"),
    "torso_and_skirt": ("pelvis", "hip", "waist", "torso", "chest", "bodice", "skirt", "robe", "coat", "belt"),
    "head_and_headwear": ("neck", "head", "skull", "face", "eye", "nose", "jaw", "ear", "hat", "helmet", "crown", "hair"),
    "arms_and_hands": ("shoulder", "upper_arm", "arm", "elbow", "forearm", "wrist", "hand", "glove"),
    "props_and_accessories": ("broom", "staff", "wand", "sword", "axe", "shield", "lantern", "cape", "cloak", "wing", "pack", "guitar"),
    "mud_and_ground": ("mud", "puddle", "mound", "dirt", "soil", "sand", "splash", "ground"),
    "seated_legs_and_pelvis": ("pelvis", "diaper", "hip", "thigh", "shin", "foot", "leg", "knee"),
    "baby_torso_and_arms": ("torso", "belly", "chest", "upper_arm", "forearm", "arm", "hand"),
    "baby_head_and_face": ("neck", "head", "cheek", "ear", "nose", "eye", "hair", "face"),
    # Quadrupeds
    "front_legs": ("paw_fl", "hoof_fl", "foreleg", "forearm", "upper_arm", "front_leg", "shoulder"),
    "rear_legs": ("paw_rl", "hoof_rl", "hind", "rear_leg", "thigh", "shin", "hock"),
    "torso_and_tail": ("torso", "body", "belly", "ribcage", "chest", "spine", "tail", "saddle"),
    "head_and_neck": ("neck", "head", "skull", "snout", "muzzle", "jaw", "ear", "horn", "antler", "mane"),
    "wings_and_crest": ("wing", "crest", "fin", "feather", "ridge"),
    # Botanical trees
    "roots_and_trunk": ("trunk", "root", "buttress", "collar", "bark"),
    "primary_boughs_and_twigs": ("bough", "branch", "limb", "twig", "leader", "fork"),
    "foliage_leaf_sprays": ("leaf", "foliage", "canopy", "crown", "blossom", "needle"),
    # Architecture
    "foundation_and_plinth": ("foundation", "plinth", "base", "terrace", "step"),
    "walls_and_gate": ("wall", "gate", "arch", "door", "battlement", "curtain"),
    "corner_towers": ("tower", "turret", "spire", "bastion"),
    "central_keep": ("keep", "roof", "dome", "hall", "banner", "chimney"),
    # Generic props / machines / objects
    "base_support": ("base", "plinth", "pedestal", "stand", "foot", "legs", "wheel"),
    "main_body": ("body", "housing", "frame", "core", "shaft", "stem", "trunk", "barrel", "chamber"),
    "upper_details": ("top", "crown", "head", "cap", "lid", "rim", "finial", "handle", "sight", "knob"),
}


_SPAN_Z_RANGE_RE = re.compile(r"z\s*=\s*([+-]?\d*\.?\d+)\s*\.\.\s*([+-]?\d*\.?\d+)", re.I)


def _station_landmark_guidance(station: dict[str, Any], design_spec: dict[str, Any]) -> list[str]:
    """Select exact Stage-1 spatial landmarks matching this worker's zone keywords OR Z-band."""
    landmarks = design_spec.get("skeleton_landmarks") if isinstance(design_spec, dict) else None
    if not isinstance(landmarks, list) or not landmarks:
        return []
    sid = str(station.get("id") or "")
    kws = set(_STATION_LANDMARK_HINTS.get(sid, ()))
    kws.update(str(k).lower() for k in (station.get("required_keywords") or ()) if k)
    kws.update(w for w in sid.split("_") if len(w) >= 3 and w not in ("and", "the"))
    tz = station.get("target_z")
    tz_lo = bs._as_float(tz[0], -999.0) if isinstance(tz, (list, tuple)) and len(tz) >= 2 else -999.0
    tz_hi = bs._as_float(tz[1], 999.0) if isinstance(tz, (list, tuple)) and len(tz) >= 2 else 999.0

    def _fmt_lm(lm: dict[str, Any]) -> str:
        pname = str(lm.get("part") or "").strip()
        prim = str(lm.get("primitive") or "loft")
        rot_d = lm.get("rot_deg")
        mir = lm.get("mirror_y")
        span = str(lm.get("world_span") or "").strip()
        bits = [f"{pname} ({prim}"]
        if isinstance(rot_d, list) and len(rot_d) >= 3:
            bits.append(f"rot={rot_d[:3]}")
        if mir is not None:
            bits.append(f"mirror_y={str(bool(mir)).lower()}")
        line = "- " + ", ".join(bits) + ")"
        if span:
            line += f": {span}"
        return line

    kw_matches: list[str] = []
    z_matches: list[str] = []
    for lm in landmarks:
        if not isinstance(lm, dict):
            continue
        pname = str(lm.get("part") or "").strip()
        pnorm = pname.lower()
        span = str(lm.get("world_span") or "").strip()
        if kws and any(k in pnorm for k in kws):
            kw_matches.append(_fmt_lm(lm))
            continue
        zm = _SPAN_Z_RANGE_RE.search(span)
        if zm and tz_lo > -900.0 and tz_hi < 900.0:
            zlo, zhi = sorted((float(zm.group(1)), float(zm.group(2))))
            if zhi >= tz_lo - 0.08 and zlo <= tz_hi + 0.08:
                z_matches.append(_fmt_lm(lm))
    return (kw_matches + z_matches)[:6]


def _build_station_prompt(
    station: dict[str, Any],
    *,
    name: str,
    archetype: str,
    brief: str,
    design_spec: dict[str, Any],
    skin_palette: dict[str, Any],
    skill_lessons: str = "",
    repair_error: str = "",
    previous_yaml: str = "",
    tri_budget: int | None = None,
    compact: bool = False,
) -> str:
    sid = str(station.get("id") or "part")
    label = str(station.get("label") or sid.replace("_", " ").title())
    guidance_txt = str(station.get("guidance") or f"Build clean geometry for {sid}.")
    tz = station.get("target_z") or [0.0, 1.0]
    tx = station.get("target_x")
    is_veh_subj = bs._is_vehicle_subject(name, brief) or bs._is_sports_car_subject(name, brief) or archetype == "vehicle"
    is_tree_subj = bs._is_botanical_tree_subject(name, brief)
    bounds_m = design_spec.get("bounds_m") if isinstance(design_spec, dict) and isinstance(design_spec.get("bounds_m"), dict) else {}
    bx = bs._as_float(bounds_m.get("length_x"), 0.0)
    by = bs._as_float(bounds_m.get("width_y"), 0.0)
    bz = bs._as_float(bounds_m.get("height_z"), 0.0)
    bounds_tag = (
        f"Stage-1 overall bounds (X~{bx:.2f}m, Y~{by:.2f}m, Z~{bz:.2f}m)"
        if (bx > 0.05 and by > 0.05 and bz > 0.05)
        else ""
    )
    zone_band = f"Z = {tz[0]:.2f}m .. {tz[1]:.2f}m"
    if isinstance(tx, (list, tuple)) and len(tx) >= 2:
        zone_band = f"X = {tx[0]:.2f}m .. {tx[1]:.2f}m, " + zone_band
    parts = [
        f"Build sub-assembly station (focused micro-zone) **{label}** (`{sid}`) for: **{name}** ({archetype}).",
    ]
    if brief.strip():
        parts.append(f"Design brief: {brief.strip()[:300]}")
    if is_veh_subj:
        scale_rule = (
            "- ALL coordinates, sizes, and `loft` `rx`/`ry` MUST be in METERS fitting this vehicle zone (`rx`/`ry` = half-width/half-height `0.04..0.95m`, NEVER > 1.2m; horizontal X-sweeping `loft`s MUST use `rot: [0, 90, 0]`)."
        )
        prop_rule = (
            f"- Keep proportions strictly inside this micro-zone's {bounds_tag or 'Stage-1 landmark bounds (~4.4m car length, ~1.9m width, ~1.15m height for supercars)'} so all zones weld cleanly."
        )
    elif is_tree_subj:
        scale_rule = (
            "- ALL coordinates, radii, and spreads MUST be in METERS matching a real multi-meter botanical tree (trunk `r=0.11..0.34m`, boughs tapering down to `r=0.025m`)."
        )
        prop_rule = (
            f"- Keep trunk, boughs, and leaf sprays strictly inside {bounds_tag or 'the Stage-1 tree crown envelope'} with >=0.08m parent branch overlap."
        )
    elif archetype == "architecture":
        scale_rule = (
            "- ALL coordinates and dimensions MUST be in METERS fitting the structure's architectural tier, grounded cleanly on plinth/slab."
        )
        prop_rule = (
            f"- Keep walls, towers, arches, and roofs strictly inside {bounds_tag or 'the Stage-1 architectural footprint'} with >=0.05m seam overlap."
        )
    elif archetype in ("biped", "quadruped"):
        scale_rule = (
            "- ALL coordinates, sizes, and `loft` `rx`/`ry` MUST be in METERS (0.02..0.35m for limbs/head/ears/hat), NEVER centimeters like 6.0 or 25.0."
        )
        prop_rule = (
            f"- Follow realistic proportions matching {bounds_tag or 'the subject scale (standing adult torso ~0.26x0.36m; quadruped/baby proportionally scaled)'} with >=0.03m joint overlap."
        )
    else:
        scale_rule = (
            "- ALL coordinates, sizes, and `loft` `rx`/`ry` MUST be in METERS matching real-world object scale (NEVER centimeters like 6.0 or 25.0)."
        )
        prop_rule = (
            f"- Keep all parts inside {bounds_tag or 'the Stage-1 silhouette envelope'} and anchored with >=0.02m parent overlap so micro-zones club cleanly."
        )
    parts += [
        f"Target spatial zone: {zone_band} (+X forward, +Y left, +Z up).",
        "",
        "Station requirements:",
        f"- {guidance_txt}",
        prop_rule,
        scale_rule,
        "- Output ONLY 2 to 5 rich, well-joined parts belonging strictly to THIS micro-zone.",
        "- Keep all `loft` `stations` ([{\"z\":0.0,\"rx\":...,\"ry\":...}]) and `lathe` `profile` ([[r, z], ...] 2-number pairs, e.g. [[0.08, 0.0], [0.28, 0.01]]) in LOCAL coordinates starting at `z=0.0`.",
        "- On `lathe` profiles, NEVER repeat identical consecutive `[r, z]` points, and keep `r >= 0.005`.",
        "- Keep paired left/right parts on `+Y` with `mirror_y: true`; keep central midline parts strictly at `at[1] = 0.0`.",
        "- Use rich PBR materials matching the brief (`max(rgb) >= 0.24` on dark cloth/hat so silhouettes stay crisp).",
    ]
    if tri_budget and int(tri_budget) >= 4000 and archetype != "architecture":
        if bs._is_sports_car_subject(name, brief) or bs._is_vehicle_subject(name, brief):
            parts.append(
                f"- HIGH-DETAIL ~{int(tri_budget)} TRIS TARGET (SMOOTH 8K, NO FACETED POLYGONS): Use 32-segment `lathe` wheels and aerodynamic `loft` panels (`segments: 28-32, subdiv_levels: 1-2, smooth_passes: 2`), `beveled_box` with `segments: 5, bevel >= 0.025`, and OMIT low `crease_deg` so body curves reflect highlights cleanly."
            )
        elif not _HARD_SURFACE_SUBJ_RE.search(f"{name} {brief}"):
            parts.append(
                f"- HIGH-DETAIL ~{int(tri_budget)} TRIS TARGET (NO CUBES OR BOXES): NEVER use `beveled_box` or `box` on organic anatomy (head, torso, limbs, hands, feet) or mud/terrain! "
                "Use contoured multi-station `loft` (5-7 stations, `segments: 28-32`), `sdf_blend` (`resolution: 36-42`), `sphere`/`capsule`/`lathe` (`segments: 28-32`), and `subdiv_levels: 1-2, smooth_passes: 2-3` on focal shapes (OMIT `crease_deg`!)."
            )
    zone_lms = _station_landmark_guidance(station, design_spec)
    if zone_lms:
        parts += [
            "",
            "Stage-1 spatial anchor bounds for THIS micro-zone (stay strictly inside these X/Y/Z spans!):",
            *zone_lms,
        ]
    parts += [
        "",
        "Suggested palette from visual plan:",
        json.dumps(skin_palette, separators=(",", ":") if compact else None)[: (500 if compact else 900)],
        "",
        "Compact `agentrig-kit` Blueprint schema:",
        rewrite.kit_schema_context(),
    ]
    if skill_lessons.strip() and not compact:
        parts += ["", "Key craft lessons:", skill_lessons.strip()[:500]]
    if repair_error.strip():
        parts += [
            "",
            "Previous draft of THIS station failed isolated critic/audit with this exact error — fix it now:",
            repair_error.strip()[:900],
        ]
        if previous_yaml.strip():
            parts += ["Previous station JSON/YAML:", previous_yaml.strip()[:1600]]
    parts += [
        "",
        "Output ONLY a valid raw JSON object {\"materials\": {...}, \"parts\": [...]} (no markdown fences).",
    ]
    return "\n".join(parts)


def _bp_part_world_boxes(bp: dict[str, Any]) -> list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]]:
    scale_g = bs._as_float((bp.get("asset") or {}).get("scale"), 1.0) or 1.0
    out: list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]] = []
    for p in bp.get("parts") or []:
        if isinstance(p, dict):
            out.append((p, bs.part_world_boxes(p, scale_g)))
    return out


def _shift_part_by(p: dict[str, Any], *, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, scale_g: float = 1.0) -> None:
    at_v = p.get("at")
    if not isinstance(at_v, list) or len(at_v) < 3:
        at_v = [0.0, 0.0, 0.0]
    p["at"] = [
        round(bs._as_float(at_v[0], 0.0) + dx / scale_g, 5),
        round(bs._as_float(at_v[1], 0.0) + dy / scale_g, 5),
        round(bs._as_float(at_v[2], 0.0) + dz / scale_g, 5),
    ]


_STATION_FOREIGN_PART_TOKENS: dict[str, set[str]] = {
    "legs_and_feet": {
        "hat", "hatband", "brim", "crown", "helmet", "visor", "head", "face", "neck",
        "eye", "eyes", "eyeball", "nose", "mouth", "ear", "ears", "hair",
        "upper_arm", "forearm", "wrist", "hand", "hands", "glove", "shoulder",
        "torso", "chest", "bodice", "broom", "staff", "wand", "sword", "shield",
    },
    "torso_and_skirt": {
        "hat", "hatband", "brim", "crown", "helmet", "visor", "head", "face", "neck",
        "eye", "eyes", "eyeball", "nose", "mouth", "ear", "ears", "hair",
        "upper_arm", "forearm", "wrist", "hand", "hands", "glove",
        "thigh", "shin", "calf", "foot", "feet", "boot", "boots",
        "broom", "staff", "wand", "sword", "shield",
    },
    "head_and_headwear": {
        "foot", "feet", "boot", "boots", "shin", "calf", "thigh", "femur", "pelvis", "hips",
        "torso", "chest", "bodice", "skirt", "robe", "cloak",
        "upper_arm", "forearm", "wrist", "hand", "hands", "glove",
        "broom", "staff", "wand", "sword", "shield",
    },
    "arms_and_hands": {
        "hat", "hat_band", "hatband", "brim", "hat_brim", "hat_cone", "crown", "helmet", "visor",
        "head", "face", "neck", "eye", "eyes", "eyeball", "nose", "mouth", "ear", "ears", "hair",
        "torso", "chest", "pelvis", "bodice", "skirt", "robe", "cloak", "cape", "waist", "belt", "buckle",
        "thigh", "shin", "calf", "foot", "feet", "boot", "boots",
        "broom", "staff", "wand", "sword", "shield",
    },
    "props_and_accessories": {
        "head", "face", "neck", "eye", "eyes", "eyeball", "nose", "mouth", "ear", "ears",
        "torso", "pelvis", "chest", "bodice", "thigh", "shin", "calf", "foot", "feet", "boot", "boots",
        "upper_arm", "forearm", "wrist", "hand", "hands", "hat", "brim", "hat_brim", "hat_cone",
    },
    "front_legs": {"head", "neck", "muzzle", "snout", "jaw", "ear", "ears", "eye", "eyes", "tail", "torso", "belly", "wing", "wings", "rear_leg", "hind"},
    "rear_legs": {"head", "neck", "muzzle", "snout", "jaw", "ear", "ears", "eye", "eyes", "torso", "chest", "wing", "wings", "front_leg", "foreleg"},
    "torso_and_tail": {"head", "neck", "muzzle", "snout", "jaw", "ear", "ears", "eye", "eyes", "paw", "paws", "hoof", "shin", "thigh", "forearm"},
    "head_and_neck": {"paw", "paws", "hoof", "shin", "thigh", "tail", "torso", "belly", "wing", "wings"},
    "roots_and_trunk": {"leaf", "leaves", "foliage", "canopy", "crown", "needle", "blossom", "petal", "flower", "bough", "head", "torso", "wheel"},
    "primary_boughs_and_twigs": {"leaf", "leaves", "foliage", "canopy", "crown", "needle", "blossom", "petal", "flower", "root", "roots", "buttress", "head", "torso", "wheel"},
    "foliage_leaf_sprays": {"trunk", "root", "roots", "buttress", "bough", "head", "torso", "wheel"},
    "hull_and_keel": {"wheel", "tire", "torso", "head"},
    "cockpit_and_superstructure": {"keel", "wheel", "tire", "thruster"},
    "wings_and_thrusters": {"keel", "cockpit", "bridge", "wheel", "tire"},
    "foundation_and_plinth": {"spire", "battlement", "tower", "banner"},
    "walls_and_gate": {"foundation", "plinth", "spire"},
    "corner_towers": {"foundation", "plinth", "gate"},
    "central_keep": {"foundation", "plinth", "gate"},
    "wheels_and_brakes": {"roof", "canopy", "windshield", "hood", "splitter", "spoiler", "diffuser", "undertray", "body_shell", "door"},
    "undertray_and_nose": {"wheel", "tire", "brake", "roof", "canopy", "windshield", "spoiler", "wing", "taillight", "exhaust"},
    "main_body_and_hood": {"wheel", "tire", "brake", "spoiler", "wing", "diffuser", "taillight", "exhaust", "windshield"},
    "fenders_and_doors": {"wheel", "tire", "brake", "roof", "canopy", "windshield", "splitter", "spoiler", "diffuser", "headlight", "taillight"},
    "cabin_and_glass": {"wheel", "tire", "brake", "splitter", "diffuser", "undertray", "fender", "exhaust"},
    "aero_trim_and_lights": {"wheel", "tire", "brake", "cabin", "canopy", "roof_canopy", "windshield", "undertray", "hood", "body_shell", "fender", "door"},
}


def _filter_station_foreign_parts(
    station: dict[str, Any],
    bp: dict[str, Any],
    *,
    archetype: str,
) -> list[str]:
    """Drop stray sibling-station parts hallucinated into an assembly station before validation/repair."""
    sid = str(station.get("id") or "")
    foreign_set = _STATION_FOREIGN_PART_TOKENS.get(sid)
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if not foreign_set or not parts:
        return []
    req_kw = tuple(str(k).lower() for k in (station.get("required_keywords") or ()))
    kept: list[dict[str, Any]] = []
    dropped: list[str] = []
    for p in parts:
        nm = str(p.get("name") or "")
        nml = nm.lower()
        is_req = bool(req_kw) and any(k in nml for k in req_kw)
        toks = set(re.findall(r"[a-z]+", re.sub(r"[^a-z0-9]+", " ", nml)))
        base_nm = re.sub(r"_(?:[lr]|fl|fr|rl|rr|left|right|\d+)$", "", nml)
        if not is_req and (bool(toks & foreign_set) or base_nm in foreign_set):
            dropped.append(nm)
            continue
        kept.append(p)
    if dropped and kept:
        bp["parts"] = kept
    elif dropped and not kept:
        return []
    return dropped

def _repair_station_ant_mistakes(
    station: dict[str, Any],
    bp: dict[str, Any],
    *,
    name: str,
    archetype: str,
    brief: str = "",
    auto_fix_rx_ry: bool = False,
) -> None:
    """Deterministically fix common small-model mistakes inside a single station before critic check."""
    _filter_station_foreign_parts(station, bp, archetype=archetype)
    sid = str(station.get("id") or "")
    scale_g = bs._as_float((bp.get("asset") or {}).get("scale"), 1.0) or 1.0
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if not parts:
        return

    # 0. Deduplicate colliding part names emitted inside one station by small models
    seen_names: dict[str, int] = {}
    for p in parts:
        nm = str(p.get("name") or "part")
        low = nm.lower()
        cnt = seen_names.get(low, 0)
        if cnt > 0:
            p["name"] = f"{nm}_{cnt + 1}"
        seen_names[low] = cnt + 1

    # 1. Upside-down hat/spire cones (`r_top > r_bottom`) -> flip radii upright
    for p in parts:
        nm = str(p.get("name") or "")
        if p.get("primitive") == "cone" and re.search(r"(?:hat|spire|steeple|roof_cone|wizard|witch)", nm, re.I):
            rb = bs._as_float(p.get("r_bottom"), 0.12)
            rt = bs._as_float(p.get("r_top"), 0.01)
            if rt > rb + 0.01:
                p["r_bottom"], p["r_top"] = round(rt, 5), round(max(0.005, rb), 5)

    # 2. Biped legs_and_feet: missing mirror_y, Y=0 collapse, inverted thigh/shin, vertical gaps
    if sid == "legs_and_feet" and archetype == "biped":
        names_low = {str(p.get("name") or "").lower() for p in parts}
        for p in parts:
            nm = str(p.get("name") or "")
            if re.search(r"(?:foot|boot|shin|thigh|leg|calf)", nm, re.I):
                nml = nm.lower(); has_r = (nml.endswith("_l") and (nml[:-2] + "_r") in names_low) or ("_left" in nml and nml.replace("_left", "_right") in names_low)
                if not p.get("mirror_y") and not has_r:
                    p["mirror_y"] = True
                if p.get("mirror_y"):
                    at_v = p.get("at") or [0.0, 0.0, 0.0]
                    if abs(bs._as_float(at_v[1], 0.0)) < 0.08:
                        p["at"] = [bs._as_float(at_v[0], 0.0), 0.12, bs._as_float(at_v[2], 0.0)]

        feet = [p for p in parts if re.search(r"(?:foot|boot)", str(p.get("name") or ""), re.I)]
        shins = [p for p in parts if re.search(r"(?:shin|calf|tibia|lower_?leg)", str(p.get("name") or ""), re.I)]
        thighs = [p for p in parts if re.search(r"(?:thigh|femur|upper_?leg)", str(p.get("name") or ""), re.I)]

        foot_top = 0.07
        if feet:
            f = feet[0]
            fb = bs.part_world_boxes(f, scale_g)
            if fb:
                _shift_part_by(f, dz=-fb[0][0][2], scale_g=scale_g)
                fb2 = bs.part_world_boxes(f, scale_g)
                if fb2:
                    foot_top = fb2[0][1][2]

        shin_top = foot_top + 0.34
        if shins:
            s = shins[0]
            sb = bs.part_world_boxes(s, scale_g)
            if sb:
                # Place shin bottom overlapping foot top by 3cm
                target_s_lo = max(0.04, foot_top - 0.03)
                _shift_part_by(s, dz=target_s_lo - sb[0][0][2], scale_g=scale_g)
                sb2 = bs.part_world_boxes(s, scale_g)
                if sb2:
                    shin_top = sb2[0][1][2]

        if thighs:
            t = thighs[0]
            tb = bs.part_world_boxes(t, scale_g)
            if tb:
                # Guarantee thigh strictly ABOVE shin with 3.5cm overlap
                target_t_lo = shin_top - 0.035
                _shift_part_by(t, dz=target_t_lo - tb[0][0][2], scale_g=scale_g)

    # 3. Biped arms_and_hands: missing mirror_y, Y=0 collapse, shoulder-centered overhead capsules, detached chain
    if sid == "arms_and_hands" and archetype == "biped":
        names_low = {str(p.get("name") or "").lower() for p in parts}
        for p in parts:
            nm = str(p.get("name") or "")
            if re.search(r"(?:arm|hand|sleeve|glove|wrist|shoulder)", nm, re.I):
                nml = nm.lower(); has_r = (nml.endswith("_l") and (nml[:-2] + "_r") in names_low) or ("_left" in nml and nml.replace("_left", "_right") in names_low)
                if not p.get("mirror_y") and not has_r:
                    p["mirror_y"] = True
                if p.get("mirror_y"):
                    at_v = p.get("at") or [0.0, 0.0, 0.0]
                    default_y = 0.14 if re.search(r"(?:hand|wrist|glove)", nm, re.I) else 0.20
                    if abs(bs._as_float(at_v[1], 0.0)) < 0.08:
                        p["at"] = [bs._as_float(at_v[0], 0.0), default_y, bs._as_float(at_v[2], 0.0)]

        uppers = [p for p in parts if re.search(r"(?:upper_?arm|bicep|shoulder)", str(p.get("name") or ""), re.I)]
        forearms = [p for p in parts if re.search(r"(?:forearm|lower_?arm|sleeve)", str(p.get("name") or ""), re.I)]
        hands = [p for p in parts if re.search(r"(?:hand|wrist|glove)", str(p.get("name") or ""), re.I)]

        upper_lo = 1.14
        upper_cy = 0.20
        upper_hi_x = 0.08
        if uppers:
            u = uppers[0]
            ub = bs.part_world_boxes(u, scale_g)
            if ub and ub[0][1][2] > 1.44:
                _shift_part_by(u, dz=1.40 - ub[0][1][2], scale_g=scale_g)
            ub2 = bs.part_world_boxes(u, scale_g)
            if ub2:
                upper_lo = ub2[0][0][2]
                upper_cy = 0.5 * (ub2[0][0][1] + ub2[0][1][1])
                upper_hi_x = ub2[0][1][0]

        forearm_lo = upper_lo - 0.18
        forearm_hi_x = upper_hi_x + 0.14
        forearm_cy = upper_cy - 0.02
        if forearms:
            fa = forearms[0]
            fb = bs.part_world_boxes(fa, scale_g)
            if fb:
                # Pull overhead or detached forearm onto lower end of upper_arm
                gap, gvec = bs._aabb_gap(fb[0][0], fb[0][1], [upper_hi_x - 0.08, upper_cy - 0.05, upper_lo - 0.02], [upper_hi_x + 0.02, upper_cy + 0.05, upper_lo + 0.08])
                upper_hi_z = bs.part_world_boxes(uppers[0], scale_g)[0][1][2] if uppers else 1.40
                if fb[0][1][2] > upper_hi_z + 0.04 or gap > 0.02:
                    _shift_part_by(fa, dz=(upper_lo + 0.03) - fb[0][1][2], scale_g=scale_g)
                    fb2 = bs.part_world_boxes(fa, scale_g)
                    if fb2:
                        gap2, vec2 = bs._aabb_gap(fb2[0][0], fb2[0][1], bs.part_world_boxes(uppers[0], scale_g)[0][0], bs.part_world_boxes(uppers[0], scale_g)[0][1]) if uppers else (0.0, [0, 0, 0])
                        if uppers and gap2 > 0.015:
                            _shift_part_by(fa, dx=vec2[0], dy=vec2[1], dz=vec2[2], scale_g=scale_g)
                fb3 = bs.part_world_boxes(fa, scale_g)
                if fb3:
                    forearm_lo = fb3[0][0][2]
                    forearm_hi_x = fb3[0][1][0]
                    forearm_cy = 0.5 * (fb3[0][0][1] + fb3[0][1][1])

        if hands:
            hd = hands[0]
            hb = bs.part_world_boxes(hd, scale_g)
            if hb:
                anchor_p = forearms[0] if forearms else (uppers[0] if uppers else None)
                if anchor_p is not None:
                    ab = bs.part_world_boxes(anchor_p, scale_g)
                    if ab:
                        gap, vec = bs._aabb_gap(hb[0][0], hb[0][1], ab[0][0], ab[0][1])
                        if hb[0][1][2] > 1.44 or gap > 0.015:
                            if hb[0][1][2] > 1.44:
                                _shift_part_by(hd, dz=(forearm_lo + 0.02) - hb[0][1][2], scale_g=scale_g)
                                hb = bs.part_world_boxes(hd, scale_g)
                                gap, vec = bs._aabb_gap(hb[0][0], hb[0][1], ab[0][0], ab[0][1])
                            if gap > 0.01:
                                pad_z = -0.015 if vec[2] < 0 else (0.015 if vec[2] > 0 else 0.0)
                                pad_x = -0.015 if vec[0] < 0 else (0.015 if vec[0] > 0 else 0.0)
                                _shift_part_by(hd, dx=vec[0] + pad_x, dy=vec[1], dz=vec[2] + pad_z, scale_g=scale_g)

    # 4. Biped head_and_headwear: cardboard extrude_poly neck, floating hat/head, buried/floating eyes
    if sid in ("head_and_headwear", "baby_head_and_face") and archetype == "biped":
        necks = [p for p in parts if re.search(r"(?:^|_)neck(?:_|$)", str(p.get("name") or ""), re.I)]
        heads = [p for p in parts if re.search(r"(?:^|_)head(?:_|$)", str(p.get("name") or ""), re.I)]
        brims = [p for p in parts if re.search(r"(?:brim|hat_base)", str(p.get("name") or ""), re.I)]
        cones = [p for p in parts if re.search(r"(?:hat_cone|hat_point|hat_crown|hat_top)", str(p.get("name") or ""), re.I)]
        eyes = [p for p in parts if re.search(r"(?:^|_)(?:eye|eyes|eyeball|pupil|iris|nose)(?:_|$)", str(p.get("name") or ""), re.I)]

        mats_dict = bp.setdefault("materials", {})
        for hw in brims + cones + [p for p in parts if re.search(r"(?:hat|helmet|visor|crown|hair|cap|hood)", str(p.get("name") or ""), re.I)]:
            m_id = str(hw.get("material") or "")
            m_spec = mats_dict.get(m_id) if isinstance(mats_dict, dict) else None
            if isinstance(m_spec, dict) and str(m_spec.get("preset") or "") == "skin_warm":
                non_skin = next((k for k, v in mats_dict.items() if isinstance(v, dict) and v.get("preset") not in ("skin_warm", "ceramic_gloss")), None)
                if non_skin:
                    hw["material"] = non_skin
                else:
                    mats_dict["hat_cloth"] = {"preset": "woven_cloth", "tint": [0.24, 0.20, 0.30], "roughness": 0.88}
                    hw["material"] = "hat_cloth"

        for nk in necks:
            if nk.get("primitive") == "extrude_poly" or (nk.get("primitive") == "capsule" and bs._as_float(nk.get("r"), 0.04) > 0.052):
                nb = bs.part_world_boxes(nk, scale_g)
                cz = 0.5 * (nb[0][0][2] + nb[0][1][2]) if nb else 1.48
                nk.pop("points", None)
                nk.pop("depth", None)
                nk["primitive"] = "capsule"
                nk["r"] = 0.042
                nk["len"] = 0.10
                nk["axis"] = "z"
                nk["rot"] = [0.0, 0.0, 0.0]
                nk["at"] = [0.0, 0.0, round(cz, 5)]

        neck_top = 1.53
        if necks:
            nb = bs.part_world_boxes(necks[0], scale_g)
            if nb:
                neck_top = nb[0][1][2]

        head_box = None
        if heads:
            hd = heads[0]
            if hd.get("primitive") == "capsule" and bs._as_float(hd.get("r"), 0.06) < 0.075:
                hd["r"] = 0.095
                hd["len"] = min(0.14, max(0.06, bs._as_float(hd.get("len"), 0.12)))
                hd["axis"] = "z"
            hb = bs.part_world_boxes(hd, scale_g)
            if hb:
                if necks and (hb[0][0][2] > neck_top - 0.015 or hb[0][0][2] < neck_top - 0.06):
                    _shift_part_by(hd, dz=(neck_top - 0.025) - hb[0][0][2], scale_g=scale_g)
                head_box = bs.part_world_boxes(hd, scale_g)[0]

        brim_top = head_box[1][2] if head_box else 1.72
        if brims:
            br = brims[0]
            if re.search(r"(?:witch|wizard|mage|sorcer|cowboy|sunhat|brim)", f"{name} {br.get('name', '')}", re.I):
                bb0 = bs.part_world_boxes(br, scale_g)
                bx_span = (bb0[0][1][0] - bb0[0][0][0]) if bb0 else 0.0
                by_span = (bb0[0][1][1] - bb0[0][0][1]) if bb0 else 0.0
                bz_span = (bb0[0][1][2] - bb0[0][0][2]) if bb0 else 0.0
                if br.get("primitive") == "capsule" or min(bx_span, by_span) < 0.42 or bz_span > max(bx_span, by_span, 0.08):
                    for k_drop in ("r", "len", "axis", "rings", "size", "bevel", "r_bottom", "r_top", "h", "stations", "points", "depth"):
                        br.pop(k_drop, None)
                    br["primitive"] = "lathe"
                    br["rot"] = [0.0, 0.0, 0.0]
                    br["profile"] = [[0.085, 0.0], [0.28, 0.012], [0.085, 0.026]]
                    br["segments"] = 24
                elif br.get("primitive") == "lathe" and isinstance(br.get("profile"), list):
                    prof = br["profile"]
                    max_r = max((bs._as_float(pt[0], 0.0) for pt in prof if isinstance(pt, (list, tuple)) and len(pt) >= 2), default=0.0)
                    if 0.01 < max_r < 0.24:
                        sc_r = 0.28 / max_r
                        br["profile"] = [[round(bs._as_float(pt[0], 0.0) * sc_r, 5), pt[1]] for pt in prof if isinstance(pt, (list, tuple)) and len(pt) >= 2]
                elif isinstance(br.get("size"), list) and len(br["size"]) >= 2:
                    sx_b = bs._as_float(br["size"][0], 0.0)
                    sy_b = bs._as_float(br["size"][1], 0.0)
                    if 0.05 < max(sx_b, sy_b) < 0.42:
                        br["size"] = [round(max(0.48, sx_b), 5), round(max(0.48, sy_b), 5), br["size"][2]]
            bb = bs.part_world_boxes(br, scale_g)
            if bb and head_box:
                if bb[0][0][2] > head_box[1][2] - 0.01 or bb[0][1][2] < head_box[0][2]:
                    _shift_part_by(br, dz=(head_box[1][2] - 0.03) - bb[0][0][2], scale_g=scale_g)
            bb2 = bs.part_world_boxes(br, scale_g)
            if bb2:
                brim_top = bb2[0][1][2]

        if cones:
            cn = cones[0]
            if re.search(r"(?:witch|wizard|mage|sorcer)", f"{name} {cn.get('name', '')}", re.I):
                if cn.get("primitive") == "cone":
                    cn["r_bottom"] = round(max(0.125, bs._as_float(cn.get("r_bottom"), 0.13)), 5)
                    cn["h"] = round(max(0.36, bs._as_float(cn.get("h"), 0.38)), 5)
            cb = bs.part_world_boxes(cn, scale_g)
            if cb:
                target_base = brim_top - 0.02
                if abs(cb[0][0][2] - target_base) > 0.015:
                    _shift_part_by(cn, dz=target_base - cb[0][0][2], scale_g=scale_g)

        if head_box and eyes:
            hx_hi = head_box[1][0]
            hz_lo, hz_hi = head_box[0][2], head_box[1][2]
            eye_z = hz_lo + 0.58 * (hz_hi - hz_lo)
            for ep in eyes:
                eb = bs.part_world_boxes(ep, scale_g)
                if not eb:
                    continue
                ecx = 0.5 * (eb[0][0][0] + eb[0][1][0])
                ecz = 0.5 * (eb[0][0][2] + eb[0][1][2])
                if ecx < hx_hi - 0.025 or ecx <= 0.02 or ecz < hz_lo - 0.02 or ecz > hz_hi + 0.02:
                    is_nose = "nose" in str(ep.get("name") or "").lower()
                    cur_at = ep.get("at") or [0.0, 0.0, 0.0]
                    ey = 0.0 if is_nose else max(0.032, min(0.055, abs(bs._as_float(cur_at[1], 0.038))))
                    ep["at"] = [round(hx_hi - 0.004, 5), round(ey, 5), round(eye_z - (0.02 if is_nose else 0.0), 5)]
                    if not is_nose:
                        ep["mirror_y"] = True

    # 5. Biped torso_and_skirt: force midline at[1]=0 and snap slightly floating belt/pelvis/skirt onto torso
    if sid == "torso_and_skirt" and archetype == "biped":
        for p in parts:
            if not p.get("mirror_y"):
                at_v = p.get("at") or [0.0, 0.0, 0.0]
                if abs(bs._as_float(at_v[1], 0.0)) > 1e-4:
                    p["at"] = [bs._as_float(at_v[0], 0.0), 0.0, bs._as_float(at_v[2], 0.0)]
        torsos = [p for p in parts if re.search(r"(?:torso|bodice|chest|spine)", str(p.get("name") or ""), re.I)]
        if torsos:
            tb = bs.part_world_boxes(torsos[0], scale_g)
            if tb:
                t_lo, t_hi = tb[0]
                for p in parts:
                    if p is torsos[0]:
                        continue
                    pb = bs.part_world_boxes(p, scale_g)
                    if not pb:
                        continue
                    gap, vec = bs._aabb_gap(pb[0][0], pb[0][1], t_lo, t_hi)
                    if 0.005 < gap <= 0.25:
                        pad_z = 0.03 if vec[2] > 0 else (-0.03 if vec[2] < 0 else 0.0)
                        _shift_part_by(p, dx=vec[0], dy=vec[1], dz=vec[2] + pad_z, scale_g=scale_g)

    # 6. Props: fix sideways/collapsed shaft capsules, fat/stubby broom bindings, and collapsed bristles
    if sid == "props_and_accessories":
        shafts = []
        others = []
        is_broom_asset = bool(re.search(r"broom", f"{name} " + " ".join(str(p.get("name") or "") for p in parts), re.I))
        for p in parts:
            nm = str(p.get("name") or "")
            if re.search(r"(?:handle|broomstick|shaft|staff|wand|pole|spear|lance|halberd)", nm, re.I):
                if p.get("primitive") == "capsule":
                    ax = str(p.get("axis") or "z").lower()
                    rot_v = [bs._as_float(v, 0.0) for v in (p.get("rot") or [0.0, 0.0, 0.0])[:3]]
                    if ax == "y" and abs(rot_v[1]) >= 45.0:
                        p["axis"] = "z"
                    min_len = 0.50 if "wand" in nm.lower() else 1.25
                    if bs._as_float(p.get("len"), 0.18) < min_len:
                        p["len"] = 0.55 if "wand" in nm.lower() else 1.32
                    cur_r = bs._as_float(p.get("r"), 0.025)
                    if cur_r > 0.045 or cur_r < 0.012:
                        p["r"] = 0.022
                    if is_broom_asset and p.get("axis", "z") == "z" and abs(rot_v[0]) < 10.0 and abs(rot_v[1]) < 10.0:
                        p["rot"] = [0.0, 90.0, 0.0]
                if not p.get("mirror_y"):
                    at_v = p.get("at") or [0.0, 0.0, 0.0]
                    p["at"] = [bs._as_float(at_v[0], 0.0), 0.0, bs._as_float(at_v[2], 0.92)]
                shafts.append(p)
            else:
                if re.search(r"(?:binding|collar|ferrule|band)", nm, re.I) and p.get("primitive") == "capsule":
                    if bs._as_float(p.get("len"), 0.18) > 0.10:
                        p["len"] = 0.055
                    if bs._as_float(p.get("r"), 0.06) > 0.052:
                        p["r"] = 0.036
                elif re.search(r"(?:bristle|straw|broom_head|brush)", nm, re.I):
                    if p.get("primitive") == "loft" and isinstance(p.get("stations"), list):
                        max_rx = max((max(bs._as_float(st.get("rx"), 0.0), bs._as_float(st.get("ry"), 0.0)) for st in p["stations"] if isinstance(st, dict)), default=0.0)
                        if max_rx <= 0.075:
                            p["stations"] = [
                                {"z": 0.0, "rx": 0.038, "ry": 0.038, "ox": 0.0, "oy": 0.0, "squareness": 2.0},
                                {"z": 0.10, "rx": 0.075, "ry": 0.075, "ox": 0.0, "oy": 0.0, "squareness": 2.0},
                                {"z": 0.22, "rx": 0.115, "ry": 0.115, "ox": 0.0, "oy": 0.0, "squareness": 2.0},
                                {"z": 0.34, "rx": 0.13, "ry": 0.13, "ox": 0.0, "oy": 0.0, "squareness": 2.0},
                                {"z": 0.42, "rx": 0.105, "ry": 0.105, "ox": 0.0, "oy": 0.0, "squareness": 2.0},
                            ]
                            if is_broom_asset:
                                p["rot"] = [0.0, -90.0, 0.0]
                    elif p.get("primitive") == "capsule" and bs._as_float(p.get("r"), 0.06) <= 0.075:
                        for k_drop in ("r", "len", "axis", "rings"):
                            p.pop(k_drop, None)
                        p["primitive"] = "cone"
                        p["r_bottom"] = 0.04
                        p["r_top"] = 0.125
                        p["h"] = 0.40
                        if is_broom_asset:
                            p["rot"] = [0.0, -90.0, 0.0]
                others.append(p)
        if shafts and others:
            sb = bs.part_world_boxes(shafts[0], scale_g)
            if sb:
                s_lo, s_hi = sb[0]
                s_cz = 0.5 * (s_lo[2] + s_hi[2])
                for op in others:
                    onm = str(op.get("name") or "").lower()
                    ob = bs.part_world_boxes(op, scale_g)
                    if not ob:
                        continue
                    if is_broom_asset and re.search(r"(?:bristle|straw|broom_head|brush)", onm):
                        _shift_part_by(op, dx=(s_lo[0] + 0.03) - ob[0][1][0], dy=-0.5 * (ob[0][0][1] + ob[0][1][1]), dz=s_cz - 0.5 * (ob[0][0][2] + ob[0][1][2]), scale_g=scale_g)
                    elif is_broom_asset and re.search(r"(?:binding|collar|ferrule|band)", onm):
                        _shift_part_by(op, dx=s_lo[0] - 0.5 * (ob[0][0][0] + ob[0][1][0]), dy=-0.5 * (ob[0][0][1] + ob[0][1][1]), dz=s_cz - 0.5 * (ob[0][0][2] + ob[0][1][2]), scale_g=scale_g)
                    else:
                        gap, vec = bs._aabb_gap(ob[0][0], ob[0][1], s_lo, s_hi)
                        if gap > 0.01:
                            pad_x = 0.03 if vec[0] > 0 else (-0.03 if vec[0] < 0 else 0.0)
                            _shift_part_by(op, dx=vec[0] + pad_x, dy=vec[1], dz=vec[2], scale_g=scale_g)

    # 7. Quadruped stations: legs symmetry/stacking, horizontal fore-aft torso, head/tail alignment
    if sid in ("front_legs", "rear_legs") and archetype == "quadruped":
        names_low = {str(p.get("name") or "").lower() for p in parts}
        is_front = sid == "front_legs"
        for p in parts:
            nm = str(p.get("name") or "")
            nml = nm.lower()
            if p.get("primitive") == "capsule" and re.search(r"(?:shin|forearm|calf|cannon|thigh|upper|leg)", nml):
                rv = [bs._as_float(v, 0.0) for v in (p.get("rot") or [0.0, 0.0, 0.0])[:3]]
                if abs(rv[0]) >= 45.0 or abs(rv[1]) >= 45.0:
                    p["rot"] = [0.0, 0.0, 0.0]
                if bs._as_float(p.get("len"), 0.20) < 0.14:
                    p["len"] = 0.22
            has_r = (nml.endswith("_fl") and (nml[:-3] + "_fr") in names_low) or (nml.endswith("_rl") and (nml[:-3] + "_rr") in names_low) or (nml.endswith("_l") and (nml[:-2] + "_r") in names_low)
            if not p.get("mirror_y") and not has_r:
                p["mirror_y"] = True
            at_v = p.get("at") or [0.0, 0.0, 0.0]
            ax = bs._as_float(at_v[0], 0.25 if is_front else -0.25)
            ay = bs._as_float(at_v[1], 0.11)
            az = bs._as_float(at_v[2], 0.0)
            if is_front and ax <= 0.04:
                ax = 0.26
            elif not is_front and ax >= -0.04:
                ax = -0.26
            if p.get("mirror_y") and abs(ay) < 0.07:
                ay = 0.11
            p["at"] = [ax, ay, az]
        paws = [p for p in parts if re.search(r"(?:paw|hoof|foot)", str(p.get("name") or ""), re.I)]
        lows = [p for p in parts if re.search(r"(?:shin|forearm|calf|cannon|lower)", str(p.get("name") or ""), re.I)]
        highs = [p for p in parts if re.search(r"(?:thigh|upper|shoulder|femur|hip)", str(p.get("name") or ""), re.I)]
        top_z = 0.06
        if paws:
            pb = bs.part_world_boxes(paws[0], scale_g)
            if pb:
                _shift_part_by(paws[0], dz=-pb[0][0][2], scale_g=scale_g)
                top_z = bs.part_world_boxes(paws[0], scale_g)[0][1][2]
        if lows:
            lb = bs.part_world_boxes(lows[0], scale_g)
            if lb:
                _shift_part_by(lows[0], dz=(top_z - 0.025) - lb[0][0][2], scale_g=scale_g)
                top_z = bs.part_world_boxes(lows[0], scale_g)[0][1][2]
        if highs:
            hb = bs.part_world_boxes(highs[0], scale_g)
            if hb:
                _shift_part_by(highs[0], dz=(top_z - 0.03) - hb[0][0][2], scale_g=scale_g)

    if sid == "torso_and_tail" and archetype == "quadruped":
        for p in parts:
            nm = str(p.get("name") or "")
            if not p.get("mirror_y"):
                at_v = p.get("at") or [0.0, 0.0, 0.0]
                p["at"] = [bs._as_float(at_v[0], 0.0), 0.0, bs._as_float(at_v[2], 0.45)]
            if re.search(r"(?:torso|body|belly|spine)", nm, re.I) and p.get("primitive") == "loft":
                tb = bs.part_world_boxes(p, scale_g)
                if tb:
                    sx = tb[0][1][0] - tb[0][0][0]
                    sz = tb[0][1][2] - tb[0][0][2]
                    if sz > 1.35 * max(sx, 0.10):
                        p["rot"] = [0.0, 90.0, 0.0]
                        tb2 = bs.part_world_boxes(p, scale_g)
                        if tb2:
                            cx = 0.5 * (tb2[0][0][0] + tb2[0][1][0])
                            if abs(cx) > 0.05:
                                _shift_part_by(p, dx=-cx, scale_g=scale_g)

    # 8. Wheeled vehicles: convert boxy wheels to round upright lathe, enforce mirror_y, track width, & front/rear separation
    if sid in ("wheels_and_axles", "wheels_and_brakes"):
        names_low = {str(p.get("name") or "").lower() for p in parts}
        is_supercar = bs._is_sports_car_subject(name, name)
        wheel_x_by_end: dict[str, tuple[float, float, float]] = {}
        for p in parts:
            nm = str(p.get("name") or "")
            nml = nm.lower()
            if re.search(r"(?:wheel|tire)", nml) and not re.search(r"(?:hub|caliper|brake|disc|rotor|rim)", nml):
                has_r = (nml.endswith("_fl") and (nml[:-3] + "_fr") in names_low) or (nml.endswith("_rl") and (nml[:-3] + "_rr") in names_low) or (nml.endswith("_l") and (nml[:-2] + "_r") in names_low)
                if not p.get("mirror_y") and not has_r:
                    p["mirror_y"] = True
                if p.get("primitive") == "beveled_box" or (p.get("primitive") in ("capsule", "sphere") and bs._as_float(p.get("r"), 0.0) <= 0.14):
                    sz = p.get("size") or [0.76, 0.24, 0.76]
                    r_w = round(max(0.24, 0.5 * max(bs._as_float(sz[0], 0.76), bs._as_float(sz[2], 0.76))), 4)
                    w_w = round(max(0.16, bs._as_float(sz[1], 0.24)), 4)
                    for k_drop in ("size", "bevel", "r", "len", "axis", "rings"):
                        p.pop(k_drop, None)
                    p["primitive"] = "lathe"
                    p["rot"] = [-90.0, 0.0, 0.0]
                    p["profile"] = [[round(r_w * 0.45, 4), -round(0.5 * w_w, 4)], [r_w, -round(0.35 * w_w, 4)], [r_w, round(0.35 * w_w, 4)], [round(r_w * 0.45, 4), round(0.5 * w_w, 4)]]
                    p["segments"] = 32 if is_supercar else 24
                elif p.get("primitive") == "lathe":
                    rv = [bs._as_float(v, 0.0) for v in (p.get("rot") or [0.0, 0.0, 0.0])[:3]]
                    if abs(rv[0]) < 45.0 and abs(rv[2]) < 45.0:
                        p["rot"] = [-90.0, 0.0, 0.0]
                at_v = p.get("at") or [0.0, 0.0, 0.34]
                ax = bs._as_float(at_v[0], 0.0)
                ay = bs._as_float(at_v[1], 0.85 if is_supercar else 0.75)
                az = bs._as_float(at_v[2], 0.34)
                is_front_w = bool(re.search(r"(?:_fl|_fr|front)", nml))
                is_rear_w = bool(re.search(r"(?:_rl|_rr|rear|back)", nml))
                if is_supercar:
                    if is_front_w and ax < 0.70:
                        ax = 1.40
                    elif is_rear_w and ax > -0.70:
                        ax = -1.35
                if p.get("mirror_y"):
                    if abs(ay) < 0.45 or abs(ay) > 1.35:
                        ay = 0.85 if is_supercar else 0.75
                    else:
                        ay = abs(ay)
                p["at"] = [round(ax, 4), round(ay, 4), round(az, 4)]
                wb = bs.part_world_boxes(p, scale_g)
                if wb:
                    w_cz = 0.5 * (wb[0][0][2] + wb[0][1][2])
                    if abs(wb[0][0][2]) > 1e-4:
                        _shift_part_by(p, dz=-wb[0][0][2], scale_g=scale_g)
                        wb2 = bs.part_world_boxes(p, scale_g)
                        if wb2:
                            w_cz = 0.5 * (wb2[0][0][2] + wb2[0][1][2])
                    tag = "f" if p["at"][0] >= 0.0 else "r"
                    wheel_x_by_end[tag] = (p["at"][0], p["at"][1], w_cz)
        for p in parts:
            nml = str(p.get("name") or "").lower()
            if re.search(r"(?:caliper|brake|disc|rotor|hub)", nml):
                if not p.get("mirror_y") and not (nml.endswith("_fr") or nml.endswith("_rr") or nml.endswith("_r")):
                    p["mirror_y"] = True
                tag = "f" if re.search(r"(?:_fl|_fr|front)", nml) else ("r" if re.search(r"(?:_rl|_rr|rear)", nml) else "")
                if tag in wheel_x_by_end:
                    wx, wy, wz = wheel_x_by_end[tag]
                    at_v = p.get("at") or [wx, wy, wz]
                    ax = bs._as_float(at_v[0], wx)
                    if abs(ax - wx) > 0.35:
                        p["at"] = [round(wx, 4), round(wy - 0.03, 4), round(wz, 4)]
    # 8b. Midline symmetry & horizontal loft axis guard for vehicle body/chassis/cabin stations
    if sid in (
        "undertray_and_nose", "main_body_and_hood", "cabin_and_glass",
        "aero_chassis_and_body", "chassis_and_bumpers", "cabin_and_roof", "front_hood_and_lights",
    ):
        for p in parts:
            nm = str(p.get("name") or "")
            if not p.get("mirror_y"):
                at_v = p.get("at") or [0.0, 0.0, 0.25]
                if abs(bs._as_float(at_v[1], 0.0)) > 1e-4:
                    p["at"] = [round(bs._as_float(at_v[0], 0.0), 5), 0.0, round(bs._as_float(at_v[2], 0.25), 5)]
            if p.get("primitive") == "loft" and re.search(r"(?:body_shell|chassis|undertray|front_nose|hood|canopy|roof)", nm, re.I):
                pb = bs.part_world_boxes(p, scale_g)
                if pb:
                    sx = pb[0][1][0] - pb[0][0][0]
                    sy = pb[0][1][1] - pb[0][0][1]
                    sz = pb[0][1][2] - pb[0][0][2]
                    if sz > 1.35 * max(sx, sy, 0.15) and sz > 0.55:
                        p["rot"] = [0.0, 90.0, 0.0]
                rot_v = [bs._as_float(v, 0.0) for v in (p.get("rot") or [0.0, 0.0, 0.0])[:3]]
                if (
                    auto_fix_rx_ry
                    and bs._is_sports_car_subject(name, brief)
                    and 70.0 <= abs(rot_v[1]) <= 110.0
                    and abs(rot_v[0]) < 25.0
                    and isinstance(p.get("stations"), list)
                ):
                    sts = [st for st in p["stations"] if isinstance(st, dict)]
                    max_rx = max((abs(bs._as_float(st.get("rx"), 0.0)) for st in sts), default=0.0)
                    max_ry = max((abs(bs._as_float(st.get("ry"), 0.0)) for st in sts), default=0.0)
                    if max_rx > max_ry + 0.10 and max_rx > 0.38:
                        for st in sts:
                            st["rx"], st["ry"] = st.get("ry"), st.get("rx")
                    for st in sts:
                        if abs(bs._as_float(st.get("rx"), 0.0)) > 0.42:
                            st["rx"] = round(0.38 if bs._as_float(st.get("rx"), 0.0) >= 0.0 else -0.38, 4)

    # 9. Universal intra-station snap for cohesive single-cluster stations (architecture, props, vehicle chassis/cabin, quadruped head/torso)
    if sid in (
        "torso_and_tail", "head_and_neck",
        "chassis_and_bumpers", "cabin_and_roof", "front_hood_and_lights",
        "aero_chassis_and_body", "undertray_and_nose", "main_body_and_hood", "cabin_and_glass",
        "hull_and_keel", "cockpit_and_superstructure",
        "foundation_and_plinth", "walls_and_gate", "central_keep",
        "base_support", "main_body", "upper_details",
    ) and len(parts) >= 2:
        pboxes_list = [(p, bs.part_world_boxes(p, scale_g)) for p in parts]
        valid = [(p, pbs[0]) for p, pbs in pboxes_list if pbs]
        if len(valid) >= 2:
            # Largest bounding volume part acts as station anchor
            anchor_p, anchor_b = max(
                valid,
                key=lambda item: (item[1][1][0] - item[1][0][0]) * (item[1][1][1] - item[1][0][1]) * (item[1][1][2] - item[1][0][2]),
            )
            a_lo, a_hi = anchor_b
            for p, pb in valid:
                if p is anchor_p:
                    continue
                gap, vec = bs._aabb_gap(pb[0], pb[1], a_lo, a_hi)
                if 0.005 < gap <= 0.25:
                    pad_x = 0.015 if vec[0] > 0 else (-0.015 if vec[0] < 0 else 0.0)
                    pad_y = 0.015 if vec[1] > 0 else (-0.015 if vec[1] < 0 else 0.0)
                    pad_z = 0.015 if vec[2] > 0 else (-0.015 if vec[2] < 0 else 0.0)
                    eff_dy = (vec[1] + pad_y) if p.get("mirror_y") else 0.0
                    _shift_part_by(p, dx=vec[0] + pad_x, dy=eff_dy, dz=vec[2] + pad_z, scale_g=scale_g)


def _validate_station_blueprint(
    station: dict[str, Any],
    raw_bp: dict[str, Any],
    *,
    name: str,
    archetype: str,
    kit_bin: Path | None,
    brief: str = "",
    tri_budget: int | None = None,
    auto_fix_rx_ry: bool = False,
) -> tuple[bool, str, dict[str, Any], dict[str, Any]]:
    """Normalize + run isolated structural checks + run isolated `agentrig-kit critic` on one station."""
    _tz = station.get("target_z") or [0.0, 1.0]
    _ground_station = bs._as_float(_tz[0], 0.0) <= 0.05
    norm = bs.normalize_blueprint_dict(raw_bp, name=name, archetype=archetype, ground_to_floor=_ground_station)
    _filter_station_foreign_parts(station, norm, archetype=archetype)
    _repair_station_ant_mistakes(station, norm, name=name, archetype=archetype, brief=brief, auto_fix_rx_ry=auto_fix_rx_ry)
    norm = bs.normalize_blueprint_dict(norm, name=name, archetype=archetype, ground_to_floor=_ground_station)
    parts = [p for p in (norm.get("parts") or []) if isinstance(p, dict)]
    if not parts:
        return False, f"station '{station['id']}' produced 0 parts", norm, {}

    sid = station["id"]
    boxes = _bp_part_world_boxes(norm)
    by_name = {str(p.get("name") or ""): (p, pboxes[0]) for p, pboxes in boxes if pboxes}

    # Meter-scale explosion guard: reject centimeter-scale or absurdly oversized parts/lofts early
    is_arch_or_veh = archetype in ("architecture", "vehicle") or bs._is_vehicle_subject(name, brief)
    is_organic_subj = (not is_arch_or_veh) and not _HARD_SURFACE_SUBJ_RE.search(f"{name} {brief}")
    if is_organic_subj and tri_budget and int(tri_budget) >= 4000:
        is_baby_play = _is_grounded_play_or_baby(name, brief)
        for nm, (p, _b) in by_name.items():
            prim_l = str(p.get("primitive") or "").strip().lower()
            clothed_gear_ok = (not is_baby_play) and bool(
                re.search(r"^(?:foot|boot|pelvis|belt|hand|gauntlet|glove)(?:_[lr]|_left|_right|\d+)?$", nm, re.I)
            )
            if prim_l in ("beveled_box", "box", "cube") and not clothed_gear_ok and (
                _ORGANIC_MESH_PART_RE.search(nm) or not re.search(r"crate|bucket|plank|board|step|brick|pelvis", nm, re.I)
            ):
                return (
                    False,
                    f"station '{sid}' part '{nm}' uses blocky '{prim_l}' box/cube on an organic scene under ~{int(tri_budget)} tri budget — "
                    "rebuild with contoured `loft` (5-7 stations, segments=24), `sdf_blend`, `sphere`, or `capsule` (`subdiv_levels: 1`, `smooth_passes: 2`)",
                    norm,
                    {},
                )
    is_veh = archetype == "vehicle" or bs._is_vehicle_subject(name, brief)
    if is_veh and not _is_nonwheeled_craft(name, brief):
        for nm, (p, b) in by_name.items():
            sx, sy, sz = b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]
            is_hull_part = bool(re.search(r"(?:undertray|chassis|body_shell|frame|hull)", nm, re.I))
            max_veh_m = 5.8 if is_hull_part else 3.4
            if max(sx, sy, sz) > max_veh_m:
                return (
                    False,
                    f"vehicle part '{nm}' world bbox ({sx:.2f}x{sy:.2f}x{sz:.2f}m) exceeds {max_veh_m:.1f}m — "
                    "keep ALL coordinates/sizes/loft rx/ry in METERS (half-widths 0.04..0.95m), NEVER 5.0 or 10.0",
                    norm,
                    {},
                )
            is_sport_veh = bs._is_sports_car_subject(name, brief)
            if is_sport_veh and not re.search(r"(?:wheel|tire)", nm, re.I) and sz > 1.35:
                return (
                    False,
                    f"sports car part '{nm}' height ({sz:.2f}m > 1.35m) is too tall — "
                    "keep supercar height low-slung (<= 1.25m total; check rot=[0,90,0] rx=half-height <= 0.40m)",
                    norm,
                    {},
                )
            if sid == "undertray_and_nose" and re.search(r"(?:undertray|chassis)", nm, re.I) and b[0][2] > 0.35:
                return (
                    False,
                    f"undertray '{nm}' bottom Z ({b[0][2]:.2f}m) is floating too high — "
                    "keep chassis undertray near ground clearance Z=0.07..0.22m",
                    norm,
                    {},
                )
            if str(p.get("primitive") or "").lower() == "loft" and isinstance(p.get("stations"), list):
                st_list = [st for st in p["stations"] if isinstance(st, dict)]
                max_rx = max((abs(bs._as_float(st.get("rx"), 0.0)) for st in st_list), default=0.0)
                max_ry = max((abs(bs._as_float(st.get("ry"), 0.0)) for st in st_list), default=0.0)
                max_r = max(max_rx, max_ry)
                if max_r > 1.45:
                    return (
                        False,
                        f"vehicle loft '{nm}' has oversized station radius ({max_r:.2f}m > 1.45m) — "
                        "rx/ry MUST be half-widths in METERS (0.04..0.95m), NEVER centimeters or 5.0/10.0",
                        norm,
                        {},
                    )
                rot_v = [bs._as_float(v, 0.0) for v in (p.get("rot") or [0.0, 0.0, 0.0])[:3]]
                if is_sport_veh and 70.0 <= abs(rot_v[1]) <= 110.0 and abs(rot_v[0]) < 25.0:
                    if max_rx > 0.52 or (max_rx > max_ry + 0.12 and max_rx > 0.40):
                        return (
                            False,
                            f"sports car loft '{nm}' with rot=[0,90,0] uses rx as HALF-HEIGHT and ry as HALF-WIDTH "
                            f"(got rx={max_rx:.2f}m, ry={max_ry:.2f}m) — keep rx <= 0.40m (half-height) and ry <= 0.95m (half-width)",
                            norm,
                            {},
                        )
        if sid in ("wheels_and_axles", "wheels_and_brakes"):
            w_boxes = [
                (nm, p, b) for nm, (p, b) in by_name.items()
                if re.search(r"(?:wheel|tire)", nm, re.I) and not re.search(r"(?:hub|caliper|brake|disc|rotor|rim)", nm, re.I)
            ]
            if len(w_boxes) >= 2:
                xs = [0.5 * (b[0][0] + b[1][0]) for _nm, _p, b in w_boxes]
                if max(xs) - min(xs) < 1.0:
                    return (
                        False,
                        f"front and rear wheels in '{sid}' overlap in X ({min(xs):.2f}..{max(xs):.2f}m); "
                        "separate front wheels (+1.35..+1.55m) from rear wheels (-1.25..-1.55m)",
                        norm,
                        {},
                    )
            for nm, p, b in w_boxes:
                sx, sy, sz = b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]
                if max(sx, sz) > 1.35 or max(sx, sz) < 0.35 or sz < 0.45 * max(sx, sy):
                    return (
                        False,
                        f"wheel '{nm}' has bad size/orientation ({sx:.2f}x{sy:.2f}x{sz:.2f}m); "
                        "use upright 32-segment lathe with rot: [-90, 0, 0] and diameter 0.55..0.85m",
                        norm,
                        {},
                    )
    if not is_arch_or_veh:
        is_tree = bs._is_botanical_tree_subject(name, brief)
        for nm, (p, b) in by_name.items():
            sx, sy, sz = b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]
            is_wing = any(tok in nm.lower() for tok in ("wing", "dragon"))
            max_part_m = 5.5 if (is_wing or is_tree) else 2.8
            if max(sx, sy, sz) > max_part_m:
                return (
                    False,
                    f"part '{nm}' world bbox ({sx:.2f}x{sy:.2f}x{sz:.2f}m) exceeds {max_part_m:.1f}m — "
                    "all coordinates/sizes/loft rx/ry MUST be in METERS (0.02..0.35m), NEVER centimeters",
                    norm,
                    {},
                )
            if (
                str(p.get("primitive") or "").lower() == "loft"
                and sid in ("legs_and_feet", "arms_and_hands", "head_and_headwear", "torso_and_skirt", "front_legs", "rear_legs", "head_and_neck")
                and isinstance(p.get("stations"), list)
            ):
                max_r = max(
                    (max(abs(bs._as_float(st.get("rx"), 0.0)), abs(bs._as_float(st.get("ry"), 0.0)))
                     for st in p["stations"] if isinstance(st, dict)),
                    default=0.0,
                )
                if max_r > 0.75:
                    return (
                        False,
                        f"loft part '{nm}' has oversized station radius ({max_r:.2f}m > 0.75m) — "
                        "loft rx/ry MUST be in METERS (0.02..0.35m), NEVER centimeters",
                        norm,
                        {},
                    )

    # Station-specific geometric sanity checks
    req_kw = tuple(station.get("required_keywords") or ())
    if req_kw:
        has_req = any(any(k in str(p.get("name") or "").lower() for k in req_kw) for p in parts)
        if not has_req:
            return False, f"station '{sid}' is missing required parts matching {req_kw}", norm, {}

    if sid == "legs_and_feet" and archetype == "biped":
        for p in parts:
            nm = str(p.get("name") or "")
            if not p.get("mirror_y") and re.search(r"(?:foot|boot|shin|thigh|leg|calf)", nm, re.I):
                return False, f"leg part '{nm}' must set `mirror_y: true` on `+Y` side (no central single pillar)", norm, {}
            if p.get("mirror_y") and abs(bs._as_float((p.get("at") or [0, 0, 0])[1], 0.0)) < 0.06:
                return False, f"paired leg part '{nm}' is collapsed on Y=0; set `at[1] >= 0.11`", norm, {}
        thigh_cz = [0.5 * (b[0][2] + b[1][2]) for nm, (_p, b) in by_name.items() if re.search(r"(?:thigh|femur)", nm, re.I)]
        shin_cz = [0.5 * (b[0][2] + b[1][2]) for nm, (_p, b) in by_name.items() if re.search(r"(?:shin|calf|tibia)", nm, re.I)]
        if thigh_cz and shin_cz and thigh_cz[0] < shin_cz[0] - 0.02:
            return False, f"thigh_L center Z ({thigh_cz[0]:.2f}m) must be ABOVE shin_L center Z ({shin_cz[0]:.2f}m)", norm, {}

    if sid == "arms_and_hands" and archetype == "biped":
        for nm, (p, b) in by_name.items():
            if not p.get("mirror_y") and re.search(r"(?:arm|hand)", nm, re.I):
                return False, f"arm/hand part '{nm}' must set `mirror_y: true` on `+Y` side", norm, {}
            if b[1][2] > 1.52:
                return False, f"arm/hand part '{nm}' extends too high (top Z={b[1][2]:.2f}m > 1.52m shoulder ceiling)", norm, {}
            if abs(0.5 * (b[0][1] + b[1][1])) < 0.06:
                return False, f"arm/hand part '{nm}' collapsed inward at Y~0; keep `at[1] >= 0.14`", norm, {}

    if sid == "torso_and_skirt" and archetype == "biped":
        for nm, (p, b) in by_name.items():
            if re.search(r"(?:torso|bodice|chest)", nm, re.I) and p.get("primitive") == "loft":
                sx = b[1][0] - b[0][0]
                sy = b[1][1] - b[0][1]
                if sy < 0.18 or sx < 0.14:
                    return False, f"torso '{nm}' is toothpick-thin ({sx:.2f}x{sy:.2f}m); build natural chest width >= 0.24m (ry >= 0.13)", norm, {}

    if sid in ("head_and_headwear", "baby_head_and_face") and archetype == "biped":
        for nm, (p, b) in by_name.items():
            if re.search(r"(?:^|_)neck(?:_|$)", nm, re.I) and p.get("primitive") == "extrude_poly":
                return False, "neck must use `capsule` or `loft`, not `extrude_poly`", norm, {}
            if re.search(r"(?:^|_)(?:eye|eyes|eyeball|pupil|iris)(?:_|$)", nm, re.I):
                cx = 0.5 * (b[0][0] + b[1][0])
                if cx <= 0.0:
                    return False, f"facial feature '{nm}' must sit on +X front of head (center X={cx:.3f} <= 0)", norm, {}

    if sid == "props_and_accessories":
        for nm, (p, b) in by_name.items():
            if re.search(r"(?:handle|broomstick|shaft|staff|wand|pole)", nm, re.I) and p.get("primitive") == "capsule":
                ax = str(p.get("axis") or "z").lower()
                rot_v = [bs._as_float(v, 0.0) for v in (p.get("rot") or [0.0, 0.0, 0.0])[:3]]
                sx, sy, sz = b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]
                if ax == "y" and abs(rot_v[1]) >= 45.0 and sy > 1.5 * max(sx, sz, 0.05):
                    return False, f"shaft '{nm}' uses capsule(axis='y') sideways; use axis='z' with rot=[0,90,0]", norm, {}

    # Bilateral pair stations lack the central spine/chassis bridge until assemble_stations(),
    # so verify intra-chain connectivity on the single +Y side directly and allow cross-side L/R spacing.
    chained_bilateral = sid in ("legs_and_feet", "arms_and_hands", "front_legs", "rear_legs")
    wide_bilateral = sid in (
        "wheels_and_axles", "wheels_and_brakes", "fenders_and_doors", "aero_trim_and_lights",
        "corner_towers", "upper_details", "wings_and_thrusters", "wings_and_crest",
    )
    has_mirrored = any(p.get("mirror_y") for p in parts)
    if chained_bilateral and len(boxes) >= 2:
        # Check single-side (+Y) connectivity via AABB gap <= 0.04m
        single_boxes = [pbs[0] for _p, pbs in boxes if pbs]
        if len(single_boxes) >= 2:
            visited = {0}
            queue = [0]
            while queue:
                cur = queue.pop(0)
                c_lo, c_hi = single_boxes[cur]
                for nxt in range(len(single_boxes)):
                    if nxt in visited:
                        continue
                    n_lo, n_hi = single_boxes[nxt]
                    gap, _vec = bs._aabb_gap(c_lo, c_hi, n_lo, n_hi)
                    if gap <= 0.04:
                        visited.add(nxt)
                        queue.append(nxt)
            if len(visited) < len(single_boxes):
                unconn = [str(boxes[i][0].get("name") or i) for i in range(len(single_boxes)) if i not in visited]
                return False, f"station '{sid}' has disconnected limb chain parts: {unconn}", norm, {}

    # Isolated `agentrig-kit sculpt + critic` on just this station (grounded temporarily to Z=0.0)
    critic_meta: dict[str, Any] = {}
    if kit_bin is not None and boxes:
        all_min_z = min(pb[0][2] for _p, pbs in boxes for pb in pbs)
        probe_bp = json.loads(json.dumps(norm))
        sc = bs._as_float((probe_bp.get("asset") or {}).get("scale"), 1.0) or 1.0
        for p in probe_bp.get("parts") or []:
            at_v = p.get("at")
            if isinstance(at_v, list) and len(at_v) >= 3:
                at_v[2] = round(bs._as_float(at_v[2], 0.0) - all_min_z / sc, 5)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            yp = tdp / f"{sid}.yml"
            gp = tdp / f"{sid}.glb"
            yp.write_text(yaml.safe_dump(probe_bp, sort_keys=False), encoding="utf-8")
            sc_run = subprocess.run(
                [str(kit_bin), "sculpt", "--in", str(yp), "--out", str(gp), "--json"],
                capture_output=True, text=True, check=False,
            )
            if sc_run.returncode != 0 or not gp.is_file():
                return False, f"station '{sid}' sculpt failed: {(sc_run.stderr or sc_run.stdout)[:220]}", norm, {}
            cr_run = subprocess.run(
                [str(kit_bin), "critic", "--in", str(gp), "--blueprint", str(yp), "--ground-z", "0.0", "--json"],
                capture_output=True, text=True, check=False,
            )
            try:
                critic_meta = json.loads(cr_run.stdout or "{}")
            except json.JSONDecodeError:
                critic_meta = {}
            allow_bilateral_float = (chained_bilateral and has_mirrored) or wide_bilateral
            blocking = [
                f for f in (critic_meta.get("findings") or [])
                if isinstance(f, dict)
                and str(f.get("severity") or "").lower() in ("critical", "major")
                and str(f.get("code") or "") != "low_part_detail"
                and not (allow_bilateral_float and str(f.get("code") or "") == "floating_part")
            ]
            if blocking:
                msg = "; ".join(f"{f.get('part')}: {f.get('issue')}" for f in blocking[:3])
                return False, f"station '{sid}' critic rejected mesh: {msg}", norm, critic_meta

    return True, "ok", norm, critic_meta


def _run_station_worker(
    station: dict[str, Any],
    station_idx: int,
    *,
    name: str,
    slug: str,
    archetype: str,
    brief: str,
    design_spec: dict[str, Any],
    skin_palette: dict[str, Any],
    skill_lessons: str,
    ordered_attempts: list[Any],
    active_pool: list[Any],
    local_pool: list[Any],
    kit_bin: Path | None,
    tri_budget: int | None = None,
    max_station_tries: int = 3,
) -> dict[str, Any]:
    """Generate, normalize, and critic-test one assembly station independently."""
    last_err = ""
    last_yaml = ""
    best_bp: dict[str, Any] | None = None
    best_critic: dict[str, Any] = {}
    attempts_log: list[dict[str, Any]] = []

    for attempt in range(max_station_tries):
        healthy_cloud = [
            m for m in active_pool
            if getattr(providers, "is_model_healthy", lambda _m: True)(m)
        ]
        use_pool = healthy_cloud or local_pool or ordered_attempts
        model = use_pool[(station_idx + attempt) % len(use_pool)]
        mname = getattr(model, "model", None) or getattr(model, "id", "model")
        is_local = bool(
            getattr(model, "provider", None)
            and not providers.judge_vision.is_remote_endpoint(model.provider.base_url)
        )
        prompt = _build_station_prompt(
            station,
            name=name,
            archetype=archetype,
            brief=brief,
            design_spec=design_spec,
            skin_palette=skin_palette,
            skill_lessons=skill_lessons,
            repair_error=last_err,
            previous_yaml=last_yaml,
            tri_budget=tri_budget,
            compact=is_local,
        )
        _st_tz = station.get("target_z") or [0.0, 1.0]
        _st_ground = bs._as_float(_st_tz[0], 0.0) <= 0.05
        sbp, status, raw_fb = bs._invoke_blueprint_with_rescue(
            model,
            ASSEMBLY_STATION_SYSTEM,
            prompt,
            name=name,
            archetype=archetype,
            formatter_models=ordered_attempts,
            context_label=f"assembly:{slug}:{station['id']}",
            is_local_cpu=is_local,
            min_parts=2,
            ground_to_floor=_st_ground,
        )
        if sbp is None:
            last_err = status
            if raw_fb:
                last_yaml = raw_fb
            attempts_log.append({"attempt": attempt + 1, "model": mname, "error": status})
            continue
        ok, vmsg, norm_bp, critic_meta = _validate_station_blueprint(
            station, sbp, name=name, archetype=archetype, kit_bin=kit_bin,
            brief=brief, tri_budget=tri_budget, auto_fix_rx_ry=(attempt >= 1),
        )
        if norm_bp.get("parts"):
            best_bp = norm_bp
            best_critic = critic_meta
        if ok:
            tris = critic_meta.get("total_triangles", "?")
            print(
                f"[assembly:{slug}:{station['id']}] PASS on attempt {attempt + 1}/{max_station_tries} "
                f"via {mname} ({len(norm_bp.get('parts') or [])} parts, {tris} tris)"
            )
            attempts_log.append({"attempt": attempt + 1, "model": mname, "status": "ok", "triangles": tris})
            return {
                "station": station,
                "ok": True,
                "blueprint": norm_bp,
                "critic": critic_meta,
                "attempts": attempts_log,
            }
        last_err = vmsg
        last_yaml = yaml.safe_dump(norm_bp, sort_keys=False, allow_unicode=True)
        attempts_log.append({"attempt": attempt + 1, "model": mname, "error": vmsg[:220]})
        print(f"[assembly:{slug}:{station['id']}] attempt {attempt + 1}/{max_station_tries} failed: {vmsg[:200]}")

    return {
        "station": station,
        "ok": False,
        "blueprint": best_bp,
        "critic": best_critic,
        "error": last_err,
        "attempts": attempts_log,
    }


def _station_bounds(
    bp: dict[str, Any],
    name_pattern: str | None = None,
) -> tuple[float, float, float, float, float, float] | None:
    boxes = _bp_part_world_boxes(bp)
    rx = re.compile(name_pattern, re.I) if name_pattern else None
    all_b = [
        b
        for p, pbs in boxes
        if (rx is None or rx.search(str(p.get("name") or "")))
        for b in pbs
    ]
    if rx is not None and not all_b:
        all_b = [b for _p, pbs in boxes for b in pbs]
    if not all_b:
        return None
    return (
        min(b[0][0] for b in all_b),
        min(b[0][1] for b in all_b),
        min(b[0][2] for b in all_b),
        max(b[1][0] for b in all_b),
        max(b[1][1] for b in all_b),
        max(b[1][2] for b in all_b),
    )


def _shift_bp_parts(bp: dict[str, Any], *, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
    sc = bs._as_float((bp.get("asset") or {}).get("scale"), 1.0) or 1.0
    for p in bp.get("parts") or []:
        if not isinstance(p, dict):
            continue
        at_v = p.get("at")
        if not isinstance(at_v, list) or len(at_v) < 3:
            at_v = [0.0, 0.0, 0.0]
        eff_dy = dy if (p.get("mirror_y") or abs(bs._as_float(at_v[1], 0.0)) > 1e-4) else 0.0
        p["at"] = [
            round(bs._as_float(at_v[0], 0.0) + dx / sc, 5),
            round(bs._as_float(at_v[1], 0.0) + eff_dy / sc, 5),
            round(bs._as_float(at_v[2], 0.0) + dz / sc, 5),
        ]


def assemble_stations(
    name: str,
    archetype: str,
    station_results: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Weld individually verified stations onto parent socket anchors and run global repair."""
    by_id: dict[str, dict[str, Any]] = {}
    for res in station_results:
        if not res.get("ok"):
            continue
        bp = res.get("blueprint")
        if isinstance(bp, dict) and bp.get("parts"):
            sid = str((res.get("station") or {}).get("id") or "")
            by_id[sid] = json.loads(json.dumps(bp))

    # Deterministic socket alignment across stations
    if any(k in by_id for k in ("seated_legs_and_pelvis", "baby_torso_and_arms", "baby_head_and_face", "mud_and_ground")):
        slegs_bp = by_id.get("seated_legs_and_pelvis")
        btorso_bp = by_id.get("baby_torso_and_arms")
        bhead_bp = by_id.get("baby_head_and_face")
        mud_bp = by_id.get("mud_and_ground")
        pelvis_top = 0.16
        torso_front_x = 0.10
        if slegs_bp:
            lb = _station_bounds(slegs_bp)
            if lb is not None:
                _shift_bp_parts(slegs_bp, dz=-lb[2])
                lb2 = _station_bounds(slegs_bp, r"(?:pelvis|diaper|hip)") or _station_bounds(slegs_bp)
                if lb2 is not None:
                    pelvis_top = lb2[5]
        neck_top = pelvis_top + 0.22
        if btorso_bp:
            tb = _station_bounds(btorso_bp, r"(?:torso|belly|chest|waist|spine)")
            if tb is not None:
                _shift_bp_parts(btorso_bp, dz=(pelvis_top - 0.03) - tb[2])
                tb2 = _station_bounds(btorso_bp, r"(?:torso|belly|chest|waist|spine)")
                if tb2 is not None:
                    neck_top = tb2[5]
                    torso_front_x = tb2[3]
        if bhead_bp:
            hb = _station_bounds(bhead_bp, r"(?:neck|head)")
            if hb is not None:
                _shift_bp_parts(bhead_bp, dz=(neck_top - 0.025) - hb[2])
        if mud_bp:
            mb = _station_bounds(mud_bp)
            if mb is not None:
                _shift_bp_parts(mud_bp, dz=-mb[2])
                if mb[0] < torso_front_x + 0.02 and mb[3] < torso_front_x + 0.22:
                    _shift_bp_parts(mud_bp, dx=(torso_front_x + 0.12) - 0.5 * (mb[0] + mb[3]))
    elif archetype == "biped" and not bs._is_vehicle_subject(name, archetype):
        legs_bp = by_id.get("legs_and_feet")
        torso_bp = by_id.get("torso_and_skirt")
        head_bp = by_id.get("head_and_headwear")
        arms_bp = by_id.get("arms_and_hands")
        props_bp = by_id.get("props_and_accessories")

        hips_z = 0.86
        if legs_bp:
            lb = _station_bounds(legs_bp)
            if lb is not None:
                _shift_bp_parts(legs_bp, dz=-lb[2])
                lb2 = _station_bounds(legs_bp)
                if lb2 is not None:
                    hips_z = lb2[5]

        neck_z = 1.44
        shoulder_z = 1.38
        shoulder_y = 0.19
        if torso_bp:
            tb = _station_bounds(torso_bp, r"(?:pelvis|torso|bodice|chest|waist|abdomen|spine)")
            if tb is not None:
                _shift_bp_parts(torso_bp, dz=(hips_z - 0.04) - tb[2])
                tb2 = _station_bounds(torso_bp, r"(?:pelvis|torso|bodice|chest|waist|abdomen|spine)")
                if tb2 is not None:
                    neck_z = tb2[5]
                    th = max(0.20, tb2[5] - tb2[2])
                    shoulder_z = tb2[2] + th * 0.86
                    shoulder_y = max(0.16, min(0.26, 0.5 * (tb2[4] - tb2[1]) * 0.92))

        if head_bp:
            hb = _station_bounds(head_bp, r"(?:neck|head)")
            if hb is not None:
                _shift_bp_parts(head_bp, dz=(neck_z - 0.03) - hb[2])

        if arms_bp:
            ab = _station_bounds(arms_bp, r"(?:upper_?arm|arm|shoulder)")
            if ab is not None:
                _shift_bp_parts(arms_bp, dz=(shoulder_z + 0.02) - ab[5])
                # Ensure shoulder / upper arm end sits clear of torso ribcage width without breaking chain
                ua_pos_y = [
                    b[0][1]
                    for p, pbs in _bp_part_world_boxes(arms_bp)
                    if re.search(r"(?:upper_?arm|shoulder)", str(p.get("name") or ""), re.I)
                    for b in pbs
                    if 0.5 * (b[0][1] + b[1][1]) >= 0.0
                ]
                if ua_pos_y and min(ua_pos_y) < shoulder_y - 0.05:
                    _shift_bp_parts(arms_bp, dy=(shoulder_y - 0.02) - min(ua_pos_y))

        if props_bp:
            prop_names_blob = " ".join(str(p.get("name") or "") for p in (props_bp.get("parts") or [])).lower()
            is_back_mount = any(k in prop_names_blob for k in ("cloak", "cape", "wing", "backpack", "pack", "quiver", "jetpack"))
            hand_z = None
            if arms_bp and not is_back_mount:
                for p, pbs in _bp_part_world_boxes(arms_bp):
                    if re.search(r"hand", str(p.get("name") or ""), re.I) and pbs:
                        hand_z = 0.5 * (pbs[0][0][2] + pbs[0][1][2])
                        break
            pb = _station_bounds(props_bp)
            if pb is not None:
                if is_back_mount:
                    tb_core = _station_bounds(torso_bp, r"(?:torso|bodice|chest|spine)") if torso_bp else None
                    torso_back_x = tb_core[0] if tb_core else -0.11
                    _shift_bp_parts(props_bp, dx=(torso_back_x + 0.02) - pb[3], dz=(shoulder_z - 0.04) - pb[5])
                else:
                    target_pz = hand_z if hand_z is not None else (hips_z + 0.08)
                    prop_cz = 0.5 * (pb[2] + pb[5])
                    _shift_bp_parts(props_bp, dz=target_pz - prop_cz)
                # Ensure prop actually contacts torso or hands (zero floating_part across stations)
                body_ref = [b for src_bp in (torso_bp, arms_bp) if src_bp for _p, pbs in _bp_part_world_boxes(src_bp) for b in pbs]
                prop_boxes = [b for _p, pbs in _bp_part_world_boxes(props_bp) for b in pbs]
                if body_ref and prop_boxes:
                    best_g = 99.0
                    best_v = [0.0, 0.0, 0.0]
                    for pb_i in prop_boxes:
                        for bb_i in body_ref:
                            g, v = bs._aabb_gap(pb_i[0], pb_i[1], bb_i[0], bb_i[1])
                            if g < best_g:
                                best_g, best_v = g, v
                    if best_g > 0.005:
                        _shift_bp_parts(props_bp, dx=best_v[0], dz=best_v[2])

    elif archetype == "quadruped":
        fl_bp = by_id.get("front_legs")
        rl_bp = by_id.get("rear_legs")
        t_bp = by_id.get("torso_and_tail")
        h_bp = by_id.get("head_and_neck")
        w_bp = by_id.get("wings_and_crest")
        leg_top_z = 0.45
        tops = []
        for lbp in (fl_bp, rl_bp):
            if lbp:
                b = _station_bounds(lbp)
                if b is not None:
                    _shift_bp_parts(lbp, dz=-b[2])
                    b2 = _station_bounds(lbp)
                    if b2 is not None:
                        tops.append(b2[5])
        if tops:
            leg_top_z = sum(tops) / len(tops)
        torso_lo_x, torso_front_x, torso_top_z = -0.32, 0.32, leg_top_z + 0.18
        if t_bp:
            tb = _station_bounds(t_bp, r"(?:torso|body|belly|chest|spine)")
            if tb is not None:
                _shift_bp_parts(t_bp, dz=(leg_top_z - 0.05) - tb[2])
                tb2 = _station_bounds(t_bp, r"(?:torso|body|belly|chest|spine)")
                if tb2 is not None:
                    torso_lo_x = tb2[0]
                    torso_front_x = tb2[3]
                    torso_top_z = tb2[5]
        # Align front & rear legs under the front/rear torso X sockets so they never float ahead/behind
        if fl_bp and t_bp:
            flb = _station_bounds(fl_bp)
            if flb is not None:
                fl_cx = 0.5 * (flb[0] + flb[3])
                target_fl_x = torso_front_x - max(0.08, 0.18 * (torso_front_x - torso_lo_x))
                if flb[0] > torso_front_x - 0.03 or flb[3] < torso_lo_x + 0.25:
                    _shift_bp_parts(fl_bp, dx=target_fl_x - fl_cx)
        if rl_bp and t_bp:
            rlb = _station_bounds(rl_bp)
            if rlb is not None:
                rl_cx = 0.5 * (rlb[0] + rlb[3])
                target_rl_x = torso_lo_x + max(0.08, 0.18 * (torso_front_x - torso_lo_x))
                if rlb[3] < torso_lo_x + 0.03 or rlb[0] > torso_front_x - 0.25:
                    _shift_bp_parts(rl_bp, dx=target_rl_x - rl_cx)
        if h_bp:
            hb = _station_bounds(h_bp, r"(?:neck|head)")
            if hb is not None:
                _shift_bp_parts(h_bp, dx=(torso_front_x - 0.05) - hb[0], dz=(torso_top_z - 0.10) - hb[2])
        if w_bp and t_bp:
            wb = _station_bounds(w_bp)
            if wb is not None:
                torso_cx = 0.5 * (torso_lo_x + torso_front_x)
                _shift_bp_parts(w_bp, dx=torso_cx - 0.5 * (wb[0] + wb[3]), dz=(torso_top_z - 0.05) - wb[2])

    elif bs._is_botanical_tree_subject(name, name) or bs._is_botanical_tree_subject(name, archetype):
        tr_bp = by_id.get("roots_and_trunk")
        bg_bp = by_id.get("primary_boughs_and_twigs")
        lf_bp = by_id.get("foliage_leaf_sprays")
        trunk_top_z = 2.30
        if tr_bp:
            tb = _station_bounds(tr_bp)
            if tb is not None:
                _shift_bp_parts(tr_bp, dz=-tb[2])
                tb2 = _station_bounds(tr_bp)
                if tb2 is not None:
                    trunk_top_z = tb2[5]
        bough_top_z = trunk_top_z + 1.15
        if bg_bp:
            bb = _station_bounds(bg_bp)
            if bb is not None:
                if bb[2] > trunk_top_z - 0.15:
                    _shift_bp_parts(bg_bp, dz=(trunk_top_z - 0.35) - bb[2])
                elif bb[2] < trunk_top_z - 0.70:
                    _shift_bp_parts(bg_bp, dz=(trunk_top_z - 0.50) - bb[2])
                bb2 = _station_bounds(bg_bp)
                if bb2 is not None:
                    bough_top_z = bb2[5]
        if lf_bp:
            lb = _station_bounds(lf_bp)
            if lb is not None:
                min_crown_z = max(trunk_top_z - 0.10, bough_top_z - 1.15)
                if lb[2] > bough_top_z - 0.10:
                    _shift_bp_parts(lf_bp, dz=(bough_top_z - 0.30) - lb[2])
                elif lb[2] < min_crown_z:
                    _shift_bp_parts(lf_bp, dz=min_crown_z - lb[2])

    elif bs._is_vehicle_subject(name, name) or bs._is_vehicle_subject(name, archetype):
        if "hull_and_keel" in by_id or "cockpit_and_superstructure" in by_id:
            hull_bp = by_id.get("hull_and_keel")
            cockpit_bp = by_id.get("cockpit_and_superstructure")
            wing_bp = by_id.get("wings_and_thrusters")
            hull_top_z = 0.85
            hull_cz = 0.45
            if hull_bp:
                hb = _station_bounds(hull_bp)
                if hb is not None:
                    _shift_bp_parts(hull_bp, dz=-hb[2])
                    hb2 = _station_bounds(hull_bp)
                    if hb2 is not None:
                        hull_top_z = hb2[5]
                        hull_cz = 0.5 * (hb2[2] + hb2[5])
            if cockpit_bp:
                cb = _station_bounds(cockpit_bp)
                if cb is not None:
                    _shift_bp_parts(cockpit_bp, dz=(hull_top_z - 0.04) - cb[2])
            if wing_bp:
                wb = _station_bounds(wing_bp)
                if wb is not None:
                    _shift_bp_parts(wing_bp, dz=hull_cz - 0.5 * (wb[2] + wb[5]))
        elif any(by_id.get(k) for k in ("aero_chassis_and_body", "undertray_and_nose", "main_body_and_hood", "wheels_and_brakes")):
            w_bp = by_id.get("wheels_and_brakes") or by_id.get("wheels_and_axles")
            ut_bp = by_id.get("undertray_and_nose")
            body_bp = by_id.get("main_body_and_hood") or by_id.get("aero_chassis_and_body")
            fend_bp = by_id.get("fenders_and_doors")
            cab_bp = by_id.get("cabin_and_glass")
            trim_bp = by_id.get("aero_trim_and_lights")
            wheel_top_z = 0.68
            if w_bp:
                wb = _station_bounds(w_bp)
                if wb is not None:
                    _shift_bp_parts(w_bp, dz=-wb[2])
                    wb2 = _station_bounds(w_bp)
                    if wb2 is not None:
                        wheel_top_z = wb2[5]
            low_clear = round(min(0.09, max(0.055, 0.16 * wheel_top_z)), 3)
            ut_top_z = low_clear + 0.07
            if ut_bp:
                for p in (ut_bp.get("parts") or []):
                    if isinstance(p, dict) and re.search(r"(?:undertray|chassis)", str(p.get("name") or ""), re.I):
                        pbs = bs.part_world_boxes(p, 1.0)
                        if pbs and abs(pbs[0][0][2] - low_clear) > 0.04:
                            _shift_part_by(p, dz=low_clear - pbs[0][0][2], scale_g=1.0)
                ub = _station_bounds(ut_bp)
                if ub is not None:
                    if ub[2] < low_clear - 0.02 or ub[2] > low_clear + 0.15:
                        _shift_bp_parts(ut_bp, dz=low_clear - ub[2])
                    ub2 = _station_bounds(ut_bp)
                    if ub2 is not None:
                        ut_top_z = ub2[5]
            body_top_z = max(wheel_top_z * 1.05, ut_top_z + 0.25)
            if body_bp:
                bb = _station_bounds(body_bp)
                if bb is not None:
                    if bb[2] < low_clear - 0.01 or bb[2] > wheel_top_z * 0.55:
                        _shift_bp_parts(body_bp, dz=(low_clear + 0.05) - bb[2])
                    bb2 = _station_bounds(body_bp)
                    if bb2 is not None:
                        body_top_z = bb2[5]
            if fend_bp:
                fb = _station_bounds(fend_bp)
                if fb is not None:
                    if fb[2] < low_clear or fb[2] > wheel_top_z * 0.60:
                        _shift_bp_parts(fend_bp, dz=(low_clear + 0.06) - fb[2])
            if cab_bp:
                cb = _station_bounds(cab_bp)
                if cb is not None:
                    target_cab_lo = max(wheel_top_z * 0.85, body_top_z - 0.14)
                    if cb[2] < wheel_top_z * 0.65 or cb[2] > body_top_z + 0.04:
                        _shift_bp_parts(cab_bp, dz=target_cab_lo - cb[2])
            if trim_bp:
                tb = _station_bounds(trim_bp)
                if tb is not None and tb[2] < low_clear - 0.01:
                    _shift_bp_parts(trim_bp, dz=low_clear - tb[2])
        else:
            w_bp = by_id.get("wheels_and_axles")
            c_bp = by_id.get("chassis_and_bumpers")
            cab_bp = by_id.get("cabin_and_roof")
            hood_bp = by_id.get("front_hood_and_lights")
            wheel_top_z = 0.80
            if w_bp:
                wb = _station_bounds(w_bp)
                if wb is not None:
                    _shift_bp_parts(w_bp, dz=-wb[2])
                    wb2 = _station_bounds(w_bp)
                    if wb2 is not None:
                        wheel_top_z = wb2[5]
            chassis_top_z = wheel_top_z * 0.85
            if c_bp:
                cb = _station_bounds(c_bp)
                if cb is not None:
                    _shift_bp_parts(c_bp, dz=(wheel_top_z * 0.50) - cb[2])
                    cb2 = _station_bounds(c_bp)
                    if cb2 is not None:
                        chassis_top_z = cb2[5]
            cabin_front_x = 1.60
            if cab_bp:
                cbb = _station_bounds(cab_bp)
                if cbb is not None:
                    _shift_bp_parts(cab_bp, dz=(chassis_top_z - 0.04) - cbb[2])
                    cbb2 = _station_bounds(cab_bp)
                    if cbb2 is not None:
                        cabin_front_x = cbb2[3]
            if hood_bp:
                hb = _station_bounds(hood_bp)
                if hb is not None:
                    _shift_bp_parts(hood_bp, dx=(cabin_front_x - 0.05) - hb[0], dz=(chassis_top_z - 0.02) - hb[2])

    elif archetype == "architecture":
        fnd_bp = by_id.get("foundation_and_plinth")
        wall_bp = by_id.get("walls_and_gate")
        twr_bp = by_id.get("corner_towers")
        keep_bp = by_id.get("central_keep")
        plinth_top_z = 0.0
        if fnd_bp:
            fb = _station_bounds(fnd_bp)
            if fb is not None:
                _shift_bp_parts(fnd_bp, dz=-fb[2])
                fb2 = _station_bounds(fnd_bp)
                if fb2 is not None:
                    plinth_top_z = fb2[5]
        base_z = max(0.0, plinth_top_z - 0.05) if fnd_bp else 0.0
        for sbp in (wall_bp, twr_bp, keep_bp):
            if sbp:
                sb = _station_bounds(sbp)
                if sb is not None:
                    _shift_bp_parts(sbp, dz=base_z - sb[2])

    else:
        base_bp = by_id.get("base_support")
        body_bp = by_id.get("main_body")
        top_bp = by_id.get("upper_details")
        base_top_z = 0.0
        if base_bp:
            bb = _station_bounds(base_bp)
            if bb is not None:
                _shift_bp_parts(base_bp, dz=-bb[2])
                bb2 = _station_bounds(base_bp)
                if bb2 is not None:
                    base_top_z = bb2[5]
        body_top_z = base_top_z
        if body_bp:
            mb = _station_bounds(body_bp)
            if mb is not None:
                target_z = max(0.0, base_top_z - 0.03) if base_bp else 0.0
                _shift_bp_parts(body_bp, dz=target_z - mb[2])
                mb2 = _station_bounds(body_bp)
                if mb2 is not None:
                    body_top_z = mb2[5]
        if top_bp:
            tb = _station_bounds(top_bp)
            if tb is not None:
                target_z = max(0.0, body_top_z - 0.03) if (body_bp or base_bp) else 0.0
                _shift_bp_parts(top_bp, dz=target_z - tb[2])

    # Merge materials and parts cleanly across all stations
    merged_mats: dict[str, Any] = {}
    merged_parts: list[dict[str, Any]] = []
    used_part_names: set[str] = set()

    for res in station_results:
        sid = str((res.get("station") or {}).get("id") or "part")
        bp = by_id.get(sid)
        if not bp:
            continue
        mat_remap: dict[str, str] = {}
        for mname, mspec in (bp.get("materials") or {}).items():
            target_m = mname
            if target_m in merged_mats and merged_mats[target_m] != mspec:
                target_m = f"{mname}_{sid}"
            merged_mats[target_m] = mspec
            mat_remap[mname] = target_m
        for p in bp.get("parts") or []:
            if not isinstance(p, dict):
                continue
            pc = json.loads(json.dumps(p))
            pnm = str(pc.get("name") or "part")
            if pnm.lower() in used_part_names:
                pnm = f"{pnm}_{sid}"
            used_part_names.add(pnm.lower())
            pc["name"] = pnm
            if pc.get("material") in mat_remap:
                pc["material"] = mat_remap[pc["material"]]
            merged_parts.append(pc)

    joined = {
        "version": 1,
        "asset": {
            "name": bs.slugify_asset(name),
            "category": archetype,
            "ground_z": 0.0,
            "scale": 1.0,
        },
        "materials": merged_mats,
        "parts": merged_parts,
    }
    norm = bs.normalize_blueprint_dict(joined, name=name, archetype=archetype)
    repaired, repair_log, _status = sr.repair_blueprint(norm, max_rounds=8, max_actions_per_round=32)
    bs.enforce_character_readability_and_contrast(repaired, name=name, archetype=archetype)
    return repaired, repair_log


def run_assembly_line(
    *,
    name: str,
    slug: str,
    archetype: str,
    brief: str,
    design_spec: dict[str, Any],
    skill_lessons: str,
    ordered_attempts: list[Any],
    active_pool: list[Any],
    local_pool: list[Any],
    repo_root: Path,
    tri_budget: int | None = None,
    max_station_tries: int = 3,
) -> dict[str, Any]:
    """Run all component stations in parallel (cloud) or sequentially (local CPU) and assemble."""
    stations = plan_assembly_stations(name, archetype, brief, design_spec)
    kit_bin = bs.find_kit_binary(repo_root)
    skin_palette = design_spec.get("skin_and_tone") or {}

    has_healthy_cloud = any(
        getattr(providers, "is_model_healthy", lambda _m: True)(m)
        and getattr(m, "provider", None)
        and providers.judge_vision.is_remote_endpoint(m.provider.base_url)
        for m in active_pool
    )
    max_workers = min(6, len(stations)) if has_healthy_cloud else 1
    station_names = [s["id"] for s in stations]
    print(
        f"[assembly:{slug}] dispatching {len(stations)} station(s) "
        f"({'parallel x' + str(max_workers) if max_workers > 1 else 'sequential local'}): {station_names}"
    )

    results_by_idx: dict[int, dict[str, Any]] = {}
    if max_workers <= 1:
        for idx, st in enumerate(stations):
            results_by_idx[idx] = _run_station_worker(
                st, idx,
                name=name, slug=slug, archetype=archetype, brief=brief,
                design_spec=design_spec, skin_palette=skin_palette,
                skill_lessons=skill_lessons,
                ordered_attempts=ordered_attempts, active_pool=active_pool,
                local_pool=local_pool, kit_bin=kit_bin,
                tri_budget=tri_budget, max_station_tries=max_station_tries,
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    _run_station_worker,
                    st, idx,
                    name=name, slug=slug, archetype=archetype, brief=brief,
                    design_spec=design_spec, skin_palette=skin_palette,
                    skill_lessons=skill_lessons,
                    ordered_attempts=ordered_attempts, active_pool=active_pool,
                    local_pool=local_pool, kit_bin=kit_bin,
                    tri_budget=tri_budget, max_station_tries=max_station_tries,
                ): idx
                for idx, st in enumerate(stations)
            }
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                try:
                    results_by_idx[idx] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    results_by_idx[idx] = {
                        "station": stations[idx],
                        "ok": False,
                        "blueprint": None,
                        "critic": {},
                        "error": f"{type(exc).__name__}: {exc}",
                        "attempts": [],
                    }

    ordered_results = [results_by_idx[i] for i in range(len(stations))]
    passed_count = sum(1 for r in ordered_results if r.get("ok"))
    failed_stations = [r["station"]["id"] for r in ordered_results if not r.get("ok")]

    if passed_count == 0 or not any(isinstance(r.get("blueprint"), dict) and r["blueprint"].get("parts") for r in ordered_results):
        return {
            "ok": False,
            "blueprint": None,
            "passed": passed_count,
            "total": len(stations),
            "failed_stations": failed_stations,
            "station_results": ordered_results,
            "repair_log": [],
        }

    assembled_bp, repair_log = assemble_stations(name, archetype, ordered_results)
    remaining_audit = bs.audit_blueprint_structure(assembled_bp)
    optional_sids = ("props_and_accessories", "wings_and_crest", "aero_trim_and_lights", "fenders_and_doors")
    core_failed = [sid for sid in failed_stations if sid not in optional_sids]
    all_ok = (passed_count == len(stations)) and not remaining_audit
    min_usable = max(2, len(stations) - 2) if len(stations) >= 5 else max(1, len(stations) - 1)
    print(
        f"[assembly:{slug}] joined {passed_count}/{len(stations)} station(s) -> "
        f"{len(assembled_bp.get('parts') or [])} part(s), {len(assembled_bp.get('materials') or {})} material(s), "
        f"remaining_audit={len(remaining_audit)}"
    )
    return {
        "ok": all_ok,
        "partial_usable": (passed_count >= min_usable) and not core_failed and not remaining_audit,
        "blueprint": assembled_bp,
        "passed": passed_count,
        "total": len(stations),
        "failed_stations": failed_stations,
        "remaining_audit": remaining_audit,
        "station_results": ordered_results,
        "repair_log": repair_log,
    }


_STATION_FEEDBACK_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("roots_and_trunk", ("trunk", "root", "bark", "buttress", "flared")),
    ("primary_boughs_and_twigs", ("bough", "branch", "limb", "twig", "fork")),
    ("foliage_leaf_sprays", ("leaf", "leaves", "foliage", "canopy", "crown", "needle", "blossom")),
    ("mud_and_ground", ("mud", "puddle", "mound", "dirt", "soil", "splash", "ground")),
    ("seated_legs_and_pelvis", ("pelvis", "diaper", "thigh", "shin", "foot", "feet", "leg", "knee")),
    ("baby_torso_and_arms", ("torso", "belly", "chest", "arm", "hand", "shoulder", "wrist", "elbow")),
    ("baby_head_and_face", ("head", "face", "cheek", "eye", "nose", "mouth", "ear", "hair", "neck")),
    ("head_and_headwear", ("head", "face", "eye", "nose", "mouth", "hat", "brim", "cone", "crown", "helmet", "visor", "horn", "ear", "neck")),
    ("props_and_accessories", ("broom", "staff", "wand", "sword", "shield", "lantern", "torch", "cloak", "cape", "quiver", "backpack", "prop", "held")),
    ("arms_and_hands", ("arm", "shoulder", "elbow", "forearm", "hand", "wrist", "grip")),
    ("legs_and_feet", ("leg", "thigh", "shin", "knee", "foot", "feet", "boot", "shoe")),
    ("torso_and_skirt", ("torso", "chest", "bodice", "waist", "belt", "skirt", "dress", "robe", "pelvis", "coat", "jacket")),
    ("front_legs", ("front leg", "front paw", "foreleg", "front hoof")),
    ("rear_legs", ("rear leg", "hind", "back leg", "rear paw", "rear hoof")),
    ("torso_and_tail", ("torso", "body", "belly", "back", "tail", "saddle")),
    ("head_and_neck", ("head", "snout", "muzzle", "jaw", "ear", "neck", "mane", "antler", "horn")),
    ("wings_and_crest", ("wing", "crest", "fin", "feather")),
    ("wheels_and_brakes", ("wheel", "tire", "brake", "caliper", "rim")),
    ("undertray_and_nose", ("undertray", "chassis", "nose", "wedge", "stance", "clearance")),
    ("main_body_and_hood", ("body", "hood", "bonnet", "paint", "clearcoat", "silhouette")),
    ("fenders_and_doors", ("fender", "haunch", "door", "intake", "flared")),
    ("cabin_and_glass", ("cabin", "canopy", "roof", "fastback", "windshield", "glass")),
    ("aero_trim_and_lights", ("splitter", "spoiler", "wing", "diffuser", "headlight", "taillight", "grille", "light")),
    ("wheels_and_axles", ("wheel", "tire", "axle", "rim")),
    ("chassis_and_bumpers", ("chassis", "frame", "bumper", "body", "bed")),
    ("cabin_and_roof", ("cabin", "roof", "windshield", "window", "door")),
    ("front_hood_and_lights", ("hood", "grille", "headlight", "nose")),
    ("hull_and_keel", ("hull", "fuselage", "keel", "bow", "stern")),
    ("cockpit_and_superstructure", ("cockpit", "canopy", "bridge", "turret", "cabin")),
    ("wings_and_thrusters", ("wing", "thruster", "engine", "fin", "nacelle")),
    ("foundation_and_plinth", ("foundation", "plinth", "base", "step")),
    ("walls_and_gate", ("wall", "gate", "arch", "door")),
    ("corner_towers", ("tower", "turret", "battlement")),
    ("central_keep", ("keep", "spire", "roof", "dome")),
    ("base_support", ("base", "pedestal", "plinth", "foot")),
    ("main_body", ("body", "stem", "trunk", "shaft", "hull")),
    ("upper_details", ("top", "crown", "rim", "cap", "lid", "finial")),
]


def _pick_stations_from_feedback(
    station_results: list[dict[str, Any]],
    missed_points: list[dict[str, Any]],
    guidance: list[str] | None,
    archetype: str,
) -> list[int]:
    """Identify which station indices need re-generation for Stage-5 visual misses."""
    blob = " ".join(
        [str(m.get("question") or "") + " " + str(m.get("category") or "") for m in (missed_points or [])]
        + [str(g or "") for g in (guidance or [])]
    ).lower()
    sid_to_idx = {
        str((res.get("station") or {}).get("id") or ""): i
        for i, res in enumerate(station_results)
    }
    picked: list[int] = []
    for sid, kws in _STATION_FEEDBACK_KEYWORDS:
        if sid in sid_to_idx and any(kw in blob for kw in kws):
            idx = sid_to_idx[sid]
            if idx not in picked:
                picked.append(idx)
    if not picked:
        # Broad silhouette miss: focus on the highest-impact visible stations for the archetype
        defaults = {
            "biped": ("head_and_headwear", "torso_and_skirt", "props_and_accessories"),
            "quadruped": ("head_and_neck", "torso_and_tail", "wings_and_crest"),
            "vehicle": ("main_body_and_hood", "cabin_and_glass", "fenders_and_doors", "undertray_and_nose", "aero_trim_and_lights", "aero_chassis_and_body", "cabin_and_roof", "chassis_and_bumpers", "hull_and_keel", "wings_and_thrusters"),
            "architecture": ("central_keep", "corner_towers", "walls_and_gate"),
        }.get(archetype, ("upper_details", "main_body"))
        for sid in defaults:
            if sid in sid_to_idx and sid_to_idx[sid] not in picked:
                picked.append(sid_to_idx[sid])
        if not picked and station_results:
            picked = [0]
    return picked[:3]


def repair_stations_for_feedback(
    *,
    name: str,
    slug: str,
    archetype: str,
    brief: str,
    design_spec: dict[str, Any],
    station_results: list[dict[str, Any]],
    missed_points: list[dict[str, Any]],
    guidance: list[str] | None,
    miss_summary: str,
    skill_lessons: str,
    ordered_attempts: list[Any],
    active_pool: list[Any],
    local_pool: list[Any],
    repo_root: Path,
    tri_budget: int | None = None,
    max_station_tries: int = 2,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[str]]:
    """Surgically re-run only Stage-5 missed stations and re-weld with passing stations."""
    if not station_results:
        return None, station_results, []
    target_indices = _pick_stations_from_feedback(station_results, missed_points, guidance, archetype)
    if not target_indices:
        return None, station_results, []
    kit_bin = bs.find_kit_binary(repo_root)
    skin_palette = design_spec.get("skin_and_tone") or {}
    planned_map = {s["id"]: s for s in plan_assembly_stations(name, archetype, brief, design_spec)}
    updated = list(station_results)
    repaired_ids: list[str] = []
    for idx in target_indices:
        cur = updated[idx]
        raw_st = dict(cur.get("station") or {})
        sid0 = str(raw_st.get("id") or f"station_{idx}")
        st = {**planned_map.get(sid0, {}), **raw_st}
        sid = str(st.get("id") or f"station_{idx}")
        repaired_ids.append(sid)
        res = _run_station_worker(
            st,
            idx,
            name=name,
            slug=slug,
            archetype=archetype,
            brief=brief,
            design_spec=design_spec,
            skin_palette=skin_palette,
            skill_lessons=skill_lessons + (f"\nVisual feedback to fix in {sid}: {miss_summary}" if miss_summary else ""),
            ordered_attempts=ordered_attempts,
            active_pool=active_pool,
            local_pool=local_pool,
            kit_bin=kit_bin,
            tri_budget=tri_budget,
            max_station_tries=max_station_tries,
        )
        if res.get("ok") and isinstance(res.get("blueprint"), dict) and res["blueprint"].get("parts"):
            updated[idx] = res
    if not any(updated[i] is not station_results[i] for i in target_indices):
        return None, station_results, repaired_ids
    assembled_bp, _rlog = assemble_stations(name, archetype, updated)
    return assembled_bp, updated, repaired_ids
