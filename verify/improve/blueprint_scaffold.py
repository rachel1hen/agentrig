#!/usr/bin/env python3
"""Auto-scaffold any brand-new sculpted PBR 3D asset into a gate-ready AgentRig recipe.

Given any natural-language asset name (e.g. ``Cat``, ``Dragon``, ``Medieval Castle``,
``Cyberpunk Samurai``) and an optional brief:
  1. Classifies the asset archetype (``biped``, ``quadruped``, ``architecture``, ``prop_creature``).
  2. Prompts the configured LLM using AgentRig's distilled ``SKILL.md`` + ``agentrig-kit``
     compact YAML Blueprint schema or neural 3D synthesis.
  3. Deterministically normalizes and sanitizes the YAML Blueprint (resolving material synonyms
     onto ``agentrig-kit``'s 20 procedural PBR presets, normalizing alias keys, clamping bounds,
     and deduplicating part names).
  4. Verifies the generated ``direct_mesh`` asset cleanly via ``agentrig-kit`` and ``run_pipeline.py``.
     sculpted mesh's actual bounding box), ``manifest.yml`` with tailored vision-judge checks,
     and ``improve.yml`` ready for multi-round vision-critic hill-climbing.
  5. Verifies the scaffold with ``agentrig-kit sculpt`` + ``agentrig-kit critic`` (and full
     ``verify/run_pipeline.py --no-judge`` when the BoneDry engine is present), running up to
     ``max_repairs`` targeted repair retries across text models on failure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import providers  # noqa: E402
import rewrite  # noqa: E402
import rig_styles  # noqa: E402
import skill_3d_memory  # noqa: E402
import skill_state  # noqa: E402

CANONICAL_PRESETS: tuple[str, ...] = (
    "forged_steel",
    "brushed_titanium",
    "blackened_steel",
    "gilded_gold",
    "chainmail",
    "stitched_leather",
    "matte_rubber",
    "woven_cloth",
    "cream_tabard",
    "polished_wood",
    "tree_bark",
    "carved_stone",
    "ceramic_gloss",
    "skin_warm",
    "emissive_accent",
    "fur_coat",
    "scales_chitin",
    "foliage_leaf",
    "bone_horn",
    "brick_masonry",
    "roof_slate",
    "translucent_leaf",
    "cloth_banner",
    "moat_water",
    "translucent_crystal",
)

_PRESET_SET = set(CANONICAL_PRESETS)

_ARCHETYPE_DEFAULT_PRESET: dict[str, str] = {
    "quadruped": "fur_coat",
    "biped": "forged_steel",
    "architecture": "carved_stone",
    "prop_creature": "scales_chitin",
}

_ARCH_WORDS = (
    "castle", "fortress", "tower", "keep", "cathedral", "church", "temple",
    "house", "cabin", "cottage", "tavern", "mansion", "bridge", "gate",
    "gatehouse", "arch", "wall", "ruin", "ruins", "dungeon", "pyramid",
    "shrine", "pagoda", "lighthouse", "windmill", "barn", "citadel",
    "palace", "village", "building", "hall", "monument", "fountain", "well",
    "chapel", "abbey", "observatory", "bastion", "watchtower",
)

_QUADRUPED_WORDS = (
    "cat", "kitten", "feline", "lion", "tiger", "panther", "leopard", "cheetah",
    "dog", "puppy", "wolf", "fox", "hound", "corgi", "husky", "horse", "pony",
    "stallion", "mare", "unicorn", "pegasus", "deer", "stag", "elk", "moose",
    "bear", "boar", "bull", "cow", "ox", "goat", "sheep", "ram", "rabbit",
    "bunny", "hare", "squirrel", "quadruped", "elephant", "rhino", "hippo",
    "camel", "donkey", "zebra", "giraffe", "pig", "otter", "badger", "lynx",
    "cougar", "jaguar", "hyena", "coyote", "alpaca", "llama",
)

_BIPED_WORDS = (
    "knight", "samurai", "cowboy", "soldier", "warrior", "wizard", "mage",
    "archer", "pirate", "ninja", "assassin", "astronaut", "robot", "android",
    "mech", "humanoid", "biped", "elf", "dwarf", "orc", "goblin", "skeleton",
    "zombie", "hero", "villain", "king", "queen", "guard", "ranger", "paladin",
    "monk", "cleric", "rogue", "character", "person", "man", "woman", "girl",
    "boy", "barbarian", "gladiator", "viking", "spartan", "cyborg", "trooper",
    "pilot", "hunter", "witch", "sorcerer", "sentinel", "golem", "statue", "baby", "toddler", "infant", "child", "kid",
)

_ARCH_RE = re.compile(r"\b(?:" + "|".join(_ARCH_WORDS) + r")s?\b", re.IGNORECASE)
_QUAD_RE = re.compile(r"\b(?:" + "|".join(_QUADRUPED_WORDS) + r")s?\b", re.IGNORECASE)
_BIPED_RE = re.compile(r"\b(?:" + "|".join(_BIPED_WORDS) + r")s?\b", re.IGNORECASE)

_VEHICLE_WORDS = (
    "bus", "school_bus", "car", "sedan", "truck", "pickup", "van", "suv",
    "lamborghini", "ferrari", "porsche", "bugatti", "mclaren", "aston_martin",
    "corvette", "supercar", "hypercar", "sports_car", "coupe", "roadster", "race_car", "f1",
    "taxi", "ambulance", "firetruck", "fire_truck", "train", "locomotive",
    "tram", "trolley", "tractor", "tank", "jeep", "wagon", "carriage", "cart",
    "motorcycle", "motorbike", "bicycle", "scooter", "airplane", "plane", "jet",
    "helicopter", "spaceship", "starship", "rocket", "boat", "ship", "yacht",
    "submarine", "rover", "vehicle",
)
_VEHICLE_RE = re.compile(r"\b(?:" + "|".join(_VEHICLE_WORDS) + r")(?:es|s)?\b", re.IGNORECASE)


_GEOM_PLANE_RE = re.compile(
    r"\b(?:ground|base|floor|reference|xy|xz|yz|shadow|clip|image|focal|mid|midline|support|build)\s+planes?\b",
    re.IGNORECASE,
)


def _strip_injected_brief_annotations(brief: str) -> str:
    """Remove retry failure lessons and internal Hybrid TripoSR tags before subject classification."""
    s = str(brief or "")
    s = re.split(r"(?:—\s*|\b)CRITICAL FIXES LEARNED FROM PREVIOUS FAILED GENERATION:", s, maxsplit=1, flags=re.IGNORECASE)[0]
    s = re.sub(r"\[Hybrid TripoSR[^\]]*\]", " ", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


_BUST_HEAD_RE = re.compile(
    r"\b(?:medusa|medussa|gorgon|bust|head|face|portrait|mask|helmet|skull|crown|statue[\s_]+head|trophy[\s_]+head)\b",
    re.I,
)
_FULL_BODY_EXCLUDE_RE = re.compile(
    r"\b(?:full[\s_]+body|standing[\s_]+figure|warrior|knight|soldier|dancer|runner|walker|"
    r"quadruped|dragon|horse|dog|cat|wolf|lion|bear|car|truck|bus|castle|tower|tree)\b",
    re.I,
)


def _is_bust_head_subject(name: str, brief: str = "") -> bool:
    clean_name = str(name or "").replace("_", " ").strip()
    clean_brief = _strip_injected_brief_annotations(brief).replace("_", " ").strip()
    if _FULL_BODY_EXCLUDE_RE.search(clean_name) or _VEHICLE_RE.search(clean_name) or _ARCH_RE.search(clean_name):
        return False
    if _BUST_HEAD_RE.search(clean_name):
        return True
    if _FULL_BODY_EXCLUDE_RE.search(clean_brief):
        return False
    return bool(_BUST_HEAD_RE.search(clean_brief))


def _clean_judge_question_text(qtxt: str) -> str:
    """Strip nested reference-annotation brackets before any truncation so questions stay well-formed."""
    s = str(qtxt or "")
    for tag in ("Reference guidance", "STRICT REFERENCE FIDELITY", "Reference visual reading", "Hybrid TripoSR"):
        s = re.sub(rf"\[{re.escape(tag)}[^\]]*\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\(\s*\)", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


_GROUNDED_PLAY_SUBJECT_RE = re.compile(
    r"\b(?:baby|toddler|infant|crawling|sitting|seated|kneeling|crouching|squatting|"
    r"playing\s+(?:with|in)\s+mud|sandbox|mud\s+puddle)\b",
    re.I,
)
_HARD_SURFACE_OPT_RE = re.compile(
    r"\b(?:robot|mech|android|cyborg|golem|minecraft|voxel|crate|chest|cabinet|table|chair|desk|"
    r"house|castle|fortress|tower|building|bridge|car|lamborghini|ferrari|porsche|supercar|"
    r"hypercar|sports_car|coupe|roadster|race_car|bus|truck|van|tank|train|ship|boat|plane)\b",
    re.I,
)
_SPORTS_CAR_RE = re.compile(
    r"\b(?:lamborghini|ferrari|porsche|bugatti|mclaren|aston_martin|corvette|"
    r"supercar|hypercar|sports[_\s]+car|coupe|roadster|race[_\s]+car|f1|aventador|huracan|revuelto)\b",
    re.I,
)


def _is_sports_car_subject(name: str, brief: str = "") -> bool:
    blob = f"{name} {_strip_injected_brief_annotations(brief)}".replace("_", " ").strip()
    return bool(_SPORTS_CAR_RE.search(blob))

_BOTANICAL_TREE_RE = re.compile(
    r"\b(?:tree|oak|pine|maple|birch|willow|sakura|cherry[\s_]+blossom|cherry[\s_]+tree|"
    r"redwood|sequoia|cedar|spruce|fir|cypress|palm[\s_]+tree|palm|banyan|bonsai|"
    r"sapling|baobab|ash[\s_]+tree|elm|aspen|apple[\s_]+tree|olive[\s_]+tree)\b",
    re.I,
)
_NON_BOTANICAL_TREE_RE = re.compile(
    r"\b(?:treehouse|tree[\s_]+house|cat[\s_]+tree|shoe[\s_]+tree|family[\s_]+tree|"
    r"skill[\s_]+tree|tech[\s_]+tree|decision[\s_]+tree|binary[\s_]+tree)\b",
    re.I,
)


def _is_botanical_tree_subject(name: str, brief: str = "") -> bool:
    clean_name = str(name or "").replace("_", " ").strip()
    clean_brief = _strip_injected_brief_annotations(brief).replace("_", " ").strip()
    blob = f"{clean_name} {clean_brief}".strip()
    if _NON_BOTANICAL_TREE_RE.search(blob):
        return False
    if _ARCH_RE.search(clean_name) or _QUAD_RE.search(clean_name) or _BIPED_RE.search(clean_name) or _VEHICLE_RE.search(clean_name):
        return False
    return bool(_BOTANICAL_TREE_RE.search(blob))


def _infer_leaf_style(name: str, brief: str = "") -> str:
    blob = f"{name} {brief}".lower()
    if re.search(r"\b(?:pine|spruce|fir|cedar|cypress|conifer|evergreen|redwood|sequoia)\b", blob):
        return "needle"
    if re.search(r"\b(?:willow|olive|bamboo|palm)\b", blob):
        return "lanceolate"
    if re.search(r"\b(?:cherry|sakura|blossom|peach|plum)\b", blob):
        return "blossom"
    return "broadleaf"



def _is_grounded_play_or_baby(name: str, brief: str = "") -> bool:
    clean_name = str(name or "").replace("_", " ").strip()
    clean_brief = _strip_injected_brief_annotations(brief).replace("_", " ").strip()
    blob = f"{clean_name} {clean_brief}".strip()
    return bool(_GROUNDED_PLAY_SUBJECT_RE.search(blob)) and not _VEHICLE_RE.search(blob)


def _is_vehicle_subject(name: str, brief: str = "") -> bool:
    clean_name = str(name or "").replace("_", " ").strip()
    if _VEHICLE_RE.search(clean_name):
        return True
    # Never override explicit character/creature/building subjects from stray brief words (e.g. "ground plane")
    clean_brief = _strip_injected_brief_annotations(brief).replace("_", " ").strip()
    if _ARCH_RE.search(clean_name) or _QUAD_RE.search(clean_name) or _BIPED_RE.search(clean_name):
        return False
    filtered_brief = _GEOM_PLANE_RE.sub(" ", clean_brief)
    blob = f"{clean_name} {filtered_brief}".strip()
    return bool(_VEHICLE_RE.search(blob))


def slugify_asset(raw: str) -> str:
    """Turn any user asset name (e.g. 'Medieval Castle', 'Cat', 'cat/v1') into a clean recipe slug."""
    s = str(raw or "").strip()
    if "/" in s:
        head, _, tail = s.partition("/")
        if re.fullmatch(r"v\d+", tail.strip(), flags=re.IGNORECASE):
            s = head
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.lower()).strip("_")
    s = re.sub(r"_+", "_", s)
    if not s:
        return "asset"
    if s[0].isdigit():
        s = f"asset_{s}"
    return s[:40]


def classify_archetype(name: str, brief: str = "") -> str:
    """Classify an asset request into one of: architecture, quadruped, biped, prop_creature."""
    primary = f"{name}".strip()
    clean_brief = _strip_injected_brief_annotations(brief)
    combined = f"{name} {clean_brief}".strip()
    # Check title first so e.g. 'Dragon Castle' -> architecture, 'Cat' -> quadruped,
    # 'Knight on Horse' -> biped unless clearly quadruped.
    if _ARCH_RE.search(primary):
        return "architecture"
    if _QUAD_RE.search(primary):
        return "quadruped"
    if _BIPED_RE.search(primary):
        return "biped"
    # Fall back to full clean brief text.
    if _ARCH_RE.search(combined):
        return "architecture"
    if _QUAD_RE.search(combined):
        return "quadruped"
    if _BIPED_RE.search(combined):
        return "biped"
    return "prop_creature"


def resolve_preset_name(raw: str, *, archetype: str = "prop_creature") -> str:
    """Map any preset name or LLM synonym onto one of agentrig-kit's 20 canonical PBR presets."""
    key = re.sub(r"[-\s]+", "_", str(raw or "").strip().lower())
    if key in _PRESET_SET:
        return key
    rules: tuple[tuple[tuple[str, ...], str], ...] = (
        (("emissive", "glow", "neon", "plasma", "magic", "laser", "energy", "lantern", "fire", "flame", "headlight", "taillight", "led"), "emissive_accent"),
        (("translucent_leaf", "petal", "blossom", "sakura", "flower", "subsurface_leaf"), "translucent_leaf"),
        (("moat", "water", "pond", "river", "lagoon", "fountain_water"), "moat_water"),
        (("stained_glass", "translucent_crystal", "arcane_crystal"), "translucent_crystal"),
        (("cloth_banner", "banner", "tapestry", "pennant"), "cloth_banner"),
        (("ceramic", "porcelain", "glass", "windshield", "clearcoat", "lacquer", "enamel", "gloss", "paint", "body_paint", "eye", "gem", "crystal", "window"), "ceramic_gloss"),
        (("fur", "pelt", "mane", "whisker", "fleece", "wool", "feather", "plume", "hair", "coat", "tabby", "calico", "tuxedo", "fluff"), "fur_coat"),
        (("scale", "chitin", "dragon", "reptile", "carapace", "shell", "lizard", "serpent", "wyvern"), "scales_chitin"),
        (("leaf", "leaves", "foliage", "moss", "grass", "vine", "bush", "canopy", "fern", "ivy", "plant", "hedge"), "foliage_leaf"),
        (("bone", "horn", "ivory", "claw", "hoof", "tooth", "teeth", "fang", "antler", "tusk", "beak", "skull"), "bone_horn"),
        (("brick", "terracotta", "cobble", "masonry"), "brick_masonry"),
        (("slate", "shingle", "roof", "thatch", "tile"), "roof_slate"),
        (("stone", "rock", "granite", "marble", "limestone", "concrete", "plaster", "castle", "wall", "flagstone", "pillar"), "carved_stone"),
        (("bark", "trunk", "bough", "twig", "branch", "root"), "tree_bark"),
        (("wood", "oak", "timber", "pine", "plank", "log", "mahogany", "walnut", "bamboo"), "polished_wood"),
        (("chain", "mail", "mesh_metal"), "chainmail"),
        (("gold", "brass", "bronze", "copper", "gilded", "crown", "amber", "bell"), "gilded_gold"),
        (("black", "dark_iron", "gunmetal", "obsidian", "charcoal", "wrought", "cast_iron", "iron_bar"), "blackened_steel"),
        (("titanium", "aluminum", "brushed", "chrome", "silver", "alloy", "mech", "hull"), "brushed_titanium"),
        (("steel", "iron", "metal", "armor", "plate", "blade", "sword", "steel"), "forged_steel"),
        (("leather", "hide", "suede", "saddle", "strap", "belt", "boot", "harness", "bridle", "collar"), "stitched_leather"),
        (("rubber", "tire", "tread", "grip", "vinyl", "matte_dark", "paw_pad", "nose", "pad"), "matte_rubber"),
        (("tabard", "parchment", "cream", "canvas", "linen", "sail", "white_fur"), "cream_tabard"),
        (("straw", "bristle", "broom", "reed", "hay"), "cream_tabard"),
        (("cloth", "fabric", "silk", "velvet", "cape", "cloak", "banner", "robe", "tunic", "ribbon", "flag", "hat", "brim", "skirt", "felt", "dress", "sleeve", "headwear"), "woven_cloth"),
        (("skin", "flesh", "face", "hand", "pink_ear", "inner_ear"), "skin_warm"),
    )
    boundary_tokens = ("face", "hand", "pad", "bell", "eye", "gem", "flag", "hat", "brim", "coat", "hull", "mail", "log")
    for tokens, target in rules:
        for tok in tokens:
            if tok in boundary_tokens:
                if re.search(rf"(?:^|_){re.escape(tok)}s?(?:_|$)", key):
                    return target
            elif tok in key:
                return target
    return _ARCHETYPE_DEFAULT_PRESET.get(archetype, "carved_stone")


def _as_float(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _as_vec3(val: Any, default: tuple[float, float, float]) -> list[float]:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return [round(_as_float(val[i], default[i]), 5) for i in range(3)]
    return [float(default[0]), float(default[1]), float(default[2])]


def _as_rgb(val: Any) -> list[float] | None:
    if not isinstance(val, (list, tuple)) or len(val) < 3:
        return None
    out = [max(0.0, min(1.0, _as_float(val[i], 0.5))) for i in range(3)]
    # Auto-convert 0..255 RGB triples if an LLM emitted byte colors
    if any(_as_float(val[i], 0.0) > 1.5 for i in range(3)):
        out = [max(0.0, min(1.0, _as_float(val[i], 128.0) / 255.0)) for i in range(3)]
    return [round(c, 4) for c in out]


def _clean_part_name(raw: str, idx: int) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_")
    return s or f"part_{idx + 1}"


#: Primitive aliases the normaliser rewrites. The geometry estimator has to resolve them
#: too: a blueprint that has not been normalised yet (a rescued LLM reply, a test fixture)
#: would otherwise be measured with the wrong primitive.
_PRIMITIVE_ALIASES = {
    "box": "beveled_box",
    "cube": "beveled_box",
    "bevel_box": "beveled_box",
    "beveledbox": "beveled_box",
    "cylinder": "capsule",
    "cyl": "capsule",
    "tube": "capsule",
    "ellipsoid": "sphere",
    "ball": "sphere",
    "orb": "sphere",
    "prism": "cone",
    "pyramid": "cone",
    "ring": "torus",
    "disc": "cone",
    "disk": "cone",
    "poly": "extrude_poly",
    "extrude": "extrude_poly",
    "polygon": "extrude_poly",
    "branch": "botanical_branch",
    "tree_branch": "botanical_branch",
    "trunk_branch": "botanical_branch",
    "foliage_cluster": "leaf_spray",
    "leaf_cluster": "leaf_spray",
    "canopy_spray": "leaf_spray",
    "foliage_spray": "leaf_spray",
}


def normalize_blueprint_dict(
    doc: dict[str, Any],
    *,
    name: str,
    archetype: str = "prop_creature",
    ground_to_floor: bool = True,
) -> dict[str, Any]:
    """Deterministically normalize an LLM-authored Blueprint YAML dict so agentrig-kit accepts it cleanly."""
    if isinstance(doc, dict):
        doc, _compiled_joints = rig_styles.compile_joint_blueprint(doc)
    slug = slugify_asset(name)
    asset_in = doc.get("asset") if isinstance(doc.get("asset"), dict) else {}
    cat_map = {
        "biped": "biped",
        "quadruped": "quadruped",
        "architecture": "architecture",
        "prop_creature": "creature",
    }
    raw_cat = str(asset_in.get("category") or cat_map.get(archetype, "prop")).strip().lower()
    asset_out = {
        "name": slugify_asset(str(asset_in.get("name") or slug)),
        "category": raw_cat or cat_map.get(archetype, "prop"),
        "ground_z": round(_as_float(asset_in.get("ground_z"), 0.0), 4),
        "scale": round(max(0.05, _as_float(asset_in.get("scale"), 1.0)), 4),
    }

    # --- Materials ---
    raw_mats = doc.get("materials") if isinstance(doc.get("materials"), dict) else {}
    mats_out: dict[str, dict[str, Any]] = {}
    for mkey, mval in raw_mats.items():
        clean_k = re.sub(r"[^a-zA-Z0-9_]+", "_", str(mkey).strip()).strip("_") or "default"
        if isinstance(mval, str):
            spec_in: dict[str, Any] = {"preset": mval}
        elif isinstance(mval, dict):
            spec_in = mval
        else:
            spec_in = {}
        preset_hint = str(spec_in.get("preset") or clean_k)
        spec_out: dict[str, Any] = {
            "preset": resolve_preset_name(preset_hint, archetype=archetype),
        }
        tint = _as_rgb(spec_in.get("tint") or spec_in.get("color") or spec_in.get("albedo"))
        if tint is not None:
            if spec_out["preset"] in ("matte_rubber", "dark_leather") and max(tint) < 0.13:
                tint = [0.16, 0.165, 0.185]
            elif (
                spec_out["preset"] in ("woven_cloth", "stitched_leather", "fur_coat", "fur_warm", "fur_coarse", "polished_wood", "carved_stone")
                and not any(tok in clean_k for tok in ("pupil", "iris", "shadow_hole", "void"))
                and max(tint) < 0.22
            ):
                mval = max(tint)
                if mval > 0.01:
                    scale_t = 0.24 / mval
                    tint = [round(min(1.0, max(0.08, c * scale_t)), 4) for c in tint]
                else:
                    tint = [0.22, 0.22, 0.25]
            elif _is_vehicle_subject(name, "") and spec_out["preset"] == "ceramic_gloss" and any(
                k in clean_k for k in ("glass", "window", "windshield", "visor", "ceramic")
            ) and max(tint) < 0.30:
                tint = [max(tint[0], 0.24), max(tint[1], 0.40), max(tint[2], 0.56)]
            spec_out["tint"] = tint
        if _is_vehicle_subject(name, "") and re.search(r"(?:body|paint|lacquer|clearcoat|hood|fender|roof|door|panel|spoiler|shell|chassis_paint|car)", clean_k, re.I) and not re.search(r"(?:glass|window|windshield|rubber|tire|brake|caliper|alloy|rim|chrome|steel|carbon)", clean_k, re.I):
            spec_out["preset"] = "ceramic_gloss"
            if spec_in.get("roughness") is None:
                spec_out["roughness"] = 0.14
            if spec_in.get("wear") is None:
                spec_out["wear"] = 0.02
        if spec_in.get("roughness") is not None:
            rval = max(0.04, min(1.0, _as_float(spec_in["roughness"], 0.65)))
            if _is_vehicle_subject(name, "") and spec_out["preset"] == "ceramic_gloss" and any(k in clean_k for k in ("glass", "window", "windshield")) and rval < 0.06:
                rval = 0.06
            spec_out["roughness"] = round(rval, 3)
        if spec_in.get("metallic") is not None:
            spec_out["metallic"] = round(max(0.0, min(1.0, _as_float(spec_in["metallic"], 0.0))), 3)
        if spec_in.get("wear") is not None:
            spec_out["wear"] = round(max(0.0, min(1.0, _as_float(spec_in["wear"], 0.18))), 3)
        if spec_in.get("tiling") is not None:
            spec_out["tiling"] = round(max(0.25, min(12.0, _as_float(spec_in["tiling"], 1.0))), 3)
        emissive = _as_rgb(spec_in.get("emissive"))
        if emissive is not None:
            spec_out["emissive"] = emissive
        mats_out[clean_k] = spec_out

    if not mats_out:
        if _is_botanical_tree_subject(name, ""):
            mats_out["trunk_bark"] = {"preset": "tree_bark", "tint": [0.34, 0.24, 0.16], "roughness": 0.91, "wear": 0.25}
            mats_out["canopy_leaves"] = {"preset": "foliage_leaf", "tint": [0.22, 0.48, 0.19], "roughness": 0.72, "wear": 0.16}
        else:
            mats_out["primary"] = {"preset": _ARCHETYPE_DEFAULT_PRESET.get(archetype, "carved_stone")}
    default_mat = next(iter(mats_out))

    # --- Parts ---
    raw_parts = doc.get("parts") if isinstance(doc.get("parts"), list) else []
    parts_out: list[dict[str, Any]] = []
    used_names: set[str] = set()

    prim_aliases = _PRIMITIVE_ALIASES

    # Pre-scan for double-mirrored left/right sibling pairs (`_L/_R`, `_FL/_FR`, `_RL/_RR`, `_BL/_BR`, `_left/_right`):
    # when the `+Y` left part already sets `mirror_y: true`, drop any redundant right sibling so geometry never overlaps.
    _lr_pairs = (("_fl", "_fr"), ("_rl", "_rr"), ("_bl", "_br"), ("_left", "_right"), ("_l", "_r"))

    def _pair_right(n_lo: str) -> str | None:
        for lsfx, rsfx in _lr_pairs:
            if n_lo.endswith(lsfx) and len(n_lo) > len(lsfx):
                return n_lo[: -len(lsfx)] + rsfx
        if "_left_" in n_lo:
            return n_lo.replace("_left_", "_right_", 1)
        if n_lo.startswith("left_"):
            return "right_" + n_lo[5:]
        return None

    def _pair_left(n_lo: str) -> str | None:
        for lsfx, rsfx in _lr_pairs:
            if n_lo.endswith(rsfx) and len(n_lo) > len(rsfx):
                return n_lo[: -len(rsfx)] + lsfx
        if "_right_" in n_lo:
            return n_lo.replace("_right_", "_left_", 1)
        if n_lo.startswith("right_"):
            return "left_" + n_lo[6:]
        return None

    mirrored_right_drops: set[str] = set()
    all_raw_names: set[str] = set()
    for raw_p in raw_parts:
        if not isinstance(raw_p, dict):
            continue
        nm = _clean_part_name(str(raw_p.get("name") or ""), 0)
        nlo = nm.lower()
        all_raw_names.add(nlo)
        mir = bool(raw_p.get("mirror_y") if "mirror_y" in raw_p else raw_p.get("mirror", False))
        if mir:
            rcand = _pair_right(nlo)
            if rcand:
                mirrored_right_drops.add(rcand)
            elif not re.search(r"_(?:l|r|left|right|fl|fr|rl|rr|bl|br)$", nlo):
                for dup_sfx in ("_l", "_r", "_left", "_right"):
                    mirrored_right_drops.add(nlo + dup_sfx)

    for idx, raw_p in enumerate(raw_parts):
        if not isinstance(raw_p, dict):
            continue
        p = dict(raw_p)
        base_name = _clean_part_name(str(p.get("name") or f"part_{idx + 1}"), idx)
        mirror_y = bool(p.get("mirror_y") if "mirror_y" in p else p.get("mirror", False))
        blo_nm = base_name.lower()
        if blo_nm in mirrored_right_drops:
            continue
        lcand = _pair_left(blo_nm)
        if mirror_y and lcand and lcand in all_raw_names:
            mirror_y = False
        at_pre = _as_vec3(p.get("at", p.get("pos", p.get("position"))), (0.0, 0.0, 0.0))
        if mirror_y:
            if abs(at_pre[1]) < 0.004 and not re.search(r"(?:^(?:left|right)_|_(?:l|r|left|right|fl|fr|rl|rr|bl|br)(?:$|_))", base_name, re.I):
                mirror_y = False
            elif at_pre[1] < -0.004:
                at_pre[1] = abs(at_pre[1])
                p["at"] = at_pre

        # Avoid duplicate mesh names (accounting for mirror_y `_L` / `_R` expansion)
        cand = base_name
        suffix = 2
        while True:
            expanded = {f"{cand}_L", f"{cand}_R"} if mirror_y else {cand}
            if not (expanded & used_names):
                used_names |= expanded
                break
            cand = f"{base_name}_{suffix}"
            suffix += 1

        mat_ref = re.sub(r"[^a-zA-Z0-9_]+", "_", str(p.get("material") or default_mat).strip()).strip("_")
        if mat_ref not in mats_out:
            # Create a matching material automatically instead of failing
            if mat_ref:
                mats_out[mat_ref] = {"preset": resolve_preset_name(mat_ref, archetype=archetype)}
            else:
                mat_ref = default_mat

        tier = str(p.get("tier") or "primary").strip().lower()
        if tier not in ("primary", "secondary", "tertiary"):
            tier = "primary"

        at = _as_vec3(p.get("at") if "at" in p else (p.get("pos") if "pos" in p else p.get("position")), (0.0, 0.0, 0.0))
        rot = _as_vec3(p.get("rot") if "rot" in p else p.get("rotation"), (0.0, 0.0, 0.0))
        scale = [max(0.01, abs(v)) for v in _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))]

        subdiv = int(max(0, min(2, round(_as_float(p.get("subdiv_levels", p.get("subdiv", 0)), 0)))))
        smooth = int(max(0, min(6, round(_as_float(p.get("smooth_passes", p.get("smooth", 0)), 0)))))

        raw_prim = str(p.get("primitive") or p.get("type") or p.get("kind") or "beveled_box").strip().lower()
        raw_prim = re.sub(r"[-\s]+", "_", raw_prim)
        prim = prim_aliases.get(raw_prim, raw_prim)

        part_out: dict[str, Any] = {
            "name": cand,
            "tier": tier,
            "material": mat_ref,
            "at": at,
            "rot": rot,
            "scale": [round(s, 4) for s in scale],
            "mirror_y": mirror_y,
        }
        if p.get("crease_deg") is not None:
            part_out["crease_deg"] = round(max(10.0, min(175.0, _as_float(p["crease_deg"], 45.0))), 1)
        if subdiv > 0:
            part_out["subdiv_levels"] = subdiv
        if smooth > 0:
            part_out["smooth_passes"] = smooth
        if p.get("attach_to"):
            part_out["attach_to"] = str(p["attach_to"]).strip()

        # Primitive-specific validation & recovery
        if prim == "loft":
            raw_st = p.get("stations") if isinstance(p.get("stations"), list) else []
            stations: list[dict[str, float]] = []
            for st in raw_st:
                if isinstance(st, (list, tuple)) and len(st) >= 2:
                    z_v = _as_float(st[0], 0.0)
                    rx_v = abs(_as_float(st[1], 0.0))
                    ry_v = abs(_as_float(st[2], rx_v)) if len(st) >= 3 else rx_v
                    ox_v = _as_float(st[3], 0.0) if len(st) >= 4 else 0.0
                    oy_v = _as_float(st[4], 0.0) if len(st) >= 5 else 0.0
                    sq_v = _as_float(st[5], 2.0) if len(st) >= 6 else 2.0
                elif isinstance(st, dict):
                    z_v = _as_float(st.get("z", st.get("h", st.get("height", st.get("pos_z", st.get("offset_z"))))), 0.0)
                    vec_r = None
                    vec_half = False
                    for vk in ("radii", "r", "radius"):
                        if isinstance(st.get(vk), (list, tuple)) and len(st.get(vk)) >= 2:
                            vec_r = st.get(vk)
                            break
                    if vec_r is None:
                        for vk in ("size", "dimensions", "dims"):
                            if isinstance(st.get(vk), (list, tuple)) and len(st.get(vk)) >= 2:
                                vec_r = st.get(vk)
                                vec_half = True
                                break
                    if vec_r is not None:
                        rx_v = abs(_as_float(vec_r[0], 0.0)) * (0.5 if vec_half else 1.0)
                        ry_v = abs(_as_float(vec_r[1], rx_v)) * (0.5 if vec_half else 1.0)
                    else:
                        rx_v = abs(_as_float(
                            st.get("rx", st.get("r_x", st.get("radius_x", st.get("rad_x", st.get("x_radius", st.get("x_r", st.get("sx", st.get("r", st.get("radius", st.get("rad")))))))))),
                            0.0,
                        ))
                        if rx_v <= 0.006:
                            w_v = abs(_as_float(st.get("width", st.get("w", st.get("dx", st.get("diameter", st.get("diam_x"))))), 0.0))
                            if w_v > 0.012:
                                rx_v = 0.5 * w_v
                        ry_v = abs(_as_float(
                            st.get("ry", st.get("r_y", st.get("radius_y", st.get("rad_y", st.get("y_radius", st.get("y_r", st.get("sy", st.get("rz", st.get("r", st.get("radius", st.get("rad"))))))))))),
                            0.0,
                        ))
                        if ry_v <= 0.006:
                            d_v = abs(_as_float(st.get("depth", st.get("d", st.get("dy", st.get("diameter_y", st.get("diameter"))))), 0.0))
                            if d_v > 0.012:
                                ry_v = 0.5 * d_v
                    ox_v = _as_float(st.get("ox", st.get("offset_x")), 0.0)
                    oy_v = _as_float(st.get("oy", st.get("offset_y")), 0.0)
                    sq_v = _as_float(st.get("squareness", st.get("sq")), 2.0)
                else:
                    continue
                if rx_v <= 0.006 and ry_v <= 0.006:
                    rx_v = ry_v = 0.06
                elif rx_v <= 0.006:
                    rx_v = ry_v
                elif ry_v <= 0.006:
                    ry_v = rx_v
                stations.append({
                    "z": round(z_v, 5),
                    "rx": round(max(0.008, rx_v), 5),
                    "ry": round(max(0.008, ry_v), 5),
                    "ox": round(ox_v, 5),
                    "oy": round(oy_v, 5),
                    "squareness": round(max(1.2, min(8.0, sq_v)), 3),
                })
            if len(stations) >= 2:
                stations.sort(key=lambda s: s["z"])
                for si in range(1, len(stations)):
                    if stations[si]["z"] <= stations[si - 1]["z"] + 0.0025:
                        stations[si]["z"] = round(stations[si - 1]["z"] + 0.004, 5)
                part_out["primitive"] = "loft"
                part_out["stations"] = stations
                part_out["segments"] = int(max(8, min(48, round(_as_float(p.get("segments"), 20)))))
                if "cap_bottom" in p:
                    part_out["cap_bottom"] = bool(p["cap_bottom"])
                if "cap_top" in p:
                    part_out["cap_top"] = bool(p["cap_top"])
                if p.get("flute_count"):
                    part_out["flute_count"] = int(max(0, min(32, round(_as_float(p["flute_count"], 0)))))
                    part_out["flute_amp"] = round(max(0.0, min(0.35, _as_float(p.get("flute_amp"), 0.02))), 4)
            else:
                prim = "capsule"

        if prim == "lathe":
            raw_prof = p.get("profile") if isinstance(p.get("profile"), list) else []
            prof: list[list[float]] = []
            for pt in raw_prof:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    r_raw = _as_float(pt[0], 0.05)
                    z_raw = _as_float(pt[1], 0.0)
                elif isinstance(pt, dict):
                    r_raw = _as_float(pt.get("r", pt.get("radius", pt.get("rx", pt.get("r_x", pt.get("x"))))), -1.0)
                    z_raw = _as_float(pt.get("z", pt.get("y", pt.get("h", pt.get("height")))), 0.0)
                    if r_raw < 0.0:
                        continue
                else:
                    continue
                r_pt = round(max(0.004, abs(r_raw)), 5)
                z_pt = round(z_raw, 5)
                if prof and abs(r_pt - prof[-1][0]) < 1e-4 and abs(z_pt - prof[-1][1]) < 1e-4:
                    continue
                prof.append([r_pt, z_pt])
            if len(prof) < 2:
                r_out = abs(_as_float(p.get("r_outer", p.get("r_bottom", p.get("r", p.get("radius")))), 0.0))
                if r_out <= 0.005 and _as_float(p.get("diameter"), 0.0) > 0.01:
                    r_out = 0.5 * abs(_as_float(p.get("diameter"), 0.0))
                if r_out > 0.008:
                    r_in = max(0.004, min(r_out * 0.65, abs(_as_float(p.get("r_inner", p.get("r_top", r_out * 0.35)), r_out * 0.35))))
                    h_lathe = max(0.012, abs(_as_float(p.get("h", p.get("height", p.get("len", p.get("thickness", 0.03)))), 0.03)))
                    prof = [[round(r_in, 5), 0.0], [round(r_out, 5), round(h_lathe * 0.45, 5)], [round(r_in, 5), round(h_lathe, 5)]]
            if len(prof) >= 2:
                z_lo = min(pt[1] for pt in prof)
                if abs(z_lo) > 0.25 and abs(_as_float(p.get("at", [0, 0, 0])[2] if isinstance(p.get("at"), list) and len(p.get("at")) >= 3 else 0.0, 0.0)) < 0.25:
                    for pt in prof:
                        pt[1] = round(pt[1] - z_lo, 5)
                    at_cur = part_out.get("at")
                    if isinstance(at_cur, list) and len(at_cur) >= 3:
                        at_cur[2] = round(_as_float(at_cur[2], 0.0) + z_lo, 5)
            if len(prof) >= 2 and any(pt[0] > 0.005 for pt in prof):
                part_out["primitive"] = "lathe"
                part_out["profile"] = prof
                part_out["segments"] = int(max(8, min(48, round(_as_float(p.get("segments"), 20)))))
                if p.get("flute_count"):
                    part_out["flute_count"] = int(max(0, min(32, round(_as_float(p["flute_count"], 0)))))
                    part_out["flute_amp"] = round(max(0.0, min(0.35, _as_float(p.get("flute_amp"), 0.02))), 4)
            else:
                if re.search(r"(?:brim|hat_base|skirt|wheel|tire|shield|disc|disk|plate|plinth)", cand, re.I):
                    prim = "cone"
                else:
                    prim = "capsule"

        if prim == "extrude_poly":
            raw_pts = p.get("points") if isinstance(p.get("points"), list) else []
            pts: list[list[float]] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    px, py = round(_as_float(pt[0], 0.0), 5), round(_as_float(pt[1], 0.0), 5)
                    # Deduplicate consecutive identical/near-identical vertices (prevents zero-area side quads)
                    if not pts or math.hypot(px - pts[-1][0], py - pts[-1][1]) >= 0.002:
                        pts.append([px, py])
            # Strip duplicate closing vertex matching first vertex
            while len(pts) >= 2 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 0.002:
                pts.pop()
            # Drop strictly collinear intermediate vertices so ear-clipping triangulation has zero degenerate tris
            if len(pts) >= 4:
                clean_pts: list[list[float]] = []
                n_p = len(pts)
                for idx_p in range(n_p):
                    a = pts[(idx_p - 1) % n_p]
                    b = pts[idx_p]
                    c = pts[(idx_p + 1) % n_p]
                    cross2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                    if cross2 >= 1e-6:
                        clean_pts.append(b)
                if len(clean_pts) >= 3:
                    pts = clean_pts
            if len(pts) >= 3:
                depth = max(0.006, abs(_as_float(p.get("depth", p.get("h", 0.04)), 0.04)))
                bevel = max(0.0, min(depth * 0.4, _as_float(p.get("bevel"), 0.006)))
                part_out["primitive"] = "extrude_poly"
                part_out["points"] = pts
                part_out["depth"] = round(depth, 5)
                part_out["bevel"] = round(bevel, 5)
            else:
                prim = "beveled_box"

        if prim == "capsule":
            sz_cap = p.get("size") if isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3 else None
            r_raw = p.get("r", p.get("radius", p.get("rad", p.get("rx", p.get("r_x")))))
            if r_raw is None and p.get("diameter") is not None:
                r_raw = 0.5 * abs(_as_float(p.get("diameter"), 0.12))
            if r_raw is None and p.get("width") is not None:
                r_raw = 0.5 * abs(_as_float(p.get("width"), 0.12))
            if r_raw is None and sz_cap is not None:
                dims = sorted(abs(_as_float(v, 0.12)) for v in sz_cap[:3])
                r_raw = 0.5 * dims[1]
            r = max(0.004, abs(_as_float(r_raw, 0.06)))
            len_raw = p.get("len", p.get("length", p.get("h", p.get("height", p.get("l", p.get("span", p.get("depth")))))))
            if len_raw is None and sz_cap is not None:
                len_raw = max(abs(_as_float(v, 0.18)) for v in sz_cap[:3])
            length = max(0.0, abs(_as_float(len_raw, 0.18)))
            axis = str(p.get("axis") or "z").strip().lower()
            if axis not in ("x", "y", "z"):
                axis = "z"
            rx_d, ry_d, rz_d = part_out["rot"]
            if axis == "x" and abs(rx_d) <= 8.0 and abs(abs(ry_d) - 90.0) <= 8.0 and abs(rz_d) <= 8.0:
                axis = "z"
            elif axis == "y" and abs(abs(rx_d) - 90.0) <= 8.0 and abs(ry_d) <= 8.0 and abs(rz_d) <= 8.0:
                axis = "z"
            part_out["primitive"] = "capsule"
            part_out["r"] = round(r, 5)
            part_out["len"] = round(length, 5)
            part_out["axis"] = axis
            part_out["segments"] = int(max(8, min(36, round(_as_float(p.get("segments"), 20)))))
            part_out["rings"] = int(max(4, min(16, round(_as_float(p.get("rings"), 8)))))
        elif prim == "sphere":
            r_vec = None
            r_half = False
            for rk in ("r", "radius", "radii"):
                if isinstance(p.get(rk), (list, tuple)) and len(p.get(rk)) >= 3:
                    r_vec = p.get(rk)
                    break
            if r_vec is None and isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3:
                r_vec = p.get("size")
                r_half = True
            if r_vec is not None:
                rx_s = max(0.004, abs(_as_float(r_vec[0], 0.10)) * (0.5 if r_half else 1.0))
                ry_s = max(0.004, abs(_as_float(r_vec[1], 0.10)) * (0.5 if r_half else 1.0))
                rz_s = max(0.004, abs(_as_float(r_vec[2], 0.10)) * (0.5 if r_half else 1.0))
                r = max(rx_s, ry_s, rz_s)
                if part_out["scale"] == [1.0, 1.0, 1.0] and r > 0.004:
                    part_out["scale"] = [round(rx_s / r, 4), round(ry_s / r, 4), round(rz_s / r, 4)]
            else:
                r_raw_s = p.get("r", p.get("radius", p.get("rad")))
                if r_raw_s is None and p.get("diameter") is not None:
                    r_raw_s = 0.5 * abs(_as_float(p.get("diameter"), 0.20))
                r = max(0.004, abs(_as_float(r_raw_s, 0.10)))
            part_out["primitive"] = "sphere"
            part_out["r"] = round(r, 5)
            part_out["segments"] = int(max(10, min(36, round(_as_float(p.get("segments"), 20)))))
            part_out["rings"] = int(max(6, min(24, round(_as_float(p.get("rings"), 14)))))
        elif prim == "cone":
            sz_c = p.get("size") if isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3 else None
            is_disc = raw_prim in ("disc", "disk") or (prim == "cone" and raw_prim == "lathe" and re.search(r"(?:brim|hat_base|skirt|wheel|tire|shield|disc|disk|plate|plinth)", cand, re.I))
            rb_def = 0.26 if is_disc else 0.08
            rb_raw = p.get("r_bottom", p.get("radius_bottom", p.get("rb", p.get("r1", p.get("r", p.get("radius"))))))
            if rb_raw is None and p.get("diameter") is not None:
                rb_raw = 0.5 * abs(_as_float(p.get("diameter"), rb_def * 2.0))
            if rb_raw is None and sz_c is not None:
                rb_raw = 0.5 * max(abs(_as_float(sz_c[0], rb_def * 2.0)), abs(_as_float(sz_c[1], rb_def * 2.0)))
            rb = max(0.0, abs(_as_float(rb_raw, rb_def)))
            rt_def = rb if raw_prim in ("disc", "disk") else (0.14 if is_disc else 0.01)
            rt = max(0.0, abs(_as_float(p.get("r_top", p.get("radius_top", p.get("rt", p.get("r2", rt_def)))), rt_def)))
            if rb < 0.004 and rt < 0.004:
                rb = 0.05
            h_def = 0.035 if is_disc else 0.16
            h_raw = p.get("h", p.get("height", p.get("len", p.get("length", p.get("thickness", p.get("depth"))))))
            if h_raw is None and sz_c is not None:
                h_raw = abs(_as_float(sz_c[2], h_def))
            h = max(0.006, abs(_as_float(h_raw, h_def)))
            part_out["primitive"] = "cone"
            part_out["r_bottom"] = round(rb, 5)
            part_out["r_top"] = round(rt, 5)
            part_out["h"] = round(h, 5)
            part_out["segments"] = int(max(6, min(36, round(_as_float(p.get("segments"), 20)))))
        elif prim == "torus":
            maj = max(0.008, abs(_as_float(p.get("major_r", p.get("r", 0.12)), 0.12)))
            mnr = max(0.003, abs(_as_float(p.get("minor_r", p.get("tube_r", 0.025)), 0.025)))
            part_out["primitive"] = "torus"
            part_out["major_r"] = round(maj, 5)
            part_out["minor_r"] = round(mnr, 5)
            part_out["segments"] = int(max(10, min(36, round(_as_float(p.get("segments"), 24)))))
            part_out["tube_segments"] = int(max(6, min(24, round(_as_float(p.get("tube_segments"), 12)))))
        elif prim == "botanical_branch":
            raw_pts = p.get("points") if isinstance(p.get("points"), list) else []
            pts_out: list[list[float]] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                    px = _as_float(pt[0], 0.0)
                    py = _as_float(pt[1], 0.0)
                    pz = _as_float(pt[2], 0.0)
                    pr = max(0.005, abs(_as_float(pt[3], 0.08))) if len(pt) >= 4 else 0.08
                    pts_out.append([round(px, 5), round(py, 5), round(pz, 5), round(pr, 5)])
                elif isinstance(pt, dict):
                    px = _as_float(pt.get("x"), 0.0)
                    py = _as_float(pt.get("y"), 0.0)
                    pz = _as_float(pt.get("z"), 0.0)
                    pr = max(0.005, abs(_as_float(pt.get("r", pt.get("radius", 0.08)), 0.08)))
                    pts_out.append([round(px, 5), round(py, 5), round(pz, 5), round(pr, 5)])
            if len(pts_out) < 2:
                pts_out = [[0.0, 0.0, 0.0, 0.24], [0.04, 0.01, 0.9, 0.16], [0.08, -0.02, 1.8, 0.09]]
            part_out["primitive"] = "botanical_branch"
            part_out["points"] = pts_out
            part_out["segments"] = int(max(6, min(36, round(_as_float(p.get("segments"), 16)))))
            fc = int(max(0, min(12, round(_as_float(p.get("flute_count"), 0)))))
            if fc > 0:
                part_out["flute_count"] = fc
                part_out["flute_amp"] = round(max(0.0, min(0.45, _as_float(p.get("flute_amp"), 0.22))), 4)
            fd = int(max(0, min(3, round(_as_float(p.get("fork_depth"), 1)))))
            part_out["fork_depth"] = fd
            part_out["fork_count"] = int(max(0, min(6, round(_as_float(p.get("fork_count"), 3)))))
            if p.get("seed") is not None:
                part_out["seed"] = int(max(1, round(_as_float(p.get("seed"), 1))))
        elif prim == "leaf_spray":
            sp_raw = p.get("spread") if isinstance(p.get("spread"), (list, tuple)) and len(p.get("spread")) >= 3 else None
            if sp_raw is None and isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3:
                sp_raw = [0.5 * abs(_as_float(v, 0.9)) for v in p["size"][:3]]
            if sp_raw is None:
                rr = max(0.15, abs(_as_float(p.get("r", p.get("radius", 0.55)), 0.55)))
                sp_raw = [rr, rr, rr * 0.65]
            spread = [round(max(0.08, abs(_as_float(sp_raw[k], 0.55))), 4) for k in range(3)]
            part_out["primitive"] = "leaf_spray"
            part_out["spread"] = spread
            part_out["leaf_count"] = int(max(20, min(800, round(_as_float(p.get("leaf_count"), 150)))))
            part_out["leaf_len"] = round(max(0.03, min(0.45, _as_float(p.get("leaf_len"), 0.13))), 4)
            part_out["leaf_width"] = round(max(0.012, min(0.28, _as_float(p.get("leaf_width"), 0.068))), 4)
            lstyle = str(p.get("leaf_style") or _infer_leaf_style(name, cand)).strip().lower()
            if lstyle not in ("broadleaf", "lanceolate", "needle", "blossom"):
                lstyle = _infer_leaf_style(name, lstyle)
            part_out["leaf_style"] = lstyle
            part_out["twig_branches"] = int(max(0, min(12, round(_as_float(p.get("twig_branches"), 5)))))
            if p.get("seed") is not None:
                part_out["seed"] = int(max(1, round(_as_float(p.get("seed"), 42))))
            part_out.pop("subdiv_levels", None)
            part_out.pop("smooth_passes", None)
        elif "primitive" not in part_out:
            raw_sz = p.get("size") or p.get("extents") or p.get("dimensions") or p.get("dims")
            if not (isinstance(raw_sz, (list, tuple)) and len(raw_sz) >= 3):
                wx = p.get("width", p.get("w", p.get("dx")))
                dy = p.get("depth", p.get("d", p.get("dy")))
                hz = p.get("height", p.get("h", p.get("dz")))
                if wx is not None or dy is not None or hz is not None:
                    raw_sz = [_as_float(wx, 0.20), _as_float(dy, 0.20), _as_float(hz, 0.20)]
            sz = [max(0.006, abs(v)) for v in _as_vec3(raw_sz, (0.20, 0.20, 0.20))]
            bev = max(0.0, min(min(sz) * 0.42, _as_float(p.get("bevel"), min(sz) * 0.10)))
            part_out["primitive"] = "beveled_box"
            part_out["size"] = [round(v, 5) for v in sz]
            part_out["bevel"] = round(bev, 5)
            part_out["segments"] = int(max(1, min(8, round(_as_float(p.get("segments"), 3)))))

        parts_out.append(part_out)

    result = {
        "version": 1,
        "asset": asset_out,
        "materials": mats_out,
        "parts": parts_out,
    }
    if parts_out and _is_vehicle_subject(asset_out["name"], ""):
        scale_g = max(0.05, asset_out["scale"])
        wheel_cxs = [
            0.5 * (b[0][0] + b[1][0])
            for p in parts_out
            if _WHEEL_NAME_RE.search(str(p.get("name") or ""))
            for b in part_world_boxes(p, scale_g)[:1]
        ]
        if len(wheel_cxs) >= 2 and min(wheel_cxs) < -0.35 and max(wheel_cxs) > 0.35:
            wheel_mid_x = 0.5 * (min(wheel_cxs) + max(wheel_cxs))
            for p in parts_out:
                nm = str(p.get("name") or "")
                if not re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage|chassis|undertray|frame|roof)", nm, re.I):
                    continue
                if re.search(r"(?:hood|bonnet|bumper|grille|spoiler|wing|diffuser|splitter|mirror|headlight|taillight|window)", nm, re.I):
                    continue
                pbs = part_world_boxes(p, scale_g)
                if not pbs:
                    continue
                lo_x, hi_x = pbs[0][0][0], pbs[0][1][0]
                if (hi_x - lo_x) >= 1.5 and (lo_x > -0.15 or hi_x < 0.15):
                    dx_world = wheel_mid_x - 0.5 * (lo_x + hi_x)
                    p["at"][0] = round(p["at"][0] + dx_world / scale_g, 5)
    if parts_out and ground_to_floor:
        lo, _hi = estimate_blueprint_bounds(result)
        dz = asset_out["ground_z"] - lo[2]
        if math.isfinite(dz) and abs(dz) > 0.015:
            scale_g = max(0.05, asset_out["scale"])
            shift = dz / scale_g
            for p in parts_out:
                p["at"][2] = round(p["at"][2] + shift, 5)
    return result


def parse_blueprint_yaml(
    reply: str,
    *,
    name: str,
    archetype: str = "prop_creature",
    min_parts: int = 4,
    ground_to_floor: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Extract, parse, and deterministically normalize an LLM YAML/JSON blueprint reply."""
    raw = rewrite.parse_blueprint(reply)
    is_json_text = raw.lstrip().startswith("{")
    if not raw or (not is_json_text and len(raw.splitlines()) < 5) or len(raw) < 40:
        return None, f"reply too short to be a blueprint ({len(raw.splitlines())} lines)"
    try:
        parsed = json.loads(raw) if is_json_text else yaml.safe_load(raw)
    except Exception as e:  # noqa: BLE001
        return None, f"invalid YAML/JSON blueprint: {e}"
    if not isinstance(parsed, dict) or not isinstance(parsed.get("parts"), list):
        return None, "blueprint must be a mapping containing a `parts` list"
    norm = normalize_blueprint_dict(parsed, name=name, archetype=archetype, ground_to_floor=ground_to_floor)
    if len(norm["parts"]) < min_parts:
        return None, f"blueprint has only {len(norm['parts'])} valid part(s) (need at least {min_parts})"
    return norm, "ok"


def _rot_xyz(vx: float, vy: float, vz: float, rx_d: float, ry_d: float, rz_d: float) -> tuple[float, float, float]:
    """Exact Euler XYZ rotation R = Rz(rz) * Ry(ry) * Rx(rx) matching Rust `agentrig-kit/src/geom.rs`."""
    rx, ry, rz = math.radians(rx_d), math.radians(ry_d), math.radians(rz_d)
    cx, sx = math.cos(rx), math.sin(rx)
    vy, vz = vy * cx - vz * sx, vy * sx + vz * cx
    cy, sy = math.cos(ry), math.sin(ry)
    vx, vz = vx * cy + vz * sy, -vx * sy + vz * cy
    cz, sz = math.cos(rz), math.sin(rz)
    vx, vy = vx * cz - vy * sz, vx * sz + vy * cz
    return vx, vy, vz


def _part_local_extents(p: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    """Return local `(x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)` before rotation/translation."""
    sc = _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))
    prim = str(p.get("primitive") or "").strip().lower()
    prim = _PRIMITIVE_ALIASES.get(prim, prim)
    x_lo, x_hi = -0.08, 0.08
    y_lo, y_hi = -0.08, 0.08
    z_lo, z_hi = -0.08, 0.08
    if prim == "beveled_box":
        sz = _as_vec3(p.get("size"), (0.2, 0.2, 0.2))
        x_lo, x_hi = -0.5 * sz[0], 0.5 * sz[0]
        y_lo, y_hi = -0.5 * sz[1], 0.5 * sz[1]
        z_lo, z_hi = -0.5 * sz[2], 0.5 * sz[2]
    elif prim == "sphere":
        r = _as_float(p.get("r"), 0.1)
        x_lo, x_hi = -r, r
        y_lo, y_hi = -r, r
        z_lo, z_hi = -r, r
    elif prim == "capsule":
        r = _as_float(p.get("r"), 0.06)
        ln = _as_float(p.get("len"), 0.18)
        axis = str(p.get("axis") or "z").lower()
        half = 0.5 * ln + r
        hx = half if axis == "x" else r
        hy = half if axis == "y" else r
        hz = half if axis == "z" else r
        x_lo, x_hi = -hx, hx
        y_lo, y_hi = -hy, hy
        z_lo, z_hi = -hz, hz
    elif prim == "cone":
        r = max(_as_float(p.get("r_bottom"), 0.08), _as_float(p.get("r_top"), 0.0))
        h = _as_float(p.get("h"), 0.16)
        x_lo, x_hi = -r, r
        y_lo, y_hi = -r, r
        z_lo, z_hi = -0.5 * h, 0.5 * h
    elif prim == "torus":
        r = _as_float(p.get("major_r"), 0.12) + _as_float(p.get("minor_r"), 0.025)
        m = _as_float(p.get("minor_r"), 0.025)
        x_lo, x_hi = -r, r
        y_lo, y_hi = -r, r
        z_lo, z_hi = -m, m
    elif prim == "loft":
        sts = p.get("stations") or []
        if sts:
            zs = [_as_float(s.get("z"), 0.0) for s in sts]
            rx = max(_as_float(s.get("rx"), 0.05) + abs(_as_float(s.get("ox"), 0.0)) for s in sts)
            ry = max(_as_float(s.get("ry"), 0.05) + abs(_as_float(s.get("oy"), 0.0)) for s in sts)
            x_lo, x_hi = -rx, rx
            y_lo, y_hi = -ry, ry
            z_lo, z_hi = min(zs), max(zs)
            if z_hi - z_lo < 0.02:
                mid = 0.5 * (z_lo + z_hi)
                z_lo, z_hi = mid - 0.01, mid + 0.01
    elif prim == "lathe":
        prof = p.get("profile") or []
        if prof:
            rs = [abs(_as_float(pt[0], 0.05)) for pt in prof]
            zs = [_as_float(pt[1], 0.0) for pt in prof]
            rm = max(rs)
            x_lo, x_hi = -rm, rm
            y_lo, y_hi = -rm, rm
            z_lo, z_hi = min(zs), max(zs)
            if z_hi - z_lo < 0.02:
                mid = 0.5 * (z_lo + z_hi)
                z_lo, z_hi = mid - 0.01, mid + 0.01
    elif prim == "extrude_poly":
        pts = p.get("points") or []
        if pts:
            xs = [_as_float(pt[0], 0.0) for pt in pts]
            ys = [_as_float(pt[1], 0.0) for pt in pts]
            d = _as_float(p.get("depth"), 0.04)
            x_lo, x_hi = min(xs), max(xs)
            y_lo, y_hi = min(ys), max(ys)
            z_lo, z_hi = -0.5 * d, 0.5 * d
    elif prim == "botanical_branch":
        pts = p.get("points") or []
        if pts:
            xs0 = [_as_float(pt[0], 0.0) - abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            xs1 = [_as_float(pt[0], 0.0) + abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            ys0 = [_as_float(pt[1], 0.0) - abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            ys1 = [_as_float(pt[1], 0.0) + abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            zs0 = [_as_float(pt[2], 0.0) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            zs1 = [_as_float(pt[2], 0.0) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            if xs0:
                x_lo, x_hi = min(xs0), max(xs1)
                y_lo, y_hi = min(ys0), max(ys1)
                z_lo, z_hi = min(zs0), max(zs1)
    elif prim == "leaf_spray":
        sp = _as_vec3(p.get("spread"), (0.55, 0.55, 0.35))
        ll = _as_float(p.get("leaf_len"), 0.13)
        x_lo, x_hi = -(sp[0] + 0.5 * ll), sp[0] + 0.5 * ll
        y_lo, y_hi = -(sp[1] + 0.5 * ll), sp[1] + 0.5 * ll
        z_lo, z_hi = -(sp[2] * 0.65), sp[2] + 0.5 * ll
    return (
        x_lo * sc[0], x_hi * sc[0],
        y_lo * sc[1], y_hi * sc[1],
        z_lo * sc[2], z_hi * sc[2],
    )


def _part_local_sample_points(p: dict[str, Any]) -> list[tuple[float, float, float]]:
    """Return tight local-space extremal sample points (scaled by part.scale) matching Rust `geom.rs`."""
    sc = _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))
    prim = str(p.get("primitive") or "").strip().lower()
    prim = _PRIMITIVE_ALIASES.get(prim, prim)
    pts: list[tuple[float, float, float]] = []
    if prim == "loft":
        sts = p.get("stations") or []
        for s in sts:
            if not isinstance(s, dict):
                continue
            z = _as_float(s.get("z"), 0.0)
            rx = abs(_as_float(s.get("rx"), 0.05))
            ry = abs(_as_float(s.get("ry"), 0.05))
            ox = _as_float(s.get("ox"), 0.0)
            oy = _as_float(s.get("oy"), 0.0)
            for sx in (ox - rx, ox + rx):
                for sy in (oy - ry, oy + ry):
                    pts.append((sx * sc[0], sy * sc[1], z * sc[2]))
    elif prim == "lathe":
        prof = p.get("profile") or []
        for pt in prof:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                r = abs(_as_float(pt[0], 0.05))
                z = _as_float(pt[1], 0.0)
                for sx in (-r, r):
                    for sy in (-r, r):
                        pts.append((sx * sc[0], sy * sc[1], z * sc[2]))
    elif prim == "extrude_poly":
        poly = p.get("points") or []
        hz = 0.5 * abs(_as_float(p.get("depth"), 0.04))
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                x = _as_float(pt[0], 0.0)
                y = _as_float(pt[1], 0.0)
                pts.append((x * sc[0], y * sc[1], -hz * sc[2]))
                pts.append((x * sc[0], y * sc[1], hz * sc[2]))
    elif prim == "botanical_branch":
        for pt in (p.get("points") or []):
            if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                px, py, pz = _as_float(pt[0], 0.0), _as_float(pt[1], 0.0), _as_float(pt[2], 0.0)
                pr = abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08))
                for sx in (px - pr, px + pr):
                    for sy in (py - pr, py + pr):
                        pts.append((sx * sc[0], sy * sc[1], pz * sc[2]))
    if not pts:
        x0, x1, y0, y1, z0, z1 = _part_local_extents(p)
        for dx in (x0, x1):
            for dy in (y0, y1):
                for dz in (z0, z1):
                    pts.append((dx, dy, dz))
    return pts


def part_world_boxes(p: dict[str, Any], scale_global: float = 1.0) -> list[tuple[list[float], list[float]]]:
    """Compute world-space AABB(s) for a blueprint part (1 box normally, 2 if `mirror_y: true`)."""
    at = _as_vec3(p.get("at"), (0.0, 0.0, 0.0))
    rot = _as_vec3(p.get("rot"), (0.0, 0.0, 0.0))
    sample_pts = _part_local_sample_points(p)

    def _one(at_v: list[float], rot_v: list[float]) -> tuple[list[float], list[float]]:
        lo = [math.inf, math.inf, math.inf]
        hi = [-math.inf, -math.inf, -math.inf]
        for dx, dy, dz in sample_pts:
            wx, wy, wz = _rot_xyz(dx, dy, dz, rot_v[0], rot_v[1], rot_v[2])
            px = (at_v[0] + wx) * scale_global
            py = (at_v[1] + wy) * scale_global
            pz = (at_v[2] + wz) * scale_global
            lo[0], hi[0] = min(lo[0], px), max(hi[0], px)
            lo[1], hi[1] = min(lo[1], py), max(hi[1], py)
            lo[2], hi[2] = min(lo[2], pz), max(hi[2], pz)
        return lo, hi

    boxes = [_one(at, rot)]
    if p.get("mirror_y"):
        # Mirror world-space box across Y=0 to match Rust `RawMesh::mirror_y()`.
        blo, bhi = boxes[0]
        boxes.append([[blo[0], -bhi[1], blo[2]], [bhi[0], -blo[1], bhi[2]]])
    return boxes


def estimate_blueprint_bounds(bp: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Compute an approximate world-space AABB ``(lo, hi)`` of a Blueprint in meters."""
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    scale_global = _as_float((bp.get("asset") or {}).get("scale"), 1.0)
    for p in bp.get("parts") or []:
        if not isinstance(p, dict):
            continue
        for blo, bhi in part_world_boxes(p, scale_global):
            for i in range(3):
                lo[i] = min(lo[i], blo[i])
                hi[i] = max(hi[i], bhi[i])
    if not all(math.isfinite(v) for v in lo + hi):
        return [-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]
    return lo, hi


def _aabb_gap(a_lo: list[float], a_hi: list[float], b_lo: list[float], b_hi: list[float]) -> tuple[float, list[float]]:
    """Euclidean gap between two 3D AABBs (0.0 if touching/overlapping) and translation from A toward B."""
    vec = [0.0, 0.0, 0.0]
    for i in range(3):
        if a_hi[i] < b_lo[i]:
            vec[i] = b_lo[i] - a_hi[i]
        elif b_hi[i] < a_lo[i]:
            vec[i] = b_hi[i] - a_lo[i]
    dist = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
    return dist, vec


def blueprint_weld_tolerance(bp: dict[str, Any]) -> float:
    """The distance under which two parts count as one welded body.

    Mirrors `agentrig-kit critic` (`kit/agentrig-kit/src/critic.rs`):
    ``(bbox_diagonal * 0.004).clamp(0.003, 0.010)``.

    The Stage-2 audit has to agree with the critic here. A repair that satisfies the audit
    but leaves a part outside the main body is still rejected by the critic one step later,
    so both gates must measure "detached" the same way.
    """
    lo, hi = estimate_blueprint_bounds(bp)
    diag = math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3)))
    if diag <= 1e-6:
        return 0.003
    return max(0.003, min(0.010, diag * 0.004))


def blueprint_part_groups(bp: dict[str, Any]) -> tuple[list[list[int]], float]:
    """Group blueprint parts into connected bodies, the way the critic's weld test does.

    Two parts belong to the same body when their world AABBs are no further apart than the
    weld tolerance. A pairwise "distance to the nearest part" test is not enough: a whole
    leg cluster can be internally consistent and still float away from the body, and every
    member of that cluster is then judged against its own neighbour instead of the body.

    Returns ``(groups, weld_tolerance)``; ``groups`` holds lists of part indices.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    boxes = [part_world_boxes(p, scale_global) for p in parts]
    tol = blueprint_weld_tolerance(bp)
    n = len(parts)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            d = min(
                _aabb_gap(a[0], a[1], b[0], b[1])[0]
                for a in boxes[i] for b in boxes[j]
            )
            if d <= tol:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), tol


def blueprint_max_lift(bp: dict[str, Any], indices: list[int]) -> float:
    """How far (metres, up) the given parts may be lifted before they leave the floor.

    A part that carries the ground contact may not float: `agentrig-kit critic` checks the
    asset's lowest Z against `ground_z`, and the auditor checks that the paws rest on it.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    ground_z = _as_float((bp.get("asset") or {}).get("ground_z"), 0.0)
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    limit = math.inf
    for i in indices:
        if not (0 <= i < len(parts)):
            continue
        boxes = part_world_boxes(parts[i], scale_global)
        if not boxes:
            continue
        bottom = min(lo[2] for lo, _hi in boxes)
        if bottom <= ground_z + 0.03:
            limit = min(limit, max(0.0, (ground_z + 0.03) - bottom))
    return limit


def blueprint_detached_groups(bp: dict[str, Any]) -> list[dict[str, Any]]:
    """Every group of parts that is not part of the main body, with its gap to that body.

    Mirrors the critic's `floating_part` check: a part outside the largest connected body
    is floating, no matter how close it is to the rest of its own cluster.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if len(parts) < 2:
        return []
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    boxes = [part_world_boxes(p, scale_global) for p in parts]
    groups, _tol = blueprint_part_groups(bp)
    if len(groups) <= 1:
        return []
    main = max(groups, key=len)
    out: list[dict[str, Any]] = []
    for grp in groups:
        if grp is main:
            continue
        best: dict[str, Any] | None = None
        for i in grp:
            for j in main:
                for a in boxes[i]:
                    for b in boxes[j]:
                        d, vec = _aabb_gap(a[0], a[1], b[0], b[1])
                        if best is None or d < best["gap"]:
                            best = {
                                "gap": d,
                                "delta": list(vec),
                                "anchor": i,
                                "anchor_name": str(parts[i].get("name") or ""),
                                "nearest": str(parts[j].get("name") or ""),
                            }
        if best is None:
            continue
        out.append({
            "members": list(grp),
            "names": [str(parts[i].get("name") or "") for i in grp],
            **best,
        })
    tol = blueprint_part_groups(bp)[1]
    for i in main:
        if len(boxes[i]) != 2:
            continue
        rbox = boxes[i][1]
        best_r: dict[str, Any] | None = None
        for j in main:
            if j == i:
                continue
            for b in boxes[j]:
                d_r, vec_r = _aabb_gap(rbox[0], rbox[1], b[0], b[1])
                if best_r is None or d_r < best_r["gap"]:
                    best_r = {
                        "gap": d_r,
                        "delta": [vec_r[0], -vec_r[1], vec_r[2]],
                        "anchor": i,
                        "anchor_name": str(parts[i].get("name") or ""),
                        "nearest": str(parts[j].get("name") or ""),
                    }
        if best_r is not None and float(best_r["gap"]) > tol:
            out.append({
                "members": [i],
                "names": [str(parts[i].get("name") or "")],
                **best_r,
            })
    return out


_PLANAR_NAME_RE = re.compile(
    r"(?:wing_?(?:membrane|web|flap|sheet|cloth|panel)|membrane|sail|dorsal_?fin|tail_?fin|cape|banner|flag|blade_?flat)",
    re.I,
)
_TAIL_NAME_RE = re.compile(r"(?:^|_)tail(?:_|$|\d)", re.I)
_WING_NAME_RE = re.compile(r"(?:^|_)wing(?:_|$|\d)", re.I)
_TORSO_NAME_RE = re.compile(r"(?:^|_)(?:torso|body|chest|ribcage|spine_guard|belly|abdomen|chassis|hull|fuselage)(?:_|$|\d)", re.I)
#: Garment parts. They are not torso mass, so they never count towards the torso half-width or
#: the torso stack. This list must NOT contain body parts: a name like `ribcage` or `chest`
#: here would drop the whole torso from the measurement set and silently disable every rule
#: that needs a torso (collapsed arms, collapsed legs, buried legs).
_OUTERWEAR_NAME_RE = re.compile(r"(?:cloak|cape|robe|skirt|dress|coat|mantle|poncho|drape|gown|shawl|sleeve|brim|hat|wing|broom)", re.I)
#: A segmented ribcage/chest is torso mass (it belongs to the torso stack) but must not be
#: judged as if it were the whole torso: a short segment of a tall segmented trunk is wider
#: than it is tall, which is not a bloat.
_SEGMENTED_TORSO_NAME_RE = re.compile(r"(?:ribcage|chest)", re.I)
_LEG_NAME_RE = re.compile(r"(?:^|_)(?:legs?|thighs?|shins?|shanks?|calf|calves|femur|tibia|forelegs?|hindlegs?|hind_legs?|front_legs?|back_legs?|paws?|hoof|hooves|foot|feet|boots?|hocks?|ankles?)(?:_|$|\d)", re.I)
_HEAD_NECK_RE = re.compile(r"(?:^|_)(?:head|neck|skull|snout|jaw|muzzle|cranium)(?:_|$|\d)", re.I)
_WHEEL_NAME_RE = re.compile(
    r"(?:^|_)(?:wheel|tire|tyre)(?:_(?:[flrb]{1,2}|left|right|front|rear|mid|axle|assembly|\d+)|$)",
    re.I,
)
_VEH_BODY_NAME_RE = re.compile(
    r"(?:^|_)(?:chassis|frame|cabin|body|cab|underbody|floor_pan|hull|fuselage)(?:_|$|\d)",
    re.I,
)
_VEH_FRONT_NAME_RE = re.compile(
    r"(?:^|_)(?:front|windshield|grille|headlight|headlamp|hood|bonnet|cowcatcher)(?:_|$|\d)",
    re.I,
)
_VEH_REAR_NAME_RE = re.compile(
    r"(?:^|_)(?:rear|back|taillight|taillamp|tailgate|exhaust)(?:_|$|\d)",
    re.I,
)


def blueprint_torso_indexes(bp: dict[str, Any]) -> set[int]:
    """Part indices the audit treats as the torso.

    Garment parts are not torso mass, so they never count towards the torso half-width or the
    torso stack. Excluding them must never leave the audit *without* a torso: the collapsed-arm,
    collapsed-leg and buried-leg rules all need a torso half-width and a torso bottom. If every
    torso-named part is a garment, the garment parts are used instead - a worse measurement
    beats no measurement.

    This is the single source of truth for "which parts are the torso": the audit and
    `surgical_repair.py` both call it, so a repair can never disagree with the audit about
    what it is repairing.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    torso: set[int] = set()
    fallback: set[int] = set()
    for i, p in enumerate(parts):
        nm = str(p.get("name") or "")
        if not _TORSO_NAME_RE.search(nm):
            continue
        fallback.add(i)
        if not _OUTERWEAR_NAME_RE.search(nm):
            torso.add(i)
    return torso or fallback


def audit_blueprint_structure(bp: dict[str, Any]) -> list[dict[str, str]]:
    """Subject-agnostic geometric & anatomical sanity audit for any `agentrig-kit` Blueprint.

    Catches high-severity structural bugs (wrong primitive for flat membranes, tails sweeping
    forward into the torso, vertical stick wings, legs buried in a ground-scraping egg belly,
    bloated blob torsos, and detached floating primary parts) with exact Euler/coordinate fixes.
    """
    if not isinstance(bp, dict):
        return []
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if len(parts) < 2:
        return []

    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    all_lo, all_hi = estimate_blueprint_bounds(bp)
    total_x = max(0.05, all_hi[0] - all_lo[0])
    total_y = max(0.05, all_hi[1] - all_lo[1])
    total_z = max(0.05, all_hi[2] - all_lo[2])

    boxes_by_part: list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]] = [
        (p, part_world_boxes(p, scale_global)) for p in parts
    ]

    torso_idx = blueprint_torso_indexes(bp)
    torso_boxes: list[tuple[list[float], list[float]]] = []
    leg_boxes: list[tuple[list[float], list[float]]] = []
    has_head_or_neck = False
    has_tail = False
    for i, (p, pboxes) in enumerate(boxes_by_part):
        nm = str(p.get("name") or "")
        if i in torso_idx:
            torso_boxes.extend(pboxes)
        if _LEG_NAME_RE.search(nm):
            leg_boxes.extend(pboxes)
        if _HEAD_NECK_RE.search(nm):
            has_head_or_neck = True
        if _TAIL_NAME_RE.search(nm):
            has_tail = True

    torso_min_x = min((b[0][0] for b in torso_boxes), default=all_lo[0])
    torso_max_x = max((b[1][0] for b in torso_boxes), default=all_hi[0])
    torso_max_y = max((max(abs(b[0][1]), abs(b[1][1])) for b in torso_boxes), default=total_y * 0.3)
    torso_min_z = min((b[0][2] for b in torso_boxes), default=all_lo[2])
    torso_max_z = max((b[1][2] for b in torso_boxes), default=all_hi[2])

    asset_cat_top = str((bp.get("asset") or {}).get("category") or "").strip().lower()
    is_upright_biped = (asset_cat_top == "biped") or (asset_cat_top != "quadruped" and not has_tail and total_z > 1.15 * total_x)

    findings: list[dict[str, str]] = []

    for p, pboxes in boxes_by_part:
        nm = str(p.get("name") or "part")
        prim = str(p.get("primitive") or "")
        rot = _as_vec3(p.get("rot"), (0.0, 0.0, 0.0))
        blo, bhi = pboxes[0]
        span_x = bhi[0] - blo[0]
        span_y = bhi[1] - blo[1]
        span_z = bhi[2] - blo[2]

        if prim == "lathe" and _PLANAR_NAME_RE.search(nm):
            findings.append({
                "code": "LATHE_PLANAR_PART",
                "severity": "major",
                "part": nm,
                "issue": f"Part '{nm}' uses `lathe` (a 360-degree revolved cup/vase) for a flat planar feature.",
                "fix_hint": f"Replace '{nm}' with thin `extrude_poly` (depth 0.015..0.04) or thin `beveled_box` so it forms a flat membrane/web/fin instead of a vertical cup.",
            })

        if _TAIL_NAME_RE.search(nm) and prim in ("loft", "capsule", "cone"):
            _, _, _, _, lz0, lz1 = _part_local_extents(p)
            dir_x, _dir_y, _dir_z = _rot_xyz(0.0, 0.0, 1.0, rot[0], rot[1], rot[2])
            if (lz1 > max(0.05, abs(lz0) * 1.2) and dir_x > 0.45) or (
                torso_boxes and blo[0] >= torso_min_x - 0.05 and bhi[0] > torso_min_x + 0.35 * max(0.1, torso_max_x - torso_min_x) and span_x >= 0.35
            ):
                findings.append({
                    "code": "TAIL_SWEEPS_FORWARD",
                    "severity": "major",
                    "part": nm,
                    "issue": (
                        f"Tail part '{nm}' sweeps FORWARD along +X (x={blo[0]:.2f}..{bhi[0]:.2f}m, rot={rot}) "
                        "inside the body instead of trailing behind -X."
                    ),
                    "fix_hint": (
                        f"Set '{nm}' `rot` to `[0.0, -90.0, 0.0]` (local +Z -> world -X) anchored at the rear pelvis "
                        f"(around x={torso_min_x:.2f}m) so the tail extends cleanly behind the torso into negative X."
                    ),
                })

        if _WING_NAME_RE.search(nm) and prim in ("loft", "capsule", "cone", "lathe"):
            max_lat_y = max(abs(blo[1]), abs(bhi[1]))
            if span_z > 1.75 * max(span_y, 0.06) and max_lat_y <= torso_max_y + 0.25:
                findings.append({
                    "code": "WING_VERTICAL_STICKS",
                    "severity": "major",
                    "part": nm,
                    "issue": (
                        f"Wing part '{nm}' points vertically (span_z={span_z:.2f}m vs span_y={span_y:.2f}m, rot={rot}) "
                        "instead of sweeping outward laterally along +Y."
                    ),
                    "fix_hint": (
                        f"Set '{nm}' `rot` to `[-90.0, 0.0, -15.0]` (local +Z -> world +Y left, swept slightly back) "
                        "with `mirror_y: true` on the left (+Y) part only, and use thin `extrude_poly` for wing membranes."
                    ),
                })

        if (
            _TORSO_NAME_RE.search(nm)
            and not _OUTERWEAR_NAME_RE.search(nm)
            # A segmented ribcage/chest is torso mass but not a whole torso: judging it as one
            # is what made LLM-authored segmented bipeds look "bloated" (see PR #31).
            and not _SEGMENTED_TORSO_NAME_RE.search(nm)
            and (has_head_or_neck or has_tail)
            and len(parts) >= 6
        ):
            asset_cat = str((bp.get("asset") or {}).get("category") or "").strip().lower()
            # Measure combined torso stack across pelvis/waist/abdomen/spine/ribcage/chest so
            # anatomically segmented skeletons (e.g. pelvis + spine + ribcage) are not falsely
            # flagged because a single upper ribcage sub-segment has shorter span_z than shoulders.
            torso_all_boxes = [
                b for i, (_p_t, b_list) in enumerate(boxes_by_part)
                if i in torso_idx
                for b in b_list
            ]
            if torso_all_boxes:
                t_lo = [min(b[0][k] for b in torso_all_boxes) for k in range(3)]
                t_hi = [max(b[1][k] for b in torso_all_boxes) for k in range(3)]
                torso_stack_x = max(0.0, t_hi[0] - t_lo[0])
                torso_stack_z = max(0.0, t_hi[2] - t_lo[2])
            else:
                torso_stack_x, torso_stack_z = span_x, span_z
            is_upright_biped = (asset_cat == "biped") or (
                asset_cat != "quadruped" and not has_tail and total_z > 1.15 * total_x
            )
            if is_upright_biped:
                eff_torso_z = max(span_z, torso_stack_z, 0.25)
                # Upright humanoids/orcs/mechs naturally have broad shoulders (Y) and segmented ribcages.
                # Only flag a genuinely ball-bloated torso relative to the full torso stack height,
                # or a torso segment deeper front-to-back (X) than it is wide across shoulders (Y).
                if (
                    not _OUTERWEAR_NAME_RE.search(nm)
                    and (
                        (span_y > 1.45 * eff_torso_z and span_x > 1.15 * eff_torso_z)
                        or (span_x > 1.15 * max(span_y, 0.14) and span_x > 0.70 * eff_torso_z)
                    )
                ):
                    findings.append({
                        "code": "BLOATED_BLOB_TORSO",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Upright torso '{nm}' is bloated like a ball (span_y={span_y:.2f}m, "
                            f"span_x={span_x:.2f}m vs torso stack height {eff_torso_z:.2f}m)."
                        ),
                        "fix_hint": (
                            f"Slim `{nm}` chest depth (`rx`) and taper waist/pelvis stations so the "
                            "upright torso reads as athletic shoulders tapering to a narrower waist."
                        ),
                    })
            else:
                eff_torso_x = max(span_x, torso_stack_x, 0.18)
                if span_y > 1.15 * eff_torso_x and span_y > 0.42 * total_x:
                    findings.append({
                        "code": "BLOATED_BLOB_TORSO",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Body part '{nm}' is wider laterally (span_y={span_y:.2f}m) than combined torso length "
                            f"({eff_torso_x:.2f}m), creating a round egg/blob silhouette."
                        ),
                        "fix_hint": (
                            f"Reduce `{nm}` lateral radius (`ry`) to <= 0.42 * torso length and taper chest, waist, "
                            "and pelvis stations so the body has a sleek articulated silhouette."
                        ),
                    })

    # Check upright-biped torso sideways roll & arms collapsed inward into torso/thigh space
    if (is_upright_biped or total_z > 1.15 * max(total_x, 0.20)) and leg_boxes:
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            lo, hi = pboxes[0]
            rot_v = p.get("rot") or p.get("rot_deg") or [0.0, 0.0, 0.0]
            if isinstance(rot_v, (list, tuple)) and len(rot_v) == 3:
                try:
                    rx, _ry, rz = float(rot_v[0]), float(rot_v[1]), float(rot_v[2])
                except (TypeError, ValueError):
                    rx, rz = 0.0, 0.0
                if not p.get("mirror_y") and re.search(r"(?:torso|ribcage|chest|pelvis|abdomen|spine)", nm, re.I):
                    if abs(rx) > 25.0 or abs(rz) > 30.0:
                        findings.append({
                            "code": "TORSO_SIDEWAYS_TILT",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Midline torso part '{nm}' is tilted/twisted sideways (rot=[{rx:.1f}, {_ry:.1f}, {rz:.1f}] deg), "
                                "breaking bilateral humanoid symmetry."
                            ),
                            "fix_hint": (
                                f"Keep midline `{nm}` roll X=0 and yaw Z=0 (`rot: [0, 10..20, 0]` for forward hunch only)."
                            ),
                        })
        if torso_boxes:
            torso_half_y = max(0.10, max(abs(b[0][1]) for b in torso_boxes + [([0, 0, 0], [0, 0, 0])]) if False else max(max(abs(b[0][1]), abs(b[1][1])) for b in torso_boxes))
            for p, pboxes in boxes_by_part:
                nm = str(p.get("name") or "")
                if re.search(r"(?:humerus|upper_?arm|forearm|bicep|tricep|bracer)", nm, re.I) and p.get("mirror_y"):
                    lo, hi = pboxes[0]
                    arm_center_y = 0.5 * (lo[1] + hi[1])
                    arm_min_y = 0.08 if total_z < 0.90 else max(0.18, torso_half_y * 0.65)
                    if arm_center_y < arm_min_y:
                        findings.append({
                            "code": "ARM_COLLAPSED_INWARD",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Paired arm part '{nm}' sits too close to midline (center Y={arm_center_y:.2f}m vs torso half-width {torso_half_y:.2f}m), "
                                "collapsing into the torso/leg space."
                            ),
                            "fix_hint": (
                                f"Shift `{nm}` outward along +Y so its center Y >= {torso_half_y + 0.08:.2f}m outside the shoulder/ribcage."
                            ),
                        })
                if re.search(r"(?:femur|thigh|shin|calf|lower_?leg|upper_?leg|tibia)", nm, re.I) and p.get("mirror_y"):
                    lo, hi = pboxes[0]
                    leg_center_y = 0.5 * (lo[1] + hi[1])
                    if abs(leg_center_y) < 0.055:
                        findings.append({
                            "code": "LEG_COLLAPSED_INWARD",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Paired leg part '{nm}' sits on the Y=0 midline (center Y={leg_center_y:.2f}m), "
                                "collapsing left and right legs together into one fused pillar."
                            ),
                            "fix_hint": (
                                f"Separate `{nm}` laterally along +Y so its center Y >= {max(0.11, torso_half_y * 0.42):.2f}m "
                                "for two distinct left/right hips."
                            ),
                        })
                asset_name_chk = str((bp.get("asset") or {}).get("name") or "")
                if (
                    not _is_vehicle_subject(asset_name_chk, asset_cat_top)
                    and not p.get("mirror_y")
                    and not re.search(r"_(?:L|R)$", nm, re.I)
                    and re.search(
                        r"(?:^|_)(?:boots|feet|shins|calves|thighs|lower_?legs|upper_?legs|legs|arms|upper_?arms|forearms|hands)(?:_|$|\d)",
                        nm, re.I,
                    )
                ):
                    has_lr_sibling = any(
                        str(op.get("name") or "").lower().startswith(nm.lower() + "_")
                        and re.search(r"_(?:L|R)$", str(op.get("name") or ""), re.I)
                        for op, _ in boxes_by_part
                    )
                    lo, hi = pboxes[0]
                    limb_cy = 0.5 * (lo[1] + hi[1])
                    if not has_lr_sibling and abs(limb_cy) < 0.055:
                        is_arm_limb = bool(re.search(r"(?:arm|hand)", nm, re.I))
                        tgt_y = (
                            max(0.20, torso_half_y * 0.68 + 0.08)
                            if is_arm_limb
                            else max(0.10, min(0.18, torso_half_y * 0.60))
                        )
                        findings.append({
                            "code": "BIPED_UNMIRRORED_LIMB",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Plural biped limb '{nm}' is unmirrored on the Y=0 midline (center Y={limb_cy:.2f}m), "
                                "collapsing paired left/right limbs into a single monopod/central pillar."
                            ),
                            "fix_hint": (
                                f"Set `{nm}` `mirror_y: true`, shift `at[1]` to ~{tgt_y:.2f}m, and narrow its lateral "
                                "width (`ry`/`size[1]`) so distinct left and right limbs appear."
                            ),
                        })
                if re.search(r"(?:humerus|upper_?arm)", nm, re.I) and (pboxes[0][1][2] - pboxes[0][0][2]) > 0.16:
                    lo, hi = pboxes[0]
                    if hi[2] > torso_max_z + 0.12 and lo[2] > torso_min_z:
                        findings.append({
                            "code": "ARM_ABOVE_SHOULDER",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Upper arm '{nm}' extends high above the shoulder line (top Z={hi[2]:.2f}m vs torso top Z={torso_max_z:.2f}m), "
                                "typically from centering a capsule at the shoulder socket instead of the arm midpoint."
                            ),
                            "fix_hint": (
                                f"Lower `{nm}` along Z by {torso_max_z - hi[2] + 0.02:+.2f}m so its top aligns at the shoulder socket and hangs downward."
                            ),
                        })
                if re.search(r"(?:forearm|lower_?arm|wrist|hand)", nm, re.I):
                    lo, hi = pboxes[0]
                    if hi[2] > torso_max_z + 0.20:
                        findings.append({
                            "code": "BIPED_LIMB_CHAIN_INVERTED",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Distal arm/hand part '{nm}' floats above the torso shoulder line (Z={lo[2]:.2f}..{hi[2]:.2f}m vs "
                                f"torso top Z={torso_max_z:.2f}m)."
                            ),
                            "fix_hint": (
                                f"Lower `{nm}` into natural elbow/wrist range below shoulder Z={torso_max_z:.2f}m."
                            ),
                        })

        if is_upright_biped and torso_boxes:
            thigh_boxes = [(p, b[0]) for p, b in boxes_by_part if re.search(r"(?:^|_)(?:thigh|femur|upper_?leg)(?:_|$)", str(p.get("name") or ""), re.I)]
            shin_boxes = [(p, b[0]) for p, b in boxes_by_part if re.search(r"(?:^|_)(?:shin|calf|tibia|lower_?leg)(?:_|$)", str(p.get("name") or ""), re.I)]
            if thigh_boxes and shin_boxes:
                tp, tb = thigh_boxes[0]
                sp_p, sb = shin_boxes[0]
                t_cz = 0.5 * (tb[0][2] + tb[1][2])
                s_cz = 0.5 * (sb[0][2] + sb[1][2])
                if t_cz < s_cz - 0.04:
                    findings.append({
                        "code": "BIPED_LIMB_CHAIN_INVERTED",
                        "severity": "major",
                        "part": str(tp.get("name") or "thigh_L"),
                        "issue": (
                            f"Upper leg '{tp.get('name')}' (center Z={t_cz:.2f}m) sits BELOW lower leg '{sp_p.get('name')}' (center Z={s_cz:.2f}m)."
                        ),
                        "fix_hint": (
                            f"Stack `{sp_p.get('name')}` at lower shin height above foot and raise `{tp.get('name')}` cleanly above `{sp_p.get('name')}` into hip."
                        ),
                    })
        if is_upright_biped and torso_boxes and not has_head_or_neck and len(parts) >= 5:
            findings.append({
                "code": "MISSING_HEAD",
                "severity": "major",
                "part": "head",
                "issue": (
                    f"Upright humanoid skeleton has torso and limbs ({len(parts)} parts) but no `head` or `neck` part "
                    "(decapitated silhouette)."
                ),
                "fix_hint": (
                    f"Add an upright `neck` and sculpted `head` (`at: [0.0, 0.0, {torso_max_z + 0.14:.2f}]`) overlapping cleanly "
                    f"into the top of `torso` (`torso_max_z={torso_max_z:.2f}m`), plus signature headwear above `head` if specified."
                ),
            })
        # Check eyes/facial features accidentally buried behind the head's center plane (negative X)
        _prop_excl = re.compile(
            r"(?:^|_)(?:broom|staff|wand|sword|axe|spear|bow|arrow|hammer|mace|shield|lantern|torch|cane|club|scythe|pickaxe|dovetail|ponytail|pigtail|braid)(?:_|$|\d)",
            re.I,
        )
        head_refs = [
            pboxes[0]
            for p, pboxes in boxes_by_part
            if re.search(r"(?:^|_)head(?:_|$|\d)", str(p.get("name") or ""), re.I)
            and not _prop_excl.search(str(p.get("name") or ""))
        ]
        if head_refs:
            hlo, hhi = head_refs[0]
            head_cx = 0.5 * (hlo[0] + hhi[0])
            head_cy = 0.5 * (hlo[1] + hhi[1])
            head_cz = 0.5 * (hlo[2] + hhi[2])
            head_hx = max(0.04, 0.5 * (hhi[0] - hlo[0]))
            head_hy = max(0.04, 0.5 * (hhi[1] - hlo[1]))
            head_hz = max(0.04, 0.5 * (hhi[2] - hlo[2]))
            head_reach = max(head_hx, head_hy, head_hz) + 0.14
            for p, pboxes in boxes_by_part:
                nm = str(p.get("name") or "")
                if not re.search(r"(?:^|_)(?:eye|eyes|eyeball|pupil|iris)(?:_|$|\d)", nm, re.I):
                    continue
                elo, ehi = pboxes[0]
                eye_cx = 0.5 * (elo[0] + ehi[0])
                eye_cy = 0.5 * (elo[1] + ehi[1])
                eye_cz = 0.5 * (elo[2] + ehi[2])
                dist_head = math.sqrt((eye_cx - head_cx) ** 2 + (eye_cy - head_cy) ** 2 + (eye_cz - head_cz) ** 2)
                if dist_head > head_reach:
                    target_x = head_cx + head_hx * 0.88
                    findings.append({
                        "code": "HEAD_FEATURE_MISPLACED",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Facial feature '{nm}' is misplaced far away from `head` ({dist_head:.2f}m from head center, "
                            f"center=[{eye_cx:+.2f}, {eye_cy:+.2f}, {eye_cz:+.2f}])."
                        ),
                        "fix_hint": (
                            f"Anchor `{nm}` onto the +X front face of `head` (around X={target_x:+.3f}m, Z={head_cz + head_hz * 0.12:+.3f}m) "
                            "instead of floating or welding onto limbs."
                        ),
                    })
                elif hlo[2] - 0.05 <= eye_cz <= hhi[2] + 0.05 and eye_cx < head_cx - 0.01:
                    target_x = head_cx + head_hx * 0.88
                    findings.append({
                        "code": "HEAD_FEATURE_BURIED",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Facial feature '{nm}' is buried behind the head center (center X={eye_cx:+.3f}m vs "
                            f"head center X={head_cx:+.3f}m, facing +X)."
                        ),
                        "fix_hint": (
                            f"Move `{nm}` forward onto the +X front face of `head` (around X={target_x:+.3f}m) "
                            "so it stays visible from front and three-quarter views."
                        ),
                    })
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            prim = str(p.get("primitive") or "")
            if (
                prim == "capsule"
                and str(p.get("axis") or "z").lower() == "y"
                and not p.get("mirror_y")
                and re.search(r"(?:^|_)(?:broom_?handle|broomstick|broom|staff|spear|lance|wand|pole)(?:_|$|\d)", nm, re.I)
            ):
                rot_v = _as_vec3(p.get("rot"), (0.0, 0.0, 0.0))
                blo, bhi = pboxes[0]
                sx, sy, sz = bhi[0] - blo[0], bhi[1] - blo[1], bhi[2] - blo[2]
                if abs(rot_v[1]) >= 45.0 and sy > 1.5 * max(sx, sz, 0.05):
                    findings.append({
                        "code": "SIDEWAYS_SHAFT_ORIENTATION",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Shaft '{nm}' uses `capsule(axis='y', rot={rot_v})`, leaving it oriented sideways along Y "
                            f"(span_y={sy:.2f}m vs span_x={sx:.2f}m) instead of fore-and-aft along X."
                        ),
                        "fix_hint": (
                            f"Set `{nm}` `axis: 'z'` with `rot: [0.0, 90.0, 0.0]` so the shaft extends cleanly fore-and-aft along X."
                        ),
                    })

    if torso_boxes and leg_boxes and total_z >= 0.25:
        leg_min_z = min(b[0][2] for b in leg_boxes)
        leg_max_z = max(b[1][2] for b in leg_boxes)
        leg_span_z = max(0.05, leg_max_z - leg_min_z)
        exposed_below_torso = max(0.0, torso_min_z - leg_min_z)
        clearance_ratio = exposed_below_torso / total_z
        exposed_leg_frac = exposed_below_torso / leg_span_z
        if clearance_ratio < 0.11 and exposed_leg_frac < 0.25 and (torso_max_z - torso_min_z) > 0.40 * total_z:
            findings.append({
                "code": "BURIED_LEGS",
                "severity": "major",
                "part": "legs",
                "issue": (
                    f"Legs are almost completely buried inside the torso (torso bottom Z={torso_min_z:.2f}m "
                    f"vs leg bottom Z={leg_min_z:.2f}m, total height={total_z:.2f}m; only {exposed_below_torso:.2f}m visible below belly)."
                ),
                "fix_hint": (
                    f"Raise torso/body parts so torso bottom Z >= {0.28 * total_z:.2f}m, and span articulated upper + lower legs "
                    "cleanly from Z=0.0 up into the hip/shoulder sockets."
                ),
            })

    if len(boxes_by_part) >= 3:
        # Mirror the critic's connected-component test instead of a pairwise "distance to the
        # nearest part" test. A pairwise test hides a whole detached cluster: every member of
        # that cluster is closest to its own neighbour, so none of them looks detached - yet
        # the critic rejects all of them because the cluster is not welded to the main body.
        for grp in blueprint_detached_groups(bp):
            names = ", ".join(grp["names"])
            findings.append({
                "code": "DETACHED_PRIMARY_PART",
                "severity": "major",
                "part": grp["anchor_name"],
                "issue": (
                    f"Part '{grp['anchor_name']}' floats {grp['gap']:.3f}m away from nearest body part "
                    f"'{grp['nearest']}' (detached group of {len(grp['members'])}: {names})."
                ),
                "fix_hint": (
                    f"Translate the whole detached group ({names}) by [{grp['delta'][0]:+.3f}, "
                    f"{grp['delta'][1]:+.3f}, {grp['delta'][2]:+.3f}]m so the group welds into "
                    f"'{grp['nearest']}' (overlap >= 0.02m)."
                ),
            })

    # Cross-asset loft double-offset, inverted vertical limb loft, midline symmetry,
    # standing quadruped belly clearance / paw grounding / leg stacking, and protruding secondary props.
    asset_name_str = str((bp.get("asset") or {}).get("name") or "")
    is_low_slung = bool(re.search(
        r"(?:mouse|mice|rat|hamster|dachshund|corgi|turtle|tortoise|crocodile|alligator|lizard|gecko|frog|toad|"
        r"crab|spider|insect|bug|caterpillar|snake|worm|seal|walrus|otter|ferret|badger|hedgehog|beaver|platypus|slug|snail)",
        asset_name_str, re.I,
    ))
    is_quadruped_body = (not is_upright_biped) and (not is_low_slung) and bool(leg_boxes) and bool(torso_boxes)

    # 1) Loft local-zero double-offset & inverted vertical limb loft checks
    for p, pboxes in boxes_by_part:
        nm = str(p.get("name") or "")
        prim = str(p.get("primitive") or "").lower()
        at = p.get("at") or [0.0, 0.0, 0.0]
        rot = p.get("rot") or [0.0, 0.0, 0.0]
        try:
            ax0, ay0, az0 = float(at[0]), float(at[1]), float(at[2])
            rx, ry, rz = float(rot[0]), float(rot[1]), float(rot[2])
        except (TypeError, ValueError, IndexError):
            ax0 = ay0 = az0 = rx = ry = rz = 0.0
        if prim == "loft" and isinstance(p.get("stations"), list) and len(p["stations"]) >= 2:
            zs = [float(st.get("z", 0.0)) for st in p["stations"] if isinstance(st, dict)]
            if zs:
                z_lo, z_hi = min(zs), max(zs)
                ux, uy, uz = _rot_xyz(0.0, 0.0, 1.0, rx, ry, rz)
                at_along_z = ax0 * ux + ay0 * uy + az0 * uz
                if (z_lo > 0.15 or z_hi < -0.15) and abs(at_along_z) > 0.12:
                    findings.append({
                        "code": "LOFT_STATION_DOUBLE_OFFSET",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Loft part '{nm}' double-offsets its position: stations.z spans [{z_lo:.2f}, {z_hi:.2f}]m "
                            f"while `at=[{ax0:.2f}, {ay0:.2f}, {az0:.2f}]` also shifts {at_along_z:+.2f}m along its local Z axis, "
                            "launching the mesh far away from its intended anchor."
                        ),
                        "fix_hint": (
                            f"Re-zero `{nm}` stations.z to LOCAL coordinates starting at 0.0 (subtract {z_lo:.2f} from every station z) "
                            "and place `at` at the exact world start anchor of the part."
                        ),
                    })
                if re.search(r"(?:thigh|shank|shin|forearm|upper_?arm|scapula|humerus|femur|calf|leg)", nm, re.I):
                    is_seated_or_reaching = (is_upright_biped and (total_z < 0.95 or bool(re.search(r"forearm|upper_?arm|humerus", nm, re.I))))
                    bad_dir = (uz < -0.75) if is_seated_or_reaching else (uz < -0.75 or abs(uz) < 0.45)
                    if bad_dir and z_hi > 0.05 and "wing" not in nm.lower():
                        findings.append({
                            "code": "INVERTED_VERTICAL_LIMB_LOFT",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Vertical limb loft '{nm}' uses non-upright rotation rot=[{rx:.0f}, {ry:.0f}, {rz:.0f}] "
                                f"with stations.z ([{z_lo:.2f}..{z_hi:.2f}]), flipping or laying the leg horizontally instead of upright."
                            ),
                            "fix_hint": (
                                f"Set `{nm}` rot to upright `[0, 0, 0]` (or slight pitch +/-15 deg), start stations.z locally at 0.0 (bottom) "
                                "up to segment length (top), and set `at[2]` to the bottom joint Z."
                            ),
                        })

        if "wing" in nm.lower() and ("membrane" in nm.lower() or "web" in nm.lower() or prim == "extrude_poly"):
            mat_key = str(p.get("material") or "")
            mat_def = (bp.get("materials") or {}).get(mat_key) if isinstance(bp.get("materials"), dict) else None
            if isinstance(mat_def, dict) and str(mat_def.get("preset") or "") == "woven_cloth":
                findings.append({
                    "code": "WOVEN_CLOTH_WING_MEMBRANE",
                    "severity": "major",
                    "part": nm,
                    "issue": f"Wing membrane '{nm}' uses `woven_cloth` preset (produces gingham/plaid fabric instead of organic wing skin).",
                    "fix_hint": f"Switch `{nm}` material to `stitched_leather` or `scales_chitin` preset.",
                })

        # 2) Midline bilateral symmetry check for unpaired central parts
        # Exclude held props/weapons (`broom_head`, `spear_head`, etc.) and require word/underscore
        # boundaries so compound words (`spearhead`, `dovetail`, `ponytail`) never false-positive.
        if (
            not p.get("mirror_y")
            and not re.search(
                r"(?:^|_)(?:broom|staff|wand|sword|axe|spear|bow|arrow|hammer|mace|shield|lantern|torch|cane|club|scythe|pickaxe|dovetail|ponytail|pigtail|braid)(?:_|$|\d)",
                nm, re.I,
            )
            and re.search(
                r"(?:^|_)(?:nose(?:_?pad)?|muzzle|snout|head|skull|neck|torso|ribcage|chest|pelvis|spine|tail|jaw|mouth|tongue|chest_fluff)(?:_|$|\d)",
                nm, re.I,
            )
        ):
            lo, hi = pboxes[0]
            cy = 0.5 * (lo[1] + hi[1])
            if abs(cy) > 0.025:
                findings.append({
                    "code": "MIDLINE_PART_OFF_CENTER",
                    "severity": "major",
                    "part": nm,
                    "issue": (
                        f"Unpaired midline part '{nm}' is shifted off-center laterally (center Y={cy:+.3f}m instead of 0.0)."
                    ),
                    "fix_hint": f"Set `{nm}` `at[1] = 0.0` so it aligns cleanly on the central sagittal plane.",
                })

    # 3) Standing quadruped leg proportions, paw grounding, and non-telescoped upper/lower legs
    if is_quadruped_body and total_z >= 0.25:
        q_leg_boxes = list(leg_boxes)
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            if re.search(r"(?:forearm|upper_?arm|humerus|scapula)", nm, re.I):
                q_leg_boxes.extend(pboxes)
        q_leg_min_z = min(b[0][2] for b in q_leg_boxes)
        q_torso_min_z = min(b[0][2] for b in torso_boxes)
        q_torso_max_z = max(b[1][2] for b in torso_boxes)
        clearance = max(0.0, q_torso_min_z - q_leg_min_z)
        torso_top = max(0.20, q_torso_max_z - q_leg_min_z)
        if clearance < 0.24 * torso_top:
            target_belly = round(max(0.22, 0.36 * torso_top), 2)
            findings.append({
                "code": "STUBBY_QUADRUPED_LEGS",
                "severity": "major",
                "part": "legs",
                "issue": (
                    f"Quadruped legs are too short/stubby like a mouse or wheel (belly bottom Z={q_torso_min_z:.2f}m vs "
                    f"torso top Z={q_torso_max_z:.2f}m -> only {clearance:.2f}m clearance below belly)."
                ),
                "fix_hint": (
                    f"Raise torso/neck/head so belly bottom Z >= {target_belly:.2f}m (35-45% of shoulder height) and build "
                    "distinct stacked upper legs + lower shins + compact grounded paws at Z=0.0."
                ),
            })

        upper_leg_cz: list[tuple[str, float]] = []
        lower_leg_cz: list[tuple[str, float]] = []
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            lo, hi = pboxes[0]
            cz = 0.5 * (lo[2] + hi[2])
            if re.search(r"(?:paw|hoof|foot)", nm, re.I):
                if lo[2] > 0.055:
                    # Check if another leg capsule/loft protrudes below the paw (which makes auto-reground lift the paw!)
                    protruders: list[str] = []
                    for op, opboxes in boxes_by_part:
                        onm = str(op.get("name") or "")
                        if onm == nm or re.search(r"(?:paw|hoof|foot)", onm, re.I):
                            continue
                        if opboxes[0][0][2] < lo[2] - 0.015:
                            protruders.append(f"'{onm}' (bottom Z={opboxes[0][0][2]:.3f}m)")
                    if protruders:
                        fix_txt = (
                            f"Part(s) {', '.join(protruders[:3])} extend BELOW `{nm}`, causing auto-grounding to lift `{nm}` off the floor! "
                            f"Remember `capsule` is CENTERED at `at[2]` (bottom = at[2] - len/2 - r). "
                            f"Raise those leg segments by +{lo[2] + 0.02:.3f}m (or use `joints` + `from_joint -> to_joint`!) so `{nm}` is the lowest part resting at Z=0.0."
                        )
                    else:
                        fix_txt = (
                            f"Seat `{nm}` cleanly on the ground at Z=0.0 (`at[2] = height/2`, compact size ~0.09x0.07x0.04m) below the ankle."
                        )
                    findings.append({
                        "code": "MISPLACED_PAW",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Paw/foot '{nm}' sits floating at mid-leg (bottom Z={lo[2]:.3f}m, top Z={hi[2]:.3f}m) instead of resting on the ground Z=0.0."
                        ),
                        "fix_hint": fix_txt,
                    })
            elif re.search(r"(?:upper_?arm|thigh|humerus|femur)", nm, re.I):
                upper_leg_cz.append((nm, cz))
            elif re.search(r"(?:forearm|shank|shin|calf|lower_?leg)", nm, re.I):
                lower_leg_cz.append((nm, cz))
        if upper_leg_cz and lower_leg_cz:
            avg_up = sum(c for _, c in upper_leg_cz) / len(upper_leg_cz)
            avg_lo = sum(c for _, c in lower_leg_cz) / len(lower_leg_cz)
            if avg_up <= avg_lo + 0.04:
                findings.append({
                    "code": "TELESCOPED_LEG_SEGMENTS",
                    "severity": "major",
                    "part": upper_leg_cz[0][0],
                    "issue": (
                        f"Upper leg segments (avg Z={avg_up:.2f}m) are telescoped/crushed into lower leg segments "
                        f"(avg Z={avg_lo:.2f}m) instead of stacking vertically."
                    ),
                    "fix_hint": (
                        "Stack legs cleanly from floor up using upright `rot: [0,0,0]` (NEVER `[0,180,0]`): "
                        "paw at Z=0.00..0.05m -> lower shin/forearm at Z=0.04..0.24m -> upper thigh/arm at Z=0.22..0.44m -> shoulder/hip."
                    ),
                })

    # 4) Protruding secondary/fluff parts floating forward past the head/muzzle
    head_front_x = None
    for p, pboxes in boxes_by_part:
        nm = str(p.get("name") or "")
        if re.search(r"(?:head|skull|muzzle|snout|nose|beak)", nm, re.I):
            mx = max(b[1][0] for b in pboxes)
            head_front_x = mx if head_front_x is None else max(head_front_x, mx)
    if head_front_x is not None:
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            if re.search(r"(?:fluff|chest|collar|mane|fur|bib|scarf|neck_?fur|armor|plate)", nm, re.I):
                pmx = max(b[1][0] for b in pboxes)
                if pmx > head_front_x + 0.04:
                    findings.append({
                        "code": "PROTRUDING_SECONDARY_BEFORE_FACE",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Secondary part '{nm}' protrudes forward past the face/muzzle (max X={pmx:.2f}m vs face front X={head_front_x:.2f}m), "
                            "creating floating debris in front of the head."
                        ),
                        "fix_hint": (
                            f"Reposition `{nm}` onto the front chest/neck behind the head (X <= {head_front_x - 0.15:.2f}m) "
                            "with local `stations.z` starting at 0.0."
                        ),
                    })

    # 5) Vehicle silhouette & geometry rules (round properly oriented wheels, chassis ground clearance, +X front)
    is_vehicle_asset = _is_vehicle_subject(asset_name_str, asset_cat_top)
    if is_vehicle_asset:
        wheel_items: list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]] = []
        veh_body_items: list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]] = []
        front_cxs: list[float] = []
        rear_cxs: list[float] = []
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "part")
            prim_raw = str(p.get("primitive") or "").strip().lower()
            prim = _PRIMITIVE_ALIASES.get(prim_raw, prim_raw)
            lo, hi = pboxes[0]
            sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            cx_p = 0.5 * (lo[0] + hi[0])
            if _WHEEL_NAME_RE.search(nm):
                wheel_items.append((p, pboxes))
                if prim == "beveled_box":
                    findings.append({
                        "code": "VEHICLE_BOX_WHEELS",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Vehicle wheel '{nm}' uses rectangular `beveled_box` ({sx:.2f}x{sy:.2f}x{sz:.2f}m) "
                            "instead of a round cylindrical wheel."
                        ),
                        "fix_hint": (
                            f"Replace `{nm}` with round `lathe` (`rot: [-90.0, 0.0, 0.0]`, symmetric tire profile Z) "
                            "or `capsule(axis='y', rot=[0.0, 0.0, 0.0])` with `mirror_y: true` on the +Y left side ONLY."
                        ),
                    })
                elif prim in ("lathe", "capsule", "torus"):
                    if sy > 1.25 * max(sx, sz, 0.05) or sx < 0.72 * sz:
                        findings.append({
                            "code": "VEHICLE_WHEEL_ORIENTATION",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Vehicle wheel '{nm}' is rotated sideways (span X={sx:.2f}m, Y={sy:.2f}m, Z={sz:.2f}m) "
                                "instead of rolling along X with its axle along Y."
                            ),
                            "fix_hint": (
                                f"Align `{nm}` axle along Y using `lathe` with `rot: [-90.0, 0.0, 0.0]` "
                                "or `capsule` with `axis: 'y', rot: [0.0, 0.0, 0.0]`."
                            ),
                        })
            elif _VEH_BODY_NAME_RE.search(nm):
                veh_body_items.append((p, pboxes))
            if _VEH_FRONT_NAME_RE.search(nm) and not _VEH_REAR_NAME_RE.search(nm) and not _WHEEL_NAME_RE.search(nm):
                front_cxs.append(cx_p)
            if _VEH_REAR_NAME_RE.search(nm) and not _VEH_FRONT_NAME_RE.search(nm) and not _WHEEL_NAME_RE.search(nm):
                rear_cxs.append(cx_p)

        if wheel_items and veh_body_items:
            wheel_min_z = min(b[0][2] for _p, pbs in wheel_items for b in pbs)
            wheel_max_z = max(b[1][2] for _p, pbs in wheel_items for b in pbs)
            wheel_h = max(0.12, wheel_max_z - wheel_min_z)
            low_bodies = [(p, min(b[0][2] for b in pbs), max(b[1][2] for b in pbs)) for p, pbs in veh_body_items]
            lowest_part, body_min_z, _ = min(low_bodies, key=lambda kv: kv[1])
            clearance = body_min_z - wheel_min_z
            is_sport = _is_sports_car_subject(str((bp.get("asset") or {}).get("name") or ""), "")
            min_required = (
                min(0.055, max(0.03, 0.14 * wheel_h))
                if is_sport
                else min(max(0.20, 0.45 * wheel_h), max(0.14, wheel_max_z - 0.06))
            )
            chassis_items = [
                (p, lo_z, hi_z) for p, lo_z, hi_z in low_bodies
                if re.search(r"(?:chassis|frame|undercarriage|subframe)", str(p.get("name") or ""), re.I)
            ]
            cabin_items = [
                (p, lo_z, hi_z) for p, lo_z, hi_z in low_bodies
                if re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage)", str(p.get("name") or ""), re.I)
            ]
            hidden_chassis = False
            if (not is_sport) and chassis_items and cabin_items:
                ch_lo = min(x[1] for x in chassis_items)
                ch_hi = max(x[2] for x in chassis_items)
                cab_part, cab_lo, cab_hi = min(cabin_items, key=lambda kv: kv[1])
                if cab_hi > wheel_max_z + 0.15 and cab_lo <= ch_lo + 0.03 and cab_lo < min(wheel_max_z - 0.06, ch_hi - 0.04):
                    hidden_chassis = True
            if clearance < min_required or hidden_chassis:
                bad_part = min(cabin_items, key=lambda kv: kv[1])[0] if hidden_chassis else lowest_part
                bad_lo = min(cabin_items, key=lambda kv: kv[1])[1] if hidden_chassis else body_min_z
                target_z = round(0.08 if is_sport else min(max(0.22, 0.56 * wheel_h), max(0.15, wheel_max_z - 0.06)), 2)
                findings.append({
                    "code": "VEHICLE_GROUND_SCRAPE",
                    "severity": "major",
                    "part": str(bad_part.get("name") or "chassis_frame"),
                    "issue": (
                        f"Vehicle chassis/body '{bad_part.get('name')}' scrapes low or swallows undercarriage "
                        f"(bottom Z={bad_lo:.2f}m vs wheel bottom Z={wheel_min_z:.2f}m -> {bad_lo - wheel_min_z:.2f}m clearance), "
                        "hiding undercarriage and axle clearance."
                    ),
                    "fix_hint": (
                        f"Raise `{bad_part.get('name')}` bottom to Z >= {target_z:.2f}m while keeping axles/chassis visible below and >= 0.04m "
                        "overlap into upper wheels/axles."
                    ),
                })

            if total_z >= 1.2:
                body_top_z = max(hi_z for _p, _lo_z, hi_z in low_bodies)
                for p, pboxes in boxes_by_part:
                    nm = str(p.get("name") or "part")
                    if (
                        re.search(r"(?:^|_)(?:front_?bumper|rear_?bumper|bumper|grille|hood|headlight|headlamp|taillight|taillamp)", nm, re.I)
                        and not re.search(r"(?:roof|beacon|lightbar|marker|clearance|exhaust)", nm, re.I)
                    ):
                        cz_p = 0.5 * (pboxes[0][0][2] + pboxes[0][1][2])
                        if cz_p > all_lo[2] + 0.62 * total_z and pboxes[0][0][2] > body_top_z - 0.35:
                            findings.append({
                                "code": "VEHICLE_BUMPER_ELEVATED",
                                "severity": "major",
                                "part": nm,
                                "issue": (
                                    f"Vehicle lower-front/rear part '{nm}' is placed on top of the roof (center Z={cz_p:.2f}m vs total height {total_z:.2f}m) "
                                    "instead of at bumper/hood chassis height."
                                ),
                                "fix_hint": (
                                    f"Lower `{nm}` down to the front/rear chassis & lower-body tier (Z ~ {wheel_min_z + 0.45 * wheel_h:.2f}..{wheel_max_z + 0.35:.2f}m) while overlapping the body."
                                ),
                            })

        if front_cxs:
            mid_x = 0.5 * (all_lo[0] + all_hi[0])
            avg_front_x = sum(front_cxs) / len(front_cxs)
            avg_rear_x = (sum(rear_cxs) / len(rear_cxs)) if rear_cxs else mid_x
            if avg_front_x < mid_x - 0.08 * total_x or (rear_cxs and avg_front_x < avg_rear_x - 0.10 * total_x):
                findings.append({
                    "code": "VEHICLE_FACING_BACKWARDS",
                    "severity": "major",
                    "part": "front",
                    "issue": (
                        f"Vehicle is built backwards (front features at avg X={avg_front_x:.2f}m vs rear X={avg_rear_x:.2f}m, "
                        f"mid X={mid_x:.2f}m): AgentRig `+X` is forward and `front.png` camera faces `+X`."
                    ),
                    "fix_hint": (
                        "Flip X coordinates around center and center the vehicle at X=0.0 so the front face, "
                        "windshield, grille, and front bumper sit on `+X` and rear parts sit on `-X`."
                    ),
                })

        is_backwards = any(f.get("code") == "VEHICLE_FACING_BACKWARDS" for f in findings)
        if not is_backwards:
            cab_parts = [
                (p, pboxes[0])
                for p, pboxes in veh_body_items
                if re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage)", str(p.get("name") or ""), re.I)
                and not re.search(r"(?:chassis|frame|undercarriage|subframe)", str(p.get("name") or ""), re.I)
            ]
            hood_parts = [
                (p, pboxes[0])
                for p, pboxes in boxes_by_part
                if re.search(r"(?:^|_)(?:hood|bonnet|nose|engine_hood)(?:_|$|\d)", str(p.get("name") or ""), re.I)
                and not re.search(r"(?:bumper|grille|ornament|scoop|mirror|light|lamp)", str(p.get("name") or ""), re.I)
            ]
            chassis_parts = [
                (p, pboxes[0])
                for p, pboxes in veh_body_items
                if re.search(r"(?:chassis|frame|undercarriage|subframe)", str(p.get("name") or ""), re.I)
            ]
            bumper_boxes = [
                pboxes[0]
                for p, pboxes in boxes_by_part
                if re.search(r"(?:^|_)(?:front_?bumper|rear_?bumper|bumper)(?:_|$|\d)", str(p.get("name") or ""), re.I)
            ]

            if cab_parts and hood_parts:
                cab_mid_x = sum(0.5 * (b[0][0] + b[1][0]) for _p, b in cab_parts) / len(cab_parts)
                cab_lo_x = min(b[0][0] for _p, b in cab_parts)
                cab_hi_x = max(b[1][0] for _p, b in cab_parts)
                cab_lo_y = min(b[0][1] for _p, b in cab_parts)
                cab_hi_y = max(b[1][1] for _p, b in cab_parts)
                cab_hi_z = max(b[1][2] for _p, b in cab_parts)
                cab_nm = str(cab_parts[0][0].get("name") or "body_shell")
                for hp, hb in hood_parts:
                    hnm = str(hp.get("name") or "hood")
                    h_lo_x, h_hi_x = hb[0][0], hb[1][0]
                    h_len = max(0.05, h_hi_x - h_lo_x)
                    overlap_x = max(0.0, min(cab_hi_x, h_hi_x) - max(cab_lo_x, h_lo_x))
                    if (
                        h_lo_x > cab_mid_x
                        and h_hi_x <= cab_hi_x + 0.06
                        and hb[0][1] >= cab_lo_y - 0.10
                        and hb[1][1] <= cab_hi_y + 0.10
                        and hb[1][2] <= cab_hi_z + 0.05
                        and overlap_x >= 0.72 * h_len
                    ):
                        findings.append({
                            "code": "VEHICLE_LANDMARK_BURIED",
                            "severity": "major",
                            "part": hnm,
                            "issue": (
                                f"Vehicle front hood/nose '{hnm}' (X={h_lo_x:.2f}..{h_hi_x:.2f}m) is buried inside body shell "
                                f"'{cab_nm}' (X={cab_lo_x:.2f}..{cab_hi_x:.2f}m), hiding the front nose profile."
                            ),
                            "fix_hint": (
                                f"End `{cab_nm}` (and `roof_panel`) behind the hood at X <= {max(cab_lo_x + 1.5, h_lo_x + 0.06):.2f}m "
                                f"or extend `{hnm}` forward past `{cab_nm}` so the front hood clearly protrudes ahead of the windshield/cabin."
                            ),
                        })

            if cab_parts:
                cab_lo_x = min(b[0][0] for _p, b in cab_parts)
                cab_hi_x = max(b[1][0] for _p, b in cab_parts)
                cab_mid_x = 0.5 * (cab_lo_x + cab_hi_x)
                cab_nm = str(cab_parts[0][0].get("name") or "body_shell")
                front_face_x = max([cab_hi_x] + [b[1][0] for _hp, b in hood_parts])
                for p, pboxes in boxes_by_part:
                    nm = str(p.get("name") or "part")
                    pb = pboxes[0]
                    if re.search(r"(?:^|_)(?:windshield|windscreen|front_glass)(?:_|$|\d)", nm, re.I):
                        if pb[0][0] > cab_mid_x and pb[1][0] <= cab_hi_x + 0.015:
                            findings.append({
                                "code": "VEHICLE_LANDMARK_BURIED",
                                "severity": "major",
                                "part": nm,
                                "issue": (
                                    f"Vehicle windshield '{nm}' (X={pb[0][0]:.2f}..{pb[1][0]:.2f}m) is buried behind the front face "
                                    f"of '{cab_nm}' (max X={cab_hi_x:.2f}m)."
                                ),
                                "fix_hint": (
                                    f"Move `{nm}` forward (or trim `{cab_nm}` behind it) so `{nm}` sits proud at the front cabin face."
                                ),
                            })
                    elif re.search(r"(?:^|_)(?:front_?grille|grille|headlight|headlamp)(?:_|$|\d)", nm, re.I):
                        if pb[0][0] > cab_mid_x and pb[1][0] <= front_face_x - 0.01:
                            findings.append({
                                "code": "VEHICLE_LANDMARK_BURIED",
                                "severity": "major",
                                "part": nm,
                                "issue": (
                                    f"Vehicle front detail '{nm}' (X={pb[0][0]:.2f}..{pb[1][0]:.2f}m) is buried behind the front body "
                                    f"face (X={front_face_x:.2f}m)."
                                ),
                                "fix_hint": f"Bring `{nm}` forward past X={front_face_x + 0.03:.2f}m so it sits proud on the front nose.",
                            })

            # Chassis rails should not poke past the front/rear bumpers or outer body ends
            shell_boxes = [b for _p, b in (cab_parts + hood_parts)] + bumper_boxes
            if not shell_boxes:
                shell_boxes = [b for _p, b in cab_parts]
            if chassis_parts and shell_boxes:
                outer_lo_x = min(b[0][0] for b in shell_boxes)
                outer_hi_x = max(b[1][0] for b in shell_boxes)
                for chp, chb in chassis_parts:
                    chnm = str(chp.get("name") or "chassis_frame")
                    if chb[1][0] > outer_hi_x + 0.04 or chb[0][0] < outer_lo_x - 0.04:
                        findings.append({
                            "code": "VEHICLE_CHASSIS_PROTRUDING",
                            "severity": "major",
                            "part": chnm,
                            "issue": (
                                f"Vehicle chassis frame '{chnm}' (X={chb[0][0]:.2f}..{chb[1][0]:.2f}m) protrudes past the front/rear "
                                f"bumpers/body (X={outer_lo_x:.2f}..{outer_hi_x:.2f}m)."
                            ),
                            "fix_hint": (
                                f"Trim `{chnm}` X span inside [{outer_lo_x + 0.05:.2f}, {outer_hi_x - 0.05:.2f}] so chassis beams do not stick past bumpers."
                            ),
                        })

            # Wheels must sit inside the wheelbase, never poking beyond the front/rear bumper tips
            body_shell_only = [b for _p, b in (cab_parts + hood_parts)]
            if not body_shell_only:
                body_shell_only = [pbs[0] for _p, pbs in veh_body_items]
            if len(wheel_items) >= 2 and body_shell_only:
                sh_lo_x = min(b[0][0] for b in body_shell_only)
                sh_hi_x = max(b[1][0] for b in body_shell_only)
                sh_len = max(0.5, sh_hi_x - sh_lo_x)
                w_min_z = min(b[0][2] for _p, pbs in wheel_items for b in pbs)
                w_max_z = max(b[1][2] for _p, pbs in wheel_items for b in pbs)
                w_diam = max(0.18, w_max_z - w_min_z)
                wheel_cxs = [0.5 * (pbs[0][0][0] + pbs[0][1][0]) for _p, pbs in wheel_items]
                if sh_len >= 2.2 and (max(wheel_cxs) - min(wheel_cxs)) >= 0.8:
                    for wp, wpbs in wheel_items:
                        wnm = str(wp.get("name") or "wheel")
                        wb = wpbs[0]
                        wx = 0.5 * (wb[0][0] + wb[1][0])
                        if wx > 0.0 and (wb[1][0] > sh_hi_x + 0.05 or wx > sh_hi_x - max(0.35 * w_diam, 0.035 * sh_len)):
                            findings.append({
                                "code": "VEHICLE_WHEEL_AT_TIP",
                                "severity": "major",
                                "part": wnm,
                                "issue": (
                                    f"Front wheel '{wnm}' sits at the extreme front tip (center X={wx:.2f}m, extends to {wb[1][0]:.2f}m "
                                    f"vs body front {sh_hi_x:.2f}m) instead of inset under the front hood/cab."
                                ),
                                "fix_hint": (
                                    f"Shift `{wnm}` (and `front_axle_beam`) inward under the front hood/cab behind the front bumper."
                                ),
                            })
                        elif wx < 0.0 and (wb[0][0] < sh_lo_x - 0.05 or wx < sh_lo_x + max(0.45 * w_diam, 0.045 * sh_len)):
                            findings.append({
                                "code": "VEHICLE_WHEEL_AT_TIP",
                                "severity": "major",
                                "part": wnm,
                                "issue": (
                                    f"Rear wheel '{wnm}' sits at the extreme rear tip (center X={wx:.2f}m, extends to {wb[0][0]:.2f}m "
                                    f"vs body rear {sh_lo_x:.2f}m) instead of inset inside the rear wheelbase."
                                ),
                                "fix_hint": (
                                    f"Shift `{wnm}` (and `rear_axle_beam`) forward inside the rear overhang under the chassis."
                                ),
                            })

    # 6) Cross-asset meter-scale explosion & floating foot base guards
    is_arch_asset = (asset_cat_top in ("architecture", "castle", "building")) or bool(_ARCH_RE.search(asset_name_str))
    is_tree_asset = _is_botanical_tree_subject(asset_name_str, asset_cat_top)
    has_wing_or_giant = is_tree_asset or any(_WING_NAME_RE.search(str(p.get("name") or "")) for p in parts) or bool(
        re.search(r"dragon|wyvern|griffin|pegasus|hydra|kaiju|titan|giant|colossus", asset_name_str, re.I)
    )
    if not is_vehicle_asset and not is_arch_asset:
        max_part_span = 6.5 if has_wing_or_giant else 4.0
        max_total_span = 8.5 if has_wing_or_giant else 5.5
        exploded_parts: list[tuple[str, float, float, float]] = []
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "part")
            lo_p, hi_p = pboxes[0]
            sx_p, sy_p, sz_p = hi_p[0] - lo_p[0], hi_p[1] - lo_p[1], hi_p[2] - lo_p[2]
            if max(sx_p, sy_p, sz_p) > max_part_span:
                exploded_parts.append((nm, sx_p, sy_p, sz_p))
        if exploded_parts:
            for nm_e, sx_e, sy_e, sz_e in exploded_parts[:3]:
                findings.append({
                    "code": "EXPLODED_PART_BOUNDS",
                    "severity": "major",
                    "part": nm_e,
                    "issue": (
                        f"Part '{nm_e}' exploded to {sx_e:.2f}x{sy_e:.2f}x{sz_e:.2f}m (limit {max_part_span:.1f}m), "
                        "crushing other features inside giant geometry (usually centimeters written instead of meters)."
                    ),
                    "fix_hint": (
                        f"Rescale `{nm_e}` size and `loft` `stations` (`rx`/`ry`/`z`) into METERS (0.02..0.35m radii), NEVER centimeters."
                    ),
                })
        elif max(total_x, total_y, total_z) > max_total_span:
            findings.append({
                "code": "EXPLODED_PART_BOUNDS",
                "severity": "major",
                "part": "asset",
                "issue": (
                    f"Overall asset bounds ({total_x:.2f}x{total_y:.2f}x{total_z:.2f}m) exceed {max_total_span:.1f}m "
                    "meter-scale character/creature envelope."
                ),
                "fix_hint": "Keep parts positioned and sized in METERS (~1.4..2.4m upright biped or ~0.6..2.2m creature).",
            })
        foot_boxes = [
            (str(p.get("name") or "foot"), pboxes[0])
            for p, pboxes in boxes_by_part
            if re.search(r"(?:^|_)(?:foot|feet|boot|boots|shoe|shoes)(?:_|$|\d)", str(p.get("name") or ""), re.I)
        ]
        has_mount_or_prop_below = any(
            re.search(r"broom|pedestal|plinth|base|rock|mount", str(p.get("name") or ""), re.I)
            for p in parts
        )
        if is_upright_biped and foot_boxes and not has_mount_or_prop_below:
            low_fnm, low_fb = min(foot_boxes, key=lambda kv: kv[1][0][2])
            if low_fb[0][2] > all_lo[2] + 0.35:
                findings.append({
                    "code": "FLOATING_FOOT_BASE",
                    "severity": "major",
                    "part": low_fnm,
                    "issue": (
                        f"Foot/boot '{low_fnm}' bottom Z={low_fb[0][2]:.2f}m sits >0.35m above the lowest "
                        f"asset bound (Z={all_lo[2]:.2f}m), meaning an oversized/misplaced part protrudes below the feet."
                    ),
                    "fix_hint": f"Ensure `{low_fnm}` is the lowest part resting at Z=0.0 and shrink/raise any part hanging below feet.",
                })

    if is_tree_asset:
        for p, _pboxes in boxes_by_part:
            nm = str(p.get("name") or "part")
            prim = str(p.get("primitive") or "").lower()
            if prim in ("beveled_box", "box"):
                findings.append({
                    "code": "TREE_BOX_PRIMITIVE",
                    "severity": "major",
                    "part": nm,
                    "issue": f"Tree part '{nm}' uses blocky primitive `{prim}` instead of organic branching wood or sculpted leaf sprays.",
                    "fix_hint": f"Replace `{nm}` with `botanical_branch` (for trunk/boughs) or `leaf_spray` (for canopy leaves).",
                })
            elif prim in ("sphere", "cone") and re.search(r"(?:canopy|leaf|leaves|foliage|crown|bush|needle)", nm, re.I):
                findings.append({
                    "code": "TREE_BLOB_CANOPY",
                    "severity": "major",
                    "part": nm,
                    "issue": f"Tree foliage '{nm}' uses primitive `{prim}` (lollipop blob/cone) instead of individual 3D `leaf_spray` blades.",
                    "fix_hint": f"Replace `{nm}` with `primitive: leaf_spray` (`leaf_count: 160`, `twig_branches: 5`) anchored at the bough tips.",
                })

    return findings


def snap_slightly_floating_parts(
    bp: dict[str, Any],
    *,
    max_gap_m: float = 0.09,
    overlap_m: float = 0.02,
) -> list[str]:
    """Deterministically weld slightly floating parts into the main body.

    Only parts that are NOT part of the main connected body are moved, and they move as one
    group: a detached leg chain has to travel as a whole, otherwise snapping its members onto
    each other just re-creates the same floating cluster. Parts that are already welded are
    left alone - pulling them onto their nearest neighbour only jitters the asset (an upper
    leg dragged down onto its own shin instead of into the hip socket).

    Mutates `bp` in-place and returns a list of snapped part descriptions.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if len(parts) < 3:
        return []
    groups, _tol = blueprint_part_groups(bp)
    if len(groups) <= 1:
        return []
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    boxes = [part_world_boxes(p, scale_global) for p in parts]
    main = max(groups, key=len)
    snapped: list[str] = []
    for grp in groups:
        if grp is main:
            continue
        best_d = math.inf
        best_vec = [0.0, 0.0, 0.0]
        best_other = ""
        for i in grp:
            for j in main:
                for a in boxes[i]:
                    for b in boxes[j]:
                        d, vec = _aabb_gap(a[0], a[1], b[0], b[1])
                        if d < best_d:
                            best_d, best_vec = d, list(vec)
                            best_other = str(parts[j].get("name") or "")
        if not (0.004 < best_d <= max_gap_m) or not best_other:
            continue
        # Seat the group with a solid overlap so the critic sees one body.
        factor = (best_d + overlap_m) / max(best_d, 1e-6)
        delta = [v * factor / scale_global for v in best_vec]
        # ... but a part that carries the ground contact may not be lifted off the floor.
        limit = blueprint_max_lift(bp, list(grp))
        if delta[2] > 0.0 and limit < math.inf:
            delta[2] = min(delta[2], limit / scale_global)
        moved: list[str] = []
        for i in grp:
            p = parts[i]
            at = p.get("at")
            if not isinstance(at, list) or len(at) != 3:
                continue
            is_midline = (not p.get("mirror_y")) and abs(_as_float(at[1], 0.0)) < 0.015
            try:
                p["at"] = [
                    round(float(at[0]) + delta[0], 4),
                    round(float(at[1]) + (0.0 if is_midline else delta[1]), 4),
                    round(float(at[2]) + delta[2], 4),
                ]
                moved.append(str(p.get("name") or ""))
            except (TypeError, ValueError):
                continue
        if moved:
            snapped.append(f"{','.join(moved)}->{best_other} ({best_d:.3f}m)")
            for i in grp:
                boxes[i] = part_world_boxes(parts[i], scale_global)
    return snapped

def _fmt3(x: float, y: float, z: float) -> str:
    return f"({x:.3f}, {y:.3f}, {z:.3f})"



def _is_vehicle_subject(name: str, brief: str = "") -> bool:
    clean_name = str(name or "").replace("_", " ").strip()
    if _VEHICLE_RE.search(clean_name):
        return True
    # Never override explicit character/creature/building subjects from stray brief words (e.g. "ground plane")
    clean_brief = _strip_injected_brief_annotations(brief).replace("_", " ").strip()
    if _ARCH_RE.search(clean_name) or _QUAD_RE.search(clean_name) or _BIPED_RE.search(clean_name):
        return False
    filtered_brief = _GEOM_PLANE_RE.sub(" ", clean_brief)
    blob = f"{clean_name} {filtered_brief}".strip()
    return bool(_VEHICLE_RE.search(blob))


def slugify_asset(raw: str) -> str:
    """Turn any user asset name (e.g. 'Medieval Castle', 'Cat', 'cat/v1') into a clean recipe slug."""
    s = str(raw or "").strip()
    if "/" in s:
        head, _, tail = s.partition("/")
        if re.fullmatch(r"v\d+", tail.strip(), flags=re.IGNORECASE):
            s = head
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.lower()).strip("_")
    s = re.sub(r"_+", "_", s)
    if not s:
        return "asset"
    if s[0].isdigit():
        s = f"asset_{s}"
    return s[:40]


def classify_archetype(name: str, brief: str = "") -> str:
    """Classify an asset request into one of: architecture, quadruped, biped, prop_creature."""
    primary = f"{name}".strip()
    clean_brief = _strip_injected_brief_annotations(brief)
    combined = f"{name} {clean_brief}".strip()
    # Check title first so e.g. 'Dragon Castle' -> architecture, 'Cat' -> quadruped,
    # 'Knight on Horse' -> biped unless clearly quadruped.
    if _ARCH_RE.search(primary):
        return "architecture"
    if _QUAD_RE.search(primary):
        return "quadruped"
    if _BIPED_RE.search(primary):
        return "biped"
    # Fall back to full clean brief text.
    if _ARCH_RE.search(combined):
        return "architecture"
    if _QUAD_RE.search(combined):
        return "quadruped"
    if _BIPED_RE.search(combined):
        return "biped"
    return "prop_creature"


def resolve_preset_name(raw: str, *, archetype: str = "prop_creature") -> str:
    """Map any preset name or LLM synonym onto one of agentrig-kit's 20 canonical PBR presets."""
    key = re.sub(r"[-\s]+", "_", str(raw or "").strip().lower())
    if key in _PRESET_SET:
        return key
    rules: tuple[tuple[tuple[str, ...], str], ...] = (
        (("emissive", "glow", "neon", "plasma", "magic", "laser", "energy", "lantern", "fire", "flame", "headlight", "taillight", "led"), "emissive_accent"),
        (("translucent_leaf", "petal", "blossom", "sakura", "flower", "subsurface_leaf"), "translucent_leaf"),
        (("moat", "water", "pond", "river", "lagoon", "fountain_water"), "moat_water"),
        (("stained_glass", "translucent_crystal", "arcane_crystal"), "translucent_crystal"),
        (("cloth_banner", "banner", "tapestry", "pennant"), "cloth_banner"),
        (("ceramic", "porcelain", "glass", "windshield", "clearcoat", "lacquer", "enamel", "gloss", "paint", "body_paint", "eye", "gem", "crystal", "window"), "ceramic_gloss"),
        (("fur", "pelt", "mane", "whisker", "fleece", "wool", "feather", "plume", "hair", "coat", "tabby", "calico", "tuxedo", "fluff"), "fur_coat"),
        (("scale", "chitin", "dragon", "reptile", "carapace", "shell", "lizard", "serpent", "wyvern"), "scales_chitin"),
        (("leaf", "leaves", "foliage", "moss", "grass", "vine", "bush", "canopy", "fern", "ivy", "plant", "hedge"), "foliage_leaf"),
        (("bone", "horn", "ivory", "claw", "hoof", "tooth", "teeth", "fang", "antler", "tusk", "beak", "skull"), "bone_horn"),
        (("brick", "terracotta", "cobble", "masonry"), "brick_masonry"),
        (("slate", "shingle", "roof", "thatch", "tile"), "roof_slate"),
        (("stone", "rock", "granite", "marble", "limestone", "concrete", "plaster", "castle", "wall", "flagstone", "pillar"), "carved_stone"),
        (("bark", "trunk", "bough", "twig", "branch", "root"), "tree_bark"),
        (("wood", "oak", "timber", "pine", "plank", "log", "mahogany", "walnut", "bamboo"), "polished_wood"),
        (("chain", "mail", "mesh_metal"), "chainmail"),
        (("gold", "brass", "bronze", "copper", "gilded", "crown", "amber", "bell"), "gilded_gold"),
        (("black", "dark_iron", "gunmetal", "obsidian", "charcoal", "wrought", "cast_iron", "iron_bar"), "blackened_steel"),
        (("titanium", "aluminum", "brushed", "chrome", "silver", "alloy", "mech", "hull"), "brushed_titanium"),
        (("steel", "iron", "metal", "armor", "plate", "blade", "sword", "steel"), "forged_steel"),
        (("leather", "hide", "suede", "saddle", "strap", "belt", "boot", "harness", "bridle", "collar"), "stitched_leather"),
        (("rubber", "tire", "tread", "grip", "vinyl", "matte_dark", "paw_pad", "nose", "pad"), "matte_rubber"),
        (("tabard", "parchment", "cream", "canvas", "linen", "sail", "white_fur"), "cream_tabard"),
        (("straw", "bristle", "broom", "reed", "hay"), "cream_tabard"),
        (("cloth", "fabric", "silk", "velvet", "cape", "cloak", "banner", "robe", "tunic", "ribbon", "flag", "hat", "brim", "skirt", "felt", "dress", "sleeve", "headwear"), "woven_cloth"),
        (("skin", "flesh", "face", "hand", "pink_ear", "inner_ear"), "skin_warm"),
    )
    boundary_tokens = ("face", "hand", "pad", "bell", "eye", "gem", "flag", "hat", "brim", "coat", "hull", "mail", "log")
    for tokens, target in rules:
        for tok in tokens:
            if tok in boundary_tokens:
                if re.search(rf"(?:^|_){re.escape(tok)}s?(?:_|$)", key):
                    return target
            elif tok in key:
                return target
    return _ARCHETYPE_DEFAULT_PRESET.get(archetype, "carved_stone")


def _as_float(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _as_vec3(val: Any, default: tuple[float, float, float]) -> list[float]:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return [round(_as_float(val[i], default[i]), 5) for i in range(3)]
    return [float(default[0]), float(default[1]), float(default[2])]


def _as_rgb(val: Any) -> list[float] | None:
    if not isinstance(val, (list, tuple)) or len(val) < 3:
        return None
    out = [max(0.0, min(1.0, _as_float(val[i], 0.5))) for i in range(3)]
    # Auto-convert 0..255 RGB triples if an LLM emitted byte colors
    if any(_as_float(val[i], 0.0) > 1.5 for i in range(3)):
        out = [max(0.0, min(1.0, _as_float(val[i], 128.0) / 255.0)) for i in range(3)]
    return [round(c, 4) for c in out]


def _clean_part_name(raw: str, idx: int) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip()).strip("_")
    return s or f"part_{idx + 1}"


#: Primitive aliases the normaliser rewrites. The geometry estimator has to resolve them
#: too: a blueprint that has not been normalised yet (a rescued LLM reply, a test fixture)
#: would otherwise be measured with the wrong primitive.
_PRIMITIVE_ALIASES = {
    "box": "beveled_box",
    "cube": "beveled_box",
    "bevel_box": "beveled_box",
    "beveledbox": "beveled_box",
    "cylinder": "capsule",
    "cyl": "capsule",
    "tube": "capsule",
    "ellipsoid": "sphere",
    "ball": "sphere",
    "orb": "sphere",
    "prism": "cone",
    "pyramid": "cone",
    "ring": "torus",
    "disc": "cone",
    "disk": "cone",
    "poly": "extrude_poly",
    "extrude": "extrude_poly",
    "polygon": "extrude_poly",
    "branch": "botanical_branch",
    "tree_branch": "botanical_branch",
    "trunk_branch": "botanical_branch",
    "foliage_cluster": "leaf_spray",
    "leaf_cluster": "leaf_spray",
    "canopy_spray": "leaf_spray",
    "foliage_spray": "leaf_spray",
}


def normalize_blueprint_dict(
    doc: dict[str, Any],
    *,
    name: str,
    archetype: str = "prop_creature",
    ground_to_floor: bool = True,
) -> dict[str, Any]:
    """Deterministically normalize an LLM-authored Blueprint YAML dict so agentrig-kit accepts it cleanly."""
    if isinstance(doc, dict):
        doc, _compiled_joints = rig_styles.compile_joint_blueprint(doc)
    slug = slugify_asset(name)
    asset_in = doc.get("asset") if isinstance(doc.get("asset"), dict) else {}
    cat_map = {
        "biped": "biped",
        "quadruped": "quadruped",
        "architecture": "architecture",
        "prop_creature": "creature",
    }
    raw_cat = str(asset_in.get("category") or cat_map.get(archetype, "prop")).strip().lower()
    asset_out = {
        "name": slugify_asset(str(asset_in.get("name") or slug)),
        "category": raw_cat or cat_map.get(archetype, "prop"),
        "ground_z": round(_as_float(asset_in.get("ground_z"), 0.0), 4),
        "scale": round(max(0.05, _as_float(asset_in.get("scale"), 1.0)), 4),
    }

    # --- Materials ---
    raw_mats = doc.get("materials") if isinstance(doc.get("materials"), dict) else {}
    mats_out: dict[str, dict[str, Any]] = {}
    for mkey, mval in raw_mats.items():
        clean_k = re.sub(r"[^a-zA-Z0-9_]+", "_", str(mkey).strip()).strip("_") or "default"
        if isinstance(mval, str):
            spec_in: dict[str, Any] = {"preset": mval}
        elif isinstance(mval, dict):
            spec_in = mval
        else:
            spec_in = {}
        preset_hint = str(spec_in.get("preset") or clean_k)
        spec_out: dict[str, Any] = {
            "preset": resolve_preset_name(preset_hint, archetype=archetype),
        }
        tint = _as_rgb(spec_in.get("tint") or spec_in.get("color") or spec_in.get("albedo"))
        if tint is not None:
            if spec_out["preset"] in ("matte_rubber", "dark_leather") and max(tint) < 0.13:
                tint = [0.16, 0.165, 0.185]
            elif (
                spec_out["preset"] in ("woven_cloth", "stitched_leather", "fur_coat", "fur_warm", "fur_coarse", "polished_wood", "carved_stone")
                and not any(tok in clean_k for tok in ("pupil", "iris", "shadow_hole", "void"))
                and max(tint) < 0.22
            ):
                mval = max(tint)
                if mval > 0.01:
                    scale_t = 0.24 / mval
                    tint = [round(min(1.0, max(0.08, c * scale_t)), 4) for c in tint]
                else:
                    tint = [0.22, 0.22, 0.25]
            elif _is_vehicle_subject(name, "") and spec_out["preset"] == "ceramic_gloss" and any(
                k in clean_k for k in ("glass", "window", "windshield", "visor", "ceramic")
            ) and max(tint) < 0.30:
                tint = [max(tint[0], 0.24), max(tint[1], 0.40), max(tint[2], 0.56)]
            spec_out["tint"] = tint
        if _is_vehicle_subject(name, "") and re.search(r"(?:body|paint|lacquer|clearcoat|hood|fender|roof|door|panel|spoiler|shell|chassis_paint|car)", clean_k, re.I) and not re.search(r"(?:glass|window|windshield|rubber|tire|brake|caliper|alloy|rim|chrome|steel|carbon)", clean_k, re.I):
            spec_out["preset"] = "ceramic_gloss"
            if spec_in.get("roughness") is None:
                spec_out["roughness"] = 0.14
            if spec_in.get("wear") is None:
                spec_out["wear"] = 0.02
        if spec_in.get("roughness") is not None:
            rval = max(0.04, min(1.0, _as_float(spec_in["roughness"], 0.65)))
            if _is_vehicle_subject(name, "") and spec_out["preset"] == "ceramic_gloss" and any(k in clean_k for k in ("glass", "window", "windshield")) and rval < 0.06:
                rval = 0.06
            spec_out["roughness"] = round(rval, 3)
        if spec_in.get("metallic") is not None:
            spec_out["metallic"] = round(max(0.0, min(1.0, _as_float(spec_in["metallic"], 0.0))), 3)
        if spec_in.get("wear") is not None:
            spec_out["wear"] = round(max(0.0, min(1.0, _as_float(spec_in["wear"], 0.18))), 3)
        if spec_in.get("tiling") is not None:
            spec_out["tiling"] = round(max(0.25, min(12.0, _as_float(spec_in["tiling"], 1.0))), 3)
        emissive = _as_rgb(spec_in.get("emissive"))
        if emissive is not None:
            spec_out["emissive"] = emissive
        mats_out[clean_k] = spec_out

    if not mats_out:
        if _is_botanical_tree_subject(name, ""):
            mats_out["trunk_bark"] = {"preset": "tree_bark", "tint": [0.34, 0.24, 0.16], "roughness": 0.91, "wear": 0.25}
            mats_out["canopy_leaves"] = {"preset": "foliage_leaf", "tint": [0.22, 0.48, 0.19], "roughness": 0.72, "wear": 0.16}
        else:
            mats_out["primary"] = {"preset": _ARCHETYPE_DEFAULT_PRESET.get(archetype, "carved_stone")}
    default_mat = next(iter(mats_out))

    # --- Parts ---
    raw_parts = doc.get("parts") if isinstance(doc.get("parts"), list) else []
    parts_out: list[dict[str, Any]] = []
    used_names: set[str] = set()

    prim_aliases = _PRIMITIVE_ALIASES

    # Pre-scan for double-mirrored left/right sibling pairs (`_L/_R`, `_FL/_FR`, `_RL/_RR`, `_BL/_BR`, `_left/_right`):
    # when the `+Y` left part already sets `mirror_y: true`, drop any redundant right sibling so geometry never overlaps.
    _lr_pairs = (("_fl", "_fr"), ("_rl", "_rr"), ("_bl", "_br"), ("_left", "_right"), ("_l", "_r"))

    def _pair_right(n_lo: str) -> str | None:
        for lsfx, rsfx in _lr_pairs:
            if n_lo.endswith(lsfx) and len(n_lo) > len(lsfx):
                return n_lo[: -len(lsfx)] + rsfx
        if "_left_" in n_lo:
            return n_lo.replace("_left_", "_right_", 1)
        if n_lo.startswith("left_"):
            return "right_" + n_lo[5:]
        return None

    def _pair_left(n_lo: str) -> str | None:
        for lsfx, rsfx in _lr_pairs:
            if n_lo.endswith(rsfx) and len(n_lo) > len(rsfx):
                return n_lo[: -len(rsfx)] + lsfx
        if "_right_" in n_lo:
            return n_lo.replace("_right_", "_left_", 1)
        if n_lo.startswith("right_"):
            return "left_" + n_lo[6:]
        return None

    mirrored_right_drops: set[str] = set()
    all_raw_names: set[str] = set()
    for raw_p in raw_parts:
        if not isinstance(raw_p, dict):
            continue
        nm = _clean_part_name(str(raw_p.get("name") or ""), 0)
        nlo = nm.lower()
        all_raw_names.add(nlo)
        mir = bool(raw_p.get("mirror_y") if "mirror_y" in raw_p else raw_p.get("mirror", False))
        if mir:
            rcand = _pair_right(nlo)
            if rcand:
                mirrored_right_drops.add(rcand)
            elif not re.search(r"_(?:l|r|left|right|fl|fr|rl|rr|bl|br)$", nlo):
                for dup_sfx in ("_l", "_r", "_left", "_right"):
                    mirrored_right_drops.add(nlo + dup_sfx)

    for idx, raw_p in enumerate(raw_parts):
        if not isinstance(raw_p, dict):
            continue
        p = dict(raw_p)
        base_name = _clean_part_name(str(p.get("name") or f"part_{idx + 1}"), idx)
        mirror_y = bool(p.get("mirror_y") if "mirror_y" in p else p.get("mirror", False))
        blo_nm = base_name.lower()
        if blo_nm in mirrored_right_drops:
            continue
        lcand = _pair_left(blo_nm)
        if mirror_y and lcand and lcand in all_raw_names:
            mirror_y = False
        at_pre = _as_vec3(p.get("at", p.get("pos", p.get("position"))), (0.0, 0.0, 0.0))
        if mirror_y:
            if abs(at_pre[1]) < 0.004 and not re.search(r"(?:^(?:left|right)_|_(?:l|r|left|right|fl|fr|rl|rr|bl|br)(?:$|_))", base_name, re.I):
                mirror_y = False
            elif at_pre[1] < -0.004:
                at_pre[1] = abs(at_pre[1])
                p["at"] = at_pre

        # Avoid duplicate mesh names (accounting for mirror_y `_L` / `_R` expansion)
        cand = base_name
        suffix = 2
        while True:
            expanded = {f"{cand}_L", f"{cand}_R"} if mirror_y else {cand}
            if not (expanded & used_names):
                used_names |= expanded
                break
            cand = f"{base_name}_{suffix}"
            suffix += 1

        mat_ref = re.sub(r"[^a-zA-Z0-9_]+", "_", str(p.get("material") or default_mat).strip()).strip("_")
        if mat_ref not in mats_out:
            # Create a matching material automatically instead of failing
            if mat_ref:
                mats_out[mat_ref] = {"preset": resolve_preset_name(mat_ref, archetype=archetype)}
            else:
                mat_ref = default_mat

        tier = str(p.get("tier") or "primary").strip().lower()
        if tier not in ("primary", "secondary", "tertiary"):
            tier = "primary"

        at = _as_vec3(p.get("at") if "at" in p else (p.get("pos") if "pos" in p else p.get("position")), (0.0, 0.0, 0.0))
        rot = _as_vec3(p.get("rot") if "rot" in p else p.get("rotation"), (0.0, 0.0, 0.0))
        scale = [max(0.01, abs(v)) for v in _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))]

        subdiv = int(max(0, min(2, round(_as_float(p.get("subdiv_levels", p.get("subdiv", 0)), 0)))))
        smooth = int(max(0, min(6, round(_as_float(p.get("smooth_passes", p.get("smooth", 0)), 0)))))

        raw_prim = str(p.get("primitive") or p.get("type") or p.get("kind") or "beveled_box").strip().lower()
        raw_prim = re.sub(r"[-\s]+", "_", raw_prim)
        prim = prim_aliases.get(raw_prim, raw_prim)

        part_out: dict[str, Any] = {
            "name": cand,
            "tier": tier,
            "material": mat_ref,
            "at": at,
            "rot": rot,
            "scale": [round(s, 4) for s in scale],
            "mirror_y": mirror_y,
        }
        if p.get("crease_deg") is not None:
            part_out["crease_deg"] = round(max(10.0, min(175.0, _as_float(p["crease_deg"], 45.0))), 1)
        if subdiv > 0:
            part_out["subdiv_levels"] = subdiv
        if smooth > 0:
            part_out["smooth_passes"] = smooth
        if p.get("attach_to"):
            part_out["attach_to"] = str(p["attach_to"]).strip()

        # Primitive-specific validation & recovery
        if prim == "loft":
            raw_st = p.get("stations") if isinstance(p.get("stations"), list) else []
            stations: list[dict[str, float]] = []
            for st in raw_st:
                if isinstance(st, (list, tuple)) and len(st) >= 2:
                    z_v = _as_float(st[0], 0.0)
                    rx_v = abs(_as_float(st[1], 0.0))
                    ry_v = abs(_as_float(st[2], rx_v)) if len(st) >= 3 else rx_v
                    ox_v = _as_float(st[3], 0.0) if len(st) >= 4 else 0.0
                    oy_v = _as_float(st[4], 0.0) if len(st) >= 5 else 0.0
                    sq_v = _as_float(st[5], 2.0) if len(st) >= 6 else 2.0
                elif isinstance(st, dict):
                    z_v = _as_float(st.get("z", st.get("h", st.get("height", st.get("pos_z", st.get("offset_z"))))), 0.0)
                    vec_r = None
                    vec_half = False
                    for vk in ("radii", "r", "radius"):
                        if isinstance(st.get(vk), (list, tuple)) and len(st.get(vk)) >= 2:
                            vec_r = st.get(vk)
                            break
                    if vec_r is None:
                        for vk in ("size", "dimensions", "dims"):
                            if isinstance(st.get(vk), (list, tuple)) and len(st.get(vk)) >= 2:
                                vec_r = st.get(vk)
                                vec_half = True
                                break
                    if vec_r is not None:
                        rx_v = abs(_as_float(vec_r[0], 0.0)) * (0.5 if vec_half else 1.0)
                        ry_v = abs(_as_float(vec_r[1], rx_v)) * (0.5 if vec_half else 1.0)
                    else:
                        rx_v = abs(_as_float(
                            st.get("rx", st.get("r_x", st.get("radius_x", st.get("rad_x", st.get("x_radius", st.get("x_r", st.get("sx", st.get("r", st.get("radius", st.get("rad")))))))))),
                            0.0,
                        ))
                        if rx_v <= 0.006:
                            w_v = abs(_as_float(st.get("width", st.get("w", st.get("dx", st.get("diameter", st.get("diam_x"))))), 0.0))
                            if w_v > 0.012:
                                rx_v = 0.5 * w_v
                        ry_v = abs(_as_float(
                            st.get("ry", st.get("r_y", st.get("radius_y", st.get("rad_y", st.get("y_radius", st.get("y_r", st.get("sy", st.get("rz", st.get("r", st.get("radius", st.get("rad"))))))))))),
                            0.0,
                        ))
                        if ry_v <= 0.006:
                            d_v = abs(_as_float(st.get("depth", st.get("d", st.get("dy", st.get("diameter_y", st.get("diameter"))))), 0.0))
                            if d_v > 0.012:
                                ry_v = 0.5 * d_v
                    ox_v = _as_float(st.get("ox", st.get("offset_x")), 0.0)
                    oy_v = _as_float(st.get("oy", st.get("offset_y")), 0.0)
                    sq_v = _as_float(st.get("squareness", st.get("sq")), 2.0)
                else:
                    continue
                if rx_v <= 0.006 and ry_v <= 0.006:
                    rx_v = ry_v = 0.06
                elif rx_v <= 0.006:
                    rx_v = ry_v
                elif ry_v <= 0.006:
                    ry_v = rx_v
                stations.append({
                    "z": round(z_v, 5),
                    "rx": round(max(0.008, rx_v), 5),
                    "ry": round(max(0.008, ry_v), 5),
                    "ox": round(ox_v, 5),
                    "oy": round(oy_v, 5),
                    "squareness": round(max(1.2, min(8.0, sq_v)), 3),
                })
            if len(stations) >= 2:
                stations.sort(key=lambda s: s["z"])
                for si in range(1, len(stations)):
                    if stations[si]["z"] <= stations[si - 1]["z"] + 0.0025:
                        stations[si]["z"] = round(stations[si - 1]["z"] + 0.004, 5)
                part_out["primitive"] = "loft"
                part_out["stations"] = stations
                part_out["segments"] = int(max(8, min(48, round(_as_float(p.get("segments"), 20)))))
                if "cap_bottom" in p:
                    part_out["cap_bottom"] = bool(p["cap_bottom"])
                if "cap_top" in p:
                    part_out["cap_top"] = bool(p["cap_top"])
                if p.get("flute_count"):
                    part_out["flute_count"] = int(max(0, min(32, round(_as_float(p["flute_count"], 0)))))
                    part_out["flute_amp"] = round(max(0.0, min(0.35, _as_float(p.get("flute_amp"), 0.02))), 4)
            else:
                prim = "capsule"

        if prim == "lathe":
            raw_prof = p.get("profile") if isinstance(p.get("profile"), list) else []
            prof: list[list[float]] = []
            for pt in raw_prof:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    r_raw = _as_float(pt[0], 0.05)
                    z_raw = _as_float(pt[1], 0.0)
                elif isinstance(pt, dict):
                    r_raw = _as_float(pt.get("r", pt.get("radius", pt.get("rx", pt.get("r_x", pt.get("x"))))), -1.0)
                    z_raw = _as_float(pt.get("z", pt.get("y", pt.get("h", pt.get("height")))), 0.0)
                    if r_raw < 0.0:
                        continue
                else:
                    continue
                r_pt = round(max(0.004, abs(r_raw)), 5)
                z_pt = round(z_raw, 5)
                if prof and abs(r_pt - prof[-1][0]) < 1e-4 and abs(z_pt - prof[-1][1]) < 1e-4:
                    continue
                prof.append([r_pt, z_pt])
            if len(prof) < 2:
                r_out = abs(_as_float(p.get("r_outer", p.get("r_bottom", p.get("r", p.get("radius")))), 0.0))
                if r_out <= 0.005 and _as_float(p.get("diameter"), 0.0) > 0.01:
                    r_out = 0.5 * abs(_as_float(p.get("diameter"), 0.0))
                if r_out > 0.008:
                    r_in = max(0.004, min(r_out * 0.65, abs(_as_float(p.get("r_inner", p.get("r_top", r_out * 0.35)), r_out * 0.35))))
                    h_lathe = max(0.012, abs(_as_float(p.get("h", p.get("height", p.get("len", p.get("thickness", 0.03)))), 0.03)))
                    prof = [[round(r_in, 5), 0.0], [round(r_out, 5), round(h_lathe * 0.45, 5)], [round(r_in, 5), round(h_lathe, 5)]]
            if len(prof) >= 2:
                z_lo = min(pt[1] for pt in prof)
                if abs(z_lo) > 0.25 and abs(_as_float(p.get("at", [0, 0, 0])[2] if isinstance(p.get("at"), list) and len(p.get("at")) >= 3 else 0.0, 0.0)) < 0.25:
                    for pt in prof:
                        pt[1] = round(pt[1] - z_lo, 5)
                    at_cur = part_out.get("at")
                    if isinstance(at_cur, list) and len(at_cur) >= 3:
                        at_cur[2] = round(_as_float(at_cur[2], 0.0) + z_lo, 5)
            if len(prof) >= 2 and any(pt[0] > 0.005 for pt in prof):
                part_out["primitive"] = "lathe"
                part_out["profile"] = prof
                part_out["segments"] = int(max(8, min(48, round(_as_float(p.get("segments"), 20)))))
                if p.get("flute_count"):
                    part_out["flute_count"] = int(max(0, min(32, round(_as_float(p["flute_count"], 0)))))
                    part_out["flute_amp"] = round(max(0.0, min(0.35, _as_float(p.get("flute_amp"), 0.02))), 4)
            else:
                if re.search(r"(?:brim|hat_base|skirt|wheel|tire|shield|disc|disk|plate|plinth)", cand, re.I):
                    prim = "cone"
                else:
                    prim = "capsule"

        if prim == "extrude_poly":
            raw_pts = p.get("points") if isinstance(p.get("points"), list) else []
            pts: list[list[float]] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    px, py = round(_as_float(pt[0], 0.0), 5), round(_as_float(pt[1], 0.0), 5)
                    # Deduplicate consecutive identical/near-identical vertices (prevents zero-area side quads)
                    if not pts or math.hypot(px - pts[-1][0], py - pts[-1][1]) >= 0.002:
                        pts.append([px, py])
            # Strip duplicate closing vertex matching first vertex
            while len(pts) >= 2 and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 0.002:
                pts.pop()
            # Drop strictly collinear intermediate vertices so ear-clipping triangulation has zero degenerate tris
            if len(pts) >= 4:
                clean_pts: list[list[float]] = []
                n_p = len(pts)
                for idx_p in range(n_p):
                    a = pts[(idx_p - 1) % n_p]
                    b = pts[idx_p]
                    c = pts[(idx_p + 1) % n_p]
                    cross2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                    if cross2 >= 1e-6:
                        clean_pts.append(b)
                if len(clean_pts) >= 3:
                    pts = clean_pts
            if len(pts) >= 3:
                depth = max(0.006, abs(_as_float(p.get("depth", p.get("h", 0.04)), 0.04)))
                bevel = max(0.0, min(depth * 0.4, _as_float(p.get("bevel"), 0.006)))
                part_out["primitive"] = "extrude_poly"
                part_out["points"] = pts
                part_out["depth"] = round(depth, 5)
                part_out["bevel"] = round(bevel, 5)
            else:
                prim = "beveled_box"

        if prim == "capsule":
            sz_cap = p.get("size") if isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3 else None
            r_raw = p.get("r", p.get("radius", p.get("rad", p.get("rx", p.get("r_x")))))
            if r_raw is None and p.get("diameter") is not None:
                r_raw = 0.5 * abs(_as_float(p.get("diameter"), 0.12))
            if r_raw is None and p.get("width") is not None:
                r_raw = 0.5 * abs(_as_float(p.get("width"), 0.12))
            if r_raw is None and sz_cap is not None:
                dims = sorted(abs(_as_float(v, 0.12)) for v in sz_cap[:3])
                r_raw = 0.5 * dims[1]
            r = max(0.004, abs(_as_float(r_raw, 0.06)))
            len_raw = p.get("len", p.get("length", p.get("h", p.get("height", p.get("l", p.get("span", p.get("depth")))))))
            if len_raw is None and sz_cap is not None:
                len_raw = max(abs(_as_float(v, 0.18)) for v in sz_cap[:3])
            length = max(0.0, abs(_as_float(len_raw, 0.18)))
            axis = str(p.get("axis") or "z").strip().lower()
            if axis not in ("x", "y", "z"):
                axis = "z"
            rx_d, ry_d, rz_d = part_out["rot"]
            if axis == "x" and abs(rx_d) <= 8.0 and abs(abs(ry_d) - 90.0) <= 8.0 and abs(rz_d) <= 8.0:
                axis = "z"
            elif axis == "y" and abs(abs(rx_d) - 90.0) <= 8.0 and abs(ry_d) <= 8.0 and abs(rz_d) <= 8.0:
                axis = "z"
            part_out["primitive"] = "capsule"
            part_out["r"] = round(r, 5)
            part_out["len"] = round(length, 5)
            part_out["axis"] = axis
            part_out["segments"] = int(max(8, min(36, round(_as_float(p.get("segments"), 20)))))
            part_out["rings"] = int(max(4, min(16, round(_as_float(p.get("rings"), 8)))))
        elif prim == "sphere":
            r_vec = None
            r_half = False
            for rk in ("r", "radius", "radii"):
                if isinstance(p.get(rk), (list, tuple)) and len(p.get(rk)) >= 3:
                    r_vec = p.get(rk)
                    break
            if r_vec is None and isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3:
                r_vec = p.get("size")
                r_half = True
            if r_vec is not None:
                rx_s = max(0.004, abs(_as_float(r_vec[0], 0.10)) * (0.5 if r_half else 1.0))
                ry_s = max(0.004, abs(_as_float(r_vec[1], 0.10)) * (0.5 if r_half else 1.0))
                rz_s = max(0.004, abs(_as_float(r_vec[2], 0.10)) * (0.5 if r_half else 1.0))
                r = max(rx_s, ry_s, rz_s)
                if part_out["scale"] == [1.0, 1.0, 1.0] and r > 0.004:
                    part_out["scale"] = [round(rx_s / r, 4), round(ry_s / r, 4), round(rz_s / r, 4)]
            else:
                r_raw_s = p.get("r", p.get("radius", p.get("rad")))
                if r_raw_s is None and p.get("diameter") is not None:
                    r_raw_s = 0.5 * abs(_as_float(p.get("diameter"), 0.20))
                r = max(0.004, abs(_as_float(r_raw_s, 0.10)))
            part_out["primitive"] = "sphere"
            part_out["r"] = round(r, 5)
            part_out["segments"] = int(max(10, min(36, round(_as_float(p.get("segments"), 20)))))
            part_out["rings"] = int(max(6, min(24, round(_as_float(p.get("rings"), 14)))))
        elif prim == "cone":
            sz_c = p.get("size") if isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3 else None
            is_disc = raw_prim in ("disc", "disk") or (prim == "cone" and raw_prim == "lathe" and re.search(r"(?:brim|hat_base|skirt|wheel|tire|shield|disc|disk|plate|plinth)", cand, re.I))
            rb_def = 0.26 if is_disc else 0.08
            rb_raw = p.get("r_bottom", p.get("radius_bottom", p.get("rb", p.get("r1", p.get("r", p.get("radius"))))))
            if rb_raw is None and p.get("diameter") is not None:
                rb_raw = 0.5 * abs(_as_float(p.get("diameter"), rb_def * 2.0))
            if rb_raw is None and sz_c is not None:
                rb_raw = 0.5 * max(abs(_as_float(sz_c[0], rb_def * 2.0)), abs(_as_float(sz_c[1], rb_def * 2.0)))
            rb = max(0.0, abs(_as_float(rb_raw, rb_def)))
            rt_def = rb if raw_prim in ("disc", "disk") else (0.14 if is_disc else 0.01)
            rt = max(0.0, abs(_as_float(p.get("r_top", p.get("radius_top", p.get("rt", p.get("r2", rt_def)))), rt_def)))
            if rb < 0.004 and rt < 0.004:
                rb = 0.05
            h_def = 0.035 if is_disc else 0.16
            h_raw = p.get("h", p.get("height", p.get("len", p.get("length", p.get("thickness", p.get("depth"))))))
            if h_raw is None and sz_c is not None:
                h_raw = abs(_as_float(sz_c[2], h_def))
            h = max(0.006, abs(_as_float(h_raw, h_def)))
            part_out["primitive"] = "cone"
            part_out["r_bottom"] = round(rb, 5)
            part_out["r_top"] = round(rt, 5)
            part_out["h"] = round(h, 5)
            part_out["segments"] = int(max(6, min(36, round(_as_float(p.get("segments"), 20)))))
        elif prim == "torus":
            maj = max(0.008, abs(_as_float(p.get("major_r", p.get("r", 0.12)), 0.12)))
            mnr = max(0.003, abs(_as_float(p.get("minor_r", p.get("tube_r", 0.025)), 0.025)))
            part_out["primitive"] = "torus"
            part_out["major_r"] = round(maj, 5)
            part_out["minor_r"] = round(mnr, 5)
            part_out["segments"] = int(max(10, min(36, round(_as_float(p.get("segments"), 24)))))
            part_out["tube_segments"] = int(max(6, min(24, round(_as_float(p.get("tube_segments"), 12)))))
        elif prim == "botanical_branch":
            raw_pts = p.get("points") if isinstance(p.get("points"), list) else []
            pts_out: list[list[float]] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                    px = _as_float(pt[0], 0.0)
                    py = _as_float(pt[1], 0.0)
                    pz = _as_float(pt[2], 0.0)
                    pr = max(0.005, abs(_as_float(pt[3], 0.08))) if len(pt) >= 4 else 0.08
                    pts_out.append([round(px, 5), round(py, 5), round(pz, 5), round(pr, 5)])
                elif isinstance(pt, dict):
                    px = _as_float(pt.get("x"), 0.0)
                    py = _as_float(pt.get("y"), 0.0)
                    pz = _as_float(pt.get("z"), 0.0)
                    pr = max(0.005, abs(_as_float(pt.get("r", pt.get("radius", 0.08)), 0.08)))
                    pts_out.append([round(px, 5), round(py, 5), round(pz, 5), round(pr, 5)])
            if len(pts_out) < 2:
                pts_out = [[0.0, 0.0, 0.0, 0.24], [0.04, 0.01, 0.9, 0.16], [0.08, -0.02, 1.8, 0.09]]
            part_out["primitive"] = "botanical_branch"
            part_out["points"] = pts_out
            part_out["segments"] = int(max(6, min(36, round(_as_float(p.get("segments"), 16)))))
            fc = int(max(0, min(12, round(_as_float(p.get("flute_count"), 0)))))
            if fc > 0:
                part_out["flute_count"] = fc
                part_out["flute_amp"] = round(max(0.0, min(0.45, _as_float(p.get("flute_amp"), 0.22))), 4)
            fd = int(max(0, min(3, round(_as_float(p.get("fork_depth"), 1)))))
            part_out["fork_depth"] = fd
            part_out["fork_count"] = int(max(0, min(6, round(_as_float(p.get("fork_count"), 3)))))
            if p.get("seed") is not None:
                part_out["seed"] = int(max(1, round(_as_float(p.get("seed"), 1))))
        elif prim == "leaf_spray":
            sp_raw = p.get("spread") if isinstance(p.get("spread"), (list, tuple)) and len(p.get("spread")) >= 3 else None
            if sp_raw is None and isinstance(p.get("size"), (list, tuple)) and len(p.get("size")) >= 3:
                sp_raw = [0.5 * abs(_as_float(v, 0.9)) for v in p["size"][:3]]
            if sp_raw is None:
                rr = max(0.15, abs(_as_float(p.get("r", p.get("radius", 0.55)), 0.55)))
                sp_raw = [rr, rr, rr * 0.65]
            spread = [round(max(0.08, abs(_as_float(sp_raw[k], 0.55))), 4) for k in range(3)]
            part_out["primitive"] = "leaf_spray"
            part_out["spread"] = spread
            part_out["leaf_count"] = int(max(20, min(800, round(_as_float(p.get("leaf_count"), 150)))))
            part_out["leaf_len"] = round(max(0.03, min(0.45, _as_float(p.get("leaf_len"), 0.13))), 4)
            part_out["leaf_width"] = round(max(0.012, min(0.28, _as_float(p.get("leaf_width"), 0.068))), 4)
            lstyle = str(p.get("leaf_style") or _infer_leaf_style(name, cand)).strip().lower()
            if lstyle not in ("broadleaf", "lanceolate", "needle", "blossom"):
                lstyle = _infer_leaf_style(name, lstyle)
            part_out["leaf_style"] = lstyle
            part_out["twig_branches"] = int(max(0, min(12, round(_as_float(p.get("twig_branches"), 5)))))
            if p.get("seed") is not None:
                part_out["seed"] = int(max(1, round(_as_float(p.get("seed"), 42))))
            part_out.pop("subdiv_levels", None)
            part_out.pop("smooth_passes", None)
        elif "primitive" not in part_out:
            raw_sz = p.get("size") or p.get("extents") or p.get("dimensions") or p.get("dims")
            if not (isinstance(raw_sz, (list, tuple)) and len(raw_sz) >= 3):
                wx = p.get("width", p.get("w", p.get("dx")))
                dy = p.get("depth", p.get("d", p.get("dy")))
                hz = p.get("height", p.get("h", p.get("dz")))
                if wx is not None or dy is not None or hz is not None:
                    raw_sz = [_as_float(wx, 0.20), _as_float(dy, 0.20), _as_float(hz, 0.20)]
            sz = [max(0.006, abs(v)) for v in _as_vec3(raw_sz, (0.20, 0.20, 0.20))]
            bev = max(0.0, min(min(sz) * 0.42, _as_float(p.get("bevel"), min(sz) * 0.10)))
            part_out["primitive"] = "beveled_box"
            part_out["size"] = [round(v, 5) for v in sz]
            part_out["bevel"] = round(bev, 5)
            part_out["segments"] = int(max(1, min(8, round(_as_float(p.get("segments"), 3)))))

        parts_out.append(part_out)

    result = {
        "version": 1,
        "asset": asset_out,
        "materials": mats_out,
        "parts": parts_out,
    }
    if parts_out and _is_vehicle_subject(asset_out["name"], ""):
        scale_g = max(0.05, asset_out["scale"])
        wheel_cxs = [
            0.5 * (b[0][0] + b[1][0])
            for p in parts_out
            if _WHEEL_NAME_RE.search(str(p.get("name") or ""))
            for b in part_world_boxes(p, scale_g)[:1]
        ]
        if len(wheel_cxs) >= 2 and min(wheel_cxs) < -0.35 and max(wheel_cxs) > 0.35:
            wheel_mid_x = 0.5 * (min(wheel_cxs) + max(wheel_cxs))
            for p in parts_out:
                nm = str(p.get("name") or "")
                if not re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage|chassis|undertray|frame|roof)", nm, re.I):
                    continue
                if re.search(r"(?:hood|bonnet|bumper|grille|spoiler|wing|diffuser|splitter|mirror|headlight|taillight|window)", nm, re.I):
                    continue
                pbs = part_world_boxes(p, scale_g)
                if not pbs:
                    continue
                lo_x, hi_x = pbs[0][0][0], pbs[0][1][0]
                if (hi_x - lo_x) >= 1.5 and (lo_x > -0.15 or hi_x < 0.15):
                    dx_world = wheel_mid_x - 0.5 * (lo_x + hi_x)
                    p["at"][0] = round(p["at"][0] + dx_world / scale_g, 5)
    if parts_out and ground_to_floor:
        lo, _hi = estimate_blueprint_bounds(result)
        dz = asset_out["ground_z"] - lo[2]
        if math.isfinite(dz) and abs(dz) > 0.015:
            scale_g = max(0.05, asset_out["scale"])
            shift = dz / scale_g
            for p in parts_out:
                p["at"][2] = round(p["at"][2] + shift, 5)
    return result


def parse_blueprint_yaml(
    reply: str,
    *,
    name: str,
    archetype: str = "prop_creature",
    min_parts: int = 4,
    ground_to_floor: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Extract, parse, and deterministically normalize an LLM YAML/JSON blueprint reply."""
    raw = rewrite.parse_blueprint(reply)
    is_json_text = raw.lstrip().startswith("{")
    if not raw or (not is_json_text and len(raw.splitlines()) < 5) or len(raw) < 40:
        return None, f"reply too short to be a blueprint ({len(raw.splitlines())} lines)"
    try:
        parsed = json.loads(raw) if is_json_text else yaml.safe_load(raw)
    except Exception as e:  # noqa: BLE001
        return None, f"invalid YAML/JSON blueprint: {e}"
    if not isinstance(parsed, dict) or not isinstance(parsed.get("parts"), list):
        return None, "blueprint must be a mapping containing a `parts` list"
    norm = normalize_blueprint_dict(parsed, name=name, archetype=archetype, ground_to_floor=ground_to_floor)
    if len(norm["parts"]) < min_parts:
        return None, f"blueprint has only {len(norm['parts'])} valid part(s) (need at least {min_parts})"
    return norm, "ok"


def _rot_xyz(vx: float, vy: float, vz: float, rx_d: float, ry_d: float, rz_d: float) -> tuple[float, float, float]:
    """Exact Euler XYZ rotation R = Rz(rz) * Ry(ry) * Rx(rx) matching Rust `agentrig-kit/src/geom.rs`."""
    rx, ry, rz = math.radians(rx_d), math.radians(ry_d), math.radians(rz_d)
    cx, sx = math.cos(rx), math.sin(rx)
    vy, vz = vy * cx - vz * sx, vy * sx + vz * cx
    cy, sy = math.cos(ry), math.sin(ry)
    vx, vz = vx * cy + vz * sy, -vx * sy + vz * cy
    cz, sz = math.cos(rz), math.sin(rz)
    vx, vy = vx * cz - vy * sz, vx * sz + vy * cz
    return vx, vy, vz


def _part_local_extents(p: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    """Return local `(x_lo, x_hi, y_lo, y_hi, z_lo, z_hi)` before rotation/translation."""
    sc = _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))
    prim = str(p.get("primitive") or "").strip().lower()
    prim = _PRIMITIVE_ALIASES.get(prim, prim)
    x_lo, x_hi = -0.08, 0.08
    y_lo, y_hi = -0.08, 0.08
    z_lo, z_hi = -0.08, 0.08
    if prim == "beveled_box":
        sz = _as_vec3(p.get("size"), (0.2, 0.2, 0.2))
        x_lo, x_hi = -0.5 * sz[0], 0.5 * sz[0]
        y_lo, y_hi = -0.5 * sz[1], 0.5 * sz[1]
        z_lo, z_hi = -0.5 * sz[2], 0.5 * sz[2]
    elif prim == "sphere":
        r = _as_float(p.get("r"), 0.1)
        x_lo, x_hi = -r, r
        y_lo, y_hi = -r, r
        z_lo, z_hi = -r, r
    elif prim == "capsule":
        r = _as_float(p.get("r"), 0.06)
        ln = _as_float(p.get("len"), 0.18)
        axis = str(p.get("axis") or "z").lower()
        half = 0.5 * ln + r
        hx = half if axis == "x" else r
        hy = half if axis == "y" else r
        hz = half if axis == "z" else r
        x_lo, x_hi = -hx, hx
        y_lo, y_hi = -hy, hy
        z_lo, z_hi = -hz, hz
    elif prim == "cone":
        r = max(_as_float(p.get("r_bottom"), 0.08), _as_float(p.get("r_top"), 0.0))
        h = _as_float(p.get("h"), 0.16)
        x_lo, x_hi = -r, r
        y_lo, y_hi = -r, r
        z_lo, z_hi = -0.5 * h, 0.5 * h
    elif prim == "torus":
        r = _as_float(p.get("major_r"), 0.12) + _as_float(p.get("minor_r"), 0.025)
        m = _as_float(p.get("minor_r"), 0.025)
        x_lo, x_hi = -r, r
        y_lo, y_hi = -r, r
        z_lo, z_hi = -m, m
    elif prim == "loft":
        sts = p.get("stations") or []
        if sts:
            zs = [_as_float(s.get("z"), 0.0) for s in sts]
            rx = max(_as_float(s.get("rx"), 0.05) + abs(_as_float(s.get("ox"), 0.0)) for s in sts)
            ry = max(_as_float(s.get("ry"), 0.05) + abs(_as_float(s.get("oy"), 0.0)) for s in sts)
            x_lo, x_hi = -rx, rx
            y_lo, y_hi = -ry, ry
            z_lo, z_hi = min(zs), max(zs)
            if z_hi - z_lo < 0.02:
                mid = 0.5 * (z_lo + z_hi)
                z_lo, z_hi = mid - 0.01, mid + 0.01
    elif prim == "lathe":
        prof = p.get("profile") or []
        if prof:
            rs = [abs(_as_float(pt[0], 0.05)) for pt in prof]
            zs = [_as_float(pt[1], 0.0) for pt in prof]
            rm = max(rs)
            x_lo, x_hi = -rm, rm
            y_lo, y_hi = -rm, rm
            z_lo, z_hi = min(zs), max(zs)
            if z_hi - z_lo < 0.02:
                mid = 0.5 * (z_lo + z_hi)
                z_lo, z_hi = mid - 0.01, mid + 0.01
    elif prim == "extrude_poly":
        pts = p.get("points") or []
        if pts:
            xs = [_as_float(pt[0], 0.0) for pt in pts]
            ys = [_as_float(pt[1], 0.0) for pt in pts]
            d = _as_float(p.get("depth"), 0.04)
            x_lo, x_hi = min(xs), max(xs)
            y_lo, y_hi = min(ys), max(ys)
            z_lo, z_hi = -0.5 * d, 0.5 * d
    elif prim == "botanical_branch":
        pts = p.get("points") or []
        if pts:
            xs0 = [_as_float(pt[0], 0.0) - abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            xs1 = [_as_float(pt[0], 0.0) + abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            ys0 = [_as_float(pt[1], 0.0) - abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            ys1 = [_as_float(pt[1], 0.0) + abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08)) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            zs0 = [_as_float(pt[2], 0.0) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            zs1 = [_as_float(pt[2], 0.0) for pt in pts if isinstance(pt, (list, tuple)) and len(pt) >= 3]
            if xs0:
                x_lo, x_hi = min(xs0), max(xs1)
                y_lo, y_hi = min(ys0), max(ys1)
                z_lo, z_hi = min(zs0), max(zs1)
    elif prim == "leaf_spray":
        sp = _as_vec3(p.get("spread"), (0.55, 0.55, 0.35))
        ll = _as_float(p.get("leaf_len"), 0.13)
        x_lo, x_hi = -(sp[0] + 0.5 * ll), sp[0] + 0.5 * ll
        y_lo, y_hi = -(sp[1] + 0.5 * ll), sp[1] + 0.5 * ll
        z_lo, z_hi = -(sp[2] * 0.65), sp[2] + 0.5 * ll
    return (
        x_lo * sc[0], x_hi * sc[0],
        y_lo * sc[1], y_hi * sc[1],
        z_lo * sc[2], z_hi * sc[2],
    )


def _part_local_sample_points(p: dict[str, Any]) -> list[tuple[float, float, float]]:
    """Return tight local-space extremal sample points (scaled by part.scale) matching Rust `geom.rs`."""
    sc = _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))
    prim = str(p.get("primitive") or "").strip().lower()
    prim = _PRIMITIVE_ALIASES.get(prim, prim)
    pts: list[tuple[float, float, float]] = []
    if prim == "loft":
        sts = p.get("stations") or []
        for s in sts:
            if not isinstance(s, dict):
                continue
            z = _as_float(s.get("z"), 0.0)
            rx = abs(_as_float(s.get("rx"), 0.05))
            ry = abs(_as_float(s.get("ry"), 0.05))
            ox = _as_float(s.get("ox"), 0.0)
            oy = _as_float(s.get("oy"), 0.0)
            for sx in (ox - rx, ox + rx):
                for sy in (oy - ry, oy + ry):
                    pts.append((sx * sc[0], sy * sc[1], z * sc[2]))
    elif prim == "lathe":
        prof = p.get("profile") or []
        for pt in prof:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                r = abs(_as_float(pt[0], 0.05))
                z = _as_float(pt[1], 0.0)
                for sx in (-r, r):
                    for sy in (-r, r):
                        pts.append((sx * sc[0], sy * sc[1], z * sc[2]))
    elif prim == "extrude_poly":
        poly = p.get("points") or []
        hz = 0.5 * abs(_as_float(p.get("depth"), 0.04))
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                x = _as_float(pt[0], 0.0)
                y = _as_float(pt[1], 0.0)
                pts.append((x * sc[0], y * sc[1], -hz * sc[2]))
                pts.append((x * sc[0], y * sc[1], hz * sc[2]))
    elif prim == "botanical_branch":
        for pt in (p.get("points") or []):
            if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                px, py, pz = _as_float(pt[0], 0.0), _as_float(pt[1], 0.0), _as_float(pt[2], 0.0)
                pr = abs(_as_float(pt[3] if len(pt) >= 4 else 0.08, 0.08))
                for sx in (px - pr, px + pr):
                    for sy in (py - pr, py + pr):
                        pts.append((sx * sc[0], sy * sc[1], pz * sc[2]))
    if not pts:
        x0, x1, y0, y1, z0, z1 = _part_local_extents(p)
        for dx in (x0, x1):
            for dy in (y0, y1):
                for dz in (z0, z1):
                    pts.append((dx, dy, dz))
    return pts


def part_world_boxes(p: dict[str, Any], scale_global: float = 1.0) -> list[tuple[list[float], list[float]]]:
    """Compute world-space AABB(s) for a blueprint part (1 box normally, 2 if `mirror_y: true`)."""
    at = _as_vec3(p.get("at"), (0.0, 0.0, 0.0))
    rot = _as_vec3(p.get("rot"), (0.0, 0.0, 0.0))
    sample_pts = _part_local_sample_points(p)

    def _one(at_v: list[float], rot_v: list[float]) -> tuple[list[float], list[float]]:
        lo = [math.inf, math.inf, math.inf]
        hi = [-math.inf, -math.inf, -math.inf]
        for dx, dy, dz in sample_pts:
            wx, wy, wz = _rot_xyz(dx, dy, dz, rot_v[0], rot_v[1], rot_v[2])
            px = (at_v[0] + wx) * scale_global
            py = (at_v[1] + wy) * scale_global
            pz = (at_v[2] + wz) * scale_global
            lo[0], hi[0] = min(lo[0], px), max(hi[0], px)
            lo[1], hi[1] = min(lo[1], py), max(hi[1], py)
            lo[2], hi[2] = min(lo[2], pz), max(hi[2], pz)
        return lo, hi

    boxes = [_one(at, rot)]
    if p.get("mirror_y"):
        # Mirror world-space box across Y=0 to match Rust `RawMesh::mirror_y()`.
        blo, bhi = boxes[0]
        boxes.append([[blo[0], -bhi[1], blo[2]], [bhi[0], -blo[1], bhi[2]]])
    return boxes


def estimate_blueprint_bounds(bp: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Compute an approximate world-space AABB ``(lo, hi)`` of a Blueprint in meters."""
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    scale_global = _as_float((bp.get("asset") or {}).get("scale"), 1.0)
    for p in bp.get("parts") or []:
        if not isinstance(p, dict):
            continue
        for blo, bhi in part_world_boxes(p, scale_global):
            for i in range(3):
                lo[i] = min(lo[i], blo[i])
                hi[i] = max(hi[i], bhi[i])
    if not all(math.isfinite(v) for v in lo + hi):
        return [-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]
    return lo, hi


def _aabb_gap(a_lo: list[float], a_hi: list[float], b_lo: list[float], b_hi: list[float]) -> tuple[float, list[float]]:
    """Euclidean gap between two 3D AABBs (0.0 if touching/overlapping) and translation from A toward B."""
    vec = [0.0, 0.0, 0.0]
    for i in range(3):
        if a_hi[i] < b_lo[i]:
            vec[i] = b_lo[i] - a_hi[i]
        elif b_hi[i] < a_lo[i]:
            vec[i] = b_hi[i] - a_lo[i]
    dist = math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])
    return dist, vec


def blueprint_weld_tolerance(bp: dict[str, Any]) -> float:
    """The distance under which two parts count as one welded body.

    Mirrors `agentrig-kit critic` (`kit/agentrig-kit/src/critic.rs`):
    ``(bbox_diagonal * 0.004).clamp(0.003, 0.010)``.

    The Stage-2 audit has to agree with the critic here. A repair that satisfies the audit
    but leaves a part outside the main body is still rejected by the critic one step later,
    so both gates must measure "detached" the same way.
    """
    lo, hi = estimate_blueprint_bounds(bp)
    diag = math.sqrt(sum((hi[k] - lo[k]) ** 2 for k in range(3)))
    if diag <= 1e-6:
        return 0.003
    return max(0.003, min(0.010, diag * 0.004))


def blueprint_part_groups(bp: dict[str, Any]) -> tuple[list[list[int]], float]:
    """Group blueprint parts into connected bodies, the way the critic's weld test does.

    Two parts belong to the same body when their world AABBs are no further apart than the
    weld tolerance. A pairwise "distance to the nearest part" test is not enough: a whole
    leg cluster can be internally consistent and still float away from the body, and every
    member of that cluster is then judged against its own neighbour instead of the body.

    Returns ``(groups, weld_tolerance)``; ``groups`` holds lists of part indices.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    boxes = [part_world_boxes(p, scale_global) for p in parts]
    tol = blueprint_weld_tolerance(bp)
    n = len(parts)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            d = min(
                _aabb_gap(a[0], a[1], b[0], b[1])[0]
                for a in boxes[i] for b in boxes[j]
            )
            if d <= tol:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values()), tol


def blueprint_max_lift(bp: dict[str, Any], indices: list[int]) -> float:
    """How far (metres, up) the given parts may be lifted before they leave the floor.

    A part that carries the ground contact may not float: `agentrig-kit critic` checks the
    asset's lowest Z against `ground_z`, and the auditor checks that the paws rest on it.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    ground_z = _as_float((bp.get("asset") or {}).get("ground_z"), 0.0)
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    limit = math.inf
    for i in indices:
        if not (0 <= i < len(parts)):
            continue
        boxes = part_world_boxes(parts[i], scale_global)
        if not boxes:
            continue
        bottom = min(lo[2] for lo, _hi in boxes)
        if bottom <= ground_z + 0.03:
            limit = min(limit, max(0.0, (ground_z + 0.03) - bottom))
    return limit


def blueprint_detached_groups(bp: dict[str, Any]) -> list[dict[str, Any]]:
    """Every group of parts that is not part of the main body, with its gap to that body.

    Mirrors the critic's `floating_part` check: a part outside the largest connected body
    is floating, no matter how close it is to the rest of its own cluster.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if len(parts) < 2:
        return []
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    boxes = [part_world_boxes(p, scale_global) for p in parts]
    groups, _tol = blueprint_part_groups(bp)
    if len(groups) <= 1:
        return []
    main = max(groups, key=len)
    out: list[dict[str, Any]] = []
    for grp in groups:
        if grp is main:
            continue
        best: dict[str, Any] | None = None
        for i in grp:
            for j in main:
                for a in boxes[i]:
                    for b in boxes[j]:
                        d, vec = _aabb_gap(a[0], a[1], b[0], b[1])
                        if best is None or d < best["gap"]:
                            best = {
                                "gap": d,
                                "delta": list(vec),
                                "anchor": i,
                                "anchor_name": str(parts[i].get("name") or ""),
                                "nearest": str(parts[j].get("name") or ""),
                            }
        if best is None:
            continue
        out.append({
            "members": list(grp),
            "names": [str(parts[i].get("name") or "") for i in grp],
            **best,
        })
    tol = blueprint_part_groups(bp)[1]
    for i in main:
        if len(boxes[i]) != 2:
            continue
        rbox = boxes[i][1]
        best_r: dict[str, Any] | None = None
        for j in main:
            if j == i:
                continue
            for b in boxes[j]:
                d_r, vec_r = _aabb_gap(rbox[0], rbox[1], b[0], b[1])
                if best_r is None or d_r < best_r["gap"]:
                    best_r = {
                        "gap": d_r,
                        "delta": [vec_r[0], -vec_r[1], vec_r[2]],
                        "anchor": i,
                        "anchor_name": str(parts[i].get("name") or ""),
                        "nearest": str(parts[j].get("name") or ""),
                    }
        if best_r is not None and float(best_r["gap"]) > tol:
            out.append({
                "members": [i],
                "names": [str(parts[i].get("name") or "")],
                **best_r,
            })
    return out


_PLANAR_NAME_RE = re.compile(
    r"(?:wing_?(?:membrane|web|flap|sheet|cloth|panel)|membrane|sail|dorsal_?fin|tail_?fin|cape|banner|flag|blade_?flat)",
    re.I,
)
_TAIL_NAME_RE = re.compile(r"(?:^|_)tail(?:_|$|\d)", re.I)
_WING_NAME_RE = re.compile(r"(?:^|_)wing(?:_|$|\d)", re.I)
_TORSO_NAME_RE = re.compile(r"(?:^|_)(?:torso|body|chest|ribcage|spine_guard|belly|abdomen|chassis|hull|fuselage)(?:_|$|\d)", re.I)
#: Garment parts. They are not torso mass, so they never count towards the torso half-width or
#: the torso stack. This list must NOT contain body parts: a name like `ribcage` or `chest`
#: here would drop the whole torso from the measurement set and silently disable every rule
#: that needs a torso (collapsed arms, collapsed legs, buried legs).
_OUTERWEAR_NAME_RE = re.compile(r"(?:cloak|cape|robe|skirt|dress|coat|mantle|poncho|drape|gown|shawl|sleeve|brim|hat|wing|broom)", re.I)
#: A segmented ribcage/chest is torso mass (it belongs to the torso stack) but must not be
#: judged as if it were the whole torso: a short segment of a tall segmented trunk is wider
#: than it is tall, which is not a bloat.
_SEGMENTED_TORSO_NAME_RE = re.compile(r"(?:ribcage|chest)", re.I)
_LEG_NAME_RE = re.compile(r"(?:^|_)(?:legs?|thighs?|shins?|shanks?|calf|calves|femur|tibia|forelegs?|hindlegs?|hind_legs?|front_legs?|back_legs?|paws?|hoof|hooves|foot|feet|boots?|hocks?|ankles?)(?:_|$|\d)", re.I)
_HEAD_NECK_RE = re.compile(r"(?:^|_)(?:head|neck|skull|snout|jaw|muzzle|cranium)(?:_|$|\d)", re.I)
_WHEEL_NAME_RE = re.compile(
    r"(?:^|_)(?:wheel|tire|tyre)(?:_(?:[flrb]{1,2}|left|right|front|rear|mid|axle|assembly|\d+)|$)",
    re.I,
)
_VEH_BODY_NAME_RE = re.compile(
    r"(?:^|_)(?:chassis|frame|cabin|body|cab|underbody|floor_pan|hull|fuselage)(?:_|$|\d)",
    re.I,
)
_VEH_FRONT_NAME_RE = re.compile(
    r"(?:^|_)(?:front|windshield|grille|headlight|headlamp|hood|bonnet|cowcatcher)(?:_|$|\d)",
    re.I,
)
_VEH_REAR_NAME_RE = re.compile(
    r"(?:^|_)(?:rear|back|taillight|taillamp|tailgate|exhaust)(?:_|$|\d)",
    re.I,
)


def blueprint_torso_indexes(bp: dict[str, Any]) -> set[int]:
    """Part indices the audit treats as the torso.

    Garment parts are not torso mass, so they never count towards the torso half-width or the
    torso stack. Excluding them must never leave the audit *without* a torso: the collapsed-arm,
    collapsed-leg and buried-leg rules all need a torso half-width and a torso bottom. If every
    torso-named part is a garment, the garment parts are used instead - a worse measurement
    beats no measurement.

    This is the single source of truth for "which parts are the torso": the audit and
    `surgical_repair.py` both call it, so a repair can never disagree with the audit about
    what it is repairing.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    torso: set[int] = set()
    fallback: set[int] = set()
    for i, p in enumerate(parts):
        nm = str(p.get("name") or "")
        if not _TORSO_NAME_RE.search(nm):
            continue
        fallback.add(i)
        if not _OUTERWEAR_NAME_RE.search(nm):
            torso.add(i)
    return torso or fallback


def audit_blueprint_structure(bp: dict[str, Any]) -> list[dict[str, str]]:
    """Subject-agnostic geometric & anatomical sanity audit for any `agentrig-kit` Blueprint.

    Catches high-severity structural bugs (wrong primitive for flat membranes, tails sweeping
    forward into the torso, vertical stick wings, legs buried in a ground-scraping egg belly,
    bloated blob torsos, and detached floating primary parts) with exact Euler/coordinate fixes.
    """
    if not isinstance(bp, dict):
        return []
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if len(parts) < 2:
        return []

    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    all_lo, all_hi = estimate_blueprint_bounds(bp)
    total_x = max(0.05, all_hi[0] - all_lo[0])
    total_y = max(0.05, all_hi[1] - all_lo[1])
    total_z = max(0.05, all_hi[2] - all_lo[2])

    boxes_by_part: list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]] = [
        (p, part_world_boxes(p, scale_global)) for p in parts
    ]

    torso_idx = blueprint_torso_indexes(bp)
    torso_boxes: list[tuple[list[float], list[float]]] = []
    leg_boxes: list[tuple[list[float], list[float]]] = []
    has_head_or_neck = False
    has_tail = False
    for i, (p, pboxes) in enumerate(boxes_by_part):
        nm = str(p.get("name") or "")
        if i in torso_idx:
            torso_boxes.extend(pboxes)
        if _LEG_NAME_RE.search(nm):
            leg_boxes.extend(pboxes)
        if _HEAD_NECK_RE.search(nm):
            has_head_or_neck = True
        if _TAIL_NAME_RE.search(nm):
            has_tail = True

    torso_min_x = min((b[0][0] for b in torso_boxes), default=all_lo[0])
    torso_max_x = max((b[1][0] for b in torso_boxes), default=all_hi[0])
    torso_max_y = max((max(abs(b[0][1]), abs(b[1][1])) for b in torso_boxes), default=total_y * 0.3)
    torso_min_z = min((b[0][2] for b in torso_boxes), default=all_lo[2])
    torso_max_z = max((b[1][2] for b in torso_boxes), default=all_hi[2])

    asset_cat_top = str((bp.get("asset") or {}).get("category") or "").strip().lower()
    is_upright_biped = (asset_cat_top == "biped") or (asset_cat_top != "quadruped" and not has_tail and total_z > 1.15 * total_x)

    findings: list[dict[str, str]] = []

    for p, pboxes in boxes_by_part:
        nm = str(p.get("name") or "part")
        prim = str(p.get("primitive") or "")
        rot = _as_vec3(p.get("rot"), (0.0, 0.0, 0.0))
        blo, bhi = pboxes[0]
        span_x = bhi[0] - blo[0]
        span_y = bhi[1] - blo[1]
        span_z = bhi[2] - blo[2]

        if prim == "lathe" and _PLANAR_NAME_RE.search(nm):
            findings.append({
                "code": "LATHE_PLANAR_PART",
                "severity": "major",
                "part": nm,
                "issue": f"Part '{nm}' uses `lathe` (a 360-degree revolved cup/vase) for a flat planar feature.",
                "fix_hint": f"Replace '{nm}' with thin `extrude_poly` (depth 0.015..0.04) or thin `beveled_box` so it forms a flat membrane/web/fin instead of a vertical cup.",
            })

        if _TAIL_NAME_RE.search(nm) and prim in ("loft", "capsule", "cone"):
            _, _, _, _, lz0, lz1 = _part_local_extents(p)
            dir_x, _dir_y, _dir_z = _rot_xyz(0.0, 0.0, 1.0, rot[0], rot[1], rot[2])
            if (lz1 > max(0.05, abs(lz0) * 1.2) and dir_x > 0.45) or (
                torso_boxes and blo[0] >= torso_min_x - 0.05 and bhi[0] > torso_min_x + 0.35 * max(0.1, torso_max_x - torso_min_x) and span_x >= 0.35
            ):
                findings.append({
                    "code": "TAIL_SWEEPS_FORWARD",
                    "severity": "major",
                    "part": nm,
                    "issue": (
                        f"Tail part '{nm}' sweeps FORWARD along +X (x={blo[0]:.2f}..{bhi[0]:.2f}m, rot={rot}) "
                        "inside the body instead of trailing behind -X."
                    ),
                    "fix_hint": (
                        f"Set '{nm}' `rot` to `[0.0, -90.0, 0.0]` (local +Z -> world -X) anchored at the rear pelvis "
                        f"(around x={torso_min_x:.2f}m) so the tail extends cleanly behind the torso into negative X."
                    ),
                })

        if _WING_NAME_RE.search(nm) and prim in ("loft", "capsule", "cone", "lathe"):
            max_lat_y = max(abs(blo[1]), abs(bhi[1]))
            if span_z > 1.75 * max(span_y, 0.06) and max_lat_y <= torso_max_y + 0.25:
                findings.append({
                    "code": "WING_VERTICAL_STICKS",
                    "severity": "major",
                    "part": nm,
                    "issue": (
                        f"Wing part '{nm}' points vertically (span_z={span_z:.2f}m vs span_y={span_y:.2f}m, rot={rot}) "
                        "instead of sweeping outward laterally along +Y."
                    ),
                    "fix_hint": (
                        f"Set '{nm}' `rot` to `[-90.0, 0.0, -15.0]` (local +Z -> world +Y left, swept slightly back) "
                        "with `mirror_y: true` on the left (+Y) part only, and use thin `extrude_poly` for wing membranes."
                    ),
                })

        if (
            _TORSO_NAME_RE.search(nm)
            and not _OUTERWEAR_NAME_RE.search(nm)
            # A segmented ribcage/chest is torso mass but not a whole torso: judging it as one
            # is what made LLM-authored segmented bipeds look "bloated" (see PR #31).
            and not _SEGMENTED_TORSO_NAME_RE.search(nm)
            and (has_head_or_neck or has_tail)
            and len(parts) >= 6
        ):
            asset_cat = str((bp.get("asset") or {}).get("category") or "").strip().lower()
            # Measure combined torso stack across pelvis/waist/abdomen/spine/ribcage/chest so
            # anatomically segmented skeletons (e.g. pelvis + spine + ribcage) are not falsely
            # flagged because a single upper ribcage sub-segment has shorter span_z than shoulders.
            torso_all_boxes = [
                b for i, (_p_t, b_list) in enumerate(boxes_by_part)
                if i in torso_idx
                for b in b_list
            ]
            if torso_all_boxes:
                t_lo = [min(b[0][k] for b in torso_all_boxes) for k in range(3)]
                t_hi = [max(b[1][k] for b in torso_all_boxes) for k in range(3)]
                torso_stack_x = max(0.0, t_hi[0] - t_lo[0])
                torso_stack_z = max(0.0, t_hi[2] - t_lo[2])
            else:
                torso_stack_x, torso_stack_z = span_x, span_z
            is_upright_biped = (asset_cat == "biped") or (
                asset_cat != "quadruped" and not has_tail and total_z > 1.15 * total_x
            )
            if is_upright_biped:
                eff_torso_z = max(span_z, torso_stack_z, 0.25)
                # Upright humanoids/orcs/mechs naturally have broad shoulders (Y) and segmented ribcages.
                # Only flag a genuinely ball-bloated torso relative to the full torso stack height,
                # or a torso segment deeper front-to-back (X) than it is wide across shoulders (Y).
                if (
                    not _OUTERWEAR_NAME_RE.search(nm)
                    and (
                        (span_y > 1.45 * eff_torso_z and span_x > 1.15 * eff_torso_z)
                        or (span_x > 1.15 * max(span_y, 0.14) and span_x > 0.70 * eff_torso_z)
                    )
                ):
                    findings.append({
                        "code": "BLOATED_BLOB_TORSO",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Upright torso '{nm}' is bloated like a ball (span_y={span_y:.2f}m, "
                            f"span_x={span_x:.2f}m vs torso stack height {eff_torso_z:.2f}m)."
                        ),
                        "fix_hint": (
                            f"Slim `{nm}` chest depth (`rx`) and taper waist/pelvis stations so the "
                            "upright torso reads as athletic shoulders tapering to a narrower waist."
                        ),
                    })
            else:
                eff_torso_x = max(span_x, torso_stack_x, 0.18)
                if span_y > 1.15 * eff_torso_x and span_y > 0.42 * total_x:
                    findings.append({
                        "code": "BLOATED_BLOB_TORSO",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Body part '{nm}' is wider laterally (span_y={span_y:.2f}m) than combined torso length "
                            f"({eff_torso_x:.2f}m), creating a round egg/blob silhouette."
                        ),
                        "fix_hint": (
                            f"Reduce `{nm}` lateral radius (`ry`) to <= 0.42 * torso length and taper chest, waist, "
                            "and pelvis stations so the body has a sleek articulated silhouette."
                        ),
                    })

    # Check upright-biped torso sideways roll & arms collapsed inward into torso/thigh space
    if (is_upright_biped or total_z > 1.15 * max(total_x, 0.20)) and leg_boxes:
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            lo, hi = pboxes[0]
            rot_v = p.get("rot") or p.get("rot_deg") or [0.0, 0.0, 0.0]
            if isinstance(rot_v, (list, tuple)) and len(rot_v) == 3:
                try:
                    rx, _ry, rz = float(rot_v[0]), float(rot_v[1]), float(rot_v[2])
                except (TypeError, ValueError):
                    rx, rz = 0.0, 0.0
                if not p.get("mirror_y") and re.search(r"(?:torso|ribcage|chest|pelvis|abdomen|spine)", nm, re.I):
                    if abs(rx) > 25.0 or abs(rz) > 30.0:
                        findings.append({
                            "code": "TORSO_SIDEWAYS_TILT",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Midline torso part '{nm}' is tilted/twisted sideways (rot=[{rx:.1f}, {_ry:.1f}, {rz:.1f}] deg), "
                                "breaking bilateral humanoid symmetry."
                            ),
                            "fix_hint": (
                                f"Keep midline `{nm}` roll X=0 and yaw Z=0 (`rot: [0, 10..20, 0]` for forward hunch only)."
                            ),
                        })
        if torso_boxes:
            torso_half_y = max(0.10, max(abs(b[0][1]) for b in torso_boxes + [([0, 0, 0], [0, 0, 0])]) if False else max(max(abs(b[0][1]), abs(b[1][1])) for b in torso_boxes))
            for p, pboxes in boxes_by_part:
                nm = str(p.get("name") or "")
                if re.search(r"(?:humerus|upper_?arm|forearm|bicep|tricep|bracer)", nm, re.I) and p.get("mirror_y"):
                    lo, hi = pboxes[0]
                    arm_center_y = 0.5 * (lo[1] + hi[1])
                    arm_min_y = 0.08 if total_z < 0.90 else max(0.18, torso_half_y * 0.65)
                    if arm_center_y < arm_min_y:
                        findings.append({
                            "code": "ARM_COLLAPSED_INWARD",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Paired arm part '{nm}' sits too close to midline (center Y={arm_center_y:.2f}m vs torso half-width {torso_half_y:.2f}m), "
                                "collapsing into the torso/leg space."
                            ),
                            "fix_hint": (
                                f"Shift `{nm}` outward along +Y so its center Y >= {torso_half_y + 0.08:.2f}m outside the shoulder/ribcage."
                            ),
                        })
                if re.search(r"(?:femur|thigh|shin|calf|lower_?leg|upper_?leg|tibia)", nm, re.I) and p.get("mirror_y"):
                    lo, hi = pboxes[0]
                    leg_center_y = 0.5 * (lo[1] + hi[1])
                    if abs(leg_center_y) < 0.055:
                        findings.append({
                            "code": "LEG_COLLAPSED_INWARD",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Paired leg part '{nm}' sits on the Y=0 midline (center Y={leg_center_y:.2f}m), "
                                "collapsing left and right legs together into one fused pillar."
                            ),
                            "fix_hint": (
                                f"Separate `{nm}` laterally along +Y so its center Y >= {max(0.11, torso_half_y * 0.42):.2f}m "
                                "for two distinct left/right hips."
                            ),
                        })
                asset_name_chk = str((bp.get("asset") or {}).get("name") or "")
                if (
                    not _is_vehicle_subject(asset_name_chk, asset_cat_top)
                    and not p.get("mirror_y")
                    and not re.search(r"_(?:L|R)$", nm, re.I)
                    and re.search(
                        r"(?:^|_)(?:boots|feet|shins|calves|thighs|lower_?legs|upper_?legs|legs|arms|upper_?arms|forearms|hands)(?:_|$|\d)",
                        nm, re.I,
                    )
                ):
                    has_lr_sibling = any(
                        str(op.get("name") or "").lower().startswith(nm.lower() + "_")
                        and re.search(r"_(?:L|R)$", str(op.get("name") or ""), re.I)
                        for op, _ in boxes_by_part
                    )
                    lo, hi = pboxes[0]
                    limb_cy = 0.5 * (lo[1] + hi[1])
                    if not has_lr_sibling and abs(limb_cy) < 0.055:
                        is_arm_limb = bool(re.search(r"(?:arm|hand)", nm, re.I))
                        tgt_y = (
                            max(0.20, torso_half_y * 0.68 + 0.08)
                            if is_arm_limb
                            else max(0.10, min(0.18, torso_half_y * 0.60))
                        )
                        findings.append({
                            "code": "BIPED_UNMIRRORED_LIMB",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Plural biped limb '{nm}' is unmirrored on the Y=0 midline (center Y={limb_cy:.2f}m), "
                                "collapsing paired left/right limbs into a single monopod/central pillar."
                            ),
                            "fix_hint": (
                                f"Set `{nm}` `mirror_y: true`, shift `at[1]` to ~{tgt_y:.2f}m, and narrow its lateral "
                                "width (`ry`/`size[1]`) so distinct left and right limbs appear."
                            ),
                        })
                if re.search(r"(?:humerus|upper_?arm)", nm, re.I) and (pboxes[0][1][2] - pboxes[0][0][2]) > 0.16:
                    lo, hi = pboxes[0]
                    if hi[2] > torso_max_z + 0.12 and lo[2] > torso_min_z:
                        findings.append({
                            "code": "ARM_ABOVE_SHOULDER",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Upper arm '{nm}' extends high above the shoulder line (top Z={hi[2]:.2f}m vs torso top Z={torso_max_z:.2f}m), "
                                "typically from centering a capsule at the shoulder socket instead of the arm midpoint."
                            ),
                            "fix_hint": (
                                f"Lower `{nm}` along Z by {torso_max_z - hi[2] + 0.02:+.2f}m so its top aligns at the shoulder socket and hangs downward."
                            ),
                        })
                if re.search(r"(?:forearm|lower_?arm|wrist|hand)", nm, re.I):
                    lo, hi = pboxes[0]
                    if hi[2] > torso_max_z + 0.20:
                        findings.append({
                            "code": "BIPED_LIMB_CHAIN_INVERTED",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Distal arm/hand part '{nm}' floats above the torso shoulder line (Z={lo[2]:.2f}..{hi[2]:.2f}m vs "
                                f"torso top Z={torso_max_z:.2f}m)."
                            ),
                            "fix_hint": (
                                f"Lower `{nm}` into natural elbow/wrist range below shoulder Z={torso_max_z:.2f}m."
                            ),
                        })

        if is_upright_biped and torso_boxes:
            thigh_boxes = [(p, b[0]) for p, b in boxes_by_part if re.search(r"(?:^|_)(?:thigh|femur|upper_?leg)(?:_|$)", str(p.get("name") or ""), re.I)]
            shin_boxes = [(p, b[0]) for p, b in boxes_by_part if re.search(r"(?:^|_)(?:shin|calf|tibia|lower_?leg)(?:_|$)", str(p.get("name") or ""), re.I)]
            if thigh_boxes and shin_boxes:
                tp, tb = thigh_boxes[0]
                sp_p, sb = shin_boxes[0]
                t_cz = 0.5 * (tb[0][2] + tb[1][2])
                s_cz = 0.5 * (sb[0][2] + sb[1][2])
                if t_cz < s_cz - 0.04:
                    findings.append({
                        "code": "BIPED_LIMB_CHAIN_INVERTED",
                        "severity": "major",
                        "part": str(tp.get("name") or "thigh_L"),
                        "issue": (
                            f"Upper leg '{tp.get('name')}' (center Z={t_cz:.2f}m) sits BELOW lower leg '{sp_p.get('name')}' (center Z={s_cz:.2f}m)."
                        ),
                        "fix_hint": (
                            f"Stack `{sp_p.get('name')}` at lower shin height above foot and raise `{tp.get('name')}` cleanly above `{sp_p.get('name')}` into hip."
                        ),
                    })
        if is_upright_biped and torso_boxes and not has_head_or_neck and len(parts) >= 5:
            findings.append({
                "code": "MISSING_HEAD",
                "severity": "major",
                "part": "head",
                "issue": (
                    f"Upright humanoid skeleton has torso and limbs ({len(parts)} parts) but no `head` or `neck` part "
                    "(decapitated silhouette)."
                ),
                "fix_hint": (
                    f"Add an upright `neck` and sculpted `head` (`at: [0.0, 0.0, {torso_max_z + 0.14:.2f}]`) overlapping cleanly "
                    f"into the top of `torso` (`torso_max_z={torso_max_z:.2f}m`), plus signature headwear above `head` if specified."
                ),
            })
        # Check eyes/facial features accidentally buried behind the head's center plane (negative X)
        _prop_excl = re.compile(
            r"(?:^|_)(?:broom|staff|wand|sword|axe|spear|bow|arrow|hammer|mace|shield|lantern|torch|cane|club|scythe|pickaxe|dovetail|ponytail|pigtail|braid)(?:_|$|\d)",
            re.I,
        )
        head_refs = [
            pboxes[0]
            for p, pboxes in boxes_by_part
            if re.search(r"(?:^|_)head(?:_|$|\d)", str(p.get("name") or ""), re.I)
            and not _prop_excl.search(str(p.get("name") or ""))
        ]
        if head_refs:
            hlo, hhi = head_refs[0]
            head_cx = 0.5 * (hlo[0] + hhi[0])
            head_cy = 0.5 * (hlo[1] + hhi[1])
            head_cz = 0.5 * (hlo[2] + hhi[2])
            head_hx = max(0.04, 0.5 * (hhi[0] - hlo[0]))
            head_hy = max(0.04, 0.5 * (hhi[1] - hlo[1]))
            head_hz = max(0.04, 0.5 * (hhi[2] - hlo[2]))
            head_reach = max(head_hx, head_hy, head_hz) + 0.14
            for p, pboxes in boxes_by_part:
                nm = str(p.get("name") or "")
                if not re.search(r"(?:^|_)(?:eye|eyes|eyeball|pupil|iris)(?:_|$|\d)", nm, re.I):
                    continue
                elo, ehi = pboxes[0]
                eye_cx = 0.5 * (elo[0] + ehi[0])
                eye_cy = 0.5 * (elo[1] + ehi[1])
                eye_cz = 0.5 * (elo[2] + ehi[2])
                dist_head = math.sqrt((eye_cx - head_cx) ** 2 + (eye_cy - head_cy) ** 2 + (eye_cz - head_cz) ** 2)
                if dist_head > head_reach:
                    target_x = head_cx + head_hx * 0.88
                    findings.append({
                        "code": "HEAD_FEATURE_MISPLACED",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Facial feature '{nm}' is misplaced far away from `head` ({dist_head:.2f}m from head center, "
                            f"center=[{eye_cx:+.2f}, {eye_cy:+.2f}, {eye_cz:+.2f}])."
                        ),
                        "fix_hint": (
                            f"Anchor `{nm}` onto the +X front face of `head` (around X={target_x:+.3f}m, Z={head_cz + head_hz * 0.12:+.3f}m) "
                            "instead of floating or welding onto limbs."
                        ),
                    })
                elif hlo[2] - 0.05 <= eye_cz <= hhi[2] + 0.05 and eye_cx < head_cx - 0.01:
                    target_x = head_cx + head_hx * 0.88
                    findings.append({
                        "code": "HEAD_FEATURE_BURIED",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Facial feature '{nm}' is buried behind the head center (center X={eye_cx:+.3f}m vs "
                            f"head center X={head_cx:+.3f}m, facing +X)."
                        ),
                        "fix_hint": (
                            f"Move `{nm}` forward onto the +X front face of `head` (around X={target_x:+.3f}m) "
                            "so it stays visible from front and three-quarter views."
                        ),
                    })
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            prim = str(p.get("primitive") or "")
            if (
                prim == "capsule"
                and str(p.get("axis") or "z").lower() == "y"
                and not p.get("mirror_y")
                and re.search(r"(?:^|_)(?:broom_?handle|broomstick|broom|staff|spear|lance|wand|pole)(?:_|$|\d)", nm, re.I)
            ):
                rot_v = _as_vec3(p.get("rot"), (0.0, 0.0, 0.0))
                blo, bhi = pboxes[0]
                sx, sy, sz = bhi[0] - blo[0], bhi[1] - blo[1], bhi[2] - blo[2]
                if abs(rot_v[1]) >= 45.0 and sy > 1.5 * max(sx, sz, 0.05):
                    findings.append({
                        "code": "SIDEWAYS_SHAFT_ORIENTATION",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Shaft '{nm}' uses `capsule(axis='y', rot={rot_v})`, leaving it oriented sideways along Y "
                            f"(span_y={sy:.2f}m vs span_x={sx:.2f}m) instead of fore-and-aft along X."
                        ),
                        "fix_hint": (
                            f"Set `{nm}` `axis: 'z'` with `rot: [0.0, 90.0, 0.0]` so the shaft extends cleanly fore-and-aft along X."
                        ),
                    })

    if torso_boxes and leg_boxes and total_z >= 0.25:
        leg_min_z = min(b[0][2] for b in leg_boxes)
        leg_max_z = max(b[1][2] for b in leg_boxes)
        leg_span_z = max(0.05, leg_max_z - leg_min_z)
        exposed_below_torso = max(0.0, torso_min_z - leg_min_z)
        clearance_ratio = exposed_below_torso / total_z
        exposed_leg_frac = exposed_below_torso / leg_span_z
        if clearance_ratio < 0.11 and exposed_leg_frac < 0.25 and (torso_max_z - torso_min_z) > 0.40 * total_z:
            findings.append({
                "code": "BURIED_LEGS",
                "severity": "major",
                "part": "legs",
                "issue": (
                    f"Legs are almost completely buried inside the torso (torso bottom Z={torso_min_z:.2f}m "
                    f"vs leg bottom Z={leg_min_z:.2f}m, total height={total_z:.2f}m; only {exposed_below_torso:.2f}m visible below belly)."
                ),
                "fix_hint": (
                    f"Raise torso/body parts so torso bottom Z >= {0.28 * total_z:.2f}m, and span articulated upper + lower legs "
                    "cleanly from Z=0.0 up into the hip/shoulder sockets."
                ),
            })

    if len(boxes_by_part) >= 3:
        # Mirror the critic's connected-component test instead of a pairwise "distance to the
        # nearest part" test. A pairwise test hides a whole detached cluster: every member of
        # that cluster is closest to its own neighbour, so none of them looks detached - yet
        # the critic rejects all of them because the cluster is not welded to the main body.
        for grp in blueprint_detached_groups(bp):
            names = ", ".join(grp["names"])
            findings.append({
                "code": "DETACHED_PRIMARY_PART",
                "severity": "major",
                "part": grp["anchor_name"],
                "issue": (
                    f"Part '{grp['anchor_name']}' floats {grp['gap']:.3f}m away from nearest body part "
                    f"'{grp['nearest']}' (detached group of {len(grp['members'])}: {names})."
                ),
                "fix_hint": (
                    f"Translate the whole detached group ({names}) by [{grp['delta'][0]:+.3f}, "
                    f"{grp['delta'][1]:+.3f}, {grp['delta'][2]:+.3f}]m so the group welds into "
                    f"'{grp['nearest']}' (overlap >= 0.02m)."
                ),
            })

    # Cross-asset loft double-offset, inverted vertical limb loft, midline symmetry,
    # standing quadruped belly clearance / paw grounding / leg stacking, and protruding secondary props.
    asset_name_str = str((bp.get("asset") or {}).get("name") or "")
    is_low_slung = bool(re.search(
        r"(?:mouse|mice|rat|hamster|dachshund|corgi|turtle|tortoise|crocodile|alligator|lizard|gecko|frog|toad|"
        r"crab|spider|insect|bug|caterpillar|snake|worm|seal|walrus|otter|ferret|badger|hedgehog|beaver|platypus|slug|snail)",
        asset_name_str, re.I,
    ))
    is_quadruped_body = (not is_upright_biped) and (not is_low_slung) and bool(leg_boxes) and bool(torso_boxes)

    # 1) Loft local-zero double-offset & inverted vertical limb loft checks
    for p, pboxes in boxes_by_part:
        nm = str(p.get("name") or "")
        prim = str(p.get("primitive") or "").lower()
        at = p.get("at") or [0.0, 0.0, 0.0]
        rot = p.get("rot") or [0.0, 0.0, 0.0]
        try:
            ax0, ay0, az0 = float(at[0]), float(at[1]), float(at[2])
            rx, ry, rz = float(rot[0]), float(rot[1]), float(rot[2])
        except (TypeError, ValueError, IndexError):
            ax0 = ay0 = az0 = rx = ry = rz = 0.0
        if prim == "loft" and isinstance(p.get("stations"), list) and len(p["stations"]) >= 2:
            zs = [float(st.get("z", 0.0)) for st in p["stations"] if isinstance(st, dict)]
            if zs:
                z_lo, z_hi = min(zs), max(zs)
                ux, uy, uz = _rot_xyz(0.0, 0.0, 1.0, rx, ry, rz)
                at_along_z = ax0 * ux + ay0 * uy + az0 * uz
                if (z_lo > 0.15 or z_hi < -0.15) and abs(at_along_z) > 0.12:
                    findings.append({
                        "code": "LOFT_STATION_DOUBLE_OFFSET",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Loft part '{nm}' double-offsets its position: stations.z spans [{z_lo:.2f}, {z_hi:.2f}]m "
                            f"while `at=[{ax0:.2f}, {ay0:.2f}, {az0:.2f}]` also shifts {at_along_z:+.2f}m along its local Z axis, "
                            "launching the mesh far away from its intended anchor."
                        ),
                        "fix_hint": (
                            f"Re-zero `{nm}` stations.z to LOCAL coordinates starting at 0.0 (subtract {z_lo:.2f} from every station z) "
                            "and place `at` at the exact world start anchor of the part."
                        ),
                    })
                if re.search(r"(?:thigh|shank|shin|forearm|upper_?arm|scapula|humerus|femur|calf|leg)", nm, re.I):
                    is_seated_or_reaching = (is_upright_biped and (total_z < 0.95 or bool(re.search(r"forearm|upper_?arm|humerus", nm, re.I))))
                    bad_dir = (uz < -0.75) if is_seated_or_reaching else (uz < -0.75 or abs(uz) < 0.45)
                    if bad_dir and z_hi > 0.05 and "wing" not in nm.lower():
                        findings.append({
                            "code": "INVERTED_VERTICAL_LIMB_LOFT",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Vertical limb loft '{nm}' uses non-upright rotation rot=[{rx:.0f}, {ry:.0f}, {rz:.0f}] "
                                f"with stations.z ([{z_lo:.2f}..{z_hi:.2f}]), flipping or laying the leg horizontally instead of upright."
                            ),
                            "fix_hint": (
                                f"Set `{nm}` rot to upright `[0, 0, 0]` (or slight pitch +/-15 deg), start stations.z locally at 0.0 (bottom) "
                                "up to segment length (top), and set `at[2]` to the bottom joint Z."
                            ),
                        })

        if "wing" in nm.lower() and ("membrane" in nm.lower() or "web" in nm.lower() or prim == "extrude_poly"):
            mat_key = str(p.get("material") or "")
            mat_def = (bp.get("materials") or {}).get(mat_key) if isinstance(bp.get("materials"), dict) else None
            if isinstance(mat_def, dict) and str(mat_def.get("preset") or "") == "woven_cloth":
                findings.append({
                    "code": "WOVEN_CLOTH_WING_MEMBRANE",
                    "severity": "major",
                    "part": nm,
                    "issue": f"Wing membrane '{nm}' uses `woven_cloth` preset (produces gingham/plaid fabric instead of organic wing skin).",
                    "fix_hint": f"Switch `{nm}` material to `stitched_leather` or `scales_chitin` preset.",
                })

        # 2) Midline bilateral symmetry check for unpaired central parts
        # Exclude held props/weapons (`broom_head`, `spear_head`, etc.) and require word/underscore
        # boundaries so compound words (`spearhead`, `dovetail`, `ponytail`) never false-positive.
        if (
            not p.get("mirror_y")
            and not re.search(
                r"(?:^|_)(?:broom|staff|wand|sword|axe|spear|bow|arrow|hammer|mace|shield|lantern|torch|cane|club|scythe|pickaxe|dovetail|ponytail|pigtail|braid)(?:_|$|\d)",
                nm, re.I,
            )
            and re.search(
                r"(?:^|_)(?:nose(?:_?pad)?|muzzle|snout|head|skull|neck|torso|ribcage|chest|pelvis|spine|tail|jaw|mouth|tongue|chest_fluff)(?:_|$|\d)",
                nm, re.I,
            )
        ):
            lo, hi = pboxes[0]
            cy = 0.5 * (lo[1] + hi[1])
            if abs(cy) > 0.025:
                findings.append({
                    "code": "MIDLINE_PART_OFF_CENTER",
                    "severity": "major",
                    "part": nm,
                    "issue": (
                        f"Unpaired midline part '{nm}' is shifted off-center laterally (center Y={cy:+.3f}m instead of 0.0)."
                    ),
                    "fix_hint": f"Set `{nm}` `at[1] = 0.0` so it aligns cleanly on the central sagittal plane.",
                })

    # 3) Standing quadruped leg proportions, paw grounding, and non-telescoped upper/lower legs
    if is_quadruped_body and total_z >= 0.25:
        q_leg_boxes = list(leg_boxes)
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            if re.search(r"(?:forearm|upper_?arm|humerus|scapula)", nm, re.I):
                q_leg_boxes.extend(pboxes)
        q_leg_min_z = min(b[0][2] for b in q_leg_boxes)
        q_torso_min_z = min(b[0][2] for b in torso_boxes)
        q_torso_max_z = max(b[1][2] for b in torso_boxes)
        clearance = max(0.0, q_torso_min_z - q_leg_min_z)
        torso_top = max(0.20, q_torso_max_z - q_leg_min_z)
        if clearance < 0.24 * torso_top:
            target_belly = round(max(0.22, 0.36 * torso_top), 2)
            findings.append({
                "code": "STUBBY_QUADRUPED_LEGS",
                "severity": "major",
                "part": "legs",
                "issue": (
                    f"Quadruped legs are too short/stubby like a mouse or wheel (belly bottom Z={q_torso_min_z:.2f}m vs "
                    f"torso top Z={q_torso_max_z:.2f}m -> only {clearance:.2f}m clearance below belly)."
                ),
                "fix_hint": (
                    f"Raise torso/neck/head so belly bottom Z >= {target_belly:.2f}m (35-45% of shoulder height) and build "
                    "distinct stacked upper legs + lower shins + compact grounded paws at Z=0.0."
                ),
            })

        upper_leg_cz: list[tuple[str, float]] = []
        lower_leg_cz: list[tuple[str, float]] = []
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            lo, hi = pboxes[0]
            cz = 0.5 * (lo[2] + hi[2])
            if re.search(r"(?:paw|hoof|foot)", nm, re.I):
                if lo[2] > 0.055:
                    # Check if another leg capsule/loft protrudes below the paw (which makes auto-reground lift the paw!)
                    protruders: list[str] = []
                    for op, opboxes in boxes_by_part:
                        onm = str(op.get("name") or "")
                        if onm == nm or re.search(r"(?:paw|hoof|foot)", onm, re.I):
                            continue
                        if opboxes[0][0][2] < lo[2] - 0.015:
                            protruders.append(f"'{onm}' (bottom Z={opboxes[0][0][2]:.3f}m)")
                    if protruders:
                        fix_txt = (
                            f"Part(s) {', '.join(protruders[:3])} extend BELOW `{nm}`, causing auto-grounding to lift `{nm}` off the floor! "
                            f"Remember `capsule` is CENTERED at `at[2]` (bottom = at[2] - len/2 - r). "
                            f"Raise those leg segments by +{lo[2] + 0.02:.3f}m (or use `joints` + `from_joint -> to_joint`!) so `{nm}` is the lowest part resting at Z=0.0."
                        )
                    else:
                        fix_txt = (
                            f"Seat `{nm}` cleanly on the ground at Z=0.0 (`at[2] = height/2`, compact size ~0.09x0.07x0.04m) below the ankle."
                        )
                    findings.append({
                        "code": "MISPLACED_PAW",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Paw/foot '{nm}' sits floating at mid-leg (bottom Z={lo[2]:.3f}m, top Z={hi[2]:.3f}m) instead of resting on the ground Z=0.0."
                        ),
                        "fix_hint": fix_txt,
                    })
            elif re.search(r"(?:upper_?arm|thigh|humerus|femur)", nm, re.I):
                upper_leg_cz.append((nm, cz))
            elif re.search(r"(?:forearm|shank|shin|calf|lower_?leg)", nm, re.I):
                lower_leg_cz.append((nm, cz))
        if upper_leg_cz and lower_leg_cz:
            avg_up = sum(c for _, c in upper_leg_cz) / len(upper_leg_cz)
            avg_lo = sum(c for _, c in lower_leg_cz) / len(lower_leg_cz)
            if avg_up <= avg_lo + 0.04:
                findings.append({
                    "code": "TELESCOPED_LEG_SEGMENTS",
                    "severity": "major",
                    "part": upper_leg_cz[0][0],
                    "issue": (
                        f"Upper leg segments (avg Z={avg_up:.2f}m) are telescoped/crushed into lower leg segments "
                        f"(avg Z={avg_lo:.2f}m) instead of stacking vertically."
                    ),
                    "fix_hint": (
                        "Stack legs cleanly from floor up using upright `rot: [0,0,0]` (NEVER `[0,180,0]`): "
                        "paw at Z=0.00..0.05m -> lower shin/forearm at Z=0.04..0.24m -> upper thigh/arm at Z=0.22..0.44m -> shoulder/hip."
                    ),
                })

    # 4) Protruding secondary/fluff parts floating forward past the head/muzzle
    head_front_x = None
    for p, pboxes in boxes_by_part:
        nm = str(p.get("name") or "")
        if re.search(r"(?:head|skull|muzzle|snout|nose|beak)", nm, re.I):
            mx = max(b[1][0] for b in pboxes)
            head_front_x = mx if head_front_x is None else max(head_front_x, mx)
    if head_front_x is not None:
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "")
            if re.search(r"(?:fluff|chest|collar|mane|fur|bib|scarf|neck_?fur|armor|plate)", nm, re.I):
                pmx = max(b[1][0] for b in pboxes)
                if pmx > head_front_x + 0.04:
                    findings.append({
                        "code": "PROTRUDING_SECONDARY_BEFORE_FACE",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Secondary part '{nm}' protrudes forward past the face/muzzle (max X={pmx:.2f}m vs face front X={head_front_x:.2f}m), "
                            "creating floating debris in front of the head."
                        ),
                        "fix_hint": (
                            f"Reposition `{nm}` onto the front chest/neck behind the head (X <= {head_front_x - 0.15:.2f}m) "
                            "with local `stations.z` starting at 0.0."
                        ),
                    })

    # 5) Vehicle silhouette & geometry rules (round properly oriented wheels, chassis ground clearance, +X front)
    is_vehicle_asset = _is_vehicle_subject(asset_name_str, asset_cat_top)
    if is_vehicle_asset:
        wheel_items: list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]] = []
        veh_body_items: list[tuple[dict[str, Any], list[tuple[list[float], list[float]]]]] = []
        front_cxs: list[float] = []
        rear_cxs: list[float] = []
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "part")
            prim_raw = str(p.get("primitive") or "").strip().lower()
            prim = _PRIMITIVE_ALIASES.get(prim_raw, prim_raw)
            lo, hi = pboxes[0]
            sx, sy, sz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
            cx_p = 0.5 * (lo[0] + hi[0])
            if _WHEEL_NAME_RE.search(nm):
                wheel_items.append((p, pboxes))
                if prim == "beveled_box":
                    findings.append({
                        "code": "VEHICLE_BOX_WHEELS",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Vehicle wheel '{nm}' uses rectangular `beveled_box` ({sx:.2f}x{sy:.2f}x{sz:.2f}m) "
                            "instead of a round cylindrical wheel."
                        ),
                        "fix_hint": (
                            f"Replace `{nm}` with round `lathe` (`rot: [-90.0, 0.0, 0.0]`, symmetric tire profile Z) "
                            "or `capsule(axis='y', rot=[0.0, 0.0, 0.0])` with `mirror_y: true` on the +Y left side ONLY."
                        ),
                    })
                elif prim in ("lathe", "capsule", "torus"):
                    if sy > 1.25 * max(sx, sz, 0.05) or sx < 0.72 * sz:
                        findings.append({
                            "code": "VEHICLE_WHEEL_ORIENTATION",
                            "severity": "major",
                            "part": nm,
                            "issue": (
                                f"Vehicle wheel '{nm}' is rotated sideways (span X={sx:.2f}m, Y={sy:.2f}m, Z={sz:.2f}m) "
                                "instead of rolling along X with its axle along Y."
                            ),
                            "fix_hint": (
                                f"Align `{nm}` axle along Y using `lathe` with `rot: [-90.0, 0.0, 0.0]` "
                                "or `capsule` with `axis: 'y', rot: [0.0, 0.0, 0.0]`."
                            ),
                        })
            elif _VEH_BODY_NAME_RE.search(nm):
                veh_body_items.append((p, pboxes))
            if _VEH_FRONT_NAME_RE.search(nm) and not _VEH_REAR_NAME_RE.search(nm) and not _WHEEL_NAME_RE.search(nm):
                front_cxs.append(cx_p)
            if _VEH_REAR_NAME_RE.search(nm) and not _VEH_FRONT_NAME_RE.search(nm) and not _WHEEL_NAME_RE.search(nm):
                rear_cxs.append(cx_p)

        if wheel_items and veh_body_items:
            wheel_min_z = min(b[0][2] for _p, pbs in wheel_items for b in pbs)
            wheel_max_z = max(b[1][2] for _p, pbs in wheel_items for b in pbs)
            wheel_h = max(0.12, wheel_max_z - wheel_min_z)
            low_bodies = [(p, min(b[0][2] for b in pbs), max(b[1][2] for b in pbs)) for p, pbs in veh_body_items]
            lowest_part, body_min_z, _ = min(low_bodies, key=lambda kv: kv[1])
            clearance = body_min_z - wheel_min_z
            is_sport = _is_sports_car_subject(str((bp.get("asset") or {}).get("name") or ""), "")
            min_required = (
                min(0.055, max(0.03, 0.14 * wheel_h))
                if is_sport
                else min(max(0.20, 0.45 * wheel_h), max(0.14, wheel_max_z - 0.06))
            )
            chassis_items = [
                (p, lo_z, hi_z) for p, lo_z, hi_z in low_bodies
                if re.search(r"(?:chassis|frame|undercarriage|subframe)", str(p.get("name") or ""), re.I)
            ]
            cabin_items = [
                (p, lo_z, hi_z) for p, lo_z, hi_z in low_bodies
                if re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage)", str(p.get("name") or ""), re.I)
            ]
            hidden_chassis = False
            if (not is_sport) and chassis_items and cabin_items:
                ch_lo = min(x[1] for x in chassis_items)
                ch_hi = max(x[2] for x in chassis_items)
                cab_part, cab_lo, cab_hi = min(cabin_items, key=lambda kv: kv[1])
                if cab_hi > wheel_max_z + 0.15 and cab_lo <= ch_lo + 0.03 and cab_lo < min(wheel_max_z - 0.06, ch_hi - 0.04):
                    hidden_chassis = True
            if clearance < min_required or hidden_chassis:
                bad_part = min(cabin_items, key=lambda kv: kv[1])[0] if hidden_chassis else lowest_part
                bad_lo = min(cabin_items, key=lambda kv: kv[1])[1] if hidden_chassis else body_min_z
                target_z = round(0.08 if is_sport else min(max(0.22, 0.56 * wheel_h), max(0.15, wheel_max_z - 0.06)), 2)
                findings.append({
                    "code": "VEHICLE_GROUND_SCRAPE",
                    "severity": "major",
                    "part": str(bad_part.get("name") or "chassis_frame"),
                    "issue": (
                        f"Vehicle chassis/body '{bad_part.get('name')}' scrapes low or swallows undercarriage "
                        f"(bottom Z={bad_lo:.2f}m vs wheel bottom Z={wheel_min_z:.2f}m -> {bad_lo - wheel_min_z:.2f}m clearance), "
                        "hiding undercarriage and axle clearance."
                    ),
                    "fix_hint": (
                        f"Raise `{bad_part.get('name')}` bottom to Z >= {target_z:.2f}m while keeping axles/chassis visible below and >= 0.04m "
                        "overlap into upper wheels/axles."
                    ),
                })

            if total_z >= 1.2:
                body_top_z = max(hi_z for _p, _lo_z, hi_z in low_bodies)
                for p, pboxes in boxes_by_part:
                    nm = str(p.get("name") or "part")
                    if (
                        re.search(r"(?:^|_)(?:front_?bumper|rear_?bumper|bumper|grille|hood|headlight|headlamp|taillight|taillamp)", nm, re.I)
                        and not re.search(r"(?:roof|beacon|lightbar|marker|clearance|exhaust)", nm, re.I)
                    ):
                        cz_p = 0.5 * (pboxes[0][0][2] + pboxes[0][1][2])
                        if cz_p > all_lo[2] + 0.62 * total_z and pboxes[0][0][2] > body_top_z - 0.35:
                            findings.append({
                                "code": "VEHICLE_BUMPER_ELEVATED",
                                "severity": "major",
                                "part": nm,
                                "issue": (
                                    f"Vehicle lower-front/rear part '{nm}' is placed on top of the roof (center Z={cz_p:.2f}m vs total height {total_z:.2f}m) "
                                    "instead of at bumper/hood chassis height."
                                ),
                                "fix_hint": (
                                    f"Lower `{nm}` down to the front/rear chassis & lower-body tier (Z ~ {wheel_min_z + 0.45 * wheel_h:.2f}..{wheel_max_z + 0.35:.2f}m) while overlapping the body."
                                ),
                            })

        if front_cxs:
            mid_x = 0.5 * (all_lo[0] + all_hi[0])
            avg_front_x = sum(front_cxs) / len(front_cxs)
            avg_rear_x = (sum(rear_cxs) / len(rear_cxs)) if rear_cxs else mid_x
            if avg_front_x < mid_x - 0.08 * total_x or (rear_cxs and avg_front_x < avg_rear_x - 0.10 * total_x):
                findings.append({
                    "code": "VEHICLE_FACING_BACKWARDS",
                    "severity": "major",
                    "part": "front",
                    "issue": (
                        f"Vehicle is built backwards (front features at avg X={avg_front_x:.2f}m vs rear X={avg_rear_x:.2f}m, "
                        f"mid X={mid_x:.2f}m): AgentRig `+X` is forward and `front.png` camera faces `+X`."
                    ),
                    "fix_hint": (
                        "Flip X coordinates around center and center the vehicle at X=0.0 so the front face, "
                        "windshield, grille, and front bumper sit on `+X` and rear parts sit on `-X`."
                    ),
                })

        is_backwards = any(f.get("code") == "VEHICLE_FACING_BACKWARDS" for f in findings)
        if not is_backwards:
            cab_parts = [
                (p, pboxes[0])
                for p, pboxes in veh_body_items
                if re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage)", str(p.get("name") or ""), re.I)
                and not re.search(r"(?:chassis|frame|undercarriage|subframe)", str(p.get("name") or ""), re.I)
            ]
            hood_parts = [
                (p, pboxes[0])
                for p, pboxes in boxes_by_part
                if re.search(r"(?:^|_)(?:hood|bonnet|nose|engine_hood)(?:_|$|\d)", str(p.get("name") or ""), re.I)
                and not re.search(r"(?:bumper|grille|ornament|scoop|mirror|light|lamp)", str(p.get("name") or ""), re.I)
            ]
            chassis_parts = [
                (p, pboxes[0])
                for p, pboxes in veh_body_items
                if re.search(r"(?:chassis|frame|undercarriage|subframe)", str(p.get("name") or ""), re.I)
            ]
            bumper_boxes = [
                pboxes[0]
                for p, pboxes in boxes_by_part
                if re.search(r"(?:^|_)(?:front_?bumper|rear_?bumper|bumper)(?:_|$|\d)", str(p.get("name") or ""), re.I)
            ]

            if cab_parts and hood_parts:
                cab_mid_x = sum(0.5 * (b[0][0] + b[1][0]) for _p, b in cab_parts) / len(cab_parts)
                cab_lo_x = min(b[0][0] for _p, b in cab_parts)
                cab_hi_x = max(b[1][0] for _p, b in cab_parts)
                cab_lo_y = min(b[0][1] for _p, b in cab_parts)
                cab_hi_y = max(b[1][1] for _p, b in cab_parts)
                cab_hi_z = max(b[1][2] for _p, b in cab_parts)
                cab_nm = str(cab_parts[0][0].get("name") or "body_shell")
                for hp, hb in hood_parts:
                    hnm = str(hp.get("name") or "hood")
                    h_lo_x, h_hi_x = hb[0][0], hb[1][0]
                    h_len = max(0.05, h_hi_x - h_lo_x)
                    overlap_x = max(0.0, min(cab_hi_x, h_hi_x) - max(cab_lo_x, h_lo_x))
                    if (
                        h_lo_x > cab_mid_x
                        and h_hi_x <= cab_hi_x + 0.06
                        and hb[0][1] >= cab_lo_y - 0.10
                        and hb[1][1] <= cab_hi_y + 0.10
                        and hb[1][2] <= cab_hi_z + 0.05
                        and overlap_x >= 0.72 * h_len
                    ):
                        findings.append({
                            "code": "VEHICLE_LANDMARK_BURIED",
                            "severity": "major",
                            "part": hnm,
                            "issue": (
                                f"Vehicle front hood/nose '{hnm}' (X={h_lo_x:.2f}..{h_hi_x:.2f}m) is buried inside body shell "
                                f"'{cab_nm}' (X={cab_lo_x:.2f}..{cab_hi_x:.2f}m), hiding the front nose profile."
                            ),
                            "fix_hint": (
                                f"End `{cab_nm}` (and `roof_panel`) behind the hood at X <= {max(cab_lo_x + 1.5, h_lo_x + 0.06):.2f}m "
                                f"or extend `{hnm}` forward past `{cab_nm}` so the front hood clearly protrudes ahead of the windshield/cabin."
                            ),
                        })

            if cab_parts:
                cab_lo_x = min(b[0][0] for _p, b in cab_parts)
                cab_hi_x = max(b[1][0] for _p, b in cab_parts)
                cab_mid_x = 0.5 * (cab_lo_x + cab_hi_x)
                cab_nm = str(cab_parts[0][0].get("name") or "body_shell")
                front_face_x = max([cab_hi_x] + [b[1][0] for _hp, b in hood_parts])
                for p, pboxes in boxes_by_part:
                    nm = str(p.get("name") or "part")
                    pb = pboxes[0]
                    if re.search(r"(?:^|_)(?:windshield|windscreen|front_glass)(?:_|$|\d)", nm, re.I):
                        if pb[0][0] > cab_mid_x and pb[1][0] <= cab_hi_x + 0.015:
                            findings.append({
                                "code": "VEHICLE_LANDMARK_BURIED",
                                "severity": "major",
                                "part": nm,
                                "issue": (
                                    f"Vehicle windshield '{nm}' (X={pb[0][0]:.2f}..{pb[1][0]:.2f}m) is buried behind the front face "
                                    f"of '{cab_nm}' (max X={cab_hi_x:.2f}m)."
                                ),
                                "fix_hint": (
                                    f"Move `{nm}` forward (or trim `{cab_nm}` behind it) so `{nm}` sits proud at the front cabin face."
                                ),
                            })
                    elif re.search(r"(?:^|_)(?:front_?grille|grille|headlight|headlamp)(?:_|$|\d)", nm, re.I):
                        if pb[0][0] > cab_mid_x and pb[1][0] <= front_face_x - 0.01:
                            findings.append({
                                "code": "VEHICLE_LANDMARK_BURIED",
                                "severity": "major",
                                "part": nm,
                                "issue": (
                                    f"Vehicle front detail '{nm}' (X={pb[0][0]:.2f}..{pb[1][0]:.2f}m) is buried behind the front body "
                                    f"face (X={front_face_x:.2f}m)."
                                ),
                                "fix_hint": f"Bring `{nm}` forward past X={front_face_x + 0.03:.2f}m so it sits proud on the front nose.",
                            })

            # Chassis rails should not poke past the front/rear bumpers or outer body ends
            shell_boxes = [b for _p, b in (cab_parts + hood_parts)] + bumper_boxes
            if not shell_boxes:
                shell_boxes = [b for _p, b in cab_parts]
            if chassis_parts and shell_boxes:
                outer_lo_x = min(b[0][0] for b in shell_boxes)
                outer_hi_x = max(b[1][0] for b in shell_boxes)
                for chp, chb in chassis_parts:
                    chnm = str(chp.get("name") or "chassis_frame")
                    if chb[1][0] > outer_hi_x + 0.04 or chb[0][0] < outer_lo_x - 0.04:
                        findings.append({
                            "code": "VEHICLE_CHASSIS_PROTRUDING",
                            "severity": "major",
                            "part": chnm,
                            "issue": (
                                f"Vehicle chassis frame '{chnm}' (X={chb[0][0]:.2f}..{chb[1][0]:.2f}m) protrudes past the front/rear "
                                f"bumpers/body (X={outer_lo_x:.2f}..{outer_hi_x:.2f}m)."
                            ),
                            "fix_hint": (
                                f"Trim `{chnm}` X span inside [{outer_lo_x + 0.05:.2f}, {outer_hi_x - 0.05:.2f}] so chassis beams do not stick past bumpers."
                            ),
                        })

            # Wheels must sit inside the wheelbase, never poking beyond the front/rear bumper tips
            body_shell_only = [b for _p, b in (cab_parts + hood_parts)]
            if not body_shell_only:
                body_shell_only = [pbs[0] for _p, pbs in veh_body_items]
            if len(wheel_items) >= 2 and body_shell_only:
                sh_lo_x = min(b[0][0] for b in body_shell_only)
                sh_hi_x = max(b[1][0] for b in body_shell_only)
                sh_len = max(0.5, sh_hi_x - sh_lo_x)
                w_min_z = min(b[0][2] for _p, pbs in wheel_items for b in pbs)
                w_max_z = max(b[1][2] for _p, pbs in wheel_items for b in pbs)
                w_diam = max(0.18, w_max_z - w_min_z)
                wheel_cxs = [0.5 * (pbs[0][0][0] + pbs[0][1][0]) for _p, pbs in wheel_items]
                if sh_len >= 2.2 and (max(wheel_cxs) - min(wheel_cxs)) >= 0.8:
                    for wp, wpbs in wheel_items:
                        wnm = str(wp.get("name") or "wheel")
                        wb = wpbs[0]
                        wx = 0.5 * (wb[0][0] + wb[1][0])
                        if wx > 0.0 and (wb[1][0] > sh_hi_x + 0.05 or wx > sh_hi_x - max(0.35 * w_diam, 0.035 * sh_len)):
                            findings.append({
                                "code": "VEHICLE_WHEEL_AT_TIP",
                                "severity": "major",
                                "part": wnm,
                                "issue": (
                                    f"Front wheel '{wnm}' sits at the extreme front tip (center X={wx:.2f}m, extends to {wb[1][0]:.2f}m "
                                    f"vs body front {sh_hi_x:.2f}m) instead of inset under the front hood/cab."
                                ),
                                "fix_hint": (
                                    f"Shift `{wnm}` (and `front_axle_beam`) inward under the front hood/cab behind the front bumper."
                                ),
                            })
                        elif wx < 0.0 and (wb[0][0] < sh_lo_x - 0.05 or wx < sh_lo_x + max(0.45 * w_diam, 0.045 * sh_len)):
                            findings.append({
                                "code": "VEHICLE_WHEEL_AT_TIP",
                                "severity": "major",
                                "part": wnm,
                                "issue": (
                                    f"Rear wheel '{wnm}' sits at the extreme rear tip (center X={wx:.2f}m, extends to {wb[0][0]:.2f}m "
                                    f"vs body rear {sh_lo_x:.2f}m) instead of inset inside the rear wheelbase."
                                ),
                                "fix_hint": (
                                    f"Shift `{wnm}` (and `rear_axle_beam`) forward inside the rear overhang under the chassis."
                                ),
                            })

    # 6) Cross-asset meter-scale explosion & floating foot base guards
    is_arch_asset = (asset_cat_top in ("architecture", "castle", "building")) or bool(_ARCH_RE.search(asset_name_str))
    is_tree_asset = _is_botanical_tree_subject(asset_name_str, asset_cat_top)
    has_wing_or_giant = is_tree_asset or any(_WING_NAME_RE.search(str(p.get("name") or "")) for p in parts) or bool(
        re.search(r"dragon|wyvern|griffin|pegasus|hydra|kaiju|titan|giant|colossus", asset_name_str, re.I)
    )
    if not is_vehicle_asset and not is_arch_asset:
        max_part_span = 6.5 if has_wing_or_giant else 4.0
        max_total_span = 8.5 if has_wing_or_giant else 5.5
        exploded_parts: list[tuple[str, float, float, float]] = []
        for p, pboxes in boxes_by_part:
            nm = str(p.get("name") or "part")
            lo_p, hi_p = pboxes[0]
            sx_p, sy_p, sz_p = hi_p[0] - lo_p[0], hi_p[1] - lo_p[1], hi_p[2] - lo_p[2]
            if max(sx_p, sy_p, sz_p) > max_part_span:
                exploded_parts.append((nm, sx_p, sy_p, sz_p))
        if exploded_parts:
            for nm_e, sx_e, sy_e, sz_e in exploded_parts[:3]:
                findings.append({
                    "code": "EXPLODED_PART_BOUNDS",
                    "severity": "major",
                    "part": nm_e,
                    "issue": (
                        f"Part '{nm_e}' exploded to {sx_e:.2f}x{sy_e:.2f}x{sz_e:.2f}m (limit {max_part_span:.1f}m), "
                        "crushing other features inside giant geometry (usually centimeters written instead of meters)."
                    ),
                    "fix_hint": (
                        f"Rescale `{nm_e}` size and `loft` `stations` (`rx`/`ry`/`z`) into METERS (0.02..0.35m radii), NEVER centimeters."
                    ),
                })
        elif max(total_x, total_y, total_z) > max_total_span:
            findings.append({
                "code": "EXPLODED_PART_BOUNDS",
                "severity": "major",
                "part": "asset",
                "issue": (
                    f"Overall asset bounds ({total_x:.2f}x{total_y:.2f}x{total_z:.2f}m) exceed {max_total_span:.1f}m "
                    "meter-scale character/creature envelope."
                ),
                "fix_hint": "Keep parts positioned and sized in METERS (~1.4..2.4m upright biped or ~0.6..2.2m creature).",
            })
        foot_boxes = [
            (str(p.get("name") or "foot"), pboxes[0])
            for p, pboxes in boxes_by_part
            if re.search(r"(?:^|_)(?:foot|feet|boot|boots|shoe|shoes)(?:_|$|\d)", str(p.get("name") or ""), re.I)
        ]
        has_mount_or_prop_below = any(
            re.search(r"broom|pedestal|plinth|base|rock|mount", str(p.get("name") or ""), re.I)
            for p in parts
        )
        if is_upright_biped and foot_boxes and not has_mount_or_prop_below:
            low_fnm, low_fb = min(foot_boxes, key=lambda kv: kv[1][0][2])
            if low_fb[0][2] > all_lo[2] + 0.35:
                findings.append({
                    "code": "FLOATING_FOOT_BASE",
                    "severity": "major",
                    "part": low_fnm,
                    "issue": (
                        f"Foot/boot '{low_fnm}' bottom Z={low_fb[0][2]:.2f}m sits >0.35m above the lowest "
                        f"asset bound (Z={all_lo[2]:.2f}m), meaning an oversized/misplaced part protrudes below the feet."
                    ),
                    "fix_hint": f"Ensure `{low_fnm}` is the lowest part resting at Z=0.0 and shrink/raise any part hanging below feet.",
                })

    if is_tree_asset:
        for p, _pboxes in boxes_by_part:
            nm = str(p.get("name") or "part")
            prim = str(p.get("primitive") or "").lower()
            if prim in ("beveled_box", "box"):
                findings.append({
                    "code": "TREE_BOX_PRIMITIVE",
                    "severity": "major",
                    "part": nm,
                    "issue": f"Tree part '{nm}' uses blocky primitive `{prim}` instead of organic branching wood or sculpted leaf sprays.",
                    "fix_hint": f"Replace `{nm}` with `botanical_branch` (for trunk/boughs) or `leaf_spray` (for canopy leaves).",
                })
            elif prim in ("sphere", "cone") and re.search(r"(?:canopy|leaf|leaves|foliage|crown|bush|needle)", nm, re.I):
                findings.append({
                    "code": "TREE_BLOB_CANOPY",
                    "severity": "major",
                    "part": nm,
                    "issue": f"Tree foliage '{nm}' uses primitive `{prim}` (lollipop blob/cone) instead of individual 3D `leaf_spray` blades.",
                    "fix_hint": f"Replace `{nm}` with `primitive: leaf_spray` (`leaf_count: 160`, `twig_branches: 5`) anchored at the bough tips.",
                })

    return findings


def snap_slightly_floating_parts(
    bp: dict[str, Any],
    *,
    max_gap_m: float = 0.09,
    overlap_m: float = 0.02,
) -> list[str]:
    """Deterministically weld slightly floating parts into the main body.

    Only parts that are NOT part of the main connected body are moved, and they move as one
    group: a detached leg chain has to travel as a whole, otherwise snapping its members onto
    each other just re-creates the same floating cluster. Parts that are already welded are
    left alone - pulling them onto their nearest neighbour only jitters the asset (an upper
    leg dragged down onto its own shin instead of into the hip socket).

    Mutates `bp` in-place and returns a list of snapped part descriptions.
    """
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if len(parts) < 3:
        return []
    groups, _tol = blueprint_part_groups(bp)
    if len(groups) <= 1:
        return []
    scale_global = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    boxes = [part_world_boxes(p, scale_global) for p in parts]
    main = max(groups, key=len)
    snapped: list[str] = []
    for grp in groups:
        if grp is main:
            continue
        best_d = math.inf
        best_vec = [0.0, 0.0, 0.0]
        best_other = ""
        for i in grp:
            for j in main:
                for a in boxes[i]:
                    for b in boxes[j]:
                        d, vec = _aabb_gap(a[0], a[1], b[0], b[1])
                        if d < best_d:
                            best_d, best_vec = d, list(vec)
                            best_other = str(parts[j].get("name") or "")
        if not (0.004 < best_d <= max_gap_m) or not best_other:
            continue
        # Seat the group with a solid overlap so the critic sees one body.
        factor = (best_d + overlap_m) / max(best_d, 1e-6)
        delta = [v * factor / scale_global for v in best_vec]
        # ... but a part that carries the ground contact may not be lifted off the floor.
        limit = blueprint_max_lift(bp, list(grp))
        if delta[2] > 0.0 and limit < math.inf:
            delta[2] = min(delta[2], limit / scale_global)
        moved: list[str] = []
        for i in grp:
            p = parts[i]
            at = p.get("at")
            if not isinstance(at, list) or len(at) != 3:
                continue
            is_midline = (not p.get("mirror_y")) and abs(_as_float(at[1], 0.0)) < 0.015
            try:
                p["at"] = [
                    round(float(at[0]) + delta[0], 4),
                    round(float(at[1]) + (0.0 if is_midline else delta[1]), 4),
                    round(float(at[2]) + delta[2], 4),
                ]
                moved.append(str(p.get("name") or ""))
            except (TypeError, ValueError):
                continue
        if moved:
            snapped.append(f"{','.join(moved)}->{best_other} ({best_d:.3f}m)")
            for i in grp:
                boxes[i] = part_world_boxes(parts[i], scale_global)
    return snapped

def _fmt3(x: float, y: float, z: float) -> str:
    return f"({x:.3f}, {y:.3f}, {z:.3f})"


def synthesize_render_fx(archetype: str, name: str = "", brief: str = "") -> dict[str, Any]:
    """Build deterministic PBR + rendering FX profile for manifest.yml (`render_fx`).

    Any newly scaffolded asset declares the rendering capabilities it consumes in
    Three.js / WebGL verification (`verify/web/fx_pipeline.mjs`), with `castle`
    and `architecture` assets enabling the full next-gen suite.
    """
    blob = f"{name} {brief}".lower()
    is_castle = archetype == "architecture" or any(
        k in blob for k in ("castle", "fortress", "citadel", "palace", "cathedral", "tower", "keep")
    )
    is_botanical = _is_botanical_tree_subject(name, brief) or any(
        k in blob for k in ("tree", "oak", "sakura", "blossom", "garden", "flower", "forest", "ivy", "leaf", "moss")
    )
    has_cloth = is_castle or any(
        k in blob for k in ("banner", "flag", "cape", "cloak", "robe", "tabard", "knight", "wizard", "witch", "dress", "sail")
    )
    has_water_or_metal = is_castle or archetype == "biped" or any(
        k in blob for k in ("moat", "water", "armor", "steel", "gold", "chrome", "car", "supercar", "crystal", "marble", "glass")
    )
    profile = "castle" if is_castle else ("foliage" if is_botanical else "character")
    return {
        "profile": profile,
        "cascaded_shadows": bool(is_castle or is_botanical),
        "albedo_maps": True,
        "roughness_maps": True,
        "ao_maps": True,
        "gpu_instancing": bool(is_castle or is_botanical),
        "translucent_leaves": bool(is_castle or is_botanical),
        "particle_petals": bool(is_castle or is_botanical),
        "cloth_simulation": bool(has_cloth),
        "screen_space_reflection": bool(has_water_or_metal),
        "volumetric_fog": bool(is_castle or is_botanical),
        "rim_light": True,
        "motion_blur": True,
        "bloom": True,
        "subsurface_scattering": True,
        "contact_shadows": True,
        "aerial_perspective": bool(is_castle or is_botanical),
    }


def _norm_question_text(text: str) -> str:
    """Case-, space- and punctuation-insensitive form of a judge question, to spot repeats."""
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


# Must-pass canary: true for any real render. A judge that answers "no" (or hedges) to
# everything fails it, the mirror of the must-fail `judge_canary`.
JUDGE_CANARY_PASS = {
    "id": "canary_object_visible",
    "q": "Is there a rendered 3D object visible in this image (not a blank or empty frame)?",
    "want": "yes",
}


def synthesize_manifest(
    name: str,
    slug: str,
    archetype: str,
    clips: list[str],
    state_machine: str | None,
    *,
    brief: str = "",
    custom_questions: list[dict[str, str]] | None = None,
    design_spec_file: str | None = None,
    stage_comparison_file: str | None = None,
    stage5_gaps: list[str] | None = None,
    hybrid_front_glb: str | None = None,
    neural_full_glb: str | None = None,
    reference_image_file: str | None = None,
    strict_reference_scope: bool = True,
    reference_explicit: bool | None = None,
    tri_budget: int | None = None,
) -> dict[str, Any]:
    """Build a complete, gate-ready `manifest.yml` with tailored discriminative vision-judge checks."""
    label = name.strip() or slug.replace("_", " ").title()
    _clean_brief_for_q = _clean_judge_question_text(_strip_injected_brief_annotations(brief))
    brief_hint = f" ({_clean_brief_for_q[:120]})" if _clean_brief_for_q else ""
    _strict_ref = bool(reference_image_file and strict_reference_scope)

    if _strict_ref:
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": (
                    f"Does the 3D render match the exact subject, silhouette, and proportions shown in the reference image "
                    f"for {label}{brief_hint} without inventing unrequested extra body parts?"
                ),
                "want": "yes",
            },
            {
                "id": "reference_features",
                "view": "front",
                "q": (
                    f"From the primary front view, does the {label} preserve the defining sculptural forms, contours, "
                    f"and visible features shown in the reference image?"
                ),
                "want": "yes",
            },
            {
                "id": "side_profile_layout",
                "view": "side_profile",
                "q": (
                    f"In side profile, does the {label} show coherent 3D depth and natural back/side continuation "
                    f"consistent with the reference image rather than a flattened sheet or distorted rear?"
                ),
                "want": "yes",
            },
            {
                "id": "ground_and_clearance",
                "view": "side_profile",
                "q": (
                    f"Does the {label} rest cleanly on the ground plane with intact silhouette proportions "
                    f"and no stray floating fragments?"
                ),
                "want": "yes",
            },
            {
                "id": "sculpted_silhouette",
                "view": "three_quarter",
                "q": (
                    f"Does the {label} show crisp sculpted relief and realistic PBR albedo, normal, roughness, "
                    f"and cavity shading matching the reference image?"
                ),
                "want": "yes",
            },
            {
                "id": "coherent_body",
                "view": "beauty",
                "q": (
                    f"Does the {label} form one cohesive 3D asset matching only the scope visible in the reference image "
                    f"with zero stray floating pieces?"
                ),
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is this a flat rectangular mechanical plate with circular holes?",
                "want": "no",
            },
        ]
    elif archetype == "quadruped":
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": f"Does the render clearly show a recognizable 3D {label}{brief_hint} rather than an unrelated abstract blob?",
                "want": "yes",
            },
            {
                "id": "four_legged_silhouette",
                "view": "beauty",
                "q": f"Does the {label} have a horizontal torso/body supported cleanly by four distinct legs?",
                "want": "yes",
            },
            {
                "id": "head_and_tail",
                "view": "three_quarter",
                "q": f"Does the {label} have a distinct sculpted head with facial features/ears and a tail at the rear?",
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is the subject a rigid mechanical component such as a flange, bracket, or flat metal plate?",
                "want": "no",
            },
            {
                "id": "sculpted_materials",
                "view": "three_quarter",
                "q": f"Does the {label} show contoured 3D sculpting and contrasting surface materials/colors rather than plain flat untextured cubes?",
                "want": "yes",
            },
            {
                "id": "coherent_body",
                "view": "beauty",
                "q": f"Does the {label} remain one coherent connected figure without disconnected floating chunks?",
                "want": "yes",
            },
            {
                "id": "ground_contact",
                "view": "beauty",
                "q": "Are the feet/paws resting cleanly on or near a ground plane rather than floating high in mid-air?",
                "want": "yes",
            },
        ]
    elif archetype == "biped":
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": f"Does the render clearly show a recognizable 3D {label}{brief_hint}?",
                "want": "yes",
            },
            {
                "id": "humanoid_posture",
                "view": "beauty",
                "q": f"Does the render show an upright humanoid {label} standing cleanly on two legs with distinct arms, torso, and head?",
                "want": "yes",
            },
            {
                "id": "sculpted_silhouette",
                "view": "upper_closeup",
                "q": f"Does the {label} have contoured sculpted 3D outfit/armor/head details and contrasting PBR materials rather than plain flat rectangles?",
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is the subject a rigid mechanical component such as a flange, bracket, or plate?",
                "want": "no",
            },
            {
                "id": "coherent_body",
                "view": "beauty",
                "q": f"Does the {label} stay one coherent connected character without detaching floating chunks?",
                "want": "yes",
            },
            {
                "id": "ground_contact",
                "view": "beauty",
                "q": "Are the character's feet resting cleanly on a ground plane?",
                "want": "yes",
            },
        ]
    elif archetype == "architecture":
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": f"Does the render clearly show a recognizable 3D {label}{brief_hint} architectural structure?",
                "want": "yes",
            },
            {
                "id": "architectural_details",
                "view": "three_quarter",
                "q": f"Does the {label} feature distinct multi-part architectural massing (walls, towers/roofs, doorway/gate, battlements or trim) rather than a single plain cube?",
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is the subject a small mechanical flange, bolt, or flat sheet-metal plate?",
                "want": "no",
            },
            {
                "id": "material_contrast",
                "view": "three_quarter",
                "q": f"Does the {label} show contrasting architectural materials (such as stone/brick masonry, dark roof tiles/timber, and metal/banner accents)?",
                "want": "yes",
            },
            {
                "id": "coherent_structure",
                "view": "beauty",
                "q": f"Is the {label} a cohesive grounded structure with zero floating disconnected blocks?",
                "want": "yes",
            },
        ]
    elif _is_botanical_tree_subject(label, brief):
        # Tree questions describe tree structure (not creature anatomy) and mix expected
        # answers, so a judge that answers "yes" to everything cannot score full marks.
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": f"Looking strictly at the 3D silhouette, is this unmistakably a recognizable {label}{brief_hint} rather than a bare pole, a lollipop ball on a stick, a blob, or a primitive block?",
                "want": "yes",
            },
            {
                "id": "trunk_meets_ground",
                "view": "side_profile",
                "q": f"Does the {label} have one visible trunk that stands on the floor and widens where it meets the ground?",
                "want": "yes",
            },
            {
                "id": "branching_structure",
                "view": "three_quarter",
                "q": f"Do several distinct branches split away from the trunk of the {label} and spread outward in different directions?",
                "want": "yes",
            },
            {
                "id": "canopy_foliage",
                "view": "front",
                "q": f"Is the foliage of the {label} made of many separate leaf clusters rather than one smooth ball, box, or cone?",
                "want": "yes",
            },
            {
                "id": "floating_pieces",
                "view": "beauty",
                "q": f"Is any branch, leaf cluster, or other piece of the {label} visibly detached and floating in the air away from the rest of it?",
                "want": "no",
            },
            {
                "id": "plain_cylinder_trunk",
                "view": "side_profile",
                "q": f"Is the trunk of the {label} a plain smooth cylinder or box with no taper, bends, or bark detail?",
                "want": "no",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is this a flat rectangular mechanical plate with circular holes?",
                "want": "no",
            },
        ]
    elif _is_vehicle_subject(label, brief):
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": f"Looking strictly at the 3D silhouette, is this unmistakably a recognizable {label}{brief_hint} rather than an unrelated creature, architectural building, or raw single box?",
                "want": "yes",
            },
            {
                "id": "side_profile_layout",
                "view": "side_profile",
                "q": f"In side profile, does the {label} show accurate front-to-back vehicle proportions (distinct front hood/cab/nose, elongated body cabin, and flat rear rather than collapsed or inverted geometry)?",
                "want": "yes",
            },
            {
                "id": "appendage_orientation",
                "view": "three_quarter",
                "q": f"Are the {label}'s exterior structural assemblies (wheels/axles, bumpers, mirrors, hood, roof, windshield) properly aligned and cleanly attached to the chassis/body?",
                "want": "yes",
            },
            {
                "id": "ground_and_clearance",
                "view": "side_profile",
                "q": f"Do the wheels/treads/undercarriage of the {label} rest cleanly on the ground plane with proper chassis ground clearance?",
                "want": "yes",
            },
            {
                "id": "sculpted_silhouette",
                "view": "front",
                "q": f"Does the {label} show accurate sculpted vehicle front geometry (hood, grille, headlights, windshield) plus contrasting PBR materials rather than a plain unshaped box?",
                "want": "yes",
            },
            {
                "id": "coherent_body",
                "view": "beauty",
                "q": f"Does the {label} form one cohesive connected 3D vehicle with zero detached floating roof panels, windows, lights, or wheels?",
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is this a flat rectangular mechanical plate with circular holes?",
                "want": "no",
            },
        ]
    elif _is_bust_head_subject(label, brief):
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": f"Looking strictly at the 3D silhouette, is this unmistakably a recognizable sculpted {label}{brief_hint} rather than an unrelated creature or plain block?",
                "want": "yes",
            },
            {
                "id": "side_profile_layout",
                "view": "side_profile",
                "q": f"In side profile, does the {label} show balanced front-to-back cranial, facial, and rear hair/neck depth rather than being crushed flat or hollowed out?",
                "want": "yes",
            },
            {
                "id": "appendage_orientation",
                "view": "three_quarter",
                "q": f"Are the {label}'s defining crown/hair/serpent/crest and facial features cleanly sculpted and integrated around the head without detached fragments?",
                "want": "yes",
            },
            {
                "id": "ground_and_clearance",
                "view": "side_profile",
                "q": f"Does the {label}'s neck or base rest stably on the ground plane rather than floating high in mid-air?",
                "want": "yes",
            },
            {
                "id": "sculpted_silhouette",
                "view": "front",
                "q": f"Does the {label} show clear sculpted facial/focal relief and realistic stone/PBR surface shading rather than featureless clay blobs?",
                "want": "yes",
            },
            {
                "id": "coherent_body",
                "view": "beauty",
                "q": f"Does the {label} form one cohesive connected 3D sculpture with zero stray floating pieces across all camera angles?",
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is this a flat rectangular mechanical plate with circular holes?",
                "want": "no",
            },
        ]
    else:
        questions = [
            {
                "id": "subject_identity",
                "view": "three_quarter",
                "q": f"Looking strictly at the 3D silhouette, is this unmistakably a recognizable {label}{brief_hint} rather than an unrelated creature, round egg/blob, or primitive block?",
                "want": "yes",
            },
            {
                "id": "side_profile_layout",
                "view": "side_profile",
                "q": f"In side profile, does the {label} show accurate front-to-back structural proportions (distinct front/head separated from the main body, and any rear/tail extending cleanly backward rather than truncated or folded inside)?",
                "want": "yes",
            },
            {
                "id": "appendage_orientation",
                "view": "three_quarter",
                "q": f"Are the {label}'s major appendages or structural modules (such as limbs, wings, arms, fins, turrets, or spars) clearly extended, properly oriented, and well-proportioned rather than stubby, buried inside the body, or pointing in the wrong direction?",
                "want": "yes",
            },
            {
                "id": "ground_and_clearance",
                "view": "side_profile",
                "q": f"Is the {label} grounded cleanly on the floor with realistic under-body leg/support clearance (not a fat belly scraping the ground with tiny stub feet)?",
                "want": "yes",
            },
            {
                "id": "sculpted_silhouette",
                "view": "front",
                "q": f"Does the {label} show accurate sculpted primary focal geometry (head/snout/facade) plus contrasting PBR materials rather than mismatched cones or noisy blobs?",
                "want": "yes",
            },
            {
                "id": "coherent_body",
                "view": "beauty",
                "q": f"Does the {label} form one cohesive connected 3D asset with zero detached floating necks, heads, or stray pieces across all angles?",
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is this a flat rectangular mechanical plate with circular holes?",
                "want": "no",
            },
        ]

    # Sanitize brief-derived noise out of default questions too so no question carries raw nested brackets
    for qd in questions:
        qd["q"] = _clean_judge_question_text(str(qd.get("q") or ""))[:260]

    if custom_questions:
        by_id = {str(q.get("id") or ""): i for i, q in enumerate(questions)}
        existing_ids = set(by_id.keys())
        seen_norm = {_norm_question_text(str(q.get("q") or "")) for q in questions}
        valid_views = {"three_quarter", "side_profile", "front", "back", "upper_closeup", "beauty", "opposite_three_quarter"}
        is_bust = _is_bust_head_subject(label, brief)
        _mismatched_bust_re = re.compile(r"\b(?:rear/tail|limbs, wings|turrets|under-body leg/support clearance|fat belly scraping)\b", re.I)
        _body_parts_scope_re = re.compile(
            r"\b(?:torso|pelvis|waist|hips?|thighs?|shins?|legs?|arms?|hands?|feet|paws?|hooves|tail|wings?|belly|turrets?)\b",
            re.I,
        )
        _explicit_scope_blob = f"{label} {_clean_brief_for_q}".lower()
        inserted: list[dict[str, str]] = []
        for idx_q, cq in enumerate(custom_questions[:8]):
            if not isinstance(cq, dict):
                continue
            qtxt = _clean_judge_question_text(str(cq.get("q") or ""))
            if len(qtxt) < 16:
                continue
            if is_bust and _mismatched_bust_re.search(qtxt):
                continue
            if _strict_ref:
                _unrequested = [
                    tok for tok in _body_parts_scope_re.findall(qtxt.lower())
                    if tok not in _explicit_scope_blob
                ]
                if _unrequested or _mismatched_bust_re.search(qtxt):
                    continue
            # A cut-off question changes meaning, and a repeat of a question already asked
            # counts the same answer twice: drop both instead of adding a "_spec" twin.
            if len(qtxt) > 260:
                continue
            q_norm = _norm_question_text(qtxt)
            if q_norm in seen_norm:
                continue
            seen_norm.add(q_norm)
            qid = re.sub(r"[^a-z0-9_]+", "_", str(cq.get("id") or f"anatomy_check_{idx_q + 1}").lower()).strip("_") or f"anatomy_check_{idx_q + 1}"
            vw = str(cq.get("view") or "three_quarter").strip().lower()
            if vw not in valid_views:
                vw = "three_quarter"
            wnt = str(cq.get("want") or "yes").strip().lower()
            if wnt not in ("yes", "no"):
                wnt = "yes"
            entry = {"id": qid, "view": vw, "q": qtxt, "want": wnt}
            if qid in existing_ids:
                # Replace the generic fallback entry in-place rather than cloning redundant *_spec duplicates
                questions[by_id[qid]] = entry
                continue
            existing_ids.add(qid)
            inserted.append(entry)
        if inserted:
            questions = questions[:1] + inserted + questions[1:]

    tex_sz = 1024 if (tri_budget and int(tri_budget) >= 4000) else 512
    eff_clips = list(clips) if clips else ["idle"]
    _is_static_prop = (
        archetype == "architecture"
        or _is_botanical_tree_subject(label, brief)
        or _is_vehicle_subject(label, brief)
    )
    if _is_static_prop:
        auto_rig_kind = "none"
    elif _is_bust_head_subject(label, brief):
        auto_rig_kind = "mechanical_prop"
    elif archetype == "quadruped":
        auto_rig_kind = "quadruped"
    elif re.search(r"\b(?:dragon|wyvern|griffin|gryphon|phoenix|bird|angel|winged)\b", f"{label} {brief}", re.I):
        auto_rig_kind = "winged_biped"
    elif archetype == "biped":
        auto_rig_kind = "humanoid"
    else:
        auto_rig_kind = "auto"

    expect_dict: dict[str, Any] = {
        "clips_count": len(eff_clips),
        "animations_min": len(eff_clips),
        "rig_mode": "rigid" if auto_rig_kind == "none" else "skinned",
    }
    if auto_rig_kind != "none":
        expect_dict["skins_min"] = 1

    manifest: dict[str, Any] = {
        "id": f"{slug}/v1",
        "pipeline_mode": "direct_mesh",
        "rig": "direct_mesh_rigid" if auto_rig_kind == "none" else "direct_mesh_skinned",
        "auto_rig": auto_rig_kind,
        "mesh_blueprint": "blueprint.yml",
        "mesh_out": f"build/{slug}_mesh.glb",
        "mesh_tex_size": tex_sz,
        "render_mode": "architecture" if archetype == "architecture" else "character",
        "render_fx": synthesize_render_fx(archetype, name, brief),
        "fps": 30,
        "clips": eff_clips,
        "expect": expect_dict,
        "exports": [
            f"out/{slug}.glb",
            f"out/{slug}.godot.tscn",
            f"out/{slug}.godot.glb",
            f"out/{slug}.unity.glb",
            f"out/{slug}.ue.glb",
            f"out/{slug}.ue.usda",
            f"out/{slug}.usda",
            f"out/{slug}.contact.png",
        ],
        "judge_canary": {
            "id": "canary_not_a_plate",
            "q": "Is this a flat rectangular mechanical plate with circular holes?",
            "want": "no",
        },
        "judge_canary_pass": dict(JUDGE_CANARY_PASS),
        "judge_questions": questions,
    }
    if state_machine:
        manifest["state_machine"] = state_machine
    if brief.strip():
        manifest["brief"] = brief.strip()
    if design_spec_file:
        manifest["design_spec"] = design_spec_file
    if stage_comparison_file:
        manifest["stage_comparison"] = stage_comparison_file
    if stage5_gaps:
        manifest["stage5_gaps"] = [str(g).strip()[:240] for g in stage5_gaps if str(g).strip()][:8]
    if hybrid_front_glb:
        manifest["hybrid_front_glb"] = hybrid_front_glb
    if neural_full_glb:
        manifest["neural_full_glb"] = neural_full_glb
        manifest["preserve_source_mesh"] = True
        if tri_budget and int(tri_budget) > 0:
            manifest["tri_budget"] = int(tri_budget)
    if reference_image_file:
        manifest["reference_image"] = reference_image_file
        if reference_explicit is not None:
            manifest["reference_explicit"] = bool(reference_explicit)
    return manifest


SCAFFOLD_SYSTEM = """You are a senior 3D game-asset technical director and sculptor authoring a strict JSON Blueprint for AgentRig's Rust `agentrig-kit` procedural sculptor.
STRICT OUTPUT FORMAT: Reply with ONLY one valid raw JSON object (`{"version":1,"asset":{...},"materials":{...},"parts":[...]}`) — NO markdown fences, NO prose, NO comments, NO extra symbols before `{` or after `}`. Double-quote all keys/strings, no trailing commas.
STRUCTURAL-FIRST DISCIPLINE:
- Coordinate system: right-handed Z-up meters, +X forward, +Y left, -Y right, Z=0 ground plane.
- Read the archetype and Stage-1 design plan in the user prompt as the source of truth. Establish the asset's actual primary structure, support/contact points, main masses, and directional relationships before secondary detail.
- Do not assume every asset has a torso, pelvis, head, neck, arms, legs, wings, wheels, chassis, tail, foundation, or any other named component. Include only parts appropriate to the supplied design and mandatory landmarks.
- Ground intended support/contact points at Z=0.0. Keep dependent structural assemblies physically connected, preserve meaningful clearance, and make front/rear, upper/lower, and left/right relationships legible from the specified coordinate system.
- For local +Z primitives (`loft`, `cone`, `capsule(axis="z")`, `lathe`), Euler XYZ (`R = Rz * Ry * Rx`): UP (+Z) `[0,0,0]`; DOWN (-Z) `[0,180,0]`; FORWARD (+X) `[0,90,0]`; BACKWARD (-X) `[0,-90,0]`; OUTWARD LEFT (+Y) `[-90,0,0]`. Never combine `axis: "x"` with `rot: [0,90,0]` or `axis: "y"` with `rot: [-90,0,0]`, and remember `capsule` is CENTERED at `at` (`-len/2..+len/2`), so vertical limb midpoints sit at `top_joint_z - 0.5 * len`.
- Use primitives according to form: `extrude_poly` or thin `beveled_box` for flat/planar surfaces; `lathe` for radially symmetric turned forms; `beveled_box` for planar hard-surface panels; appropriate loft/capsule/sphere forms for organic or elongated volumes. Keep `loft` station coordinates local to their part; do not double-apply world offsets.
- Use mirroring only for genuinely bilateral features and author only the source-side part required by the Blueprint mirroring convention. Keep paired components aligned and avoid duplicate mirrored siblings.
- Derive part count from asset complexity and Stage-1 landmarks. Do not chase a universal count target or add decorative filler to satisfy a quota. Every part should contribute to silhouette, structure, function, attachment, or a defining visual landmark.
- Assign coherent PBR materials appropriate to each surface class, with visible contrast in base color, roughness, and metallic response. Keep structural quality and visual identity ahead of micro-detail.
- Every child part should be anchored to the correct parent where supported by the schema and overlap enough to avoid detached/floating geometry."""



PLANNER_SYSTEM = """You are a Senior 3D Technical Director and Look-Dev Supervisor executing Stage 1 (Visual Understanding & Saved Design Spec) for AgentRig.
Before a single 3D vertex is authored, deeply understand what the requested asset looks like and save concrete, measurable checkpoints so Stages 2-5 can build and verify against them.
NEVER emit <think> tags or chain-of-thought prose. Output ONLY ONE raw valid JSON object (no markdown fences, no commentary) with this exact structure:
{
  "skeleton_summary": "1-2 sentences explaining the unmistakable silhouette, posture, spine orientation, and iconic visual cues across 3/4, side, and front views.",
  "visual_understanding": {
    "silhouette_cues": ["3-5 unmistakable outline cues visible in 3/4, side, and front views"],
    "posture_and_spine": "upright_biped | horizontal_quadruped | winged_creature | architectural | prop_vehicle + posture description",
    "focal_landmarks": ["head/jaw/helmet/ears/weapon/tail/wing/facade details that define identity"]
  },
  "bounds_m": {"length_x": 1.0, "width_y": 0.8, "height_z": 1.8, "torso_bottom_z": 0.85},
  "structural_parts": [
    {
      "part": "part_name",
      "role": "primary",
      "parent": "parent_part_or_ground",
      "extends_along": "+X | -X | +Y | -Y | +Z | -Z",
      "primitive": "loft | beveled_box | extrude_poly | capsule | sphere | cone | lathe",
      "rot_deg": [0.0, 0.0, 0.0],
      "mirror_y": false,
      "world_span": "x=.. y=.. z=.."
    }
  ],
  "skin_and_tone": {
    "primary_skin": {"material": "skin_or_hide", "preset": "skin_warm|fur_coat|scales_chitin|carved_stone|forged_steel", "rgb": [0.42, 0.54, 0.34], "roughness": 0.68, "note": "primary skin/hide/surface tone"},
    "secondary_surfaces": [
      {"material": "armor_or_cloth", "preset": "forged_steel|stitched_leather|woven_cloth", "rgb": [0.28, 0.25, 0.22], "roughness": 0.45, "metallic": 0.65, "note": "contrasting armor/garment/trim"}
    ],
    "accents": [
      {"material": "eyes_or_trim", "preset": "bone_horn|gilded_gold|emissive_accent|ceramic_gloss", "rgb": [0.92, 0.86, 0.72], "note": "tusks/eyes/buckles/highlights"}
    ],
    "contrast_notes": "1-sentence tonal & roughness contrast rule (e.g. matte olive-green skin vs dark weathered iron pauldrons and ivory tusks)."
  },
  "anti_patterns": ["3-5 specific failure modes to prevent for this subject"],
  "saved_points": [
    {"id": "cp_1", "category": "silhouette", "view": "three_quarter", "q": "One independently verifiable yes/no visual criterion", "want": "yes"},
    {"id": "cp_2", "category": "skeleton", "view": "side_profile", "q": "One independently verifiable yes/no structural criterion", "want": "yes"},
    {"id": "cp_3", "category": "mesh", "view": "front", "q": "One independently verifiable yes/no surface or landmark criterion", "want": "yes"},
    {"id": "cp_4", "category": "skin_tone", "view": "three_quarter", "q": "One independently verifiable yes/no material criterion", "want": "yes"}
  ]
}
Hard coordinate rules (right-handed Z-up meters, +X forward, +Y left, -Y right, Z=0 ground):
- For local +Z primitives (`loft`, `cone`, `capsule` with default `axis: "z"`, `lathe`), Euler XYZ `R=Rz*Ry*Rx` maps local +Z as:
  UP `+Z`=[0,0,0], DOWN `-Z`=[0,180,0], FORWARD `+X`=[0,90,0], BACKWARD `-X`=[0,-90,0], OUTWARD LEFT `+Y`=[-90,0,0].
  CRITICAL `capsule` RULE: `capsule` is centered on `at` (`[-len/2..+len/2]`) and aligned along `axis` (`z` by default) BEFORE `rot`; keep `axis: "z"` whenever setting non-zero `rot_deg` (NEVER combine `axis: "x"` with `rot_deg: [0,90,0]`).
- Upright bipeds (humanoid/orc/knight/mech): shoulders are wider along Y than chest depth X; legs stand vertically from Z=0.0 up to pelvis/hips (`torso_bottom_z >= 0.42*height_z`).
- Horizontal quadrupeds/creatures/dragons: body spans along X (`length_x > width_y`), legs lift belly off ground (`torso_bottom_z >= 0.25*height_z`), tails point BACKWARD `-X` (`rot_deg: [0,-90,0]`).
- Flat membranes/wings/fins/blades/capes MUST use `extrude_poly` or thin `beveled_box` — NEVER `lathe`.
- Vehicles (bus/car/truck/train/ship): center at X=0.0, Y=0.0 facing +X (front/hood/windshield/grille/bumper at +X, rear at -X); on hooded buses/trucks, end `body_shell` (passenger cabin) and `roof_panel` BEHIND the front `hood` (e.g. for a [-5, +5]m bus, cabin [-5.0, +3.9]m, upright `windshield` at cabin front +3.9m ABOVE the hood, and `hood` visibly protruding forward [+3.85, +5.0]m at lower tier Z=0.65..1.45m — NEVER span `body_shell` over top of `hood`/`windshield`!); inset `wheel_FL`/`wheel_RL` inside the wheelbase under the hood and rear overhang (e.g. +0.35..+0.42*L and -0.38..-0.30*L, NEVER at ±half_length bumper tips!), keep `chassis_frame` inside the bumpers and lifted (`chassis_bottom_z >= 0.45*wheel_diameter`) with visible axles and daylight beneath; keep `hood`/`grille`/`front_bumper`/`rear_bumper`/`headlights`/`taillights` at LOWER front/rear tier (`Z = 0.12*H .. 0.48*H`, proud of hood/body front — NEVER buried or on roof!); rectangular panels/windows/windshields/doors/chassis/roofs MUST use `beveled_box`; round wheels MUST use `lathe` (`rot_deg: [-90,0,0]`) or `capsule` (`axis: "y"`, `rot_deg: [0,0,0]`), NEVER `beveled_box`.
- Paired left/right parts MUST set `mirror_y: true` on the left (`+Y`) side ONLY (no separate `_R` entry).
- Keep `structural_parts` compact (8-16 concise primary landmarks covering the FULL body through `neck`/`head` and iconic props) so the complete JSON always finishes cleanly through `skin_and_tone` and `saved_points`.
- Provide 5-8 sharp `saved_points` covering silhouette, skeleton, mesh, and skin_tone across `three_quarter`, `side_profile`, and `front` views. Each checkpoint MUST test exactly ONE independently observable property visible in a plain unscaled PNG render; NEVER cite exact meter heights (e.g. `1.72m`), any degree/angle measurements (e.g. `15 degrees`, `-20 degrees yaw`), raw RGB tuples (e.g. `rgb ~0.95,0.85,0.45`), or YAML field names/coordinates (`mirror_y:true`, `Z=0.0`). Never combine several requirements with `and`/`or`. Split clearance, support visibility, proportions, attachment, orientation, and surface quality into separate checkpoints where needed. `category: "skeleton"` checkpoints MUST test ONLY bare structural anatomy/props visible in the pre-mesh blockout (no clothing/dress/armor textures, and only request left/right asymmetric poses when paired parts are authored unmirrored without `mirror_y: true`). State which view can actually show the property; use `want: "yes"` for required presence and `want: "no"` only for a clearly defined anti-pattern."""


def _archetype_guidance(name: str, archetype: str, brief: str = "") -> str:
    if archetype == "quadruped":
        return (
            f"Archetype: QUADRUPED ({name}).\n"
            "- Face +X (head at +X, tail at -X), body centered at Y=0, all 4 paws/hooves resting cleanly on Z=0.0.\n"
            "- LOFT LOCAL-ZERO RULE (CRITICAL): For EVERY `loft` part, `stations[].z` MUST be LOCAL coordinates starting at `0.0` up to segment length `L` (NEVER put world X/Z values in `stations[].z` when `at` is already non-zero — world_pos = at + rot * [0,0,z]!).\n"
            "- QUADRUPED LEG PROPORTIONS & UPRIGHT STACKING (CRITICAL): Lift the torso/belly cleanly off the ground (belly bottom Z = 35-45% of shoulder height, e.g. for a ~0.65m dog: belly bottom Z ~ 0.28-0.34m, torso top Z ~ 0.56-0.62m — clear open daylight under the belly, NEVER mouse-like stubby wheel legs!). Build ALL vertical leg segments with UPRIGHT `rot: [0, 0, 0]` (or slight anatomical pitch +/-15 deg — NEVER `rot: [0, 180, 0]`!), stacked cleanly bottom-to-top: compact grounded paw at Z=0.00..0.045m (`at[2] = 0.022`, size ~0.09x0.07x0.045m) -> lower shin/forearm at Z=0.04..0.26m -> upper thigh/arm at Z=0.23..0.46m -> shoulder/hip.\n"
            "- HEAD, MUZZLE & SYMMETRY: Keep all unpaired midline parts (`torso`, `chest_fluff`, `neck`, `head`, `muzzle`, `nose`, `tail`) strictly at `at[1] = 0.0`. Anchor `muzzle` directly onto the front of `head`, `nose` on the front tip of `muzzle`, upright or drooping `ear_L` (`mirror_y: true`) rooted into the skull sides (not floating handlebars), and NEVER place `chest_fluff` or any accessory forward of the head/muzzle (and omit stick-like forward whiskers on dogs).\n"
            "- Typical scale: cat ~0.38-0.45m tall & ~0.55m long; dog/wolf ~0.60-0.70m shoulder height & ~0.95m long; horse ~1.5m tall. Keep all parts seamlessly overlapped/joined with zero gaps."
        )
    if archetype == "biped":
        _is_witch_biped = bool(re.search(r"\b(?:witch|wizard|mage|sorcer)\b", f"{name} {brief}", re.I))
        return (
            f"Archetype: BIPED ({name}).\n"
            "- Upright humanoid standing on Z=0.0, facing +X (~1.72m adult, ~0.65m seated baby/toddler).\n"
            "- Paired limbs (`boot_L`/`foot_L`, `shin_L`, `thigh_L`, `upper_arm_L`, `forearm_L`, `hand_L`) MUST set `mirror_y: true` on `+Y` (NEVER single plural limbs at `Y=0` or separate `_left`/`_right` clones).\n"
            "- Include contoured `loft` pelvis/torso, neck + head + forward `eye_L` (`mirror_y: true`, `at[0] > 0`) and smooth `subdiv_levels`/`smooth_passes` (OMIT low `crease_deg` so organic forms stay smooth).\n"
            + (
                "- Wide hats: circular `hat_brim` `lathe` (not `beveled_box`) + tall pointed `cone` (`h >= 0.35m`). Horizontal `broom_handle`/`staff`: `capsule(axis=\"z\", rot=[0,90,0])` (NEVER `axis=\"y\"`!) with `broom_bristles` at `-X`.\n"
                if _is_witch_biped
                else "- Model only clothing, hair, gear, or props explicitly requested by the brief; omit unrelated wizard/knight accessories.\n"
            )
            + "- Keep dark cloth/hair `max(rgb) >= 0.24` (never pitch black) so silhouettes read clearly; zero floating parts."
        )
    if archetype == "architecture":
        return (
            f"Archetype: ARCHITECTURE ({name}).\n"
            "- Grounded foundation plinth resting cleanly at Z=0.0, facing +X (main gate/entrance on +X side), ~4.0-8.0m wide.\n"
            "- Include: stone/brick foundation base (`carved_stone` / `brick_masonry` albedo+roughness+AO), outer curtain walls + merlons/battlements, mirrored corner towers (`lathe`/`loft` cylinders with conical `roof_slate` spires + finials), central elevated keep/hall, recessed arched gatehouse with wooden door + iron portcullis bars + flanking torches/banners (`cloth_banner` for cloth simulation + `emissive_accent` for bloom), optional surrounding `moat_water` ring (SSR reflective), and exterior trees/bushes (`translucent_leaf` / `foliage_leaf`).\n"
            "- Ensure every tower, wall, roof, and crenelation overlaps cleanly into the structure below (zero floating roofs or bricks)."
        )
    if _is_vehicle_subject(name, brief):
        if _is_sports_car_subject(name, brief):
            return (
                f"Archetype: VEHICLE / LOW-SLUNG SUPERCAR ({name}).\n"
                "- SKELETON FIRST: Centered at X=0.0, Y=0.0, facing +X (low pointed front splitter/nose at +X, rear diffuser/wing at -X), ~4.6m long x 2.0m wide x 1.13m tall, 4 wide wheels resting cleanly on Z=0.0 (never a tall boxy bus!).\n"
                "- Low Stance & Wheel Arches: Keep `chassis_undertray` low (`Z = 0.07..0.14m`), inset wide `wheel_FL`/`wheel_RL` (`r~0.34m`, width~0.30m) using smooth 32-segment `lathe(rot=[-90.0, 0.0, 0.0], mirror_y=true)` (NEVER `beveled_box` wheels!) with machined multi-spoke alloy hubs (`wheel_hub_FL`/`RL`) & brake discs inside.\n"
                "- Flowing Wedge Silhouette (SMOOTH 8K, NO FACETED BOXES): Sculpt the sleek fastback body shell, flared front/rear fenders (`mirror_y: true`), raked hood, sloped canopy/greenhouse, side air intakes (`mirror_y: true`), and rear diffuser/spoiler using contoured multi-station `loft` (`segments: 32, subdiv_levels: 2, smooth_passes: 2`, OMIT `crease_deg`!) + tightly filleted sculpted panels (`segments: 5-6, bevel >= 0.025`).\n"
                "- Clearcoat Automotive PBR: Paint body/hood/fenders/roof/doors in `ceramic_gloss` (`roughness: 0.14, metallic: 0.42, wear: 0.01`, rich glossy color), smoked windshield/windows (`[0.14, 0.24, 0.34]`, `roughness: 0.06`), matte charcoal rubber tires (`[0.15, 0.16, 0.18]`, `roughness: 0.86`), and bright emissive LED headlights (`+X`) + Y-shaped taillights (`-X`)."
            )
        return (
            f"Archetype: VEHICLE ({name}).\n"
            "- SKELETON FIRST: Centered at X=0.0, Y=0.0, facing +X (front bumper/hood/grille/windshield at +X, rear bumper at -X; NEVER put front at X=0 or -X!), lowest tires/wheels resting cleanly on Z=0.0.\n"
            "- Ground Clearance & Wheels: Lift `chassis_frame` and `body_shell` cleanly above ground (`chassis_bottom_z >= 0.20m` and `>= 0.45 * wheel_diameter`, e.g. for ~0.8-0.95m bus wheels keep `chassis_frame` bottom ~0.40-0.50m, visible `front_axle_beam`/`rear_axle_beam`, and `body_shell` bottom ~0.55-0.75m so clear daylight and axles show beneath the body!); build 4+ mirrored round wheels on the `+Y` left side ONLY using `lathe(rot=[-90.0, 0.0, 0.0], mirror_y=true, profile=[[r_hub,-w/2],[r_tire,-w*0.36],[r_tire,w*0.36],[r_hub,w/2]])` OR `capsule(r, len, axis=\"y\", rot=[0.0, 0.0, 0.0], mirror_y=true)` — NEVER `beveled_box` wheels, NEVER `rot: [0, 0, 90]`, and NEVER emit both `_FL`/`door_left_*` (`mirror_y: true`) AND `_FR`/`door_right_*`!\n"
            "- Protruding Hood, Exposed Windshield & Inset Wheelbase (CRITICAL): End `body_shell` & `roof_panel` BEHIND the front `hood` (e.g. body_shell X=-5.0..+3.9m, upright `windshield` proud on cabin front X~+3.9m ABOVE the hood, and `hood` visibly protruding ahead [+3.85..+5.0]m at lower height Z~0.65..1.45m — NEVER let `body_shell` swallow `hood` or `windshield`!); inset `wheel_FL`/`front_axle_beam` cleanly under the front hood/cab and `wheel_RL`/`rear_axle_beam` inside rear overhang (NEVER at extreme ±half_length bumper tips!), keep `chassis_frame` inside bumpers!\n"
            "- Vertical Z-Tiers & Connected Panels (ZERO FLOATING OR ROOF-BUMPER PARTS): Place `front_bumper`/`front_grille`/`rear_bumper`/`headlight_L`/`taillight_L` proud at the LOWER front/rear tier (`Z = 0.15*H .. 0.48*H`, NEVER on roof or buried!); span `roof_panel` across cabin top; use `beveled_box` (NEVER `extrude_poly`) for rectangular panels/windows/doors/hood/bumpers; keep dark charcoal rubber (`tint >= 0.15`, not pitch black) + visible steel wheel hubs (`wheel_hub_FL`/`RL`) and tinted glass (`[0.24, 0.40, 0.56]`) so tires and windows stay crisp against the dark backdrop.\n"
            "- Build 16-36 distinct named parts with 4-6 contrasting smooth PBR materials (`ceramic_gloss` clearcoat on painted body, matte rubber tires, smoked glass) — omit low `crease_deg` on curved parts so geometry renders ultra-smooth."
        )
    if _is_botanical_tree_subject(name, brief):
        _lstyle = _infer_leaf_style(name, brief)
        return (
            f"Archetype: BOTANICAL TREE ({name}, leaf_style: {_lstyle}).\n"
            "- REAL-WORLD TREE STRUCTURE (ZERO BOXES, ZERO STRAIGHT CYLINDER TRUNKS, ZERO SPHERE/CONE BLOBS!):\n"
            "- Gnarled Root-Flared Trunk: Emit `trunk_and_roots` with `primitive: botanical_branch`, `material: trunk_bark` (`preset: tree_bark`), "
            "`points: [[0,0,0, 0.34], [0.05,0.02,0.85, 0.22], [0.10,-0.03,1.85, 0.16], [0.04,0.02,2.55, 0.11]]`, "
            "`flute_count: 6, flute_amp: 0.24, fork_depth: 1, fork_count: 3, segments: 18` so flared root buttresses rest cleanly on Z=0.0!\n"
            "- Asymmetric Curved Primary Boughs & Twigs: Emit 4-6 primary `bough_*` parts (`primitive: botanical_branch`, `fork_depth: 2, fork_count: 3, segments: 12`, `material: branch_wood`) "
            "starting overlapped INSIDE the upper trunk (`z ~ 1.5..2.4m`) and sweeping outward/upward across all azimuths (`+X/-X/+Y/-Y`) down to fine twigs (`r ~ 0.025m`).\n"
            f"- Individual 3D Leaves (`leaf_spray`): Emit 10-16 layered `leaf_canopy_*` parts (`primitive: leaf_spray`, `leaf_style: {_lstyle}`, `leaf_count: 150-210`, `leaf_len: 0.13`, `leaf_width: 0.068`, `twig_branches: 5`, `material: foliage_leaf`) "
            "anchored directly onto the outer bough & twig tips (`at` overlapping bough endpoints so zero parts float!). "
            "Leave airy negative space between clusters so dark furrowed boughs show through the canopy — NEVER emit `sphere`, `cone`, `beveled_box`, or plain `capsule` cylinders!"
        )
    return (
        f"Archetype: COMPLEX HERO CREATURE / VEHICLE / PROP ({name}).\n"
        "- SKELETON FIRST: Centered at X=0, Y=0, facing +X, lowest feet/base resting cleanly at Z=0.0.\n"
        "- Proportions & Ground Clearance: If the subject has legs/supports, lift the main torso/chassis cleanly off the ground (`torso_bottom_z >= 0.25 * height`) with articulated upper + lower legs down to `Z=0.0` (never stubby feet poking out of a ground-scraping egg).\n"
        "- Directional Appendages: Front/neck/snout extends toward `+X` (`rot: [0, 90, 0]` or `[0, 55, 0]`, sculpted upper+lower jaws — no cone beak unless a bird). Any tail/exhaust/rudder extends BACKWARD toward `-X` (`rot: [0, -90, 0]`, NEVER `[0, 90, 0]`). Vertical legs MUST stay upright (`rot: [0, 0, 0]`, NEVER `[0, 90, 0]`). Any wings/arms/fins fan OUTWARD laterally along `+Y` (`rot: [-90, 0, -15]` with `mirror_y: true` on `+Y` left parts ONLY, flat `extrude_poly` membranes in `stitched_leather`/`scales_chitin` — NEVER `lathe` or `woven_cloth`).\n"
        "- Build 16-36 distinct named parts across Primary -> Secondary -> Tertiary tiers with 4-6 contrasting smooth PBR materials (`subdiv_levels`/`smooth_passes`, omit low `crease_deg` on curved surfaces), every child declaring `attach_to: <parent>` with 5-10% overlap (`gap <= 0.004m`, zero floating parts)."
    )


_DIR_TO_ROT: dict[str, list[float]] = {
    "+z": [0.0, 0.0, 0.0],
    "-z": [0.0, 0.0, 0.0],  # Vertical limbs stay upright [0,0,0] so Stage-3 lofts never invert onto the floor
    "+x": [0.0, 90.0, 0.0],
    "-x": [0.0, -90.0, 0.0],
    "+y": [-90.0, 0.0, 0.0],
    "-y": [90.0, 0.0, 0.0],
}


def _skeleton_archetype_guidance(name: str, archetype: str, brief: str = "") -> str:
    """Return stage-2 structural constraints without leaking mesh/PBR instructions into blockout.

    This is deliberately archetype-level, not asset-level: it describes reusable construction
    relationships and leaves exact dimensions/landmarks to the Stage-1 plan.
    """
    if _is_vehicle_subject(name, brief):
        return (
            f"Stage-2 structural profile: VEHICLE ({name}).\n"
            "- Establish a coherent primary frame/chassis, main body or cabin mass, front/rear structure, "
            "wheel centers, and the axle/support relationships required by the Stage-1 landmarks.\n"
            "- Wheels/supports must contact Z=0.0; position wheel centers inside the overall front/rear bounds "
            "rather than at bumper extremes, and keep the primary frame elevated enough to expose meaningful "
            "undercarriage clearance and axle structure.\n"
            "- Where the design has a projecting engine/hood/nose, keep that front module distinct from and "
            "forward of the cabin/body mass. Do not let one full-length shell erase that front-to-cabin step.\n"
            "- Keep left/right running gear aligned and symmetric. Prioritize wheelbase, body/frame clearance, "
            "front/rear ordering, and connected major masses; omit lights, glass trim, badges, and finish materials "
            "unless Stage-1 explicitly marks one as a structural landmark."
        )
    if archetype == "quadruped":
        return (
            f"Stage-2 structural profile: QUADRUPED ({name}).\n"
            "- Establish a horizontal primary body, front head/neck mass, rear tail or hind structure where "
            "applicable, and four clearly separated support chains.\n"
            "- Keep the main body lifted above the ground by the support structure; ground all intended paws/hooves "
            "at Z=0.0 and keep upper/lower support segments connected. Keep paired supports symmetric."
        )
    if archetype == "biped" and _is_grounded_play_or_baby(name, brief):
        return (
            f"Stage-2 structural profile: SEATED/GROUNDED CHARACTER ({name}).\n"
            "- Build compact seated/kneeling proportions resting on Z=0.0 (total height ~0.55-0.80m for a baby/toddler), NOT a 1.75m standing adult pillar.\n"
            "- Ground the seated pelvis/diaper and bent legs/feet near Z=0.0, lean the chubby torso slightly forward (+X), reach paired arms downward/forward into the play area (+X), and keep a large expressive rounded head with small forward eyes and ears.\n"
            "- Include any grounded scene props/mud puddle/mounds on Z=0.0 right in front of the reaching hands using smooth sculpted volumes (NEVER cubes or boxes)."
        )
    if archetype == "biped":
        return (
            f"Stage-2 structural profile: BIPED ({name}).\n"
            "- Establish a grounded lower support pair, pelvis/torso mass, upper support pair, and `neck`/`head` (plus iconic headwear silhouette if essential) "
            "as required by the Stage-1 plan.\n"
            "- Stack connected limb segments in a plausible load path from ground to torso; preserve left/right "
            "symmetry and keep the torso clear of the ground. For centered `capsule` arm/leg segments, place `at` "
            "at the segment MIDPOINT (`shoulder_z - 0.5 * len` for downward upper arms, never at `shoulder_z` shooting upward into head/neck space). "
            "If the brief places the character astride/seated on a mount, vehicle, or held prop (such as a broom), preserve that seated pose and extend the horizontal prop shaft cleanly both behind (`-X`) and forward (`+X`) so hands reach onto the shaft rather than thin air. "
            "Exclude clothing textures, armor trim, and finish materials unless Stage-1 marks a structural block."
        )
    if archetype == "architecture":
        return (
            f"Stage-2 structural profile: ARCHITECTURE ({name}).\n"
            "- Establish a grounded foundation and connected primary load-bearing masses such as walls, towers, "
            "supports, floors, and roof volumes where required by the Stage-1 plan.\n"
            "- Keep stacked elements seated on their supports; avoid floating roof/tower assemblies and preserve "
            "openings or major facade setbacks that define the structure. Omit small facade decoration and finish."
        )
    if _is_botanical_tree_subject(name, brief):
        return (
            f"Stage-2 structural profile: BOTANICAL TREE ({name}).\n"
            "- Establish a grounded root-flared curved trunk (`botanical_branch` at `[0,0,0]` with `flute_count: 6, flute_amp: 0.24`) "
            "plus 4-6 curved asymmetric primary bough skeletons (`botanical_branch`, `fork_depth: 2`) spreading radially outward and upward into the crown.\n"
            "- Every bough MUST originate inside the upper trunk (zero floating branches) and taper organically toward twig tips; NEVER use `beveled_box` or straight `capsule` cylinders."
        )
    return (
        f"Stage-2 structural profile: {archetype.upper()} ({name}).\n"
        "- Derive primary masses, supports, attachments, and directional features from the Stage-1 structural "
        "landmarks. Ground intended contact points, preserve the planned silhouette and orientation, and connect "
        "dependent assemblies without introducing category assumptions that are absent from the design."
    )



_UNOBSERVABLE_CP_RE = re.compile(
    r"(?:\bmirror_y\b|\bbeveled_box\b|\bextrude_poly\b|\bsdf_blend\b|\br_bottom\b|\br_top\b|"
    r"\bsubdiv_levels\b|\bsmooth_passes\b|\bcrease_deg\b|\bground_z\b|\battach_to\b|"
    r"\bstations\b|profile\[|points\[|\bat\[|\brot\[|\bmax\s+rgb\b|\brgb\s*[><=~]|"
    r"\btint\s*[=:]|\broughness\s*[=:]|\bmetallic\s*[=:]|\bpreset\s*[=:]|\blathe\b|\bloft\b)",
    re.I,
)
_EXACT_METRIC_CP_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:m|cm|mm|deg|degrees)\b|\balong\s+(?:the\s+)?[+-]?[xyz]\s+axis\b|"
    r"(?:(?<![a-z0-9_])[+-][xyz](?:\s+axis|\s+side|\s+face)?(?![a-z0-9_]))|"
    r"\bleft\s*\(\+y\)|\bright\s*\(-y\)|\bz\s*=\s*0(?:\.0)?\b)",
    re.I,
)


def _sanitize_saved_points(
    saved_points: list[dict[str, Any]],
    *,
    name: str,
    archetype: str,
    brief: str = "",
) -> list[dict[str, Any]]:
    """Strip YAML/code/numeric telemetry out of Stage-1 VLM checkpoints so every question is answerable from a PNG."""
    cleaned: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for idx, raw_sp in enumerate(saved_points or []):
        if not isinstance(raw_sp, dict):
            continue
        sp = dict(raw_sp)
        q = str(sp.get("q") or sp.get("question") or "").strip()
        if not q:
            continue
        cat = str(sp.get("category") or "silhouette").strip().lower()
        if cat not in ("silhouette", "skeleton", "mesh", "skin_tone"):
            cat = "silhouette"
        view = str(sp.get("view") or "three_quarter").strip().lower()
        want = str(sp.get("want") or "yes").strip().lower()
        sid = str(sp.get("id") or f"cp_{idx + 1}").strip()

        qlow = q.lower()
        if "mirror_y" in qlow:
            q = "Are paired limbs symmetrical on both left and right sides of the body?"
            view = "front"
            cat = "skeleton"
        else:
            q = re.sub(r"\s*(?:with|and|\()\s*(?:max\s+)?rgb\s*[><=~][^?.)]*\)?", "", q, flags=re.I)
            q = re.sub(r"\b(?:grounded\s+)?(?:on|at)\s+z\s*=\s*0(?:\.0+)?\b", lambda m: ("grounded " if "grounded" in m.group(0).lower() else "") + "on the ground plane", q, flags=re.I)
            q = re.sub(r"\bhorizontally\s+along\s+(?:the\s+)?[+-]?x\s+axis\b", "horizontally across the figure rather than standing vertical", q, flags=re.I)
            q = re.sub(r"\bextending\s+(?:backward|rearward)\s+along\s+(?:the\s+)?-x\s+axis\b", "extending behind the body", q, flags=re.I)
            q = re.sub(r"\bfacing\s+(?:forward\s+)?along\s+(?:the\s+)?\+?x\s+axis\b", "facing forward", q, flags=re.I)
            q = re.sub(r"\balong\s+(?:the\s+)?\+z\s+axis\b", "vertically upright", q, flags=re.I)
            q = re.sub(r"\balong\s+(?:the\s+)?[+-]?[xyz]\s+axis\b", "", q, flags=re.I)
            q = re.sub(r"\s*\([^)]*(?:\+x|-x|\+y|-y|\+z|-z|z\s*=\s*0|rgb)[^)]*\)", "", q, flags=re.I)
            q = re.sub(r"\s{2,}", " ", q).strip()
            if not q.endswith("?"):
                q = q.rstrip(" .!") + "?"

        if len(q) < 14 or _UNOBSERVABLE_CP_RE.search(q) or _EXACT_METRIC_CP_RE.search(q):
            continue
        qlow2 = q.lower()
        # Forward/backward X-aligned props (broom handles, staves, swords, tails) foreshorten to a dot in front (+X) view
        if view == "front" and re.search(
            r"\b(?:broom(?:stick|\s+handle)?|staff|wand|spear|lance|sword|rifle|barrel|tail|extending\s+(?:horizontally|rearward|behind|forward|outward))\b",
            qlow2,
        ):
            view = "three_quarter" if ("three-quarter" in qlow2 or "three quarter" in qlow2 or "angled" in qlow2) else "side_profile"
        # Cloaked/robed or mounted bipeds conceal bare upper leg cylinders inside robe/cloak hems
        clean_subj = f"{name} {_strip_injected_brief_annotations(brief)}".lower()
        if archetype == "biped" and re.search(
            r"\b(?:witch|wizard|mage|cloak|robe|gown|dress|skirt|mounted|riding|broom|seated)\b",
            clean_subj,
        ):
            if re.search(r"\b(?:vertical|cylindrical|straight)\s+legs?\b", qlow2) or (
                "legs" in qlow2 and ("flat on" in qlow2 or "ground" in qlow2) and "cloak" not in qlow2 and "robe" not in qlow2
            ):
                q = "Are boots or feet grounded cleanly beneath the hem of the robe or mount?"
                view = "three_quarter"
                cat = "skeleton"
        if q.lower() in seen_q:
            continue
        seen_q.add(q.lower())
        cleaned.append({"id": sid, "category": cat, "view": view, "q": q[:260], "want": want})

    if not cleaned or (len(cleaned) < min(4, len(saved_points or []))):
        man_fb = synthesize_manifest(name, slugify_asset(name), archetype, ["idle"], None, brief=brief)
        for idx, mq in enumerate(man_fb.get("judge_questions") or []):
            if len(cleaned) >= 5:
                break
            q = str(mq.get("q") or "").strip()
            if not q or q.lower() in seen_q:
                continue
            qid = str(mq.get("id") or f"cp_vis_{idx + 1}")
            qlow = q.lower()
            if qid == "humanoid_posture" and re.search(r"\b(on a |riding|seated|mounted|flying|broom|horse|bike|chair)\b", brief or "", re.I):
                continue
            cat = "skin_tone" if ("material" in qid or "material" in qlow) else ("silhouette" if qid == "subject_identity" else "mesh")
            seen_q.add(q.lower())
            cleaned.append({
                "id": qid,
                "category": cat,
                "view": str(mq.get("view") or "three_quarter"),
                "q": q[:260],
                "want": str(mq.get("want") or "yes"),
            })
    return cleaned[:8]


def _sanitize_skeleton_plan(raw_obj: Any) -> dict[str, Any] | None:
    """Validate and enforce exact Euler orientation consistency on a Stage-1 skeleton plan."""
    if not isinstance(raw_obj, dict):
        return None
    summary = str(raw_obj.get("skeleton_summary") or "").strip()
    sparts_in = raw_obj.get("structural_parts")
    if not summary and not isinstance(sparts_in, list):
        return None
    _san_lr = (("_fl", "_fr"), ("_rl", "_rr"), ("_bl", "_br"), ("_left", "_right"), ("_l", "_r"))
    san_drop_rights: set[str] = set()
    if isinstance(sparts_in, list):
        for item in sparts_in[:18]:
            if isinstance(item, dict) and item.get("mirror_y"):
                pn = str(item.get("part") or "").strip().lower()
                for lsfx, rsfx in _san_lr:
                    if pn.endswith(lsfx) and len(pn) > len(lsfx):
                        san_drop_rights.add(pn[: -len(lsfx)] + rsfx)
                if "_left_" in pn:
                    san_drop_rights.add(pn.replace("_left_", "_right_", 1))
                if pn.startswith("left_"):
                    san_drop_rights.add("right_" + pn[5:])
    sparts_out: list[dict[str, Any]] = []
    if isinstance(sparts_in, list):
        for item in sparts_in[:18]:
            if not isinstance(item, dict):
                continue
            pname = str(item.get("part") or "").strip()
            if not pname or pname.lower() in san_drop_rights:
                continue
            ext = str(item.get("extends_along") or "").strip().lower().replace(" ", "")
            prim = str(item.get("primitive") or "loft").strip().lower()
            if prim == "lathe" and _PLANAR_NAME_RE.search(pname):
                prim = "extrude_poly"
            rot = _as_vec3(item.get("rot_deg"), (0.0, 0.0, 0.0))
            if _WHEEL_NAME_RE.search(pname) and prim in ("beveled_box", "box", "cube"):
                prim = "lathe"
                ext = "+y"
                rot = [-90.0, 0.0, 0.0]
            if ext in _DIR_TO_ROT and prim in ("loft", "capsule", "cone"):
                dx, dy, dz = _rot_xyz(0.0, 0.0, 1.0, rot[0], rot[1], rot[2])
                aligned = (
                    (ext == "-x" and dx < -0.35)
                    or (ext == "+x" and dx > 0.35)
                    or (ext == "+y" and dy > 0.35)
                    or (ext == "-y" and dy < -0.35)
                    or (ext == "+z" and dz > 0.35)
                    or (ext == "-z" and dz < -0.35)
                )
                if not aligned:
                    rot = list(_DIR_TO_ROT[ext])
            sparts_out.append({
                "part": pname,
                "role": str(item.get("role") or "primary").strip(),
                "parent": str(item.get("parent") or "root").strip()[:48],
                "extends_along": ext.upper() if ext else "+Z",
                "primitive": prim,
                "rot_deg": rot,
                "mirror_y": bool(item.get("mirror_y", False)),
                "world_span": str(item.get("world_span") or "").strip()[:80],
            })
    anti = [str(a).strip()[:160] for a in (raw_obj.get("anti_patterns") or []) if str(a).strip()][:5]
    raw_saved = raw_obj.get("saved_points") or raw_obj.get("judge_questions") or []
    saved_out: list[dict[str, str]] = []
    seen_q: set[str] = set()
    for idx_q, cq in enumerate(raw_saved[:8]):
        if isinstance(cq, dict) and str(cq.get("q") or cq.get("question") or "").strip():
            qtxt = str(cq.get("q") or cq.get("question") or "").strip()[:260]
            if qtxt.lower() in seen_q:
                continue
            seen_q.add(qtxt.lower())
            cat = str(cq.get("category") or "silhouette").strip().lower()
            if cat not in ("silhouette", "skeleton", "mesh", "skin_tone"):
                cat = "silhouette"
            saved_out.append({
                "id": str(cq.get("id") or f"saved_point_{idx_q + 1}").strip(),
                "category": cat,
                "view": str(cq.get("view") or "three_quarter").strip().lower(),
                "q": qtxt,
                "want": str(cq.get("want") or "yes").strip().lower(),
            })
    for idx_q, cq in enumerate((raw_obj.get("judge_questions") or [])[:4]):
        if isinstance(cq, dict) and str(cq.get("q") or "").strip():
            qtxt = str(cq.get("q") or "").strip()[:260]
            if qtxt.lower() in seen_q:
                continue
            seen_q.add(qtxt.lower())
            saved_out.append({
                "id": str(cq.get("id") or f"judge_q_{idx_q + 1}").strip(),
                "category": str(cq.get("category") or "silhouette").strip().lower(),
                "view": str(cq.get("view") or "three_quarter").strip().lower(),
                "q": qtxt,
                "want": str(cq.get("want") or "yes").strip().lower(),
            })
    bounds = raw_obj.get("bounds_m") if isinstance(raw_obj.get("bounds_m"), dict) else (raw_obj.get("bounds_target") if isinstance(raw_obj.get("bounds_target"), dict) else {})
    vu_in = raw_obj.get("visual_understanding") if isinstance(raw_obj.get("visual_understanding"), dict) else {}
    vu_out = {
        "silhouette_cues": [str(x).strip()[:160] for x in (vu_in.get("silhouette_cues") or []) if str(x).strip()][:6],
        "posture_and_spine": str(vu_in.get("posture_and_spine") or "").strip()[:180],
        "focal_landmarks": [str(x).strip()[:160] for x in (vu_in.get("focal_landmarks") or []) if str(x).strip()][:6],
    }
    st_in = raw_obj.get("skin_and_tone") if isinstance(raw_obj.get("skin_and_tone"), dict) else {}
    skin_out = {
        "primary_skin": st_in.get("primary_skin") if isinstance(st_in.get("primary_skin"), dict) else {},
        "secondary_surfaces": [x for x in (st_in.get("secondary_surfaces") or []) if isinstance(x, dict)][:4],
        "accents": [x for x in (st_in.get("accents") or []) if isinstance(x, dict)][:4],
        "contrast_notes": str(st_in.get("contrast_notes") or "").strip()[:260],
    }
    return {
        "skeleton_summary": summary[:360],
        "visual_understanding": vu_out,
        "bounds_m": bounds,
        "structural_parts": sparts_out,
        "skin_and_tone": skin_out,
        "anti_patterns": anti,
        "saved_points": saved_out,
        "judge_questions": saved_out[:6],
    }


_PLAN_SCHEMA_HINT = (
    'JSON object with keys: "visual_understanding" ({summary, silhouette_traits, proportions_notes}), '
    '"skin_and_tone" ({primary_skin, secondary_surfaces, accents, contrast_notes}), '
    '"bounds_target" ({height_z, width_y, length_x, torso_bottom_z}), '
    '"landmarks" (list of {part, role, parent, extends_along, primitive, rot_deg, mirror_y, world_span}), '
    '"anti_patterns" (list of strings), and "saved_points" (list of 4-6 {id, category, view, q, want}).'
)

_BLUEPRINT_SCHEMA_HINT = (
    'Valid agentrig-kit Blueprint JSON object with keys: '
    '"asset" ({name, category, units: "m", up: "Z", forward: "+X"}), '
    '"materials" (dict of material_name -> {preset, tint: [r,g,b], roughness, metallic}), '
    'and "parts" (non-empty list of part objects each with name, primitive, material, at: [x,y,z], '
    'rot: [rx,ry,rz], mirror_y: bool, and valid primitive parameters such as size/radius/length/stations/points).'
)


def _invoke_blueprint_with_rescue(
    model: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    name: str,
    archetype: str,
    formatter_models: list[Any],
    context_label: str,
    is_local_cpu: bool = False,
    min_parts: int = 4,
    ground_to_floor: bool = True,
) -> tuple[dict[str, Any] | None, str, str]:
    """Call an LLM for a JSON blueprint; if it times out with partial streamed content OR
    emits invalid/truncated JSON/YAML, send that raw data to a fast text formatter model
    to repair and complete it cleanly instead of discarding the work.

    Returns `(normalized_bp_or_None, status_message, raw_reply_for_repair)`.
    """
    if is_local_cpu and len(system_prompt) + len(user_prompt) > 8200:
        keep_budget = max(2000, 8200 - len(system_prompt))
        if len(user_prompt) > keep_budget:
            head_k = int(keep_budget * 0.62)
            tail_k = keep_budget - head_k
            user_prompt = user_prompt[:head_k].rstrip() + "\n...[trimmed for 4k ctx]...\n" + user_prompt[-tail_k:].lstrip()
    raw_reply = ""
    call_err = ""
    try:
        if not is_local_cpu and providers._handoff_mod().split_cloud_local_enabled():
            lworkers = providers.local_worker_models()
            if lworkers:
                def _valid_bp_json(cand_s: str) -> bool:
                    bp_cand, _ = parse_blueprint_yaml(
                        cand_s, name=name, archetype=archetype, min_parts=min_parts, ground_to_floor=ground_to_floor,
                    )
                    return bp_cand is not None
                raw_reply, _hmeta = providers._handoff_mod().handoff_reason_then_local(
                    planner=model,
                    local_worker=lworkers[0],
                    task_prompt=user_prompt,
                    output_kind="blueprint_json",
                    schema_hint=_BLUEPRINT_SCHEMA_HINT,
                    planner_system=system_prompt,
                    plan_tokens=1536,
                    worker_tokens=3072,
                    validate_fn=_valid_bp_json,
                )
        if not raw_reply:
            raw_reply = _invoke_model_json(model, system_prompt, user_prompt, is_local_cpu=is_local_cpu)
    except providers.ProviderError as e:
        call_err = str(e)
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 60:
            print(
                f"[scaffold:{slugify_asset(name)}] {context_label}: primary model failed/timed out with "
                f"{len(partial)} chars of partial data -> rescuing via text formatter..."
            )
            rescued_txt, rescue_src = providers.rescue_and_format_json(
                partial,
                schema_hint=_BLUEPRINT_SCHEMA_HINT,
                models=formatter_models,
                exclude_model=model,
                context_label=f"{context_label}:timeout_rescue",
            )
            if rescued_txt:
                bp_r, st_r = parse_blueprint_yaml(rescued_txt, name=name, archetype=archetype, min_parts=min_parts, ground_to_floor=ground_to_floor)
                if bp_r is not None:
                    if ground_to_floor:
                        snap_slightly_floating_parts(bp_r, max_gap_m=0.08)
                    return bp_r, f"ok (rescued partial timeout via {rescue_src})", rescued_txt
        return None, f"model unreachable: {call_err}", ""
    except Exception as e:  # noqa: BLE001
        return None, f"model unreachable: {e}", ""

    bp, status = parse_blueprint_yaml(raw_reply, name=name, archetype=archetype, min_parts=min_parts, ground_to_floor=ground_to_floor)
    if bp is not None:
        if ground_to_floor:
            snap_slightly_floating_parts(bp, max_gap_m=0.08)
        return bp, "ok", raw_reply

    if len((raw_reply or "").strip()) >= 40:
        print(
            f"[scaffold:{slugify_asset(name)}] {context_label}: invalid/truncated output ({status[:100]}) "
            f"with {len(raw_reply)} chars -> sending to text formatter to complete & repair..."
        )
        rescued_txt, rescue_src = providers.rescue_and_format_json(
            raw_reply,
            schema_hint=_BLUEPRINT_SCHEMA_HINT,
            models=formatter_models,
            exclude_model=model,
            context_label=f"{context_label}:format_rescue",
        )
        if rescued_txt:
            bp_r, st_r = parse_blueprint_yaml(rescued_txt, name=name, archetype=archetype, min_parts=min_parts, ground_to_floor=ground_to_floor)
            if bp_r is not None:
                if ground_to_floor:
                    snap_slightly_floating_parts(bp_r, max_gap_m=0.08)
                return bp_r, f"ok (formatted & completed via {rescue_src})", rescued_txt
            status = f"{status}; rescue re-parse failed: {st_r}"

    return None, status, rewrite.parse_blueprint(raw_reply)



def _inspect_reference_image_with_vlm(
    name: str,
    archetype: str,
    ref_path: Path,
    *,
    brief: str = "",
    providers_path: Path | None = None,
    judge_provider: Any | None = None,
) -> tuple[str, Any | None]:
    """Use a live multimodal VLM to read exact visual silhouette, proportions, and parts from `ref_front.png`."""
    if not ref_path.is_file():
        return "", judge_provider
    prov = judge_provider
    if prov is None:
        prov = pick_scaffold_vision_judge(name, archetype, ref_path, providers_path=providers_path, timeout=20)
    if prov is None:
        return "", None
    raw_prov = getattr(prov, "provider", None) or prov
    base_url = str(getattr(raw_prov, "base_url", "") or "")
    endpoint = str(getattr(raw_prov, "endpoint", "") or (base_url.rstrip("/") + "/chat/completions" if base_url else ""))
    is_local_vlm = not providers.judge_vision.is_remote_endpoint(base_url)
    prompt = (
        f"You are inspecting the reference image for **{name}**. "
        + (f"User brief: {brief.strip()[:180]}. " if brief.strip() else "")
        + "Describe ONLY what is ACTUALLY visible in this exact image in <= 100 words: "
        "(1) exact visible scope & crop (e.g. head/bust only, upper torso, standalone prop, architecture, or full figure — explicitly note if lower body, legs, torso, tail, or wings are NOT shown); "
        "(2) silhouette, orientation, proportions, and main visible sculpted features; "
        "(3) exact surface colors, finish (matte vs metallic/glossy/stone), and fine detail. "
        "STRICT: NEVER assume or invent unshown body parts, torsos, limbs, legs, tails, wings, or extras."
    )
    try:
        key = raw_prov.api_key() if hasattr(raw_prov, "api_key") else "local"
        model_id = (
            providers.resolve_judge_model(raw_prov)
            if isinstance(raw_prov, providers.Provider)
            else str(getattr(prov, "model", None) or getattr(raw_prov, "model", "") or "")
        )
        ans = providers.judge_vision.ask_image(
            ref_path,
            prompt,
            key,
            model=model_id,
            want="describe",
            timeout=90 if is_local_vlm else 30,
            endpoint=endpoint,
            extra_body=getattr(raw_prov, "extra_body", None),
            retries=0 if is_local_vlm else 1,
            max_tokens=220,
        )
        cleaned = re.sub(r"\s+", " ", str(ans or "")).strip()[:520]
        return cleaned, prov
    except Exception:  # noqa: BLE001
        return "", prov


def plan_asset_skeleton(
    name: str,
    archetype: str,
    model: Any,
    *,
    brief: str = "",
    reference_visual_reading: str = "",
    formatter_models: list[Any] | None = None,
    has_reference: bool = False,
) -> dict[str, Any] | None:
    """Stage-1 Thinking Pass: design a clean structural skeleton, axis table, anti-patterns,
    and subject-specific vision judge questions BEFORE authoring raw blueprint coordinates.
    """
    _ref_scoped = bool(has_reference or reference_visual_reading.strip())
    user_lines = [
        f"Design the Stage-1 plan and 3-4 detailed visual verification questions for: **{name}**"
        + ("" if _ref_scoped else f" (archetype: {archetype})")
        + ".",
    ]
    if brief.strip():
        user_lines.append(f"Design brief: {brief.strip()}")
    if reference_visual_reading.strip():
        user_lines.append(f"Reference image VLM visual inspection (match ONLY what is shown): {reference_visual_reading.strip()}")
    if _ref_scoped:
        user_lines += [
            "",
            "STRICT REFERENCE SCOPE: A reference image is provided. Plan and verify ONLY what is visibly present in the reference image "
            "(plus anything explicitly requested in the brief). Do NOT invent, add, or ask judge questions about an unshown body, "
            "torso, legs, arms, limbs, tail, wings, wheels, or extra accessories unless visibly present in the image or explicitly asked in the brief.",
        ]
    elif archetype in ("quadruped", "biped", "architecture") or _is_vehicle_subject(name, brief) or _is_botanical_tree_subject(name, brief):
        user_lines += ["", _archetype_guidance(name, archetype, brief)]
    user_lines += [
        "Focus on an unmistakable, structurally faithful silhouette matching the target subject (not a plain block or egg/blob).",
        *(["For bipedal subjects, ALWAYS include the full structural chain through `neck` and `head` (and defining headwear/hat/crown when specified) inside `structural_parts` — do not stop early after hands/limbs."] if (archetype == "biped" and not _ref_scoped) else []),
        "Specify exact `extends_along` (`+X`, `-X`, `+Y`, `+Z`, `-Z`), verified `rot_deg`, appropriate primitives, support/contact relationships, and falsifiable yes/no `judge_questions` across `three_quarter`, `side_profile`, and `front` views. Each judge question MUST check exactly ONE independently observable property; do not combine multiple requirements in one yes/no question. Split proportions, clearance, visibility, attachment, orientation, and silhouette into separate checks where needed.",
        "Reply with ONLY the strict raw JSON plan.",
    ]
    msgs = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": "\n".join(user_lines)},
    ]
    is_local_cpu = bool(
        getattr(model, "provider", None)
        and not providers.judge_vision.is_remote_endpoint(model.provider.base_url)
    )
    plan_tokens = 2048 if is_local_cpu else 10240
    reply = ""
    try:
        try:
            reply = model.complete(msgs, max_tokens=plan_tokens, response_format={"type": "json_object"})
        except TypeError:
            reply = model.complete(msgs, max_tokens=plan_tokens)
    except providers.ProviderError as e:
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 60:
            rescued, _rsrc = providers.rescue_and_format_json(
                partial,
                schema_hint=_PLAN_SCHEMA_HINT,
                models=list(formatter_models or [model]),
                exclude_model=model,
                context_label=f"stage1:{slugify_asset(name)}:timeout_rescue",
            )
            if rescued:
                reply = rescued
        if not reply:
            print(f"[scaffold:{slugify_asset(name)}] stage-1 plan skipped ({type(e).__name__}: {str(e)[:160]})")
            return None
    except Exception as e:  # noqa: BLE001
        print(f"[scaffold:{slugify_asset(name)}] stage-1 plan skipped ({type(e).__name__}: {str(e)[:160]})")
        return None
    raw = (reply or "").strip()
    raw = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<think>.*?</think>", " ", raw, flags=re.S | re.I).strip()
    parsed = None
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            parsed = None
    if parsed is None and len(raw) >= 40:
        rescued, _rsrc = providers.rescue_and_format_json(
            raw,
            schema_hint=_PLAN_SCHEMA_HINT,
            models=list(formatter_models or [model]),
            exclude_model=model,
            context_label=f"stage1:{slugify_asset(name)}:format_rescue",
        )
        if rescued:
            try:
                parsed = json.loads(rescued)
            except Exception:  # noqa: BLE001
                parsed = None
    if parsed is None:
        return None
    return _sanitize_skeleton_plan(parsed)


def format_skeleton_plan(plan: dict[str, Any] | None) -> str:
    """Render a Stage-1 structural skeleton plan as concise, actionable prompt context."""
    if not isinstance(plan, dict) or not (plan.get("skeleton_summary") or plan.get("structural_parts")):
        return ""
    lines = ["Stage-1 Structural Skeleton Plan (EXECUTE THIS SKELETON ACCURATELY):"]
    if plan.get("skeleton_summary"):
        lines.append(f"- Silhouette layout: {plan['skeleton_summary']}")
    b = plan.get("bounds_m") or {}
    if b:
        b_txt = ", ".join(f"{k}={v}" for k, v in b.items())
        lines.append(f"- Target bounds (meters): {b_txt}")
    if plan.get("structural_parts"):
        lines.append("- Mandatory Primary Structural Blocks:")
        for sp in plan["structural_parts"][:18]:
            mir_s = " mirror_y=true" if sp.get("mirror_y") else ""
            lines.append(
                f"  * {sp['part']} ({sp['role']}): primitive={sp['primitive']}, extends={sp['extends_along']}, "
                f"rot={sp['rot_deg']}{mir_s}, span={sp.get('world_span', '')}"
            )
    if plan.get("anti_patterns"):
        lines.append("- Critical Anti-Patterns to AVOID:")
        for a in plan["anti_patterns"]:
            lines.append(f"  * {a}")
    return "\n".join(lines)


def build_scaffold_prompt(
    name: str,
    archetype: str,
    *,
    brief: str = "",
    skill_lessons: str = "",
    previous_yaml: str = "",
    repair_error: str = "",
    skeleton_plan: dict[str, Any] | None = None,
    compact: bool = False,
) -> str:
    """Build the LLM prompt for initial Blueprint YAML authoring or targeted self-repair.

    When ``compact=True`` (used for local CPU GGUF models), trims secondary context so prompt
    prefill stays fast and well inside local context budgets without dropping core geometry rules.
    """
    parts = [
        f"Create a production-grade `agentrig-kit` YAML Blueprint for: **{name}**",
    ]
    if brief.strip():
        parts.append(f"Design brief: {brief.strip()[:600] if compact else brief.strip()}")
    plan_txt = format_skeleton_plan(skeleton_plan)
    parts += [
        "",
        _archetype_guidance(name, archetype, brief),
    ]
    if plan_txt:
        parts += ["", plan_txt[:1400] if compact else plan_txt]
    parts += [
        "",
        "Compact `agentrig-kit` Blueprint schema:",
        rewrite.kit_schema_context(),
    ]
    craft = rewrite.skill_craft_context(rig_family=archetype, compact=compact)
    if craft:
        parts += ["", "Distilled AgentRig SKILL.md mastery rules:", craft]
    if skill_lessons.strip():
        parts += ["", "Additional field lessons:", skill_lessons.strip()[: (450 if compact else 1200)]]
    if previous_yaml.strip() and repair_error.strip():
        parts += [
            "",
            "Previous blueprint draft failed verification with this exact error — fix it cleanly while keeping all silhouette richness:",
            repair_error.strip()[: (1000 if compact else 2400)],
            "",
            "Previous blueprint YAML:",
            previous_yaml.strip()[: (1800 if compact else 6000)],
        ]
    parts += [
        "",
        "Output ONLY the complete valid raw JSON blueprint object starting with `{` and ending with `}` (no markdown fences, no prose).",
    ]
    return "\n".join(parts)


def find_kit_binary(repo_root: Path = ROOT) -> Path | None:
    """Locate compiled `agentrig-kit` binary if present."""
    for cand in (
        os.environ.get("AGENTRIG_KIT_BIN", ""),
        str(repo_root / "kit" / "target" / "release" / "agentrig-kit"),
        str(repo_root / "kit" / "target" / "debug" / "agentrig-kit"),
        shutil.which("agentrig-kit") or "",
    ):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _format_gate_failure(gate_data: dict[str, Any] | None, stdout: str, stderr: str, returncode: int) -> str:
    """Format a concise failure reason prioritizing structured `verdict.json` problems."""
    if isinstance(gate_data, dict):
        problems = gate_data.get("problems")
        if isinstance(problems, list) and problems:
            joined = " | ".join(str(p).strip() for p in problems if str(p).strip())
            if joined:
                return joined[:700]
        if gate_data.get("reason"):
            return str(gate_data["reason"])[:700]
    raw = (stderr or stdout or f"exit {returncode}").strip()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return " | ".join(lines[-8:])[:700]


def _run_pipeline_gate_once(recipe_dir: Path, repo_root: Path) -> tuple[bool, str, dict[str, Any] | None]:
    """Run `verify/run_pipeline.py --no-judge --no-renders` on `recipe_dir`."""
    with tempfile.TemporaryDirectory(prefix="agentrig_scaffold_gate_") as tmp:
        tdir = Path(tmp)
        rep_path = tdir / "verdict.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(repo_root / "verify" / "run_pipeline.py"),
                "--manifest", str(recipe_dir / "manifest.yml"),
                "--outdir", str(tdir / "out"),
                "--report", str(rep_path),
                "--no-judge",
                "--no-renders",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        gate_data: dict[str, Any] | None = None
        if rep_path.exists():
            try:
                gate_data = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                gate_data = None
        if proc.returncode != 0:
            msg = _format_gate_failure(gate_data, proc.stdout or "", proc.stderr or "", proc.returncode)
            return False, msg, gate_data
        return True, "ok", gate_data


def verify_scaffold_dir(
    recipe_dir: Path,
    *,
    repo_root: Path = ROOT,
    verify_gate: bool = True,
    allow_major_warnings: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify a scaffolded recipe directory using `agentrig-kit sculpt` (or `neural_full_glb`) + `critic` (+ full pipeline gate if available)."""
    manifest = yaml.safe_load((recipe_dir / "manifest.yml").read_text(encoding="utf-8")) or {}
    bp_path = recipe_dir / str(manifest.get("mesh_blueprint") or "blueprint.yml")
    mesh_out = recipe_dir / str(manifest.get("mesh_out") or "build/mesh.glb")
    mesh_out.parent.mkdir(parents=True, exist_ok=True)
    details: dict[str, Any] = {}

    raw_full = manifest.get("neural_full_glb")
    full_p = (recipe_dir / str(raw_full)) if raw_full else None
    used_neural_full = bool(
        raw_full and full_p is not None and full_p.is_file() and full_p.stat().st_size > 0
    )

    if used_neural_full and full_p is not None:
        details["neural_full_glb"] = str(raw_full)
        if full_p.resolve() != mesh_out.resolve():
            shutil.copy2(full_p, mesh_out)
    elif bp_path.is_file():
        try:
            bp_doc = yaml.safe_load(bp_path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            bp_doc = {}
        audit_findings = audit_blueprint_structure(bp_doc)
        if audit_findings:
            details["blueprint_audit"] = audit_findings
            if not allow_major_warnings:
                msg = "; ".join(f"{f['issue']} Fix: {f['fix_hint']}" for f in audit_findings[:3])
                return False, f"blueprint structural audit failed: {msg}", details

    kit_bin = find_kit_binary(repo_root)
    if kit_bin is not None:
        if not used_neural_full:
            sculpt = subprocess.run(
                [str(kit_bin), "sculpt", "--in", str(bp_path), "--out", str(mesh_out), "--json"],
                capture_output=True, text=True,
            )
            if sculpt.returncode != 0:
                err = (sculpt.stderr or sculpt.stdout or f"agentrig-kit sculpt exit {sculpt.returncode}").strip()
                return False, f"agentrig-kit sculpt failed: {err[:400]}", details
            try:
                details["sculpt"] = json.loads(sculpt.stdout)
            except Exception:  # noqa: BLE001
                details["sculpt_raw"] = sculpt.stdout.strip()[:300]

        def _run_critic() -> dict[str, Any] | None:
            cr = subprocess.run(
                [str(kit_bin), "critic", "--in", str(mesh_out), "--json"],
                capture_output=True, text=True,
            )
            if cr.returncode == 0 and cr.stdout.strip():
                try:
                    return json.loads(cr.stdout)
                except Exception:  # noqa: BLE001
                    return None
            return None

        front_sculpt_p = recipe_dir / "assets" / "front_sculpt.glb"
        if not used_neural_full and front_sculpt_p.is_file() and mesh_out.is_file():
            try:
                import hybrid_front

                details["hybrid_front"] = hybrid_front.compose_hybrid_glb(mesh_out, front_sculpt_p, mesh_out)
            except Exception as _hf_exc:  # noqa: BLE001
                details["hybrid_front_note"] = f"skipped: {type(_hf_exc).__name__}: {_hf_exc}"[:160]

        cdata = _run_critic()
        # If exact vertex-level GLB min_z differs from ground_z (e.g. due to subdiv/smooth shrinkage or
        # complex loft rotations), deterministically re-snap `at[2]` in blueprint.yml and re-sculpt once.
        if not used_neural_full and isinstance(cdata, dict) and bp_path.is_file():
            bmin = cdata.get("bounds_zup_min")
            target_gz = _as_float(cdata.get("ground_z"), 0.0)
            if isinstance(bmin, list) and len(bmin) >= 3:
                actual_min_z = _as_float(bmin[2], target_gz)
                dz_err = target_gz - actual_min_z
                if math.isfinite(dz_err) and abs(dz_err) > 0.015:
                    try:
                        bp_fix = yaml.safe_load(bp_path.read_text(encoding="utf-8")) or {}
                        parts_fix = bp_fix.get("parts") if isinstance(bp_fix, dict) else None
                        if isinstance(parts_fix, list) and parts_fix:
                            sc_g = max(0.05, _as_float((bp_fix.get("asset") or {}).get("scale"), 1.0))
                            shift_z = dz_err / sc_g
                            for p_fix in parts_fix:
                                if isinstance(p_fix, dict) and isinstance(p_fix.get("at"), list) and len(p_fix["at"]) >= 3:
                                    p_fix["at"][2] = round(_as_float(p_fix["at"][2], 0.0) + shift_z, 5)
                            bp_path.write_text(
                                yaml.safe_dump(bp_fix, sort_keys=False, allow_unicode=True),
                                encoding="utf-8",
                            )
                            resculpt = subprocess.run(
                                [str(kit_bin), "sculpt", "--in", str(bp_path), "--out", str(mesh_out), "--json"],
                                capture_output=True, text=True,
                            )
                            if resculpt.returncode == 0:
                                if front_sculpt_p.is_file() and mesh_out.is_file():
                                    try:
                                        import hybrid_front

                                        details["hybrid_front"] = hybrid_front.compose_hybrid_glb(mesh_out, front_sculpt_p, mesh_out)
                                    except Exception:  # noqa: BLE001
                                        pass
                                details["auto_regrounded_dz"] = round(dz_err, 4)
                                cdata2 = _run_critic()
                                if isinstance(cdata2, dict):
                                    cdata = cdata2
                    except Exception:  # noqa: BLE001
                        pass

        if isinstance(cdata, dict):
            details["critic"] = cdata
            # Early attempts reject critical+major (for self-repair); final attempt accepts valid GLB with 0 critical errors for improve-loop refinement
            sev_set = ("critical",) if allow_major_warnings else ("critical", "major")
            blocking = [
                f for f in (cdata.get("findings") or [])
                if isinstance(f, dict) and str(f.get("severity") or "").lower() in sev_set
            ]
            if blocking:
                msg = "; ".join(str(f.get("issue") or f.get("code")) for f in blocking[:4])
                return False, f"agentrig-kit critic found geometry error(s): {msg}", details

    if verify_gate:
        ok_gate, gate_msg, gate_data = _run_pipeline_gate_once(recipe_dir, repo_root)
        if gate_data is not None:
            details["gate"] = gate_data
        if not ok_gate:
            return False, f"run_pipeline gate failed: {gate_msg}", details
    return True, "ok", details


def write_scaffold_files(
    out_dir: Path,
    *,
    name: str,
    slug: str,
    archetype: str,
    blueprint: dict[str, Any],
    brief: str = "",
    custom_questions: list[dict[str, str]] | None = None,
    design_spec_file: str | None = None,
    stage_comparison_file: str | None = None,
    stage5_gaps: list[str] | None = None,
    tri_budget: int | None = None,
    strict_reference_scope: bool = True,
    reference_explicit: bool | None = None,
) -> dict[str, Path]:
    """Write `blueprint.yml`, `manifest.yml`, and `improve.yml` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bp_path = out_dir / "blueprint.yml"
    bp_path.write_text(
        yaml.safe_dump(blueprint, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    clips = ["idle"]
    sm_name: str | None = None
    hf_rel = "assets/front_sculpt.glb" if (out_dir / "assets" / "front_sculpt.glb").is_file() else None
    nf_rel = "assets/neural_full.glb" if (out_dir / "assets" / "neural_full.glb").is_file() else None
    ref_rel = "ref_front.png" if (out_dir / "ref_front.png").is_file() else None
    eff_budget = tri_budget
    if eff_budget is None and any(
        isinstance(p, dict) and (_as_float(p.get("subdiv_levels"), 0) >= 1 or _as_float(p.get("segments"), 0) >= 24)
        for p in (blueprint.get("parts") or [])
    ):
        eff_budget = 8000
    if nf_rel:
        eff_budget = max(int(eff_budget or 16000), 16000)
    manifest = synthesize_manifest(
        name, slug, archetype, clips, sm_name,
        brief=brief,
        custom_questions=custom_questions,
        design_spec_file=design_spec_file,
        stage_comparison_file=stage_comparison_file,
        stage5_gaps=stage5_gaps,
        hybrid_front_glb=hf_rel,
        neural_full_glb=nf_rel,
        reference_image_file=ref_rel,
        strict_reference_scope=strict_reference_scope,
        reference_explicit=(reference_explicit if ref_rel else None),
        tri_budget=eff_budget,
    )
    man_path = out_dir / "manifest.yml"
    man_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    imp_path = out_dir / "improve.yml"
    imp_path.write_text("version: 1\naxes: []\n", encoding="utf-8")

    return {
        "blueprint": bp_path,
        "manifest": man_path,
        "improve": imp_path,
    }




# ---------------------------------------------------------------------------
# 5-Stage Studio Asset Creation Engine
# Stage 1: Visual Understanding & Saved Design Spec (design_spec.yml + SKILL distillation)
# Stage 2: Bare Skeleton Build & Full End-to-End Review (audit + critic + render + vision)
# Stage 3: Mesh Covering Pass Locked to Approved Skeleton Anchors
# Stage 4: Dedicated Skin, Tone & PBR Material Polish Pass (with Geometry Preservation Guard)
# Stage 5: Final Comparison vs. Stage-1 Saved Points + Targeted Auto-Repair + Improve Handoff
# ---------------------------------------------------------------------------

SKELETON_SYSTEM = """You are a Senior 3D Structural Blocking Artist executing Stage 2 (Bare Skeleton Structure) for AgentRig.
NEVER emit <think> tags or chain-of-thought prose. Build ONLY a clean structural blockout in strict raw JSON (`agentrig-kit` Blueprint schema, no markdown fences, no prose).
Hard rules:
1. Treat the Stage-1 structural landmarks and the archetype constraints in the user prompt as the specification. Represent every mandatory landmark with a distinct, correctly named structural part or a clearly justified shared assembly. Do not omit required structure, invent unrelated parts, or impose a fixed part-count quota.
2. Keep this pass structural: use simple neutral materials and primary volumes, supports, joints, frames, and major silhouette masses. Do not add small decorative props, surface trim, skin textures, or final PBR look-dev; those belong to later stages unless a feature is itself a defining structural landmark.
3. Respect the subject's actual construction: do not assume every asset has a pelvis, spine, head, arms, legs, wheels, chassis, or any other category-specific component. Follow the supplied archetype guidance and Stage-1 plan; never mix incompatible anatomy or construction systems.
4. Coordinate and contact discipline: use the declared Z-up, meter, +X-forward coordinate system; ground the intended support/contact points at Z=0.0; keep dependent components physically connected with meaningful overlap; keep mirrored pairs symmetric and use `mirror_y: true` only on the authored +Y member where the blueprint schema expects mirroring.
5. Primitive orientation and local coordinates: preserve the planned direction of each part; keep vertical supports upright; remember `capsule` is centered at `at` (`[-len/2..+len/2]`) along `axis` (keep `axis: "z"` whenever using `rot`, or keep `rot: [0,0,0]` when using `axis: "x"|"y"`, and place limb `at` at segment midpoint rather than shoulder/hip top); for `loft`, keep `stations[].z` local to the part and start at 0.0 unless the primitive schema explicitly defines otherwise. Do not apply world-space offsets twice.
6. Build the simplest complete skeleton that can prove the asset's major proportions, stance, support, connectivity, and front/rear or top/bottom relationships before adding secondary detail."""

MESH_COVER_SYSTEM = """You are a Lead 3D Character & Prop Sculptor executing Stage 3 (Mesh Covering Pass) for AgentRig.
You are given the APPROVED Stage-2 skeleton blueprint and its exact world anchors. Wrap rich, cohesive sculpted anatomical/armored mesh volumes directly around that approved skeleton.
NEVER emit <think> tags or chain-of-thought prose. Output ONLY a complete valid raw JSON blueprint object (no markdown fences, no prose).
Hard rules:
1. LOCK TO THE APPROVED SKELETON: Keep the exact stance height, grounded paws/feet at Z=0.0, clear underbelly height, upright stacked limbs (`rot: [0,0,0]` or +/-15 deg — NEVER `rot: [0, 90, 0]` or `[0, 180, 0]` on vertical legs!), and directional Euler axes proven in Stage 2.
2. LOFT LOCAL-ZERO LAW (CRITICAL): Every `loft` part's `stations[].z` MUST be LOCAL coordinates starting at `z = 0.0` up to segment length `L`! Remember `world = at + rot * [ox, oy, z]`. NEVER put world X/Z offsets in BOTH `at` AND `stations[].z` (double-offsetting launches `chest_fluff`, `muzzle`, or limbs into mid-air!).
3. Cover every skeleton segment with contoured multi-station `loft` muscles/torso/limbs, sculpted head/muzzle/ears, thin `extrude_poly` membranes/fins/blades/cloaks (NEVER `lathe` for flat parts, NEVER `woven_cloth` on creature wings), and secondary armor/gear/props (16-32 distinct named parts with smooth `subdiv_levels: 1-2, smooth_passes: 2` (omit `crease_deg` on curved organic/automotive surfaces)). Keep all midline parts strictly at `at[1] = 0.0`, keep paws compact and resting on Z=0.0 (never mid-shin bricks!), NEVER place `chest_fluff`/accessories forward of the face, and NEVER add forward `axis: x` stick whiskers.
4. Every child part MUST set `attach_to: <parent>` and physically overlap its parent by 5-10% (`gap <= 0.004m`) so zero floating parts exist, with `mirror_y: true` ONLY on left (`+Y`) paired parts."""

SKIN_TONE_SYSTEM = """You are a Lead 3D Look-Dev & Surface Artist executing Stage 4 (Skin, Tone & PBR Material Polish) for AgentRig.
You are given the verified Stage-3 sculpted mesh blueprint and the Stage-1 Skin & Tone palette plan.
NEVER emit <think> tags or chain-of-thought prose. Output ONLY the complete updated raw JSON blueprint object (no markdown fences, no prose) focused exclusively on elevating skin tone, material contrast, surface finish, and smooth/subdiv polish.
Hard rules:
1. PRESERVE GEOMETRY: Keep EVERY part name, primitive type, coordinates (`at`), rotations (`rot`), and proportions intact — do NOT drop parts or shift limbs!
2. Upgrade `materials` to 4-6 distinct, richly contrasting PBR materials matching the Stage-1 skin & tone plan (accurate RGB `tint`, realistic `roughness`/`metallic`/`wear` separation between organic skin/fur/scales, matte leather/cloth, burnished metal, bone/tusks, and subtle emissive/glossy eye focal accents).
3. Assign the right `material` to each part and tune `subdiv_levels` (1-2) / `smooth_passes` (1-3) on organic skin/muscle parts (omit low `crease_deg` on organic/automotive surfaces so surfaces render glassy smooth rather than faceted)."""

SURGICAL_REPAIR_SYSTEM = """You are a Surgical 3D Blueprint Repair Engineer for AgentRig.
You are given a nearly valid `agentrig-kit` JSON blueprint AND the exact geometric audit / critic / vision errors detected on it.
Hard rules:
1. PRESERVE ALL ALREADY-VALID PARTS: Do NOT rewrite the asset from scratch, do NOT delete core body parts, and do NOT disturb parts that were not flagged.
2. APPLY EVERY EXACT FIX REQUESTED: Apply the exact coordinate translations (`at: [x,y,z]`), Euler rotations (`rot: [rx,ry,rz]`), and overlap adjustments (`>= 0.02m` solid contact) specified in the error diagnostics.
   - For floating/disconnected parts: translate `at` along the given delta vector so the part solidly overlaps its parent body part by >= 0.02m (or remove tiny non-essential floating accessories in Stage 2).
   - For backwards tails/limbs: flip `rot` to the exact requested Euler angle (e.g. `[0, -90, 0]` for backward `-X` tail) and anchor at the rear pelvis/socket.
   - For zero-area triangles on `extrude_poly`/`loft`: ensure polygon vertices are non-collinear and `loft` stations have strictly distinct positive `r` and strictly increasing `z`.
   - For `LOFT_STATION_DOUBLE_OFFSET` / `INVERTED_VERTICAL_LIMB_LOFT`: keep `loft` `stations[].z` LOCAL starting at `0.0` (never world coords when `at` is non-zero), and keep vertical legs upright `rot: [0, 0, 0]` (never `[0, 90, 0]` or `[0, 180, 0]`).
   - For `WOVEN_CLOTH_WING_MEMBRANE`: switch creature/dragon/bat wing membranes off `woven_cloth` onto `stitched_leather` or `scales_chitin`.
   - Require `attach_to: <parent>` + `gap <= 0.004m` on child parts while keeping curved surfaces smooth (`subdiv_levels`/`smooth_passes`, no low `crease_deg` facets).
   - NEVER duplicate `_L`/`_R` suffixes on mirrored parts (`mirror_y: true` automatically mirrors `<name>` into `<name>_L` and `<name>_R` in critic output — always edit the original blueprint part `<name>` directly!).
3. NEVER emit <think> tags or chain-of-thought prose. Output ONLY one complete, valid raw JSON blueprint object (no markdown fences, no prose)."""


def _format_critic_floating_hints(critic_rep: dict[str, Any] | None) -> str:
    """Compute exact millimeter translation hints from `agentrig-kit critic` mesh bounds for floating parts."""
    if not isinstance(critic_rep, dict):
        return ""
    findings = critic_rep.get("findings") or []
    parts_meta = {
        str(pm.get("name") or ""): pm
        for pm in (critic_rep.get("parts") or [])
        if isinstance(pm, dict) and pm.get("name")
    }
    hints: list[str] = []
    for f in findings:
        if not isinstance(f, dict):
            continue
        msg = str(f.get("issue") or f.get("message") or "")
        m = re.search(r"Floating/disconnected part '([^']+)' is ([0-9.]+)m away from nearest body part '([^']+)'", msg)
        if not m:
            continue
        pname, _gap, oname = m.group(1), m.group(2), m.group(3)
        pm = parts_meta.get(pname)
        om = parts_meta.get(oname)
        if not pm or not om:
            continue
        plo, phi = pm.get("min_zup"), pm.get("max_zup")
        olo, ohi = om.get("min_zup"), om.get("max_zup")
        if not (isinstance(plo, list) and isinstance(phi, list) and isinstance(olo, list) and isinstance(ohi, list)):
            continue
        vec = [0.0, 0.0, 0.0]
        for ax in range(3):
            if float(phi[ax]) < float(olo[ax]):
                vec[ax] = float(olo[ax]) - float(phi[ax])
            elif float(plo[ax]) > float(ohi[ax]):
                vec[ax] = float(ohi[ax]) - float(plo[ax])
        d = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
        if d > 1e-4:
            scale = (d + 0.025) / d
            dx, dy, dz = vec[0] * scale, vec[1] * scale, vec[2] * scale
            if pname.endswith("_R"):
                dy = -dy
            base_nm = re.sub(r"_(?:L|R)$", "", pname)
            if pname.endswith("_R") and any(f"'{base_nm}'" in h for h in hints):
                continue
            hints.append(
                f"Edit blueprint part '{base_nm}' (do NOT rename it): translate `at` by delta [{dx:+.3f}, {dy:+.3f}, {dz:+.3f}]m "
                f"so it connects solidly into '{oname}' with 0.025m overlap."
            )
    return " | ".join(hints[:5])


def _surgical_llm_repair_blueprint(
    current_bp: dict[str, Any],
    error_message: str,
    *,
    name: str,
    archetype: str,
    repair_models: list[Any],
    formatter_models: list[Any],
    stage_label: str,
    critic_rep: dict[str, Any] | None = None,
    audit_findings: list[dict[str, str]] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Use a fast, capable cloud LLM to make a surgical JSON coordinate/rotation repair on an
    already-parsed blueprint instead of discarding all parts and starting over.
    """
    if not repair_models:
        return None, "no repair models available"
    extra_hints = _format_critic_floating_hints(critic_rep)
    bp_json = json.dumps(current_bp, indent=2)
    if len(bp_json) > 18000:
        bp_json = json.dumps(current_bp, separators=(",", ":"))
    user_prompt = (
        f"Stage: {stage_label} for **{name}** (archetype: {archetype})\n"
        f"Exact errors to fix:\n{error_message}\n"
    )
    if audit_findings:
        # The deterministic auditor already computed the exact numeric fix for each
        # finding. Hand the model that checklist instead of a prose blob so it applies
        # the requested deltas verbatim instead of re-guessing them.
        from surgical_repair import format_findings_for_llm
        checklist = format_findings_for_llm(audit_findings)
        if checklist:
            user_prompt += (
                "\nDeterministic structural audit findings - apply EVERY one of these exact fixes:\n"
                f"{checklist}\n"
            )
    if extra_hints:
        user_prompt += f"\nExact mesh-level translation deltas:\n{extra_hints}\n"
    user_prompt += (
        "\nCurrent blueprint JSON (preserve all valid parts, apply ONLY the exact fixes above):\n"
        f"{bp_json}\n\n"
        "Return ONLY the repaired complete raw JSON blueprint object."
    )
    # Prefer healthy smart cloud models first for surgical coordinate fixes, falling back across healthy candidates
    healthy_fn = getattr(providers, "is_model_healthy", lambda _m: True)
    ordered = [
        m for m in repair_models
        if healthy_fn(m) and getattr(m, "provider", None) and providers.judge_vision.is_remote_endpoint(m.provider.base_url)
    ] or [m for m in repair_models if healthy_fn(m)] or list(repair_models)
    last_mname = "model"
    last_err = "all surgical repair models failed"
    for rep_model in ordered[:3]:
        if not healthy_fn(rep_model) and len(ordered) > 1:
            continue
        mname = str(getattr(rep_model, "model", None) or getattr(rep_model, "id", "model"))
        is_local = bool(getattr(rep_model, "provider", None) and not providers.judge_vision.is_remote_endpoint(rep_model.provider.base_url))
        print(f"[scaffold:{slugify_asset(name)}] {stage_label} surgical LLM repair via {mname}...")
        repaired_bp, rstatus, _ = _invoke_blueprint_with_rescue(
            rep_model,
            SURGICAL_REPAIR_SYSTEM,
            user_prompt,
            name=name,
            archetype=archetype,
            formatter_models=formatter_models,
            context_label=f"{stage_label}_surgical_repair:{slugify_asset(name)}",
            is_local_cpu=is_local,
        )
        if repaired_bp is not None:
            return repaired_bp, f"repaired via {mname}"
        last_mname, last_err = mname, rstatus
        print(f"[scaffold:{slugify_asset(name)}] {stage_label} surgical LLM repair via {mname} failed ({rstatus}); trying next healthy fallback...")
    return None, f"surgical repair via {last_mname} failed: {last_err}"



def build_design_spec(
    name: str,
    slug: str,
    archetype: str,
    skeleton_plan: dict[str, Any] | None,
    *,
    brief: str = "",
    has_reference: bool = False,
    explicit_reference: bool = False,
    reference_visual_reading: str = "",
) -> dict[str, Any]:
    """Assemble the canonical per-recipe `design_spec.yml` document from Stage-1 understanding."""
    plan = skeleton_plan if isinstance(skeleton_plan, dict) else {}
    _ref_active = bool(
        has_reference
        or reference_visual_reading.strip()
        or str((plan.get("visual_understanding") or {}).get("reference_visual_reading") or "").strip()
    )
    raw_saved_points = [dict(sp) for sp in (plan.get("saved_points") or plan.get("judge_questions") or []) if isinstance(sp, dict)]
    saved_points = _sanitize_saved_points(raw_saved_points, name=name, archetype=archetype, brief=brief) if raw_saved_points else []
    if _ref_active and saved_points and reference_visual_reading.strip():
        _body_parts_scope_re = re.compile(
            r"\b(?:torso|pelvis|waist|hips?|thighs?|shins?|legs?|arms?|hands?|feet|paws?|hooves|tail|wings?|belly|turrets?)\b",
            re.I,
        )
        _scope_src = f"{name} {_strip_injected_brief_annotations(brief)} {reference_visual_reading} {str((plan.get('visual_understanding') or {}).get('reference_visual_reading') or '')}".lower()
        saved_points = [
            sp for sp in saved_points
            if not any(tok not in _scope_src for tok in _body_parts_scope_re.findall(str(sp.get("q") or "").lower()))
        ]
    if not saved_points:
        man_fb = synthesize_manifest(
            name, slug, archetype, ["idle"], None,
            brief=brief,
            reference_image_file=("ref_front.png" if _ref_active else None),
            strict_reference_scope=bool(explicit_reference or reference_visual_reading.strip()),
            reference_explicit=(bool(explicit_reference) if _ref_active else None),
        )
        for idx, mq in enumerate((man_fb.get("judge_questions") or [])[:5]):
            qid = str(mq.get("id") or f"cp_{idx + 1}")
            qlow = str(mq.get("q") or "").lower()
            if (
                qid in ("sculpted_silhouette", "architectural_details", "sculpted_materials", "surface_details")
                or any(tok in qlow for tok in ("pbr material", "contrasting pbr", "outfit/armor", "surface detail"))
            ):
                cat = "skin_tone" if "material" in qid else "mesh"
            elif qid in ("subject_identity", "not_a_mechanical_part", "coherent_body"):
                cat = "silhouette" if qid == "subject_identity" else "mesh"
            elif qid == "humanoid_posture" and re.search(r"\b(on a |riding|seated|mounted|flying|broom|horse|bike|chair)\b", brief or "", re.I):
                # Do not demand standing on two feet when the brief explicitly calls for a seated/mounted pose.
                continue
            else:
                cat = "skeleton"
            saved_points.append({
                "id": qid,
                "category": cat,
                "view": str(mq.get("view") or "three_quarter"),
                "q": str(mq.get("q") or ""),
                "want": str(mq.get("want") or "yes"),
            })
    # Ensure Stage 2 always has a genuine bare-skeleton structural checkpoint (never PBR/outfit criteria).
    _mesh_only_re = re.compile(r"(?:pbr material|contrasting pbr|outfit/armor|contrasting surface|surface material)", re.I)
    for sp in saved_points:
        if sp.get("category") == "skeleton" and _mesh_only_re.search(str(sp.get("q") or "")):
            sp["category"] = "mesh"
    if not _ref_active and not any(sp.get("category") == "skeleton" for sp in saved_points):
        _clean_subj_b = _clean_judge_question_text(_strip_injected_brief_annotations(brief))
        subj_desc = f"{name} ({_clean_subj_b[:90]})" if _clean_subj_b else name
        _is_bh = _is_bust_head_subject(name, brief)
        saved_points.insert(0, {
            "id": "skeleton_structure",
            "category": "skeleton",
            "view": "three_quarter",
            "q": (
                f"Does this bare neutral 3D structural blockout show cohesive primary forms, silhouette, "
                f"and grounded support matching {subj_desc} (ignoring surface textures)?"
                if _is_bh
                else f"Does this bare neutral 3D structural blockout show connected primary masses, head/top structure, "
                f"limbs, and overall pose/support layout matching {subj_desc} (ignoring surface textures and outfit detail)?"
            ),
            "want": "yes",
        })
    return {
        "version": 1,
        "subject": {
            "name": name,
            "slug": slug,
            "archetype": archetype,
            "brief": brief.strip(),
            "space": "Z-up meters, +X forward, +Y left, -Y right, Z=0.0 ground",
        },
        "visual_understanding": {
            "summary": str(plan.get("skeleton_summary") or f"Recognizable 3D {name} ({archetype}) with grounded posture and layered silhouette."),
            **(plan.get("visual_understanding") if isinstance(plan.get("visual_understanding"), dict) else {}),
        },
        "bounds_target": dict(plan.get("bounds_m") or {}),
        "skeleton_landmarks": list(plan.get("structural_parts") or []),
        "skin_and_tone": dict(plan.get("skin_and_tone") or {}),
        "look_dev_style": rig_styles.select_look_dev_style(name, archetype, brief),
        "anti_patterns": list(plan.get("anti_patterns") or []),
        "saved_points": saved_points,
    }


def _apply_3d_prior_to_design_spec(
    design_spec: dict[str, Any],
    *,
    prior: dict[str, Any] | None = None,
    prior_match: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Populate empty Stage-1 bounds_target / skeleton_landmarks / skin_and_tone from learned or extracted 3D priors."""
    src_prior = prior if isinstance(prior, dict) and prior.get("bounds_m") else (
        (prior_match or {}).get("primary") if isinstance(prior_match, dict) else None
    )
    if not isinstance(src_prior, dict):
        return design_spec
    if not (design_spec.get("bounds_target") or {}):
        adapted_b = (prior_match or {}).get("adapted_bounds") if isinstance(prior_match, dict) else None
        b = adapted_b or src_prior.get("bounds_m") or {}
        if b:
            design_spec["bounds_target"] = dict(b)
    if not (design_spec.get("skeleton_landmarks") or []):
        lms = src_prior.get("structural_parts") or []
        if lms:
            design_spec["skeleton_landmarks"] = [dict(x) for x in lms[:12] if isinstance(x, dict)]
    if not (design_spec.get("skin_and_tone") or {}):
        pal = ((prior_match or {}).get("adapted_palette") if isinstance(prior_match, dict) else None) or src_prior.get("palette") or {}
        sw = pal.get("hex_swatches") or []
        if sw:
            design_spec["skin_and_tone"] = {
                "primary_skin": f"Learned surface {sw[0]} (roughness~{pal.get('roughness', 0.72)})",
                "secondary_surfaces": f"Contrast band {sw[1] if len(sw) > 1 else sw[0]}",
                "accents": f"Focal accent {sw[2] if len(sw) > 2 else sw[-1]}",
                "contrast_notes": f"Maintain extracted PBR contrast ({sw[0]} vs {sw[-1]}, roughness~{pal.get('roughness', 0.72)}).",
            }
    return design_spec


def save_design_spec(out_dir: Path, design_spec: dict[str, Any]) -> Path:
    """Persist Stage-1 visual understanding & saved checkpoints to `design_spec.yml`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "design_spec.yml"
    p.write_text(yaml.safe_dump(design_spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p


class ScaffoldQualityError(RuntimeError):
    """Raised when an asset fails the overall quality threshold (< 50/100) even after retry."""
    def __init__(self, message: str, *, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.report = report or {}


def render_glb_turnaround(
    glb_path: Path,
    render_dir: Path,
    *,
    archetype: str = "prop_creature",
    repo_root: Path = ROOT,
) -> list[Path]:
    """Render parallel Three.js PBR + Blender Workbench views and 1024x1024 composite sheet."""
    if not glb_path.is_file():
        return []
    web_nm = repo_root / "verify" / "web" / "node_modules"
    if not web_nm.exists():
        cand_nm = Path(os.environ.get("AGENTRIG_WEB_MODULES") or "/opt/verify-web/node_modules")
        if cand_nm.is_dir():
            try:
                web_nm.symlink_to(cand_nm)
            except OSError:
                pass
    render_dir.mkdir(parents=True, exist_ok=True)
    for stale_dir in ("shots", "workbench"):
        sd = render_dir / stale_dir
        if sd.is_symlink():
            sd.unlink()
        elif sd.is_dir():
            shutil.rmtree(sd, ignore_errors=True)
    for stale_name in ("composite_inspection.png", "beauty.contact.png", "castle.contact.png", "index.json"):
        stale_file = render_dir / stale_name
        if stale_file.is_file():
            stale_file.unlink()
    mode = "castle" if archetype == "architecture" else "character"
    try:
        import workbench_render
        hres = workbench_render.render_hybrid_parallel(glb_path, render_dir, mode=mode, repo_root=repo_root, timeout=180)
        out = [Path(p) for p in (hres.get("images") or []) if Path(p).is_file()]
        if out:
            return out
    except Exception as e:  # noqa: BLE001
        print(f"[scaffold:render] hybrid render error for {glb_path.name}: {e}")
    return []


def _pick_single_judge_image(imgs: list[Path]) -> Path | None:
    """Pick a clean single-angle render for VLM canary probing instead of a multi-view contact sheet."""
    existing = [p for p in imgs if isinstance(p, Path) and p.is_file()]
    if not existing:
        return None
    by_name = {p.name.lower(): p for p in existing}
    for preferred in ("three_quarter.png", "side_profile.png", "front.png", "three_quarter_back.png", "back.png"):
        if preferred in by_name:
            return by_name[preferred]
    for p in existing:
        if not p.stem.lower().endswith("contact"):
            return p
    return existing[0]


def _format_judge_probes(probes: list[dict[str, Any]]) -> str:
    """Format a compact 1-line summary of vision-judge canary probe outcomes."""
    parts: list[str] = []
    for rec in probes or []:
        if not isinstance(rec, dict):
            continue
        pid = str(rec.get("id") or "judge")
        if rec.get("ok"):
            parts.append(f"{pid}=ok({rec.get('model') or '?'})")
        elif rec.get("skipped"):
            parts.append(f"{pid}=skip({str(rec.get('error') or 'skipped')[:28]})")
        elif rec.get("error"):
            parts.append(f"{pid}=err({str(rec.get('error'))[:35]})")
        else:
            parts.append(f"{pid}=canary_mismatch(got={str(rec.get('got') or '')[:20]!r})")
    return "; ".join(parts)[:520]


def pick_scaffold_vision_judge(
    name: str,
    archetype: str,
    sample_image: Path | None,
    *,
    providers_path: Path | None = None,
    timeout: int = 45,
    exclude_models: set[str] | None = None,
) -> Any | None:
    """Resolve the best available vision judge (cloud NIM VL -> auto_nvidia -> local Qwen3-VL-8B)."""
    if sample_image is None or not sample_image.is_file():
        return None
    slug = slugify_asset(name)
    is_plate_like = any(tok in name.lower() for tok in ("plate", "bracket", "flange", "panel"))
    canary_manifest = {
        "id": f"{slug}/v1",
        "kind": name,
        "judge_canary": (
            {"q": "Does this render show a 3D model on a studio background?", "want": "yes"}
            if is_plate_like
            else {"q": "Is this a flat rectangular mechanical plate with circular holes?", "want": "no"}
        ),
        "judge_questions": [],
    }
    try:
        choose_kwargs: dict[str, Any] = {"timeout": timeout, "providers_path": providers_path}
        if exclude_models:
            choose_kwargs["exclude_models"] = exclude_models
        prov_obj, probes = providers.choose_judge(canary_manifest, sample_image, **choose_kwargs)
        summary = _format_judge_probes(probes)
        if prov_obj is not None:
            print(f"[scaffold:{slug}] vision judge selected: {prov_obj.id} ({prov_obj.model})" + (f" [{summary}]" if summary else ""))
        elif summary:
            print(f"[scaffold:{slug}] vision judge unavailable ({summary})")
        return prov_obj
    except Exception as exc:  # noqa: BLE001
        print(f"[scaffold:{slug}] vision judge probe error ({type(exc).__name__}: {str(exc)[:140]})")
        return None


def _run_judge_with_failover(
    manifest: dict[str, Any],
    imgs: list[Path],
    *,
    name: str,
    archetype: str,
    judge_provider: Any | None,
    providers_path: Path | None,
    sample_image: Path | None = None,
) -> tuple[dict[str, Any] | None, Any | None, str | None]:
    """Run `judge_with` and fall back once to another live canary-verified judge if needed."""
    active = judge_provider
    if active is None:
        return None, None, None
    last_err: str | None = None
    try:
        jrep = providers.judge_with(active, manifest, imgs)
        if jrep.get("status") != "INCONCLUSIVE":
            return jrep, active, None
        last_err = str(jrep.get("reason") or "INCONCLUSIVE")
    except Exception as exc:  # noqa: BLE001
        last_err = f"{type(exc).__name__}: {str(exc)[:120]}"

    failed_model = str(getattr(active, "model", "") or "")
    fb_judge = pick_scaffold_vision_judge(
        name,
        archetype,
        sample_image or _pick_single_judge_image(imgs),
        providers_path=providers_path,
        exclude_models=({failed_model} if failed_model else None),
    )
    if fb_judge is None:
        return None, None, last_err
    try:
        jrep2 = providers.judge_with(fb_judge, manifest, imgs)
        return jrep2, fb_judge, None
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {str(exc)[:120]}"


def summarize_skeleton_anchors(skel_bp: dict[str, Any]) -> str:
    """Produce a concise world-space anchor table of the approved Stage-2 skeleton for Stage 3."""
    lo, hi = estimate_blueprint_bounds(skel_bp)
    scale_g = max(0.05, _as_float((skel_bp.get("asset") or {}).get("scale"), 1.0))
    lines = [
        f"Approved Stage-2 Skeleton Envelope: X=[{lo[0]:.2f}, {hi[0]:.2f}]m (L={hi[0]-lo[0]:.2f}m), "
        f"Y=[{lo[1]:.2f}, {hi[1]:.2f}]m (W={hi[1]-lo[1]:.2f}m), Z=[{lo[2]:.2f}, {hi[2]:.2f}]m (H={hi[2]-lo[2]:.2f}m).",
        "Locked Skeleton Part Anchors (cover these volumes without drifting joints):",
    ]
    for p in (skel_bp.get("parts") or [])[:20]:
        if not isinstance(p, dict):
            continue
        pboxes = part_world_boxes(p, scale_g)
        blo, bhi = pboxes[0]
        mir = " mirror_y=true" if p.get("mirror_y") else ""
        lines.append(
            f"  * {p.get('name')}: prim={p.get('primitive')}, at={p.get('at')}, rot={p.get('rot')}{mir}, "
            f"box=X[{blo[0]:.2f}..{bhi[0]:.2f}] Y[{blo[1]:.2f}..{bhi[1]:.2f}] Z[{blo[2]:.2f}..{bhi[2]:.2f}]"
        )
    return "\n".join(lines)


def check_skeleton_anchor_lock(skel_bp: dict[str, Any], mesh_bp: dict[str, Any]) -> list[str]:
    """Verify Stage-3 mesh covering stayed anchored to the approved Stage-2 skeleton envelope."""
    issues: list[str] = []
    slo, shi = estimate_blueprint_bounds(skel_bp)
    mlo, mhi = estimate_blueprint_bounds(mesh_bp)
    s_dx, s_dy, s_dz = max(0.1, shi[0] - slo[0]), max(0.1, shi[1] - slo[1]), max(0.1, shi[2] - slo[2])
    m_dx, m_dy, m_dz = max(0.05, mhi[0] - mlo[0]), max(0.05, mhi[1] - mlo[1]), max(0.05, mhi[2] - mlo[2])
    if m_dz < 0.65 * s_dz or m_dz > 1.75 * s_dz:
        issues.append(
            f"Stage-3 height ({m_dz:.2f}m) drifted far from approved Stage-2 skeleton height ({s_dz:.2f}m)."
        )
    if m_dx < 0.55 * s_dx:
        issues.append(f"Stage-3 length ({m_dx:.2f}m) collapsed compared to Stage-2 skeleton ({s_dx:.2f}m).")
    if m_dy < 0.55 * s_dy:
        issues.append(f"Stage-3 width ({m_dy:.2f}m) collapsed compared to Stage-2 skeleton ({s_dy:.2f}m).")
    if len(mesh_bp.get("parts") or []) < max(4, int(0.75 * len(skel_bp.get("parts") or []))):
        issues.append(
            f"Stage-3 dropped too many structural parts ({len(mesh_bp.get('parts') or [])} vs Stage-2 {len(skel_bp.get('parts') or [])})."
        )
    return issues


def enforce_character_readability_and_contrast(
    bp: dict[str, Any],
    *,
    name: str = "",
    archetype: str = "",
    brief: str = "",
) -> dict[str, Any]:
    """Ensure character eye readability, hat-brim clearance over eyes, and skin vs dark-cloth luminance contrast."""
    if not isinstance(bp, dict):
        return bp
    arch = str(archetype or (bp.get("asset") or {}).get("archetype") or "").strip().lower()
    if arch not in ("biped", "quadruped"):
        return bp
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if not parts:
        return bp
    scale_g = _as_float((bp.get("asset") or {}).get("scale"), 1.0) or 1.0
    mats = bp.get("materials") if isinstance(bp.get("materials"), dict) else {}

    # 3a. Minimum readable eye size so eyes remain legible at 1.7m turnaround camera distance
    eye_max_z: float | None = None
    for p in parts:
        nm = str(p.get("name") or "")
        if re.search(r"(?:^|_)(?:eye|eyes|eyeball|pupil|iris)(?:_|$)", nm, re.I):
            if str(p.get("primitive") or "") == "sphere":
                cur_r = _as_float(p.get("r"), 0.015)
                if cur_r < 0.020:
                    p["r"] = 0.021
            pboxes = part_world_boxes(p, scale_g)
            if pboxes:
                ez = max(pb[1][2] for pb in pboxes)
                eye_max_z = ez if eye_max_z is None else max(eye_max_z, ez)
            mname = str(p.get("material") or "")
            if mname and isinstance(mats.get(mname), dict):
                mats[mname]["roughness"] = min(_as_float(mats[mname].get("roughness"), 0.25), 0.22)

    # 3b. Ensure low wide hat_brim / visor clears eye line instead of occluding eyes in front/3-4 views
    if arch == "biped" and eye_max_z is not None:
        head_top_z: float | None = None
        for p in parts:
            nm = str(p.get("name") or "")
            if re.search(r"(?:^|_)head(?:_|$)", nm, re.I):
                pbs = part_world_boxes(p, scale_g)
                if pbs:
                    head_top_z = max(pb[1][2] for pb in pbs)
                    break
        brims = [p for p in parts if re.search(r"(?:hat_?brim|visor|^brim$)", str(p.get("name") or ""), re.I)]
        if brims:
            brim_boxes = [pb for p in brims for pb in part_world_boxes(p, scale_g)]
            if brim_boxes:
                brim_min_z = min(pb[0][2] for pb in brim_boxes)
                if brim_min_z < eye_max_z + 0.016:
                    dz_lift = (eye_max_z + 0.022) - brim_min_z
                    # Cap lift so hat remains welded onto top of head
                    if head_top_z is not None:
                        dz_lift = min(dz_lift, max(0.0, (head_top_z - 0.025) - brim_min_z))
                    if dz_lift > 0.005:
                        for p in parts:
                            nm = str(p.get("name") or "")
                            if re.search(r"(?:hat|brim|crown|visor)", nm, re.I):
                                at_v = list(p.get("at") or [0.0, 0.0, 0.0])
                                if len(at_v) >= 3:
                                    at_v[2] = round(_as_float(at_v[2], 0.0) + dz_lift / scale_g, 5)
                                    p["at"] = at_v

    # 3c. Guarantee skin/face vs cloth/robe luminance contrast (avoid washed-out grey vs pitch-black silhouette)
    def _mat_rgb(mat_obj: dict[str, Any]) -> list[float] | None:
        raw = mat_obj.get("tint") if isinstance(mat_obj.get("tint"), list) else mat_obj.get("color")
        if isinstance(raw, list) and len(raw) >= 3:
            return [max(0.0, min(1.0, _as_float(raw[i], 0.5))) for i in range(3)]
        return None

    def _luma(rgb: list[float]) -> float:
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

    skin_mats: list[tuple[str, dict[str, Any], list[float]]] = []
    cloth_mats: list[tuple[str, dict[str, Any], list[float]]] = []
    for p in parts:
        nm = str(p.get("name") or "").lower()
        mref = str(p.get("material") or "")
        mobj = mats.get(mref)
        if not isinstance(mobj, dict):
            continue
        rgb = _mat_rgb(mobj)
        if rgb is None:
            continue
        if any(k in nm for k in ("head", "face", "nose", "ear", "hand", "neck")) and not any(
            k in nm for k in ("hat", "helmet", "visor", "glove", "headband")
        ):
            if not any(m[0] == mref for m in skin_mats):
                skin_mats.append((mref, mobj, rgb))
        elif any(k in nm for k in ("torso", "bodice", "robe", "cloak", "skirt", "tunic", "cape", "coat", "hat")):
            if not any(m[0] == mref for m in cloth_mats):
                cloth_mats.append((mref, mobj, rgb))

    for _cnm, cm, crgb in cloth_mats:
        if max(crgb) < 0.22:
            # Lift dead-black robes slightly so surface folds and edges stay readable
            scale_up = 0.24 / max(0.06, max(crgb)) if max(crgb) > 0.05 else 1.0
            new_c = [round(min(0.42, max(0.14, c * scale_up)), 4) for c in crgb] if max(crgb) > 0.05 else [0.16, 0.14, 0.24]
            cm["tint"] = new_c
            cm.pop("color", None)
            crgb[:] = new_c

    if skin_mats and cloth_mats:
        c_avg_l = sum(_luma(rgb) for _, _, rgb in cloth_mats) / len(cloth_mats)
        for _snm, sm, srgb in skin_mats:
            s_l = _luma(srgb)
            # If skin is neutral-dark or too close in luminance/hue to cloth, separate cleanly
            c_dist = min(
                math.sqrt(sum((srgb[k] - crgb[k]) ** 2 for k in range(3)))
                for _, _, crgb in cloth_mats
            )
            if abs(s_l - c_avg_l) < 0.18 and c_dist < 0.28:
                # Brighten & add crisp warmth/tint contrast while preserving character color family
                gain = min(1.8, (max(c_avg_l + 0.24, 0.52)) / max(0.12, s_l))
                new_s = [round(min(0.92, max(0.20, v * gain)), 4) for v in srgb]
                sm["tint"] = new_s
                sm.pop("color", None)
    return bp


def _boost_organic_8k_smoothness(
    bp: dict[str, Any],
    *,
    name: str,
    brief: str,
    tri_budget: int | None,
) -> dict[str, Any]:
    """For high-detail budgets (>=4k tris / 8k), enforce high-density Loop subdivision, Taubin smoothing, and zero harsh crease-angle faceting."""
    if not tri_budget or int(tri_budget) < 4000 or not isinstance(bp, dict):
        return bp
    cat = str((bp.get("asset") or {}).get("category") or "").lower()
    if cat == "architecture":
        return bp
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if not parts:
        return bp

    is_veh = _is_vehicle_subject(name, brief)
    if is_veh:
        car_focal_re = re.compile(r"(?:body|shell|hood|fender|roof|canopy|cabin|door|spoiler|splitter|bumper|diffuser|wheel|tire)", re.I)
        for p in parts:
            prim = str(p.get("primitive") or "").lower()
            pnm = str(p.get("name") or "")
            is_foc = bool(car_focal_re.search(pnm))
            if prim in ("loft", "lathe", "sphere", "capsule", "cone", "torus"):
                p["segments"] = max(int(_as_float(p.get("segments"), 0)), 32)
                p["smooth_passes"] = max(int(_as_float(p.get("smooth_passes"), 0)), 2)
                if len(parts) <= 44 and prim in ("loft", "sphere", "lathe", "torus"):
                    p["subdiv_levels"] = max(int(_as_float(p.get("subdiv_levels"), 0)), 2 if is_foc else 1)
                if p.get("crease_deg") is not None and _as_float(p.get("crease_deg"), 90.0) < 110.0:
                    p.pop("crease_deg", None)
            elif prim == "beveled_box":
                p["segments"] = max(int(_as_float(p.get("segments"), 0)), 5 if is_foc else 4)
                sz = p.get("size") if isinstance(p.get("size"), list) and len(p["size"]) >= 3 else [0.2, 0.2, 0.2]
                min_d = min(abs(_as_float(sz[0], 0.2)), abs(_as_float(sz[1], 0.2)), abs(_as_float(sz[2], 0.2)))
                if min_d >= 0.06:
                    p["bevel"] = round(max(_as_float(p.get("bevel"), 0.0), min(min_d * 0.28, 0.026)), 5)
                if is_foc and min_d >= 0.06 and len(parts) <= 40:
                    p["subdiv_levels"] = max(int(_as_float(p.get("subdiv_levels"), 0)), 1)
                    p["smooth_passes"] = max(int(_as_float(p.get("smooth_passes"), 0)), 1)
                if p.get("crease_deg") is not None and _as_float(p.get("crease_deg"), 90.0) < 75.0:
                    p.pop("crease_deg", None)
            elif prim in ("sdf_blend", "sdf"):
                p["resolution"] = max(int(_as_float(p.get("resolution"), 0)), 42)
                p["smooth_passes"] = max(int(_as_float(p.get("smooth_passes"), 0)), 3)
                p.pop("crease_deg", None)
        return bp

    if _is_botanical_tree_subject(name, brief):
        lstyle = _infer_leaf_style(name, brief)
        mats = bp.setdefault("materials", {})
        if not any(isinstance(v, dict) and v.get("preset") == "tree_bark" for v in mats.values()):
            mats["trunk_bark"] = {"preset": "tree_bark", "tint": [0.34, 0.24, 0.16], "roughness": 0.91, "wear": 0.25}
        if not any(isinstance(v, dict) and v.get("preset") == "foliage_leaf" for v in mats.values()):
            mats["canopy_leaves"] = {"preset": "foliage_leaf", "tint": [0.22, 0.48, 0.19], "roughness": 0.72, "wear": 0.16}
        bark_mat = next((k for k, v in mats.items() if isinstance(v, dict) and v.get("preset") in ("tree_bark", "polished_wood")), "trunk_bark")
        leaf_mat = next((k for k, v in mats.items() if isinstance(v, dict) and v.get("preset") == "foliage_leaf"), "canopy_leaves")
        upgraded: list[dict[str, Any]] = []
        for idx, p in enumerate(parts):
            prim = str(p.get("primitive") or "").lower()
            pnm = str(p.get("name") or f"tree_part_{idx}")
            is_trunk_like = bool(re.search(r"(?:trunk|root|bough|branch|limb|stem|twig|base)", pnm, re.I)) and not re.search(r"(?:leaf|leaves|foliage|canopy|crown|blossom)", pnm, re.I)
            if prim == "botanical_branch":
                p["segments"] = max(int(_as_float(p.get("segments"), 0)), 18 if "trunk" in pnm.lower() else 14)
                p["fork_depth"] = max(int(_as_float(p.get("fork_depth"), 0)), 1 if "trunk" in pnm.lower() else 2)
                p["fork_count"] = max(int(_as_float(p.get("fork_count"), 0)), 3)
                p["subdiv_levels"] = max(int(_as_float(p.get("subdiv_levels"), 0)), 1)
                p["smooth_passes"] = max(int(_as_float(p.get("smooth_passes"), 0)), 2)
                p.pop("crease_deg", None)
                upgraded.append(p)
            elif prim == "leaf_spray":
                p["leaf_count"] = max(int(_as_float(p.get("leaf_count"), 0)), 180)
                p["twig_branches"] = max(int(_as_float(p.get("twig_branches"), 0)), 5)
                p.pop("subdiv_levels", None)
                p.pop("smooth_passes", None)
                p.pop("crease_deg", None)
                upgraded.append(p)
            elif prim in ("capsule", "cone", "loft", "box", "beveled_box") and is_trunk_like:
                blo, bhi = part_world_boxes(p, max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0)))[0]
                cx = 0.5 * (blo[0] + bhi[0])
                cy = 0.5 * (blo[1] + bhi[1])
                z0, z1 = blo[2], max(blo[2] + 0.35, bhi[2])
                rad = max(0.06, 0.28 * min(bhi[0] - blo[0], bhi[1] - blo[1]))
                upgraded.append({
                    "name": pnm,
                    "tier": p.get("tier") or "primary",
                    "material": bark_mat,
                    "primitive": "botanical_branch",
                    "at": [0.0, 0.0, 0.0],
                    "rot": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "mirror_y": False,
                    "points": [
                        [round(cx, 4), round(cy, 4), round(z0, 4), round(rad * 1.35, 4)],
                        [round(cx + 0.04, 4), round(cy + 0.02, 4), round(z0 + 0.5 * (z1 - z0), 4), round(rad * 0.85, 4)],
                        [round(cx + 0.08, 4), round(cy - 0.02, 4), round(z1, 4), round(rad * 0.45, 4)],
                    ],
                    "segments": 18,
                    "flute_count": 6,
                    "flute_amp": 0.22,
                    "fork_depth": 2,
                    "fork_count": 3,
                    "subdiv_levels": 1,
                    "smooth_passes": 2,
                })
            elif prim in ("sphere", "beveled_box", "box", "cone"):
                blo, bhi = part_world_boxes(p, max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0)))[0]
                sp = [
                    round(max(0.28, 0.52 * (bhi[0] - blo[0])), 4),
                    round(max(0.28, 0.52 * (bhi[1] - blo[1])), 4),
                    round(max(0.20, 0.52 * (bhi[2] - blo[2])), 4),
                ]
                upgraded.append({
                    "name": pnm,
                    "tier": "tertiary",
                    "material": leaf_mat,
                    "primitive": "leaf_spray",
                    "at": [round(0.5 * (blo[0] + bhi[0]), 4), round(0.5 * (blo[1] + bhi[1]), 4), round(0.5 * (blo[2] + bhi[2]), 4)],
                    "rot": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "mirror_y": bool(p.get("mirror_y")),
                    "spread": sp,
                    "leaf_count": 180,
                    "leaf_len": 0.13,
                    "leaf_width": 0.068,
                    "leaf_style": lstyle,
                    "twig_branches": 5,
                    "seed": 42 + idx * 17,
                })
            else:
                p.pop("crease_deg", None)
                upgraded.append(p)
        bp["parts"] = upgraded
        return bp

    if _HARD_SURFACE_OPT_RE.search(f"{name} {brief}"):
        return bp
    focal_re = re.compile(r"(?:head|torso|belly|pelvis|diaper|mud|puddle|mound|cheek|thigh|shin|calf|snout|ear|tail|arm|leg)", re.I)
    for p in parts:
        prim = str(p.get("primitive") or "").lower()
        pnm = str(p.get("name") or "")
        is_foc = bool(focal_re.search(pnm))
        if prim in ("loft", "lathe", "sphere", "capsule", "cone", "torus"):
            p["segments"] = max(int(_as_float(p.get("segments"), 0)), 28 if prim == "sphere" else 24)
            p["smooth_passes"] = max(int(_as_float(p.get("smooth_passes"), 0)), 2)
            if len(parts) <= 40 and prim in ("loft", "sphere", "lathe", "capsule", "torus"):
                p["subdiv_levels"] = max(int(_as_float(p.get("subdiv_levels"), 0)), 1)
            if p.get("crease_deg") is not None and _as_float(p.get("crease_deg"), 90.0) < 110.0:
                p.pop("crease_deg", None)
        elif prim in ("sdf_blend", "sdf"):
            p["resolution"] = max(int(_as_float(p.get("resolution"), 0)), 42)
            p["smooth_passes"] = max(int(_as_float(p.get("smooth_passes"), 0)), 3)
            p.pop("crease_deg", None)
    return bp


def apply_skin_tone_with_geometry_guard(
    stage3_bp: dict[str, Any],
    stage4_bp: dict[str, Any],
    *,
    name: str,
    archetype: str,
    preserve_geometry: bool = False,
) -> tuple[dict[str, Any], bool, str]:
    """Apply Stage-4 skin/tone/material upgrades while guaranteeing Stage-3 geometry cannot regress."""
    s3_parts = [p for p in (stage3_bp.get("parts") or []) if isinstance(p, dict)]
    s4_parts = [p for p in (stage4_bp.get("parts") or []) if isinstance(p, dict)]
    s3_by_name = {str(p.get("name")): p for p in s3_parts}
    s4_by_name = {str(p.get("name")): p for p in s4_parts}

    geo_ok = len(s4_parts) >= len(s3_parts) and len(audit_blueprint_structure(stage4_bp)) == 0
    if geo_ok:
        for pname, p3 in s3_by_name.items():
            p4 = s4_by_name.get(pname)
            if p4 is None:
                geo_ok = False
                break
            at3 = _as_vec3(p3.get("at"), (0.0, 0.0, 0.0))
            at4 = _as_vec3(p4.get("at"), (0.0, 0.0, 0.0))
            if math.sqrt(sum((at3[i] - at4[i]) ** 2 for i in range(3))) > 0.08:
                geo_ok = False
                break

    if not preserve_geometry and geo_ok and len(stage4_bp.get("materials") or {}) >= 2:
        enforce_character_readability_and_contrast(stage4_bp, name=name, archetype=archetype)
        return stage4_bp, False, "stage-4 full geometry+materials accepted"

    merged = json.loads(json.dumps(stage3_bp))
    new_mats = dict(merged.get("materials") or {})
    if isinstance(stage4_bp.get("materials"), dict) and stage4_bp["materials"]:
        new_mats.update(stage4_bp["materials"])
    merged["materials"] = new_mats
    for p in merged.get("parts") or []:
        if not isinstance(p, dict):
            continue
        p4 = s4_by_name.get(str(p.get("name")))
        if p4 is None:
            continue
        mref = str(p4.get("material") or "")
        if mref and mref in new_mats:
            p["material"] = mref
        if p4.get("segments") is not None:
            p["segments"] = int(max(8, min(48, round(_as_float(p4["segments"], 24)))))
        if p4.get("subdiv_levels") is not None:
            p["subdiv_levels"] = int(max(0, min(2, round(_as_float(p4["subdiv_levels"], 0)))))
        if p4.get("smooth_passes") is not None:
            p["smooth_passes"] = int(max(0, min(6, round(_as_float(p4["smooth_passes"], 0)))))
        if p4.get("crease_deg") is not None:
            p["crease_deg"] = round(max(10.0, min(175.0, _as_float(p4["crease_deg"], 45.0))), 1)
    out_bp = normalize_blueprint_dict(merged, name=name, archetype=archetype)
    enforce_character_readability_and_contrast(out_bp, name=name, archetype=archetype)
    return out_bp, True, "grafted stage-4 skin/tone onto locked stage-3 geometry"


VISION_IMPROVE_SYSTEM = """You are a Principal 3D Vision-Guided Technical Director inspecting ACTUAL rendered 3D turnaround images alongside the geometric critic & coordinate audit report.
Look directly at the rendered PNG image(s) to spot proportions, floating parts, clipped wheels/limbs, boxy silhouettes, or rough shading, and output ONE improved complete `agentrig-kit` JSON blueprint (no markdown fences, no prose).
Hard rules:
1. Fix EVERY spatial defect listed in the Critic / Audit / Missed Visual Checkpoints by adjusting `at`, `rot`, `size`, `stations`, and `profile` coordinates cleanly.
2. Keep paired parts symmetric (`mirror_y: true` on `+Y` left parts ONLY) and rest ground contacts cleanly at `Z = 0.0`.
3. For smooth `8k` curves, prefer contoured multi-station `loft` / `lathe` (`segments: 28-32`, `subdiv_levels: 1-2`, `smooth_passes: 2`, OMIT low `crease_deg`) and smooth `ceramic_gloss` clearcoat paint on vehicles."""


def _rank_reasoning_models(models: list[Any]) -> list[Any]:
    """Rank largest billion-parameter reasoning models first for 3D coordinate skeleton authoring."""
    if not models:
        return []
    try:
        import judge_vision as _jv
        import providers as _prov
    except Exception:  # noqa: BLE001
        return list(models)

    _REASONING_RE = re.compile(r"(?:deepseek-r1|thinking|reasoning|\bqwq\b|deepseek-v3|gpt-oss-120b|nemotron-ultra)", re.I)
    scored: list[tuple[int, int, float, int, Any]] = []
    for idx, m in enumerate(models):
        if m is None:
            continue
        slug = str(getattr(m, "model", None) or getattr(m, "id", "") or "")
        prov_obj = getattr(m, "provider", None) or m
        base_url = str(getattr(prov_obj, "base_url", "") or "")
        is_remote = bool(base_url and _jv.is_remote_endpoint(base_url))
        pb = float(_prov._model_param_billions(slug))
        is_flagship_reasoner = bool(pb >= 65.0 and _REASONING_RE.search(slug))
        # Remote flagship >=65B first, with reasoning flagships slightly prioritized at >=65B, then largest params
        tier = 0 if (is_remote and pb >= 65.0) else (1 if is_remote else 2)
        reason_rank = 0 if is_flagship_reasoner else 1
        scored.append((tier, reason_rank, -pb, idx, m))
    scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return [t[4] for t in scored]


def vision_improve_blueprint_with_critic(
    bp: dict[str, Any],
    renders: list[Path],
    *,
    name: str,
    archetype: str,
    judge_provider: Any | None = None,
    providers_path: Path | None = None,
    critic_rep: dict[str, Any] | None = None,
    audit_findings: list[dict[str, str]] | None = None,
    feedback_text: str = "",
    tri_budget: int | None = None,
    formatter_models: list[Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Let the Vision Model inspect rendered PNGs + critic defects + coordinates and emit an improved blueprint."""
    imgs = [Path(p) for p in (renders or []) if Path(p).is_file()]
    if not imgs:
        return None, "no renders available"
    prov = judge_provider
    if prov is None and providers_path is not None:
        prov = pick_scaffold_vision_judge(name, archetype, _pick_single_judge_image(imgs), providers_path=providers_path)
    if prov is None or not hasattr(providers, "vision_complete_with_images"):
        return None, "no vision provider available"

    critic_findings = [
        f"- [{f.get('severity', 'info')}] {f.get('code', '')} part={f.get('part', '')}: {f.get('message', '')} -> {f.get('suggestion', '')}"
        for f in ((critic_rep or {}).get("findings") or [])
        if isinstance(f, dict)
    ][:8]
    audit_lines = [
        f"- [{f.get('severity', 'major')}] {f.get('code', '')} part={f.get('part', '')}: {f.get('issue', '')} | FIX: {f.get('fix_hint', '')}"
        for f in (audit_findings or [])
        if isinstance(f, dict)
    ][:8]
    bp_compact = json.dumps(bp, separators=(",", ":"))
    user_prompt = "\n".join(filter(None, [
        f"VISION + CRITIC IMPROVEMENT PASS for: **{name}** ({archetype}).",
        f"Target triangle budget: ~{int(tri_budget)} tris (SMOOTH curves, no harsh low `crease_deg`!)." if tri_budget else "",
        ("Critic findings on the rendered geometry:\n" + "\n".join(critic_findings)) if critic_findings else "",
        ("Geometric coordinate audit findings:\n" + "\n".join(audit_lines)) if audit_lines else "",
        ("Missed visual checkpoints & critique:\n" + feedback_text.strip()[:1600]) if feedback_text.strip() else "",
        "Current blueprint JSON (fix visual & critic flaws seen in the attached render image(s)):",
        bp_compact[:7500],
        "Output ONLY one valid complete raw JSON blueprint object starting with `{` and ending with `}`.",
    ]))
    try:
        raw = providers.vision_complete_with_images(
            prov,
            VISION_IMPROVE_SYSTEM,
            user_prompt,
            imgs[:2],
            max_tokens=8192,
            timeout=150,
            response_format={"type": "json_object"},
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"vision improve error: {type(exc).__name__}: {str(exc)[:140]}"

    improved, status = parse_blueprint_yaml(raw, name=name, archetype=archetype)
    if improved is None and formatter_models and len((raw or "").strip()) >= 40:
        rescued, _src = providers.rescue_and_format_json(
            raw,
            schema_hint=_BLUEPRINT_SCHEMA_HINT,
            models=list(formatter_models),
            context_label=f"vision_improve:{slugify_asset(name)}",
        )
        if rescued:
            improved, status = parse_blueprint_yaml(rescued, name=name, archetype=archetype)
    if improved is None:
        return None, f"vision improve parse failed: {status[:120]}"
    improved = _boost_organic_8k_smoothness(improved, name=name, brief="", tri_budget=tri_budget)
    return improved, f"vision:{getattr(prov, 'model', getattr(prov, 'id', 'vision'))}"


def _invoke_model_json(
    model: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    is_local_cpu: bool = False,
) -> str:
    eff_tokens = 3072 if is_local_cpu else 12288
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return model.complete(msgs, max_tokens=eff_tokens, response_format={"type": "json_object"})
    except TypeError:
        return model.complete(msgs, max_tokens=min(eff_tokens, 8192))


def build_skeleton_prompt(
    name: str,
    archetype: str,
    design_spec: dict[str, Any],
    *,
    previous_yaml: str = "",
    repair_error: str = "",
    tri_budget: int | None = None,
    compact: bool = False,
) -> str:
    """Build Stage-2 bare skeleton authoring prompt anchored to Stage-1 design_spec."""
    plan_txt = format_skeleton_plan({
        "skeleton_summary": (design_spec.get("visual_understanding") or {}).get("summary", ""),
        "bounds_m": design_spec.get("bounds_target") or {},
        "structural_parts": design_spec.get("skeleton_landmarks") or [],
        "anti_patterns": design_spec.get("anti_patterns") or [],
    })
    parts = [
        f"STAGE 2 — BARE SKELETON STRUCTURE for: **{name}** (archetype: {archetype}).",
        "Build ONLY the clean neutral bare structural blockout needed to represent every Stage-1 structural landmark; use no fixed part-count quota. Keep the pass structural so it can pass end-to-end geometry and silhouette review BEFORE secondary mesh, decoration, or material polish.",
        "",
        _skeleton_archetype_guidance(name, archetype, str((design_spec.get("subject") or {}).get("brief") or "")),
    ]
    if plan_txt:
        # Keep the complete bounded Stage-1 landmark list even for compact/local models;
        # truncating this block mid-list silently drops late structural requirements.
        parts += ["", plan_txt[:4500] if compact else plan_txt]
    parts += [
        "",
        rig_styles.format_joint_schema_guide(),
        "",
        "Compact `agentrig-kit` Blueprint schema:",
        rewrite.kit_schema_context(),
    ]
    brief_s = str((design_spec.get("subject") or {}).get("brief") or "")
    if tri_budget and int(tri_budget) >= 4000 and archetype != "architecture" and not _is_vehicle_subject(name, brief_s) and not _HARD_SURFACE_OPT_RE.search(f"{name} {brief_s}"):
        parts.append(
            f"HIGH-DETAIL ~{int(tri_budget)} TRIS RULE (NO CUBES/BOXES): Use organic `loft`, `capsule`, `sphere`, or `sdf_blend` primitives — NEVER `beveled_box` or `box` on organic anatomy or mud/terrain!"
        )
    if previous_yaml.strip() and repair_error.strip():
        parts += [
            "",
            "Previous Stage-2 skeleton failed end-to-end review — fix EVERY issue below cleanly:",
            repair_error.strip()[: (1000 if compact else 2200)],
            "",
            "Previous skeleton YAML:",
            previous_yaml.strip()[: (2200 if compact else 5000)],
        ]
    parts += [
        "",
        "Output ONLY the complete valid raw JSON skeleton blueprint starting with `{` and ending with `}`.",
    ]
    if compact:
        parts += ["", rewrite.LOCAL_CPU_COMPACT_NOTE]
    return "\n".join(parts)


def build_mesh_cover_prompt(
    name: str,
    archetype: str,
    design_spec: dict[str, Any],
    approved_skeleton: dict[str, Any],
    *,
    skill_lessons: str = "",
    previous_yaml: str = "",
    repair_error: str = "",
    compact: bool = False,
    tri_budget: int | None = None,
) -> str:
    """Build Stage-3 mesh covering prompt locked to the approved Stage-2 skeleton."""
    skel_anchors = summarize_skeleton_anchors(approved_skeleton)
    skel_json = json.dumps(approved_skeleton, separators=(",", ":") if compact else None)
    vu = design_spec.get("visual_understanding") or {}
    cues = "; ".join(vu.get("silhouette_cues") or [])
    landmarks = "; ".join(vu.get("focal_landmarks") or [])
    subj_brief = str((design_spec.get("subject") or {}).get("brief") or "")
    is_veh_s3 = _is_vehicle_subject(name, subj_brief)
    parts = [
        f"STAGE 3 — MESH COVERING PASS for: **{name}** (archetype: {archetype}).",
        (
            "Refine and detail crisp hard-surface vehicle panels, trim, glass windows, grille, lights, and round lathe/capsule wheels directly over the APPROVED Stage-2 skeleton below (keep rectangular panels as `beveled_box`, keep wheels round, keep +X front and chassis clearance!)."
            if is_veh_s3
            else "Wrap sculpted organic muscle / armor / chassis mesh volumes directly over the APPROVED Stage-2 skeleton below."
        ),
        _archetype_guidance(name, archetype, subj_brief) if is_veh_s3 else None,
        f"Visual silhouette cues: {cues}" if cues else "",
        f"Key focal landmarks to sculpt: {landmarks}" if landmarks else "",
        "",
        skel_anchors,
        "",
        "Approved Stage-2 Skeleton Blueprint (preserve its joint anchors, height, clearance, and Euler directions):",
        skel_json[: (2400 if compact else 5500)],
        "",
        rig_styles.format_joint_schema_guide(),
        "",
        "Compact `agentrig-kit` Blueprint schema:",
        rewrite.kit_schema_context(),
    ]
    craft = rewrite.skill_craft_context(rig_family=archetype, compact=compact)
    if craft:
        parts += ["", craft]
    if skill_lessons.strip():
        parts += ["", "Additional field lessons:", skill_lessons.strip()[: (450 if compact else 1000)]]
    if tri_budget and int(tri_budget) > 0:
        brief_m = str((design_spec.get("subject") or {}).get("brief") or "")
        is_org_b = archetype != "architecture" and not _is_vehicle_subject(name, brief_m) and not _HARD_SURFACE_OPT_RE.search(f"{name} {brief_m}")
        if int(tri_budget) >= 4000 and is_org_b:
            parts += [
                "",
                f"Target ~{int(tri_budget)} tris (HIGH-DETAIL SCULPTED ORGANIC MODE — NO CUBES OR BOXES): "
                "NEVER use `beveled_box` or `box` on organic body parts, limbs, hands, feet, faces, or mud/terrain! "
                "Spend the ~8K triangle budget on contoured 5-8 station `loft` (`segments: 24`), `sdf_blend` (`resolution: 28-36`), smooth `capsule`/`sphere`/`lathe` (`segments: 20-28`), and `subdiv_levels: 1, smooth_passes: 2` on focal organic parts.",
            ]
        else:
            parts += [
                "",
                f"Target triangle budget: ~{int(tri_budget)} tris (soft budget) — use moderate lathe `segments` (14-24) and concise loft station counts while keeping silhouette fidelity crisp.",
            ]
    if previous_yaml.strip() and repair_error.strip():
        parts += [
            "",
            "Previous Stage-3 mesh failed review — fix EVERY issue below cleanly:",
            repair_error.strip()[: (1000 if compact else 2200)],
            "",
            "Previous mesh YAML:",
            previous_yaml.strip()[: (2400 if compact else 5500)],
        ]
    parts += [
        "",
        "Output ONLY the complete valid raw JSON sculpted mesh blueprint starting with `{` and ending with `}`.",
    ]
    if compact:
        parts += ["", rewrite.LOCAL_CPU_COMPACT_NOTE]
    return "\n".join(p for p in parts if p is not None)


def build_skin_tone_prompt(
    name: str,
    archetype: str,
    design_spec: dict[str, Any],
    stage3_bp: dict[str, Any],
    *,
    repair_error: str = "",
    tri_budget: int | None = None,
    compact: bool = False,
) -> str:
    """Build Stage-4 dedicated Skin, Tone & PBR Material Polish prompt."""
    skin_plan = json.dumps(design_spec.get("skin_and_tone") or {}, separators=(",", ":") if compact else None, indent=None if compact else 2)
    style_ref = design_spec.get("look_dev_style") or rig_styles.select_look_dev_style(name, archetype)
    style_json = json.dumps(
        {"style": style_ref.get("label"), "materials": style_ref.get("materials"), "rules": style_ref.get("look_dev_rules")},
        separators=(",", ":") if compact else None, indent=None if compact else 2,
    )
    bp_json = json.dumps(stage3_bp, separators=(",", ":") if compact else None, indent=None if compact else 2)
    parts = [
        f"STAGE 4 — SKIN, TONE & PBR MATERIAL POLISH for: **{name}** (archetype: {archetype}).",
        "Keep EVERY part's coordinates (`at`), rotations (`rot`), primitives, and proportions intact from Stage 3.",
        "Focus exclusively on upgrading `materials` (accurate primary skin/hide RGB tone, contrasting secondary armor/cloth/wood/stone materials, realistic roughness/metallic/wear separation, focal eye/tusk/trim accents) and assigning the ideal `material`, `subdiv_levels`, `smooth_passes`, and `crease_deg` to each part.",
        "",
        "Stage-1 Target Skin & Tone Palette:",
        skin_plan,
        "",
        "Curated 3D Look-Dev Material Harmony Reference (adapt tints & roughness contrast to this subject):",
        style_json,
        "",
        "Verified Stage-3 Mesh Blueprint (preserve all part names and geometry):",
        bp_json[: (3200 if compact else 7500)],
    ]
    if tri_budget and int(tri_budget) >= 4000:
        parts.append(
            f"Target triangle budget ~{int(tri_budget)} tris (SMOOTH 8K FINISH): set `subdiv_levels: 1-2`, `smooth_passes: 2-3`, and `segments: 28-32` on curved `loft`/`sphere`/`lathe` parts, and OMIT low `crease_deg` so surfaces shade continuously smooth without sharp faceted edges. On painted vehicles, use factory-smooth `ceramic_gloss` (`roughness: 0.14, wear: 0.01`)."
        )
    if repair_error.strip():
        parts += ["", "Specific skin/tone/material misses to fix:", repair_error.strip()[:1200]]
    parts += [
        "",
        "Output ONLY the complete updated raw JSON blueprint starting with `{` and ending with `}`.",
    ]
    return "\n".join(parts)


def review_skeleton_end_to_end(
    skel_bp: dict[str, Any],
    out_dir: Path,
    design_spec: dict[str, Any],
    *,
    name: str,
    archetype: str,
    repo_root: Path = ROOT,
    providers_path: Path | None = None,
    judge_provider: Any | None = None,
    allow_major_warnings: bool = False,
) -> tuple[bool, str, dict[str, Any], Any | None]:
    """Stage-2 End-to-End Skeleton Review Gate:
    1) Sculpt + exact auto-reground  2) Structural audit  3) agentrig-kit critic
    4) Turnaround render + Vision Judge skeleton verification against Stage-1 saved landmarks.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    skel_bp_path = out_dir / "skeleton_blueprint.yml"
    skel_bp_path.write_text(yaml.safe_dump(skel_bp, sort_keys=False, allow_unicode=True), encoding="utf-8")
    skel_glb = out_dir / "build" / "skeleton.glb"
    skel_glb.parent.mkdir(parents=True, exist_ok=True)
    details: dict[str, Any] = {}

    if snap_slightly_floating_parts(skel_bp, max_gap_m=0.09):
        skel_bp_path.write_text(yaml.safe_dump(skel_bp, sort_keys=False, allow_unicode=True), encoding="utf-8")
    audit_findings = audit_blueprint_structure(skel_bp)
    if audit_findings:
        details["skeleton_audit"] = audit_findings
        if not allow_major_warnings:
            msg = "; ".join(f"{f['issue']} Fix: {f['fix_hint']}" for f in audit_findings[:3])
            return False, f"stage-2 skeleton audit failed: {msg}", details, judge_provider

    kit_bin = find_kit_binary(repo_root)
    if kit_bin is not None:
        sculpt = subprocess.run(
            [str(kit_bin), "sculpt", "--in", str(skel_bp_path), "--out", str(skel_glb), "--json"],
            capture_output=True, text=True,
        )
        if sculpt.returncode != 0:
            err = (sculpt.stderr or sculpt.stdout or f"exit {sculpt.returncode}").strip()
            return False, f"stage-2 skeleton sculpt failed: {err[:400]}", details, judge_provider

        def _critic_skel() -> dict[str, Any] | None:
            cr = subprocess.run(
                [str(kit_bin), "critic", "--in", str(skel_glb), "--json"],
                capture_output=True, text=True,
            )
            if cr.returncode == 0 and cr.stdout.strip():
                try:
                    return json.loads(cr.stdout)
                except Exception:  # noqa: BLE001
                    return None
            return None

        cdata = _critic_skel()
        if isinstance(cdata, dict):
            bmin = cdata.get("bounds_zup_min")
            gz = _as_float(cdata.get("ground_z"), 0.0)
            if isinstance(bmin, list) and len(bmin) >= 3:
                dz_err = gz - _as_float(bmin[2], gz)
                if math.isfinite(dz_err) and abs(dz_err) > 0.015:
                    sc_g = max(0.05, _as_float((skel_bp.get("asset") or {}).get("scale"), 1.0))
                    shift_z = dz_err / sc_g
                    for p in skel_bp.get("parts") or []:
                        if isinstance(p, dict) and isinstance(p.get("at"), list) and len(p["at"]) >= 3:
                            p["at"][2] = round(_as_float(p["at"][2], 0.0) + shift_z, 5)
                    skel_bp_path.write_text(yaml.safe_dump(skel_bp, sort_keys=False, allow_unicode=True), encoding="utf-8")
                    subprocess.run([str(kit_bin), "sculpt", "--in", str(skel_bp_path), "--out", str(skel_glb), "--json"], capture_output=True, text=True)
                    cdata = _critic_skel() or cdata
            float_snaps = 0
            c_findings = cdata.get("findings") or []
            if any(isinstance(f, dict) and str(f.get("code") or "") == "floating_part" for f in c_findings):
                sc_g = max(0.05, _as_float((skel_bp.get("asset") or {}).get("scale"), 1.0))
                parts_meta = {
                    str(pm.get("name") or ""): pm
                    for pm in (cdata.get("parts") or [])
                    if isinstance(pm, dict) and pm.get("name")
                }
                bp_parts_list = [p for p in (skel_bp.get("parts") or []) if isinstance(p, dict)]
                bp_by_nm = {str(p.get("name") or ""): idx for idx, p in enumerate(bp_parts_list)}
                snapped_idxs: set[int] = set()
                for cf in c_findings:
                    if not isinstance(cf, dict) or str(cf.get("code") or "") != "floating_part":
                        continue
                    c_issue = str(cf.get("issue") or "")
                    m_flt = re.search(r"Floating/disconnected part '([^']+)' is ([0-9.]+)m away from nearest body part '([^']+)'", c_issue)
                    if not m_flt:
                        continue
                    pname, dist_s, oname = m_flt.group(1), m_flt.group(2), m_flt.group(3)
                    dist_val = _as_float(dist_s, 1.0)
                    if not (0.0 < dist_val <= 0.14):
                        continue
                    base_nm = re.sub(r"_(?:L|R)$", "", pname)
                    p_idx = bp_by_nm.get(pname) if pname in bp_by_nm else bp_by_nm.get(base_nm)
                    if p_idx is None or p_idx in snapped_idxs:
                        continue
                    pm = parts_meta.get(pname)
                    om = parts_meta.get(oname)
                    if not pm or not om:
                        continue
                    plo, phi = pm.get("min_zup"), pm.get("max_zup")
                    olo, ohi = om.get("min_zup"), om.get("max_zup")
                    if not (isinstance(plo, list) and isinstance(phi, list) and isinstance(olo, list) and isinstance(ohi, list)):
                        continue
                    vec = [0.0, 0.0, 0.0]
                    for ax in range(3):
                        if float(phi[ax]) < float(olo[ax]):
                            vec[ax] = float(olo[ax]) - float(phi[ax])
                        elif float(plo[ax]) > float(ohi[ax]):
                            vec[ax] = float(ohi[ax]) - float(plo[ax])
                    d_v = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
                    if d_v <= 1e-4:
                        continue
                    target_p = bp_parts_list[p_idx]
                    at_cur = target_p.get("at")
                    if not isinstance(at_cur, list) or len(at_cur) < 3:
                        continue
                    scale_f = (d_v + 0.025) / d_v
                    dx, dy, dz = vec[0] * scale_f, vec[1] * scale_f, vec[2] * scale_f
                    if pname.endswith("_R") and target_p.get("mirror_y"):
                        dy = -dy
                    if (not target_p.get("mirror_y")) and abs(_as_float(at_cur[1], 0.0)) < 0.015:
                        dy = 0.0
                    max_l = blueprint_max_lift(skel_bp, [p_idx])
                    if dz > 0.0 and max_l < math.inf:
                        dz = min(dz, max_l)
                    if abs(dx) + abs(dy) + abs(dz) > 1e-4:
                        target_p["at"] = [
                            round(_as_float(at_cur[0], 0.0) + dx / sc_g, 5),
                            round(_as_float(at_cur[1], 0.0) + dy / sc_g, 5),
                            round(_as_float(at_cur[2], 0.0) + dz / sc_g, 5),
                        ]
                        snapped_idxs.add(p_idx)
                        float_snaps += 1
                if float_snaps > 0:
                    skel_bp_path.write_text(yaml.safe_dump(skel_bp, sort_keys=False, allow_unicode=True), encoding="utf-8")
                    resculpt_snap = subprocess.run(
                        [str(kit_bin), "sculpt", "--in", str(skel_bp_path), "--out", str(skel_glb), "--json"],
                        capture_output=True, text=True,
                    )
                    if resculpt_snap.returncode == 0:
                        cdata = _critic_skel() or cdata
                        details["critic_floating_auto_snapped"] = float_snaps
            details["skeleton_critic"] = cdata
            sev_set = ("critical",) if allow_major_warnings else ("critical", "major")
            blocking = [
                f for f in (cdata.get("findings") or [])
                if isinstance(f, dict) and str(f.get("severity") or "").lower() in sev_set
            ]
            if blocking:
                msg = "; ".join(str(f.get("issue") or f.get("code")) for f in blocking[:4])
                return False, f"stage-2 skeleton critic failed: {msg}", details, judge_provider

    skel_imgs = render_glb_turnaround(skel_glb, out_dir / "skeleton_renders", archetype=archetype, repo_root=repo_root)
    details["skeleton_renders"] = [str(p) for p in skel_imgs]
    if skel_imgs:
        if judge_provider is None:
            judge_provider = pick_scaffold_vision_judge(name, archetype, _pick_single_judge_image(skel_imgs), providers_path=providers_path)
        if judge_provider is not None:
            # Prioritize structural `skeleton` checks (only fall back to silhouette if no skeleton checkpoints exist)
            skel_only_qs = [
                {"id": sp["id"], "view": sp.get("view", "three_quarter"), "q": sp["q"], "want": sp.get("want", "yes")}
                for sp in (design_spec.get("saved_points") or [])
                if isinstance(sp, dict) and sp.get("category") == "skeleton"
            ][:2]
            skel_qs = list(skel_only_qs)
            if not skel_qs:
                skel_qs = [
                    {"id": sp["id"], "view": sp.get("view", "three_quarter"), "q": sp["q"], "want": sp.get("want", "yes")}
                    for sp in (design_spec.get("saved_points") or [])
                    if isinstance(sp, dict) and sp.get("category") == "silhouette"
                ][:2]
            if not skel_qs:
                skel_qs = [{
                    "id": "skeleton_read",
                    "view": "three_quarter",
                    "q": f"Does this bare 3D structural skeleton show the correct overall posture, limb proportions, and ground stance for a {name}?",
                    "want": "yes",
                }]
            q_by_id = {str(q["id"]): str(q["q"]) for q in skel_qs}
            skel_manifest = {
                "id": f"{slugify_asset(name)}/skeleton",
                "kind": f"bare neutral structural skeleton (Stage 2 pre-mesh) of {name}",
                "judge_questions": skel_qs,
            }
            try:
                jrep, judge_provider, j_err = _run_judge_with_failover(
                    skel_manifest, skel_imgs,
                    name=name, archetype=archetype,
                    judge_provider=judge_provider,
                    providers_path=providers_path,
                    sample_image=_pick_single_judge_image(skel_imgs),
                )
                if jrep is None:
                    details["skeleton_vision_note"] = f"advisory skip ({j_err or 'no judge'})"
                    return True, "ok", details, judge_provider
                details["skeleton_vision_judge"] = jrep
                checks = jrep.get("checks") or []
                failed_checks = [c for c in checks if isinstance(c, dict) and not c.get("ok")]
                if jrep.get("status") != "INCONCLUSIVE" and failed_checks and not allow_major_warnings:
                    parts_fmsg = []
                    for c in failed_checks[:3]:
                        cid = str(c.get("id") or "")
                        qtxt = str(c.get("question") or c.get("q") or q_by_id.get(cid) or cid)
                        parts_fmsg.append(f"{cid}: {qtxt} (got {c.get('got')})")
                    crit = jrep.get("critique") if isinstance(jrep.get("critique"), dict) else {}
                    perc = str(crit.get("perceived_subject") or "").strip()
                    glist = [str(g).strip() for g in (crit.get("guidance") or []) if str(g).strip()][:2]
                    fmsg = "; ".join(parts_fmsg)
                    if perc:
                        fmsg += f" | Vision perceived: {perc}"
                    if glist:
                        fmsg += " | Vision guidance: " + "; ".join(glist)
                    # A yes/no checkpoint tells us WHAT failed, not WHY. On failure only,
                    # ask the same selected judge for view-matched visual evidence and
                    # bounded structural suggestions. This is advisory and never changes
                    # the acceptance verdict; it exists to give the next repair attempt
                    # better information than a compound binary question.
                    if judge_provider is not None:
                        failed_ids = {str(c.get("id") or "") for c in failed_checks if isinstance(c, dict)}
                        failed_specs = [
                            {
                                "id": str(q.get("id") or "checkpoint"),
                                "view": str(q.get("view") or "three_quarter"),
                                "question": str(q.get("q") or ""),
                                "want": str(q.get("want") or "yes"),
                                "got": next((str(c.get("got") or "") for c in failed_checks
                                             if isinstance(c, dict) and str(c.get("id") or "") == str(q.get("id") or "")), ""),
                            }
                            for q in skel_qs if str(q.get("id") or "") in failed_ids
                        ]
                        diagnosis = providers.diagnose_with(judge_provider, failed_specs, skel_imgs)
                        details["skeleton_vision_diagnostics"] = diagnosis
                        diag_rows = diagnosis.get("diagnostics") if isinstance(diagnosis, dict) else []
                        for diag in (diag_rows or [])[:4]:
                            if not isinstance(diag, dict) or not diag.get("id"):
                                continue
                            bits = []
                            if diag.get("visible_evidence"):
                                bits.append(f"evidence: {diag['visible_evidence']}")
                            if diag.get("likely_cause"):
                                bits.append(f"likely cause: {diag['likely_cause']}")
                            suggestions = [str(x) for x in (diag.get("suggested_changes") or []) if str(x).strip()]
                            if suggestions:
                                bits.append("suggested changes: " + "; ".join(suggestions[:3]))
                            if bits:
                                fmsg += f" | Diagnostic {diag['id']} ({diag.get('confidence', 'low')} confidence): " + " | ".join(bits)
                    return False, f"stage-2 skeleton vision review failed: {fmsg}", details, judge_provider
            except Exception as e:  # noqa: BLE001
                details["skeleton_vision_note"] = f"advisory skip ({type(e).__name__}: {str(e)[:120]})"

    return True, "ok", details, judge_provider


def compute_stage5_overall_score(
    *,
    passed: int,
    total: int,
    aesthetic_score: Any = None,
    silhouette_match: Any = None,
    critic_score: float = 100.0,
    reference_match: Any = None,
    same_subject_and_style: bool | None = None,
) -> float:
    """Compute a 0..100 overall quality score for the Stage-5 visual comparison gate."""
    pass_rate = (float(passed) / float(total)) if total > 0 else 0.0
    c_score = max(0.0, min(100.0, float(critic_score)))
    aes_val: float | None = None
    if isinstance(aesthetic_score, (int, float)) and not isinstance(aesthetic_score, bool):
        aes_val = max(0.0, min(10.0, float(aesthetic_score)))
    ref_val: float | None = None
    if isinstance(reference_match, (int, float)) and not isinstance(reference_match, bool):
        ref_val = max(0.0, min(100.0, float(reference_match)))
    if ref_val is not None:
        if aes_val is not None:
            raw = pass_rate * 35.0 + (aes_val / 10.0) * 20.0 + (c_score / 100.0) * 15.0 + (ref_val / 100.0) * 30.0
        else:
            raw = pass_rate * 50.0 + (c_score / 100.0) * 20.0 + (ref_val / 100.0) * 30.0
        raw = min(raw, ref_val + 22.0)
        if ref_val < 40.0 or same_subject_and_style is False:
            raw = min(raw, 45.0)
    elif aes_val is not None:
        raw = pass_rate * 50.0 + (aes_val / 10.0) * 30.0 + (c_score / 100.0) * 20.0
    else:
        raw = pass_rate * 80.0 + (c_score / 100.0) * 20.0
    sil_s = str(silhouette_match or "").strip().lower()
    if sil_s == "no" or pass_rate < 0.25:
        raw = min(raw, 35.0)
    elif pass_rate < 0.50 and sil_s != "yes":
        raw = min(raw, 48.0)
    return round(max(0.0, min(100.0, raw)), 1)


def compare_final_against_spec(
    out_dir: Path,
    design_spec: dict[str, Any],
    *,
    name: str,
    archetype: str,
    repo_root: Path = ROOT,
    providers_path: Path | None = None,
    judge_provider: Any | None = None,
    critic_score: float = 100.0,
    min_overall_score: float = 50.0,
    reference_image: Path | None = None,
    explicit_reference: bool = False,
) -> tuple[dict[str, Any], Any | None]:
    """Stage-5 Final Comparison Gate: render final GLB and compare against every Stage-1 saved_point."""
    slug = slugify_asset(name)
    cand_glbs = [
        out_dir / "build" / f"{slug}_mesh.glb",
        out_dir / "build" / "mesh.glb",
    ]
    manifest_p = out_dir / "manifest.yml"
    if manifest_p.is_file():
        try:
            m_doc = yaml.safe_load(manifest_p.read_text(encoding="utf-8")) or {}
            if isinstance(m_doc, dict) and m_doc.get("mesh_out"):
                cand_glbs.insert(0, out_dir / str(m_doc["mesh_out"]))
        except Exception:  # noqa: BLE001
            pass
    glb_path = next((p for p in cand_glbs if p.is_file()), cand_glbs[0])
    imgs = render_glb_turnaround(glb_path, out_dir / "stage5_renders", archetype=archetype, repo_root=repo_root)
    saved_points = [sp for sp in (design_spec.get("saved_points") or []) if isinstance(sp, dict) and sp.get("q")]
    report: dict[str, Any] = {
        "status": "advisory_no_judge",
        "passed": 0,
        "total": len(saved_points),
        "pass_rate": 0.0,
        "overall_score": None,
        "threshold": float(min_overall_score),
        "threshold_passed": True,
        "perceived_subject": "",
        "silhouette_match": None,
        "aesthetic_score": None,
        "renders": [str(p) for p in imgs],
        "checkpoints": [],
        "missed_points": [],
        "guidance": [],
        "handoff_directives": [],
    }
    if not imgs:
        report["note"] = "no turnaround renders available in this environment (advisory skip)"
        return report, judge_provider
    if reference_image is not None and Path(reference_image).is_file():
        try:
            sys.path.insert(0, str(ROOT / "verify"))
            import image_metrics

            front_img = next((im for im in imgs if im.name.lower() == "front.png"), imgs[0])
            report["reference_metrics"] = image_metrics.compare_images(front_img, Path(reference_image))
            cand_views = [im for im in imgs if im.name.lower() in ("three_quarter.png", "front.png")]
            if not cand_views:
                cand_views = [front_img]
            fg_best = None
            for cv in cand_views:
                fg_cur = image_metrics.compare_foreground_to_reference(cv, Path(reference_image))
                if fg_best is None or float(fg_cur.get("fg_similarity_score_0_100") or 0.0) > float(fg_best.get("fg_similarity_score_0_100") or 0.0):
                    fg_best = fg_cur
                    fg_best["matched_view"] = cv.name
            if fg_best is not None:
                report["fg_reference_metrics"] = fg_best
        except Exception as e:  # noqa: BLE001
            report["reference_metrics_note"] = f"skipped: {type(e).__name__}: {e}"[:160]
    if judge_provider is None:
        judge_provider = pick_scaffold_vision_judge(name, archetype, _pick_single_judge_image(imgs), providers_path=providers_path)
    if judge_provider is None:
        report["note"] = "no vision judge reachable for Stage-5 comparison (advisory skip)"
        return report, None

    comp_manifest = {
        "id": f"{slugify_asset(name)}/v1",
        "kind": name,
        "brief": str((design_spec.get("subject") or {}).get("brief") or ""),
        "judge_canary": {
            "id": "canary_visible",
            "view": "three_quarter",
            "q": "Is a 3D model clearly visible on the render background (not an empty blank frame)?",
            "want": "yes",
        },
        "judge_questions": [
            {"id": sp["id"], "view": sp.get("view", "three_quarter"), "q": sp["q"], "want": sp.get("want", "yes")}
            for sp in saved_points
        ],
    }
    sp_by_id = {str(sp["id"]): sp for sp in saved_points}
    jrep, judge_provider, j_err = _run_judge_with_failover(
        comp_manifest, imgs,
        name=name, archetype=archetype,
        judge_provider=judge_provider,
        providers_path=providers_path,
        sample_image=_pick_single_judge_image(imgs),
    )
    if jrep is None:
        report["note"] = f"Stage-5 judge unavailable after failover ({j_err or 'no judge'})"
        return report, judge_provider

    checks = jrep.get("checks") or []
    passed = 0
    missed: list[dict[str, Any]] = []
    cp_rows: list[dict[str, Any]] = []
    for c in checks:
        if not isinstance(c, dict) or c.get("canary"):
            continue
        cid = str(c.get("id") or "")
        cat = str((sp_by_id.get(cid) or {}).get("category") or "silhouette")
        row = {
            "id": cid,
            "category": cat,
            "view": str(c.get("view") or (sp_by_id.get(cid) or {}).get("view") or "three_quarter"),
            "question": str(c.get("question") or (sp_by_id.get(cid) or {}).get("q") or ""),
            "want": str(c.get("want") or "yes"),
            "got": str(c.get("got") or ""),
            "ok": bool(c.get("ok")),
            "why": str(c.get("why") or ""),
        }
        cp_rows.append(row)
        if row["ok"]:
            passed += 1
        else:
            missed.append(row)

    single_crit = jrep.get("single_pass_critique")
    has_single_crit = isinstance(single_crit, dict) and any(
        single_crit.get(k) is not None
        for k in ("perceived_subject", "silhouette_match", "aesthetic_score", "craftsmanship_score")
    )
    if has_single_crit:
        report["perceived_subject"] = str(single_crit.get("perceived_subject") or "")
        report["silhouette_match"] = single_crit.get("silhouette_match")
        report["aesthetic_score"] = single_crit.get("aesthetic_score")
        report["guidance"] = [str(g).strip() for g in (single_crit.get("guidance") or []) if str(g).strip()][:5]
    elif jrep.get("status") != "INCONCLUSIVE":
        try:
            crit = providers.critique_with(judge_provider, comp_manifest, imgs, timeout=600)
            report["perceived_subject"] = str(crit.get("perceived_subject") or "")
            report["silhouette_match"] = crit.get("silhouette_match")
            report["aesthetic_score"] = crit.get("aesthetic_score")
            report["guidance"] = [str(g).strip() for g in (crit.get("guidance") or []) if str(g).strip()][:5]
        except Exception:  # noqa: BLE001
            pass

    total = len(cp_rows) or len(saved_points)
    report["passed"] = passed
    report["total"] = total
    report["pass_rate"] = round(passed / total, 3) if total else 1.0
    report["checkpoints"] = cp_rows
    report["missed_points"] = missed
    ref_cmp: dict[str, Any] = {}
    if reference_image is not None and Path(reference_image).is_file() and judge_provider is not None and jrep.get("status") != "INCONCLUSIVE":
        try:
            ref_cmp = providers.compare_reference_with(
                judge_provider,
                Path(reference_image),
                imgs,
                name,
                brief=comp_manifest.get("brief", ""),
                out_sheet=out_dir / "stage5_renders" / "ref_vs_render.png",
            )
            if ref_cmp.get("reference_match_score") is None and providers_path is not None:
                cur_m = getattr(judge_provider, "model", None)
                alt_j = pick_scaffold_vision_judge(
                    name, archetype, _pick_single_judge_image(imgs),
                    providers_path=providers_path,
                    exclude_models={cur_m} if cur_m else None,
                )
                if alt_j is not None:
                    alt_cmp = providers.compare_reference_with(
                        alt_j,
                        Path(reference_image),
                        imgs,
                        name,
                        brief=comp_manifest.get("brief", ""),
                        out_sheet=out_dir / "stage5_renders" / "ref_vs_render.png",
                    )
                    if alt_cmp.get("reference_match_score") is not None:
                        ref_cmp = alt_cmp
                        judge_provider = alt_j
        except Exception:  # noqa: BLE001
            ref_cmp = {}
        if ref_cmp:
            report["reference_comparison"] = ref_cmp

    ref_match_score = ref_cmp.get("reference_match_score") if isinstance(ref_cmp, dict) else None
    ref_same_subject = ref_cmp.get("same_subject_and_style") if isinstance(ref_cmp, dict) else None

    if jrep.get("status") == "INCONCLUSIVE":
        report["status"] = "advisory_no_judge"
        report["overall_score"] = None
        report["threshold_passed"] = True
    else:
        ov = compute_stage5_overall_score(
            passed=passed,
            total=total,
            aesthetic_score=report.get("aesthetic_score"),
            silhouette_match=report.get("silhouette_match"),
            critic_score=critic_score,
            reference_match=ref_match_score,
            same_subject_and_style=ref_same_subject,
        )
        report["overall_score"] = ov
        report["threshold_passed"] = ov >= float(min_overall_score)
        if not missed and total > 0 and ov >= float(min_overall_score):
            report["status"] = "pass"
        elif ov < float(min_overall_score):
            report["status"] = "fail_below_threshold"
        else:
            report["status"] = "partial"
        _fg_m = report.get("fg_reference_metrics") if isinstance(report.get("fg_reference_metrics"), dict) else {}
        _fg_iou = _as_float(_fg_m.get("fg_silhouette_iou"), -1.0)
        _fg_aspect = _as_float(_fg_m.get("aspect_match"), -1.0)
        _fg_sim = _as_float(_fg_m.get("fg_similarity_score_0_100"), -1.0)
        _fg_bad_geom = (
            (0.0 <= _fg_iou < 0.50)
            or (0.0 <= _fg_aspect < 0.72)
            or (0.0 <= _fg_sim < 45.0)
        )
        _fg_mismatch_sev = (
            explicit_reference
            and bool(_fg_m)
            and (
                (_fg_bad_geom and (ref_match_score is None or float(ref_match_score) < 75.0 or (0.0 <= _fg_aspect < 0.88)))
                or (ref_match_score is not None and float(ref_match_score) < 70.0 and bool((ref_cmp or {}).get("mismatches")) and (0.0 <= _fg_iou < 0.55 or 0.0 <= _fg_sim < 55.0))
            )
        )
        if explicit_reference and ((ref_match_score is not None and (float(ref_match_score) < 50.0 or ref_same_subject is False)) or _fg_mismatch_sev):
            report["threshold_passed"] = False
            report["status"] = "fail_reference_mismatch"
            if _fg_mismatch_sev and report.get("overall_score") is not None:
                report["overall_score"] = min(float(report["overall_score"]), 48.0)
    _sil_num = _as_float(report.get("silhouette_match"), 100.0)
    _perc_low = str(report.get("perceived_subject") or "").lower()
    if (
        total > 0
        and _perc_low
        and _sil_num < 45.0
        and any(w in _perc_low for w in ("cylinder stack", "stack of cylinders", "totem", "blocks", "cubes", "primitive boxes"))
        and not any(w in f"{name} {comp_manifest.get('brief', '')}".lower() for w in ("totem", "stack", "block", "cube", "minecraft", "voxel"))
    ):
        report["threshold_passed"] = False
        report["status"] = "fail_below_threshold"
        report["overall_score"] = min(float(report.get("overall_score") or 40.0), 38.0)

    handoff: list[str] = []
    for m in missed:
        handoff.append(f"[Stage-5 missed {m['category']} checkpoint '{m['id']}'] {m['question']} (got '{m['got']}')")
    for rm in ((ref_cmp.get("mismatches") or []) if isinstance(ref_cmp, dict) else [])[:4]:
        msg = f"[Stage-5 reference mismatch] {rm}"
        if msg not in handoff:
            handoff.append(msg)
        missed.append({
            "id": "reference_fidelity",
            "category": "silhouette",
            "view": "three_quarter",
            "question": f"Match reference image: {rm}",
            "want": "yes",
            "got": "no",
            "ok": False,
            "why": str(ref_cmp.get("summary") or rm),
        })
    _fg_m_h = report.get("fg_reference_metrics") if isinstance(report.get("fg_reference_metrics"), dict) else {}
    _fg_iou_h = _as_float(_fg_m_h.get("fg_silhouette_iou"), -1.0)
    _fg_aspect_h = _as_float(_fg_m_h.get("aspect_match"), -1.0)
    _fg_sim_h = _as_float(_fg_m_h.get("fg_similarity_score_0_100"), -1.0)
    if report.get("status") == "fail_reference_mismatch" and (
        0.0 <= _fg_iou_h < 0.55 or 0.0 <= _fg_aspect_h < 0.85 or 0.0 <= _fg_sim_h < 55.0
    ):
        _fg_msg = (
            f"[Stage-5 deterministic reference mismatch] foreground silhouette IoU={_fg_iou_h:.3f}"
            + (f", aspect_match={_fg_aspect_h:.3f}" if _fg_aspect_h >= 0.0 else "")
            + (f", fg_sim={_fg_sim_h:.1f}" if _fg_sim_h >= 0.0 else "")
            + "; reconstruct mesh proportions and project sharp front UV"
        )
        if _fg_msg not in handoff:
            handoff.append(_fg_msg)
        if not any(m.get("id") == "reference_fidelity" for m in missed):
            missed.append({
                "id": "reference_fidelity",
                "category": "silhouette",
                "view": "front",
                "question": "Match reference foreground silhouette & aspect ratio",
                "want": "yes",
                "got": "no",
                "ok": False,
                "why": _fg_msg,
            })
    for g in report["guidance"][:3]:
        if g not in handoff:
            handoff.append(f"[Stage-5 vision guidance] {g}")
    report["handoff_directives"] = handoff[:8]
    return report, judge_provider


def _extract_failure_lessons(name: str, comp_report: dict[str, Any], stage_log: dict[str, Any]) -> list[str]:
    """Build crisp, actionable lessons from a low-scoring (< 50) generation so retry and future runs learn."""
    lessons: list[str] = []
    ov = comp_report.get("overall_score")
    perceived = str(comp_report.get("perceived_subject") or "").strip()
    if perceived:
        lessons.append(
            f"Previous attempt for {name} scored {ov}/100 and looked like '{perceived}' instead of {name} — "
            "rebuild core silhouette proportions, posture, and signature landmarks cleanly."
        )
    for m in (comp_report.get("missed_points") or [])[:5]:
        cat = str(m.get("category") or "silhouette")
        q = str(m.get("question") or "").strip()
        if q:
            lessons.append(f"Fix missed {cat} requirement: {q[:180]}")
    ref_cmp = comp_report.get("reference_comparison") or {}
    for rm in (ref_cmp.get("mismatches") or [])[:3]:
        rms = str(rm).strip()
        if rms:
            lessons.append(f"Fix reference image mismatch: {rms[:180]}")
    for g in (comp_report.get("guidance") or [])[:4]:
        gs = str(g).strip()
        if gs:
            lessons.append(f"Vision critique: {gs[:180]}")
    if not lessons:
        lessons.append(
            f"Previous attempt for {name} scored {ov}/100 (<50); keep bilateral symmetry, clear limb separation, "
            "accurate silhouette proportions, and distinct skin/tone material contrast."
        )
    return lessons[:8]


def _companion_neural_blueprint(name: str, slug: str, out_dir: Path, brief: str = "") -> dict[str, Any]:
    """Build a minimal Z-up companion `blueprint.yml` matching `assets/neural_full.glb` bounds."""
    lo, hi = [-0.4, -0.4, 0.0], [0.4, 0.4, 1.1]
    nf_p = out_dir / "assets" / "neural_full.glb"
    if nf_p.is_file():
        try:
            import hybrid_front as _hf
            import numpy as _np

            gltf, bin_bytes, _ = _hf.load_glb_raw(nf_p)
            pts_list = []
            for m in (gltf.get("meshes") or []):
                for pr in (m.get("primitives") or []):
                    pidx = (pr.get("attributes") or {}).get("POSITION")
                    if pidx is not None:
                        pts_list.append(_hf._read_accessor(gltf, bin_bytes, int(pidx)))
            if pts_list:
                pts = _np.vstack(pts_list)
                lo = [
                    round(float(pts[:, 0].min()), 3),
                    round(float(-pts[:, 2].max()), 3),
                    round(float(pts[:, 1].min()), 3),
                ]
                hi = [
                    round(float(pts[:, 0].max()), 3),
                    round(float(-pts[:, 2].min()), 3),
                    round(float(pts[:, 1].max()), 3),
                ]
        except Exception:  # noqa: BLE001
            pass
    sx = max(0.15, round(hi[0] - lo[0], 3))
    sy = max(0.15, round(hi[1] - lo[1], 3))
    sz = max(0.20, round(hi[2] - lo[2], 3))
    cx = round(0.5 * (lo[0] + hi[0]), 3)
    cy = round(0.5 * (lo[1] + hi[1]), 3)
    cz = round(max(0.0, lo[2]) + 0.5 * sz, 3)
    return {
        "version": 1,
        "asset": {
            "name": slug,
            "display_name": name,
            "ground_z": 0.0,
            "units": "m",
            "scale": 1.0,
            "notes": f"Companion manifest wrapper for neural_full_glb ({brief[:80]})" if brief else "Companion manifest wrapper for neural_full_glb",
        },
        "materials": {
            "neural_pbr": {"base_color": [0.7, 0.68, 0.64], "roughness": 0.72, "metallic": 0.05},
        },
        "parts": [
            {
                "name": "neural_sculpt_bounds",
                "kind": "box",
                "material": "neural_pbr",
                "at": [cx, cy, cz],
                "size": [sx, sy, sz],
                "rot": [0.0, 0.0, 0.0],
                "subdiv_levels": 0,
            }
        ],
    }


def _run_five_stage_once(
    name: str,
    slug: str,
    archetype: str,
    out_dir: Path,
    *,
    brief: str,
    ordered_attempts: list[Any],
    remote_ms: list[Any],
    skill_lessons: str,
    providers_path: Path | None,
    repo_root: Path,
    verify_gate: bool,
    max_repairs: int,
    min_overall_score: float,
    judge_provider: Any | None = None,
    reference_image: Path | None = None,
    explicit_reference: bool = False,
    tri_budget: int | None = None,
    assembly_line: bool = False,
    neural_full_mode: bool = False,
    prior_match: dict[str, Any] | None = None,
    extracted_3d_prior: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], Any | None]:
    """Run one complete pass of Stages 1 -> 2 -> 3 -> 4 -> 5 (+ targeted Stage-5 repair)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_log: dict[str, Any] = {}
    assembly_station_results: list[dict[str, Any]] = []

    # STAGE 1: Visual Understanding & Saved Design Spec
    ref_visual_reading = ""
    has_real_provider_s1 = any(getattr(m, "provider", None) is not None for m in ordered_attempts)
    _has_ref = bool(reference_image is not None and Path(reference_image).is_file())
    _active_neural_full = bool(neural_full_mode and (out_dir / "assets" / "neural_full.glb").is_file())
    active_brief_s1 = brief
    if _has_ref and (has_real_provider_s1 or judge_provider is not None):
        ref_visual_reading, judge_provider = _inspect_reference_image_with_vlm(
            name, archetype, Path(reference_image),
            brief=brief, providers_path=providers_path, judge_provider=judge_provider,
        )
        if ref_visual_reading:
            print(f"[scaffold:{slug}] stage-1 VLM read reference image: {ref_visual_reading[:160]}")
            active_brief_s1 = f"{brief.strip()} [Reference visual reading: {ref_visual_reading}]".strip() if brief.strip() else f"[Reference visual reading: {ref_visual_reading}]"

    def _is_plan_complete(p: dict[str, Any] | None) -> bool:
        if not isinstance(p, dict):
            return False
        if not (p.get("saved_points") or p.get("judge_questions")):
            return False
        sp = p.get("structural_parts") or []
        if archetype == "biped" and not _has_ref and len(sp) >= 6:
            if not any(_HEAD_NECK_RE.search(str(item.get("part") or "")) for item in sp if isinstance(item, dict)):
                return False
        return True

    skeleton_plan: dict[str, Any] | None = None
    fallback_plan: dict[str, Any] | None = None
    if _active_neural_full and _has_ref:
        # Image-to-3D neural GLB already reconstructs the exact subject from `reference_image`;
        # skip Stage-1 procedural skeleton planning LLMs so we never invent unshown body parts.
        if ref_visual_reading:
            skeleton_plan = {"skeleton_summary": ref_visual_reading}
        print(f"[scaffold:{slug}] stage-1 direct reference mode (skipping procedural skeleton planner for neural image-to-3D)")
    else:
        reasoning_remote = _rank_reasoning_models(remote_ms) if remote_ms else _rank_reasoning_models(ordered_attempts)
        plan_candidates = reasoning_remote[:2] if reasoning_remote else ordered_attempts[:1]
        for idx_pc, plan_model in enumerate(plan_candidates):
            mname = getattr(plan_model, "model", None) or getattr(plan_model, "id", "model")
            print(f"[scaffold:{slug}] stage-1 visual understanding & design spec via {mname}...")
            cand_plan = plan_asset_skeleton(
                name, archetype, plan_model,
                brief=active_brief_s1,
                reference_visual_reading=ref_visual_reading,
                formatter_models=ordered_attempts,
                has_reference=_has_ref,
            )
            if cand_plan is None:
                continue
            if _is_plan_complete(cand_plan) or idx_pc == len(plan_candidates) - 1:
                skeleton_plan = cand_plan
                break
            print(f"[scaffold:{slug}] stage-1 plan via {mname} was truncated/incomplete; trying next candidate...")
            if fallback_plan is None:
                fallback_plan = cand_plan
        if skeleton_plan is None:
            skeleton_plan = fallback_plan
    design_spec = build_design_spec(
        name, slug, archetype, skeleton_plan,
        brief=active_brief_s1,
        has_reference=_has_ref,
        explicit_reference=explicit_reference,
        reference_visual_reading=ref_visual_reading,
    )
    if ref_visual_reading:
        design_spec.setdefault("visual_understanding", {})["reference_visual_reading"] = ref_visual_reading
    _active_prior = extracted_3d_prior
    if _active_prior is None and _active_neural_full and (out_dir / "assets" / "neural_full.glb").is_file():
        try:
            _active_prior = skill_3d_memory.extract_glb_3d_prior(
                out_dir / "assets" / "neural_full.glb", name=name, archetype=archetype, brief=brief,
            )
        except Exception:  # noqa: BLE001
            _active_prior = None
    _apply_3d_prior_to_design_spec(
        design_spec,
        prior=_active_prior,
        prior_match=(None if (_active_neural_full and _has_ref) else prior_match),
    )
    spec_path = save_design_spec(out_dir, design_spec)
    print(
        f"[scaffold:{slug}] stage-1 design_spec.yml saved: "
        f"{len(design_spec.get('skeleton_landmarks') or [])} landmark(s), "
        f"{len(design_spec.get('saved_points') or [])} saved visual checkpoint(s)"
    )
    stage_log["stage1_design_spec"] = {
        "file": str(spec_path),
        "landmarks": len(design_spec.get("skeleton_landmarks") or []),
        "saved_points": len(design_spec.get("saved_points") or []),
        **({"mode": "reference_direct_bypassed_skeleton_llm"} if (_active_neural_full and _has_ref) else {}),
    }

    # Build active cloud-first pool so we never downgrade to slow local CPU VLM while cloud LLMs are alive!
    cloud_pool = [
        m for m in ordered_attempts
        if getattr(m, "provider", None) and providers.judge_vision.is_remote_endpoint(m.provider.base_url)
    ]
    local_pool = [m for m in ordered_attempts if m not in cloud_pool]
    active_pool = cloud_pool if cloud_pool else ordered_attempts

    custom_qs = [
        {"id": sp["id"], "view": sp.get("view", "three_quarter"), "q": sp["q"], "want": sp.get("want", "yes")}
        for sp in (design_spec.get("saved_points") or []) if isinstance(sp, dict) and sp.get("q")
    ]
    approved_skeleton: dict[str, Any] | None = None
    stage3_bp: dict[str, Any] | None = None
    stage3_critic_score = 100.0
    if _active_neural_full:
        companion_bp = _companion_neural_blueprint(name, slug, out_dir, brief=brief)
        eff_nf_budget = max(int(tri_budget or 16000), 16000)
        write_scaffold_files(
            out_dir,
            name=name,
            slug=slug,
            archetype=archetype,
            blueprint=companion_bp,
            brief=brief,
            custom_questions=custom_qs,
            design_spec_file="design_spec.yml",
            tri_budget=eff_nf_budget,
            strict_reference_scope=bool(explicit_reference or ref_visual_reading.strip()),
            reference_explicit=(bool(explicit_reference) if _has_ref else None),
        )
        ok_nf, vmsg_nf, det_nf = verify_scaffold_dir(
            out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True,
        )
        approved_skeleton = companion_bp
        stage4_bp = yaml.safe_load((out_dir / "blueprint.yml").read_text(encoding="utf-8")) or companion_bp
        try:
            stage3_critic_score = float(((det_nf or {}).get("critic") or {}).get("score_0_100", 100.0))
        except (TypeError, ValueError):
            stage3_critic_score = 100.0
        coord_audit_rep: dict[str, Any] = {}
        stage_log["neural_full_asset"] = {
            "status": "ok" if ok_nf else "verify_note",
            "verify_ok": ok_nf,
            "verify_msg": vmsg_nf,
            "critic_score": stage3_critic_score,
            "file": "assets/neural_full.glb",
        }
        stage_log["stage2_skeleton"] = {"status": "bypassed_for_neural_full"}
        stage_log["stage3_mesh_cover"] = {"status": "bypassed_for_neural_full"}
        stage_log["stage4_skin_tone"] = {"status": "bypassed_for_neural_full"}
        print(
            f"[scaffold:{slug}] full neural PBR GLB staged (critic={stage3_critic_score:.1f}, verify={'ok' if ok_nf else vmsg_nf[:120]}) -> entering Stage 5 reference comparison"
        )
    else:
        if assembly_line:

            try:
                import assembly_line as asm_mod

                asm_res = asm_mod.run_assembly_line(
                    name=name,
                    slug=slug,
                    archetype=archetype,
                    brief=active_brief_s1,
                    design_spec=design_spec,
                    skill_lessons=skill_lessons,
                    ordered_attempts=ordered_attempts,
                    active_pool=active_pool,
                    local_pool=local_pool,
                    repo_root=repo_root,
                    tri_budget=tri_budget,
                    max_station_tries=max(2, min(4, 1 + int(max_repairs))),
                )
                asm_bp = asm_res.get("blueprint")
                if isinstance(asm_bp, dict) and (asm_res.get("ok") or asm_res.get("partial_usable")):
                    (out_dir / "skeleton_blueprint.yml").write_text(
                        yaml.safe_dump(asm_bp, sort_keys=False, allow_unicode=True),
                        encoding="utf-8",
                    )
                    write_scaffold_files(
                        out_dir, name=name, slug=slug, archetype=archetype, blueprint=asm_bp,
                        brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                    )
                    ok_asm, vmsg_asm, det_asm = verify_scaffold_dir(
                        out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True,
                    )
                    if ok_asm:
                        approved_skeleton = asm_bp
                        stage3_bp = yaml.safe_load((out_dir / "blueprint.yml").read_text(encoding="utf-8")) or asm_bp
                        try:
                            stage3_critic_score = float(((det_asm or {}).get("critic") or {}).get("score_0_100", 100.0))
                        except (TypeError, ValueError):
                            stage3_critic_score = 100.0
                        assembly_station_results = list(asm_res.get("station_results") or [])
                        stage_log["assembly_line"] = {
                            "passed_stations": asm_res.get("passed"),
                            "total_stations": asm_res.get("total"),
                            "failed_stations": asm_res.get("failed_stations") or [],
                            "repair_log": asm_res.get("repair_log") or [],
                        }
                        stage_log["stage2_skeleton"] = {
                            "status": "assembly_line_approved",
                            "parts": len(approved_skeleton.get("parts") or []),
                        }
                        stage_log["stage3_mesh_cover"] = {
                            "status": "assembly_line_passed",
                            "parts": len(stage3_bp.get("parts") or []),
                        }
                        print(
                            f"[scaffold:{slug}] ASSEMBLY LINE PASSED ({asm_res.get('passed')}/{asm_res.get('total')} stations, "
                            f"{len(stage3_bp.get('parts') or [])} parts, critic={stage3_critic_score:.1f}) -> entering Stage 4/5"
                        )
                    else:
                        print(f"[scaffold:{slug}] assembly-line verify note ({vmsg_asm[:180]}); continuing to Stage 2/3")
                else:
                    print(
                        f"[scaffold:{slug}] assembly-line partial/incomplete "
                        f"({asm_res.get('passed', 0)}/{asm_res.get('total', 0)}, failed={asm_res.get('failed_stations')}); "
                        "continuing to classic Stage 2/3"
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"[scaffold:{slug}] assembly-line error ({type(exc).__name__}: {str(exc)[:180]}); continuing to Stage 2/3")

        # STAGE 2: Bare Skeleton Build & Full End-to-End Review Gate (with immediate Surgical LLM Repair)
        skel_tries = max(2, min(4, 1 + int(max_repairs)))
        skel_last_err = ""
        skel_last_yaml = ""
        skel_attempts: list[dict[str, Any]] = []
        repair_history: list[dict[str, Any]] = []
        consec_unreachable_s2 = 0
        def _healthy_pool(cands: list[Any], fallback: list[Any] | None = None) -> list[Any]:
            h_fn = getattr(providers, "is_model_healthy", lambda _m: True)
            ok = [m for m in cands if h_fn(m)]
            if ok:
                return ok
            if fallback:
                fb = [m for m in fallback if h_fn(m)]
                if fb:
                    return fb
            return list(cands)

        best_structural_skeleton: tuple[int, int, dict[str, Any], dict[str, Any]] | None = None

        def _record_clean_structure(cand_bp: dict[str, Any], det: dict[str, Any] | None) -> None:
            nonlocal best_structural_skeleton
            if not isinstance(det, dict) or det.get("skeleton_audit") or not det.get("skeleton_renders"):
                return
            critic = det.get("skeleton_critic")
            if isinstance(critic, dict):
                bad_c = [
                    f for f in (critic.get("findings") or [])
                    if isinstance(f, dict) and str(f.get("severity") or "").lower() in ("critical", "major")
                ]
                if bad_c:
                    return
            vrep = det.get("skeleton_vision_judge") if isinstance(det.get("skeleton_vision_judge"), dict) else {}
            vchecks = vrep.get("checks") or []
            vpass = sum(1 for c in vchecks if isinstance(c, dict) and c.get("ok"))
            score_key = (vpass, len(cand_bp.get("parts") or []))
            if best_structural_skeleton is None or score_key > best_structural_skeleton[:2]:
                best_structural_skeleton = (score_key[0], score_key[1], json.loads(json.dumps(cand_bp)), det)

        reasoning_skel_pool = _rank_reasoning_models(active_pool)
        for attempt in (range(skel_tries) if approved_skeleton is None else ()):
            healthy_cloud = _healthy_pool(reasoning_skel_pool)
            # Only stay on active_pool if at least one cloud model is still healthy
            cloud_alive = [m for m in active_pool if getattr(providers, "is_model_healthy", lambda _m: True)(m)]
            use_pool = local_pool if ((consec_unreachable_s2 >= len(active_pool) or not cloud_alive) and local_pool) else healthy_cloud
            model = use_pool[attempt % len(use_pool)]
            mname = getattr(model, "model", None) or getattr(model, "id", "model")
            is_local = bool(getattr(model, "provider", None) and not providers.judge_vision.is_remote_endpoint(model.provider.base_url))
            print(f"[scaffold:{slug}] stage-2 skeleton attempt {attempt + 1}/{skel_tries} via {mname}{' [local-compact]' if is_local else ''}")
            sprompt = build_skeleton_prompt(
                name, archetype, design_spec,
                previous_yaml=skel_last_yaml, repair_error=skel_last_err, tri_budget=tri_budget, compact=is_local,
            )
            sbp, sstatus, sraw_fb = _invoke_blueprint_with_rescue(
                model, SKELETON_SYSTEM, sprompt,
                name=f"{name} skeleton", archetype=archetype,
                formatter_models=ordered_attempts,
                context_label=f"stage2:{slug}",
                is_local_cpu=is_local,
            )
            if sbp is None:
                if "model unreachable" in sstatus.lower():
                    consec_unreachable_s2 += 1
                skel_last_err = sstatus
                if sraw_fb:
                    skel_last_yaml = sraw_fb
                skel_attempts.append({"attempt": attempt + 1, "model": mname, "error": skel_last_err})
                print(f"[scaffold:{slug}] stage-2 rejected: {skel_last_err}")
                continue
            consec_unreachable_s2 = 0
            ok, vmsg, sdet, judge_provider = review_skeleton_end_to_end(
                sbp, out_dir, design_spec,
                name=name, archetype=archetype, repo_root=repo_root,
                providers_path=providers_path, judge_provider=judge_provider,
            )
            if not ok:
                _record_clean_structure(sbp, sdet)
                print(f"[scaffold:{slug}] stage-2 review failed: {vmsg}")
                audit_findings = list((sdet or {}).get("skeleton_audit") or [])
                # 1) DETERMINISTIC SURGICAL REPAIR. The audit already computed the exact numeric
                #    fix for each finding, so apply it to the flagged part and re-audit instead of
                #    discarding a blueprint that is 99% right. Every approved part survives.
                if audit_findings:
                    from surgical_repair import repair_blueprint, summarize_repair_log
                    det_bp, det_log, det_status = repair_blueprint(sbp, max_rounds=4)
                    det_log_text = summarize_repair_log(det_log)
                    repair_history.extend(det_log)
                    if det_status == "clean":
                        ok_det, vmsg_det, sdet_det, judge_provider = review_skeleton_end_to_end(
                            det_bp, out_dir, design_spec,
                            name=name, archetype=archetype, repo_root=repo_root,
                            providers_path=providers_path, judge_provider=judge_provider,
                        )
                        if ok_det:
                            approved_skeleton = det_bp
                            skel_attempts.append({
                                "attempt": attempt + 1, "model": f"{mname}+deterministic-repair",
                                "status": "ok", "details": sdet_det, "repair": det_log,
                            })
                            print(
                                f"[scaffold:{slug}] stage-2 SKELETON APPROVED after deterministic surgical repair: "
                                f"{len(det_bp.get('parts') or [])} structural block(s) [{det_log_text}]"
                            )
                            break
                        print(
                            f"[scaffold:{slug}] stage-2 deterministic repair cleared the audit but the full "
                            f"review still failed: {vmsg_det}"
                        )
                        _record_clean_structure(det_bp, sdet_det)
                        sbp, vmsg, sdet = det_bp, vmsg_det, sdet_det
                        audit_findings = list((sdet or {}).get("skeleton_audit") or [])
                    else:
                        # The deterministic repairs could not clear every finding, but the ones
                        # that did work are kept: the LLM repair continues from this blueprint.
                        print(
                            f"[scaffold:{slug}] stage-2 deterministic surgical repair could not clear the "
                            f"audit ({det_status}): {det_log_text} -> escalating to LLM repair"
                        )
                        sbp = det_bp
                        audit_findings = list(audit_blueprint_structure(sbp))
                # 2) VISION MODEL + CRITIC IMPROVEMENT: let VLM inspect rendered skeleton PNGs + critic first.
                v_sbp, v_snote = vision_improve_blueprint_with_critic(
                    sbp,
                    [Path(p) for p in ((sdet or {}).get("skeleton_renders") or []) if p],
                    name=f"{name} skeleton",
                    archetype=archetype,
                    judge_provider=judge_provider,
                    providers_path=providers_path,
                    critic_rep=(sdet or {}).get("skeleton_critic"),
                    audit_findings=audit_findings,
                    feedback_text=vmsg,
                    tri_budget=tri_budget,
                    formatter_models=ordered_attempts,
                )
                if v_sbp is not None:
                    ok_vs, vmsg_vs, sdet_vs, judge_provider = review_skeleton_end_to_end(
                        v_sbp, out_dir, design_spec,
                        name=name, archetype=archetype, repo_root=repo_root,
                        providers_path=providers_path, judge_provider=judge_provider,
                    )
                    if ok_vs:
                        approved_skeleton = v_sbp
                        skel_attempts.append({"attempt": attempt + 1, "model": f"{mname}+{v_snote}", "status": "ok", "details": sdet_vs})
                        print(f"[scaffold:{slug}] stage-2 SKELETON APPROVED after Vision+Critic improve ({v_snote}): {len(v_sbp.get('parts') or [])} part(s)")
                        break
                    _record_clean_structure(v_sbp, sdet_vs)
                    sbp, vmsg = v_sbp, vmsg_vs
                    audit_findings = list((sdet_vs or {}).get("skeleton_audit") or [])
                # 3) TEXT SURGICAL REPAIR: only for any findings still open.
                repair_order = _healthy_pool([m for m in reasoning_skel_pool if m is not model] + [model], local_pool + active_pool)
                rep_bp, rep_note = _surgical_llm_repair_blueprint(
                    sbp, vmsg,
                    name=f"{name} skeleton", archetype=archetype,
                    repair_models=repair_order,
                    formatter_models=ordered_attempts,
                    stage_label="stage-2",
                    critic_rep=(sdet or {}).get("skeleton_critic"),
                    audit_findings=audit_findings,
                )
                if rep_bp is not None:
                    ok_rep, vmsg_rep, sdet_rep, judge_provider = review_skeleton_end_to_end(
                        rep_bp, out_dir, design_spec,
                        name=name, archetype=archetype, repo_root=repo_root,
                        providers_path=providers_path, judge_provider=judge_provider,
                    )
                    if ok_rep:
                        approved_skeleton = rep_bp
                        skel_attempts.append({"attempt": attempt + 1, "model": f"{mname}+{rep_note}", "status": "ok", "details": sdet_rep})
                        print(f"[scaffold:{slug}] stage-2 SKELETON APPROVED after surgical LLM repair ({rep_note}): {len(rep_bp.get('parts') or [])} structural block(s)")
                        break
                    print(f"[scaffold:{slug}] stage-2 surgical repair still failed: {vmsg_rep}")
                    _record_clean_structure(rep_bp, sdet_rep)
                    sbp, vmsg = rep_bp, vmsg_rep
                skel_last_err = vmsg
                skel_last_yaml = yaml.safe_dump(sbp, sort_keys=False, allow_unicode=True)
                skel_attempts.append({"attempt": attempt + 1, "model": mname, "error": vmsg})
                continue
            approved_skeleton = sbp
            skel_attempts.append({"attempt": attempt + 1, "model": mname, "status": "ok", "details": sdet})
            print(f"[scaffold:{slug}] stage-2 SKELETON APPROVED on attempt {attempt + 1}: {len(sbp.get('parts') or [])} structural block(s)")
            break

        if approved_skeleton is None and best_structural_skeleton is not None:
            _vp, _nparts, fb_bp, fb_det = best_structural_skeleton
            approved_skeleton = fb_bp
            skel_attempts.append({
                "attempt": skel_tries,
                "model": "structural-critic-fallback",
                "status": "ok_with_vision_warning",
                "details": fb_det,
                "warning": skel_last_err,
            })
            print(
                f"[scaffold:{slug}] WARNING: stage-2 vision checks did not pass after {skel_tries} attempt(s); "
                f"proceeding with best audit-clean & critic-clean skeleton ({_nparts} part(s)) into Stage 3 mesh cover"
            )
        elif approved_skeleton is None and isinstance(prior_match, dict) and prior_match.get("matched"):
            _syn = skill_3d_memory.synthesize_blueprint_from_skill_priors(
                name, brief, archetype=archetype, prior_match=prior_match, tri_budget=int(tri_budget or 8000),
            )
            _syn_bp = normalize_blueprint_dict(_syn["blueprint"], name=name, archetype=archetype)
            approved_skeleton = _syn_bp
            stage3_bp = _syn_bp
            stage4_bp = _syn_bp
            write_scaffold_files(
                out_dir, name=name, slug=slug, archetype=archetype, blueprint=_syn_bp,
                brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                tri_budget=tri_budget,
            )
            _ok_syn, _vmsg_syn, _det_syn = verify_scaffold_dir(
                out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True,
            )
            try:
                stage3_critic_score = float(((_det_syn or {}).get("critic") or {}).get("score_0_100", 85.0))
            except (TypeError, ValueError):
                stage3_critic_score = 85.0
            print(
                f"[scaffold:{slug}] stage-2/3 synthesized from learned 3D skill prior (`{prior_match.get('primary', {}).get('subject', '?')}`) "
                f"-> {len(_syn_bp.get('parts') or [])} part(s), critic={stage3_critic_score:.1f}"
            )
        elif approved_skeleton is None:
            repair_note = ""
            if repair_history:
                from surgical_repair import summarize_repair_log
                repair_note = f" | surgical repairs: {summarize_repair_log(repair_history)}"
            raise RuntimeError(
                f"stage-2 bare skeleton failed review for '{name}' after {skel_tries} attempt(s): "
                f"{skel_last_err}{repair_note}"
            )
        if stage3_bp is None:
            (out_dir / "skeleton_blueprint.yml").write_text(
                yaml.safe_dump(approved_skeleton, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            stage_log["stage2_skeleton"] = {
                "status": "approved",
                "parts": len(approved_skeleton.get("parts") or []),
                "attempts": skel_attempts,
                "surgical_repairs": repair_history,
            }

        # STAGE 3: Mesh Covering Pass Locked to Approved Skeleton
        mesh_tries = max(2, min(4, 1 + int(max_repairs)))
        mesh_last_err = ""
        mesh_last_yaml = ""
        mesh_attempts: list[dict[str, Any]] = []
        consec_unreachable_s3 = 0
        for attempt in (range(mesh_tries) if stage3_bp is None else ()):
            cloud_alive3 = [m for m in active_pool if getattr(providers, "is_model_healthy", lambda _m: True)(m)]
            use_pool = local_pool if ((consec_unreachable_s3 >= len(active_pool) or not cloud_alive3) and local_pool) else cloud_alive3
            model = use_pool[attempt % len(use_pool)]
            mname = getattr(model, "model", None) or getattr(model, "id", "model")
            is_local = bool(getattr(model, "provider", None) and not providers.judge_vision.is_remote_endpoint(model.provider.base_url))
            print(f"[scaffold:{slug}] stage-3 mesh cover attempt {attempt + 1}/{mesh_tries} via {mname}{' [local-compact]' if is_local else ''}")
            mprompt = build_mesh_cover_prompt(
                name, archetype, design_spec, approved_skeleton,
                skill_lessons=skill_lessons, previous_yaml=mesh_last_yaml,
                repair_error=mesh_last_err, compact=is_local,
                tri_budget=tri_budget,
            )
            mbp, mstatus, mraw_fb = _invoke_blueprint_with_rescue(
                model, MESH_COVER_SYSTEM, mprompt,
                name=name, archetype=archetype,
                formatter_models=ordered_attempts,
                context_label=f"stage3:{slug}",
                is_local_cpu=is_local,
            )
            if mbp is None:
                if "model unreachable" in mstatus.lower():
                    consec_unreachable_s3 += 1
                mesh_last_err = mstatus
                if mraw_fb:
                    mesh_last_yaml = mraw_fb
                mesh_attempts.append({"attempt": attempt + 1, "model": mname, "error": mesh_last_err})
                print(f"[scaffold:{slug}] stage-3 rejected: {mesh_last_err}")
                continue
            consec_unreachable_s3 = 0
            lock_issues = check_skeleton_anchor_lock(approved_skeleton, mbp)
            if lock_issues and attempt < mesh_tries - 1:
                lock_err = "stage-3 skeleton anchor drift: " + "; ".join(lock_issues)
                print(f"[scaffold:{slug}] {lock_err}")
                rep_bp, _rnote = _surgical_llm_repair_blueprint(
                    mbp, lock_err,
                    name=name, archetype=archetype,
                    repair_models=_healthy_pool([m for m in active_pool if m is not model] + [model], local_pool + active_pool),
                    formatter_models=ordered_attempts,
                    stage_label="stage-3",
                )
                if rep_bp is not None and not check_skeleton_anchor_lock(approved_skeleton, rep_bp):
                    mbp = rep_bp
                else:
                    mesh_last_err = lock_err
                    mesh_last_yaml = yaml.safe_dump(mbp, sort_keys=False, allow_unicode=True)
                    mesh_attempts.append({"attempt": attempt + 1, "model": mname, "error": lock_err})
                    continue
            write_scaffold_files(
                out_dir, name=name, slug=slug, archetype=archetype, blueprint=mbp,
                brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
            )
            ok, vmsg, mdet = verify_scaffold_dir(
                out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=(attempt >= mesh_tries - 1),
            )
            if not ok:
                print(f"[scaffold:{slug}] stage-3 verify failed: {vmsg}")
                rep_bp, rep_note = _surgical_llm_repair_blueprint(
                    mbp, vmsg,
                    name=name, archetype=archetype,
                    repair_models=[m for m in active_pool if m is not model] + [model],
                    formatter_models=ordered_attempts,
                    stage_label="stage-3",
                    critic_rep=(mdet or {}).get("critic"),
                )
                if rep_bp is not None:
                    write_scaffold_files(
                        out_dir, name=name, slug=slug, archetype=archetype, blueprint=rep_bp,
                        brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                    )
                    ok_rep, vmsg_rep, mdet_rep = verify_scaffold_dir(
                        out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=(attempt >= mesh_tries - 1),
                    )
                    if ok_rep:
                        ok, vmsg, mdet, mbp = ok_rep, vmsg_rep, mdet_rep, rep_bp
                        print(f"[scaffold:{slug}] stage-3 MESH COVER PASSED after surgical LLM repair ({rep_note})!")
                    else:
                        mbp, vmsg = rep_bp, vmsg_rep
                if not ok:
                    mesh_last_err = vmsg
                    mesh_last_yaml = yaml.safe_dump(mbp, sort_keys=False, allow_unicode=True)
                    mesh_attempts.append({"attempt": attempt + 1, "model": mname, "error": vmsg})
                    continue
            stage3_bp = yaml.safe_load((out_dir / "blueprint.yml").read_text(encoding="utf-8")) or mbp
            try:
                stage3_critic_score = float(((mdet or {}).get("critic") or {}).get("score_0_100", 100.0))
            except (TypeError, ValueError):
                stage3_critic_score = 100.0
            mesh_attempts.append({"attempt": attempt + 1, "model": mname, "status": "ok"})
            print(f"[scaffold:{slug}] stage-3 MESH COVER PASSED on attempt {attempt + 1}: {len(stage3_bp.get('parts') or [])} part(s)")
            break

        if stage3_bp is None:
            raise RuntimeError(f"stage-3 mesh cover failed for '{name}' after {mesh_tries} attempt(s): {mesh_last_err}")
        if "stage3_mesh_cover" not in stage_log:
            stage_log["stage3_mesh_cover"] = {"status": "passed", "parts": len(stage3_bp.get("parts") or []), "attempts": mesh_attempts}

        # STAGE 4: Dedicated Skin & Tone / PBR Material Pass (Geometry Preservation Guard)
        stage4_bp = enforce_character_readability_and_contrast(json.loads(json.dumps(stage3_bp)), name=name, archetype=archetype, brief=brief)
        stage4_note = "kept stage-3 materials (stage-4 model unavailable)"
        s4_pool = _healthy_pool(ordered_attempts)[:2]
        for s4_model in s4_pool:
            mname = getattr(s4_model, "model", None) or getattr(s4_model, "id", "model")
            is_local = bool(getattr(s4_model, "provider", None) and not providers.judge_vision.is_remote_endpoint(s4_model.provider.base_url))
            print(f"[scaffold:{slug}] stage-4 skin & tone polish via {mname}...")
            try:
                s4_prompt = build_skin_tone_prompt(name, archetype, design_spec, stage3_bp, tri_budget=tri_budget, compact=is_local)
                cand_bp, _cstatus, _ = _invoke_blueprint_with_rescue(
                    s4_model, SKIN_TONE_SYSTEM, s4_prompt,
                    name=name, archetype=archetype,
                    formatter_models=ordered_attempts,
                    context_label=f"stage4:{slug}",
                    is_local_cpu=is_local,
                )
                if cand_bp is not None:
                    stage4_bp, _s4_ok, stage4_note = apply_skin_tone_with_geometry_guard(stage3_bp, cand_bp, name=name, archetype=archetype, preserve_geometry=bool(stage_log.get('assembly_line')))
                    print(f"[scaffold:{slug}] stage-4 SKIN & TONE COMPLETE: {stage4_note}")
                    break
                stage4_note = f"stage-4 fallback ({mname}): {_cstatus[:120]}"
            except Exception as e:  # noqa: BLE001
                stage4_note = f"stage-4 fallback ({mname}): {str(e)[:120]}"
        stage4_bp = _boost_organic_8k_smoothness(stage4_bp, name=name, brief=brief, tri_budget=tri_budget)
        write_scaffold_files(
            out_dir, name=name, slug=slug, archetype=archetype, blueprint=stage4_bp,
            brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
        )
        ok4, vmsg4, det4 = verify_scaffold_dir(out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True)
        if not ok4:
            stage4_bp = stage3_bp
            write_scaffold_files(
                out_dir, name=name, slug=slug, archetype=archetype, blueprint=stage3_bp,
                brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
            )
            verify_scaffold_dir(out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True)
            stage4_note = f"restored stage-3 after stage-4 verify error: {vmsg4[:140]}"
        else:
            try:
                stage3_critic_score = float(((det4 or {}).get("critic") or {}).get("score_0_100", stage3_critic_score))
            except (TypeError, ValueError):
                pass
        stage_log["stage4_skin_tone"] = {"note": stage4_note, "materials": len(stage4_bp.get("materials") or {})}

        # STAGE 4.5: Large-Model Coordinate Architect Audit (fixes coordinate/proportion disasters pre-render)
        coord_audit_rep: dict[str, Any] = {}
        try:
            import coordinate_audit as _coord_audit
            _arch_pool = _healthy_pool(active_pool + ordered_attempts, ordered_attempts)
            coord_audit_rep = _coord_audit.audit_coordinates_with_architect(
                stage4_bp,
                name=name,
                archetype=archetype,
                brief=brief,
                models=_arch_pool,
                design_spec=design_spec,
                tri_budget=tri_budget,
            )
            _ca_score = int(coord_audit_rep.get("overall_coordinate_score") or 0)
            _ca_defs = coord_audit_rep.get("spatial_defects") or []
            _ca_miss = coord_audit_rep.get("missing_features") or []
            print(
                f"[scaffold:{slug}] coordinate architect ({coord_audit_rep.get('model')}): "
                f"score={_ca_score}/100, defects={len(_ca_defs)}, missing={_ca_miss}"
                + (f" ({coord_audit_rep.get('perceived_shape_from_coords')[:110]})" if coord_audit_rep.get("perceived_shape_from_coords") else "")
            )
            _needs_coord_fix = bool(
                _ca_miss
                or any(isinstance(d, dict) and str(d.get("severity") or "").lower() in ("critical", "major") for d in (coord_audit_rep.get("deterministic_flags") or []))
                or (coord_audit_rep.get("model") != "deterministic" and _ca_score < 72 and _ca_defs)
            )
            if _needs_coord_fix:
                _rep_m = _healthy_pool(active_pool + local_pool, ordered_attempts)[0]
                _rep_is_local = bool(getattr(_rep_m, "provider", None) and not providers.judge_vision.is_remote_endpoint(_rep_m.provider.base_url))
                _ca_block = _coord_audit.format_architect_prompt_block(coord_audit_rep, compact=_rep_is_local)
                _ca_prompt = build_mesh_cover_prompt(
                    name, archetype, design_spec, approved_skeleton,
                    skill_lessons=skill_lessons,
                    previous_yaml=yaml.safe_dump(stage4_bp, sort_keys=False, allow_unicode=True),
                    repair_error=_ca_block,
                    tri_budget=tri_budget,
                    compact=_rep_is_local,
                )
                _ca_bp, _ca_st, _ = _invoke_blueprint_with_rescue(
                    _rep_m, MESH_COVER_SYSTEM, _ca_prompt,
                    name=name, archetype=archetype,
                    formatter_models=ordered_attempts,
                    context_label=f"stage4_coord_fix:{slug}",
                    is_local_cpu=_rep_is_local,
                )
                if _ca_bp is not None:
                    import surgical_repair as _sr_ca
                    _ca_bp = _sr_ca.repair_blueprint(normalize_blueprint_dict(_ca_bp, name=name, archetype=archetype), max_rounds=6)[0]
                    _ca_bp = apply_skin_tone_with_geometry_guard(_ca_bp, stage4_bp, name=name, archetype=archetype, preserve_geometry=True)[0]
                    write_scaffold_files(
                        out_dir, name=name, slug=slug, archetype=archetype, blueprint=_ca_bp,
                        brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                    )
                    _ca_audit_errs = [
                        f for f in audit_blueprint_structure(_ca_bp)
                        if str(f.get("severity") or "").lower() in ("critical", "major")
                    ]
                    _ok_ca, _vmsg_ca, _det_ca = verify_scaffold_dir(out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True)
                    if _ok_ca and not _ca_audit_errs:
                        _ca_critic = float(((_det_ca or {}).get("critic") or {}).get("score_0_100", stage3_critic_score))
                        if _ca_critic >= stage3_critic_score - 5.0:
                            stage4_bp = _ca_bp
                            stage3_critic_score = max(stage3_critic_score, _ca_critic)
                            print(f"[scaffold:{slug}] coordinate architect repair ACCEPTED (critic={_ca_critic:.1f})")
                        else:
                            write_scaffold_files(
                                out_dir, name=name, slug=slug, archetype=archetype, blueprint=stage4_bp,
                                brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                            )
                    else:
                        write_scaffold_files(
                            out_dir, name=name, slug=slug, archetype=archetype, blueprint=stage4_bp,
                            brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                        )
            stage_log["coordinate_architect"] = {
                "model": coord_audit_rep.get("model"),
                "score": coord_audit_rep.get("overall_coordinate_score"),
                "missing_features": coord_audit_rep.get("missing_features"),
                "spatial_defects": len(coord_audit_rep.get("spatial_defects") or []),
            }
        except Exception:  # noqa: BLE001
            coord_audit_rep = {}

    # STAGE 5: Final Comparison vs. Stage-1 Saved Points + Targeted Auto-Repair
    final_bp = stage4_bp
    comp_report, judge_provider = compare_final_against_spec(
        out_dir, design_spec, name=name, archetype=archetype,
        repo_root=repo_root, providers_path=providers_path, judge_provider=judge_provider,
        critic_score=stage3_critic_score, min_overall_score=min_overall_score,
        reference_image=reference_image,
        explicit_reference=explicit_reference,
    )
    repairs_run: list[dict[str, Any]] = []

    if not _active_neural_full and comp_report.get("status") in ("partial", "fail_below_threshold", "fail_reference_mismatch") and comp_report.get("missed_points"):
        missed_pts = comp_report["missed_points"]
        print(
            f"[scaffold:{slug}] stage-5 comparison: {comp_report['passed']}/{comp_report['total']} saved points passed, "
            f"overall={comp_report.get('overall_score')}/100 "
            f"(perceived={comp_report.get('perceived_subject') or '?'}) -> running targeted auto-repair..."
        )
        only_skin = all(m.get("category") == "skin_tone" for m in missed_pts)
        miss_txt = "; ".join(f"[{m['category']}] {m['question']} (got {m['got']})" for m in missed_pts[:4])
        if comp_report.get("guidance"):
            miss_txt += " | Vision guidance: " + "; ".join(comp_report["guidance"][:3])
        if coord_audit_rep.get("coaching_directives"):
            miss_txt += " | Coordinate fixes: " + "; ".join(str(x) for x in coord_audit_rep["coaching_directives"][:3])
        rep_model = _healthy_pool(active_pool + local_pool, ordered_attempts)[0]
        mname = getattr(rep_model, "model", None) or getattr(rep_model, "id", "model")
        is_local = bool(getattr(rep_model, "provider", None) and not providers.judge_vision.is_remote_endpoint(rep_model.provider.base_url))
        try:
            rep_mode = "skin_tone" if only_skin else "mesh_cover"
            rbp = None
            if not only_skin and judge_provider is not None and comp_report.get("renders"):
                vr_bp, vr_note = vision_improve_blueprint_with_critic(
                    final_bp,
                    [Path(p) for p in (comp_report.get("renders") or []) if p],
                    name=name,
                    archetype=archetype,
                    judge_provider=judge_provider,
                    providers_path=providers_path,
                    feedback_text=miss_txt,
                    tri_budget=tri_budget,
                    formatter_models=ordered_attempts,
                )
                if vr_bp is not None:
                    import surgical_repair as _sr
                    rbp = _sr.repair_blueprint(normalize_blueprint_dict(vr_bp, name=name, archetype=archetype), max_rounds=4)[0]
                    rbp = _boost_organic_8k_smoothness(rbp, name=name, brief=brief, tri_budget=tri_budget)
                    rep_mode = f"vision_critic:{vr_note}"
            if rbp is None and only_skin:
                rprompt = build_skin_tone_prompt(name, archetype, design_spec, final_bp, repair_error=miss_txt, tri_budget=tri_budget, compact=is_local)
                rbp, _rstatus, _ = _invoke_blueprint_with_rescue(
                    rep_model, SKIN_TONE_SYSTEM, rprompt,
                    name=name, archetype=archetype,
                    formatter_models=ordered_attempts,
                    context_label=f"stage5_skin:{slug}",
                    is_local_cpu=is_local,
                )
            elif assembly_station_results:
                import assembly_line as _asm_line
                asm_rbp, next_sr, rep_sids = _asm_line.repair_stations_for_feedback(
                    name=name, slug=slug, archetype=archetype, brief=brief,
                    design_spec=design_spec, station_results=assembly_station_results,
                    missed_points=missed_pts, guidance=comp_report.get("guidance") or [],
                    miss_summary=miss_txt, skill_lessons=skill_lessons,
                    ordered_attempts=ordered_attempts, active_pool=active_pool,
                    local_pool=local_pool, repo_root=repo_root,
                    tri_budget=tri_budget,
                )
                if asm_rbp is not None:
                    rbp = apply_skin_tone_with_geometry_guard(
                        asm_rbp, final_bp, name=name, archetype=archetype, preserve_geometry=True,
                    )[0]
                    assembly_station_results = next_sr
                    rep_mode = f"assembly_station:{','.join(rep_sids)}"
            if rbp is None and not only_skin:
                rprompt = build_mesh_cover_prompt(
                    name, archetype, design_spec, approved_skeleton,
                    skill_lessons=skill_lessons,
                    previous_yaml=yaml.safe_dump(final_bp, sort_keys=False, allow_unicode=True),
                    repair_error=miss_txt, compact=is_local,
                )
                rbp, _rstatus, _ = _invoke_blueprint_with_rescue(
                    rep_model, MESH_COVER_SYSTEM, rprompt,
                    name=name, archetype=archetype,
                    formatter_models=ordered_attempts,
                    context_label=f"stage5_mesh:{slug}",
                    is_local_cpu=is_local,
                )
                if rbp is not None:
                    import surgical_repair as _sr
                    rbp = _sr.repair_blueprint(normalize_blueprint_dict(rbp, name=name, archetype=archetype), max_rounds=4)[0]
            if rbp is not None:
                cand_bp = apply_skin_tone_with_geometry_guard(final_bp, rbp, name=name, archetype=archetype)[0] if only_skin else rbp
                write_scaffold_files(
                    out_dir, name=name, slug=slug, archetype=archetype, blueprint=cand_bp,
                    brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                )
                ok_r, _vmsg_r, det_r = verify_scaffold_dir(out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True)
                if ok_r:
                    try:
                        rep_critic = float(((det_r or {}).get("critic") or {}).get("score_0_100", stage3_critic_score))
                    except (TypeError, ValueError):
                        rep_critic = stage3_critic_score
                    comp2, judge_provider = compare_final_against_spec(
                        out_dir, design_spec, name=name, archetype=archetype,
                        repo_root=repo_root, providers_path=providers_path, judge_provider=judge_provider,
                        critic_score=rep_critic, min_overall_score=min_overall_score,
                        reference_image=reference_image,
                        explicit_reference=explicit_reference,
                    )
                    ov_old = comp_report.get("overall_score") if comp_report.get("overall_score") is not None else -1.0
                    ov_new = comp2.get("overall_score") if comp2.get("overall_score") is not None else -1.0
                    if comp2.get("passed", 0) >= comp_report.get("passed", 0) and ov_new >= ov_old:
                        final_bp = yaml.safe_load((out_dir / "blueprint.yml").read_text(encoding="utf-8")) or cand_bp
                        comp_report = comp2
                        repairs_run.append({
                            "mode": rep_mode,
                            "model": mname,
                            "accepted": True,
                            "score": f"{comp2['passed']}/{comp2['total']}",
                            "overall_score": comp2.get("overall_score"),
                        })
                    else:
                        write_scaffold_files(
                            out_dir, name=name, slug=slug, archetype=archetype, blueprint=final_bp,
                            brief=brief, custom_questions=custom_qs, design_spec_file="design_spec.yml",
                        )
                        verify_scaffold_dir(out_dir, repo_root=repo_root, verify_gate=False, allow_major_warnings=True)
                        repairs_run.append({
                            "mode": rep_mode,
                            "model": mname,
                            "accepted": False,
                            "score": f"{comp2['passed']}/{comp2['total']}",
                            "overall_score": comp2.get("overall_score"),
                        })
        except Exception as e:  # noqa: BLE001
            repairs_run.append({"error": str(e)[:160]})

    comp_report["repairs_run"] = repairs_run
    stage_log["stage5_comparison"] = comp_report
    return design_spec, approved_skeleton, final_bp, comp_report, stage_log, judge_provider


def _archive_and_clean_failed_scaffold(
    out_dir: Path,
    *,
    slug: str,
    design_spec: dict[str, Any] | None = None,
    comp_report: dict[str, Any] | None = None,
    extra_diag: dict[str, Any] | None = None,
) -> None:
    """Save diagnostic artifacts and remove unshippable recipe files after a failed gate."""
    diag_dir = out_dir / "_failed_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    if design_spec is not None:
        (diag_dir / "design_spec.yml").write_text(
            yaml.safe_dump(design_spec, sort_keys=False, allow_unicode=True), encoding="utf-8",
        )
    if comp_report is not None:
        (diag_dir / "stage_comparison.json").write_text(
            json.dumps(comp_report, indent=2), encoding="utf-8",
        )
    if extra_diag is not None:
        (diag_dir / "final_gate_error.json").write_text(
            json.dumps(extra_diag, indent=2, default=str), encoding="utf-8",
        )
    for ship_file in ("manifest.yml", "blueprint.yml", "improve.yml"):
        fp = out_dir / ship_file
        if fp.is_file():
            try:
                shutil.copy2(fp, diag_dir / ship_file)
            except OSError:
                pass
            try:
                fp.unlink()
            except OSError:
                pass


def _promote_scaffold_output(
    out_dir: Path,
    *,
    name: str,
    slug: str,
    comp_report: dict[str, Any],
    repo_root: Path,
) -> bool:
    """Promote a final-gate-verified recipe into `recipes/` and `docs/assets/models/`."""
    eligible_statuses = ("pass", "partial", "advisory_no_judge")
    if comp_report.get("status") not in eligible_statuses or not comp_report.get("threshold_passed", True):
        return False
    try:
        target_recipe_dir = repo_root / "recipes" / slugify_asset(name) / "v1"
        target_recipe_dir.mkdir(parents=True, exist_ok=True)
        if out_dir.resolve() != target_recipe_dir.resolve():
            for f_src in out_dir.glob("*"):
                if f_src.is_file():
                    shutil.copy2(f_src, target_recipe_dir / f_src.name)
            assets_src = out_dir / "assets"
            if assets_src.is_dir():
                (target_recipe_dir / "assets").mkdir(parents=True, exist_ok=True)
                for a_src in assets_src.glob("*"):
                    if a_src.is_file():
                        shutil.copy2(a_src, target_recipe_dir / "assets" / a_src.name)
        pub_models = repo_root / "docs" / "assets" / "models"
        pub_models.mkdir(parents=True, exist_ok=True)
        mesh_src = out_dir / "build" / f"{slug}_mesh.glb"
        if mesh_src.is_file():
            shutil.copy2(mesh_src, pub_models / f"{slug}_v1.glb")
        sheet_src = out_dir / "stage5_renders" / "beauty.contact.png"
        if sheet_src.is_file():
            shutil.copy2(sheet_src, pub_models / f"{slug}_v1.png")
        print(f"[scaffold:{slug}] successfully promoted new asset into recipes/ and docs/assets/models/")
        return True
    except Exception as e:
        print(f"[scaffold:{slug}] asset promotion note: {e}")
        return False


def _run_five_stage_scaffold(
    name: str,
    slug: str,
    archetype: str,
    out_dir: Path,
    *,
    brief: str,
    ordered_attempts: list[Any],
    remote_ms: list[Any],
    skill_lessons: str,
    skill_state_path: Path | None,
    providers_path: Path | None,
    repo_root: Path,
    verify_gate: bool,
    max_repairs: int,
    sync_skill_doc: bool = False,
    min_overall_score: float = 50.0,
    max_generation_retries: int = 1,
    reference_image: str | Path | None = None,
    explicit_reference: bool = False,
    tri_budget: int | None = None,
    assembly_line: bool = False,
    neural_full_mode: bool = False,
    neural_tri_count: int = 0,
    neural_fallback_rgb: tuple[float, float, float] = (0.68, 0.64, 0.60),
    neural_backend: str = "",
    prior_match: dict[str, Any] | None = None,
    extracted_3d_prior: dict[str, Any] | None = None,
    neural_profile_used: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the full 5-Stage Studio Asset Creation Pipeline with < 50 fail -> retry -> stop + learn."""
    _use_neural_full = bool(neural_full_mode and (out_dir / "assets" / "neural_full.glb").is_file())
    total_generations = max(1, 1 + int(max_generation_retries))
    _best_neural_score = -1.0
    _best_neural_snap: tuple[bytes, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
    generation_history: list[dict[str, Any]] = []
    learned_notes: list[str] = []
    judge_provider: Any | None = None
    active_brief = brief
    active_lessons = skill_lessons

    last_design_spec: dict[str, Any] = {}
    last_final_bp: dict[str, Any] = {}
    last_comp: dict[str, Any] = {}
    last_stage_log: dict[str, Any] = {}

    for gen_idx in range(1, total_generations + 1):
        if gen_idx > 1:
            print(
                f"[scaffold:{slug}] === FULL GENERATION RETRY {gen_idx}/{total_generations} "
                f"(applying {len(learned_notes)} learned failure constraint(s)) ==="
            )
            if _use_neural_full and reference_image is not None and Path(reference_image).is_file():
                try:
                    import hybrid_front as hf_mod
                    import local_gen3d

                    retry_raw = out_dir / "build" / f"local_gen3d_retry{gen_idx}.glb"
                    prev_fg_iou = _as_float(((last_comp.get("fg_reference_metrics") or {}).get("fg_silhouette_iou") if isinstance(last_comp, dict) else None), 1.0)
                    prev_ref_fail = bool(isinstance(last_comp, dict) and (last_comp.get("status") == "fail_reference_mismatch" or prev_fg_iou < 0.50))
                    retry_prefer = "agentrig_kit_reconstruct" if prev_ref_fail else None
                    retry_recon = {"grid_res": 100, "taubin_passes": 1, "relief_scale": 0.068, "uv_front_sharpness": 0.92} if prev_ref_fail else None
                    retry_mc = 304 if (neural_backend or "").lower() == "triposr" else None
                    retry_fg = 0.78 if (neural_backend or "").lower() == "triposr" else None
                    if prev_ref_fail:
                        retry_mc = None
                        retry_fg = None
                    print(
                        f"[scaffold:{slug}] refining neural sculpture for generation {gen_idx} "
                        f"(backend={retry_prefer or 'auto'}, mc={retry_mc or 'auto'}, fg_ratio={retry_fg or 'auto'}, poly_budget=95000)..."
                    )
                    r_gen = local_gen3d.generate_local_mesh(
                        prompt=f"{name}. {active_brief}".strip(),
                        out_glb=retry_raw,
                        reference_image=Path(reference_image),
                        poly_budget=95000,
                        mc_resolution=retry_mc,
                        foreground_ratio=retry_fg,
                        prefer_backend=retry_prefer,
                        archetype=archetype,
                        recon_params_override=retry_recon,
                    )
                    if r_gen.ok and not r_gen.fallback_to_procedural and retry_raw.is_file():
                        full_p = out_dir / "assets" / "neural_full.glb"
                        _rp_hint = locals().get("_recorded_p") or {}
                        _rp_sub = _rp_hint.get("reconstruction_params") if isinstance(_rp_hint, dict) else {}
                        r_prep = hf_mod.prepare_neural_full_glb(
                            retry_raw,
                            full_p,
                            fallback_rgb=neural_fallback_rgb,
                            bake_size=1024,
                            source_backend=str(r_gen.backend_used or neural_backend or ""),
                            ref_image=Path(reference_image),
                            uv_front_sharpness=float((_rp_sub or {}).get("uv_front_sharpness", 0.72)),
                            procedural_focal_parts=str((_rp_sub or {}).get("procedural_focal_parts", "auto")),
                            subject_hint=str(name),
                            archetype_hint=str(archetype),
                        )
                        neural_tri_count = max(int(neural_tri_count or 0), int(r_prep.get("triangle_count") or 0))
                        print(
                            f"[scaffold:{slug}] refined neural sculpture ready -> assets/neural_full.glb "
                            f"({r_prep.get('triangle_count', '?')} tris, yaw={r_prep.get('aligned_yaw_deg', 0)}deg)"
                        )
                except Exception as _r_exc:  # noqa: BLE001
                    print(f"[scaffold:{slug}] neural refinement retry note: {type(_r_exc).__name__}: {_r_exc}")
            if _use_neural_full:
                # Neural image-to-3D meshes bypass Stage 2-4 procedural YAML LLMs; keep brief & lessons clean.
                active_brief = brief
                active_lessons = skill_lessons
            else:
                retry_block = "CRITICAL FIXES LEARNED FROM PREVIOUS FAILED GENERATION: " + " | ".join(learned_notes[:5])
                active_brief = (f"{brief.strip()} — {retry_block}" if brief.strip() else retry_block)[:1200]
                active_lessons = (
                    (skill_lessons + "\n" if skill_lessons else "")
                    + "\n".join(f"- {ln}" for ln in learned_notes[:6])
                )

        design_spec, _approved_skel, final_bp, comp_report, stage_log, judge_provider = _run_five_stage_once(
            name, slug, archetype, out_dir,
            brief=active_brief,
            ordered_attempts=ordered_attempts,
            remote_ms=remote_ms,
            skill_lessons=active_lessons,
            providers_path=providers_path,
            repo_root=repo_root,
            verify_gate=verify_gate,
            max_repairs=max_repairs,
            min_overall_score=min_overall_score,
            judge_provider=judge_provider,
            reference_image=Path(reference_image) if reference_image else None,
            explicit_reference=explicit_reference,
            tri_budget=tri_budget,
            assembly_line=assembly_line,
            neural_full_mode=_use_neural_full,
            prior_match=prior_match,
            extracted_3d_prior=extracted_3d_prior,
        )
        last_design_spec, last_final_bp, last_comp, last_stage_log = design_spec, final_bp, comp_report, stage_log
        ov = comp_report.get("overall_score")
        if _use_neural_full and ov is not None and float(ov) >= _best_neural_score:
            full_p_snap = out_dir / "assets" / "neural_full.glb"
            if full_p_snap.is_file():
                _best_neural_score = float(ov)
                _best_neural_snap = (
                    full_p_snap.read_bytes(),
                    dict(design_spec),
                    dict(final_bp),
                    dict(comp_report),
                    dict(stage_log),
                )
        gen_rec = {
            "generation": gen_idx,
            "overall_score": ov,
            "saved_points": f"{comp_report.get('passed', 0)}/{comp_report.get('total', 0)}",
            "status": comp_report.get("status"),
            "perceived_subject": comp_report.get("perceived_subject") or "",
            "missed_points": [m.get("id") for m in (comp_report.get("missed_points") or [])],
        }
        generation_history.append(gen_rec)

        # Always persist design_spec + comparison lessons to skill_state (even on failure!)
        ref_mismatch_fail = comp_report.get("threshold_passed") is False and comp_report.get("status") != "advisory_no_judge"
        if (ov is not None and ov < float(min_overall_score)) or ref_mismatch_fail:
            fail_lessons = _extract_failure_lessons(name, comp_report, stage_log)
            for fl in fail_lessons:
                if fl not in learned_notes:
                    learned_notes.append(fl)
            comp_report["learned_lessons"] = list(learned_notes)
            if skill_state_path is not None:
                try:
                    st_obj = skill_state.load(Path(skill_state_path))
                    skill_state.record_design_spec_knowledge(st_obj, design_spec, comp_report)
                    skill_state.save(Path(skill_state_path), st_obj)
                    if sync_skill_doc:
                        skill_state.sync_skill_doc(st_obj, repo_root=repo_root)
                except Exception:  # noqa: BLE001
                    pass
            ov_disp = f"{ov:.1f}" if ov is not None else "n/a"
            reason_tag = "REFERENCE MISMATCH" if comp_report.get("status") == "fail_reference_mismatch" else "OVERALL FAIL"
            if gen_idx < total_generations:
                print(
                    f"[scaffold:{slug}] {reason_tag} (score={ov_disp} vs min={min_overall_score:.1f}) on generation "
                    f"{gen_idx}/{total_generations} -> learned {len(fail_lessons)} lesson(s); retrying from scratch..."
                )
                continue
            if _use_neural_full and _best_neural_snap is not None and (ov is None or float(ov) < _best_neural_score):
                best_bytes, design_spec, final_bp, comp_report, stage_log = _best_neural_snap
                (out_dir / "assets" / "neural_full.glb").write_bytes(best_bytes)
                last_design_spec, last_final_bp, last_comp, last_stage_log = design_spec, final_bp, comp_report, stage_log
                ov = comp_report.get("overall_score")
            # Still failing after retry: save diagnostics + learned lessons, remove broken shippable files, STOP & FAIL!
            _archive_and_clean_failed_scaffold(
                out_dir, slug=slug, design_spec=design_spec, comp_report=comp_report,
            )
            fail_report = {
                "status": "failed_quality_gate",
                "pipeline": "five_stage",
                "recipe": f"{slug}/v1",
                "name": name,
                "slug": slug,
                "archetype": archetype,
                "out_dir": str(out_dir),
                "overall_score": ov,
                "threshold": float(min_overall_score),
                "generations": generation_history,
                "learned_lessons": learned_notes,
                "stages": stage_log,
            }
            print(
                f"[scaffold:{slug}] STOPPED: {reason_tag} (score={ov_disp}/100, min={min_overall_score:.1f}) after "
                f"{total_generations} full generation(s); failure lessons saved to skill state."
            )
            raise ScaffoldQualityError(
                f"asset '{name}' failed quality threshold ({ov_disp}/100, min={min_overall_score:.1f}, status={comp_report.get('status')}) after "
                f"{total_generations} generation(s); stopped after saving {len(learned_notes)} learned lesson(s)",
                report=fail_report,
            )

        # Passed threshold (or vision unavailable offline) -> finalize recipe & ship!
        break

    custom_qs = [
        {"id": sp["id"], "view": sp.get("view", "three_quarter"), "q": sp["q"], "want": sp.get("want", "yes")}
        for sp in (last_design_spec.get("saved_points") or []) if isinstance(sp, dict) and sp.get("q")
    ]
    last_comp["generations"] = generation_history
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / "stage_comparison.json"
    comp_path.write_text(json.dumps(last_comp, indent=2), encoding="utf-8")

    _has_ref_final = bool(reference_image is not None and Path(reference_image).is_file())
    _ref_read_final = str((last_design_spec.get("visual_understanding") or {}).get("reference_visual_reading") or "").strip()
    write_scaffold_files(
        out_dir, name=name, slug=slug, archetype=archetype, blueprint=last_final_bp,
        brief=brief, custom_questions=custom_qs,
        design_spec_file="design_spec.yml",
        stage_comparison_file="stage_comparison.json",
        stage5_gaps=list(last_comp.get("handoff_directives") or []),
        tri_budget=(max(int(tri_budget or 8000), int(neural_tri_count * 1.15), 85000) if _use_neural_full else tri_budget),
        strict_reference_scope=bool(explicit_reference or _ref_read_final),
        reference_explicit=(bool(explicit_reference) if _has_ref_final else None),
    )
    ok_final, vmsg_final, final_details = verify_scaffold_dir(
        out_dir, repo_root=repo_root, verify_gate=verify_gate, allow_major_warnings=True,
    )
    if not ok_final:
        _archive_and_clean_failed_scaffold(
            out_dir,
            slug=slug,
            design_spec=last_design_spec,
            comp_report=last_comp,
            extra_diag={"error": vmsg_final, "details": final_details},
        )
        raise RuntimeError(f"final gate failed for '{name}': {vmsg_final}")
    _promote_scaffold_output(
        out_dir, name=name, slug=slug, comp_report=last_comp, repo_root=repo_root,
    )

    if skill_state_path is not None:
        try:
            st_obj = skill_state.load(Path(skill_state_path))
            skill_state.record_design_spec_knowledge(st_obj, last_design_spec, last_comp)
            _distill_glb = next(
                (gp for gp in (
                    out_dir / "assets" / "neural_full.glb",
                    out_dir / "build" / f"{slug}_mesh.glb",
                    out_dir / "build" / "mesh.glb",
                ) if gp.is_file()),
                None,
            )
            if _distill_glb is not None:
                _recorded_p = skill_state.record_neural_asset_knowledge(
                    st_obj,
                    glb_path=_distill_glb,
                    name=name,
                    archetype=archetype,
                    brief=brief,
                    design_spec=last_design_spec,
                    comparison_report=last_comp,
                    neural_meta={"backend": neural_backend, **(neural_profile_used or {})},
                )
                _sc_val = last_comp.get("overall_score") if isinstance(last_comp, dict) else None
                if isinstance(_sc_val, (int, float)):
                    _fg_m = (last_comp.get("fg_reference_metrics") or {}) if isinstance(last_comp, dict) else {}
                    _fg_iou = _fg_m.get("fg_silhouette_iou")
                    skill_3d_memory.record_routing_outcome(
                        st_obj,
                        archetype=str(_recorded_p.get("archetype") or archetype or "prop_creature"),
                        device=str((neural_profile_used or {}).get("device") or "cpu"),
                        backend=str(neural_backend or "local_blender_procedural"),
                        score_0_100=float(_sc_val),
                        prior_slug=str(_recorded_p.get("slug") or slug),
                        fg_iou=(float(_fg_iou) if isinstance(_fg_iou, (int, float)) else None),
                        params=_recorded_p.get("reconstruction_params"),
                    )
            skill_state.save(Path(skill_state_path), st_obj)
            if sync_skill_doc:
                skill_state.sync_skill_doc(st_obj, repo_root=repo_root)
        except Exception:  # noqa: BLE001
            pass

    ov_str = f"{last_comp['overall_score']:.1f}/100" if last_comp.get("overall_score") is not None else "n/a"
    print(
        f"[scaffold:{slug}] 5-STAGE PASS (gen {len(generation_history)}/{total_generations}): "
        f"{len(last_final_bp.get('parts') or [])} parts, {len(last_final_bp.get('materials') or {})} materials, "
        f"overall={ov_str}, stage-5 saved_points={last_comp['passed']}/{last_comp['total']} "
        f"({last_comp['status']}) -> {out_dir}"
    )
    return {
        "status": "ok",
        "pipeline": "five_stage",
        "recipe": f"{slug}/v1",
        "name": name,
        "slug": slug,
        "archetype": archetype,
        "out_dir": str(out_dir),
        "overall_score": last_comp.get("overall_score"),
        "parts": len(last_final_bp.get("parts") or []),
        "materials": len(last_final_bp.get("materials") or {}),
        "generations": generation_history,
        "stages": last_stage_log,
        "details": final_details,
    }


def scaffold_new_recipe(
    name: str,
    out_dir: Path,
    *,
    brief: str = "",
    providers_path: Path | None = None,
    models: list[Any] | None = None,
    skill_state_path: Path | None = None,
    verify_gate: bool = True,
    max_repairs: int = 3,
    repo_root: Path = ROOT,
    enable_planning: bool | None = None,
    staged_pipeline: bool | None = None,
    sync_skill_doc: bool = False,
    min_overall_score: float = 50.0,
    max_generation_retries: int = 1,
    reference_image: str | Path | None = None,
    tri_budget: int | None = None,
    auto_reference: bool = True,
    hybrid_front: bool = True,
    front_sculpt_mode: str = "auto",
    assembly_line: bool | None = None,
) -> dict[str, Any]:
    """End-to-end LLM Blueprint authoring + normalization + gate verification with self-repair retries."""
    slug = slugify_asset(name)
    archetype = classify_archetype(name, brief)
    if tri_budget is None:
        tri_budget = 2500 if re.search(r"\blow[\s_-]*poly\b", f"{name} {brief or ''}", re.I) else 8000
    ref_img_path: Path | None = None
    ref_meta: dict[str, Any] = {"status": "skipped", "source": "none"}
    hybrid_meta: dict[str, Any] | None = None
    effective_brief = (brief or "").strip()

    if str(reference_image or "").strip().lower() in ("none", "off", "false", "disabled"):
        reference_image = None
        auto_reference = False
    explicit_ref = bool(reference_image and str(reference_image).strip())

    try:
        import ref_image

        ref_meta = ref_image.resolve_or_fetch_reference(
            name,
            effective_brief,
            reference_image=reference_image,
            out_path=out_dir / "ref_front.png",
            repo_root=repo_root,
            auto_reference=auto_reference,
            providers_path=providers_path,
            enable_vlm_screen=bool(providers_path),
            timeout=22.0,
        )
        if ref_meta.get("status") == "ok" and ref_meta.get("path"):
            ref_img_path = Path(ref_meta["path"])
            pal = ref_meta.get("palette_hint") or {}
            print(f"[scaffold:{slug}] reference image ready ({ref_meta.get('source')}): {ref_img_path}")
            hint_bits = []
            if pal.get("hex_swatches"):
                hint_bits.append("front swatches " + ", ".join(str(x) for x in pal["hex_swatches"][:3]))
            if pal.get("foreground_aspect_w_over_h"):
                hint_bits.append(f"front width/height ~{pal['foreground_aspect_w_over_h']}")
            if hint_bits:
                effective_brief = f"{effective_brief} [Reference guidance ({ref_meta.get('source')}): {'; '.join(hint_bits)}]".strip()
            effective_brief = (
                f"{effective_brief} [STRICT REFERENCE FIDELITY: Match the exact silhouette, proportions, stance, primary color, and distinctive details visible in the reference image.]"
            ).strip()
    except Exception as e:  # noqa: BLE001
        ref_meta = {"status": "skipped", "source": "error", "note": f"{type(e).__name__}: {e}"[:160]}
    if explicit_ref and ref_meta.get("status") != "ok":
        raise RuntimeError(
            f"user-provided reference_image could not be loaded ({ref_meta.get('source', 'error')}): {ref_meta.get('note', 'download failed')}"
        )

    _st_for_priors: dict[str, Any] = {}
    try:
        if skill_state_path and Path(skill_state_path).is_file():
            _st_for_priors = skill_state.load(Path(skill_state_path))
        elif (Path(repo_root) / "skills" / "state.yml").is_file():
            _st_for_priors = skill_state.load(Path(repo_root) / "skills" / "state.yml")
    except Exception:  # noqa: BLE001
        _st_for_priors = {}
    _prior_match = skill_3d_memory.query_learned_3d_priors(
        _st_for_priors, name, archetype=archetype, brief=effective_brief,
    )
    _rec_neural_prof = dict(_prior_match.get("recommended_neural_profile") or {})
    _extracted_glb_prior: dict[str, Any] | None = None

    _skip_auto_neural = (front_sculpt_mode == "auto" and (_is_vehicle_subject(name, brief) or _is_botanical_tree_subject(name, brief)))
    if hybrid_front and not _skip_auto_neural and ref_img_path is not None and ref_img_path.is_file():
        try:
            import local_gen3d
            import hybrid_front as hf_mod

            raw_gen_glb = out_dir / "build" / "local_gen3d_raw.glb"
            _is_likely_full_neural = (
                front_sculpt_mode == "full_asset"
                or (
                    front_sculpt_mode == "auto"
                    and not _HARD_SURFACE_OPT_RE.search(f"{name} {brief}")
                    and not _is_vehicle_subject(name, brief)
                )
            )
            _gen_poly_budget = max(int(tri_budget or 8000), 85000) if _is_likely_full_neural else tri_budget
            _weights_read = Path(repo_root) / "skills" / "ar3w_weights.json"
            _weights_evolve = (
                (Path(skill_state_path).parent / "ar3w_weights.json")
                if skill_state_path
                else _weights_read
            )
            gen_res = local_gen3d.generate_local_mesh(
                prompt=f"{name}. {brief}".strip(),
                out_glb=raw_gen_glb,
                reference_image=ref_img_path,
                poly_budget=_gen_poly_budget,
                mc_resolution=_rec_neural_prof.get("mc_resolution"),
                foreground_ratio=_rec_neural_prof.get("foreground_ratio"),
                archetype=archetype,
                weights_path=_weights_read,
                evolve_weights=_weights_evolve,
            )
            if gen_res.ok and not gen_res.fallback_to_procedural and raw_gen_glb.is_file():
                full_neural_arch = (
                    front_sculpt_mode == "full_asset"
                    or (
                        front_sculpt_mode == "auto"
                        and not _HARD_SURFACE_OPT_RE.search(f"{name} {brief}")
                        and not _is_vehicle_subject(name, brief)
                        and gen_res.backend_used in ("triposr", "spar3d", "sf3d", "trellis2", "hunyuan3d")
                    )
                )
                if full_neural_arch:
                    full_p = out_dir / "assets" / "neural_full.glb"
                    full_p.parent.mkdir(parents=True, exist_ok=True)
                    pal = ref_meta.get("palette_hint") or {}
                    fb_rgb = tuple(pal.get("primary_rgb") or [0.68, 0.64, 0.60])
                    try:
                        _rp_sub2 = {}
                        if skill_state_path and skill_3d_memory is not None and hasattr(skill_3d_memory, "select_backend_ucb"):
                            try:
                                _dec = skill_3d_memory.select_backend_ucb(skill_state_path, archetype=str(archetype or "prop_creature"))
                                _rp_sub2 = _dec.get("recommended_params") or {}
                            except Exception:
                                _rp_sub2 = {}
                        prep_meta = hf_mod.prepare_neural_full_glb(
                            raw_gen_glb,
                            full_p,
                            fallback_rgb=(float(fb_rgb[0]), float(fb_rgb[1]), float(fb_rgb[2])),
                            bake_size=1024,
                            source_backend=str(gen_res.backend_used or ""),
                            ref_image=ref_img_path,
                            uv_front_sharpness=float(_rp_sub2.get("uv_front_sharpness", 0.72)),
                            procedural_focal_parts=str(_rp_sub2.get("procedural_focal_parts", "auto")),
                            subject_hint=str(name),
                            archetype_hint=str(archetype),
                        )
                    except Exception as _prep_exc:  # noqa: BLE001
                        shutil.copy2(raw_gen_glb, full_p)
                        prep_meta = {"status": "raw_copy", "note": f"{type(_prep_exc).__name__}: {_prep_exc}"[:160]}
                    hybrid_meta = {
                        "status": "ok",
                        "mode": "full_asset",
                        "full_glb": "assets/neural_full.glb",
                        "backend": gen_res.backend_used,
                        "device": gen_res.device,
                        **(prep_meta if isinstance(prep_meta, dict) else {}),
                    }
                    try:
                        _extracted_glb_prior = skill_3d_memory.extract_glb_3d_prior(
                            full_p,
                            name=name,
                            archetype=archetype,
                            brief=brief,
                            backend=str(gen_res.backend_used or ""),
                            foreground_ratio=_rec_neural_prof.get("foreground_ratio"),
                            mc_resolution=_rec_neural_prof.get("mc_resolution"),
                        )
                        hybrid_meta["extracted_3d_prior"] = _extracted_glb_prior
                    except Exception:  # noqa: BLE001
                        _extracted_glb_prior = None
                    print(
                        f"[scaffold:{slug}] full neural PBR GLB prepared via {gen_res.backend_used} -> assets/neural_full.glb "
                        f"({hybrid_meta.get('triangle_count', '?')} tris, grounded Y=0)"
                    )
                else:
                    resolved_mode = (
                        ("head_bust" if archetype in ("biped", "quadruped", "character", "creature") else "front_shell")
                        if front_sculpt_mode == "auto"
                        else front_sculpt_mode
                    )
                    pal = ref_meta.get("palette_hint") or {}
                    fb_rgb = tuple(pal.get("primary_rgb") or [0.68, 0.64, 0.60])
                    is_vehicle_asset = _is_vehicle_subject(name, brief) and front_sculpt_mode == "auto"
                    front_out_p = (
                        out_dir / "build" / "front_sculpt_preview.glb"
                        if is_vehicle_asset
                        else out_dir / "assets" / "front_sculpt.glb"
                    )
                    hybrid_meta = hf_mod.extract_front_focal_mesh(
                        raw_gen_glb,
                        front_out_p,
                        mode=resolved_mode,
                        fallback_rgb=(float(fb_rgb[0]), float(fb_rgb[1]), float(fb_rgb[2])),
                    )
                    hybrid_meta["backend"] = gen_res.backend_used
                    hybrid_meta["device"] = gen_res.device
                    ft = hybrid_meta.get("front_tint")
                    if isinstance(ft, list) and len(ft) >= 3:
                        try:
                            ft_f = [float(ft[0]), float(ft[1]), float(ft[2])]
                            ft_chroma = max(ft_f) - min(ft_f)
                        except (TypeError, ValueError):
                            ft_chroma = 0.0
                        if ft_chroma >= 0.12:
                            effective_brief = f"{effective_brief} [Hybrid TripoSR front_focal tint RGB={ft}]".strip()
                        else:
                            print(f"[scaffold:{slug}] ignoring neutral desaturated TripoSR front tint RGB={ft} (chroma={ft_chroma:.3f})")
                    if is_vehicle_asset:
                        hybrid_meta["mode"] = "tint_guidance_only"
                        print(
                            f"[scaffold:{slug}] TripoSR front reference ready via {gen_res.backend_used}: "
                            f"{hybrid_meta.get('triangle_count')} tris (tint RGB={ft}; procedural chassis keeps exact roof/wheel symmetry)"
                        )
                    else:
                        print(
                            f"[scaffold:{slug}] hybrid front focal shell ready via {gen_res.backend_used}: "
                            f"{hybrid_meta.get('triangle_count')} tris -> assets/front_sculpt.glb"
                        )
            else:
                reason = "; ".join(str(n) for n in (gen_res.notes or [])[-2:]) or "no neural backend output"
                hybrid_meta = {"status": "procedural_only", "backend": gen_res.backend_used, "notes": gen_res.notes[:2]}
                print(f"[scaffold:{slug}] WARNING: hybrid front {gen_res.backend_used} skipped ({reason[:220]}); continuing procedural-only")
        except Exception as e:  # noqa: BLE001
            hybrid_meta = {"status": "skipped", "note": f"{type(e).__name__}: {e}"[:160]}
            print(f"[scaffold:{slug}] WARNING: hybrid front failed ({type(e).__name__}: {str(e)[:180]}); continuing procedural-only")

    if models is None:
        models = providers.text_models("text", providers_path)
    if not models:
        raise RuntimeError("no text models configured in providers.yml for auto-scaffolding")

    _neural_full_ready = bool(
        hybrid_meta
        and hybrid_meta.get("mode") == "full_asset"
        and (out_dir / "assets" / "neural_full.glb").is_file()
    )
    skill_lessons = ""
    if not _neural_full_ready:
        _lesson_parts: list[str] = []
        if _st_for_priors:
            _lt = skill_state.lessons_text(_st_for_priors, archetype=archetype, subject=name)
            if _lt.strip():
                _lesson_parts.append(_lt.strip())
        if _prior_match.get("matched") and _prior_match.get("prompt_guidance"):
            _lesson_parts.append(str(_prior_match["prompt_guidance"]).strip())
        skill_lessons = "\n\n".join(_lesson_parts)

    last_error = ""
    last_yaml = ""
    attempts: list[dict[str, Any]] = []
    total_tries = max(1, 1 + int(max_repairs))
    remote_ms = [m for m in models if getattr(m, "provider", None) and providers.judge_vision.is_remote_endpoint(m.provider.base_url)]
    local_ms = [m for m in models if m not in remote_ms]
    ordered_attempts: list[Any]
    if remote_ms and local_ms and models[0] in remote_ms:
        # Try primary (Step 5) + secondary cloud -> smoke-tested fastest free NIM model -> local CPU Qwen3-VL-8B.
        cloud_pair = remote_ms[:2]
        quick_m = providers.smoke_test_quick_model(models, exclude_models={m.model for m in cloud_pair})
        if quick_m is not None:
            print(f"[scaffold:{slug}] smoke-tested quick cloud fallback: {quick_m.model}")
            ordered_attempts = cloud_pair + [quick_m] + local_ms[:1]
        else:
            ordered_attempts = cloud_pair + local_ms[:1] + local_ms[:1]
    elif remote_ms and len(remote_ms) > 2:
        cloud_pair = remote_ms[:2]
        quick_m = providers.smoke_test_quick_model(models, exclude_models={m.model for m in cloud_pair})
        ordered_attempts = (cloud_pair + [quick_m] + remote_ms[2:]) if quick_m is not None else models
    else:
        ordered_attempts = models

    has_real_provider = any(getattr(m, "provider", None) is not None for m in models)
    use_staged = has_real_provider if staged_pipeline is None else bool(staged_pipeline)
    use_asm = has_real_provider if assembly_line is None else bool(assembly_line)
    if use_staged and ordered_attempts:
        res_5 = _run_five_stage_scaffold(
            name, slug, archetype, out_dir,
            brief=effective_brief,
            ordered_attempts=ordered_attempts,
            remote_ms=remote_ms,
            skill_lessons=skill_lessons,
            skill_state_path=skill_state_path,
            providers_path=providers_path,
            repo_root=repo_root,
            verify_gate=verify_gate,
            max_repairs=max_repairs,
            sync_skill_doc=sync_skill_doc,
            min_overall_score=min_overall_score,
            max_generation_retries=max_generation_retries,
            reference_image=ref_img_path,
            explicit_reference=explicit_ref,
            tri_budget=tri_budget,
            assembly_line=use_asm,
            neural_full_mode=bool(
                hybrid_meta
                and hybrid_meta.get("mode") == "full_asset"
                and (out_dir / "assets" / "neural_full.glb").is_file()
            ),
            neural_tri_count=int((hybrid_meta or {}).get("triangle_count") or 0),
            neural_fallback_rgb=tuple(
                float(x) for x in (((ref_meta.get("palette_hint") or {}).get("primary_rgb") or [0.68, 0.64, 0.60])[:3])
            ),
            neural_backend=str((hybrid_meta or {}).get("backend") or ""),
            prior_match=_prior_match,
            extracted_3d_prior=_extracted_glb_prior,
            neural_profile_used=_rec_neural_prof,
        )
        res_5["reference"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in ref_meta.items()}
        if hybrid_meta is not None:
            res_5["hybrid_front"] = hybrid_meta
        return res_5

    skeleton_plan: dict[str, Any] | None = None
    do_plan = bool(remote_ms) if enable_planning is None else bool(enable_planning)
    if do_plan and ordered_attempts:
        plan_candidates = (remote_ms[:2] if remote_ms else ordered_attempts[:1])
        for plan_model in plan_candidates:
            print(f"[scaffold:{slug}] stage-1 skeleton planning via {(getattr(plan_model, 'model', None) or getattr(plan_model, 'id', 'model'))}...")
            skeleton_plan = plan_asset_skeleton(name, archetype, plan_model, brief=brief)
            if skeleton_plan:
                print(
                    f"[scaffold:{slug}] stage-1 plan ready: "
                    f"{len(skeleton_plan.get('structural_parts') or [])} skeleton block(s), "
                    f"{len(skeleton_plan.get('judge_questions') or [])} tailored judge question(s)"
                )
                break
    custom_qs = list((skeleton_plan or {}).get("judge_questions") or [])

    for attempt in range(total_tries):
        model = ordered_attempts[attempt % len(ordered_attempts)]
        is_local_cpu = bool(
            getattr(model, "provider", None)
            and not providers.judge_vision.is_remote_endpoint(model.provider.base_url)
        )
        prompt = build_scaffold_prompt(
            name,
            archetype,
            brief=effective_brief,
            skill_lessons=skill_lessons,
            previous_yaml=last_yaml,
            repair_error=last_error,
            skeleton_plan=skeleton_plan,
            compact=is_local_cpu,
        )
        if is_local_cpu:
            prompt = prompt + "\n\n" + rewrite.LOCAL_CPU_COMPACT_NOTE
        eff_tokens = 3072 if is_local_cpu else 12288
        print(f"[scaffold:{slug}] attempt {attempt + 1}/{total_tries} via {(getattr(model, 'model', None) or getattr(model, 'id', 'model'))} (archetype={archetype}{' [local-compact]' if is_local_cpu else ''})")
        reply = ""
        try:
            _scaf_msgs = [
                {"role": "system", "content": SCAFFOLD_SYSTEM},
                {"role": "user", "content": prompt},
            ]
            try:
                reply = model.complete(_scaf_msgs, max_tokens=eff_tokens, response_format={"type": "json_object"})
            except TypeError:
                reply = model.complete(_scaf_msgs, max_tokens=min(eff_tokens, 8192))
        except Exception as e:  # noqa: BLE001
            partial = (getattr(e, "partial_text", "") or "").strip()
            if len(partial) >= 60:
                print(
                    f"[scaffold:{slug}] legacy scaffold timed out with {len(partial)} chars of partial data "
                    "-> rescuing via text formatter..."
                )
                rescued_txt, rescue_src = providers.rescue_and_format_json(
                    partial,
                    schema_hint=_BLUEPRINT_SCHEMA_HINT,
                    models=models,
                    exclude_model=model,
                    context_label=f"scaffold:{slug}:legacy_timeout_rescue",
                )
                if rescued_txt:
                    print(f"[scaffold:{slug}] rescued legacy partial output via {rescue_src}")
                    reply = rescued_txt
            if not reply:
                last_error = f"model unreachable: {e}"
                attempts.append({"attempt": attempt + 1, "model": (getattr(model, "model", None) or getattr(model, "id", "?")), "error": last_error})
                print(f"[scaffold:{slug}] {last_error}")
                continue

        bp, status = parse_blueprint_yaml(reply, name=name, archetype=archetype)
        if bp is None and len((reply or "").strip()) >= 40:
            rescued_txt, rescue_src = providers.rescue_and_format_json(
                reply,
                schema_hint=_BLUEPRINT_SCHEMA_HINT,
                models=models,
                exclude_model=model,
                context_label=f"scaffold:{slug}:legacy_format_rescue",
            )
            if rescued_txt:
                bp2, status2 = parse_blueprint_yaml(rescued_txt, name=name, archetype=archetype)
                if bp2 is not None:
                    print(f"[scaffold:{slug}] rescued malformed legacy blueprint via {rescue_src}")
                    bp, status, reply = bp2, f"{status2} (rescued via {rescue_src})", rescued_txt
        if bp is None:
            last_error = status
            last_yaml = rewrite.parse_blueprint(reply)
            attempts.append({"attempt": attempt + 1, "model": (getattr(model, "model", None) or getattr(model, "id", "?")), "error": last_error})
            print(f"[scaffold:{slug}] parse/normalize rejected: {last_error}")
            continue

        written = write_scaffold_files(
            out_dir,
            name=name,
            slug=slug,
            archetype=archetype,
            blueprint=bp,
            brief=brief,
            custom_questions=custom_qs,
        )
        last_yaml = written["blueprint"].read_text(encoding="utf-8")

        ok, vmsg, details = verify_scaffold_dir(out_dir, repo_root=repo_root, verify_gate=verify_gate, allow_major_warnings=(attempt == total_tries - 1))
        if ok:
            print(
                f"[scaffold:{slug}] PASS on attempt {attempt + 1}: "
                f"{len(bp['parts'])} parts, {len(bp['materials'])} materials -> {out_dir}"
            )
            return {
                "status": "ok",
                "recipe": f"{slug}/v1",
                "name": name,
                "slug": slug,
                "archetype": archetype,
                "out_dir": str(out_dir),
                "parts": len(bp["parts"]),
                "materials": len(bp["materials"]),
                "attempts": attempts + [{"attempt": attempt + 1, "model": (getattr(model, "model", None) or getattr(model, "id", "?")), "status": "ok"}],
                "reference": {k: (str(v) if isinstance(v, Path) else v) for k, v in ref_meta.items()},
                "details": details,
            }

        # Surgical repair: a deterministic structural-audit failure does not need a fresh
        # blueprint. Apply the exact numeric fix the audit computed to the flagged part,
        # rebuild the pack from the repaired blueprint, and re-verify.
        audit_findings = list((details or {}).get("blueprint_audit") or [])
        repaired_bp: dict[str, Any] | None = None
        if audit_findings:
            from surgical_repair import repair_blueprint, summarize_repair_log
            fixed, rep_log, rep_status = repair_blueprint(bp, max_rounds=4)
            rep_note = summarize_repair_log(rep_log)
            if rep_status == "clean":
                written = write_scaffold_files(
                    out_dir,
                    name=name,
                    slug=slug,
                    archetype=archetype,
                    blueprint=fixed,
                    brief=brief,
                    custom_questions=custom_qs,
                )
                ok_rep, vmsg_rep, details_rep = verify_scaffold_dir(
                    out_dir, repo_root=repo_root, verify_gate=verify_gate,
                    allow_major_warnings=(attempt == total_tries - 1),
                )
                if ok_rep:
                    print(
                        f"[scaffold:{slug}] PASS on attempt {attempt + 1} after surgical repair: "
                        f"{len(fixed['parts'])} parts, {len(fixed['materials'])} materials [{rep_note}]"
                    )
                    return {
                        "status": "ok",
                        "recipe": f"{slug}/v1",
                        "name": name,
                        "slug": slug,
                        "archetype": archetype,
                        "out_dir": str(out_dir),
                        "parts": len(fixed["parts"]),
                        "materials": len(fixed["materials"]),
                        "attempts": attempts + [{
                            "attempt": attempt + 1,
                            "model": (getattr(model, "model", None) or getattr(model, "id", "?")),
                            "status": "ok",
                            "surgical_repair": rep_log,
                        }],
                        "details": details_rep,
                    }
                vmsg, details = vmsg_rep, details_rep
            else:
                print(
                    f"[scaffold:{slug}] surgical repair could not clear the audit ({rep_status}): {rep_note}"
                )
            bp = fixed
            repaired_bp = fixed

        if written["blueprint"].is_file():
            last_yaml = written["blueprint"].read_text(encoding="utf-8")
        if repaired_bp is not None:
            # Hand the partially repaired blueprint to the next generation so the work
            # that did succeed is not thrown away.
            last_yaml = yaml.safe_dump(repaired_bp, sort_keys=False, allow_unicode=True)
        last_error = vmsg
        attempts.append({"attempt": attempt + 1, "model": (getattr(model, "model", None) or getattr(model, "id", "?")), "error": last_error})
        print(f"[scaffold:{slug}] verify failed: {last_error}")

    raise RuntimeError(f"failed to scaffold '{name}' after {total_tries} attempt(s): {last_error}")


def upgrade_resumed_manifest_questions(manifest_path: Path | str) -> bool:
    """Clean stale duplicated *_spec / mismatched-anatomy judge_questions and refresh render_fx on a resumed WIP manifest."""
    mp = Path(manifest_path)
    if not mp.is_file():
        return False
    doc = yaml.safe_load(mp.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return False
    rid = str(doc.get("id") or "asset/v1")
    slug = rid.split("/")[0].replace("_", " ").strip() or "asset"
    brief = str(doc.get("brief") or "")
    qs = list(doc.get("judge_questions") or [])
    changed = False
    has_spec_dups = any(str(q.get("id") or "").endswith("_spec") for q in qs if isinstance(q, dict))
    has_bracket_noise = any(
        any(tok in str(q.get("q") or "") for tok in ("[Reference guidance", "[STRICT REFERENCE FIDELITY", "[Reference visual reading"))
        for q in qs if isinstance(q, dict)
    )
    ref_rel = doc.get("reference_image") or ("ref_front.png" if (mp.parent / "ref_front.png").is_file() else None)
    _strict_ref_up = bool(ref_rel) and bool(doc.get("reference_explicit", True))
    is_bust = _is_bust_head_subject(slug, brief)
    _body_scope_re = re.compile(
        r"\b(?:rear/tail|limbs, wings|turrets|under-body leg/support clearance|fat belly|standing cleanly on two legs|four distinct legs)\b",
        re.I,
    )
    _unreq_body_re = re.compile(r"\b(?:torso|pelvis|waist|hips?|legs?|arms?|tail|wings?|belly)\b", re.I)
    _scope_text = f"{slug} {_strip_injected_brief_annotations(brief)}".lower()
    has_scope_mismatch = any(
        isinstance(q, dict) and (
            (is_bust and _body_scope_re.search(str(q.get("q") or "")))
            or (_strict_ref_up and (
                _body_scope_re.search(str(q.get("q") or ""))
                or any(tok not in _scope_text for tok in _unreq_body_re.findall(str(q.get("q") or "").lower()))
            ))
        )
        for q in qs
    )
    if has_spec_dups or has_bracket_noise or has_scope_mismatch:
        arch = classify_archetype(slug, brief)
        custom = [
            q for q in qs
            if isinstance(q, dict)
            and not str(q.get("id") or "").endswith("_spec")
            and str(q.get("id") or "") not in (
                "subject_identity", "reference_features", "side_profile_layout", "appendage_orientation",
                "ground_and_clearance", "sculpted_silhouette", "coherent_body", "not_a_mechanical_part",
            )
        ]
        fresh = synthesize_manifest(
            slug.title(),
            slug.replace(" ", "_"),
            arch,
            list(doc.get("clips") or ["idle"]),
            None,
            brief=brief,
            custom_questions=custom or None,
            reference_image_file=ref_rel,
            strict_reference_scope=_strict_ref_up,
            reference_explicit=(doc.get("reference_explicit") if ref_rel else None),
            tri_budget=doc.get("tri_budget"),
        )
        doc["judge_questions"] = fresh["judge_questions"]
        if not doc.get("render_fx"):
            doc["render_fx"] = fresh["render_fx"]
        changed = True
    if changed:
        mp.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return changed


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Auto-scaffold a brand-new sculpted PBR AgentRig recipe.")
    ap.add_argument("--name", default="", help="Asset name, e.g. 'Cat', 'Dragon', 'Medieval Castle'")
    ap.add_argument("--upgrade-manifest", default=None, help="Upgrade stale judge_questions / render_fx on an existing manifest.yml and exit")
    ap.add_argument("--brief", default="", help="Optional natural-language design brief")
    ap.add_argument("--out", help="Output recipe directory (defaults to recipes/<slug>/v1)")
    ap.add_argument("--providers", default=str(HERE / "providers.yml"), help="providers.yml path")
    ap.add_argument("--skill-state", help="Optional skills/state.yml path for distilled lessons")
    ap.add_argument("--max-repairs", type=int, default=3, help="Max self-repair retries on sculpt/gate errors")
    ap.add_argument("--no-gate", action="store_true", help="Skip full BoneDry run_pipeline gate check")
    ap.add_argument("--report", help="Optional JSON report output path")
    ap.add_argument("--sync-skill-doc", action="store_true", help="Distill Stage-1/Stage-5 knowledge into SKILL.md")
    ap.add_argument("--min-score", type=float, default=50.0, help="Minimum Stage-5 overall score (0-100); below this retries then stops")
    ap.add_argument("--max-generations", type=int, default=2, help="Max full 5-stage generations before stopping on score < min-score")
    ap.add_argument("--reference-image", default=None, help="Optional local path or http(s) URL reference image (auto-fetched from NIM/internet if omitted)")
    ap.add_argument("--auto-reference", dest="auto_reference", action="store_true", default=True, help="Auto-fetch front reference image via NIM/Wikimedia/Openverse when --reference-image is omitted (default: true)")
    ap.add_argument("--no-auto-reference", dest="auto_reference", action="store_false", help="Disable automatic internet/NIM reference image fetching")
    ap.add_argument("--hybrid-front", dest="hybrid_front", action="store_true", default=True, help="Extract & attach TripoSR/Gen3D front focal shell onto sculpted body when backend is available (default: true)")
    ap.add_argument("--no-hybrid-front", dest="hybrid_front", action="store_false", help="Disable hybrid TripoSR/Gen3D front mesh composition")
    ap.add_argument("--front-sculpt-mode", default="auto", choices=["auto", "head_bust", "front_shell", "full_asset"], help="Front focal extraction mode (auto, head_bust, front_shell, full_asset)")
    ap.add_argument("--tri-budget", "--poly-budget", dest="tri_budget", default=None, help="Optional target triangle budget (e.g. 8000, 8k, lowpoly, hero)")
    ap.add_argument("--target-platform", default="", help="Optional target engine/platform (e.g. mobile, unity, ue5, godot, web)")
    ap.add_argument("--assembly-line", dest="assembly_line", action="store_true", default=None, help="Build & critic-test individual component stations in parallel before socket assembly")
    ap.add_argument("--no-assembly-line", dest="assembly_line", action="store_false", help="Disable parallel component assembly line and generate monolithically")
    ap.add_argument("--split-cloud-local", action="store_true", help="Let Cloud models handle planning/reasoning while local LLM (llama.cpp / NeuralSplice :18092) compiles strict output")
    args = ap.parse_args(argv)
    if args.upgrade_manifest:
        upgraded = upgrade_resumed_manifest_questions(args.upgrade_manifest)
        print(json.dumps({"manifest": str(args.upgrade_manifest), "upgraded": upgraded}))
        return 0
    if not str(args.name or "").strip():
        ap.error("--name is required unless --upgrade-manifest is used")
    if args.split_cloud_local:
        os.environ["AGENTRIG_SPLIT_CLOUD_LOCAL"] = "1"

    def _parse_tri_budget(raw: str | int | None) -> int | None:
        if raw is None:
            return None
        s = str(raw).strip().lower().replace(",", "").replace("_", "")
        if not s:
            return None
        presets = {"lowpoly": 2500, "low": 2500, "mobile": 4000, "medium": 8000, "med": 8000, "hero": 25000, "high": 25000}
        if s in presets:
            return presets[s]
        if s.endswith("k"):
            return max(400, int(round(float(s[:-1]) * 1000)))
        if s.endswith("tris"):
            s = s[:-4].strip()
        return max(400, int(float(s)))

    parsed_budget = _parse_tri_budget(args.tri_budget)
    merged_brief = (args.brief or "").strip()
    plat = (args.target_platform or "").strip()
    if plat:
        merged_brief = f"{merged_brief} Target engine/platform: {plat}.".strip()

    slug = slugify_asset(args.name)
    out_dir = Path(args.out) if args.out else (ROOT / "recipes" / slug / "v1")
    try:
        res = scaffold_new_recipe(
            args.name,
            out_dir,
            brief=merged_brief,
            providers_path=Path(args.providers) if args.providers else None,
            skill_state_path=Path(args.skill_state) if args.skill_state else None,
            verify_gate=not args.no_gate,
            max_repairs=args.max_repairs,
            sync_skill_doc=args.sync_skill_doc,
            min_overall_score=args.min_score,
            max_generation_retries=max(0, args.max_generations - 1),
            reference_image=args.reference_image,
            tri_budget=parsed_budget,
            auto_reference=args.auto_reference,
            hybrid_front=args.hybrid_front,
            front_sculpt_mode=args.front_sculpt_mode,
            assembly_line=args.assembly_line,
        )
    except ScaffoldQualityError as qe:
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(qe.report, indent=2), encoding="utf-8")
        print(json.dumps(qe.report, indent=2))
        print(f"ERROR: {qe}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        fail_rep = {
            "status": "failed_scaffold",
            "recipe": f"{slug}/v1",
            "name": args.name,
            "slug": slug,
            "error": str(e),
        }
        if args.skill_state:
            try:
                spec_p = out_dir / "design_spec.yml"
                dspec = yaml.safe_load(spec_p.read_text(encoding="utf-8")) if spec_p.is_file() else {"subject": {"name": args.name, "archetype": classify_archetype(args.name, args.brief)}}
                st_obj = skill_state.load(Path(args.skill_state))
                skill_state.record_design_spec_knowledge(st_obj, dspec, {
                    "status": "failed_quality_gate",
                    "overall_score": 0.0,
                    "learned_lessons": [f"Stage failure for {args.name}: {str(e)[:180]}"],
                })
                skill_state.save(Path(args.skill_state), st_obj)
                if args.sync_skill_doc:
                    skill_state.sync_skill_doc(st_obj, repo_root=ROOT)
            except Exception:  # noqa: BLE001
                pass
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(fail_rep, indent=2), encoding="utf-8")
        print(json.dumps(fail_rep, indent=2))
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
