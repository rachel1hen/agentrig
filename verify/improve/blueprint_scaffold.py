#!/usr/bin/env python3
"""Auto-scaffold any brand-new sculpted PBR 3D asset into a gate-ready AgentRig recipe.

Given any natural-language asset name (e.g. ``Cat``, ``Dragon``, ``Medieval Castle``,
``Cyberpunk Samurai``) and an optional brief:
  1. Classifies the asset archetype (``biped``, ``quadruped``, ``architecture``, ``prop_creature``).
  2. Prompts the configured LLM using AgentRig's distilled ``SKILL.md`` + ``agentrig-kit``
     compact YAML Blueprint schema (never asking an LLM to write raw BoneDry ``.bd`` syntax).
  3. Deterministically normalizes and sanitizes the YAML Blueprint (resolving material synonyms
     onto ``agentrig-kit``'s 20 procedural PBR presets, normalizing alias keys, clamping bounds,
     and deduplicating part names).
  4. Synthesizes a 100% engine-valid ``<slug>_pack.bd`` wrapper (fitting skeleton bones to the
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

import providers  # noqa: E402
import rewrite  # noqa: E402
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
    "pilot", "hunter", "witch", "sorcerer", "sentinel", "golem", "statue",
)

_ARCH_RE = re.compile(r"\b(?:" + "|".join(_ARCH_WORDS) + r")s?\b", re.IGNORECASE)
_QUAD_RE = re.compile(r"\b(?:" + "|".join(_QUADRUPED_WORDS) + r")s?\b", re.IGNORECASE)
_BIPED_RE = re.compile(r"\b(?:" + "|".join(_BIPED_WORDS) + r")s?\b", re.IGNORECASE)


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
    combined = f"{name} {brief}".strip()
    # Check title first so e.g. 'Dragon Castle' -> architecture, 'Cat' -> quadruped,
    # 'Knight on Horse' -> biped unless clearly quadruped.
    if _ARCH_RE.search(primary):
        return "architecture"
    if _QUAD_RE.search(primary):
        return "quadruped"
    if _BIPED_RE.search(primary):
        return "biped"
    # Fall back to full brief text.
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
        (("emissive", "glow", "neon", "plasma", "magic", "laser", "energy", "lantern", "fire", "flame"), "emissive_accent"),
        (("fur", "pelt", "mane", "whisker", "fleece", "wool", "feather", "plume", "hair", "coat", "tabby", "calico", "tuxedo", "fluff"), "fur_coat"),
        (("scale", "chitin", "dragon", "reptile", "carapace", "shell", "lizard", "serpent", "wyvern"), "scales_chitin"),
        (("leaf", "leaves", "foliage", "moss", "grass", "vine", "bush", "canopy", "fern", "ivy", "plant", "hedge"), "foliage_leaf"),
        (("bone", "horn", "ivory", "claw", "hoof", "tooth", "teeth", "fang", "antler", "tusk", "beak", "skull"), "bone_horn"),
        (("brick", "terracotta", "cobble", "masonry"), "brick_masonry"),
        (("slate", "shingle", "roof", "thatch", "tile"), "roof_slate"),
        (("stone", "rock", "granite", "marble", "limestone", "concrete", "plaster", "castle", "wall", "flagstone", "pillar"), "carved_stone"),
        (("wood", "oak", "timber", "pine", "bark", "plank", "log", "mahogany", "walnut", "bamboo", "trunk"), "polished_wood"),
        (("chain", "mail", "mesh_metal"), "chainmail"),
        (("gold", "brass", "bronze", "copper", "gilded", "crown", "amber", "bell"), "gilded_gold"),
        (("black", "dark_iron", "gunmetal", "obsidian", "charcoal", "wrought", "cast_iron", "iron_bar"), "blackened_steel"),
        (("titanium", "aluminum", "brushed", "chrome", "silver", "alloy", "mech", "hull"), "brushed_titanium"),
        (("steel", "iron", "metal", "armor", "plate", "blade", "sword", "steel"), "forged_steel"),
        (("leather", "hide", "suede", "saddle", "strap", "belt", "boot", "harness", "bridle", "collar"), "stitched_leather"),
        (("rubber", "tire", "tread", "grip", "vinyl", "matte_dark", "paw_pad", "nose", "pad"), "matte_rubber"),
        (("tabard", "parchment", "cream", "canvas", "linen", "sail", "white_fur"), "cream_tabard"),
        (("cloth", "fabric", "silk", "velvet", "cape", "cloak", "banner", "robe", "tunic", "ribbon", "flag"), "woven_cloth"),
        (("ceramic", "porcelain", "glass", "enamel", "gloss", "eye", "gem", "crystal", "lacquer", "paint", "window"), "ceramic_gloss"),
        (("skin", "flesh", "face", "hand", "pink_ear", "inner_ear"), "skin_warm"),
    )
    for tokens, target in rules:
        if any(tok in key for tok in tokens):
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


def normalize_blueprint_dict(
    doc: dict[str, Any],
    *,
    name: str,
    archetype: str = "prop_creature",
) -> dict[str, Any]:
    """Deterministically normalize an LLM-authored Blueprint YAML dict so agentrig-kit accepts it cleanly."""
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
            spec_out["tint"] = tint
        if spec_in.get("roughness") is not None:
            spec_out["roughness"] = round(max(0.04, min(1.0, _as_float(spec_in["roughness"], 0.65))), 3)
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
        mats_out["primary"] = {"preset": _ARCHETYPE_DEFAULT_PRESET.get(archetype, "carved_stone")}
    default_mat = next(iter(mats_out))

    # --- Parts ---
    raw_parts = doc.get("parts") if isinstance(doc.get("parts"), list) else []
    parts_out: list[dict[str, Any]] = []
    used_names: set[str] = set()

    prim_aliases = {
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
        "poly": "extrude_poly",
        "extrude": "extrude_poly",
        "polygon": "extrude_poly",
    }

    # Pre-scan for double-mirrored `_L`/`_R` sibling pairs: when `<stem>_L` already sets
    # `mirror_y: true`, drop any redundant `<stem>_R` sibling so geometry never overlaps itself.
    mirrored_left_stems: set[str] = set()
    for raw_p in raw_parts:
        if not isinstance(raw_p, dict):
            continue
        nm = _clean_part_name(str(raw_p.get("name") or ""), 0)
        mir = bool(raw_p.get("mirror_y") if "mirror_y" in raw_p else raw_p.get("mirror", False))
        if mir and nm.lower().endswith("_l") and len(nm) > 2:
            mirrored_left_stems.add(nm[:-2].lower())

    for idx, raw_p in enumerate(raw_parts):
        if not isinstance(raw_p, dict):
            continue
        p = dict(raw_p)
        base_name = _clean_part_name(str(p.get("name") or f"part_{idx + 1}"), idx)
        mirror_y = bool(p.get("mirror_y") if "mirror_y" in p else p.get("mirror", False))
        if base_name.lower().endswith("_r") and len(base_name) > 2 and base_name[:-2].lower() in mirrored_left_stems:
            continue
        at_pre = _as_vec3(p.get("at", p.get("pos", p.get("position"))), (0.0, 0.0, 0.0))
        if mirror_y:
            if abs(at_pre[1]) < 0.004 and not re.search(r"_(?:l|r|left|right|fl|fr|bl|br)$", base_name, re.I):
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
                if not isinstance(st, dict):
                    continue
                rx_val = abs(_as_float(st.get("rx", st.get("r", st.get("radius"))), 0.0))
                ry_val = abs(_as_float(st.get("ry", st.get("rz", st.get("r", st.get("radius")))), 0.0))
                if rx_val <= 0.006 and ry_val <= 0.006:
                    rx_val = ry_val = 0.06
                elif rx_val <= 0.006:
                    rx_val = ry_val
                elif ry_val <= 0.006:
                    ry_val = rx_val
                stations.append({
                    "z": round(_as_float(st.get("z"), 0.0), 5),
                    "rx": round(max(0.008, rx_val), 5),
                    "ry": round(max(0.008, ry_val), 5),
                    "ox": round(_as_float(st.get("ox"), 0.0), 5),
                    "oy": round(_as_float(st.get("oy"), 0.0), 5),
                    "squareness": round(max(1.2, min(8.0, _as_float(st.get("squareness"), 2.0))), 3),
                })
            if len(stations) >= 2:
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
                    prof.append([
                        round(max(0.0, abs(_as_float(pt[0], 0.05))), 5),
                        round(_as_float(pt[1], 0.0), 5),
                    ])
            if len(prof) >= 2 and any(pt[0] > 0.002 for pt in prof):
                part_out["primitive"] = "lathe"
                part_out["profile"] = prof
                part_out["segments"] = int(max(8, min(48, round(_as_float(p.get("segments"), 20)))))
                if p.get("flute_count"):
                    part_out["flute_count"] = int(max(0, min(32, round(_as_float(p["flute_count"], 0)))))
                    part_out["flute_amp"] = round(max(0.0, min(0.35, _as_float(p.get("flute_amp"), 0.02))), 4)
            else:
                prim = "capsule"

        if prim == "extrude_poly":
            raw_pts = p.get("points") if isinstance(p.get("points"), list) else []
            pts: list[list[float]] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    pts.append([round(_as_float(pt[0], 0.0), 5), round(_as_float(pt[1], 0.0), 5)])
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
            r = max(0.004, abs(_as_float(p.get("r", p.get("radius", 0.06)), 0.06)))
            length = max(0.0, abs(_as_float(p.get("len", p.get("length", p.get("h", 0.18))), 0.18)))
            axis = str(p.get("axis") or "z").strip().lower()
            if axis not in ("x", "y", "z"):
                axis = "z"
            part_out["primitive"] = "capsule"
            part_out["r"] = round(r, 5)
            part_out["len"] = round(length, 5)
            part_out["axis"] = axis
            part_out["segments"] = int(max(8, min(36, round(_as_float(p.get("segments"), 20)))))
            part_out["rings"] = int(max(4, min(16, round(_as_float(p.get("rings"), 8)))))
        elif prim == "sphere":
            r = max(0.004, abs(_as_float(p.get("r", p.get("radius", 0.10)), 0.10)))
            part_out["primitive"] = "sphere"
            part_out["r"] = round(r, 5)
            part_out["segments"] = int(max(10, min(36, round(_as_float(p.get("segments"), 20)))))
            part_out["rings"] = int(max(6, min(24, round(_as_float(p.get("rings"), 14)))))
        elif prim == "cone":
            rb = max(0.0, abs(_as_float(p.get("r_bottom", p.get("radius_bottom", p.get("r", 0.08))), 0.08)))
            rt = max(0.0, abs(_as_float(p.get("r_top", p.get("radius_top", 0.01)), 0.01)))
            if rb < 0.004 and rt < 0.004:
                rb = 0.05
            h = max(0.006, abs(_as_float(p.get("h", p.get("height", p.get("len", 0.16))), 0.16)))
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
        elif "primitive" not in part_out:
            sz = [max(0.006, abs(v)) for v in _as_vec3(p.get("size"), (0.20, 0.20, 0.20))]
            bev = max(0.0, min(min(sz) * 0.42, _as_float(p.get("bevel"), min(sz) * 0.10)))
            part_out["primitive"] = "beveled_box"
            part_out["size"] = [round(v, 5) for v in sz]
            part_out["bevel"] = round(bev, 5)
            part_out["segments"] = int(max(1, min(4, round(_as_float(p.get("segments"), 2)))))

        parts_out.append(part_out)

    result = {
        "version": 1,
        "asset": asset_out,
        "materials": mats_out,
        "parts": parts_out,
    }
    if parts_out:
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
    norm = normalize_blueprint_dict(parsed, name=name, archetype=archetype)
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
    prim = p.get("primitive")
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
    return (
        x_lo * sc[0], x_hi * sc[0],
        y_lo * sc[1], y_hi * sc[1],
        z_lo * sc[2], z_hi * sc[2],
    )


def _part_local_sample_points(p: dict[str, Any]) -> list[tuple[float, float, float]]:
    """Return tight local-space extremal sample points (scaled by part.scale) matching Rust `geom.rs`."""
    sc = _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))
    prim = p.get("primitive")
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


_PLANAR_NAME_RE = re.compile(
    r"(?:wing_?(?:membrane|web|flap|sheet|cloth|panel)|membrane|sail|dorsal_?fin|tail_?fin|cape|banner|flag|blade_?flat)",
    re.I,
)
_TAIL_NAME_RE = re.compile(r"(?:^|_)tail(?:_|$|\d)", re.I)
_WING_NAME_RE = re.compile(r"(?:^|_)wing(?:_|$|\d)", re.I)
_TORSO_NAME_RE = re.compile(r"(?:^|_)(?:torso|body|chest|ribcage|spine_guard|belly|abdomen|chassis|hull|fuselage)(?:_|$|\d)", re.I)
_LEG_NAME_RE = re.compile(r"(?:^|_)(?:leg|thigh|shin|calf|femur|tibia|foreleg|hindleg|hind_leg|front_leg|back_leg)(?:_|$|\d)", re.I)
_HEAD_NECK_RE = re.compile(r"(?:^|_)(?:head|neck|skull|snout|jaw|muzzle|cranium)(?:_|$|\d)", re.I)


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

    torso_boxes: list[tuple[list[float], list[float]]] = []
    leg_boxes: list[tuple[list[float], list[float]]] = []
    has_head_or_neck = False
    has_tail = False
    for p, pboxes in boxes_by_part:
        nm = str(p.get("name") or "")
        if _TORSO_NAME_RE.search(nm):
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

        if _TORSO_NAME_RE.search(nm) and (has_head_or_neck or has_tail) and len(parts) >= 6:
            asset_cat = str((bp.get("asset") or {}).get("category") or "").strip().lower()
            is_upright_biped = (asset_cat == "biped") or (
                not has_tail and total_z > 1.15 * total_x and span_z > span_x
            )
            if is_upright_biped:
                # Upright humanoids/orcs/mechs naturally have shoulders wider (Y) than chest depth (X).
                # Only flag a bloated sphere/ball torso that is wider AND deeper than it is tall.
                if span_y > 1.35 * max(span_z, 0.12) and span_x > 1.10 * max(span_z, 0.12):
                    findings.append({
                        "code": "BLOATED_BLOB_TORSO",
                        "severity": "major",
                        "part": nm,
                        "issue": (
                            f"Upright torso '{nm}' is bloated like a ball (span_y={span_y:.2f}m, "
                            f"span_x={span_x:.2f}m vs height span_z={span_z:.2f}m)."
                        ),
                        "fix_hint": (
                            f"Slim `{nm}` chest depth (`rx`) and taper waist/pelvis stations so the "
                            "upright torso reads as athletic shoulders tapering to a narrower waist."
                        ),
                    })
            elif span_y > 1.15 * max(span_x, 0.12) and span_y > 0.42 * total_x:
                findings.append({
                    "code": "BLOATED_BLOB_TORSO",
                    "severity": "major",
                    "part": nm,
                    "issue": (
                        f"Body part '{nm}' is wider laterally (span_y={span_y:.2f}m) than its length "
                        f"(span_x={span_x:.2f}m), creating a round egg/blob silhouette."
                    ),
                    "fix_hint": (
                        f"Reduce `{nm}` lateral radius (`ry`) to <= 0.42 * torso length and taper chest, waist, "
                        "and pelvis stations so the body has a sleek articulated silhouette."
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
        all_boxes_flat: list[tuple[int, str, list[float], list[float]]] = []
        for idx, (p, pboxes) in enumerate(boxes_by_part):
            nm = str(p.get("name") or f"part_{idx}")
            for blo, bhi in pboxes:
                all_boxes_flat.append((idx, nm, blo, bhi))
        for idx, (p, pboxes) in enumerate(boxes_by_part):
            if str(p.get("tier") or "primary").lower() != "primary":
                continue
            nm = str(p.get("name") or f"part_{idx}")
            blo, bhi = pboxes[0]
            best_d = math.inf
            best_other = ""
            best_vec = [0.0, 0.0, 0.0]
            for oidx, onm, olo, ohi in all_boxes_flat:
                if oidx == idx:
                    continue
                d, vec = _aabb_gap(blo, bhi, olo, ohi)
                if d < best_d:
                    best_d, best_other, best_vec = d, onm, vec
            if math.isfinite(best_d) and best_d > 0.06:
                findings.append({
                    "code": "DETACHED_PRIMARY_PART",
                    "severity": "major",
                    "part": nm,
                    "issue": f"Primary part '{nm}' floats {best_d:.3f}m away from nearest part '{best_other}'.",
                    "fix_hint": (
                        f"Translate '{nm}' by [{best_vec[0]:+.3f}, {best_vec[1]:+.3f}, {best_vec[2]:+.3f}]m "
                        f"(plus >=0.02m overlap) so it connects solidly to '{best_other}'."
                    ),
                })

    return findings


def _fmt3(x: float, y: float, z: float) -> str:
    return f"({x:.3f}, {y:.3f}, {z:.3f})"


def synthesize_pack_bd(
    slug: str,
    archetype: str,
    *,
    blueprint: dict[str, Any] | None = None,
) -> tuple[str, list[str], str | None]:
    """Generate a 100% engine-valid BoneDry `.bd` wrapper around `build/<slug>_mesh.glb`.

    Returns ``(bd_script_text, clips_list, state_machine_name_or_none)``.
    Bone positions are automatically scaled to the sculpted blueprint's bounding box so
    both tiny creatures (e.g. a 0.35m cat) and monumental structures (e.g. a 10m castle)
    bind cleanly via ``skeleton() | bone(...) | bind_skin()``.
    """
    lo, hi = estimate_blueprint_bounds(blueprint or {})
    cx = 0.5 * (lo[0] + hi[0])
    cy = 0.5 * (lo[1] + hi[1])
    z_min = max(0.0, lo[2])
    span_x = max(0.20, hi[0] - lo[0])
    span_y = max(0.16, hi[1] - lo[1])
    span_z = max(0.25, hi[2] - z_min)
    mesh_rel = f"build/{slug}_mesh.glb"

    if archetype == "biped":
        h = max(0.60, span_z)
        s = h / 1.72
        hip_y = max(0.05, min(0.14 * s, span_y * 0.24))
        sh_y = max(0.09, min(0.21 * s, span_y * 0.36))
        el_y = sh_y + 0.14 * s
        wr_y = sh_y + 0.26 * s
        bd = "\n".join([
            f"// Auto-scaffolded AgentRig biped wrapper for {slug} (archetype: biped)",
            f'asset_body = load("{mesh_rel}")',
            "rig = asset_body",
            f'  | skeleton("{slug}")',
            f'  | bone("pelvis", head={_fmt3(cx, cy, z_min + 0.51 * h)}, tail={_fmt3(cx, cy, z_min + 0.62 * h)}, tag="pelvis")',
            f'  | bone("spine", parent="pelvis", head={_fmt3(cx, cy, z_min + 0.62 * h)}, tail={_fmt3(cx, cy, z_min + 0.74 * h)}, tag="spine")',
            f'  | bone("chest", parent="spine", head={_fmt3(cx, cy, z_min + 0.74 * h)}, tail={_fmt3(cx, cy, z_min + 0.86 * h)}, tag="chest")',
            f'  | bone("head", parent="chest", head={_fmt3(cx, cy, z_min + 0.86 * h)}, tail={_fmt3(cx, cy, z_min + 0.98 * h)}, tag="head")',
            f'  | bone("thigh_L", parent="pelvis", head={_fmt3(cx, cy + hip_y, z_min + 0.51 * h)}, tail={_fmt3(cx, cy + hip_y, z_min + 0.27 * h)}, tag="leg_L")',
            f'  | bone("shin_L", parent="thigh_L", head={_fmt3(cx, cy + hip_y, z_min + 0.27 * h)}, tail={_fmt3(cx, cy + hip_y, z_min + 0.03 * h)}, tag="leg_L")',
            f'  | bone("foot_L", parent="shin_L", head={_fmt3(cx, cy + hip_y, z_min + 0.03 * h)}, tail={_fmt3(cx + 0.08 * s, cy + hip_y, z_min + 0.02 * h)}, tag="foot_L")',
            f'  | bone("thigh_R", parent="pelvis", head={_fmt3(cx, cy - hip_y, z_min + 0.51 * h)}, tail={_fmt3(cx, cy - hip_y, z_min + 0.27 * h)}, tag="leg_R")',
            f'  | bone("shin_R", parent="thigh_R", head={_fmt3(cx, cy - hip_y, z_min + 0.27 * h)}, tail={_fmt3(cx, cy - hip_y, z_min + 0.03 * h)}, tag="leg_R")',
            f'  | bone("foot_R", parent="shin_R", head={_fmt3(cx, cy - hip_y, z_min + 0.03 * h)}, tail={_fmt3(cx + 0.08 * s, cy - hip_y, z_min + 0.02 * h)}, tag="foot_R")',
            f'  | bone("upper_arm_L", parent="chest", head={_fmt3(cx, cy + sh_y, z_min + 0.80 * h)}, tail={_fmt3(cx, cy + el_y, z_min + 0.65 * h)}, tag="arm_L")',
            f'  | bone("forearm_L", parent="upper_arm_L", head={_fmt3(cx, cy + el_y, z_min + 0.65 * h)}, tail={_fmt3(cx, cy + wr_y, z_min + 0.52 * h)}, tag="arm_L")',
            f'  | bone("upper_arm_R", parent="chest", head={_fmt3(cx, cy - sh_y, z_min + 0.80 * h)}, tail={_fmt3(cx, cy - el_y, z_min + 0.65 * h)}, tag="arm_R")',
            f'  | bone("forearm_R", parent="upper_arm_R", head={_fmt3(cx, cy - el_y, z_min + 0.65 * h)}, tail={_fmt3(cx, cy - wr_y, z_min + 0.52 * h)}, tag="arm_R")',
            '  | bind_skin(mesh="asset_body", res=32, mode="cor")',
            "",
            "idle = rig",
            '  | animate(name="idle", duration=1.5, fps=30, loop=true)',
            "  | idle_breathe(amp=0.8)",
            "",
            "walk = rig",
            '  | animate(name="walk", duration=0.9, fps=30, loop=true)',
            "  | walk_cycle(speed=1.1)",
            "",
            "run = rig",
            '  | animate(name="run", duration=0.7, fps=30, loop=true)',
            "  | run_cycle(speed=2.8)",
            "",
            "pack = pack_clips([idle, walk, run])",
            "  | state_machine(",
            '      name="BipedSM",',
            '      entry="idle",',
            "      transitions=[",
            '        ("idle", "walk", 0.20, "speed > 0.2"),',
            '        ("walk", "run", 0.18, "speed > 2.0"),',
            '        ("run", "walk", 0.20, "speed <= 2.0"),',
            '        ("walk", "idle", 0.25, "speed <= 0.2")',
            "      ]",
            "    )",
            "  | lint(swept_collision=false)",
            "",
        ])
        return bd, ["idle", "walk", "run"], "BipedSM"

    if archetype == "quadruped":
        # Place canonical quadruped bones proportionally inside the sculpted mesh AABB.
        body_z = z_min + 0.56 * span_z
        knee_z = z_min + 0.28 * span_z
        paw_z = z_min + 0.02 * span_z
        x_pelvis = cx - 0.22 * span_x
        x_spine = cx
        x_chest = cx + 0.20 * span_x
        x_neck = cx + 0.34 * span_x
        x_head = cx + 0.44 * span_x
        x_tail1 = cx - 0.34 * span_x
        x_tail2 = cx - 0.46 * span_x
        leg_y = max(0.03, min(0.24 * span_y, 0.22 * span_x))
        trot_speed = max(0.6, min(2.4, span_x * 1.4))
        gallop_speed = max(1.2, min(4.5, span_x * 2.6))
        bd = "\n".join([
            f"// Auto-scaffolded AgentRig quadruped wrapper for {slug} (archetype: quadruped)",
            f'asset_body = load("{mesh_rel}")',
            "rig = asset_body",
            f'  | skeleton("{slug}")',
            f'  | bone("pelvis", head={_fmt3(x_pelvis, cy, body_z)}, tail={_fmt3(x_spine, cy, body_z + 0.02 * span_z)}, tag="pelvis")',
            f'  | bone("spine", parent="pelvis", head={_fmt3(x_spine, cy, body_z + 0.02 * span_z)}, tail={_fmt3(x_chest, cy, body_z + 0.04 * span_z)}, tag="spine")',
            f'  | bone("chest", parent="spine", head={_fmt3(x_chest, cy, body_z + 0.04 * span_z)}, tail={_fmt3(x_neck, cy, body_z + 0.14 * span_z)}, tag="chest")',
            f'  | bone("neck", parent="chest", head={_fmt3(x_neck, cy, body_z + 0.14 * span_z)}, tail={_fmt3(x_head, cy, z_min + 0.84 * span_z)}, tag="neck")',
            f'  | bone("head", parent="neck", head={_fmt3(x_head, cy, z_min + 0.84 * span_z)}, tail={_fmt3(x_head + 0.10 * span_x, cy, z_min + 0.88 * span_z)}, tag="head")',
            f'  | bone("tail_1", parent="pelvis", head={_fmt3(x_pelvis, cy, body_z)}, tail={_fmt3(x_tail1, cy, body_z + 0.05 * span_z)}, tag="tail")',
            f'  | bone("tail_2", parent="tail_1", head={_fmt3(x_tail1, cy, body_z + 0.05 * span_z)}, tail={_fmt3(x_tail2, cy, body_z + 0.14 * span_z)}, tag="tail")',
            f'  | bone("thigh_FL", parent="chest", head={_fmt3(x_chest, cy + leg_y, body_z)}, tail={_fmt3(x_chest, cy + leg_y, knee_z)}, tag="leg_FL")',
            f'  | bone("shin_FL", parent="thigh_FL", head={_fmt3(x_chest, cy + leg_y, knee_z)}, tail={_fmt3(x_chest, cy + leg_y, paw_z)}, tag="foot_FL")',
            f'  | bone("thigh_FR", parent="chest", head={_fmt3(x_chest, cy - leg_y, body_z)}, tail={_fmt3(x_chest, cy - leg_y, knee_z)}, tag="leg_FR")',
            f'  | bone("shin_FR", parent="thigh_FR", head={_fmt3(x_chest, cy - leg_y, knee_z)}, tail={_fmt3(x_chest, cy - leg_y, paw_z)}, tag="foot_FR")',
            f'  | bone("thigh_BL", parent="pelvis", head={_fmt3(x_pelvis, cy + leg_y, body_z)}, tail={_fmt3(x_pelvis, cy + leg_y, knee_z)}, tag="leg_BL")',
            f'  | bone("shin_BL", parent="thigh_BL", head={_fmt3(x_pelvis, cy + leg_y, knee_z)}, tail={_fmt3(x_pelvis, cy + leg_y, paw_z)}, tag="foot_BL")',
            f'  | bone("thigh_BR", parent="pelvis", head={_fmt3(x_pelvis, cy - leg_y, body_z)}, tail={_fmt3(x_pelvis, cy - leg_y, knee_z)}, tag="leg_BR")',
            f'  | bone("shin_BR", parent="thigh_BR", head={_fmt3(x_pelvis, cy - leg_y, knee_z)}, tail={_fmt3(x_pelvis, cy - leg_y, paw_z)}, tag="foot_BR")',
            '  | bind_skin(mesh="asset_body", res=32, mode="cor")',
            "",
            "idle = rig",
            '  | animate(name="idle", duration=1.6, fps=30, loop=true)',
            "  | idle_breathe(amp=0.45)",
            "",
            "trot = rig",
            '  | animate(name="trot", duration=0.8, fps=30, loop=true)',
            f'  | quadruped_gait("trot", speed={trot_speed:.2f})',
            "",
            "gallop = rig",
            '  | animate(name="gallop", duration=0.6, fps=30, loop=true)',
            f'  | quadruped_gait("gallop", speed={gallop_speed:.2f})',
            "",
            "pack = pack_clips([idle, trot, gallop])",
            "  | state_machine(",
            '      name="QuadrupedSM",',
            '      entry="idle",',
            "      transitions=[",
            '        ("idle", "trot", 0.20, "speed > 0.1"),',
            '        ("trot", "gallop", 0.20, "speed > 2.5"),',
            '        ("gallop", "trot", 0.20, "speed <= 2.5"),',
            '        ("trot", "idle", 0.25, "speed <= 0.1")',
            "      ]",
            "    )",
            "  | lint(swept_collision=false)",
            "",
        ])
        return bd, ["idle", "trot", "gallop"], "QuadrupedSM"

    # Architecture or generic prop/creature: grounded root + upper spine bone with gentle ambient idle.
    # Single-clip assets omit state_machine() so Godot never sees an empty transitions table.
    amp = 0.12 if archetype == "architecture" else 0.35
    z1 = z_min + 0.35 * span_z
    z2 = z_min + 0.72 * span_z
    z3 = z_min + 0.96 * span_z
    bd = "\n".join([
        f"// Auto-scaffolded AgentRig wrapper for {slug} (archetype: {archetype})",
        f'asset_body = load("{mesh_rel}")',
        "rig = asset_body",
        f'  | skeleton("{slug}")',
        f'  | bone("pelvis", head={_fmt3(cx, cy, z_min + 0.02 * span_z)}, tail={_fmt3(cx, cy, z1)}, tag="pelvis")',
        f'  | bone("spine", parent="pelvis", head={_fmt3(cx, cy, z1)}, tail={_fmt3(cx, cy, z2)}, tag="spine")',
        f'  | bone("chest", parent="spine", head={_fmt3(cx, cy, z2)}, tail={_fmt3(cx, cy, z3)}, tag="chest")',
        '  | bind_skin(mesh="asset_body", res=24, mode="cor")',
        "",
        "idle = rig",
        '  | animate(name="idle", duration=2.0, fps=30, loop=true)',
        f"  | idle_breathe(amp={amp:.2f})",
        "",
        "pack = pack_clips([idle])",
        "  | lint(swept_collision=false)",
        "",
    ])
    return bd, ["idle"], None


def synthesize_manifest(
    name: str,
    slug: str,
    archetype: str,
    clips: list[str],
    state_machine: str | None,
    *,
    brief: str = "",
    custom_questions: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build a complete, gate-ready `manifest.yml` with tailored discriminative vision-judge checks."""
    label = name.strip() or slug.replace("_", " ").title()
    brief_hint = f" ({brief.strip()})" if brief.strip() else ""

    if archetype == "quadruped":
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
                "q": "Is the subject an unrelated flat rectangular plate with circular holes?",
                "want": "no",
            },
        ]

    if custom_questions:
        existing_ids = {str(q.get("id") or "") for q in questions}
        valid_views = {"three_quarter", "side_profile", "front", "back", "upper_closeup", "beauty", "opposite_three_quarter"}
        inserted: list[dict[str, str]] = []
        for idx_q, cq in enumerate(custom_questions[:4]):
            if not isinstance(cq, dict):
                continue
            qtxt = str(cq.get("q") or "").strip()
            if len(qtxt) < 16:
                continue
            qid = re.sub(r"[^a-z0-9_]+", "_", str(cq.get("id") or f"anatomy_check_{idx_q + 1}").lower()).strip("_") or f"anatomy_check_{idx_q + 1}"
            if qid in existing_ids:
                qid = f"{qid}_spec"
            existing_ids.add(qid)
            vw = str(cq.get("view") or "three_quarter").strip().lower()
            if vw not in valid_views:
                vw = "three_quarter"
            wnt = str(cq.get("want") or "yes").strip().lower()
            if wnt not in ("yes", "no"):
                wnt = "yes"
            inserted.append({"id": qid, "view": vw, "q": qtxt[:260], "want": wnt})
        if inserted:
            questions = questions[:1] + inserted + questions[1:]

    manifest: dict[str, Any] = {
        "id": f"{slug}/v1",
        "rig": "skeleton_bind_skin",
        "mesh_blueprint": "blueprint.yml",
        "mesh_out": f"build/{slug}_mesh.glb",
        "script": f"{slug}_pack.bd",
        "render_mode": "architecture" if archetype == "architecture" else "character",
        "fps": 30,
        "clips": list(clips),
        "expect": {
            "clips_count": len(clips),
            "animations_min": len(clips),
            "rig_mode": "skinned",
        },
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
        "judge_questions": questions,
    }
    if state_machine:
        manifest["state_machine"] = state_machine
    if brief.strip():
        manifest["brief"] = brief.strip()
    return manifest


SCAFFOLD_SYSTEM = """You are a senior 3D game-asset technical director and sculptor authoring a strict JSON Blueprint for AgentRig's Rust `agentrig-kit` procedural sculptor.
STRICT OUTPUT FORMAT: Reply with ONLY one valid raw JSON object (`{"version":1,"asset":{...},"materials":{...},"parts":[...]}`) — NO markdown fences (no ```), NO prose, NO comments, NO extra symbols before `{` or after `}`. Double-quote all keys/strings, no trailing commas.
SKELETON-FIRST STRUCTURAL DISCIPLINE (so ANY complex design reads cleanly on pass #1):
- Coordinate system: right-handed Z-up meters, +X forward, +Y left, -Y right, Z=0 ground plane.
- Build an unmistakable PRIMARY STRUCTURAL SKELETON first (torso/chassis with ground clearance, articulated legs/supports down to Z=0, connected neck+head/front, trailing tail/rear, outward lateral wings/arms/fins) BEFORE adding spikes or trim.
- EXACT EULER XYZ TABLE (`R = Rz * Ry * Rx`) for local `+Z` (`loft`, `cone`, `capsule(axis="z")`, `lathe`):
  * UP (+Z): `rot: [0.0, 0.0, 0.0]` | DOWN (-Z): `rot: [0.0, 180.0, 0.0]`
  * FORWARD (+X — torso, snout, prow, barrel): `rot: [0.0, 90.0, 0.0]` (angled up-forward neck: `[0.0, 55.0, 0.0]`)
  * BACKWARD (-X — tail, exhaust, rudder, cape): `rot: [0.0, -90.0, 0.0]` — NEVER `[0, 90, 0]` on a tail (that drives the tail forward inside the torso!).
  * OUTWARD LEFT (+Y — wings, arms, fins, booms, outriggers): `rot: [-90.0, 0.0, 0.0]` (swept slightly back: `[-90.0, 0.0, -20.0]`) — NEVER Z-only yaw `[0, 0, angle]` (that points a loft straight UP!).
  * Every `loft` station MUST have BOTH `rx > 0` AND `ry > 0` (never 0).
- PRIMITIVE-TO-FORM LAW:
  * Use `extrude_poly` or thin `beveled_box` for flat/planar wing membranes, webs, fins, blades, sails, capes — NEVER `lathe` (`lathe` revolves 360 deg into a vertical cup/vase!).
  * Use `lathe` strictly for radially symmetric turned forms (towers, domes, nozzles, wheels, goblets).
  * Use upper + lower tapered `loft`/`beveled_box` jaws for creature snouts — NEVER a yellow/tan cone unless sculpting a bird beak.
- GROUND CLEARANCE & ANTI-BLOB LAW:
  * On any legged creature/walker/mech, raise the torso cleanly (`torso_bottom_z >= 0.25 * total_height`) so legs visibly span from `Z=0.0` up to hip/shoulder sockets — NEVER bury legs inside a giant round egg belly!
  * Never make a torso/body wider in Y than it is long in X on an articulated creature.
- SYMMETRY & ATTACHMENT LAW:
  * Set `mirror_y: true` ONLY on left-side (`+Y`, `at[1] > 0`) parts — NEVER author both `foo_L` and `foo_R` with `mirror_y: true`!
  * Author 14 to 28 distinct, clearly named parts across Primary -> Secondary -> Tertiary tiers with 3-5 contrasting PBR materials, `subdiv_levels: 1` + `smooth_passes: 2..4` on organic forms, and `crease_deg: 45` on hard surfaces.
  * Every attached part MUST physically overlap its parent by >= 0.02 m (zero floating gaps), and all feet/paws/foundations must rest cleanly at `Z = 0.0`."""


PLANNER_SYSTEM = """You are a Lead 3D Technical Director designing the structural skeleton plan and visual verification rubric for ANY complex 3D asset BEFORE coordinates are authored.
STRICT OUTPUT FORMAT: Reply with ONLY one valid raw JSON object — NO markdown fences, NO prose, NO comments.
Coordinate system: Z-up meters, +X forward, +Y left, -Y right, Z=0 ground.
Exact Euler XYZ table for local +Z (`loft`/`cone`/`capsule`/`lathe`):
- +Z (UP): [0, 0, 0] | -Z (DOWN): [0, 180, 0]
- +X (FORWARD): [0, 90, 0] | -X (BACKWARD tail/rear): [0, -90, 0]
- +Y (OUTWARD LEFT wings/arms/fins): [-90, 0, 0] | -Y (RIGHT): use mirror_y=true on the +Y part!
Flat webs/membranes/fins/blades/sails MUST use `extrude_poly` or thin `beveled_box` (NEVER `lathe`).
Return JSON matching:
{
  "skeleton_summary": "1-2 sentence structural silhouette layout",
  "bounds_m": {"length_x": 2.4, "width_y": 2.6, "height_z": 1.4, "torso_bottom_z": 0.45},
  "structural_parts": [
    {"part": "torso", "role": "body", "extends_along": "+X", "primitive": "loft", "rot_deg": [0, 90, 0], "mirror_y": false, "world_span": "x:-0.6..0.5, z:0.45..0.95"}
  ],
  "anti_patterns": ["3-4 specific geometric mistakes to avoid for this subject"],
  "judge_questions": [
    {"id": "short_snake_id", "view": "three_quarter|side_profile|front", "q": "Specific, falsifiable yes/no question checking an iconic silhouette or anatomical feature", "want": "yes"}
  ]
}"""


def _archetype_guidance(name: str, archetype: str) -> str:
    if archetype == "quadruped":
        return (
            f"Archetype: QUADRUPED ({name}).\n"
            "- Face +X (head at +X, tail at -X), body centered at Y=0, all 4 paws/hooves resting cleanly on Z=0.0.\n"
            "- Include: HORIZONTAL tapered multi-station `loft` torso/ribcage (`rot: [0.0, 90.0, 0.0]` so local Z runs along +X, with full rounded `rx` AND `ry` >= 0.06m!), overlapping haunches, arched neck (`rot: [0.0, 35.0, 0.0]`), sculpted head (`sphere`/`loft` cranium + distinct horizontal muzzle + nose tip + mirrored glossy eyes + mirrored pointed ears with inner-ear cones), 4 articulated legs anchored cleanly INTO the torso/haunches (upper thigh + lower shin + paws resting at `Z = 0.0` via `mirror_y: true` on front & back pairs), and a curved multi-segment tail overlapping the rear pelvis, plus secondary details (collar/bell or mane/whisker pads/claws).\n"
            "- Typical scale: cat ~0.35-0.45m tall & ~0.55m long; dog/wolf ~0.65m tall; horse ~1.5m tall. Keep all parts seamlessly overlapped/joined with zero gaps."
        )
    if archetype == "biped":
        return (
            f"Archetype: BIPED ({name}).\n"
            "- Upright humanoid standing on Z=0.0, facing +X, ~1.72m tall.\n"
            "- Include: grounded boots/feet at Z=0.0, mirrored legs (shins + thighs), pelvis/belt with buckle, contoured `loft` torso/jacket/cuirass, mirrored shoulders/pauldrons + upper arms + forearms + hands, neck + sculpted head + headwear/hair/helmet + facial features, plus iconic props/accessories.\n"
            "- Keep every limb seamlessly anchored into torso/joints with zero floating parts."
        )
    if archetype == "architecture":
        return (
            f"Archetype: ARCHITECTURE ({name}).\n"
            "- Grounded foundation plinth resting cleanly at Z=0.0, facing +X (main gate/entrance on +X side), ~4.0-8.0m wide.\n"
            "- Include: stone/brick foundation base, outer curtain walls + merlons/battlements, mirrored corner towers (`lathe`/`loft` cylinders with conical `roof_slate` spires + finials), central elevated keep/hall, recessed arched gatehouse with wooden door + iron portcullis bars + flanking torches/banners (`woven_cloth` / `emissive_accent`), and windows/buttresses.\n"
            "- Ensure every tower, wall, roof, and crenelation overlaps cleanly into the structure below (zero floating roofs or bricks)."
        )
    return (
        f"Archetype: COMPLEX HERO CREATURE / VEHICLE / PROP ({name}).\n"
        "- SKELETON FIRST: Centered at X=0, Y=0, facing +X, lowest feet/base resting cleanly at Z=0.0.\n"
        "- Proportions & Ground Clearance: If the subject has legs/supports, lift the main torso/chassis cleanly off the ground (`torso_bottom_z >= 0.25 * height`) with articulated upper + lower legs down to `Z=0.0` (never stubby feet poking out of a ground-scraping egg).\n"
        "- Directional Appendages: Front/neck/snout extends toward `+X` (`rot: [0, 90, 0]` or `[0, 55, 0]`, sculpted upper+lower jaws — no cone beak unless a bird). Any tail/exhaust/rudder extends BACKWARD toward `-X` (`rot: [0, -90, 0]`, NEVER `[0, 90, 0]`). Any wings/arms/fins/outriggers fan OUTWARD laterally along `+Y` (`rot: [-90, 0, -15]` with `mirror_y: true` on `+Y` left parts ONLY, and flat `extrude_poly` or thin `beveled_box` membranes — NEVER `lathe`).\n"
        "- Build 14-26 distinct named parts across Primary -> Secondary -> Tertiary tiers with 3-5 contrasting PBR materials, every part overlapping its parent by >=0.02m (zero detached necks or floating parts)."
    )


_DIR_TO_ROT: dict[str, list[float]] = {
    "+z": [0.0, 0.0, 0.0],
    "-z": [0.0, 180.0, 0.0],
    "+x": [0.0, 90.0, 0.0],
    "-x": [0.0, -90.0, 0.0],
    "+y": [-90.0, 0.0, 0.0],
    "-y": [90.0, 0.0, 0.0],
}


def _sanitize_skeleton_plan(raw_obj: Any) -> dict[str, Any] | None:
    """Validate and enforce exact Euler orientation consistency on a Stage-1 skeleton plan."""
    if not isinstance(raw_obj, dict):
        return None
    summary = str(raw_obj.get("skeleton_summary") or "").strip()
    sparts_in = raw_obj.get("structural_parts")
    if not summary and not isinstance(sparts_in, list):
        return None
    sparts_out: list[dict[str, Any]] = []
    if isinstance(sparts_in, list):
        for item in sparts_in[:18]:
            if not isinstance(item, dict):
                continue
            pname = str(item.get("part") or "").strip()
            if not pname:
                continue
            ext = str(item.get("extends_along") or "").strip().lower().replace(" ", "")
            prim = str(item.get("primitive") or "loft").strip().lower()
            if prim == "lathe" and _PLANAR_NAME_RE.search(pname):
                prim = "extrude_poly"
            rot = _as_vec3(item.get("rot_deg"), (0.0, 0.0, 0.0))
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
                "extends_along": ext.upper() if ext else "+Z",
                "primitive": prim,
                "rot_deg": rot,
                "mirror_y": bool(item.get("mirror_y", False)),
                "world_span": str(item.get("world_span") or "").strip()[:80],
            })
    anti = [str(a).strip()[:160] for a in (raw_obj.get("anti_patterns") or []) if str(a).strip()][:5]
    qs_out: list[dict[str, str]] = []
    for cq in (raw_obj.get("judge_questions") or [])[:4]:
        if isinstance(cq, dict) and str(cq.get("q") or "").strip():
            qs_out.append({
                "id": str(cq.get("id") or "").strip(),
                "view": str(cq.get("view") or "three_quarter").strip().lower(),
                "q": str(cq.get("q") or "").strip()[:260],
                "want": str(cq.get("want") or "yes").strip().lower(),
            })
    bounds = raw_obj.get("bounds_m") if isinstance(raw_obj.get("bounds_m"), dict) else {}
    return {
        "skeleton_summary": summary[:320],
        "bounds_m": bounds,
        "structural_parts": sparts_out,
        "anti_patterns": anti,
        "judge_questions": qs_out,
    }


def plan_asset_skeleton(
    name: str,
    archetype: str,
    model: Any,
    *,
    brief: str = "",
) -> dict[str, Any] | None:
    """Stage-1 Thinking Pass: design a clean structural skeleton, axis table, anti-patterns,
    and subject-specific vision judge questions BEFORE authoring raw blueprint coordinates.
    """
    user_lines = [
        f"Design the Stage-1 structural skeleton plan and 3-4 detailed visual verification questions for: **{name}** (archetype: {archetype}).",
    ]
    if brief.strip():
        user_lines.append(f"Design brief: {brief.strip()}")
    user_lines += [
        "Focus on an unmistakable, anatomically/structurally sound skeleton silhouette FIRST (not an egg/blob).",
        "Specify exact `extends_along` (`+X`, `-X`, `+Y`, `+Z`, `-Z`), verified `rot_deg`, proper primitives (`extrude_poly` for flat membranes/fins, never `lathe`), ground clearance (`torso_bottom_z`), and falsifiable yes/no `judge_questions` across `three_quarter`, `side_profile`, and `front` views that a vision model and decision director can use to verify and guide refinements.",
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
    plan_tokens = 2048 if is_local_cpu else 4096
    try:
        try:
            reply = model.complete(msgs, max_tokens=plan_tokens, response_format={"type": "json_object"})
        except TypeError:
            reply = model.complete(msgs, max_tokens=plan_tokens)
    except Exception as e:  # noqa: BLE001
        print(f"[scaffold:{slugify_asset(name)}] stage-1 plan skipped ({type(e).__name__}: {str(e)[:160]})")
        return None
    raw = (reply or "").strip()
    raw = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<think>.*?</think>", " ", raw, flags=re.S | re.I).strip()
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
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
        for sp in plan["structural_parts"][:16]:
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
        _archetype_guidance(name, archetype),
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
            previous_yaml.strip()[: (2400 if compact else 6000)],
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


def find_bonedry_binary(repo_root: Path = ROOT) -> Path | None:
    """Locate compiled `bonedry` binary if present."""
    for cand in (
        os.environ.get("BONEDRY_BIN", ""),
        str(repo_root / "target" / "release" / "bonedry"),
        str(repo_root / "target" / "debug" / "bonedry"),
        shutil.which("bonedry") or "",
    ):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def verify_scaffold_dir(
    recipe_dir: Path,
    *,
    repo_root: Path = ROOT,
    verify_gate: bool = True,
    allow_major_warnings: bool = False,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify a scaffolded recipe directory using `agentrig-kit sculpt` + `critic` (+ full pipeline gate if available)."""
    manifest = yaml.safe_load((recipe_dir / "manifest.yml").read_text(encoding="utf-8")) or {}
    bp_path = recipe_dir / str(manifest.get("mesh_blueprint") or "blueprint.yml")
    mesh_out = recipe_dir / str(manifest.get("mesh_out") or "build/mesh.glb")
    mesh_out.parent.mkdir(parents=True, exist_ok=True)
    details: dict[str, Any] = {}

    if bp_path.is_file():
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

        cdata = _run_critic()
        # If exact vertex-level GLB min_z differs from ground_z (e.g. due to subdiv/smooth shrinkage or
        # complex loft rotations), deterministically re-snap `at[2]` in blueprint.yml and re-sculpt once.
        if isinstance(cdata, dict) and bp_path.is_file():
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

    if verify_gate and find_bonedry_binary(repo_root) is not None:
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
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
                msg = " | ".join(line.strip() for line in tail[-4:] if line.strip())[:450]
                return False, f"run_pipeline gate failed: {msg}", details
            if rep_path.exists():
                try:
                    details["gate"] = json.loads(rep_path.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    pass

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
) -> dict[str, Path]:
    """Write `blueprint.yml`, `<slug>_pack.bd`, `manifest.yml`, and `improve.yml` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bp_path = out_dir / "blueprint.yml"
    bp_path.write_text(
        yaml.safe_dump(blueprint, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    bd_text, clips, sm_name = synthesize_pack_bd(slug, archetype, blueprint=blueprint)
    bd_path = out_dir / f"{slug}_pack.bd"
    bd_path.write_text(bd_text, encoding="utf-8")

    manifest = synthesize_manifest(name, slug, archetype, clips, sm_name, brief=brief, custom_questions=custom_questions)
    man_path = out_dir / "manifest.yml"
    man_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    imp_path = out_dir / "improve.yml"
    imp_path.write_text("version: 1\naxes: []\n", encoding="utf-8")

    return {
        "blueprint": bp_path,
        "pack_bd": bd_path,
        "manifest": man_path,
        "improve": imp_path,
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
) -> dict[str, Any]:
    """End-to-end LLM Blueprint authoring + normalization + gate verification with self-repair retries."""
    slug = slugify_asset(name)
    archetype = classify_archetype(name, brief)

    if models is None:
        models = providers.text_models("text", providers_path)
    if not models:
        raise RuntimeError("no text models configured in providers.yml for auto-scaffolding")

    skill_lessons = ""
    if skill_state_path and Path(skill_state_path).is_file():
        st = skill_state.load(Path(skill_state_path))
        skill_lessons = skill_state.lessons_text(st)

    last_error = ""
    last_yaml = ""
    attempts: list[dict[str, Any]] = []
    total_tries = max(1, 1 + int(max_repairs))
    remote_ms = [m for m in models if getattr(m, "provider", None) and providers.judge_vision.is_remote_endpoint(m.provider.base_url)]
    local_ms = [m for m in models if m not in remote_ms]
    ordered_attempts: list[Any]
    if remote_ms and local_ms and models[0] in remote_ms:
        # Try primary (Step 5) + secondary cloud -> smoke-tested fastest free NIM model -> local CPU Gemma.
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
            brief=brief,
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
            last_error = f"model unreachable: {e}"
            attempts.append({"attempt": attempt + 1, "model": (getattr(model, "model", None) or getattr(model, "id", "?")), "error": last_error})
            print(f"[scaffold:{slug}] {last_error}")
            continue

        bp, status = parse_blueprint_yaml(reply, name=name, archetype=archetype)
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
                "details": details,
            }

        if written["blueprint"].is_file():
            last_yaml = written["blueprint"].read_text(encoding="utf-8")
        last_error = vmsg
        attempts.append({"attempt": attempt + 1, "model": (getattr(model, "model", None) or getattr(model, "id", "?")), "error": last_error})
        print(f"[scaffold:{slug}] verify failed: {last_error}")

    raise RuntimeError(f"failed to scaffold '{name}' after {total_tries} attempt(s): {last_error}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Auto-scaffold a brand-new sculpted PBR AgentRig recipe.")
    ap.add_argument("--name", required=True, help="Asset name, e.g. 'Cat', 'Dragon', 'Medieval Castle'")
    ap.add_argument("--brief", default="", help="Optional natural-language design brief")
    ap.add_argument("--out", help="Output recipe directory (defaults to recipes/<slug>/v1)")
    ap.add_argument("--providers", default=str(HERE / "providers.yml"), help="providers.yml path")
    ap.add_argument("--skill-state", help="Optional skills/state.yml path for distilled lessons")
    ap.add_argument("--max-repairs", type=int, default=3, help="Max self-repair retries on sculpt/gate errors")
    ap.add_argument("--no-gate", action="store_true", help="Skip full BoneDry run_pipeline gate check")
    ap.add_argument("--report", help="Optional JSON report output path")
    args = ap.parse_args(argv)

    slug = slugify_asset(args.name)
    out_dir = Path(args.out) if args.out else (ROOT / "recipes" / slug / "v1")
    res = scaffold_new_recipe(
        args.name,
        out_dir,
        brief=args.brief,
        providers_path=Path(args.providers) if args.providers else None,
        skill_state_path=Path(args.skill_state) if args.skill_state else None,
        verify_gate=not args.no_gate,
        max_repairs=args.max_repairs,
    )
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
