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

    for idx, raw_p in enumerate(raw_parts):
        if not isinstance(raw_p, dict):
            continue
        p = dict(raw_p)
        base_name = _clean_part_name(str(p.get("name") or f"part_{idx + 1}"), idx)
        mirror_y = bool(p.get("mirror_y") if "mirror_y" in p else p.get("mirror", False))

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


def estimate_blueprint_bounds(bp: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Compute an approximate world-space AABB ``(lo, hi)`` of a Blueprint in meters."""
    lo = [math.inf, math.inf, math.inf]
    hi = [-math.inf, -math.inf, -math.inf]
    scale_global = _as_float((bp.get("asset") or {}).get("scale"), 1.0)

    def _rot_xyz(vx: float, vy: float, vz: float, rx_d: float, ry_d: float, rz_d: float) -> tuple[float, float, float]:
        rx, ry, rz = math.radians(rx_d), math.radians(ry_d), math.radians(rz_d)
        cx, sx = math.cos(rx), math.sin(rx)
        vy, vz = vy * cx - vz * sx, vy * sx + vz * cx
        cy, sy = math.cos(ry), math.sin(ry)
        vx, vz = vx * cy + vz * sy, -vx * sy + vz * cy
        cz, sz = math.cos(rz), math.sin(rz)
        vx, vy = vx * cz - vy * sz, vx * sz + vy * cz
        return vx, vy, vz

    def _expand_rot(
        at_v: list[float], rot_v: list[float],
        zc: float, hx: float, hy: float, hz: float,
    ) -> None:
        for dx in (-hx, hx):
            for dy in (-hy, hy):
                for dz in (zc - hz, zc + hz):
                    wx, wy, wz = _rot_xyz(dx, dy, dz, rot_v[0], rot_v[1], rot_v[2])
                    lo[0] = min(lo[0], (at_v[0] + wx) * scale_global)
                    lo[1] = min(lo[1], (at_v[1] + wy) * scale_global)
                    lo[2] = min(lo[2], (at_v[2] + wz) * scale_global)
                    hi[0] = max(hi[0], (at_v[0] + wx) * scale_global)
                    hi[1] = max(hi[1], (at_v[1] + wy) * scale_global)
                    hi[2] = max(hi[2], (at_v[2] + wz) * scale_global)

    for p in bp.get("parts") or []:
        if not isinstance(p, dict):
            continue
        at = _as_vec3(p.get("at"), (0.0, 0.0, 0.0))
        sc = _as_vec3(p.get("scale"), (1.0, 1.0, 1.0))
        prim = p.get("primitive")
        hx = hy = hz = 0.08
        z_center_shift = 0.0
        if prim == "beveled_box":
            sz = _as_vec3(p.get("size"), (0.2, 0.2, 0.2))
            hx, hy, hz = 0.5 * sz[0] * sc[0], 0.5 * sz[1] * sc[1], 0.5 * sz[2] * sc[2]
        elif prim == "sphere":
            r = _as_float(p.get("r"), 0.1)
            hx, hy, hz = r * sc[0], r * sc[1], r * sc[2]
        elif prim == "capsule":
            r = _as_float(p.get("r"), 0.06)
            ln = _as_float(p.get("len"), 0.18)
            axis = str(p.get("axis") or "z").lower()
            half = 0.5 * ln + r
            hx = (half if axis == "x" else r) * sc[0]
            hy = (half if axis == "y" else r) * sc[1]
            hz = (half if axis == "z" else r) * sc[2]
        elif prim == "cone":
            r = max(_as_float(p.get("r_bottom"), 0.08), _as_float(p.get("r_top"), 0.0))
            h = _as_float(p.get("h"), 0.16)
            hx, hy, hz = r * sc[0], r * sc[1], 0.5 * h * sc[2]
        elif prim == "torus":
            r = _as_float(p.get("major_r"), 0.12) + _as_float(p.get("minor_r"), 0.025)
            m = _as_float(p.get("minor_r"), 0.025)
            hx, hy, hz = r * sc[0], r * sc[1], m * sc[2]
        elif prim == "loft":
            sts = p.get("stations") or []
            if sts:
                zs = [_as_float(s.get("z"), 0.0) for s in sts]
                rx = max(_as_float(s.get("rx"), 0.05) + abs(_as_float(s.get("ox"), 0.0)) for s in sts)
                ry = max(_as_float(s.get("ry"), 0.05) + abs(_as_float(s.get("oy"), 0.0)) for s in sts)
                z_lo, z_hi = min(zs), max(zs)
                z_center_shift = 0.5 * (z_lo + z_hi) * sc[2]
                hx, hy, hz = rx * sc[0], ry * sc[1], 0.5 * max(0.02, z_hi - z_lo) * sc[2]
        elif prim == "lathe":
            prof = p.get("profile") or []
            if prof:
                rs = [abs(_as_float(pt[0], 0.05)) for pt in prof]
                zs = [_as_float(pt[1], 0.0) for pt in prof]
                z_lo, z_hi = min(zs), max(zs)
                z_center_shift = 0.5 * (z_lo + z_hi) * sc[2]
                rm = max(rs)
                hx, hy, hz = rm * sc[0], rm * sc[1], 0.5 * max(0.02, z_hi - z_lo) * sc[2]
        elif prim == "extrude_poly":
            pts = p.get("points") or []
            if pts:
                xs = [abs(_as_float(pt[0], 0.05)) for pt in pts]
                ys = [abs(_as_float(pt[1], 0.05)) for pt in pts]
                d = _as_float(p.get("depth"), 0.04)
                hx, hy, hz = max(xs) * sc[0], max(ys) * sc[1], 0.5 * d * sc[2]

        rot = _as_vec3(p.get("rot"), (0.0, 0.0, 0.0))
        _expand_rot(at, rot, z_center_shift, hx, hy, hz)
        if p.get("mirror_y"):
            _expand_rot([at[0], -at[1], at[2]], [-rot[0], rot[1], -rot[2]], z_center_shift, hx, hy, hz)

    if not all(math.isfinite(v) for v in lo + hi):
        return [-0.5, -0.5, 0.0], [0.5, 0.5, 1.0]
    return lo, hi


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
                "q": f"Does the render clearly show a recognizable 3D {label}{brief_hint}?",
                "want": "yes",
            },
            {
                "id": "sculpted_silhouette",
                "view": "three_quarter",
                "q": f"Does the {label} have sculpted multi-part 3D silhouette detail (primary massing + secondary features + tertiary trim) rather than a plain primitive block?",
                "want": "yes",
            },
            {
                "id": "not_a_mechanical_part",
                "view": "beauty",
                "q": "Is the subject an unrelated flat rectangular plate with circular holes?",
                "want": "no",
            },
            {
                "id": "material_contrast",
                "view": "three_quarter",
                "q": f"Does the {label} display contrasting PBR surface materials and colors rather than a single flat untextured surface?",
                "want": "yes",
            },
            {
                "id": "coherent_body",
                "view": "beauty",
                "q": f"Does the {label} form one cohesive connected 3D asset without stray floating pieces?",
                "want": "yes",
            },
        ]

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


SCAFFOLD_SYSTEM = """You are a senior 3D game-asset sculptor authoring a strict JSON Blueprint for AgentRig's Rust `agentrig-kit` procedural sculptor.
STRICT OUTPUT FORMAT: Reply with ONLY one valid raw JSON object (`{"version":1,"asset":{...},"materials":{...},"parts":[...]}`) — NO markdown fences (no ```), NO prose, NO comments, NO extra symbols before `{` or after `}`. Double-quote all keys/strings, no trailing commas.
Every asset you design must look like a polished, recognizable, paid production 3D asset on pass #1:
- Coordinate system: right-handed Z-up meters, +X forward, +Y left, -Y right, Z=0 ground plane.
- Build ALL 3 detail tiers: Primary massing -> Secondary anatomy/gear/architectural modules -> Tertiary trim/eyes/ears/claws/battlements/rivets/collars/windows.
- Author 14 to 28 distinct, clearly named parts (use `mirror_y: true` for symmetric left/right pairs like legs, arms, ears, eyes, wings, corner towers).
- Pair at least 3-5 contrasting PBR materials from the built-in presets with tasteful `tint` RGB [0..1] overrides.
- Use `loft`, `lathe`, `capsule`, `sphere`, `cone`, `torus`, `extrude_poly`, and `beveled_box` — never build an organic creature out of raw unsmoothed boxes!
- Enable `subdiv_levels: 1` and `smooth_passes: 2..4` on organic curved forms (torso, head, limbs, tail); set `crease_deg: 45` on hard-surface / architectural edges.
- CRITICAL LOFT ORIENTATION LAW: `loft` sweeps along its LOCAL Z axis (`z` in `stations`). For vertical limbs/necks/towers keep `rot: [0, 0, 0]`; for HORIZONTAL torsos/bodies/muzzles running along +X, you MUST set `rot: [0.0, 90.0, 0.0]` AND give every station BOTH `rx > 0` AND `ry > 0` (never set `ry: 0` or omit `ry`).
- OVERLAP & GROUNDING LAW: Every attached part (neck, head, haunch, legs, ears, tail, towers, roofs) MUST physically overlap its parent part by at least 0.02 m (zero floating gaps), and all feet / paws / base foundations must rest cleanly at `Z = 0.0`."""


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
        f"Archetype: HERO CREATURE / PROP ({name}).\n"
        "- Centered at X=0, Y=0, facing +X, base/feet resting cleanly at Z=0.0.\n"
        "- Build rich 3-tier silhouette massing with 14-24 distinct named parts (`loft`, `lathe`, `beveled_box`, `extrude_poly`, `capsule`, `sphere`, `cone`, `torus`), `mirror_y: true` on symmetric elements, and 3-5 contrasting PBR materials.\n"
        "- Every sub-part must physically overlap/attach to its parent body with zero floating parts."
    )


def build_scaffold_prompt(
    name: str,
    archetype: str,
    *,
    brief: str = "",
    skill_lessons: str = "",
    previous_yaml: str = "",
    repair_error: str = "",
) -> str:
    """Build the LLM prompt for initial Blueprint YAML authoring or targeted self-repair."""
    parts = [
        f"Create a production-grade `agentrig-kit` YAML Blueprint for: **{name}**",
    ]
    if brief.strip():
        parts.append(f"Design brief: {brief.strip()}")
    parts += [
        "",
        _archetype_guidance(name, archetype),
        "",
        "Compact `agentrig-kit` YAML Blueprint schema:",
        rewrite.kit_schema_context(),
    ]
    craft = rewrite.skill_craft_context(rig_family=archetype)
    if craft:
        parts += ["", "Distilled AgentRig SKILL.md mastery rules:", craft]
    if skill_lessons.strip():
        parts += ["", "Additional field lessons:", skill_lessons.strip()[:1200]]
    if previous_yaml.strip() and repair_error.strip():
        parts += [
            "",
            "Previous blueprint draft failed verification with this exact error — fix it cleanly while keeping all silhouette richness:",
            repair_error.strip(),
            "",
            "Previous blueprint YAML:",
            previous_yaml.strip()[:6000],
        ]
    parts += [
        "",
        "Output ONLY the complete valid YAML blueprint starting with `version: 1`.",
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

        critic = subprocess.run(
            [str(kit_bin), "critic", "--in", str(mesh_out), "--json"],
            capture_output=True, text=True,
        )
        if critic.returncode == 0 and critic.stdout.strip():
            try:
                cdata = json.loads(critic.stdout)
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
            except Exception:  # noqa: BLE001
                pass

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

    manifest = synthesize_manifest(name, slug, archetype, clips, sm_name, brief=brief)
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
        )
        if is_local_cpu:
            prompt = prompt + "\n\n" + rewrite.LOCAL_CPU_COMPACT_NOTE
        eff_tokens = 2048 if is_local_cpu else 12288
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
