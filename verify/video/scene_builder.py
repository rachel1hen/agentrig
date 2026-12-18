#!/usr/bin/env python3
"""Parallel Multi-Actor & Procedural Environment Scene Builder for `agentrig-video`.

Breaks a natural-language movie prompt into independent scene assets that can be
prepared in parallel (both across GitHub Actions fan-out jobs and locally via
ThreadPoolExecutor):
  1. `plan`             -> `scene_manifest.json` (hero + monsters/co-stars + biome + action beats)
  2. `prep-actors`      -> validates every actor GLB via `scene_precheck.py` and inspects clips
  3. `prep-environment` -> generates deterministic procedural world layout (`environment.json`):
                           terrain heightfield, trail clearing, instanced trees/grass/rocks/props,
                           sky palette, lighting rig, and atmospheric particles
  4. `prep-audio`       -> pre-synthesizes narration/SFX `audio.wav` + ARKit `lipsync.json`

Supports rich outdoor & cinematic biomes:
  `forest`, `grassland`, `citadel`, `volcanic`, `desert`, `snow`, `studio`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
for _p in (str(HERE), str(VERIFY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_synth  # noqa: E402
import scene_precheck  # noqa: E402
import storyboard as sb  # noqa: E402

VALID_ENVIRONMENTS = ("auto", "forest", "grassland", "citadel", "volcanic", "desert", "snow", "studio")

HERO_KEYWORDS: dict[str, tuple[str, ...]] = {
    "biped": ("knight", "warrior", "hero", "paladin", "soldier", "biped", "swordsman", "fighter", "hunter", "ranger", "adventurer", "champion", "human", "character"),
    "dragon": ("dragon", "wyvern", "drake"),
    "cat": ("cat", "kitten", "feline", "panther", "tiger", "lion"),
    "dog": ("dog", "hound", "wolf", "pup", "canine"),
    "quadruped": ("horse", "steed", "stallion", "quadruped", "mount", "unicorn", "pony"),
    "orc": ("orc", "ogre", "troll", "goblin"),
}

ENEMY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "orc": ("monster", "monsters", "orc", "orcs", "goblin", "goblins", "troll", "trolls", "ogre", "ogres", "beast", "beasts", "creature", "creatures", "enemy", "enemies", "foe", "foes", "bandit", "bandits", "fiend", "demon", "horde", "raider", "raiders"),
    "dragon": ("dragon", "wyvern", "drake"),
    "dog": ("wolf", "wolves", "hound", "hounds", "hellhound"),
}

ENVIRONMENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "forest": ("forest", "woods", "woodland", "jungle", "grove", "trees", "pine", "glade", "timber", "canopy", "wilderness"),
    "grassland": ("grassland", "grasslands", "meadow", "plains", "field", "fields", "prairie", "savanna", "hills", "valley", "pasture", "green"),
    "citadel": ("citadel", "castle", "fortress", "courtyard", "temple", "ruins", "arena", "forge", "stone", "keep", "dungeon", "palace", "tower"),
    "volcanic": ("volcano", "volcanic", "lava", "magma", "inferno", "hell", "cavern", "crater", "ash", "obsidian", "ember"),
    "desert": ("desert", "dune", "dunes", "sand", "canyon", "oasis", "mesa", "wasteland", "badlands"),
    "snow": ("snow", "snowy", "winter", "glacier", "ice", "icy", "tundra", "frost", "frozen", "alpine", "blizzard", "mountain"),
}

BIOME_PALETTES: dict[str, dict[str, Any]] = {
    "forest": {
        "sky_top": "#2f6fa8",
        "sky_horizon": "#c9dfbe",
        "fog_color": "#b9d0b1",
        "fog_density": 0.024,
        "ground_primary": "#385c2b",
        "ground_secondary": "#4f7537",
        "trail_color": "#7b6246",
        "key_color": "#fff2cf",
        "key_intensity": 2.4,
        "hemi_sky": "#9ed2ff",
        "hemi_ground": "#2d4521",
        "rim_color": "#d8f0b8",
        "tree_count": 46,
        "grass_count": 320,
        "rock_count": 26,
        "flower_count": 70,
        "hill_amp": 0.55,
        "tree_style": "deciduous_and_pine",
        "particle_color": "#f6f0a6",
        "particle_count": 45,
        "hdri": "warm_cafe_hdri",
    },
    "grassland": {
        "sky_top": "#2a76c9",
        "sky_horizon": "#e8ebd0",
        "fog_color": "#d6e2cc",
        "fog_density": 0.017,
        "ground_primary": "#4e7c32",
        "ground_secondary": "#6d9a3f",
        "trail_color": "#947855",
        "key_color": "#fff5d6",
        "key_intensity": 2.6,
        "hemi_sky": "#b0dcff",
        "hemi_ground": "#46682c",
        "rim_color": "#ffe9b8",
        "tree_count": 16,
        "grass_count": 420,
        "rock_count": 18,
        "flower_count": 110,
        "hill_amp": 0.65,
        "tree_style": "broadleaf",
        "particle_color": "#fff7bf",
        "particle_count": 40,
        "hdri": "warm_cafe_hdri",
    },
    "citadel": {
        "sky_top": "#2a2742",
        "sky_horizon": "#d68452",
        "fog_color": "#694c4c",
        "fog_density": 0.022,
        "ground_primary": "#58565b",
        "ground_secondary": "#434247",
        "trail_color": "#6d6760",
        "key_color": "#ffd2a1",
        "key_intensity": 2.5,
        "hemi_sky": "#8a98bf",
        "hemi_ground": "#3c3532",
        "rim_color": "#ff9f5a",
        "tree_count": 0,
        "grass_count": 24,
        "rock_count": 16,
        "pillar_count": 14,
        "flower_count": 0,
        "hill_amp": 0.0,
        "tree_style": "none",
        "particle_color": "#ffae52",
        "particle_count": 36,
        "hdri": "warm_cafe_hdri",
    },
    "volcanic": {
        "sky_top": "#1c0e14",
        "sky_horizon": "#7a2c1c",
        "fog_color": "#421c16",
        "fog_density": 0.032,
        "ground_primary": "#262124",
        "ground_secondary": "#382c2c",
        "trail_color": "#4d352e",
        "key_color": "#ff8d4d",
        "key_intensity": 2.4,
        "hemi_sky": "#99422b",
        "hemi_ground": "#1a1112",
        "rim_color": "#ff5722",
        "tree_count": 0,
        "grass_count": 0,
        "rock_count": 40,
        "flower_count": 0,
        "hill_amp": 0.75,
        "tree_style": "none",
        "particle_color": "#ff7a29",
        "particle_count": 65,
        "hdri": "neon_tech_studio",
    },
    "desert": {
        "sky_top": "#2b6eb5",
        "sky_horizon": "#f0c98d",
        "fog_color": "#e3be8a",
        "fog_density": 0.019,
        "ground_primary": "#c79e63",
        "ground_secondary": "#b5894f",
        "trail_color": "#a87c45",
        "key_color": "#ffefc9",
        "key_intensity": 2.7,
        "hemi_sky": "#a8d2ff",
        "hemi_ground": "#8f6b3e",
        "rim_color": "#ffd384",
        "tree_count": 4,
        "grass_count": 45,
        "rock_count": 28,
        "flower_count": 0,
        "hill_amp": 0.7,
        "tree_style": "scrub",
        "particle_color": "#f5dfb0",
        "particle_count": 30,
        "hdri": "warm_cafe_hdri",
    },
    "snow": {
        "sky_top": "#315b8c",
        "sky_horizon": "#dbe9f6",
        "fog_color": "#cadce9",
        "fog_density": 0.022,
        "ground_primary": "#d9e4ee",
        "ground_secondary": "#bfcfde",
        "trail_color": "#9fb1c2",
        "key_color": "#eef6ff",
        "key_intensity": 2.3,
        "hemi_sky": "#c4e0ff",
        "hemi_ground": "#7c94ad",
        "rim_color": "#9cd2ff",
        "tree_count": 32,
        "grass_count": 0,
        "rock_count": 24,
        "flower_count": 0,
        "hill_amp": 0.65,
        "tree_style": "snow_pine",
        "particle_color": "#ffffff",
        "particle_count": 70,
        "hdri": "studio_softbox",
    },
    "studio": {
        "sky_top": "#181e2c",
        "sky_horizon": "#1f2738",
        "fog_color": "#1a2130",
        "fog_density": 0.035,
        "ground_primary": "#262f40",
        "ground_secondary": "#202836",
        "trail_color": "#262f40",
        "key_color": "#fff4e4",
        "key_intensity": 2.2,
        "hemi_sky": "#c8dcff",
        "hemi_ground": "#1c2230",
        "rim_color": "#b4d2ff",
        "tree_count": 0,
        "grass_count": 0,
        "rock_count": 0,
        "flower_count": 0,
        "hill_amp": 0.0,
        "tree_style": "none",
        "particle_color": "#d6e4ff",
        "particle_count": 0,
        "hdri": "studio_softbox",
    },
}


def discover_available_casts(repo_root: Path = ROOT) -> dict[str, str]:
    mdir = repo_root / "docs" / "assets" / "models"
    by_kind: dict[str, list[tuple[int, Path]]] = {}
    if mdir.is_dir():
        for fp in mdir.iterdir():
            if not fp.is_file():
                continue
            m = re.match(r"^([a-z][a-z0-9-]*)_v(\d+)\.glb$", fp.name)
            if m:
                by_kind.setdefault(m.group(1), []).append((int(m.group(2)), fp))
    out: dict[str, str] = {}
    for kind, items in sorted(by_kind.items()):
        items.sort(key=lambda t: t[0])
        out[kind] = items[-1][1].relative_to(repo_root).as_posix()
    return out


def inspect_glb_clips(glb_rel: str, repo_root: Path = ROOT) -> list[str]:
    import struct
    p = Path(glb_rel)
    if not p.is_absolute():
        p = repo_root / p
    if not p.is_file():
        return []
    try:
        with p.open("rb") as fh:
            hdr = fh.read(20)
            if len(hdr) < 20 or hdr[:4] != b"glTF":
                return []
            jlen, jtype = struct.unpack_from("<II", hdr, 12)
            if jtype != 0x4E4F534A or jlen <= 0:
                return []
            gltf = json.loads(fh.read(jlen).decode("utf-8", errors="replace"))
        anims = gltf.get("animations") or []
        return [str(a.get("name") or f"clip_{i}") for i, a in enumerate(anims) if isinstance(a, dict)]
    except Exception:  # noqa: BLE001
        return []


def infer_environment(prompt: str, override: str = "auto") -> str:
    ov = str(override or "auto").strip().lower()
    if ov in BIOME_PALETTES:
        return ov
    low = (prompt or "").lower()
    scores: dict[str, int] = {}
    for biome, kws in ENVIRONMENT_KEYWORDS.items():
        hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b", low))
        if hits:
            scores[biome] = hits
    if not scores:
        return "studio"
    if scores.get("forest") and scores.get("grassland"):
        return "forest"
    return max(scores.items(), key=lambda kv: kv[1])[0]


def _pick_clip(clips: list[str], preferred: tuple[str, ...]) -> str:
    low_map = {c.lower(): c for c in clips}
    for want in preferred:
        if want in low_map:
            return low_map[want]
    for want in preferred:
        for k, orig in low_map.items():
            if want in k:
                return orig
    return clips[0] if clips else ""


def _prompt_has_combat(prompt: str) -> bool:
    low = (prompt or "").lower()
    return any(
        re.search(rf"\b{re.escape(w)}\b", low)
        for w in ("attack", "attacking", "slash", "slashing", "strike", "striking", "fight", "fighting", "battle", "combat", "slay", "charge", "charging", "ambush", "clash", "defeat", "monster", "monsters", "orc", "orcs", "enemy", "enemies")
    )


def _prompt_has_running(prompt: str) -> bool:
    low = (prompt or "").lower()
    return any(
        re.search(rf"\b{re.escape(w)}\b", low)
        for w in ("run", "running", "sprint", "sprinting", "charge", "charging", "dash", "dashing", "gallop", "galloping", "chase", "chasing", "rush", "rushing")
    )


def extract_scene_actors(
    prompt: str,
    *,
    hero_cast: str = "auto",
    extra_cast: str = "auto",
    repo_root: Path = ROOT,
) -> list[dict[str, Any]]:
    avail = discover_available_casts(repo_root)
    low = (prompt or "").lower()

    hero_kind = ""
    hero_glb = ""
    raw_hero = str(hero_cast or "auto").strip()
    if raw_hero and raw_hero.lower() != "auto":
        direct = Path(raw_hero)
        if direct.is_file():
            hero_kind, hero_glb = direct.stem.split("_")[0], str(direct)
        elif (repo_root / raw_hero).is_file():
            hero_kind, hero_glb = Path(raw_hero).stem.split("_")[0], raw_hero
        elif raw_hero.lower() in avail:
            hero_kind, hero_glb = raw_hero.lower(), avail[raw_hero.lower()]
        else:
            hero_kind, hero_glb = raw_hero.lower(), sb.latest_model_glb(raw_hero.lower(), repo_root=repo_root)
    else:
        best_kind = ""
        best_hits = 0
        for kind, kws in HERO_KEYWORDS.items():
            if kind not in avail:
                continue
            hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b", low))
            if kind == "biped" and hits > 0:
                hits += 1
            if hits > best_hits:
                best_hits = hits
                best_kind = kind
        if best_kind:
            hero_kind, hero_glb = best_kind, avail[best_kind]
        elif "biped" in avail:
            hero_kind, hero_glb = "biped", avail["biped"]
        elif avail:
            hero_kind = next(iter(avail))
            hero_glb = avail[hero_kind]
        else:
            hero_kind, hero_glb = "biped", sb.latest_model_glb("biped", repo_root=repo_root)

    hero_clips = inspect_glb_clips(hero_glb, repo_root=repo_root)
    actors: list[dict[str, Any]] = [
        {
            "id": "hero",
            "role": "hero",
            "kind": hero_kind,
            "glb": hero_glb,
            "clips": hero_clips,
            "scale": 1.0,
            "tint": None,
        }
    ]

    raw_extra = str(extra_cast or "auto").strip().lower()
    if raw_extra == "none":
        return actors

    enemy_kind = ""
    enemy_count = 0
    if raw_extra and raw_extra != "auto":
        if raw_extra in avail:
            enemy_kind = raw_extra
            enemy_count = 2 if raw_extra == "orc" else 1
        elif (repo_root / raw_extra).is_file():
            enemy_kind = Path(raw_extra).stem.split("_")[0]
            avail[enemy_kind] = raw_extra
            enemy_count = 1
    else:
        plural_monster = bool(re.search(r"\b(monsters|orcs|goblins|trolls|ogres|enemies|foes|beasts|creatures|bandits|wolves|horde|pack)\b", low))
        for ekind, kws in ENEMY_KEYWORDS.items():
            if ekind not in avail:
                continue
            if ekind == hero_kind and not plural_monster:
                continue
            hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b", low))
            if hits > 0:
                enemy_kind = ekind
                enemy_count = 2 if (plural_monster and ekind != "dragon") else 1
                break
        # Generic plural-monster prompts ("monsters", "enemies") name no specific
        # kind; without this fallback such a scene casts an empty enemy cast even
        # when enemy assets exist, and the self-test's auto-path assert then fails
        # on discover_available_casts() disagreeing with the manifest.
        if not enemy_kind and plural_monster:
            for ekind in ENEMY_KEYWORDS:
                if ekind != hero_kind and ekind in avail:
                    enemy_kind = ekind
                    enemy_count = 1
                    break

    if enemy_kind and enemy_kind in avail and enemy_count > 0:
        e_glb = avail[enemy_kind]
        e_clips = inspect_glb_clips(e_glb, repo_root=repo_root)
        variants = [
            {"scale": 1.08 if enemy_kind == "orc" else 1.0, "tint": None},
            {"scale": 0.94, "tint": "#6e8a62"},
            {"scale": 1.14, "tint": "#7c6a58"},
        ]
        for idx in range(min(3, enemy_count)):
            v = variants[idx % len(variants)]
            actors.append({
                "id": f"enemy_{idx + 1}",
                "role": "enemy",
                "kind": enemy_kind,
                "glb": e_glb,
                "clips": e_clips,
                "scale": v["scale"],
                "tint": v["tint"],
            })

    return actors


def build_actor_choreography(
    actors: list[dict[str, Any]],
    *,
    duration_s: float,
    prompt: str,
    environment: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dur = max(2.0, float(duration_s))
    has_enemies = any(a.get("role") == "enemy" for a in actors)
    is_running = _prompt_has_running(prompt) or (environment in ("forest", "grassland", "desert", "snow") and has_enemies)
    is_combat = _prompt_has_combat(prompt) or has_enemies

    t_run_end = round(dur * 0.44, 3)
    t_slash_1 = round(dur * 0.56, 3)
    t_slash_2 = round(dur * 0.78, 3)
    impacts: list[dict[str, Any]] = []

    choreo_actors: list[dict[str, Any]] = []
    enemies = [a for a in actors if a.get("role") == "enemy"]

    for a in actors:
        item = dict(a)
        clips = list(a.get("clips") or [])
        if a.get("role") == "hero":
            c_run = _pick_clip(clips, ("run", "sprint", "gallop", "walk", "trot", "idle"))
            c_sprint = _pick_clip(clips, ("sprint", "run", "gallop", "walk", "idle"))
            c_slash = _pick_clip(clips, ("slash", "slash_heavy", "run", "idle"))
            c_heavy = _pick_clip(clips, ("slash_heavy", "slash", "idle"))
            c_guard = _pick_clip(clips, ("walk_guard", "idle", "walk"))

            if has_enemies and is_running:
                item["tracks"] = [
                    {"t": 0.0, "x": 0.0, "z": -5.6, "yaw_deg": 0.0, "clip": c_run, "state": "run"},
                    {"t": round(dur * 0.25, 3), "x": 0.0, "z": -2.8, "yaw_deg": 0.0, "clip": c_sprint, "state": "sprint"},
                    {"t": t_run_end, "x": 0.0, "z": -0.75, "yaw_deg": 12.0, "clip": c_slash, "state": "attack"},
                    {"t": t_slash_1, "x": 0.15, "z": -0.45, "yaw_deg": 18.0, "clip": c_slash, "state": "attack"},
                    {"t": round(dur * 0.68, 3), "x": -0.22, "z": -0.25, "yaw_deg": -24.0, "clip": c_heavy, "state": "attack"},
                    {"t": t_slash_2, "x": -0.32, "z": 0.05, "yaw_deg": -28.0, "clip": c_heavy, "state": "attack"},
                    {"t": dur, "x": -0.1, "z": 0.25, "yaw_deg": 8.0, "clip": c_guard, "state": "victory"},
                ]
                impacts.append({"t": round(t_run_end + 0.35, 3), "x": 0.45, "y": 1.15, "z": 0.35, "color": "#ffd166"})
                impacts.append({"t": round(dur * 0.73, 3), "x": -0.75, "y": 1.18, "z": 0.65, "color": "#ff9f43"})
            elif has_enemies:
                item["tracks"] = [
                    {"t": 0.0, "x": 0.0, "z": -2.2, "yaw_deg": 0.0, "clip": c_run, "state": "approach"},
                    {"t": round(dur * 0.35, 3), "x": 0.0, "z": -0.7, "yaw_deg": 10.0, "clip": c_slash, "state": "attack"},
                    {"t": round(dur * 0.72, 3), "x": -0.15, "z": -0.4, "yaw_deg": -15.0, "clip": c_heavy, "state": "attack"},
                    {"t": dur, "x": 0.0, "z": -0.2, "yaw_deg": 0.0, "clip": c_guard, "state": "victory"},
                ]
                impacts.append({"t": round(dur * 0.44, 3), "x": 0.35, "y": 1.15, "z": 0.45, "color": "#ffd166"})
            elif is_running:
                item["tracks"] = [
                    {"t": 0.0, "x": 0.0, "z": -4.8, "yaw_deg": 0.0, "clip": c_run, "state": "run"},
                    {"t": round(dur * 0.55, 3), "x": 0.0, "z": 0.0, "yaw_deg": 0.0, "clip": c_sprint if not is_combat else c_slash, "state": "attack" if is_combat else "sprint"},
                    {"t": dur, "x": 0.0, "z": 2.6 if not is_combat else 0.8, "yaw_deg": 0.0, "clip": c_guard if is_combat else c_run, "state": "finish"},
                ]
                if is_combat:
                    impacts.append({"t": round(dur * 0.62, 3), "x": 0.15, "y": 1.15, "z": 1.15, "color": "#ffd166"})
            else:
                item["tracks"] = [
                    {"t": 0.0, "x": 0.0, "z": 0.0, "yaw_deg": 0.0, "clip": _pick_clip(clips, ("idle", "walk")), "state": "idle"},
                    {"t": round(dur * 0.5, 3), "x": 0.0, "z": 0.0, "yaw_deg": 0.0, "clip": c_slash if is_combat else _pick_clip(clips, ("walk", "idle")), "state": "action"},
                    {"t": dur, "x": 0.0, "z": 0.0, "yaw_deg": 0.0, "clip": c_guard, "state": "idle"},
                ]
        else:
            e_idx = enemies.index(a)
            c_erush = _pick_clip(clips, ("run", "walk", "gallop", "trot", "idle"))
            c_eidle = _pick_clip(clips, ("idle", "walk"))
            is_dragon = a.get("kind") == "dragon"
            if e_idx == 0:
                sx, sz = (0.85, 4.6) if not is_dragon else (0.0, 5.2)
                ex, ez = (0.55, 0.72) if not is_dragon else (0.0, 1.95)
                rx, rz = (1.15, 2.05) if not is_dragon else (0.2, 2.65)
                item["tracks"] = [
                    {"t": 0.0, "x": sx, "z": sz, "yaw_deg": 190.0, "clip": c_erush, "state": "charge"},
                    {"t": t_run_end, "x": ex, "z": ez, "yaw_deg": 195.0, "clip": c_erush, "state": "engage"},
                    {"t": round(t_run_end + 0.42, 3), "x": rx, "z": rz, "yaw_deg": 205.0, "clip": c_eidle, "state": "stagger"},
                    {"t": dur, "x": rx + 0.35, "z": rz + 0.55, "yaw_deg": 210.0, "clip": c_eidle, "state": "retreat"},
                ]
            else:
                sx, sz = (-1.45, 5.4)
                ex, ez = (-0.95, 1.05)
                rx, rz = (-1.65, 2.45)
                item["tracks"] = [
                    {"t": 0.0, "x": sx, "z": sz, "yaw_deg": 165.0, "clip": c_erush, "state": "flank"},
                    {"t": round(dur * 0.55, 3), "x": ex, "z": ez, "yaw_deg": 158.0, "clip": c_erush, "state": "engage"},
                    {"t": round(dur * 0.76, 3), "x": rx, "z": rz, "yaw_deg": 148.0, "clip": c_eidle, "state": "stagger"},
                    {"t": dur, "x": rx - 0.35, "z": rz + 0.55, "yaw_deg": 142.0, "clip": c_eidle, "state": "retreat"},
                ]
        choreo_actors.append(item)

    return choreo_actors, impacts


def ground_height_at(x: float, z: float, *, hill_amp: float = 0.55, seed: int = 1) -> float:
    if hill_amp <= 0.001:
        return 0.0
    r_center = math.hypot(x, z)
    trail_dist = max(0.0, abs(x) - 2.3)
    clear_dist = max(0.0, r_center - 3.6)
    blend = min(1.0, min(trail_dist, clear_dist) / 4.2)
    if blend <= 0.0:
        return 0.0
    s = float(seed % 97) * 0.13
    h = (
        math.sin(x * 0.22 + s) * math.cos(z * 0.19 - s) * 0.65
        + math.sin((x + z) * 0.11 + s * 1.7) * 0.35
    )
    return round(max(-0.35, h * hill_amp * blend), 4)


def build_environment_spec(
    biome: str,
    *,
    prompt: str = "",
    seed: int | None = None,
) -> dict[str, Any]:
    b = biome if biome in BIOME_PALETTES else "studio"
    pal = dict(BIOME_PALETTES[b])
    if seed is None:
        digest = hashlib.sha256(f"{b}:{prompt}".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little") % 100000
    rng = random.Random(seed)
    hill_amp = float(pal["hill_amp"])

    def _safe_pos(min_r: float, max_r: float, corridor_x: float = 2.65) -> tuple[float, float]:
        for _ in range(40):
            ang = rng.uniform(0.0, math.tau)
            rad = rng.uniform(min_r, max_r)
            x = math.cos(ang) * rad
            z = math.sin(ang) * rad
            if abs(x) < corridor_x and -8.0 <= z <= 8.0:
                continue
            return round(x, 3), round(z, 3)
        return round(corridor_x + rng.uniform(1.0, 4.0), 3), round(rng.uniform(-8.0, 8.0), 3)

    trees: list[dict[str, Any]] = []
    for _ in range(int(pal.get("tree_count", 0))):
        x, z = _safe_pos(4.2, 22.0, corridor_x=3.1)
        y = ground_height_at(x, z, hill_amp=hill_amp, seed=seed)
        trees.append({
            "x": x, "y": y, "z": z,
            "scale": round(rng.uniform(0.82, 1.38), 3),
            "yaw": round(rng.uniform(0.0, math.tau), 3),
            "tint_shift": round(rng.uniform(-0.08, 0.08), 3),
        })

    rocks: list[dict[str, Any]] = []
    for _ in range(int(pal.get("rock_count", 0))):
        x, z = _safe_pos(3.6, 20.0, corridor_x=2.7)
        y = ground_height_at(x, z, hill_amp=hill_amp, seed=seed)
        rocks.append({
            "x": x, "y": y, "z": z,
            "sx": round(rng.uniform(0.45, 1.35), 3),
            "sy": round(rng.uniform(0.32, 0.95), 3),
            "sz": round(rng.uniform(0.45, 1.35), 3),
            "yaw": round(rng.uniform(0.0, math.tau), 3),
            "tint_shift": round(rng.uniform(-0.07, 0.07), 3),
        })

    grass: list[dict[str, Any]] = []
    for _ in range(int(pal.get("grass_count", 0))):
        x = round(rng.uniform(-16.0, 16.0), 3)
        z = round(rng.uniform(-16.0, 16.0), 3)
        if abs(x) < 1.35 and -7.5 <= z <= 7.5 and rng.random() < 0.72:
            continue
        y = ground_height_at(x, z, hill_amp=hill_amp, seed=seed)
        grass.append({
            "x": x, "y": y, "z": z,
            "scale": round(rng.uniform(0.7, 1.45), 3),
            "yaw": round(rng.uniform(0.0, math.tau), 3),
            "tint_shift": round(rng.uniform(-0.08, 0.08), 3),
        })

    flowers: list[dict[str, Any]] = []
    for _ in range(int(pal.get("flower_count", 0))):
        x, z = _safe_pos(2.8, 15.0, corridor_x=1.8)
        y = ground_height_at(x, z, hill_amp=hill_amp, seed=seed)
        flowers.append({
            "x": x, "y": y, "z": z,
            "scale": round(rng.uniform(0.75, 1.3), 3),
            "color": rng.choice(["#f4d35e", "#ee964b", "#f7f3e3", "#d883b7"]),
        })

    pillars: list[dict[str, Any]] = []
    p_cnt = int(pal.get("pillar_count", 0))
    for i in range(p_cnt):
        ang = (i / float(max(1, p_cnt))) * math.tau + 0.18
        rad = 8.2
        x = round(math.cos(ang) * rad, 3)
        z = round(math.sin(ang) * rad, 3)
        pillars.append({"x": x, "y": 0.0, "z": z, "height": round(rng.uniform(3.4, 4.6), 2), "torch": (i % 2 == 0)})

    return {
        "biome": b,
        "seed": seed,
        "palette": pal,
        "trees": trees,
        "rocks": rocks,
        "grass": grass,
        "flowers": flowers,
        "pillars": pillars,
    }


def plan_scene_manifest(
    prompt: str,
    *,
    mode: str = "3d_storyboard",
    hero_cast: str = "auto",
    extra_cast: str = "auto",
    environment: str = "auto",
    duration_s: float = 10.0,
    fps: int = 24,
    tts_engine: str = "auto",
    voice: str = "",
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    env_biome = infer_environment(prompt, override=environment)
    actors = extract_scene_actors(prompt, hero_cast=hero_cast, extra_cast=extra_cast, repo_root=repo_root)
    choreo_actors, impacts = build_actor_choreography(
        actors, duration_s=duration_s, prompt=prompt, environment=env_biome,
    )
    return {
        "prompt": prompt,
        "mode": mode,
        "duration_s": round(max(3.0, min(30.0, float(duration_s))), 2),
        "fps": int(fps),
        "environment": env_biome,
        "hdri_recommended": BIOME_PALETTES[env_biome]["hdri"],
        "actors": choreo_actors,
        "impacts": impacts,
        "tts_engine": tts_engine,
        "voice": voice,
        "parallel_tasks": ["prep_actors", "prep_environment", "prep_audio"],
    }


def prep_actors_task(manifest: dict[str, Any], *, repo_root: Path = ROOT) -> dict[str, Any]:
    t0 = time.monotonic()
    validated: list[dict[str, Any]] = []
    errors: list[str] = []
    for actor in (manifest.get("actors") or []):
        glb_rel = str(actor.get("glb") or "")
        glb_path = Path(glb_rel)
        if not glb_path.is_absolute():
            glb_path = repo_root / glb_path
        if not glb_path.is_file():
            errors.append(f"missing actor GLB ({actor.get('id')}): {glb_rel}")
            validated.append({**actor, "validation": {"status": "FAIL", "error": "missing_file"}})
            continue
        rep = scene_precheck.programmatic_precheck(glb_path)
        st = rep.get("status", "FAIL")
        if st != "PASS":
            errors.append(f"precheck failed for {actor.get('id')} ({glb_rel}): {rep.get('errors')}")
        stats = rep.get("stats") or {}
        validated.append({
            **actor,
            "validation": {
                "status": st,
                "vertex_count": stats.get("vertices"),
                "triangle_count": stats.get("triangles"),
                "height_m": stats.get("height_m"),
                "clip_count": len(actor.get("clips") or []),
            },
        })
    return {
        "task": "prep_actors",
        "status": "PASS" if not errors else "FAIL",
        "actor_count": len(validated),
        "actors": validated,
        "errors": errors,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def prep_environment_task(manifest: dict[str, Any]) -> dict[str, Any]:
    t0 = time.monotonic()
    env_spec = build_environment_spec(
        str(manifest.get("environment") or "studio"),
        prompt=str(manifest.get("prompt") or ""),
    )
    return {
        "task": "prep_environment",
        "status": "PASS",
        "biome": env_spec["biome"],
        "counts": {
            "trees": len(env_spec["trees"]),
            "grass": len(env_spec["grass"]),
            "rocks": len(env_spec["rocks"]),
            "flowers": len(env_spec["flowers"]),
            "pillars": len(env_spec["pillars"]),
        },
        "environment_spec": env_spec,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def prep_audio_task(manifest: dict[str, Any], outdir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    wav_path = out / "audio.wav"
    lip_path = out / "lipsync.json"
    dur = float(manifest.get("duration_s") or 8.0)
    fps = int(manifest.get("fps") or 24)
    narration = str(manifest.get("prompt") or "").strip()
    audio_rep = audio_synth.synthesize_tts(
        narration or "AgentRig movie sequence.",
        wav_path,
        engine=str(manifest.get("tts_engine") or "auto"),
        voice=str(manifest.get("voice") or ""),
        duration_s=dur,
        subtitles_out=out / "captions.vtt",
    )
    lip_rep = audio_synth.extract_lipsync_visemes(
        wav_path, transcript=narration, out_json=lip_path, fps=fps,
    )
    return {
        "task": "prep_audio",
        "status": "PASS" if wav_path.is_file() else "FAIL",
        "audio_wav": str(wav_path),
        "lipsync_json": str(lip_path),
        "audio": audio_rep,
        "lipsync": {"engine": lip_rep.get("engine"), "cue_count": lip_rep.get("cue_count")},
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def run_parallel_scene_prep(
    manifest: dict[str, Any],
    outdir: Path,
    *,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_act = pool.submit(prep_actors_task, manifest, repo_root=repo_root)
        f_env = pool.submit(prep_environment_task, manifest)
        f_aud = pool.submit(prep_audio_task, manifest, out / "prepped_audio")
        actors_res = f_act.result()
        env_res = f_env.result()
        audio_res = f_aud.result()
    bundle = {
        "status": "PASS" if (actors_res["status"] == "PASS" and env_res["status"] == "PASS") else "FAIL",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "actors": actors_res,
        "environment": env_res,
        "audio": audio_res,
    }
    (out / "scene_prep.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Parallel multi-actor & environment scene builder for AgentRig Movie.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Break movie prompt into scene_manifest.json")
    p_plan.add_argument("--prompt", required=True)
    p_plan.add_argument("--mode", default="3d_storyboard")
    p_plan.add_argument("--cast", default="auto")
    p_plan.add_argument("--extra-cast", default="auto")
    p_plan.add_argument("--environment", default="auto", choices=VALID_ENVIRONMENTS)
    p_plan.add_argument("--duration", type=float, default=10.0)
    p_plan.add_argument("--fps", type=int, default=24)
    p_plan.add_argument("--tts-engine", default="auto")
    p_plan.add_argument("--voice", default="")
    p_plan.add_argument("--out", required=True)

    p_act = sub.add_parser("prep-actors", help="Validate all actor GLBs from manifest")
    p_act.add_argument("--manifest", required=True)
    p_act.add_argument("--out", required=True)

    p_env = sub.add_parser("prep-environment", help="Generate procedural environment.json from manifest")
    p_env.add_argument("--manifest", required=True)
    p_env.add_argument("--out", required=True)

    p_aud = sub.add_parser("prep-audio", help="Pre-synthesize audio.wav & lipsync.json from manifest")
    p_aud.add_argument("--manifest", required=True)
    p_aud.add_argument("--outdir", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "plan":
        man = plan_scene_manifest(
            args.prompt,
            mode=args.mode,
            hero_cast=args.cast,
            extra_cast=args.extra_cast,
            environment=args.environment,
            duration_s=args.duration,
            fps=args.fps,
            tts_engine=args.tts_engine,
            voice=args.voice,
            repo_root=ROOT,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(json.dumps({
            "environment": man["environment"],
            "actors": [{"id": a["id"], "role": a["role"], "kind": a["kind"], "glb": a["glb"]} for a in man["actors"]],
            "impacts": len(man["impacts"]),
        }, indent=2))
        return 0

    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.cmd == "prep-actors":
        res = prep_actors_task(man, repo_root=ROOT)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"status": res["status"], "actor_count": res["actor_count"], "elapsed_s": res["elapsed_s"]}))
        return 0 if res["status"] == "PASS" else 1

    if args.cmd == "prep-environment":
        res = prep_environment_task(man)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"status": res["status"], "biome": res["biome"], "counts": res["counts"], "elapsed_s": res["elapsed_s"]}))
        return 0

    if args.cmd == "prep-audio":
        res = prep_audio_task(man, Path(args.outdir))
        (Path(args.outdir) / "audio_prep.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"status": res["status"], "elapsed_s": res["elapsed_s"], "lipsync": res["lipsync"]}))
        return 0 if res["status"] == "PASS" else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
