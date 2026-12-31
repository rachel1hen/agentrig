#!/usr/bin/env python3
"""Prompt-to-Movie Director CLI for the `agentrig-video` skill & CI/CD Movie workflow.

Turns a natural-language user prompt + CI inputs into:
  1. A validated `agentrig-video` storyboard (`storyboard.json`) guided by
     `.claude/skills/agentrig-video/SKILL.md` (via NVIDIA NIM, local cached
     Google QAT Gemma 4 E4B `llama-server`, or deterministic prompt-aware fallback).
  2. Real rigged 3D cast resolution from `docs/assets/models/` (auto-matching
     prompt keywords to the latest pruned `biped` / `dragon` / `cat` / `quadruped`
     GLBs and reading their embedded skeletal animation clip names).
  3. Full audio synthesis (`audio.wav`), subtitles (`captions.srt`), ARKit lip-sync
     (`lipsync.json`), multi-shot animated 3D/2D rendering (`frames/` + `contact_sheet.png`),
     and H.264/AAC MP4 muxing (`output.mp4`).
  4. Optional VLM cinematography review of `contact_sheet.png` + rich GitHub Actions
     Job Summary Markdown (`SUMMARY.md`).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
for _p in (str(HERE), str(VERIFY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import director_3d  # noqa: E402
import custom_film  # noqa: E402
import deliver_check  # noqa: E402
import run_video  # noqa: E402
import scene_builder  # noqa: E402
import storyboard as sb  # noqa: E402

SKILL_PATH = ROOT / ".claude" / "skills" / "agentrig-video" / "SKILL.md"
VALID_HDRI = ("studio_softbox", "warm_cafe_hdri", "neon_tech_studio")
VALID_CAMERAS = tuple(director_3d.CAMERA_PRESETS.keys())

CAST_KEYWORDS: dict[str, tuple[str, ...]] = {
    "dragon": ("dragon", "wyvern", "drake", "fire", "flame", "wings", "scales", "beast", "monster", "roar"),
    "cat": ("cat", "kitten", "feline", "tabby", "panther", "tiger", "lion", "meow", "whisker"),
    "quadruped": ("horse", "steed", "stallion", "quadruped", "mount", "gallop", "pony", "unicorn", "wolf", "hound"),
    "biped": ("knight", "warrior", "hero", "paladin", "soldier", "biped", "armor", "sword", "shield", "human", "character"),
}


def discover_available_casts(repo_root: Path = ROOT) -> dict[str, str]:
    """Return `{kind: 'docs/assets/models/<kind>_vN.glb'}` for every shipped model family."""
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


def resolve_cast_glb(cast: str, prompt: str, repo_root: Path = ROOT) -> tuple[str, str]:
    """Resolve `--cast` (auto|kind|path) into `(cast_kind, repo_relative_or_abs_glb)`."""
    raw = str(cast or "auto").strip()
    if raw and raw.lower() != "auto":
        direct = Path(raw)
        if direct.is_file():
            return direct.stem.split("_")[0], str(direct)
        if (repo_root / raw).is_file():
            return Path(raw).stem.split("_")[0], raw
        avail = discover_available_casts(repo_root)
        key = raw.lower()
        if key in avail:
            return key, avail[key]
        return key, sb.latest_model_glb(key, repo_root=repo_root)

    avail = discover_available_casts(repo_root)
    low = (prompt or "").lower()
    best_kind = ""
    best_hits = 0
    for kind, kws in CAST_KEYWORDS.items():
        if kind not in avail:
            continue
        hits = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}", low))
        if hits > best_hits:
            best_hits = hits
            best_kind = kind
    if best_kind:
        return best_kind, avail[best_kind]
    if "biped" in avail:
        return "biped", avail["biped"]
    if avail:
        k = next(iter(avail))
        return k, avail[k]
    return "biped", sb.latest_model_glb("biped", repo_root=repo_root)


def infer_hdri(mood: str, prompt: str) -> str:
    """Resolve HDRI lighting preset from explicit `--mood` or prompt keywords."""
    m = str(mood or "auto").strip().lower()
    if m in VALID_HDRI:
        return m
    low = (prompt or "").lower()
    if any(w in low for w in ("neon", "cyber", "night", "twilight", "sci-fi", "scifi", "space", "future", "dark", "moon", "storm")):
        return "neon_tech_studio"
    if any(w in low for w in ("sunset", "gold", "golden", "warm", "fire", "flame", "cafe", "dawn", "tavern", "desert", "autumn", "hearth")):
        return "warm_cafe_hdri"
    return "studio_softbox"


def inspect_glb_clips(glb_rel: str, repo_root: Path = ROOT) -> list[str]:
    """Return list of animation clip names embedded inside a GLB's JSON chunk (pure stdlib)."""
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


def _split_prompt_beats(prompt: str, n_beats: int) -> list[str]:
    """Split a freeform movie prompt into `n_beats` concise subtitle/caption beats."""
    clean = re.sub(r"\s+", " ", (prompt or "").strip())
    if not clean:
        clean = "A heroic showcase crafted with AgentRig 3D."
    parts = [p.strip(" ,;:-") for p in re.split(r"[.!?\n;]+", clean) if p.strip(" ,;:-")]
    if len(parts) >= n_beats:
        return parts[:n_beats]
    words = clean.split()
    if len(words) < n_beats:
        base = [clean] + [f"Scene {i + 1}: {clean}" for i in range(1, n_beats)]
        return base[:n_beats]
    chunk = max(1, len(words) // n_beats)
    beats: list[str] = []
    for i in range(n_beats):
        start = i * chunk
        end = len(words) if i == n_beats - 1 else (i + 1) * chunk
        seg = " ".join(words[start:end]).strip()
        beats.append(seg if seg else clean)
    return beats


def build_deterministic_storyboard(
    *,
    prompt: str,
    mode: str,
    cast_kind: str,
    glb_path: str,
    clips: list[str],
    aspect: str,
    duration_s: float,
    fps: int,
    hdri: str,
    render_engine: str,
    tts_engine: str,
    voice: str,
) -> dict[str, Any]:
    """Construct a rich, guaranteed-valid `agentrig-video` storyboard directly from prompt inputs."""
    dur = max(3.0, min(30.0, float(duration_s)))
    clean_prompt = re.sub(r"\s+", " ", (prompt or "").strip()) or f"{cast_kind.title()} Showcase"
    title_words = clean_prompt.split()[:8]
    title = " ".join(title_words).rstrip(".,;:") + ("..." if len(clean_prompt.split()) > 8 else "")

    if mode == "2d_tutorial":
        spec = sb.demo_storyboard("2d_tutorial")
        spec["title"] = title
        spec["aspect"] = aspect
        spec["fps"] = int(fps)
        spec["duration_s"] = round(dur, 2)
        return spec

    n_shots = 3 if dur <= 9.0 else (4 if dur <= 16.0 else 5)
    beats = _split_prompt_beats(clean_prompt, n_shots)
    shot_dur = dur / n_shots

    camera_arcs = [
        ("three_quarter_wide", "hero_closeup", "dolly", 2.6, 1.55, 2.4),
        ("hero_closeup", "rack_focus_orbit", "rack_focus", 1.35, 2.05, 1.8),
        ("low_hero", "profile_side", "orbit", 1.75, 2.15, 2.2),
        ("rack_focus_orbit", "three_quarter_wide", "orbit", 1.9, 2.5, 2.8),
        ("profile_side", "three_quarter_wide", "dolly", 2.1, 2.6, 2.8),
    ]
    has_run = scene_builder._prompt_has_running(prompt)
    has_fight = scene_builder._prompt_has_combat(prompt)
    if has_run and has_fight:
        preferred_clip_order = ["run", "sprint", "slash", "slash_heavy", "walk_guard"]
    elif has_run:
        preferred_clip_order = ["run", "sprint", "walk", "run", "idle"]
    elif has_fight:
        preferred_clip_order = ["walk_guard", "run", "slash", "slash_heavy", "idle"]
    else:
        preferred_clip_order = ["idle", "walk", "run", "slash", "walk_guard"]

    def _pick_clip(idx: int) -> str:
        if not clips:
            return ""
        want = preferred_clip_order[idx % len(preferred_clip_order)]
        for c in clips:
            if c.lower() == want:
                return c
        for c in clips:
            if want in c.lower():
                return c
        return clips[idx % len(clips)]

    shots: list[dict[str, Any]] = []
    for idx in range(n_shots):
        s0 = round(idx * shot_dur, 3)
        s1 = round(dur if idx == n_shots - 1 else (idx + 1) * shot_dur, 3)
        c0, c1, motion, d0, d1, fstop = camera_arcs[idx % len(camera_arcs)]
        beat_txt = beats[idx]
        words = beat_txt.split()
        emph = words[-1].strip(".,!?") if words else title
        sh: dict[str, Any] = {
            "id": f"shot_{idx + 1}",
            "start": s0,
            "end": s1,
            "camera": c0,
            "camera_end": c1,
            "camera_motion": motion,
            "dof_focus_m": d0,
            "dof_focus_end_m": d1,
            "f_stop": fstop,
            "clip": _pick_clip(idx),
            "caption": beat_txt,
            "headline": beat_txt[:60],
            "emphasis": emph[:24],
            "gesture": ("point_up", "open_hands", "thumbs_up")[idx % 3],
            "card_title": title[:38],
            "card_progress": round((idx + 1) / n_shots, 2),
            "track_target": "midpoint" if (has_fight and idx >= max(1, n_shots // 2 - 1)) else "hero",
        }
        if mode == "2d_scene":
            sh["elements"] = [
                {"type": "title", "text": title[:44], "y": 0.14},
                {"type": "card", "title": f"Act {idx + 1}", "body": beat_txt[:80], "y": 0.42},
                {"type": "metric_bar", "label": f"Shot {idx + 1}/{n_shots}", "value": round((idx + 1) / n_shots, 2), "y": 0.72},
            ]
        shots.append(sh)

    narration = " ".join(b.rstrip(".!?") + "." for b in beats)
    causal_arc = (
        f"{beats[0].rstrip('.!?')}, so {beats[-1].rstrip('.!?').lower()}."
        if len(beats) >= 2
        else f"{clean_prompt.rstrip('.!?')}, resolving in one clear visual payoff."
    )
    spec = {
        "mode": mode,
        "title": title,
        "causal_arc": causal_arc,
        "aspect": aspect,
        "fps": int(fps),
        "duration_s": round(dur, 2),
        "hdri": hdri,
        "engine": render_engine,
        "tts_engine": tts_engine or "auto",
        "voice": voice or "",
        "narration": narration,
        "shots": shots,
    }
    if mode == "3d_storyboard":
        spec["assets"] = [
            {"id": cast_kind, "glb": glb_path, "role": "hero"},
        ]
    return spec


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Extract the first JSON object from an LLM reply (handles ```json fences & leading text)."""
    txt = (raw or "").strip()
    if not txt:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.S)
    if m:
        txt = m.group(1)
    else:
        i0 = txt.find("{")
        i1 = txt.rfind("}")
        if i0 != -1 and i1 > i0:
            txt = txt[i0 : i1 + 1]
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _parse_sse_stream(raw_lines: list[str]) -> str:
    """Assemble assistant content from OpenAI-compatible Server-Sent Events (`stream: true`)."""
    chunks: list[str] = []
    for line in raw_lines:
        s = line.strip()
        if not s or not s.startswith("data:"):
            continue
        data_str = s[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
        except Exception:  # noqa: BLE001
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        piece = delta.get("content")
        if isinstance(piece, str) and piece:
            chunks.append(piece)
    return "".join(chunks).strip()


def _chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str = "",
    timeout_s: int = 180,
    max_tokens: int = 1800,
    stream: bool = True,
) -> str:
    """Call OpenAI-compatible chat completions with `stream: true` by default to avoid read timeouts."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": max_tokens,
        "stream": bool(stream),
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if stream:
        headers["Accept"] = "text/event-stream, application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        ctype = str(resp.headers.get("Content-Type") or "").lower()
        if stream and "text/event-stream" in ctype:
            lines: list[str] = []
            for raw in resp:
                lines.append(raw.decode("utf-8", errors="replace"))
            return _parse_sse_stream(lines)
        body = resp.read().decode("utf-8", errors="replace")
        if body.lstrip().startswith("data:"):
            return _parse_sse_stream(body.splitlines())
        data = json.loads(body)
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def _llm_candidates(provider_mode: str) -> list[tuple[str, str, str, str]]:
    """Return ordered `[(label, base_url, model, api_key)]` endpoints for text storyboarding."""
    mode = (provider_mode or "hybrid").strip().lower()
    out: list[tuple[str, str, str, str]] = []
    nv_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    local_url = os.environ.get("AGENTRIG_LOCAL_VLM_URL", "http://127.0.0.1:8080/v1").strip()
    if mode in ("hybrid", "cloud") and nv_key:
        out.append(("nvidia_nim_text", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-lightning-30b-a3b", nv_key))
        out.append(("nvidia_nim_gemma", "https://integrate.api.nvidia.com/v1", "google/gemma-3-12b-it", nv_key))
    if mode in ("hybrid", "local_gguf"):
        out.append(("local_qwen3vl", local_url, "qwen3-vl-local", ""))
    return out


def _vlm_candidates(provider_mode: str) -> list[tuple[str, str, str, str]]:
    """Return ordered `[(label, base_url, model, api_key)]` endpoints for vision QA on contact_sheet.png."""
    mode = (provider_mode or "hybrid").strip().lower()
    out: list[tuple[str, str, str, str]] = []
    nv_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    local_url = os.environ.get("AGENTRIG_LOCAL_VLM_URL", "http://127.0.0.1:8080/v1").strip()
    if mode in ("hybrid", "cloud") and nv_key:
        out.append(("nvidia_nemotron_vl", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-super-vl-120b-a12b", nv_key))
    if mode in ("hybrid", "local_gguf"):
        out.append(("local_qwen3vl", local_url, "qwen3-vl-local", ""))
    return out


def plan_storyboard_with_llm(
    *,
    prompt: str,
    mode: str,
    cast_kind: str,
    glb_path: str,
    clips: list[str],
    aspect: str,
    duration_s: float,
    fps: int,
    hdri: str,
    render_engine: str,
    tts_engine: str,
    voice: str,
    provider_mode: str,
) -> tuple[dict[str, Any], str]:
    """Generate a validated `agentrig-video` storyboard via LLM (with deterministic fallback)."""
    fallback = build_deterministic_storyboard(
        prompt=prompt, mode=mode, cast_kind=cast_kind, glb_path=glb_path, clips=clips,
        aspect=aspect, duration_s=duration_s, fps=fps, hdri=hdri,
        render_engine=render_engine, tts_engine=tts_engine, voice=voice,
    )
    if (provider_mode or "").lower() == "deterministic" or mode == "2d_tutorial":
        return fallback, "deterministic"

    skill_excerpt = ""
    if SKILL_PATH.is_file():
        skill_excerpt = SKILL_PATH.read_text(encoding="utf-8", errors="replace")[:3200]

    sys_msg = (
        "You are the AgentRig Video Director following the `agentrig-video` skill.\n"
        "Return ONLY valid JSON (no prose, no markdown outside JSON) matching this storyboard schema:\n"
        '{"title": "...", "causal_arc": "2 sentences: this happens, so that happens and what is different at the end", '
        '"hdri": "studio_softbox|warm_cafe_hdri|neon_tech_studio", '
        '"narration": "concise voiceover fitting duration_s", '
        '"shots": [{"id": "shot_1", "start": 0.0, "end": 2.5, '
        '"camera": "three_quarter_wide|hero_closeup|rack_focus_orbit|profile_side|low_hero", '
        '"camera_end": "three_quarter_wide|hero_closeup|rack_focus_orbit|profile_side|low_hero", '
        '"camera_motion": "dolly|orbit|rack_focus", "dof_focus_m": 2.2, "dof_focus_end_m": 1.6, '
        '"f_stop": 2.4, "clip": "animation_clip_name_or_empty", '
        '"caption": "short on-screen subtitle", "headline": "short punchy title", "emphasis": "key word"}]}\n'
        f"Valid camera presets: {', '.join(VALID_CAMERAS)}.\n"
        f"Valid HDRI presets: {', '.join(VALID_HDRI)}.\n"
        "Keep shots contiguous from 0.0 to duration_s (3 to 5 shots total) with dramatic camera contrast.\n\n"
        f"Skill reference:\n{skill_excerpt}"
    )
    user_msg = (
        f"Movie prompt: {prompt}\n"
        f"Mode: {mode}\n"
        f"Cast asset: {cast_kind} ({glb_path})\n"
        f"Available skeletal animation clips on cast: {clips or ['default']}\n"
        f"Aspect ratio: {aspect}\n"
        f"Total duration_s: {duration_s}\n"
        f"Preferred HDRI mood: {hdri}\n"
        "Direct this short film now as JSON."
    )

    for label, base_url, model, api_key in _llm_candidates(provider_mode):
        try:
            raw = _chat_completion(
                base_url=base_url,
                model=model,
                messages=[
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                api_key=api_key,
                timeout_s=180 if label == "local_gemma_qat" else 60,
            )
            obj = _extract_json_object(raw)
            if not obj or not isinstance(obj.get("shots"), list) or not obj["shots"]:
                continue
            merged = dict(fallback)
            merged["title"] = str(obj.get("title") or fallback["title"])[:100]
            if str(obj.get("causal_arc") or "").strip():
                merged["causal_arc"] = str(obj["causal_arc"]).strip()[:280]
            cand_hdri = str(obj.get("hdri") or hdri).strip()
            merged["hdri"] = cand_hdri if cand_hdri in VALID_HDRI else hdri
            if str(obj.get("narration") or "").strip():
                merged["narration"] = str(obj["narration"]).strip()
            clean_shots: list[dict[str, Any]] = []
            raw_shots = obj["shots"][:6]
            n = len(raw_shots)
            for idx, sh in enumerate(raw_shots):
                if not isinstance(sh, dict):
                    continue
                s0 = round(idx * (duration_s / n), 3)
                s1 = round(duration_s if idx == n - 1 else (idx + 1) * (duration_s / n), 3)
                c0 = str(sh.get("camera") or "three_quarter_wide")
                c1 = str(sh.get("camera_end") or c0)
                if c0 not in VALID_CAMERAS:
                    c0 = "three_quarter_wide"
                if c1 not in VALID_CAMERAS:
                    c1 = c0
                clean_shots.append({
                    "id": str(sh.get("id") or f"shot_{idx + 1}"),
                    "start": s0,
                    "end": s1,
                    "camera": c0,
                    "camera_end": c1,
                    "camera_motion": str(sh.get("camera_motion") or "dolly"),
                    "dof_focus_m": float(sh.get("dof_focus_m") or 2.2),
                    "dof_focus_end_m": float(sh.get("dof_focus_end_m") or sh.get("dof_focus_m") or 1.8),
                    "f_stop": float(sh.get("f_stop") or 2.4),
                    "clip": str(sh.get("clip") or ""),
                    "caption": str(sh.get("caption") or sh.get("headline") or "")[:140],
                    "headline": str(sh.get("headline") or sh.get("caption") or "")[:72],
                    "emphasis": str(sh.get("emphasis") or "")[:28],
                    "gesture": str(sh.get("gesture") or "point_up"),
                    "card_title": merged["title"][:38],
                    "card_progress": round((idx + 1) / max(1, n), 2),
                    "elements": list(sh.get("elements") or []) if isinstance(sh.get("elements"), list) else [],
                })
            if not clean_shots:
                continue
            merged["shots"] = clean_shots
            ok, errs, _ = sb.validate_storyboard(merged)
            if ok and not errs:
                return merged, f"{label}:{model}"
        except Exception as exc:  # noqa: BLE001
            print(f"[plan_movie] director {label} skipped: {exc}", file=sys.stderr)
    return fallback, "deterministic_fallback"



def score_movie_pickscore(
    sheet_paths: list[Path],
    prompt: str,
    *,
    enabled: bool = True,
) -> dict[str, Any]:
    """Run PickScore v1 (2D aesthetic preference scorer) in an isolated subprocess on movie sheets."""
    valid = [Path(p) for p in sheet_paths if p is not None and Path(p).is_file()]
    if not enabled or os.environ.get("AGENTRIG_MOVIE_PICKSCORE") == "0":
        return {"status": "SKIPPED", "reason": "disabled", "score_0_100": None, "scores": {}}
    if not valid:
        return {"status": "SKIPPED", "reason": "no 2D contact sheet available", "score_0_100": None, "scores": {}}
    try:
        imp_dir = str(ROOT / "verify" / "improve")
        if imp_dir not in sys.path:
            sys.path.insert(0, imp_dir)
        import reward_models
        items = [(p.stem, p) for p in valid]
        res = reward_models.score_candidates_with_pickscore(
            items,
            f"cinematic film frames of {prompt}",
            isolated_subprocess=True,
        )
        scores = res.get("scores") if isinstance(res.get("scores"), dict) else {}
        vals = [
            float(v["score_0_100"]) for v in scores.values()
            if isinstance(v, dict) and isinstance(v.get("score_0_100"), (int, float))
        ]
        best_val = round(max(vals), 2) if vals else None
        return {
            "status": str(res.get("status") or ("OK" if best_val is not None else "SKIPPED")),
            "score_0_100": best_val,
            "scores": scores,
            "reason": res.get("reason") or "",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "SKIPPED",
            "reason": f"{type(exc).__name__}: {str(exc)[:140]}",
            "score_0_100": None,
            "scores": {},
        }


def review_contact_sheet_vlm(
    contact_sheet: Path | None,
    prompt: str,
    provider_mode: str,
    *,
    stage: str = "master",
) -> dict[str, Any]:
    """Step 4 ('Look, name, change') VLM cinematographer critique of contact sheet break points."""
    if not contact_sheet or not contact_sheet.is_file() or (provider_mode or "").lower() == "deterministic":
        return {"status": "SKIPPED", "provider": None, "notes": "", "score": None, "defects": [], "refinements": {}}
    b64 = base64.b64encode(contact_sheet.read_bytes()).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Inspect this {stage} contact sheet for the film brief: {prompt!r}. "
                        "Apply the make-the-film Step 4 'Look, name, change' method across the first frame, "
                        "last frame, shot joins, and fastest motion. Reply as compact JSON ONLY: "
                        '{"score": 8.0, "notes": "2 concise sentences naming what works and what a viewer would miss/misread", '
                        '"defects": ["specific visual defect if any"], '
                        '"refinements": {"hdri": "", "shot_1_camera": "", "shot_2_camera": ""}} '
                        f"(valid cameras: {', '.join(VALID_CAMERAS)}; valid hdri: {', '.join(VALID_HDRI)}; leave refinement strings empty if already strong)."
                    ),
                },
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }
    ]
    for label, base_url, model, api_key in _vlm_candidates(provider_mode):
        try:
            raw = _chat_completion(
                base_url=base_url,
                model=model,
                messages=messages,
                api_key=api_key,
                timeout_s=240 if label == "local_gemma_qat" else 60,
                max_tokens=300,
            )
            if not raw:
                continue
            parsed = _extract_json_object(raw) or {}
            notes = str(parsed.get("notes") or raw).strip()
            score = None
            try:
                if parsed.get("score") is not None:
                    score = round(max(0.0, min(10.0, float(parsed["score"]))), 2)
            except Exception:  # noqa: BLE001
                score = None
            defects = [str(d).strip() for d in (parsed.get("defects") or []) if str(d).strip()][:5]
            refs = parsed.get("refinements") if isinstance(parsed.get("refinements"), dict) else {}
            return {
                "status": "OK",
                "stage": stage,
                "provider": f"{label}:{model}",
                "score": score,
                "notes": notes,
                "defects": defects,
                "refinements": refs,
            }
        except Exception as exc:  # noqa: BLE001
            print(f"[plan_movie] VLM review {label} skipped: {exc}", file=sys.stderr)
    return {"status": "SKIPPED", "provider": None, "notes": "", "score": None, "defects": [], "refinements": {}}


def apply_look_name_change_refinements(
    spec: dict[str, Any],
    critique: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Apply validated Step 4 ('Look, name, change') adjustments from workprint review onto master storyboard."""
    updated = json.loads(json.dumps(spec))
    changes: list[str] = []
    refs = critique.get("refinements") if isinstance(critique, dict) else None
    if not isinstance(refs, dict):
        return updated, changes
    new_hdri = str(refs.get("hdri") or "").strip()
    if new_hdri in VALID_HDRI and new_hdri != updated.get("hdri"):
        changes.append(f"hdri: {updated.get('hdri')} -> {new_hdri}")
        updated["hdri"] = new_hdri
    for idx, sh in enumerate(updated.get("shots") or [], start=1):
        key = f"shot_{idx}_camera"
        cand_cam = str(refs.get(key) or "").strip()
        if cand_cam in VALID_CAMERAS and cand_cam != sh.get("camera"):
            changes.append(f"shot_{idx}.camera: {sh.get('camera')} -> {cand_cam}")
            sh["camera"] = cand_cam
    return updated, changes


def probe_mp4(mp4_path: Path) -> dict[str, Any]:
    """Inspect generated MP4 via `ffprobe` if installed."""
    if not mp4_path.is_file():
        return {"exists": False}
    info: dict[str, Any] = {"exists": True, "bytes": mp4_path.stat().st_size, "path": str(mp4_path)}
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return info
    try:
        proc = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate",
                "-of", "json", str(mp4_path),
            ],
            capture_output=True, text=True, timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            info["streams"] = data.get("streams") or []
            info["format"] = data.get("format") or {}
    except Exception:  # noqa: BLE001
        pass
    return info


def render_summary_markdown(movie_rep: dict[str, Any]) -> str:
    """Build a crisp GitHub Actions Job Summary Markdown report."""
    spec = movie_rep.get("storyboard") or {}
    vrep = movie_rep.get("video_report") or {}
    mp4 = movie_rep.get("mp4_probe") or {}
    vlm = movie_rep.get("vlm_review") or {}
    lines = [
        f"## AgentRig Movie — {spec.get('title') or 'Untitled Short'}",
        "",
        f"- **Prompt:** {movie_rep.get('prompt')}",
        f"- **Mode:** `{spec.get('mode')}` · **Aspect:** `{spec.get('aspect')}` · **Duration:** `{spec.get('duration_s')}s` @ `{spec.get('fps')} fps`",
        f"- **Director:** `{movie_rep.get('director_provider')}` · **Renderer:** `{(vrep.get('render') or {}).get('renderer')}` · **HDRI Mood:** `{spec.get('hdri')}`",
    ]
    if movie_rep.get("cast_glb"):
        lines.append(f"- **Cast GLB:** `{movie_rep.get('cast_glb')}` (clips: `{', '.join(movie_rep.get('cast_clips') or ['default'])}`)")
    scene_info = movie_rep.get("scene") or {}
    if scene_info.get("environment") or scene_info.get("actors"):
        act_desc = ", ".join(f"{a.get('id')}={a.get('kind')}" for a in (scene_info.get("actors") or []))
        lines.append(f"- **3D Scene & Biome:** `{scene_info.get('environment')}` · **Actors:** `{act_desc}` · **Parallel Scene Prep:** `{scene_info.get('prep_source', 'local')}`")
    if mp4.get("exists"):
        mb = float(mp4.get("bytes", 0)) / (1024 * 1024)
        lines.append(f"- **MP4 Output:** `output.mp4` ({mb:.2f} MB) — download from the workflow **Artifacts** panel below.")
    else:
        lines.append(f"- **MP4 Output:** `{((vrep.get('mp4') or {}).get('status') or 'NOT_GENERATED')}` ({((vrep.get('mp4') or {}).get('reason') or '')})")
    if spec.get("causal_arc"):
        lines.append(f"- **Step 1 Causal Arc:** {spec.get('causal_arc')}")
    wp = movie_rep.get("workprint") or {}
    if wp.get("status") == "PASS":
        lines.append(f"- **Step 3 Workprint:** `workprint.mp4` rendered at scale `{wp.get('scale')}` @ `{wp.get('fps', spec.get('fps'))}fps` (Step 4 changes applied: `{len(movie_rep.get('look_name_change_edits') or [])}`)")
    timings = movie_rep.get("timings_s") or {}
    workers_used = (vrep.get("render") or {}).get("workers_used")
    if timings or workers_used:
        t_parts = []
        if workers_used:
            t_parts.append(f"workers=`{workers_used}`")
        for k, label in (("director_s", "director"), ("workprint_s", "workprint"), ("master_s", "master"), ("vlm_review_s", "vlm"), ("total_s", "total")):
            if timings.get(k) is not None:
                t_parts.append(f"{label}=`{timings[k]}s`")
        if t_parts:
            lines.append("- **Parallel Performance:** " + " · ".join(t_parts))
    dc = movie_rep.get("delivery_check") or {}
    if dc.get("status") in ("PASS", "WARN", "FAIL"):
        ld = dc.get("loudness") or {}
        lines.append(
            f"- **Step 5 Delivery Check:** `{dc.get('status')}` · decode=`{(dc.get('decode') or {}).get('status')}` "
            f"· A/V delta=`{dc.get('av_sync_delta_s')}s` · loudness=`{ld.get('integrated_lufs')} LUFS` "
            f"· true peak=`{ld.get('true_peak_dbtp')} dBTP` · decoded sheets=`{len(dc.get('delivered_sheets') or [])}`"
        )
        lines.append(f"- **Audio Feel:** {dc.get('audio_feel')}")
    ps = movie_rep.get("pickscore") or {}
    if ps.get("status") == "OK" and ps.get("score_0_100") is not None:
        lines.append(f"- **2D PickScore v1:** `{ps['score_0_100']}/100` across `{len(ps.get('scores') or {})}` sheet(s)")
    if vlm.get("status") == "OK" and vlm.get("notes"):
        score_s = f" — score `{vlm.get('score')}/10`" if vlm.get("score") is not None else ""
        lines += ["", f"### Step 4 VLM 'Look, Name, Change' Review (`{vlm.get('provider')}`{score_s})", "", f"> {vlm['notes']}"]
    lines += [
        "",
        "### Shot Breakdown",
        "",
        "| Shot | Time | Camera Arc | Motion | Clip | Subtitle / Caption |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for sh in spec.get("shots") or []:
        lines.append(
            f"| `{sh.get('id')}` | `{sh.get('start')}s–{sh.get('end')}s` | "
            f"`{sh.get('camera')}` → `{sh.get('camera_end')}` | `{sh.get('camera_motion')}` | "
            f"`{sh.get('clip') or 'default'}` | {str(sh.get('caption') or '').replace('|', '/')} |"
        )
    if spec.get("narration"):
        lines += ["", "### Narration", "", f"> {spec['narration']}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prompt-to-Movie CI/CD generator powered by `agentrig-video`.")
    ap.add_argument("--prompt", required=True, help="Natural-language movie concept or script prompt")
    ap.add_argument("--mode", default="3d_storyboard", choices=("3d_storyboard", "2d_explainer", "2d_scene", "2d_tutorial", "custom_code"))
    ap.add_argument("--workprint", action="store_true", help="Step 3 make-the-film loop: render low-res workprint, critique & refine before master")
    ap.add_argument("--no-pickscore", action="store_true", help="Disable 2D PickScore v1 contact-sheet scoring")
    ap.add_argument("--cast", default="auto", help="3D hero cast (`auto`, `biped`, `dragon`, `cat`, `dog`, `orc`, `quadruped`, or `.glb` path)")
    ap.add_argument("--extra-cast", default="auto", help="Enemy/co-star cast (`auto`, `none`, `orc`, `dragon`, `dog`, `cat`, `quadruped`)")
    ap.add_argument("--environment", default="auto", choices=scene_builder.VALID_ENVIRONMENTS, help="Procedural 3D biome (`auto`, `forest`, `grassland`, `citadel`, `volcanic`, `desert`, `snow`, `studio`)")
    ap.add_argument("--manifest", default="", help="Optional pre-planned scene_manifest.json from parallel `plan-scene` job")
    ap.add_argument("--env-spec", default="", help="Optional pre-built environment_prep.json from parallel `prep-environment` job")
    ap.add_argument("--actors-spec", default="", help="Optional pre-validated actors_prep.json from parallel `prep-actors` job")
    ap.add_argument("--audio-dir", default="", help="Optional directory containing prepped `audio.wav` & `lipsync.json`")
    ap.add_argument("--aspect", default="16:9", choices=("16:9", "9:16", "1:1"))
    ap.add_argument("--duration", type=float, default=8.0, help="Movie duration in seconds (3..30, default 8)")
    ap.add_argument("--fps", type=int, default=24, choices=(24, 30))
    ap.add_argument("--scale", type=float, default=0.75, help="Resolution scale factor (0.25..1.0, default 0.75)")
    ap.add_argument("--mood", default="auto", choices=("auto", "studio_softbox", "warm_cafe_hdri", "neon_tech_studio"))
    ap.add_argument("--render-engine", default="threejs", choices=("threejs", "blender"))
    ap.add_argument("--workers", type=int, default=0, help="Parallel render workers (0 = auto up to 4 CPU cores)")
    ap.add_argument("--tts-engine", default="auto", help="Audio engine (auto|kokoro|edge_tts|piper|espeak|fallback)")
    ap.add_argument("--voice", default="", help="Optional TTS voice id")
    ap.add_argument("--provider-mode", default="hybrid", choices=("hybrid", "local_gguf", "cloud", "deterministic"))
    ap.add_argument("--diagnostic-only", action="store_true", help="Render diagnostic beat stills + contact sheet only (skip MP4)")
    ap.add_argument("--outdir", default="out/movie", help="Output directory")
    ap.add_argument("--summary-md", default="", help="Optional path to write GitHub Step Summary Markdown")
    args = ap.parse_args(argv)

    t_all0 = time.monotonic()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    dur = max(3.0, min(30.0, float(args.duration)))
    eff_workers = int(args.workers)
    t_prep0 = time.monotonic()
    if args.manifest and Path(args.manifest).is_file():
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        prep_source = "github_actions_parallel_fanout"
    else:
        manifest = scene_builder.plan_scene_manifest(
            args.prompt,
            mode=args.mode,
            hero_cast=args.cast,
            extra_cast=args.extra_cast,
            environment=args.environment,
            duration_s=dur,
            fps=args.fps,
            tts_engine=args.tts_engine,
            voice=args.voice,
            repo_root=ROOT,
        )
        prep_source = "local_parallel_threads"

    actors_list = manifest.get("actors") or []
    env_spec: dict[str, Any] = {}
    prepped_audio_wav: Path | None = None
    prepped_lipsync_json: Path | None = None

    if args.actors_spec and Path(args.actors_spec).is_file():
        act_data = json.loads(Path(args.actors_spec).read_text(encoding="utf-8"))
        if act_data.get("actors"):
            actors_list = act_data["actors"]
    if args.env_spec and Path(args.env_spec).is_file():
        env_data = json.loads(Path(args.env_spec).read_text(encoding="utf-8"))
        env_spec = env_data.get("environment_spec") or env_data
    if args.audio_dir and Path(args.audio_dir).is_dir():
        cand_wav = Path(args.audio_dir) / "audio.wav"
        cand_lip = Path(args.audio_dir) / "lipsync.json"
        if cand_wav.is_file():
            prepped_audio_wav = cand_wav
        if cand_lip.is_file():
            prepped_lipsync_json = cand_lip

    # If any scene pieces weren't pre-built by parallel CI jobs, build them in parallel threads right now!
    if not env_spec or (not args.actors_spec and args.mode == "3d_storyboard"):
        local_prep = scene_builder.run_parallel_scene_prep(manifest, out / "scene_prep", repo_root=ROOT)
        if not env_spec:
            env_spec = (local_prep.get("environment") or {}).get("environment_spec") or {}
        if not args.actors_spec and (local_prep.get("actors") or {}).get("actors"):
            actors_list = local_prep["actors"]["actors"]
        if prepped_audio_wav is None and not args.diagnostic_only:
            cand_w = Path((local_prep.get("audio") or {}).get("audio_wav") or "")
            cand_l = Path((local_prep.get("audio") or {}).get("lipsync_json") or "")
            if cand_w.is_file():
                prepped_audio_wav = cand_w
            if cand_l.is_file():
                prepped_lipsync_json = cand_l
    scene_prep_s = round(time.monotonic() - t_prep0, 2)

    hero_actor = actors_list[0] if actors_list else {}
    cast_kind = str(hero_actor.get("kind") or "biped")
    cast_glb = str(hero_actor.get("glb") or resolve_cast_glb(args.cast, args.prompt, repo_root=ROOT)[1])
    cast_clips = list(hero_actor.get("clips") or (inspect_glb_clips(cast_glb, repo_root=ROOT) if args.mode == "3d_storyboard" else []))
    hdri = infer_hdri(args.mood, args.prompt) if args.mood != "auto" else str(manifest.get("hdri_recommended") or infer_hdri("auto", args.prompt))

    t_dir0 = time.monotonic()
    spec, director_provider = plan_storyboard_with_llm(
        prompt=args.prompt,
        mode=args.mode,
        cast_kind=cast_kind,
        glb_path=cast_glb,
        clips=cast_clips,
        aspect=args.aspect,
        duration_s=dur,
        fps=args.fps,
        hdri=hdri,
        render_engine=args.render_engine,
        tts_engine=args.tts_engine,
        voice=args.voice,
        provider_mode=args.provider_mode,
    )
    if args.mode == "3d_storyboard":
        # Attach validated multi-actor cast, procedural biome environment, and combat FX
        spec["assets"] = [
            {"id": str(a.get("id") or f"actor_{i}"), "glb": str(a.get("glb")), "role": str(a.get("role") or "hero")}
            for i, a in enumerate(actors_list) if a.get("glb")
        ] or spec.get("assets", [])
        spec["actors"] = actors_list
        spec["environment"] = env_spec or {"biome": manifest.get("environment", "studio")}
        spec["impacts"] = manifest.get("impacts") or []
    director_s = round(time.monotonic() - t_dir0, 2)
    (out / "storyboard.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # Step 3 & 4 (make-the-film): Optional low-res fast workprint -> "Look, name, change" critique -> refine storyboard
    workprint_rep: dict[str, Any] = {"status": "SKIPPED"}
    workprint_review: dict[str, Any] = {"status": "SKIPPED", "notes": ""}
    look_name_change_edits: list[str] = []
    workprint_s: float | None = None
    if args.workprint and not args.diagnostic_only:
        t_wp0 = time.monotonic()
        wp_scale = max(0.25, min(0.45, round(float(args.scale) * 0.55, 2)))
        wp_dir = out / "workprint"
        # make-the-film Step 3: always keep workprint on the fast route (Three.js, <=12fps, parallel workers)
        # even when master uses 24/30fps or heavier Blender, so workprint finishes in seconds on CPU.
        wp_spec = json.loads(json.dumps(spec))
        if wp_spec.get("mode") == "3d_storyboard" and wp_spec.get("engine") == "blender":
            wp_spec["engine"] = "threejs"
        wp_fps = min(int(wp_spec.get("fps") or args.fps), 12)
        wp_spec["fps"] = wp_fps
        print(f"[plan_movie] Step 3 workprint: mode={wp_spec.get('mode')} engine={wp_spec.get('engine')} scale={wp_scale} fps={wp_fps} workers={eff_workers or 'auto'}", flush=True)
        wp_video = run_video.run_video_pipeline(
            wp_spec,
            wp_dir,
            diagnostic_only=False,
            repo_root=ROOT,
            scale=wp_scale,
            workers=eff_workers,
            skip_delivery_check=True,
            prepped_audio=prepped_audio_wav,
            prepped_lipsync=prepped_lipsync_json,
        )
        if (wp_dir / "output.mp4").is_file():
            shutil.copy2(wp_dir / "output.mp4", out / "workprint.mp4")
        wp_sheet_raw = (wp_video.get("render") or {}).get("contact_sheet")
        wp_sheet = Path(wp_sheet_raw) if wp_sheet_raw else None
        if wp_sheet and wp_sheet.is_file():
            shutil.copy2(wp_sheet, out / "workprint_contact_sheet.png")
        workprint_review = review_contact_sheet_vlm(wp_sheet, args.prompt, args.provider_mode, stage="workprint")
        spec, look_name_change_edits = apply_look_name_change_refinements(spec, workprint_review)
        if look_name_change_edits:
            (out / "storyboard.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        workprint_s = round(time.monotonic() - t_wp0, 2)
        workprint_rep = {
            "status": wp_video.get("status", "PASS"),
            "scale": wp_scale,
            "fps": wp_fps,
            "workers_used": (wp_video.get("render") or {}).get("workers_used"),
            "elapsed_s": workprint_s,
            "mp4_path": str(out / "workprint.mp4") if (out / "workprint.mp4").is_file() else None,
            "contact_sheet": str(out / "workprint_contact_sheet.png") if (out / "workprint_contact_sheet.png").is_file() else None,
            "review": workprint_review,
            "edits_applied": look_name_change_edits,
        }

    # Step 5: Master render + parallel delivery measurement & decoded-frame verification
    t_master0 = time.monotonic()
    print(f"[plan_movie] Step 5 master: mode={spec.get('mode')} engine={spec.get('engine')} scale={args.scale} dur={spec.get('duration_s')}s@{spec.get('fps')}fps workers={eff_workers or 'auto'}", flush=True)
    video_rep = run_video.run_video_pipeline(
        spec,
        out,
        diagnostic_only=bool(args.diagnostic_only),
        repo_root=ROOT,
        scale=float(args.scale),
        workers=eff_workers,
        prepped_audio=prepped_audio_wav,
        prepped_lipsync=prepped_lipsync_json,
    )
    master_s = round(time.monotonic() - t_master0, 2)

    delivery_check = video_rep.get("delivery_check") or {}
    if not delivery_check and not args.diagnostic_only and (out / "output.mp4").is_file():
        shot_joins = [round(float(s.get("end", 0.0)), 3) for s in (spec.get("shots") or [])[:-1]]
        delivery_check = deliver_check.verify_delivered_mp4(
            out / "output.mp4",
            expected_duration_s=float(spec.get("duration_s") or dur),
            shot_joins=shot_joins,
            fps=float(spec.get("fps") or args.fps),
            outdir=out,
        )

    # Prefer reviewing decoded delivered contact sheet (Step 5: "By eye: frames decoded from the delivered file")
    # Run VLM cinematography critique and 2D PickScore v1 preference ranking IN PARALLEL.
    t_vlm0 = time.monotonic()
    delivered_sheets = delivery_check.get("delivered_sheets") or []
    sheet_raw = delivered_sheets[0] if delivered_sheets else (video_rep.get("render") or {}).get("contact_sheet")
    sheet_path = Path(sheet_raw) if sheet_raw else None
    ps_candidates = [Path(s) for s in delivered_sheets if Path(s).is_file()]
    if not ps_candidates and sheet_path and sheet_path.is_file():
        ps_candidates = [sheet_path]
    if (out / "workprint_contact_sheet.png").is_file():
        ps_candidates.append(out / "workprint_contact_sheet.png")
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_vlm = pool.submit(review_contact_sheet_vlm, sheet_path, args.prompt, args.provider_mode, stage="delivered_master")
        f_ps = pool.submit(score_movie_pickscore, ps_candidates, args.prompt, enabled=not bool(args.no_pickscore))
        vlm_review = f_vlm.result()
        pickscore_res = f_ps.result()
    vlm_review_s = round(time.monotonic() - t_vlm0, 2)
    mp4_probe = probe_mp4(out / "output.mp4")

    timings_s = {
        "scene_prep_s": scene_prep_s,
        "director_s": director_s,
        "workprint_s": workprint_s,
        "master_s": master_s,
        "delivery_s": delivery_check.get("elapsed_s"),
        "vlm_review_s": vlm_review_s,
        "total_s": round(time.monotonic() - t_all0, 2),
    }

    movie_rep = {
        "status": video_rep.get("status", "FAIL"),
        "prompt": args.prompt,
        "director_provider": director_provider,
        "cast_kind": cast_kind,
        "cast_glb": cast_glb if args.mode == "3d_storyboard" else None,
        "cast_clips": cast_clips,
        "scene": {
            "environment": manifest.get("environment", "studio"),
            "prep_source": prep_source,
            "actors": [{"id": a.get("id"), "role": a.get("role"), "kind": a.get("kind"), "glb": a.get("glb")} for a in actors_list],
            "impacts": len(manifest.get("impacts") or []),
        },
        "storyboard": spec,
        "workprint": workprint_rep,
        "look_name_change_edits": look_name_change_edits,
        "video_report": video_rep,
        "delivery_check": delivery_check,
        "mp4_probe": mp4_probe,
        "vlm_review": vlm_review,
        "pickscore": pickscore_res,
        "workers_used": (video_rep.get("render") or {}).get("workers_used"),
        "timings_s": timings_s,
    }
    (out / "movie_report.json").write_text(json.dumps(movie_rep, indent=2), encoding="utf-8")

    summary_md = render_summary_markdown(movie_rep)
    if args.summary_md:
        Path(args.summary_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary_md).write_text(summary_md, encoding="utf-8")
    (out / "SUMMARY.md").write_text(summary_md, encoding="utf-8")

    print(json.dumps({
        "status": movie_rep["status"],
        "director_provider": director_provider,
        "cast_glb": movie_rep["cast_glb"],
        "renderer": (video_rep.get("render") or {}).get("renderer"),
        "workers_used": movie_rep["workers_used"],
        "timings_s": timings_s,
        "mp4": mp4_probe,
        "vlm_review_status": vlm_review.get("status"),
        "pickscore_0_100": pickscore_res.get("score_0_100"),
    }, indent=2))
    if movie_rep["status"] != "PASS":
        return 1
    if not args.diagnostic_only and not mp4_probe.get("exists"):
        print("[plan_movie] ERROR: full movie render requested but output.mp4 was not created", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
