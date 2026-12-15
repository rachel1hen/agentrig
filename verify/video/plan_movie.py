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
import urllib.error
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
import run_video  # noqa: E402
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
    preferred_clip_order = ["idle", "walk", "run", "attack", "jump"]

    def _pick_clip(idx: int) -> str:
        if not clips:
            return ""
        want = preferred_clip_order[idx % len(preferred_clip_order)]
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
        }
        if mode == "2d_scene":
            sh["elements"] = [
                {"type": "title", "text": title[:44], "y": 0.14},
                {"type": "card", "title": f"Act {idx + 1}", "body": beat_txt[:80], "y": 0.42},
                {"type": "metric_bar", "label": f"Shot {idx + 1}/{n_shots}", "value": round((idx + 1) / n_shots, 2), "y": 0.72},
            ]
        shots.append(sh)

    narration = " ".join(b.rstrip(".!?") + "." for b in beats)
    spec = {
        "mode": mode,
        "title": title,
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


def _chat_completion(
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str = "",
    timeout_s: int = 180,
    max_tokens: int = 1800,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.4,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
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
        out.append(("local_gemma_qat", local_url, "gemma-local", ""))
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
        out.append(("local_gemma_qat", local_url, "gemma-local", ""))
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
        '{"title": "...", "hdri": "studio_softbox|warm_cafe_hdri|neon_tech_studio", '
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


def review_contact_sheet_vlm(
    contact_sheet: Path | None,
    prompt: str,
    provider_mode: str,
) -> dict[str, Any]:
    """Optional non-blocking VLM cinematographer review of `contact_sheet.png`."""
    if not contact_sheet or not contact_sheet.is_file() or (provider_mode or "").lower() == "deterministic":
        return {"status": "SKIPPED", "provider": None, "notes": ""}
    b64 = base64.b64encode(contact_sheet.read_bytes()).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Review this 6-frame movie contact sheet generated for the prompt: {prompt!r}. "
                        "Reply in 2 concise sentences: rate framing/lighting/camera variety out of 10 "
                        "and note one visual highlight or suggested refinement."
                    ),
                },
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }
    ]
    for label, base_url, model, api_key in _vlm_candidates(provider_mode):
        try:
            notes = _chat_completion(
                base_url=base_url,
                model=model,
                messages=messages,
                api_key=api_key,
                timeout_s=240 if label == "local_gemma_qat" else 60,
                max_tokens=220,
            )
            if notes:
                return {"status": "OK", "provider": f"{label}:{model}", "notes": notes}
        except Exception as exc:  # noqa: BLE001
            print(f"[plan_movie] VLM review {label} skipped: {exc}", file=sys.stderr)
    return {"status": "SKIPPED", "provider": None, "notes": ""}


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
    if mp4.get("exists"):
        mb = float(mp4.get("bytes", 0)) / (1024 * 1024)
        lines.append(f"- **MP4 Output:** `output.mp4` ({mb:.2f} MB) — download from the workflow **Artifacts** panel below.")
    else:
        lines.append(f"- **MP4 Output:** `{((vrep.get('mp4') or {}).get('status') or 'NOT_GENERATED')}` ({((vrep.get('mp4') or {}).get('reason') or '')})")
    if vlm.get("status") == "OK" and vlm.get("notes"):
        lines += ["", f"### VLM Cinematography Review (`{vlm.get('provider')}`)", "", f"> {vlm['notes']}"]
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
    ap.add_argument("--mode", default="3d_storyboard", choices=("3d_storyboard", "2d_explainer", "2d_scene", "2d_tutorial"))
    ap.add_argument("--cast", default="auto", help="3D cast character (`auto`, `biped`, `dragon`, `cat`, `quadruped`, or `.glb` path)")
    ap.add_argument("--aspect", default="16:9", choices=("16:9", "9:16", "1:1"))
    ap.add_argument("--duration", type=float, default=8.0, help="Movie duration in seconds (3..30, default 8)")
    ap.add_argument("--fps", type=int, default=24, choices=(24, 30))
    ap.add_argument("--scale", type=float, default=0.75, help="Resolution scale factor (0.25..1.0, default 0.75)")
    ap.add_argument("--mood", default="auto", choices=("auto", "studio_softbox", "warm_cafe_hdri", "neon_tech_studio"))
    ap.add_argument("--render-engine", default="threejs", choices=("threejs", "blender"))
    ap.add_argument("--tts-engine", default="auto", help="Audio engine (auto|kokoro|edge_tts|piper|espeak|fallback)")
    ap.add_argument("--voice", default="", help="Optional TTS voice id")
    ap.add_argument("--provider-mode", default="hybrid", choices=("hybrid", "local_gguf", "cloud", "deterministic"))
    ap.add_argument("--diagnostic-only", action="store_true", help="Render diagnostic beat stills + contact sheet only (skip MP4)")
    ap.add_argument("--outdir", default="out/movie", help="Output directory")
    ap.add_argument("--summary-md", default="", help="Optional path to write GitHub Step Summary Markdown")
    args = ap.parse_args(argv)

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    dur = max(3.0, min(30.0, float(args.duration)))
    cast_kind, cast_glb = resolve_cast_glb(args.cast, args.prompt, repo_root=ROOT)
    cast_clips = inspect_glb_clips(cast_glb, repo_root=ROOT) if args.mode == "3d_storyboard" else []
    hdri = infer_hdri(args.mood, args.prompt)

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
    (out / "storyboard.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")

    video_rep = run_video.run_video_pipeline(
        spec,
        out,
        diagnostic_only=bool(args.diagnostic_only),
        repo_root=ROOT,
        scale=float(args.scale),
    )

    sheet_raw = (video_rep.get("render") or {}).get("contact_sheet")
    sheet_path = Path(sheet_raw) if sheet_raw else None
    vlm_review = review_contact_sheet_vlm(sheet_path, args.prompt, args.provider_mode)
    mp4_probe = probe_mp4(out / "output.mp4")

    movie_rep = {
        "status": video_rep.get("status", "FAIL"),
        "prompt": args.prompt,
        "director_provider": director_provider,
        "cast_kind": cast_kind,
        "cast_glb": cast_glb if args.mode == "3d_storyboard" else None,
        "cast_clips": cast_clips,
        "storyboard": spec,
        "video_report": video_rep,
        "mp4_probe": mp4_probe,
        "vlm_review": vlm_review,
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
        "mp4": mp4_probe,
        "vlm_review_status": vlm_review.get("status"),
    }, indent=2))
    if movie_rep["status"] != "PASS":
        return 1
    if not args.diagnostic_only and not mp4_probe.get("exists"):
        print("[plan_movie] ERROR: full movie render requested but output.mp4 was not created", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
