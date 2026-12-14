#!/usr/bin/env python3
"""Declarative storyboard schema, validation, beat sampling, and SRT export for `agentrig-video`.

Supports three CPU-first video modes:
  - `2d_explainer`: Editorial illustrated character + stipple/paper grain + kinetic UI cards & captions.
  - `2d_tutorial`:  Beat-synced music/piano/diagram tutorial with exact note timeline & hand animations.
  - `3d_storyboard`: Multi-shot 3D director reusing AgentRig-verified GLBs / CC0 ARKit base avatars.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VALID_MODES = ("2d_explainer", "2d_tutorial", "3d_storyboard")

ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}

# Standard piano key 1..8 -> Hz (E minor / Carol of the Bells scale: B4, C5, D5, E5, F#5, G5, A5, B5)
KEY_FREQ_HZ: dict[int, float] = {
    1: 493.88,  # B4
    2: 523.25,  # C5
    3: 587.33,  # D5
    4: 659.25,  # E5
    5: 739.99,  # F#5
    6: 783.99,  # G5
    7: 880.00,  # A5
    8: 987.77,  # B5
}


def load_storyboard(path: Path) -> dict[str, Any]:
    """Load a storyboard from JSON or YAML."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        data = json.loads(raw)
    else:
        try:
            import yaml  # type: ignore[import-not-found]
            data = yaml.safe_load(raw)
        except Exception:
            data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"storyboard must be a mapping: {path}")
    return data


def resolve_resolution(aspect: str = "9:16", scale: float = 1.0) -> tuple[int, int]:
    """Return even (width, height) pixels suitable for H.264/yuv420p encoding."""
    base_w, base_h = ASPECT_PRESETS.get(str(aspect), (1080, 1920))
    w = max(64, int(round(base_w * scale)))
    h = max(64, int(round(base_h * scale)))
    # Ensure H.264 even dimensions
    return (w - (w % 2), h - (h % 2))


def validate_storyboard(spec: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate and normalize a storyboard dictionary."""
    errors: list[str] = []
    out = json.loads(json.dumps(spec))

    mode = str(out.get("mode") or "2d_explainer").strip()
    if mode not in VALID_MODES:
        errors.append(f"invalid mode {mode!r}; expected one of {VALID_MODES}")
    out["mode"] = mode

    aspect = str(out.get("aspect") or "9:16").strip()
    if aspect not in ASPECT_PRESETS:
        errors.append(f"invalid aspect {aspect!r}; expected one of {tuple(ASPECT_PRESETS)}")
    out["aspect"] = aspect if aspect in ASPECT_PRESETS else "9:16"

    fps = int(out.get("fps") or 30)
    if not (1 <= fps <= 60):
        errors.append(f"fps must be between 1 and 60, got {fps}")
    out["fps"] = max(1, min(60, fps))

    duration_s = float(out.get("duration_s") or 6.0)
    if not (0.5 <= duration_s <= 300.0):
        errors.append(f"duration_s must be in [0.5, 300.0], got {duration_s}")
    out["duration_s"] = max(0.5, min(300.0, duration_s))

    out.setdefault("title", "AgentRig Video")
    out.setdefault("subtitle", "")
    out["shots"] = [s for s in (out.get("shots") or []) if isinstance(s, dict)]
    out["captions"] = [c for c in (out.get("captions") or []) if isinstance(c, dict)]
    out["notes"] = [n for n in (out.get("notes") or []) if isinstance(n, dict)]

    if mode == "2d_tutorial" and not out["notes"]:
        errors.append("mode '2d_tutorial' requires a non-empty notes[] timeline")
    if mode == "3d_storyboard" and not out["shots"]:
        errors.append("mode '3d_storyboard' requires at least one shot in shots[]")

    for idx, cap in enumerate(out["captions"]):
        t0 = float(cap.get("start", 0.0))
        t1 = float(cap.get("end", t0 + 1.0))
        if t1 <= t0:
            errors.append(f"caption[{idx}] has end ({t1}) <= start ({t0})")

    for idx, note in enumerate(out["notes"]):
        t0 = float(note.get("t", 0.0))
        dur = float(note.get("dur", 0.35))
        key = int(note.get("key", 1))
        if t0 < 0 or dur <= 0:
            errors.append(f"note[{idx}] has invalid timing t={t0}, dur={dur}")
        if not (1 <= key <= 8):
            errors.append(f"note[{idx}] key={key} out of range 1..8")

    return (len(errors) == 0, errors, out)


def sample_diagnostic_times(spec: dict[str, Any], count: int = 6) -> list[float]:
    """Select key diagnostic timestamps (shot cuts, note attacks, and evenly spaced beats)."""
    dur = float(spec.get("duration_s") or 6.0)
    count = max(2, min(12, int(count)))
    anchors: list[float] = []
    for s in (spec.get("shots") or []):
        t = float(s.get("start", 0.0)) + 0.15
        if 0.0 <= t <= dur:
            anchors.append(round(t, 3))
    for n in (spec.get("notes") or [])[:4]:
        t = float(n.get("t", 0.0)) + 0.05
        if 0.0 <= t <= dur:
            anchors.append(round(t, 3))
    if len(anchors) >= count:
        step = len(anchors) / float(count)
        return sorted(set(anchors[int(i * step)] for i in range(count)))
    # Fill evenly across duration
    times = [round((dur * (i + 0.5)) / float(count), 3) for i in range(count)]
    return times


def _fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000.0)))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{milli:03d}"


def export_srt(captions: list[dict[str, Any]], out_path: Path) -> Path:
    """Write standard SubRip (.srt) captions for ffmpeg burn-in or soft-subs."""
    lines: list[str] = []
    for idx, cap in enumerate(captions, start=1):
        t0 = _fmt_srt_time(float(cap.get("start", 0.0)))
        t1 = _fmt_srt_time(float(cap.get("end", float(cap.get("start", 0.0)) + 1.5)))
        text = str(cap.get("text") or "").strip()
        if not text:
            continue
        lines.append(f"{idx}\n{t0} --> {t1}\n{text}\n")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def demo_storyboard(mode: str) -> dict[str, Any]:
    """Return built-in CPU-ready demo storyboards for each supported video mode."""
    if mode == "2d_tutorial":
        # Carol of the Bells — 3-2-3-1 repeating motif (exact beat sync)
        motif = [3, 2, 3, 1]
        notes: list[dict[str, Any]] = []
        t = 0.25
        for rep in range(4):
            for step_idx, key in enumerate(motif):
                dur = 0.28 if step_idx in (1, 2) else 0.34
                notes.append({
                    "t": round(t, 3),
                    "dur": dur,
                    "key": key,
                    "freq_hz": KEY_FREQ_HZ[key],
                    "bar": rep,
                    "step": step_idx,
                })
                t += dur
        return {
            "mode": "2d_tutorial",
            "aspect": "9:16",
            "fps": 30,
            "duration_s": round(t + 0.4, 2),
            "title": "Carol of the Bells",
            "subtitle": "EASY · ONE FINGER · RIGHT HAND",
            "card_sequence": [3, 2, 3, 1],
            "repeat_count": 4,
            "notes": notes,
            "captions": [
                {"start": 0.2, "end": 2.6, "text": "Follow the highlighted 3 - 2 - 3 - 1 pattern"},
                {"start": 2.7, "end": round(t + 0.2, 2), "text": "Keep a steady rhythm — four times through"},
            ],
        }

    if mode == "3d_storyboard":
        return {
            "mode": "3d_storyboard",
            "aspect": "9:16",
            "fps": 30,
            "duration_s": 6.0,
            "title": "AgentRig 3D Explainer",
            "subtitle": "Diagnostic Stills -> Contact Sheet -> MP4",
            "hdri": "studio_softbox",
            "assets": [
                {
                    "id": "hero",
                    "glb": "docs/assets/models/biped_v6.glb",
                    "clip": "idle",
                    "position": [0.0, 0.0, 0.0],
                }
            ],
            "shots": [
                {"id": "shot_1_wide", "start": 0.0, "end": 2.0, "camera": "three_quarter_wide", "dof_focus_m": 2.8, "caption": "Meet your AgentRig hero — verified in 3 engines."},
                {"id": "shot_2_closeup", "start": 2.0, "end": 4.0, "camera": "hero_closeup", "dof_focus_m": 1.3, "caption": "Diagnostic stills check framing and PBR lighting first."},
                {"id": "shot_3_rack", "start": 4.0, "end": 6.0, "camera": "rack_focus_orbit", "dof_focus_m": 1.8, "caption": "Then ffmpeg muxes 30fps frames + audio into MP4."},
            ],
            "captions": [
                {"start": 0.1, "end": 1.9, "text": "Meet your AgentRig hero — verified in 3 engines."},
                {"start": 2.1, "end": 3.9, "text": "Diagnostic stills check framing and PBR lighting first."},
                {"start": 4.1, "end": 5.9, "text": "Then ffmpeg muxes 30fps frames + audio into MP4."},
            ],
        }

    # Default: 2d_explainer (editorial illustrated character + stipple grain + UI card)
    return {
        "mode": "2d_explainer",
        "aspect": "9:16",
        "fps": 30,
        "duration_s": 6.0,
        "title": "storytelling so",
        "accent_word": "addictive",
        "subtitle": "CPU-first illustrated reels powered by AgentRig",
        "character": {
            "hat_color": "#E4673B",
            "sweater_color": "#D9D6CF",
            "outline_color": "#1E1D1B",
        },
        "shots": [
            {"id": "hook", "start": 0.0, "end": 2.0, "pose": "point_up", "progress": 0.25},
            {"id": "explain", "start": 2.0, "end": 4.0, "pose": "wave_open", "progress": 0.62},
            {"id": "payoff", "start": 4.0, "end": 6.0, "pose": "point_card", "progress": 0.95},
        ],
        "captions": [
            {"start": 0.1, "end": 1.9, "text": "Hook viewers in the first two seconds."},
            {"start": 2.1, "end": 3.9, "text": "Rigged 2D limbs stay grounded and smooth on CPU."},
            {"start": 4.1, "end": 5.9, "text": "Contact-sheet QA before exporting your final reel."},
        ],
    }
