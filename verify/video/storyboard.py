#!/usr/bin/env python3
"""Storyboard schema, validation, SRT export, and built-in demos for `agentrig-video`."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}

VALID_MODES = (
    "2d_explainer",
    "2d_tutorial",
    "2d_scene",
    "3d_storyboard",
    "remotion",
    "manim",
    "rive",
    "custom_code",
)

# Frequency map (Hz) for default 8-key diatonic piano tutorials (keys 1..8 = C5..C6)
PIANO_KEY_FREQ: dict[int, float] = {
    1: 523.25,  # C5
    2: 587.33,  # D5
    3: 659.25,  # E5
    4: 698.46,  # F5
    5: 783.99,  # G5
    6: 880.00,  # A5
    7: 987.77,  # B5
    8: 1046.50, # C6
}


def latest_model_glb(kind: str = "biped", repo_root: Path | None = None) -> str:
    """Return repo-relative path to the newest `docs/assets/models/<kind>_v*.glb` (resilient to version pruning)."""
    import re
    root = repo_root or Path(__file__).resolve().parents[2]
    mdir = root / "docs" / "assets" / "models"
    if mdir.is_dir():
        cands: list[tuple[int, Path]] = []
        pat = re.compile(rf"^{re.escape(kind)}_v(\d+)\.glb$")
        for fp in mdir.iterdir():
            m = pat.match(fp.name)
            if m and fp.is_file():
                cands.append((int(m.group(1)), fp))
        if cands:
            cands.sort(key=lambda t: t[0])
            return cands[-1][1].relative_to(root).as_posix()
        any_glbs = sorted(fp for fp in mdir.iterdir() if fp.is_file() and fp.suffix == ".glb")
        if any_glbs:
            return any_glbs[-1].relative_to(root).as_posix()
    return f"docs/assets/models/{kind}_v12.glb"


def resolve_resolution(aspect: str = "9:16", *, scale: float = 1.0) -> tuple[int, int]:
    """Return even pixel `(width, height)` for a given aspect ratio and preview scale."""
    base_w, base_h = ASPECT_PRESETS.get(str(aspect or "9:16"), ASPECT_PRESETS["9:16"])
    sc = max(0.15, min(1.0, float(scale)))
    w = max(120, int(round(base_w * sc)) // 2 * 2)
    h = max(120, int(round(base_h * sc)) // 2 * 2)
    return w, h


def load_storyboard(path: Path) -> dict[str, Any]:
    """Load storyboard from JSON or YAML (pure-Python JSON fallback when PyYAML is absent)."""
    txt = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() == ".json":
        data = json.loads(txt)
    else:
        try:
            import yaml  # type: ignore[import-untyped]
            data = yaml.safe_load(txt)
        except Exception:  # noqa: BLE001
            data = json.loads(txt)
    if not isinstance(data, dict):
        raise ValueError("Storyboard root must be a mapping/object")
    return data


def validate_storyboard(spec: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate and normalize a storyboard dict. Returns `(ok, errors, normalized)`."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        return False, ["storyboard must be a JSON/YAML object"], {}

    mode = str(spec.get("mode") or "2d_explainer").strip()
    if mode not in VALID_MODES:
        errors.append(f"invalid mode '{mode}' (expected one of {', '.join(VALID_MODES)})")

    aspect = str(spec.get("aspect") or "9:16").strip()
    if aspect not in ASPECT_PRESETS:
        errors.append(f"invalid aspect '{aspect}' (expected one of {', '.join(ASPECT_PRESETS)})")

    fps = int(spec.get("fps") or 30)
    if fps < 10 or fps > 60:
        errors.append(f"fps out of range [10..60]: {fps}")

    duration_s = float(spec.get("duration_s") or 0.0)
    if duration_s <= 0.2 or duration_s > 300.0:
        errors.append(f"duration_s out of range (0.2..300): {duration_s}")

    shots = spec.get("shots") if isinstance(spec.get("shots"), list) else []
    notes = spec.get("notes") if isinstance(spec.get("notes"), list) else []
    assets = spec.get("assets") if isinstance(spec.get("assets"), list) else []
    captions = spec.get("captions") if isinstance(spec.get("captions"), list) else []

    if mode == "2d_tutorial":
        if not notes:
            errors.append("2d_tutorial mode requires non-empty `notes` list")
        for idx, n in enumerate(notes):
            if not isinstance(n, dict):
                errors.append(f"notes[{idx}] must be a dict")
                continue
            k = int(n.get("key") or 0)
            if k < 1 or k > 8:
                errors.append(f"notes[{idx}].key must be 1..8 (got {k})")
            t = float(n.get("t", -1.0))
            if t < 0.0:
                errors.append(f"notes[{idx}].t must be >= 0")
    elif mode == "3d_storyboard":
        if not assets:
            errors.append("3d_storyboard mode requires at least one AgentRig GLB in `assets`")
        if not shots:
            errors.append("3d_storyboard mode requires at least one shot in `shots`")
    else:
        if not shots:
            errors.append(f"{mode} mode requires non-empty `shots` list")

    norm_notes: list[dict[str, Any]] = []
    for n in notes:
        if isinstance(n, dict):
            k = max(1, min(8, int(n.get("key") or 1)))
            norm_notes.append({
                "t": round(max(0.0, float(n.get("t", 0.0))), 3),
                "dur": round(max(0.08, float(n.get("dur", 0.35))), 3),
                "key": k,
                "label": str(n.get("label") or k),
                "freq_hz": float(n.get("freq_hz") or PIANO_KEY_FREQ[k]),
                "phrase": int(n.get("phrase") or 0),
                "repeat_dot": int(n.get("repeat_dot") or 1),
            })

    norm_shots: list[dict[str, Any]] = []
    for idx, sh in enumerate(shots):
        if isinstance(sh, dict):
            s0 = max(0.0, float(sh.get("start", 0.0)))
            s1 = max(s0 + 0.1, float(sh.get("end", s0 + 2.0)))
            norm_shots.append({
                "id": str(sh.get("id") or f"shot_{idx + 1}"),
                "start": round(s0, 3),
                "end": round(s1, 3),
                "headline": str(sh.get("headline") or ""),
                "emphasis": str(sh.get("emphasis") or ""),
                "gesture": str(sh.get("gesture") or "point_up"),
                "card_title": str(sh.get("card_title") or ""),
                "card_progress": float(sh.get("card_progress", 0.35)),
                "skip_cta": bool(sh.get("skip_cta", True)),
                "camera": str(sh.get("camera") or "three_quarter_wide"),
                "camera_end": str(sh.get("camera_end") or sh.get("camera") or "three_quarter_wide"),
                "camera_motion": str(sh.get("camera_motion") or "dolly"),
                "dof_focus_m": float(sh.get("dof_focus_m", 2.2)),
                "dof_focus_end_m": float(sh.get("dof_focus_end_m", sh.get("dof_focus_m", 2.2))),
                "f_stop": float(sh.get("f_stop", 2.8)),
                "clip": str(sh.get("clip") or ""),
                "caption": str(sh.get("caption") or ""),
                "elements": list(sh.get("elements") or []) if isinstance(sh.get("elements"), list) else [],
                "manim_formula": str(sh.get("manim_formula") or ""),
                "rive_state": str(sh.get("rive_state") or "talking"),
                "track_target": str(sh.get("track_target") or "hero"),
            })

    # Auto-derive captions from shots if not explicitly supplied
    norm_captions: list[dict[str, Any]] = []
    if captions:
        for c in captions:
            if isinstance(c, dict) and str(c.get("text") or "").strip():
                norm_captions.append({
                    "start": round(max(0.0, float(c.get("start", 0.0))), 3),
                    "end": round(max(0.1, float(c.get("end", 1.0))), 3),
                    "text": str(c["text"]).strip(),
                })
    else:
        for sh in norm_shots:
            txt = sh["caption"] or f"{sh['headline']} {sh['emphasis']}".strip()
            if txt:
                norm_captions.append({"start": sh["start"], "end": sh["end"], "text": txt})

    narration = str(spec.get("narration") or "").strip()
    if not narration and norm_captions:
        narration = " ".join(c["text"] for c in norm_captions)

    normalized: dict[str, Any] = {
        "mode": mode,
        "title": str(spec.get("title") or "AgentRig Video"),
        "aspect": aspect,
        "fps": fps,
        "duration_s": round(max(0.5, duration_s), 3),
        "engine": str(spec.get("engine") or "auto").strip().lower(),
        "tts_engine": str(spec.get("tts_engine") or "auto").strip().lower(),
        "voice": str(spec.get("voice") or "").strip(),
        "narration": narration,
        "theme": dict(spec.get("theme") or {}) if isinstance(spec.get("theme"), dict) else {},
        "shots": norm_shots,
        "notes": norm_notes,
        "phrases": list(spec.get("phrases") or []) if isinstance(spec.get("phrases"), list) else [],
        "assets": assets,
        "captions": norm_captions,
        "hdri": str(spec.get("hdri") or "studio_softbox"),
        "rive_file": str(spec.get("rive_file") or ""),
        "causal_arc": str(spec.get("causal_arc") or "").strip(),
        "custom_code": str(spec.get("custom_code") or ""),
        "environment": spec.get("environment") if isinstance(spec.get("environment"), (str, dict)) else "studio",
        "actors": list(spec.get("actors") or []) if isinstance(spec.get("actors"), list) else [],
        "impacts": list(spec.get("impacts") or []) if isinstance(spec.get("impacts"), list) else [],
    }
    return len(errors) == 0, errors, normalized


def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hh = ms_total // 3_600_000
    mm = (ms_total % 3_600_000) // 60_000
    ss = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def export_srt(captions: list[dict[str, Any]], out_path: Path) -> Path:
    """Write standard SubRip `.srt` subtitles."""
    lines: list[str] = []
    for idx, cap in enumerate(captions or [], start=1):
        lines.append(str(idx))
        lines.append(f"{_fmt_srt_time(cap.get('start', 0.0))} --> {_fmt_srt_time(cap.get('end', 1.0))}")
        lines.append(str(cap.get("text") or "").strip())
        lines.append("")
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def sample_diagnostic_times(spec: dict[str, Any], count: int = 6) -> list[float]:
    """Choose deterministic diagnostic timestamps across the storyboard for contact_sheet.png."""
    dur = max(0.5, float(spec.get("duration_s") or 6.0))
    n = max(2, min(12, int(count)))
    step = dur / float(n)
    return [round(min(dur - 0.05, (i + 0.5) * step), 3) for i in range(n)]


def demo_storyboard(mode: str = "2d_explainer") -> dict[str, Any]:
    """Return a clean built-in storyboard for any supported `agentrig-video` mode."""
    if mode == "2d_tutorial":
        seq = [
            (3, 0.35), (2, 0.18), (3, 0.18), (1, 0.35),
            (3, 0.35), (2, 0.18), (3, 0.18), (1, 0.35),
            (4, 0.35), (3, 0.18), (4, 0.18), (2, 0.35),
            (5, 0.35), (4, 0.18), (3, 0.18), (1, 0.55),
        ]
        notes: list[dict[str, Any]] = []
        t = 0.25
        for idx, (k, d) in enumerate(seq):
            notes.append({
                "t": round(t, 3),
                "dur": d,
                "key": k,
                "label": str(k),
                "phrase": idx // 4,
                "repeat_dot": (idx % 4) + 1,
            })
            t += d + 0.06
        return {
            "mode": "2d_tutorial",
            "title": "Carol of the Bells — Instant Piano",
            "aspect": "9:16",
            "fps": 30,
            "duration_s": round(t + 0.4, 2),
            "phrases": [
                {"label": "3 - 2 - 3 - 1", "repeats": 2},
                {"label": "4 - 3 - 4 - 2", "repeats": 1},
                {"label": "5 - 4 - 3 - 1", "repeats": 1},
            ],
            "notes": notes,
            "captions": [
                {"start": 0.2, "end": 2.4, "text": "Play 3 - 2 - 3 - 1 (x2)"},
                {"start": 2.4, "end": round(t + 0.2, 2), "text": "Then climb to 4 and resolve to 1"},
            ],
        }

    if mode == "3d_storyboard":
        return {
            "mode": "3d_storyboard",
            "title": "The Decoy Effect — AgentRig 3D Short",
            "aspect": "9:16",
            "fps": 30,
            "duration_s": 6.0,
            "hdri": "warm_cafe_hdri",
            "tts_engine": "auto",
            "voice": "af_heart",
            "assets": [
                {"id": "hero", "glb": latest_model_glb("biped"), "role": "presenter"},
            ],
            "shots": [
                {
                    "id": "shot_1_intro",
                    "start": 0.0, "end": 2.0,
                    "camera": "three_quarter_wide",
                    "camera_end": "hero_closeup",
                    "camera_motion": "dolly",
                    "dof_focus_m": 2.4, "dof_focus_end_m": 1.6, "f_stop": 2.4,
                    "caption": "Small is $3.00 and Large is $7.00.",
                },
                {
                    "id": "shot_2_decoy",
                    "start": 2.0, "end": 4.0,
                    "camera": "hero_closeup",
                    "camera_end": "rack_focus_orbit",
                    "camera_motion": "rack_focus",
                    "dof_focus_m": 1.35, "dof_focus_end_m": 2.1, "f_stop": 1.8,
                    "caption": "Until a $6.50 medium appears as a decoy.",
                },
                {
                    "id": "shot_3_payoff",
                    "start": 4.0, "end": 6.0,
                    "camera": "rack_focus_orbit",
                    "camera_end": "three_quarter_wide",
                    "camera_motion": "orbit",
                    "dof_focus_m": 1.85, "dof_focus_end_m": 2.4, "f_stop": 2.8,
                    "caption": "Suddenly the $7.00 large feels like a bargain.",
                },
            ],
        }

    if mode == "2d_scene":
        return {
            "mode": "2d_scene",
            "title": "General Composable Motion Scene",
            "aspect": "9:16",
            "fps": 30,
            "duration_s": 6.0,
            "tts_engine": "auto",
            "theme": {"bg": "#F3EFE8", "ink": "#181818", "accent": "#E86A33"},
            "shots": [
                {
                    "id": "scene_hook",
                    "start": 0.0, "end": 2.0,
                    "headline": "Why CPU",
                    "emphasis": "motion wins",
                    "caption": "Composable SVG + Remotion + Manim scenes run cleanly on CPU.",
                    "elements": [
                        {"type": "callout_badge", "text": "100% LOCAL CPU", "x": 0.5, "y": 0.14},
                        {"type": "headline", "text": "Why CPU", "emphasis": "motion wins", "y": 0.22},
                        {
                            "type": "diagram_bars",
                            "title": "Render Speed (FPS)",
                            "y": 0.36,
                            "bars": [
                                {"label": "2D SVG", "value": 0.92, "color": "#E86A33"},
                                {"label": "Remotion", "value": 0.78, "color": "#2A9D8F"},
                                {"label": "Manim", "value": 0.65, "color": "#264653"},
                            ],
                        },
                        {"type": "character_2d", "gesture": "point_up", "y": 0.80},
                    ],
                },
                {
                    "id": "scene_flow",
                    "start": 2.0, "end": 4.0,
                    "headline": "Lip-synced",
                    "emphasis": "narrators",
                    "caption": "Kokoro-82M or edge-tts drives Rhubarb visemes in real time.",
                    "elements": [
                        {"type": "headline", "text": "Lip-synced", "emphasis": "narrators", "y": 0.18},
                        {
                            "type": "diagram_nodes",
                            "y": 0.38,
                            "nodes": ["Script", "Kokoro / edge-tts", "Rhubarb Visemes", "MP4"],
                        },
                        {"type": "character_2d", "gesture": "wave", "y": 0.80},
                    ],
                },
                {
                    "id": "scene_payoff",
                    "start": 4.0, "end": 6.0,
                    "headline": "Verified",
                    "emphasis": "every beat",
                    "caption": "Contact sheets gate layout and contrast before final MP4 render.",
                    "elements": [
                        {"type": "headline", "text": "Verified", "emphasis": "every beat", "y": 0.18},
                        {"type": "ui_card", "title": "Export 1080x1920 MP4", "progress": 0.88, "skip_cta": False, "y": 0.42},
                        {"type": "character_2d", "gesture": "present", "y": 0.80},
                    ],
                },
            ],
        }

    if mode in ("remotion", "manim", "rive"):
        return {
            "mode": mode,
            "title": f"AgentRig {mode.title()} Reel",
            "aspect": "16:9" if mode == "manim" else "9:16",
            "fps": 30,
            "duration_s": 6.0,
            "engine": mode,
            "tts_engine": "auto",
            "theme": {"bg": "#F2EDE4" if mode != "manim" else "#0F141E", "ink": "#181818" if mode != "manim" else "#F4F6FA", "accent": "#E86A33"},
            "shots": [
                {
                    "id": "beat_1",
                    "start": 0.0, "end": 2.0,
                    "headline": "Storytelling",
                    "emphasis": f"with {mode.title()}",
                    "manim_formula": "E = mc^2",
                    "rive_state": "intro_wave",
                    "caption": f"Programmatic {mode.title()} animation driven by AgentRig storyboards.",
                },
                {
                    "id": "beat_2",
                    "start": 2.0, "end": 4.0,
                    "headline": "Kokoro &",
                    "emphasis": "Rhubarb sync",
                    "manim_formula": "f(t) = 1 - (1 - t)^3",
                    "rive_state": "talking",
                    "caption": "Voiceover timing and visemes stay locked to every frame.",
                },
                {
                    "id": "beat_3",
                    "start": 4.0, "end": 6.0,
                    "headline": "Ship 100%",
                    "emphasis": "local MP4",
                    "manim_formula": "SSIM >= 0.95",
                    "rive_state": "celebrate",
                    "caption": "Deterministic contact sheet verification before final render.",
                },
            ],
        }

    if mode == "custom_code":
        return {
            "mode": "custom_code",
            "title": "Resonant Pendulum — Procedural Kinetic Film",
            "causal_arc": (
                "A luminous pendulum coils back and strikes the crystal core, so shockwave rings "
                "ignite every orbiting chime in turn until the chamber settles in harmonic glow."
            ),
            "aspect": "16:9",
            "fps": 24,
            "duration_s": 6.0,
            "hdri": "neon_tech_studio",
            "shots": [
                {
                    "id": "coil",
                    "start": 0.0, "end": 2.0,
                    "headline": "Coil & Tension",
                    "emphasis": "frame-one hook",
                    "caption": "The striker draws back as energy builds in the chamber.",
                },
                {
                    "id": "impact",
                    "start": 2.0, "end": 4.2,
                    "headline": "Strike & Cascade",
                    "emphasis": "causal ripple",
                    "caption": "Impact launches harmonic shockwaves across the orbiting chimes.",
                },
                {
                    "id": "resolve",
                    "start": 4.2, "end": 6.0,
                    "headline": "Harmonic Resolve",
                    "emphasis": "clean payoff",
                    "caption": "Every ring settles into warm resonant equilibrium.",
                },
            ],
        }

    # Default: 2d_explainer (editorial paper-grain character + kinetic typography + video player card)
    return {
        "mode": "2d_explainer",
        "title": "Storytelling So Addictive",
        "aspect": "9:16",
        "fps": 30,
        "duration_s": 6.0,
        "tts_engine": "auto",
        "theme": {"bg": "#F2EDE4", "ink": "#181818", "accent": "#E86A33"},
        "shots": [
            {
                "id": "hook",
                "start": 0.0, "end": 2.0,
                "headline": "storytelling so",
                "emphasis": "addictive",
                "gesture": "point_up",
                "card_progress": 0.25,
                "skip_cta": True,
                "caption": "How to hook viewers in the first 2 seconds.",
            },
            {
                "id": "conflict",
                "start": 2.0, "end": 4.0,
                "headline": "they refuse to",
                "emphasis": "hit skip",
                "gesture": "wave",
                "card_progress": 0.62,
                "skip_cta": True,
                "caption": "Replace boring intros with an instant visual question.",
            },
            {
                "id": "payoff",
                "start": 4.0, "end": 6.0,
                "headline": "every beat",
                "emphasis": "pays off",
                "gesture": "present",
                "card_progress": 0.94,
                "skip_cta": False,
                "caption": "Tight cuts + crisp subtitles keep retention high.",
            },
        ],
    }
