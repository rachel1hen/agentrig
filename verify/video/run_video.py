#!/usr/bin/env python3
"""Main CLI & pipeline runner for the `agentrig-video` modular sub-skill.

Supports 7 modes across CPU & GPU:
  - `2d_explainer`  : Editorial 2D illustrated character + kinetic typography + UI card
  - `2d_tutorial`   : Beat-synced piano/music tutorial with FluidSynth / harmonic audio
  - `2d_scene`      : General composable scene-graph renderer (bars, nodes, cards, custom SVG)
  - `3d_storyboard` : Multi-shot animated 3D director (Three.js/Playwright + Blender EEVEE/Cycles)
  - `remotion`      : Remotion 4 + Official Agent Skills (`npx skills add remotion-dev/skills`) / Remocn
  - `manim`         : Manim Community scene generator + headless render bridge
  - `rive`          : Rive `.riv` state-machine capture harness wired to `lipsync.json`

Audio: Kokoro-82M / edge-tts / Piper / FluidSynth + Rhubarb Lip Sync (or deterministic CPU fallback).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
for _p in (str(HERE), str(VERIFY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_synth  # noqa: E402
import custom_film  # noqa: E402
import deliver_check  # noqa: E402
import director_3d  # noqa: E402
import engines  # noqa: E402
import render_2d  # noqa: E402
import storyboard as sb  # noqa: E402


def run_video_pipeline(
    spec: dict[str, Any],
    outdir: Path,
    *,
    diagnostic_only: bool = True,
    repo_root: Path = ROOT,
    scale: float = 0.5,
    workers: int = 0,
    skip_delivery_check: bool = False,
    prepped_audio: Path | None = None,
    prepped_lipsync: Path | None = None,
) -> dict[str, Any]:
    """Execute one complete `agentrig-video` pipeline pass and write `video_report.json`."""
    ok, errors, norm = sb.validate_storyboard(spec)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    if not ok:
        rep = {"status": "FAIL", "errors": errors, "mode": norm.get("mode")}
        (out / "video_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    (out / "storyboard.normalized.json").write_text(json.dumps(norm, indent=2), encoding="utf-8")
    srt_path = sb.export_srt(norm.get("captions") or [], out / "captions.srt")

    # 1. Audio synthesis (reuse pre-synthesized WAV from parallel prep-audio job when supplied)
    import shutil
    wav_path = out / "audio.wav"
    if prepped_audio and Path(prepped_audio).is_file():
        if Path(prepped_audio).resolve() != wav_path.resolve():
            shutil.copy2(prepped_audio, wav_path)
        audio_rep = {"status": "REUSED_PARALLEL_PREP", "wav_path": str(wav_path)}
    elif norm["mode"] == "2d_tutorial":
        audio_rep = audio_synth.synthesize_music_fluidsynth(norm["notes"], norm["duration_s"], wav_path)
    elif norm.get("narration"):
        audio_rep = audio_synth.synthesize_tts(
            norm["narration"], wav_path,
            engine=norm.get("tts_engine") or "auto",
            voice=norm.get("voice") or "",
            duration_s=norm["duration_s"],
            subtitles_out=out / "captions.vtt",
        )
    else:
        audio_rep = audio_synth.synthesize_ui_track(norm.get("shots") or [], norm["duration_s"], wav_path)

    # 2. Lip-sync viseme + ARKit blendshape extraction (reuse prepped cues if supplied)
    lipsync_path = out / "lipsync.json"
    if prepped_lipsync and Path(prepped_lipsync).is_file():
        if Path(prepped_lipsync).resolve() != lipsync_path.resolve():
            shutil.copy2(prepped_lipsync, lipsync_path)
        lip_data = json.loads(lipsync_path.read_text(encoding="utf-8"))
        lipsync_rep = {
            "engine": lip_data.get("engine", "reused_parallel"),
            "cue_count": len(lip_data.get("mouthCues") or []),
            "mouthCues": lip_data.get("mouthCues") or [],
        }
    else:
        lipsync_rep = audio_synth.extract_lipsync_visemes(
            wav_path, transcript=norm.get("narration") or "", out_json=lipsync_path, fps=int(norm["fps"]),
        )

    # 3. Mode-specific engine scaffold + diagnostic contact sheet (+ optional full frames)
    engine_rep: dict[str, Any] = {"engine": norm["mode"], "status": "NATIVE"}
    mode = norm["mode"]

    if mode == "3d_storyboard":
        render_rep = director_3d.render_3d_storyboard(
            norm, out, repo_root=repo_root, diagnostic_only=diagnostic_only,
            scale=scale, lipsync_path=lipsync_path, workers=workers,
        )
        status = render_rep.get("status", "PASS")
    elif mode == "custom_code":
        render_rep = custom_film.render_custom_film(
            norm, out,
            custom_code=norm.get("custom_code") or None,
            diagnostic_only=diagnostic_only,
            scale=scale,
            wav_path=wav_path,
            out_mp4=out / "output.mp4",
            workers=workers,
        )
        engine_rep = {"engine": "custom_code", "script_path": render_rep.get("script_path"), "status": render_rep.get("status")}
        status = render_rep.get("status", "PASS")
    else:
        if mode == "remotion":
            engine_rep = engines.generate_remotion_project(norm, out, lipsync=lipsync_rep, audio_wav=wav_path)
            if not diagnostic_only:
                engine_rep["render_result"] = engines.render_remotion(Path(engine_rep["project_dir"]), out / "output.mp4")
        elif mode == "manim":
            engine_rep = engines.generate_manim_scene(norm, out / "manim_scene.py")
            if not diagnostic_only:
                engine_rep["render_result"] = engines.render_manim(Path(engine_rep["scene_py"]), out)
        elif mode == "rive":
            engine_rep = engines.generate_rive_stage(norm, out, lipsync=lipsync_rep)

        render_rep = render_2d.render_2d_storyboard(
            norm, out, diagnostic_only=diagnostic_only, scale=scale, lipsync=lipsync_rep, workers=workers,
        )
        status = "PASS" if render_rep.get("contact_sheet") else "FAIL"

    # 4. Optional MP4 mux via ffmpeg when full frames were rendered (custom_code pipes directly)
    mp4_rep: dict[str, Any] = {"status": "SKIPPED", "reason": "diagnostic_only=True"}
    if mode == "custom_code":
        mp4_rep = dict(render_rep.get("mp4") or mp4_rep)
    elif not diagnostic_only and (out / "frames").is_dir() and list((out / "frames").glob("f_*.png")):
        mp4_rep = render_2d.mux_mp4_ffmpeg(
            out / "frames", wav_path, out / "output.mp4", fps=int(norm["fps"]),
        )

    # 5. Step 5 Delivery Verification ("Deliver what you saw") whenever output.mp4 exists
    shot_joins = [round(float(s.get("end", 0.0)), 3) for s in (norm.get("shots") or [])[:-1]]
    delivery_rep = (
        deliver_check.verify_delivered_mp4(
            out / "output.mp4",
            expected_duration_s=float(norm["duration_s"]),
            shot_joins=shot_joins,
            fps=float(norm["fps"]),
            outdir=out,
        )
        if (not diagnostic_only and not skip_delivery_check and (out / "output.mp4").is_file())
        else {"status": "SKIPPED", "reason": "skip_delivery_check, diagnostic_only, or no output.mp4"}
    )

    report = {
        "status": status,
        "mode": mode,
        "aspect": norm["aspect"],
        "fps": norm["fps"],
        "duration_s": norm["duration_s"],
        "srt_path": str(srt_path),
        "audio": audio_rep,
        "lipsync": {"engine": lipsync_rep["engine"], "cue_count": lipsync_rep["cue_count"], "json_path": str(lipsync_path)},
        "engine_bridge": engine_rep,
        "render": render_rep,
        "mp4": mp4_rep,
        "delivery_check": delivery_rep,
        "detected_backends": {
            "audio": audio_synth.detect_audio_backends(),
            "engines": engines.detect_video_engines(),
        },
    }
    (out / "video_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AgentRig Video sub-skill runner (CPU/GPU 2D/3D/Remotion/Manim/Rive).")
    ap.add_argument("--storyboard", help="Path to storyboard .yml or .json")
    ap.add_argument("--demo", choices=sb.VALID_MODES, help="Run a built-in CPU demo storyboard")
    ap.add_argument("--outdir", default="out/agentrig_video", help="Output directory")
    ap.add_argument("--diagnostic-only", action="store_true", help="Render diagnostic beat stills + contact_sheet.png only")
    ap.add_argument("--scale", type=float, default=0.5, help="Resolution scale factor (default 0.5 = 540x960 preview)")
    ap.add_argument("--workers", type=int, default=0, help="Parallel render workers (0 = auto up to 4 CPU cores)")
    ap.add_argument("--tts-engine", default="", help="Override TTS engine (auto|kokoro|edge_tts|piper|espeak|fallback)")
    ap.add_argument("--voice", default="", help="Override TTS voice (e.g. af_heart for Kokoro, en-US-AndrewNeural for edge-tts)")
    args = ap.parse_args(argv)

    if args.storyboard:
        spec = sb.load_storyboard(Path(args.storyboard))
    elif args.demo:
        spec = sb.demo_storyboard(args.demo)
    else:
        spec = sb.demo_storyboard("2d_explainer")

    if args.tts_engine:
        spec["tts_engine"] = args.tts_engine
    if args.voice:
        spec["voice"] = args.voice

    rep = run_video_pipeline(spec, Path(args.outdir), diagnostic_only=bool(args.diagnostic_only), scale=args.scale, workers=int(args.workers))
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("status") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
