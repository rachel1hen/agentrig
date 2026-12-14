#!/usr/bin/env python3
"""Single CLI entrypoint for the `agentrig-video` sub-skill (100% CPU-friendly).

Workflow:
  1. Load & validate storyboard (`--storyboard <path>` or `--demo 2d_explainer|2d_tutorial|3d_storyboard`).
  2. Export `.srt` subtitles and synthesize synchronized PCM WAV audio (`audio_synth.py`).
  3. Render diagnostic beat stills + `contact_sheet.png` first (never encoding full video blind).
  4. Unless `--diagnostic-only`, render full frames and mux H.264/AAC MP4 via `ffmpeg` (when installed).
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
import director_3d  # noqa: E402
import render_2d  # noqa: E402
import storyboard as sb  # noqa: E402


def run_video_pipeline(
    spec: dict[str, Any],
    outdir: Path,
    *,
    diagnostic_only: bool = True,
    repo_root: Path = ROOT,
    scale: float = 0.5,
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

    # Audio synthesis (beat-accurate harmonic WAV for 2d_tutorial, warm UI cue track otherwise)
    wav_path = out / "audio.wav"
    if norm["mode"] == "2d_tutorial":
        audio_rep = audio_synth.synthesize_note_timeline(norm["notes"], norm["duration_s"], wav_path)
    else:
        audio_rep = audio_synth.synthesize_ui_track(norm.get("shots") or [], norm["duration_s"], wav_path)

    # Render diagnostic contact sheet (+ optional full frames)
    if norm["mode"] == "3d_storyboard":
        render_rep = director_3d.render_3d_storyboard(
            norm, out, repo_root=repo_root, diagnostic_only=diagnostic_only,
        )
        status = render_rep.get("status", "PASS")
    else:
        render_rep = render_2d.render_2d_storyboard(
            norm, out, diagnostic_only=diagnostic_only, scale=scale,
        )
        status = "PASS" if render_rep.get("contact_sheet") else "FAIL"

    # Optional MP4 mux via ffmpeg when full frames were rendered
    mp4_rep: dict[str, Any] = {"status": "SKIPPED", "reason": "diagnostic_only=True"}
    if not diagnostic_only and norm["mode"] != "3d_storyboard":
        mp4_rep = render_2d.mux_mp4_ffmpeg(
            out / "frames", wav_path, out / "output.mp4", fps=int(norm["fps"]),
        )

    report = {
        "status": status,
        "mode": norm["mode"],
        "aspect": norm["aspect"],
        "fps": norm["fps"],
        "duration_s": norm["duration_s"],
        "srt_path": str(srt_path),
        "audio": audio_rep,
        "render": render_rep,
        "mp4": mp4_rep,
    }
    (out / "video_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AgentRig Video sub-skill runner (CPU-first 2D/3D reels).")
    ap.add_argument("--storyboard", help="Path to storyboard .yml or .json")
    ap.add_argument("--demo", choices=sb.VALID_MODES, help="Run a built-in CPU demo storyboard")
    ap.add_argument("--outdir", default="out/agentrig_video", help="Output directory")
    ap.add_argument("--diagnostic-only", action="store_true", help="Render diagnostic beat stills + contact_sheet.png only")
    ap.add_argument("--scale", type=float, default=0.5, help="Resolution scale factor (default 0.5 = 540x960 preview)")
    args = ap.parse_args(argv)

    if args.storyboard:
        spec = sb.load_storyboard(Path(args.storyboard))
    elif args.demo:
        spec = sb.demo_storyboard(args.demo)
    else:
        spec = sb.demo_storyboard("2d_explainer")

    rep = run_video_pipeline(spec, Path(args.outdir), diagnostic_only=bool(args.diagnostic_only), scale=args.scale)
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("status") == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
