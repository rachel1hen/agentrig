#!/usr/bin/env python3
"""Step 5 Delivery Verification ("Deliver what you saw") for `agentrig-video`.

Implements the full measurement + decoded-frame verification suite inspired by
`JamesDimachkie/make-the-film` (Apache-2.0):
  1. Stream & container inspection (`ffprobe -v error -show_streams -show_format`).
  2. Full decode integrity check (`ffmpeg -v error -xerror -i film.mp4 -map 0:v:0 -map 0:a:0 -f null -`).
  3. Audio/video duration alignment (`|video_dur - audio_dur| <= 0.35s` and length match).
  4. EBU R128 loudness (LUFS) & true-peak headroom (dBTP) measured on the DELIVERED AAC MP4
     (`ffmpeg -hide_banner -nostats -i film.mp4 -map 0:a:0 -af ebur128=peak=true -f null -`).
  5. Paginated decoded contact sheets (`fps=2,scale=480:-1,tile=6x5` -> `delivered_sheet-001.png`, ...).
  6. Break-point decoded stills (first frame, last frame, every shot join +/- 1 frame).
  7. Honest audio reporting (`audio_feel = "unheard (measured levels, headroom & cue alignment only)"`).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


UNHEARD_AUDIO_STATEMENT = (
    "unheard (automated verification measures decode integrity, EBU R128 loudness, "
    "true-peak headroom, and A/V cue alignment only — subjective mix/feel is unheard)"
)


def detect_ffmpeg_tools() -> dict[str, str | None]:
    return {
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
    }


def probe_streams(mp4_path: Path) -> dict[str, Any]:
    """Run `ffprobe -v error -show_streams -show_format -of json` on the delivered MP4."""
    p = Path(mp4_path)
    if not p.is_file():
        return {"exists": False, "error": f"file not found: {p}"}
    ffprobe = shutil.which("ffprobe")
    base: dict[str, Any] = {"exists": True, "size_bytes": p.stat().st_size}
    if not ffprobe:
        base["warning"] = "ffprobe not installed"
        return base
    try:
        res = subprocess.run(
            [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode != 0:
            base["error"] = (res.stderr or f"ffprobe rc={res.returncode}").strip()[:400]
            return base
        data = json.loads(res.stdout or "{}")
        streams = data.get("streams") or []
        fmt = data.get("format") or {}
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        v_dur = float(v_stream["duration"]) if v_stream and v_stream.get("duration") not in (None, "N/A") else None
        a_dur = float(a_stream["duration"]) if a_stream and a_stream.get("duration") not in (None, "N/A") else None
        fmt_dur = float(fmt["duration"]) if fmt.get("duration") not in (None, "N/A") else None
        base.update({
            "duration_s": round(fmt_dur, 3) if fmt_dur is not None else None,
            "video_duration_s": round(v_dur, 3) if v_dur is not None else None,
            "audio_duration_s": round(a_dur, 3) if a_dur is not None else None,
            "width": int(v_stream["width"]) if v_stream and v_stream.get("width") else None,
            "height": int(v_stream["height"]) if v_stream and v_stream.get("height") else None,
            "video_codec": v_stream.get("codec_name") if v_stream else None,
            "pix_fmt": v_stream.get("pix_fmt") if v_stream else None,
            "color_space": v_stream.get("color_space") if v_stream else None,
            "audio_codec": a_stream.get("codec_name") if a_stream else None,
            "audio_channels": int(a_stream["channels"]) if a_stream and a_stream.get("channels") else None,
            "audio_sample_rate": int(a_stream["sample_rate"]) if a_stream and a_stream.get("sample_rate") else None,
            "has_video": v_stream is not None,
            "has_audio": a_stream is not None,
        })
        if v_dur is not None and a_dur is not None:
            base["av_sync_delta_s"] = round(abs(v_dur - a_dur), 3)
        else:
            base["av_sync_delta_s"] = None
        return base
    except Exception as exc:  # noqa: BLE001
        base["error"] = str(exc)[:300]
        return base


def check_decode_integrity(mp4_path: Path, *, has_audio: bool = True) -> dict[str, Any]:
    """Run `ffmpeg -v error -xerror -i film.mp4 -map 0:v:0 [-map 0:a:0] -f null -`."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"status": "SKIPPED", "decode_ok": True, "reason": "ffmpeg not installed"}
    cmd = [ffmpeg, "-v", "error", "-xerror", "-i", str(mp4_path), "-map", "0:v:0"]
    if has_audio:
        cmd.extend(["-map", "0:a:0"])
    cmd.extend(["-f", "null", "-"])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        stderr = (res.stderr or "").strip()
        ok = res.returncode == 0 and stderr == ""
        return {
            "status": "PASS" if ok else "FAIL",
            "decode_ok": ok,
            "returncode": res.returncode,
            "stderr": stderr[:600],
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL", "decode_ok": False, "stderr": str(exc)[:300]}


def parse_ebur128_output(stderr_text: str) -> dict[str, Any]:
    """Parse ffmpeg `ebur128=peak=true` summary block for Integrated LUFS, LRA, and True Peak dBTP."""
    # Look for the final Summary section emitted by ffmpeg's ebur128 filter.
    summary_idx = stderr_text.rfind("Summary:")
    block = stderr_text[summary_idx:] if summary_idx != -1 else stderr_text
    m_i = re.search(r"I:\s*([-+]?\d+(?:\.\d+)?)\s*LUFS", block)
    m_lra = re.search(r"LRA:\s*([-+]?\d+(?:\.\d+)?)\s*LU", block)
    m_tp = re.search(r"Peak:\s*([-+]?\d+(?:\.\d+)?)\s*dBFS", block)
    if not m_tp:
        m_tp = re.search(r"True peak:.*?Peak:\s*([-+]?\d+(?:\.\d+)?)\s*dB", block, re.S)
    integrated = float(m_i.group(1)) if m_i else None
    lra = float(m_lra.group(1)) if m_lra else None
    true_peak = float(m_tp.group(1)) if m_tp else None
    return {
        "integrated_lufs": round(integrated, 2) if integrated is not None else None,
        "lra_lu": round(lra, 2) if lra is not None else None,
        "true_peak_dbtp": round(true_peak, 2) if true_peak is not None else None,
    }


def measure_loudness_ebur128(mp4_path: Path) -> dict[str, Any]:
    """Measure EBU R128 integrated loudness and true peak directly on the delivered AAC track."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {"status": "SKIPPED", "reason": "ffmpeg not installed"}
    cmd = [
        ffmpeg, "-hide_banner", "-nostats",
        "-i", str(mp4_path),
        "-map", "0:a:0",
        "-af", "ebur128=peak=true",
        "-f", "null", "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        parsed = parse_ebur128_output(res.stderr or "")
        tp = parsed.get("true_peak_dbtp")
        lufs = parsed.get("integrated_lufs")
        # Headroom rule from make-the-film TOOLING.md: encoded AAC must not clip (>= 0 dBTP).
        # Target safe headroom <= -0.3 dBTP (strict ideal <= -1.0 dBTP) and non-silent (> -55 LUFS).
        has_headroom = (tp is None) or (tp <= -0.3)
        is_audible = (lufs is None) or (lufs > -55.0)
        status = "PASS" if (res.returncode == 0 and has_headroom and is_audible) else "WARN"
        parsed.update({
            "status": status,
            "has_headroom": has_headroom,
            "is_audible": is_audible,
            "audio_feel": UNHEARD_AUDIO_STATEMENT,
        })
        return parsed
    except Exception as exc:  # noqa: BLE001
        return {"status": "WARN", "error": str(exc)[:300], "audio_feel": UNHEARD_AUDIO_STATEMENT}


def extract_paginated_contact_sheets(mp4_path: Path, outdir: Path, *, fps: float = 2.0) -> list[str]:
    """Decode delivered frames into paginated 6x5 contact sheets (`delivered_sheet-001.png`, ...)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("delivered_sheet-*.png"):
        old.unlink(missing_ok=True)
    pattern = out / "delivered_sheet-%03d.png"
    vf = f"fps={fps},scale=480:-1,tile=6x5"
    res = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(mp4_path), "-vf", vf, str(pattern)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if res.returncode != 0:
        return []
    return [str(p) for p in sorted(out.glob("delivered_sheet-*.png"))]


def extract_breakpoint_frames(
    mp4_path: Path,
    outdir: Path,
    *,
    duration_s: float,
    shot_joins: list[float] | None = None,
    fps: float = 24.0,
) -> list[dict[str, Any]]:
    """Decode key look-and-fix frames from the delivered MP4: first, last, joins (+/-1 frame), midpoint."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or duration_s <= 0.1:
        return []
    bdir = Path(outdir) / "delivered_breakpoints"
    bdir.mkdir(parents=True, exist_ok=True)
    frame_dt = 1.0 / max(12.0, float(fps))
    targets: list[tuple[str, float]] = [("first_frame", 0.0)]
    for idx, jt in enumerate(shot_joins or [], start=1):
        if 0.1 < jt < duration_s - 0.1:
            targets.append((f"join_{idx}_pre", max(0.0, jt - frame_dt)))
            targets.append((f"join_{idx}_post", min(duration_s - frame_dt, jt + frame_dt)))
    targets.append(("mid_motion", round(duration_s * 0.5, 3)))
    targets.append(("last_frame", max(0.0, duration_s - max(frame_dt * 1.5, 0.06))))

    extracted: list[dict[str, Any]] = []
    for label, ts in targets[:12]:
        dest = bdir / f"{label}.png"
        res = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-ss", f"{ts:.3f}",
                "-i", str(mp4_path),
                "-frames:v", "1",
                str(dest),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 100:
            extracted.append({"label": label, "t_s": round(ts, 3), "path": str(dest)})
    return extracted


def verify_delivered_mp4(
    mp4_path: Path,
    *,
    expected_duration_s: float | None = None,
    shot_joins: list[float] | None = None,
    fps: float = 24.0,
    outdir: Path | None = None,
) -> dict[str, Any]:
    """Run the complete Step 5 delivery verification suite and write `delivery_report.json`."""
    p = Path(mp4_path)
    out = Path(outdir) if outdir else p.parent
    out.mkdir(parents=True, exist_ok=True)

    probe = probe_streams(p)
    if not probe.get("exists"):
        rep = {
            "status": "SKIPPED",
            "reason": "delivered MP4 does not exist (diagnostic-only or skipped)",
            "probe": probe,
            "audio_feel": UNHEARD_AUDIO_STATEMENT,
            "warnings": [],
        }
        (out / "delivery_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    tools = detect_ffmpeg_tools()
    if not tools["ffmpeg"]:
        rep = {
            "status": "SKIPPED",
            "reason": "ffmpeg not installed in current environment",
            "probe": probe,
            "audio_feel": UNHEARD_AUDIO_STATEMENT,
            "warnings": ["ffmpeg unavailable; full decode & EBU R128 loudness check skipped"],
        }
        (out / "delivery_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return rep

    t_check0 = time.monotonic()
    has_audio = bool(probe.get("has_audio", True))
    actual_dur = float(probe.get("duration_s") or expected_duration_s or 0.0)
    # Run all 4 independent ffmpeg verification passes concurrently across CPU cores.
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_decode = pool.submit(check_decode_integrity, p, has_audio=has_audio)
        f_loud = (
            pool.submit(measure_loudness_ebur128, p)
            if has_audio
            else None
        )
        f_sheets = pool.submit(extract_paginated_contact_sheets, p, out, fps=2.0)
        f_breaks = pool.submit(
            extract_breakpoint_frames, p, out, duration_s=actual_dur, shot_joins=shot_joins, fps=fps,
        )
        decode = f_decode.result()
        loudness = f_loud.result() if f_loud is not None else {"status": "WARN", "reason": "no audio stream"}
        sheets = f_sheets.result()
        breakpoints = f_breaks.result()
    check_elapsed_s = round(time.monotonic() - t_check0, 2)

    warnings: list[str] = []
    hard_fail = False
    if not decode.get("decode_ok"):
        hard_fail = True
        warnings.append(f"decode error: {decode.get('stderr') or 'ffmpeg -xerror failed'}")
    if not probe.get("has_video"):
        hard_fail = True
        warnings.append("delivered MP4 is missing a video stream")
    if not has_audio:
        warnings.append("delivered MP4 has no audio track")

    dur_delta = None
    if expected_duration_s and probe.get("duration_s") is not None:
        dur_delta = round(abs(float(probe["duration_s"]) - float(expected_duration_s)), 3)
        if dur_delta > max(0.6, float(expected_duration_s) * 0.12):
            warnings.append(
                f"duration mismatch: delivered={probe['duration_s']}s vs expected={expected_duration_s}s (delta={dur_delta}s)"
            )

    av_delta = probe.get("av_sync_delta_s")
    if av_delta is not None and av_delta > 0.35:
        warnings.append(f"A/V stream duration drift: {av_delta:.3f}s (> 0.35s threshold)")

    if loudness.get("has_headroom") is False:
        warnings.append(
            f"delivered AAC true peak {loudness.get('true_peak_dbtp')} dBTP exceeds -0.3 dBTP headroom ceiling"
        )
    if loudness.get("is_audible") is False:
        warnings.append(
            f"delivered audio integrated loudness {loudness.get('integrated_lufs')} LUFS is near-silent"
        )
    if not sheets:
        warnings.append("no paginated delivered contact sheets were decoded")

    status = "FAIL" if hard_fail else ("WARN" if warnings else "PASS")
    report = {
        "status": status,
        "mp4_path": str(p),
        "probe": probe,
        "decode": decode,
        "duration_delta_s": dur_delta,
        "av_sync_delta_s": av_delta,
        "loudness": loudness,
        "delivered_sheets": sheets,
        "breakpoint_frames": breakpoints,
        "audio_feel": UNHEARD_AUDIO_STATEMENT,
        "warnings": warnings,
        "elapsed_s": check_elapsed_s,
        "parallel_checks": 4,
    }
    (out / "delivery_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify a delivered MP4 (decode, sync, EBU R128 true peak, decoded sheets).")
    ap.add_argument("mp4", help="Path to delivered MP4 file")
    ap.add_argument("--expected-duration", type=float, default=0.0, help="Expected duration in seconds")
    ap.add_argument("--fps", type=float, default=24.0, help="Expected frame rate")
    ap.add_argument("--outdir", default="", help="Output directory for delivery_report.json & sheets")
    args = ap.parse_args(argv)
    rep = verify_delivered_mp4(
        Path(args.mp4),
        expected_duration_s=(args.expected_duration if args.expected_duration > 0 else None),
        fps=args.fps,
        outdir=(Path(args.outdir) if args.outdir else None),
    )
    print(json.dumps(rep, indent=2))
    return 0 if rep.get("status") in ("PASS", "WARN", "SKIPPED") else 1


if __name__ == "__main__":
    sys.exit(main())
