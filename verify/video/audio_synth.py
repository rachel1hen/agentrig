#!/usr/bin/env python3
"""Pure-Python CPU audio synthesizer (piano/bell harmonics + UI cues + optional local TTS) for `agentrig-video`."""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any


def _write_mono_wav(samples: list[float], out_wav: Path, sample_rate: int = 22050) -> dict[str, Any]:
    dest = Path(out_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    peak = max((abs(s) for s in samples), default=0.0)
    gain = (0.88 / peak) if peak > 0.88 else 1.0
    pcm = bytearray()
    for s in samples:
        v = max(-1.0, min(1.0, s * gain))
        pcm += struct.pack("<h", int(round(v * 32767.0)))
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))
    return {
        "wav_path": str(dest),
        "sample_rate": sample_rate,
        "frames": len(samples),
        "duration_s": round(len(samples) / float(sample_rate), 3),
        "peak": round(peak, 4),
    }


def synthesize_note_timeline(
    notes: list[dict[str, Any]],
    duration_s: float,
    out_wav: Path,
    *,
    sample_rate: int = 22050,
) -> dict[str, Any]:
    """Synthesize warm acoustic-piano/bell harmonic audio aligned exactly to `notes[]`."""
    total_frames = max(1, int(round(float(duration_s) * sample_rate)))
    buf = [0.0] * total_frames

    for note in notes:
        t0 = float(note.get("t", 0.0))
        dur = max(0.08, float(note.get("dur", 0.35)))
        freq = float(note.get("freq_hz") or 523.25)
        vel = float(note.get("velocity", 0.65))
        start_i = max(0, int(round(t0 * sample_rate)))
        # Allow a gentle natural release tail past nominal note duration
        tail_dur = dur + 0.22
        end_i = min(total_frames, start_i + int(round(tail_dur * sample_rate)))
        attack_s = 0.012
        for i in range(start_i, end_i):
            lt = (i - start_i) / float(sample_rate)
            env = (lt / attack_s) if lt < attack_s else math.exp(-4.2 * (lt - attack_s) / max(0.15, dur))
            # Piano-like harmonic series (fundamental + warm 2nd/3rd + subtle 4th bell shimmer)
            val = (
                1.00 * math.sin(2.0 * math.pi * freq * lt)
                + 0.38 * math.sin(2.0 * math.pi * (2.0 * freq) * lt)
                + 0.16 * math.sin(2.0 * math.pi * (3.0 * freq) * lt)
                + 0.06 * math.sin(2.0 * math.pi * (4.0 * freq) * lt)
            )
            buf[i] += vel * 0.42 * env * val

    return _write_mono_wav(buf, out_wav, sample_rate=sample_rate)


def synthesize_ui_track(
    shots: list[dict[str, Any]],
    duration_s: float,
    out_wav: Path,
    *,
    sample_rate: int = 22050,
) -> dict[str, Any]:
    """Synthesize subtle warm transition chimes at shot cuts for explainer/storyboard reels."""
    cues: list[dict[str, Any]] = []
    base_freqs = (523.25, 659.25, 783.99, 659.25)
    for idx, sh in enumerate(shots or [{"start": 0.1}]):
        cues.append({
            "t": max(0.05, float(sh.get("start", 0.0)) + 0.05),
            "dur": 0.22,
            "freq_hz": base_freqs[idx % len(base_freqs)],
            "velocity": 0.35,
        })
    return synthesize_note_timeline(cues, duration_s, out_wav, sample_rate=sample_rate)


def try_local_tts(text: str, out_wav: Path) -> dict[str, Any]:
    """Optional local offline TTS via `espeak-ng` or `espeak` (skips cleanly if unavailable)."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return {"status": "SKIPPED", "reason": "empty text"}
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return {"status": "SKIPPED", "reason": "no local TTS binary (espeak-ng/espeak) installed"}
    dest = Path(out_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([exe, "-w", str(dest), clean], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or not dest.is_file():
        return {"status": "SKIPPED", "reason": f"tts exited {proc.returncode}"}
    return {"status": "OK", "wav_path": str(dest), "engine": Path(exe).name}
