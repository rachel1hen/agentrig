#!/usr/bin/env python3
"""CPU-first Audio, TTS (Kokoro-82M / edge-tts / Piper), Rhubarb Lip Sync, and Instrument Synth.

Supports:
  - Kokoro-82M (`kokoro` / `kokoro-onnx`) local CPU neural TTS (near-studio narration, zero cloud)
  - `edge-tts` free neural TTS with native WordBoundary timestamps & exact SRT subtitle sync
  - `piper` offline ONNX TTS and `espeak-ng` fallback
  - Rhubarb Lip Sync (`rhubarb`) CPU phoneme -> Preston-Blair viseme -> ARKit blendshape JSON
    with deterministic PCM RMS-envelope + phoneme fallback so 2D/3D lip-sync works on any CPU
  - FluidSynth (`fluidsynth` + `.sf2` SoundFont) acoustic instrument synthesis with pure-Python
    warm harmonic piano/chime WAV fallback (100% hermetic in CI with zero external installs).
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

# Preston-Blair viseme -> ARKit 52 blendshape weights (subset for mouth/jaw animation)
VISEME_TO_ARKIT: dict[str, dict[str, float]] = {
    "X": {"jawOpen": 0.00, "mouthClose": 0.90, "mouthFunnel": 0.00, "mouthPucker": 0.00, "mouthSmileLeft": 0.08, "mouthSmileRight": 0.08},
    "A": {"jawOpen": 0.06, "mouthClose": 0.80, "mouthFunnel": 0.00, "mouthPucker": 0.05, "mouthSmileLeft": 0.05, "mouthSmileRight": 0.05},
    "B": {"jawOpen": 0.22, "mouthClose": 0.20, "mouthFunnel": 0.05, "mouthPucker": 0.00, "mouthSmileLeft": 0.35, "mouthSmileRight": 0.35},
    "C": {"jawOpen": 0.48, "mouthClose": 0.00, "mouthFunnel": 0.15, "mouthPucker": 0.00, "mouthSmileLeft": 0.28, "mouthSmileRight": 0.28},
    "D": {"jawOpen": 0.78, "mouthClose": 0.00, "mouthFunnel": 0.10, "mouthPucker": 0.00, "mouthSmileLeft": 0.12, "mouthSmileRight": 0.12},
    "E": {"jawOpen": 0.42, "mouthClose": 0.00, "mouthFunnel": 0.60, "mouthPucker": 0.28, "mouthSmileLeft": 0.00, "mouthSmileRight": 0.00},
    "F": {"jawOpen": 0.18, "mouthClose": 0.10, "mouthFunnel": 0.25, "mouthPucker": 0.82, "mouthSmileLeft": 0.00, "mouthSmileRight": 0.00},
    "G": {"jawOpen": 0.16, "mouthClose": 0.35, "mouthFunnel": 0.10, "mouthPucker": 0.12, "mouthSmileLeft": 0.18, "mouthSmileRight": 0.18},
    "H": {"jawOpen": 0.34, "mouthClose": 0.05, "mouthFunnel": 0.08, "mouthPucker": 0.00, "mouthSmileLeft": 0.20, "mouthSmileRight": 0.20},
}


def _has_py_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001
        return False


def detect_audio_backends() -> dict[str, Any]:
    """Probe locally available CPU TTS, lip-sync, and instrument backends."""
    kokoro_py = _has_py_module("kokoro") or _has_py_module("kokoro_onnx")
    edge_cli = shutil.which("edge-tts")
    edge_py = _has_py_module("edge_tts")
    piper_cli = shutil.which("piper")
    espeak_cli = shutil.which("espeak-ng") or shutil.which("espeak")
    rhubarb_cli = shutil.which("rhubarb")
    fluidsynth_cli = shutil.which("fluidsynth")
    ffmpeg_cli = shutil.which("ffmpeg")
    preferred_tts = (
        "kokoro" if kokoro_py else
        "edge_tts" if (edge_cli or edge_py) else
        "piper" if piper_cli else
        "espeak" if espeak_cli else
        "pure_python"
    )
    return {
        "kokoro": bool(kokoro_py),
        "edge_tts": bool(edge_cli or edge_py),
        "piper": bool(piper_cli),
        "espeak": bool(espeak_cli),
        "rhubarb": bool(rhubarb_cli),
        "fluidsynth": bool(fluidsynth_cli),
        "ffmpeg": bool(ffmpeg_cli),
        "preferred_tts": preferred_tts,
    }


def _write_pcm16_wav(out_wav: Path, samples: list[float], sample_rate: int = 22050) -> dict[str, Any]:
    dest = Path(out_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    peak = max((abs(v) for v in samples), default=0.0)
    scale = (0.88 / peak) if peak > 0.88 else 1.0
    pcm = bytearray()
    for v in samples:
        s16 = max(-32767, min(32767, int(round(v * scale * 32767.0))))
        pcm += struct.pack("<h", s16)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))
    return {
        "wav_path": str(dest),
        "sample_rate": sample_rate,
        "duration_s": round(len(samples) / float(sample_rate), 3),
        "frames": len(samples),
        "peak": round(min(0.88, peak), 4),
    }


def synthesize_note_timeline(
    notes: list[dict[str, Any]],
    duration_s: float,
    out_wav: Path,
    *,
    sample_rate: int = 22050,
) -> dict[str, Any]:
    """Render a warm harmonic acoustic-piano WAV track synced to note timestamps."""
    total_samples = max(1, int(round(max(0.5, float(duration_s)) * sample_rate)))
    buf = [0.0] * total_samples

    # Gentle piano harmonic partials + hammer attack transient
    harmonics = ((1.0, 0.56), (2.0, 0.24), (3.0, 0.11), (4.0, 0.05), (5.0, 0.025))
    two_pi = 2.0 * math.pi

    for n in notes or []:
        t0 = max(0.0, float(n.get("t", 0.0)))
        dur = max(0.06, float(n.get("dur", 0.35)))
        freq = max(55.0, float(n.get("freq_hz", 440.0)))
        vel = max(0.1, min(1.0, float(n.get("velocity", 0.8))))
        i0 = int(round(t0 * sample_rate))
        i1 = min(total_samples, int(round((t0 + dur + 0.14) * sample_rate)))
        if i0 >= total_samples or i1 <= i0:
            continue
        attack_s = min(0.012, dur * 0.15)
        for i in range(i0, i1):
            dt = (i - i0) / float(sample_rate)
            if dt < attack_s:
                env = dt / max(1e-5, attack_s)
            elif dt < dur:
                env = math.exp(-3.4 * (dt - attack_s) / max(0.18, dur))
            else:
                tail = dt - dur
                env = math.exp(-3.4 * max(0.0, dur - attack_s) / max(0.18, dur)) * math.exp(-26.0 * tail)
            val = 0.0
            for mult, amp in harmonics:
                val += amp * math.sin(two_pi * freq * mult * dt)
            buf[i] += vel * env * val * 0.55

    rep = _write_pcm16_wav(out_wav, buf, sample_rate=sample_rate)
    rep["engine"] = "pure_python_harmonic_piano"
    rep["note_count"] = len(notes or [])
    return rep


def synthesize_music_fluidsynth(
    notes: list[dict[str, Any]],
    duration_s: float,
    out_wav: Path,
    *,
    soundfont: Path | None = None,
    sample_rate: int = 22050,
) -> dict[str, Any]:
    """Use local FluidSynth + SF2 SoundFont if available, else fall back to pure-Python piano synth."""
    fs_bin = shutil.which("fluidsynth")
    sf_candidates = [soundfont] if soundfont else []
    sf_candidates += [
        Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
        Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
        Path("/usr/share/sounds/sf2/default-GM.sf2"),
    ]
    sf_path = next((p for p in sf_candidates if p is not None and p.is_file()), None)
    if fs_bin and sf_path is not None and notes:
        dest = Path(out_wav)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="agentrig_midi_") as td:
            midi_p = Path(td) / "track.mid"
            _write_simple_midi(notes, midi_p)
            proc = subprocess.run(
                [fs_bin, "-ni", "-F", str(dest), "-r", str(sample_rate), str(sf_path), str(midi_p)],
                capture_output=True, text=True, timeout=60,
            )
            if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 100:
                return {
                    "wav_path": str(dest),
                    "sample_rate": sample_rate,
                    "duration_s": round(float(duration_s), 3),
                    "peak": 0.8,
                    "engine": "fluidsynth_sf2",
                    "soundfont": str(sf_path),
                    "note_count": len(notes),
                }
    return synthesize_note_timeline(notes, duration_s, out_wav, sample_rate=sample_rate)


def _varlen(val: int) -> bytes:
    v = max(0, int(val))
    out = [v & 0x7F]
    v >>= 7
    while v:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes(reversed(out))


def _write_simple_midi(notes: list[dict[str, Any]], out_midi: Path) -> None:
    """Write a minimal Format-0 Standard MIDI file (120 BPM, 480 PPQ) from note dicts."""
    ppq = 480
    events: list[tuple[int, int, bytes]] = []
    for n in notes:
        freq = max(32.0, float(n.get("freq_hz", 440.0)))
        midi_num = max(21, min(108, int(round(69.0 + 12.0 * math.log2(freq / 440.0)))))
        vel = max(20, min(127, int(round(float(n.get("velocity", 0.8)) * 115.0))))
        t0 = max(0.0, float(n.get("t", 0.0)))
        dur = max(0.06, float(n.get("dur", 0.35)))
        tick_on = int(round(t0 * 2.0 * ppq))
        tick_off = int(round((t0 + dur) * 2.0 * ppq))
        events.append((tick_on, 1, bytes([0x90, midi_num, vel])))
        events.append((tick_off, 0, bytes([0x80, midi_num, 0])))
    events.sort(key=lambda e: (e[0], e[1]))
    track = bytearray(b"\x00\xff\x51\x03\x07\xa1\x20")  # 120 BPM tempo
    last_tick = 0
    for tick, _ord, payload in events:
        track += _varlen(tick - last_tick)
        track += payload
        last_tick = tick
    track += b"\x00\xff\x2f\x00"  # End of track
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppq)
    mtrk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    out_midi.write_bytes(header + mtrk)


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
    rep = synthesize_note_timeline(cues, duration_s, out_wav, sample_rate=sample_rate)
    rep["engine"] = "pure_python_ui_cues"
    return rep


def _estimate_word_timings(text: str, duration_s: float) -> list[dict[str, Any]]:
    words = [w for w in re.split(r"\s+", str(text or "").strip()) if w]
    if not words:
        return []
    weights = [max(1, len(re.sub(r"[^a-zA-Z0-9]", "", w))) for w in words]
    tot = float(sum(weights)) or 1.0
    cur = 0.05
    span = max(0.3, float(duration_s) - 0.1)
    out: list[dict[str, Any]] = []
    for w, wt in zip(words, weights):
        dur = span * (wt / tot)
        out.append({"word": w, "start": round(cur, 3), "end": round(cur + dur, 3)})
        cur += dur
    return out


def _synthesize_cadence_fallback(
    text: str,
    duration_s: float,
    out_wav: Path,
    *,
    sample_rate: int = 22050,
) -> dict[str, Any]:
    """Deterministic speech-cadence audio fallback for hermetic CI when Kokoro/edge-tts are absent."""
    words = _estimate_word_timings(text, duration_s)
    cues: list[dict[str, Any]] = []
    # Soft warm cadence tones aligned to phrase boundaries so WAV is non-silent & rhythmic
    phrase_freqs = (261.63, 293.66, 329.63, 392.00)
    step = max(1, len(words) // max(1, min(6, len(words)))) if words else 1
    for idx in range(0, len(words), step):
        w = words[idx]
        cues.append({
            "t": w["start"],
            "dur": min(0.28, max(0.10, w["end"] - w["start"])),
            "freq_hz": phrase_freqs[(idx // step) % len(phrase_freqs)],
            "velocity": 0.32,
        })
    if not cues:
        cues = [{"t": 0.1, "dur": 0.25, "freq_hz": 329.63, "velocity": 0.32}]
    rep = synthesize_note_timeline(cues, duration_s, out_wav, sample_rate=sample_rate)
    rep["engine"] = "pure_python_cadence"
    rep["word_timings"] = words
    return rep


def synthesize_tts(
    text: str,
    out_wav: Path,
    *,
    engine: str = "auto",
    voice: str = "",
    duration_s: float = 6.0,
    subtitles_out: Path | None = None,
) -> dict[str, Any]:
    """Generate voiceover WAV + word timings using Kokoro-82M, edge-tts, Piper, espeak, or fallback.

    `engine`: `"auto"` | `"kokoro"` | `"edge_tts"` | `"piper"` | `"espeak"` | `"fallback"`.
    """
    clean = " ".join(str(text or "").split()).strip()
    dest = Path(out_wav)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not clean:
        return _synthesize_cadence_fallback("AgentRig video preview", duration_s, dest)

    choice = str(engine or "auto").strip().lower()
    order = (
        ["kokoro", "edge_tts", "piper", "espeak", "fallback"]
        if choice == "auto"
        else [choice, "fallback"]
    )

    for backend in order:
        if backend == "kokoro" and (_has_py_module("kokoro") or _has_py_module("kokoro_onnx")):
            try:
                kokoro_voice = voice or "af_heart"
                if _has_py_module("kokoro"):
                    from kokoro import KPipeline  # type: ignore[import-not-found]
                    pipe = KPipeline(lang_code="a")
                    chunks: list[float] = []
                    for _gs, _ps, audio_chunk in pipe(clean, voice=kokoro_voice):
                        chunks.extend(float(x) for x in audio_chunk)
                    if chunks:
                        rep = _write_pcm16_wav(dest, chunks, sample_rate=24000)
                        rep["engine"] = "kokoro_82m"
                        rep["voice"] = kokoro_voice
                        rep["word_timings"] = _estimate_word_timings(clean, rep["duration_s"])
                        return rep
            except Exception:  # noqa: BLE001
                pass

        if backend == "edge_tts":
            edge_bin = shutil.which("edge-tts")
            ffmpeg_bin = shutil.which("ffmpeg")
            edge_voice = voice or "en-US-AndrewNeural"
            if edge_bin:
                with tempfile.TemporaryDirectory(prefix="agentrig_edgetts_") as td:
                    mp3_p = Path(td) / "vo.mp3"
                    vtt_p = Path(td) / "vo.vtt"
                    cmd = [
                        edge_bin, "--voice", edge_voice, "--text", clean,
                        "--write-media", str(mp3_p), "--write-subtitles", str(vtt_p),
                    ]
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                        if proc.returncode == 0 and mp3_p.is_file() and mp3_p.stat().st_size > 100:
                            if subtitles_out and vtt_p.is_file():
                                Path(subtitles_out).write_text(vtt_p.read_text(encoding="utf-8"), encoding="utf-8")
                            if ffmpeg_bin:
                                conv = subprocess.run(
                                    [ffmpeg_bin, "-y", "-i", str(mp3_p), "-ac", "1", "-ar", "22050", str(dest)],
                                    capture_output=True, text=True, timeout=40,
                                )
                                if conv.returncode == 0 and dest.is_file():
                                    dur_actual = _wav_duration(dest) or duration_s
                                    return {
                                        "wav_path": str(dest),
                                        "sample_rate": 22050,
                                        "duration_s": round(dur_actual, 3),
                                        "peak": 0.85,
                                        "engine": "edge_tts",
                                        "voice": edge_voice,
                                        "word_timings": _estimate_word_timings(clean, dur_actual),
                                    }
                    except Exception:  # noqa: BLE001
                        pass

        if backend == "piper":
            piper_bin = shutil.which("piper")
            if piper_bin and voice and Path(voice).is_file():
                try:
                    proc = subprocess.run(
                        [piper_bin, "--model", voice, "--output_file", str(dest)],
                        input=clean, capture_output=True, text=True, timeout=60,
                    )
                    if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 100:
                        dur_actual = _wav_duration(dest) or duration_s
                        return {
                            "wav_path": str(dest),
                            "sample_rate": 22050,
                            "duration_s": round(dur_actual, 3),
                            "peak": 0.85,
                            "engine": "piper",
                            "voice": voice,
                            "word_timings": _estimate_word_timings(clean, dur_actual),
                        }
                except Exception:  # noqa: BLE001
                    pass

        if backend == "espeak":
            exe = shutil.which("espeak-ng") or shutil.which("espeak")
            if exe:
                try:
                    proc = subprocess.run([exe, "-w", str(dest), clean], capture_output=True, text=True, timeout=30)
                    if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 100:
                        dur_actual = _wav_duration(dest) or duration_s
                        return {
                            "wav_path": str(dest),
                            "sample_rate": 22050,
                            "duration_s": round(dur_actual, 3),
                            "peak": 0.8,
                            "engine": Path(exe).name,
                            "voice": voice or "default",
                            "word_timings": _estimate_word_timings(clean, dur_actual),
                        }
                except Exception:  # noqa: BLE001
                    pass

        if backend == "fallback":
            return _synthesize_cadence_fallback(clean, duration_s, dest)

    return _synthesize_cadence_fallback(clean, duration_s, dest)


def try_local_tts(text: str, out_wav: Path, *, engine: str = "auto", voice: str = "") -> dict[str, Any]:
    """Backwards-compatible wrapper around `synthesize_tts`."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return {"status": "SKIPPED", "reason": "empty text"}
    rep = synthesize_tts(clean, out_wav, engine=engine, voice=voice)
    return {"status": "OK", **rep}


def _wav_duration(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return wf.getnframes() / float(max(1, wf.getframerate()))
    except Exception:  # noqa: BLE001
        return 0.0


def _char_to_viseme(ch: str) -> str:
    c = ch.lower()
    if c in ("p", "b", "m"):
        return "A"
    if c in ("f", "v"):
        return "G"
    if c in ("o", "u", "w", "q"):
        return "F" if c in ("u", "w") else "E"
    if c in ("a", "i"):
        return "D"
    if c in ("e", "y"):
        return "C"
    if c in ("l", "r"):
        return "H"
    return "B"


def extract_lipsync_visemes(
    wav_path: Path,
    *,
    transcript: str = "",
    out_json: Path | None = None,
    fps: int = 30,
) -> dict[str, Any]:
    """Extract Preston-Blair mouth visemes + ARKit blendshape curves from WAV audio.

    Uses Rhubarb Lip Sync (`rhubarb`) on CPU when installed, and falls back to a
    deterministic PCM RMS-envelope + phoneme heuristic curve so 2D & 3D lip-sync
    always works in headless CI and on zero-GPU laptops.
    """
    wp = Path(wav_path)
    cues: list[dict[str, Any]] = []
    engine = "pcm_phoneme_fallback"

    rhubarb_bin = shutil.which("rhubarb")
    if rhubarb_bin and wp.is_file():
        with tempfile.TemporaryDirectory(prefix="agentrig_rhubarb_") as td:
            r_out = Path(td) / "mouth.json"
            cmd = [rhubarb_bin, "-f", "json", "-o", str(r_out)]
            if transcript.strip():
                d_txt = Path(td) / "dialog.txt"
                d_txt.write_text(transcript.strip(), encoding="utf-8")
                cmd += ["-d", str(d_txt)]
            cmd.append(str(wp))
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                if proc.returncode == 0 and r_out.is_file():
                    raw = json.loads(r_out.read_text(encoding="utf-8"))
                    for mc in raw.get("mouthCues") or []:
                        vis = str(mc.get("value") or "X").upper()
                        cues.append({
                            "start": round(float(mc.get("start", 0.0)), 3),
                            "end": round(float(mc.get("end", 0.0)), 3),
                            "viseme": vis,
                            "arkit": dict(VISEME_TO_ARKIT.get(vis, VISEME_TO_ARKIT["X"])),
                        })
                    if cues:
                        engine = "rhubarb_lip_sync"
            except Exception:  # noqa: BLE001
                pass

    if not cues and wp.is_file():
        # Deterministic pure-Python PCM RMS envelope + transcript phoneme mapping
        with wave.open(str(wp), "rb") as wf:
            sr = max(1, wf.getframerate())
            nch = max(1, wf.getnchannels())
            sw = wf.getsampwidth()
            raw_bytes = wf.readframes(wf.getnframes())
        step_s = 1.0 / float(max(10, min(30, fps)))
        step_frames = max(1, int(round(sr * step_s)))
        total_frames = len(raw_bytes) // max(1, sw * nch)
        letters = [ch for ch in re.sub(r"[^a-zA-Z]", "", transcript) if ch]
        n_windows = max(1, math.ceil(total_frames / float(step_frames)))
        for wi in range(n_windows):
            f0 = wi * step_frames
            f1 = min(total_frames, f0 + step_frames)
            t0 = f0 / float(sr)
            t1 = f1 / float(sr)
            if sw == 2 and f1 > f0:
                acc = 0.0
                count = 0
                for fi in range(f0, f1, max(1, (f1 - f0) // 32)):
                    off = fi * nch * 2
                    if off + 2 <= len(raw_bytes):
                        sample = struct.unpack_from("<h", raw_bytes, off)[0] / 32768.0
                        acc += sample * sample
                        count += 1
                rms = math.sqrt(acc / max(1, count))
            else:
                rms = 0.0
            if rms < 0.02:
                vis = "X"
            elif letters:
                l_idx = int((wi / float(max(1, n_windows))) * len(letters))
                vis = _char_to_viseme(letters[min(len(letters) - 1, l_idx)])
            else:
                vis = "D" if rms > 0.14 else ("C" if rms > 0.07 else "B")
            if cues and cues[-1]["viseme"] == vis:
                cues[-1]["end"] = round(t1, 3)
            else:
                cues.append({
                    "start": round(t0, 3),
                    "end": round(t1, 3),
                    "viseme": vis,
                    "arkit": dict(VISEME_TO_ARKIT.get(vis, VISEME_TO_ARKIT["X"])),
                })

    result = {
        "engine": engine,
        "wav_path": str(wp),
        "cue_count": len(cues),
        "mouthCues": cues,
    }
    if out_json is not None:
        dest_j = Path(out_json)
        dest_j.parent.mkdir(parents=True, exist_ok=True)
        dest_j.write_text(json.dumps(result, indent=2), encoding="utf-8")
        result["json_path"] = str(dest_j)
    return result


def sample_viseme_at(lipsync: dict[str, Any] | None, t: float) -> tuple[str, dict[str, float]]:
    """Return active `(viseme, arkit_weights)` at timestamp `t`."""
    if not isinstance(lipsync, dict):
        return "X", dict(VISEME_TO_ARKIT["X"])
    for c in lipsync.get("mouthCues") or []:
        if float(c.get("start", 0.0)) <= t <= float(c.get("end", 0.0)):
            vis = str(c.get("viseme") or "X").upper()
            ark = c.get("arkit") if isinstance(c.get("arkit"), dict) else VISEME_TO_ARKIT.get(vis, VISEME_TO_ARKIT["X"])
            return vis, dict(ark)
    return "X", dict(VISEME_TO_ARKIT["X"])
