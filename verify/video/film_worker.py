#!/usr/bin/env python3
"""Child process that executes a model-written film script. Started only by `custom_film.py`,
inside the OS sandbox of `verify/sandbox_exec.py` (no network, no API keys, writes confined).

Usage: film_worker.py <workdir>. Reads `film.py` and `job.json` there; writes `frame_<i>.rgb`
for every requested frame, and `audio.pcm` when audio was requested and the script provides it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import custom_film  # noqa: E402


def main(argv: list[str]) -> int:
    wd = Path(argv[0])
    job = json.loads((wd / "job.json").read_text(encoding="utf-8"))
    ns, errs = custom_film._load_sandboxed_module((wd / "film.py").read_text(encoding="utf-8"))
    if ns is None:
        print("; ".join(errs), file=sys.stderr)
        return 3
    meta, duration = ns.get("DEFAULT_META"), float(job["duration"])
    for i, (ts, w, h) in enumerate(job["frames"]):
        (wd / f"frame_{i}.rgb").write_bytes(ns["render_frame"](ts, duration, w, h, meta))
    if job.get("audio_sr") and callable(ns.get("synthesize_stereo_audio")):
        (wd / "audio.pcm").write_bytes(ns["synthesize_stereo_audio"](duration, job["audio_sr"], meta))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
