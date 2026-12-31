#!/usr/bin/env python3
"""Measure the agentrig-kit figures quoted in the README and write them, with the machine and
commit they were measured on, to bench/results/kit_perf.json. Stdlib only.

  cargo build --release --manifest-path kit/Cargo.toml
  python3 bench/run_kit_perf.py --kit kit/target/release/agentrig-kit [--runs 30]

Measured: binary size; wall time of `critic` on a committed GLB (process start to exit, N runs:
min / median / p95 / max); wall time of `sculpt` on a committed blueprint; size of the
`schema --compact` prompt in characters, words and an estimated token count (characters / 4,
an estimate, not a tokenizer run). A README number should cite this file, not a hand timing.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _time(cmd: list[str], runs: int) -> dict:
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        samples.append((time.perf_counter() - t0) * 1000.0)
        if proc.returncode not in (0, 1):          # critic exits 1 when it reports findings
            raise SystemExit(f"command failed rc={proc.returncode}: {' '.join(cmd)}\n{proc.stderr[:400]}")
    samples.sort()
    p95 = samples[min(len(samples) - 1, int(round(0.95 * (len(samples) - 1))))]
    return {"runs": runs, "min_ms": round(samples[0], 2), "median_ms": round(statistics.median(samples), 2),
            "p95_ms": round(p95, 2), "max_ms": round(samples[-1], 2)}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", default=str(ROOT / "kit" / "target" / "release" / "agentrig-kit"))
    ap.add_argument("--glb", default=str(ROOT / "docs" / "assets" / "models" / "oak_tree_v1.glb"))
    ap.add_argument("--blueprint", default=str(ROOT / "recipes" / "oak_tree" / "v1" / "blueprint.yml"))
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "kit_perf.json"))
    a = ap.parse_args(argv)
    kit, glb, bp = Path(a.kit), Path(a.glb), Path(a.blueprint)
    for need in (kit, glb, bp):
        if not need.is_file():
            raise SystemExit(f"missing {need}")
    if a.runs < 5:
        raise SystemExit("--runs must be at least 5")

    schema = subprocess.run([str(kit), "schema", "--compact"], capture_output=True, text=True, timeout=60).stdout
    size = kit.stat().st_size
    with tempfile.TemporaryDirectory() as td:
        sculpt = _time([str(kit), "sculpt", "--in", str(bp), "--out", str(Path(td) / "m.glb"), "--json"], max(5, a.runs // 3))
    result = {
        "measured_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _git("rev-parse", "HEAD"),
        "dirty_tree": bool(_git("status", "--porcelain")),
        "machine": {"system": platform.system(), "release": platform.release(), "arch": platform.machine(),
                    "processor": platform.processor(), "python": platform.python_version()},
        "kit_version": subprocess.run([str(kit), "--version"], capture_output=True, text=True, timeout=60).stdout.strip(),
        "binary": {"bytes": size, "mb_decimal": round(size / 1e6, 3), "mib": round(size / 1048576, 3)},
        "critic": dict(_time([str(kit), "critic", "--in", str(glb), "--json"], a.runs),
                       input=str(glb.relative_to(ROOT)), input_bytes=glb.stat().st_size,
                       note="wall time of the whole process, start to exit"),
        "sculpt": dict(sculpt, input=str(bp.relative_to(ROOT))),
        "schema_compact": {"chars": len(schema), "words": len(schema.split()),
                           "tokens_estimate_chars_div_4": round(len(schema) / 4),
                           "note": "estimate; no tokenizer was run"},
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
