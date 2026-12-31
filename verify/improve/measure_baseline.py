#!/usr/bin/env python3
"""Measure what a run costs on this machine, and replay past improve-loop reports.

gate    Export each recipe several times. Reports time, CPU, peak memory, and whether the outputs
        and renders are byte-identical (stored judge answers can only be reused when they are).
replay  Read report.json files from earlier runs and show what the stop rules would have done.
        It calls no model.

    python3 verify/improve/measure_baseline.py gate --recipe oak_tree/v1 --recipe wizard/v1
    python3 verify/improve/measure_baseline.py replay improve-out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_improve as ri  # noqa: E402


def _run_measured(cmd: list[str], log: Path) -> dict:
    """Run a command; return its exit code, time, CPU and the peak memory of its largest process."""
    t0 = time.monotonic()
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(ri.ROOT), stdout=fh, stderr=subprocess.STDOUT)
        _, status, use = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    unit = 1024 * 1024 if sys.platform == "darwin" else 1024
    return {"exit": proc.returncode, "wall_s": round(time.monotonic() - t0, 1),
            "cpu_s": round(use.ru_utime + use.ru_stime, 1), "peak_mb": round(use.ru_maxrss / unit)}


def _hashes(files: list[Path], root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def _pixel_difference(a: Path, b: Path) -> dict | None:
    """Largest and mean channel difference (0-255) between two PNGs, or None if not comparable."""
    x, y = ri._read_png_rgb(a), ri._read_png_rgb(b)
    if x is None or y is None or x.shape != y.shape:
        return None
    d = abs(x.astype("float32") - y.astype("float32"))
    return {"max": round(float(d.max()), 2), "mean": round(float(d.mean()), 4)}


def measure_gate(recipe_id: str, repeats: int, renders: bool, workdir: Path) -> dict:
    runs, outs = [], []
    for i in range(repeats):
        out = workdir / recipe_id.replace("/", "_") / f"run{i + 1}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ri.ROOT / "verify" / "run_pipeline.py"),
               "--manifest", str(ri.recipe_dir(recipe_id) / "manifest.yml"),
               "--outdir", str(out), "--report", str(out / "verdict.json"), "--no-judge"]
        runs.append(_run_measured(cmd + ([] if renders else ["--no-renders"]), out / "pipeline.log"))
        outs.append(out)
    result: dict = {"recipe": recipe_id, "runs": runs}
    if any(r["exit"] != 0 for r in runs):
        result["error"] = "a run failed; see pipeline.log"
        return result
    for kind, pick in (("exports", lambda o: sorted(o.glob("*.glb"))), ("renders", ri.renders_of)):
        sets = [_hashes(pick(o), o) for o in outs]
        if not sets[0]:
            result[kind] = {"files": 0}
            continue
        changed = sorted(n for n in set().union(*sets) if len({s.get(n) for s in sets}) > 1)
        result[kind] = {"files": len(sets[0]), "identical": not changed if repeats > 1 else None,
                        "changed": changed}
        if kind == "renders" and changed:
            result[kind]["pixel_difference"] = {
                n: _pixel_difference(outs[0] / n, outs[1] / n) for n in changed
                if (outs[0] / n).is_file() and (outs[1] / n).is_file()}
    return result


def replay_report(rep: dict) -> dict:
    """What the stop rules would have done on one finished run."""
    variants = [v for v in rep.get("variants") or [] if isinstance(v, dict)]
    others = [v for v in variants if v.get("name") != "base"]
    top = next((v for v in others if isinstance(v.get("confirm"), dict)), None)
    confirm = (top or {}).get("confirm") or {}
    winner = rep.get("winner")
    winner_round = next((r["round"] for r in rep.get("rounds") or [] if winner in r["variants"]), None)
    out = {
        "recipe": rep.get("recipe"), "winner": winner, "promoted": bool(rep.get("promoted")),
        "checkpoint": (rep.get("checkpoint") or {}).get("variant"),
        "variants": len(others),
        "no_verdict": sum(1 for v in others if v.get("status") != "rejected" and not v.get("total")),
        "suspect_questions": ri.suspect_questions(variants),
        "confirm_gain": confirm.get("gain"),
        "winner_round": winner_round,
        "wall_s": (rep.get("perf") or {}).get("wall_s"),
    }
    tops, bases = confirm.get("top_scores") or [], confirm.get("base_scores") or []
    if len(tops) >= 2 and len(bases) >= 2:
        out["confirm_stops_early"] = ri.confirm_is_hopeless(
            tops[:2], bases[:2], float(confirm.get("fixed_delta") or 0.0), int(confirm.get("planned_runs") or 0))
    else:
        out["confirm_stops_early"] = None  # reports before 2026-12-30 hold only the averages
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="time the export and structural gate")
    g.add_argument("--recipe", action="append", required=True)
    g.add_argument("--repeats", type=int, default=2)
    g.add_argument("--renders", action="store_true", help="also render (needs Blender or the verify/web packages)")
    g.add_argument("--workdir", help="keep outputs here (default: a temporary folder)")
    r = sub.add_parser("replay", help="replay finished reports")
    r.add_argument("paths", nargs="+", help="report.json files or folders holding them")
    for p in (g, r):
        p.add_argument("--out", help="also write the JSON here")
    args = ap.parse_args(argv)

    if args.cmd == "gate":
        with tempfile.TemporaryDirectory() as td:
            work = Path(args.workdir).resolve() if args.workdir else Path(td)
            data: dict = {"machine": {"system": platform.system(), "arch": platform.machine(), "cpus": os.cpu_count()},
                          "recipes": [measure_gate(r, max(1, args.repeats), args.renders, work) for r in args.recipe]}
        failed = any("error" in r for r in data["recipes"])
    else:
        files = [f for p in map(Path, args.paths) for f in (sorted(p.rglob("report.json")) if p.is_dir() else [p])]
        reports = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        data = {"runs": [replay_report(rep) for rep in reports if "variants" in rep]}
        failed = not data["runs"]
    text = json.dumps(data, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
