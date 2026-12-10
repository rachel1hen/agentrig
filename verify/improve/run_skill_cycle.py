"""One cycle of the 6-hourly skill loop.

Improve both v2 packs, author a castle with the accumulated skill, then fold what
happened into the state file on the skill/auto branch — so the next cycle starts
from a better skill than this one did, and a cycle that dies part-way leaves the
state at its last commit.

Called by the skill-loop workflow job; runnable locally against the same engine
artifact CI uses. Nothing here writes to git: persist_skill.sh does that, once,
at the end of the job.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import skill_state  # noqa: E402

PACKS = ["biped/v2", "quadruped/v2", "biped/v4"]


def _winner_score(result: dict, winner: str | None) -> tuple[int | None, list[str]]:
    for v in result.get("variants", []):
        if v.get("name") == winner:
            return v.get("score"), list(v.get("changes") or [])
    return None, []


def _checkpoint(state_path: Path, message: str, enabled: bool) -> None:
    if not enabled:
        return
    subprocess.run(
        ["bash", str(HERE / "persist_skill.sh"), "commit", message],
        check=False,
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="One cycle of the skill loop.")
    ap.add_argument("--state", default="skills/state.yml")
    ap.add_argument("--lessons", default="lessons.txt",
                    help="where the accumulated lessons are written for the castle prompt")
    ap.add_argument("--workdir", default="improve-run")
    ap.add_argument("--publish", default="improve-out")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-variants", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-rpm", type=float, default=36.0)
    ap.add_argument("--judge-timeout", type=int, default=180)
    ap.add_argument("--providers", default=str(HERE / "providers.yml"))
    ap.add_argument("--castle-out", default="castle-report.json")
    ap.add_argument("--skip-castle", action="store_true")
    ap.add_argument("--reuse-packs", default="",
                    help="directory containing pre-computed <kind>_<ver>/report.json from improve-loop")
    ap.add_argument("--checkpoint", action="store_true",
                    help="commit skills/ state after packs and castle stages via persist_skill.sh")
    args = ap.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:  # noqa: BLE001
                pass
    state_path = Path(args.state)
    state = skill_state.load(state_path)
    state["run"] = int(state.get("run", 0)) + 1
    print(f"resuming at run {state['run']}, stage {state.get('stage')}")

    state["stage"] = "packs"
    skill_state.save(state_path, state)
    Path(args.lessons).write_text(skill_state.lessons_text(state), encoding="utf-8")

    # Run packs first (and checkpoint), then castle so a killed castle run never
    # loses the pack results. When improve-loop already ran on the same commit,
    # reuse its reports to stay inside the 1-hour cron window without double NIM load.
    pack_dir = Path(args.reuse_packs) if args.reuse_packs else Path(args.publish)
    have_all = bool(args.reuse_packs) and all(
        (pack_dir / rid.replace("/", "_") / "report.json").exists() for rid in PACKS
    )
    if have_all:
        print(f"reusing pre-computed pack reports from {pack_dir}")
    else:
        pack_dir = Path(args.publish)
        pack_cmd = [sys.executable, "-u", str(HERE / "run_improve.py")]
        for rid in PACKS:
            pack_cmd += ["--recipe", rid]
        pack_cmd += ["--providers", str(args.providers),
                     "--workdir", args.workdir, "--publish", args.publish,
                     "--rounds", str(args.rounds), "--max-variants", str(args.max_variants),
                     "--workers", str(args.workers), "--max-rpm", str(args.max_rpm),
                     "--judge-timeout", str(args.judge_timeout)]

        rc = subprocess.run(pack_cmd).returncode
        print(f"packs loop returned {rc}")

    for rid in PACKS:
        report = pack_dir / rid.replace("/", "_") / "report.json"
        if not report.exists():
            continue
        result = json.loads(report.read_text(encoding="utf-8"))
        score, changes = _winner_score(result, result.get("winner"))
        state = skill_state.merge(
            state, recipe=rid, winner=result.get("winner"),
            winner_changes=changes, score=score, bump_run=False)
        print(f"{rid}: winner {result.get('winner')} at {score}")

    skill_state.save(state_path, state)
    _checkpoint(state_path, f"skill: packs run {state['run']}", args.checkpoint)

    castle: dict = {"score": 0, "parts": [], "lessons": []}
    if not args.skip_castle:
        castle_cmd = [
            sys.executable, "-u", str(HERE / "run_improve.py"),
            "--providers", str(args.providers),
            "--workdir", args.workdir, "--publish", args.publish,
            "--max-rpm", str(args.max_rpm),
            "--judge-timeout", str(args.judge_timeout),
            "--lessons", args.lessons, "--castle", "--castle-out", args.castle_out,
        ]
        castle_rc = subprocess.run(castle_cmd).returncode
        print(f"castle benchmark returned {castle_rc}")
        if Path(args.castle_out).exists():
            castle = json.loads(Path(args.castle_out).read_text(encoding="utf-8"))
    state = skill_state.merge(
        state, stage="castle", new_lessons=castle.get("lessons") or [],
        castle=castle, bump_run=False)
    skill_state.save(state_path, state)
    _checkpoint(state_path, f"skill: castle run {state['run']}", args.checkpoint)

    print(json.dumps({"run": state["run"], "stage": state["stage"],
                      "castle_best": state["castle"]["best_score"],
                      "castle_this_run": castle.get("score", 0),
                      "lessons": len(state["lessons"])}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))