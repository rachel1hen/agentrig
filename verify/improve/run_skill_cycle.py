"""One cycle of the skill evolution loop (manual workflow_dispatch).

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
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import run_improve  # noqa: E402
import skill_state  # noqa: E402

DEFAULT_PACKS = ("biped/v2", "quadruped/v2", "biped/v4")


def _recipe_id_from_report(rep: Path) -> str:
    """Resolve canonical <kind>/<ver> even when <kind> contains underscores (e.g. space_marine_v1)."""
    try:
        data = json.loads(rep.read_text(encoding="utf-8"))
        rid = str(data.get("recipe") or "").strip()
        if "/" in rid:
            return rid
    except Exception:  # noqa: BLE001
        pass
    name = rep.parent.name
    if "_" in name:
        kind, ver = name.rsplit("_", 1)
        return f"{kind}/{ver}"
    return name


def _discover_packs(reuse_dir: Path | None = None) -> list[str]:
    packs = run_improve.discover_recipes()
    if reuse_dir is not None and reuse_dir.is_dir():
        for rep in sorted(reuse_dir.glob("*_*/report.json")):
            if rep.parent.name.startswith("benchmark_"):
                continue
            rid = _recipe_id_from_report(rep)
            if rid not in packs and (run_improve.RECIPES / rid / "manifest.yml").exists():
                packs.append(rid)
        if not packs:
            # Allow test directories where <kind>_<ver>/report.json exists without repo recipes.
            packs = [
                _recipe_id_from_report(rep)
                for rep in sorted(reuse_dir.glob("*_*/report.json"))
                if not rep.parent.name.startswith("benchmark_")
            ]
    return packs or list(DEFAULT_PACKS)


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
    ap.add_argument("--max-rpm", type=float, default=34.0)
    ap.add_argument("--judge-timeout", type=int, default=180)
    ap.add_argument("--providers", default=str(HERE / "providers.yml"))
    ap.add_argument("--castle-out", default="castle-report.json")
    ap.add_argument("--skip-castle", "--skip-benchmark", dest="skip_castle", action="store_true")
    ap.add_argument("--benchmark-target", default="castle",
                    help="graduation benchmark target preset or custom asset kind (default: castle)")
    ap.add_argument("--benchmark-brief", default="",
                    help="optional custom brief for the graduation benchmark")
    ap.add_argument("--dry-run", action="store_true",
                    help="run full learning cycle without committing or pushing git checkpoints")
    ap.add_argument("--reuse-packs", default="",
                    help="directory containing pre-computed <kind>_<ver>/report.json from improve-loop")
    ap.add_argument("--reuse-only", action="store_true",
                    help="only merge pre-computed pack reports from --reuse-packs without re-running unrelated recipes from scratch")
    ap.add_argument("--recipes", default="",
                    help="optional JSON array or comma-separated recipe IDs to scope pack execution/merging")
    ap.add_argument("--checkpoint", action="store_true",
                    help="commit skills/ state after packs and benchmark stages via persist_skill.sh")
    ap.add_argument("--sync-skill-doc", action="store_true",
                    help="sync evolved cross-asset knowledge into docs/agentrig/SKILL.md and .claude/skills/agentrig/SKILL.md")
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
    # reuse its reports to avoid redundant NIM spend.
    requested_recipes: list[str] = []
    raw_req = str(args.recipes or "").strip()
    if raw_req:
        try:
            parsed_req = json.loads(raw_req)
            if isinstance(parsed_req, list):
                requested_recipes = [str(x).strip() for x in parsed_req if str(x).strip()]
        except Exception:  # noqa: BLE001
            requested_recipes = [x.strip() for x in raw_req.split(",") if x.strip()]

    pack_dir = Path(args.reuse_packs) if args.reuse_packs else Path(args.publish)
    reused_reports = (
        [rep for rep in sorted(pack_dir.glob("*_*/report.json")) if not rep.parent.name.startswith("benchmark_")]
        if args.reuse_packs and pack_dir.is_dir() else []
    )
    if reused_reports and requested_recipes:
        req_set = set(requested_recipes)
        scoped = [rep for rep in reused_reports if _recipe_id_from_report(rep) in req_set]
        if scoped:
            reused_reports = scoped
    pack_rc = 0
    if reused_reports:
        packs = [_recipe_id_from_report(rep) for rep in reused_reports]
        print(f"reusing pre-computed pack reports from {pack_dir} ({len(packs)} recipe(s))")
    elif args.reuse_only:
        packs = []
        print(
            f"no pre-computed pack reports found in {pack_dir} for requested recipes "
            f"{requested_recipes or ['auto']} (--reuse-only set; skipping redundant pack re-run)"
        )
    else:
        if requested_recipes:
            packs = [
                rid for rid in requested_recipes
                if (run_improve.RECIPES / rid / "manifest.yml").exists()
            ]
        else:
            packs = _discover_packs()
        pack_dir = Path(args.publish)
        if packs:
            pack_cmd = [sys.executable, "-u", str(HERE / "run_improve.py")]
            for rid in packs:
                pack_cmd += ["--recipe", rid]
            pack_cmd += ["--providers", str(args.providers),
                         "--workdir", args.workdir, "--publish", args.publish,
                         "--rounds", str(args.rounds), "--max-variants", str(args.max_variants),
                         "--workers", str(args.workers), "--max-rpm", str(args.max_rpm),
                         "--judge-timeout", str(args.judge_timeout),
                         "--skill-state", str(state_path),
                         "--lessons", str(args.lessons)]

            pack_rc = subprocess.run(pack_cmd).returncode
            print(f"packs loop returned {pack_rc}")
        else:
            print(f"no existing recipe manifests matched requested recipes {requested_recipes}; skipping pack loop")

    packs_merged = 0
    for rid in packs:
        report = pack_dir / rid.replace("/", "_") / "report.json"
        if not report.exists():
            continue
        result = json.loads(report.read_text(encoding="utf-8"))
        score, changes = _winner_score(result, result.get("winner"))
        pack_lessons = skill_state.extract_lessons(result)
        pack_knowledge = skill_state.extract_structured_knowledge(result)
        state = skill_state.merge(
            state, recipe=rid, winner=result.get("winner"),
            winner_changes=changes, score=score,
            new_lessons=pack_lessons, knowledge=pack_knowledge, bump_run=False)
        packs_merged += 1
        print(f"{rid}: winner {result.get('winner')} at {score}")

    # Refresh lessons.txt after pack synthesis so castle/scratch authoring sees them too.
    Path(args.lessons).write_text(skill_state.lessons_text(state), encoding="utf-8")
    do_checkpoint = bool(args.checkpoint and not args.dry_run)
    do_sync_doc = bool((args.sync_skill_doc or do_checkpoint) and not args.dry_run)
    if packs_merged > 0:
        skill_state.save(state_path, state)
        if do_sync_doc:
            skill_state.sync_skill_doc(state, repo_root=ROOT)
        _checkpoint(state_path, f"skill: packs run {state['run']}", do_checkpoint)

    castle: dict = {"target": args.benchmark_target, "score": 0, "parts": [], "lessons": []}
    castle_rc = 0
    castle_ran_ok = False
    if not args.skip_castle:
        castle_cmd = [
            sys.executable, "-u", str(HERE / "run_improve.py"),
            "--providers", str(args.providers),
            "--workdir", args.workdir, "--publish", args.publish,
            "--max-rpm", str(args.max_rpm),
            "--judge-timeout", str(args.judge_timeout),
            "--lessons", args.lessons, "--castle",
            "--benchmark-target", str(args.benchmark_target or "castle"),
            "--castle-out", args.castle_out,
        ]
        if args.benchmark_brief:
            castle_cmd += ["--benchmark-brief", str(args.benchmark_brief)]
        castle_rc = subprocess.run(castle_cmd).returncode
        print(f"{args.benchmark_target} benchmark returned {castle_rc}")
        if Path(args.castle_out).exists():
            castle = json.loads(Path(args.castle_out).read_text(encoding="utf-8"))
            castle_ran_ok = (castle_rc == 0) or (int(castle.get("score") or 0) > 0)

    if castle_ran_ok or (args.skip_castle and packs_merged > 0):
        state = skill_state.merge(
            state, stage="castle" if not args.skip_castle else "packs",
            new_lessons=castle.get("lessons") or [],
            castle=castle if castle_ran_ok else None, bump_run=False,
        )
        skill_state.save(state_path, state)
        if do_sync_doc:
            skill_state.sync_skill_doc(state, repo_root=ROOT)
        _checkpoint(state_path, f"skill: {args.benchmark_target} run {state['run']}", do_checkpoint)

    cycle_failed = (
        (pack_rc != 0 and packs_merged == 0)
        or (not args.skip_castle and castle_rc != 0 and not castle_ran_ok)
    )
    print(json.dumps({
        "run": state["run"],
        "stage": state["stage"],
        "packs_merged": packs_merged,
        "pack_rc": pack_rc,
        "castle_rc": castle_rc,
        "castle_best": state["castle"]["best_score"],
        "castle_this_run": castle.get("score", 0),
        "lessons": len(state["lessons"]),
        "status": "failed" if cycle_failed else "ok",
    }, indent=2))
    return 1 if cycle_failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))