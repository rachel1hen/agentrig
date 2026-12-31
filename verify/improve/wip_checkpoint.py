#!/usr/bin/env python3
"""Work-in-progress checkpoints for assets that have not yet reached the promotion floor.

Problem this solves: a scaffolded asset whose best variant scores 39/100 is below every
promotion floor, so the whole recipe used to be withheld and the next run re-scaffolded
from scratch -- the improve loop could never build on its own progress.

Design (pure helpers + a small CLI, hermetic, no network):

  * `improve-promote` calls this script when a scaffolded recipe is below the floor.
  * It decides WHAT to save: this run's verified `checkpoint` variant if the loop found one
    (a variant that beat this run's base, confirmed on a re-judge), otherwise the scaffolded
    recipe as-is the first time (so the expensive scaffold is never lost). Once a checkpoint
    exists, nothing overwrites it unless a later run verifiably beats it.
  * It writes a tree  <out>/recipes/<id>/...  +  <out>/wip.json  that the workflow pushes to the
    long-lived branch `wip/<kind>-<ver>`.
  * The `scaffold-recipe` job resumes from that branch (skipping the scaffold) so the next
    run's base IS the previous best and the loop ratchets upward.

Quality numbers are never compared across runs (the judge is non-deterministic and the judge
provider can change); progress is always measured against the base of the SAME run, and the
base of a resumed run is the previous checkpoint.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HISTORY_CAP = 20
_IGNORE = shutil.ignore_patterns("out", "__pycache__", "*.pyc", ".pytest_cache", "verdict.json")


def plan_checkpoint(report: dict | None, has_checkpoint_tree: bool, existing: dict | None) -> dict:
    """Decide what to save. Returns {"save": bool, "source": str, "quality": float|None, "reason": str}."""
    report = report or {}
    ckpt = report.get("checkpoint") if isinstance(report.get("checkpoint"), dict) else None
    if ckpt and has_checkpoint_tree:
        return {"save": True, "source": "checkpoint",
                "quality": float(ckpt.get("quality_score") or 0.0),
                "reason": f"variant {ckpt.get('variant')} beat this run's base "
                          f"({ckpt.get('base_quality')} -> {ckpt.get('quality_score')})"}
    if existing is None:
        bq = report.get("base_quality")
        return {"save": True, "source": "scaffolded",
                "quality": float(bq) if isinstance(bq, (int, float)) else None,
                "reason": "first checkpoint: keep the scaffolded recipe so the scaffold is not lost"}
    return {"save": False, "source": "", "quality": None,
            "reason": "no verified improvement over the resumed checkpoint; keeping it"}


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=_IGNORE)


def build_checkpoint(recipe_id: str, improve_dir: Path, scaffolded: Path | None,
                     existing_json: Path | None, out: Path, *, run_id: str = "",
                     run_number: str = "") -> dict:
    """Plan and (if saving) materialise the checkpoint tree under `out`."""
    key = recipe_id.replace("/", "_")
    rep_path = improve_dir / key / "report.json"
    report = None
    if rep_path.is_file():
        try:
            report = json.loads(rep_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = None
    ckpt_dir = improve_dir / key / "checkpoint"
    has_tree = ckpt_dir.is_dir() and (ckpt_dir / "manifest.yml").is_file()
    existing = None
    if existing_json is not None and existing_json.is_file():
        try:
            existing = json.loads(existing_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None

    plan = plan_checkpoint(report, has_tree, existing)
    if not plan["save"]:
        return plan
    if plan["source"] == "checkpoint":
        src = ckpt_dir
    elif scaffolded is not None and (scaffolded / "manifest.yml").is_file():
        src = scaffolded
    else:
        return {"save": False, "source": "", "quality": None,
                "reason": "nothing to save: no checkpoint tree and no scaffolded recipe with a manifest"}

    if out.exists():
        shutil.rmtree(out)
    _copy_tree(src, out / "recipes" / recipe_id)
    history = list((existing or {}).get("history") or [])
    history.append({"run_id": run_id, "run_number": run_number,
                    "quality": plan["quality"], "source": plan["source"]})
    meta = {"recipe": recipe_id, "quality": plan["quality"], "source": plan["source"],
            "run_id": run_id, "run_number": run_number,
            "history": history[-HISTORY_CAP:]}
    (out / "wip.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return plan


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recipe", required=True, help="recipe id, e.g. witch/v1")
    ap.add_argument("--improve-dir", default="improve-out")
    ap.add_argument("--scaffolded", help="directory holding the scaffolded recipe files")
    ap.add_argument("--existing", help="path to the existing wip.json (resumed checkpoint), if any")
    ap.add_argument("--out", default="_wip_tree")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--run-number", default="")
    args = ap.parse_args(argv)
    plan = build_checkpoint(
        args.recipe, Path(args.improve_dir),
        Path(args.scaffolded) if args.scaffolded else None,
        Path(args.existing) if args.existing else None,
        Path(args.out), run_id=args.run_id, run_number=args.run_number,
    )
    print(json.dumps(plan))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
