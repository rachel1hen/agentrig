#!/usr/bin/env python3
"""Open Agent Skills evaluator, baseline-vs-candidate A/B comparator, Pareto frontier, and /hillclimb CLI.

Implements the AgentRig skill evaluation & safe self-evolution workflow:
  1. Loads Open Agent Skills `evals/evals.json` and runs each test case in an isolated workspace.
  2. Tracks pass rate, mean quality score (0..100), defect count, elapsed ms, and token estimate.
  3. Compares baseline vs. candidate SKILL.md versions (`compare_skill_versions`) and flags
     regressions (`regression_detected=True`) so regressive skill edits are automatically retracted.
  4. Maintains a non-dominated GEPA-style Pareto frontier over `(pass_rate, mean_score, -tokens)`
     in `skills/state.yml`.
  5. Provides a first-class `/hillclimb`-style CLI command (`hillclimb`) to iteratively evaluate
     and promote candidate skill improvements only when they pass without regressions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimate (~4 chars/token) for budget & Pareto tracking."""
    s = str(text or "")
    return max(1, (len(s) + 3) // 4) if s.strip() else 0


def skill_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_evals(evals_path: Path) -> dict[str, Any]:
    data = json.loads(Path(evals_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("evals"), list):
        raise ValueError(f"invalid Open Agent Skills evals.json: {evals_path}")
    return data


def _check_expectation(
    exp: dict[str, Any],
    skill_text: str,
    repo_root: Path,
    case_output: str = "",
) -> dict[str, Any]:
    etype = str(exp.get("type") or "doc_contains_any")
    weight = float(exp.get("weight", 1.0))
    desc = str(exp.get("description") or etype)
    haystack = (skill_text + "\n" + case_output).lower()

    passed = False
    detail = ""
    if etype == "doc_contains_any":
        terms = [str(t) for t in (exp.get("terms") or []) if str(t).strip()]
        hits = [t for t in terms if t.lower() in haystack]
        passed = bool(hits)
        detail = f"matched {hits}" if hits else f"none of {terms} found"
    elif etype == "doc_contains_all":
        terms = [str(t) for t in (exp.get("terms") or []) if str(t).strip()]
        missing = [t for t in terms if t.lower() not in haystack]
        passed = not missing
        detail = "all terms present" if passed else f"missing {missing}"
    elif etype == "doc_excludes":
        terms = [str(t) for t in (exp.get("terms") or []) if str(t).strip()]
        found = [t for t in terms if t.lower() in haystack]
        passed = not found
        detail = "clean (none present)" if passed else f"forbidden terms found: {found}"
    elif etype == "file_exists":
        rel = str(exp.get("path") or "")
        target = repo_root / rel
        passed = target.exists()
        detail = f"{rel} exists" if passed else f"missing {rel}"
    elif etype == "max_tokens":
        cap = int(exp.get("max", 12000))
        toks = estimate_tokens(skill_text)
        passed = toks <= cap
        detail = f"{toks} <= {cap} tokens" if passed else f"{toks} > {cap} tokens"
    else:
        passed = False
        detail = f"unknown expectation type: {etype}"

    return {
        "type": etype,
        "description": desc,
        "weight": weight,
        "passed": passed,
        "detail": detail,
    }


def evaluate_skill(
    skill_md_path: Path,
    evals_path: Path,
    *,
    repo_root: Path = ROOT,
    case_runner: Callable[[dict[str, Any], str, Path], str] | None = None,
) -> dict[str, Any]:
    """Run all Open Agent Skills eval cases in isolated temporary directories."""
    t0 = time.monotonic()
    skill_text = Path(skill_md_path).read_text(encoding="utf-8")
    spec = load_evals(evals_path)
    cases_out: list[dict[str, Any]] = []
    passed_cases = 0
    total_defects = 0
    case_scores: list[float] = []

    for case in spec["evals"]:
        cid = str(case.get("id") or f"case_{len(cases_out)}")
        exps = [e for e in (case.get("expectations") or []) if isinstance(e, dict)]
        # Isolate each test case in its own workspace dir (Open Agent Skills isolation pattern)
        with tempfile.TemporaryDirectory(prefix=f"agentrig_eval_{cid}_") as iso_dir:
            extra_out = ""
            if case_runner is not None:
                extra_out = str(case_runner(case, skill_text, Path(iso_dir)) or "")
            checks = [_check_expectation(e, skill_text, repo_root, extra_out) for e in exps]

        w_total = sum(c["weight"] for c in checks) or 1.0
        w_pass = sum(c["weight"] for c in checks if c["passed"])
        score = round(100.0 * w_pass / w_total, 2)
        defects = sum(1 for c in checks if not c["passed"])
        ok = defects == 0
        if ok:
            passed_cases += 1
        total_defects += defects
        case_scores.append(score)
        cases_out.append({
            "id": cid,
            "category": str(case.get("category") or "general"),
            "passed": ok,
            "score_0_100": score,
            "defects": defects,
            "checks": checks,
        })

    total_cases = len(cases_out)
    pass_rate = round(passed_cases / float(total_cases), 4) if total_cases else 1.0
    mean_score = round(sum(case_scores) / float(total_cases), 2) if total_cases else 100.0
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    return {
        "skill_name": str(spec.get("skill_name") or "agentrig"),
        "skill_path": str(skill_md_path),
        "skill_hash": skill_content_hash(skill_text),
        "evals_path": str(evals_path),
        "passed": passed_cases,
        "total": total_cases,
        "pass_rate": pass_rate,
        "mean_score": mean_score,
        "defect_count": total_defects,
        "token_estimate": estimate_tokens(skill_text),
        "elapsed_ms": elapsed_ms,
        "cases": cases_out,
    }


def compare_skill_versions(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    min_score_delta: float = 0.0,
) -> dict[str, Any]:
    """Blind A/B comparison of baseline vs. candidate skill eval reports with regression detection."""
    b_pr = float(baseline_report.get("pass_rate") or 0.0)
    c_pr = float(candidate_report.get("pass_rate") or 0.0)
    b_sc = float(baseline_report.get("mean_score") or 0.0)
    c_sc = float(candidate_report.get("mean_score") or 0.0)
    b_def = int(baseline_report.get("defect_count") or 0)
    c_def = int(candidate_report.get("defect_count") or 0)
    b_tok = int(baseline_report.get("token_estimate") or 0)
    c_tok = int(candidate_report.get("token_estimate") or 0)

    b_cases = {c["id"]: c for c in (baseline_report.get("cases") or []) if isinstance(c, dict)}
    c_cases = {c["id"]: c for c in (candidate_report.get("cases") or []) if isinstance(c, dict)}
    regressed_cases = sorted(
        cid for cid, bc in b_cases.items()
        if bc.get("passed") and cid in c_cases and not c_cases[cid].get("passed")
    )
    improved_cases = sorted(
        cid for cid, cc in c_cases.items()
        if cc.get("passed") and cid in b_cases and not b_cases[cid].get("passed")
    )

    regression_detected = bool(
        regressed_cases
        or (c_pr < b_pr)
        or (c_def > b_def and c_sc <= b_sc)
        or (c_sc < b_sc - 1.0)
    )
    strictly_better = (
        not regression_detected
        and (
            (c_pr > b_pr)
            or (c_sc > b_sc + min_score_delta)
            or (c_pr == b_pr and c_sc == b_sc and c_tok < b_tok)
        )
    )
    if regression_detected:
        verdict = "REGRESSION"
    elif strictly_better:
        verdict = "PROMOTE"
    else:
        verdict = "NEUTRAL"

    return {
        "verdict": verdict,
        "regression_detected": regression_detected,
        "promote": strictly_better,
        "pass_rate_delta": round(c_pr - b_pr, 4),
        "mean_score_delta": round(c_sc - b_sc, 2),
        "defect_delta": c_def - b_def,
        "token_delta": c_tok - b_tok,
        "regressed_cases": regressed_cases,
        "improved_cases": improved_cases,
        "baseline_hash": baseline_report.get("skill_hash"),
        "candidate_hash": candidate_report.get("skill_hash"),
    }


def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True if Pareto point `a` dominates `b` on (pass_rate↑, mean_score↑, token_estimate↓)."""
    a_pr, b_pr = float(a.get("pass_rate", 0.0)), float(b.get("pass_rate", 0.0))
    a_sc, b_sc = float(a.get("mean_score", 0.0)), float(b.get("mean_score", 0.0))
    a_tk, b_tk = int(a.get("token_estimate", 10**9)), int(b.get("token_estimate", 10**9))
    ge_all = (a_pr >= b_pr) and (a_sc >= b_sc) and (a_tk <= b_tk)
    gt_one = (a_pr > b_pr) or (a_sc > b_sc) or (a_tk < b_tk)
    return ge_all and gt_one


def update_pareto_frontier(
    state: dict[str, Any],
    eval_report: dict[str, Any],
    *,
    label: str = "",
    max_frontier: int = 8,
) -> list[dict[str, Any]]:
    """Insert `eval_report` into `state['pareto_frontier']`, pruning dominated entries (GEPA pattern)."""
    entry = {
        "skill_hash": str(eval_report.get("skill_hash") or ""),
        "label": label or str(eval_report.get("skill_hash") or "candidate"),
        "pass_rate": float(eval_report.get("pass_rate") or 0.0),
        "mean_score": float(eval_report.get("mean_score") or 0.0),
        "defect_count": int(eval_report.get("defect_count") or 0),
        "token_estimate": int(eval_report.get("token_estimate") or 0),
    }
    existing = [e for e in (state.get("pareto_frontier") or []) if isinstance(e, dict)]
    # Replace identical hash if re-evaluated
    existing = [e for e in existing if e.get("skill_hash") != entry["skill_hash"]]

    # If any existing point strictly dominates the new entry, keep existing frontier
    if any(_dominates(e, entry) for e in existing):
        state["pareto_frontier"] = existing[:max_frontier]
        return state["pareto_frontier"]

    # Otherwise remove points dominated by the new entry and insert it
    frontier = [e for e in existing if not _dominates(entry, e)]
    frontier.append(entry)
    frontier.sort(key=lambda e: (-float(e.get("pass_rate", 0.0)), -float(e.get("mean_score", 0.0)), int(e.get("token_estimate", 0))))
    state["pareto_frontier"] = frontier[:max_frontier]
    return state["pareto_frontier"]


def retract_on_regression(
    state: dict[str, Any],
    baseline_skill_text: str,
    comparison: dict[str, Any],
    *,
    skill_path: Path | None = None,
) -> bool:
    """Automatically roll back a regressive SKILL.md edit and log retraction in `eval_history`."""
    hist = state.setdefault("eval_history", [])
    hist.append({
        "verdict": comparison.get("verdict"),
        "regression_detected": bool(comparison.get("regression_detected")),
        "pass_rate_delta": comparison.get("pass_rate_delta"),
        "mean_score_delta": comparison.get("mean_score_delta"),
        "regressed_cases": list(comparison.get("regressed_cases") or []),
        "baseline_hash": comparison.get("baseline_hash"),
        "candidate_hash": comparison.get("candidate_hash"),
        "retracted": bool(comparison.get("regression_detected")),
    })
    state["eval_history"] = hist[-25:]

    if not comparison.get("regression_detected"):
        return False
    if skill_path is not None:
        Path(skill_path).write_text(baseline_skill_text, encoding="utf-8")
    return True


def run_hillclimb(
    skill_md_path: Path,
    evals_path: Path,
    *,
    candidate_paths: list[Path] | None = None,
    state: dict[str, Any] | None = None,
    repo_root: Path = ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    """First-class `/hillclimb`-style loop: evaluate baseline, test candidates, promote improvements, retract regressions."""
    st = state if state is not None else {}
    baseline_text = Path(skill_md_path).read_text(encoding="utf-8")
    best_report = evaluate_skill(skill_md_path, evals_path, repo_root=repo_root)
    update_pareto_frontier(st, best_report, label="baseline")

    rounds: list[dict[str, Any]] = []
    promoted_any = False
    for idx, cpath in enumerate(candidate_paths or [], start=1):
        cand_report = evaluate_skill(cpath, evals_path, repo_root=repo_root)
        cmp_res = compare_skill_versions(best_report, cand_report)
        update_pareto_frontier(st, cand_report, label=cpath.name)
        retracted = retract_on_regression(
            st, baseline_text, cmp_res,
            skill_path=(None if dry_run else skill_md_path),
        )
        if cmp_res["promote"] and not dry_run:
            new_txt = Path(cpath).read_text(encoding="utf-8")
            Path(skill_md_path).write_text(new_txt, encoding="utf-8")
            baseline_text = new_txt
            best_report = cand_report
            promoted_any = True
        elif cmp_res["promote"]:
            best_report = cand_report
            promoted_any = True
        rounds.append({
            "round": idx,
            "candidate": str(cpath),
            "comparison": cmp_res,
            "retracted": retracted,
        })

    return {
        "status": "PASS" if best_report["pass_rate"] >= 1.0 else "PARTIAL",
        "best_report": best_report,
        "promoted_any": promoted_any,
        "rounds": rounds,
        "pareto_frontier": st.get("pareto_frontier") or [],
    }


def _self_test() -> int:
    """Fast hermetic self-test for CI (`verifier-tests`)."""
    evals_p = ROOT / "docs" / "agentrig" / "evals" / "evals.json"
    skill_p = ROOT / "docs" / "agentrig" / "SKILL.md"
    rep = evaluate_skill(skill_p, evals_p, repo_root=ROOT)
    assert rep["total"] >= 5, f"expected >=5 eval cases, got {rep['total']}"
    assert rep["pass_rate"] == 1.0, f"SKILL.md failed evals: {[c for c in rep['cases'] if not c['passed']]}"

    # Verify regression detection & automatic retraction on degraded candidate
    with tempfile.TemporaryDirectory(prefix="skill_eval_selftest_") as td:
        tdir = Path(td)
        base_f = tdir / "SKILL.md"
        bad_f = tdir / "SKILL_bad.md"
        base_txt = skill_p.read_text(encoding="utf-8")
        base_f.write_text(base_txt, encoding="utf-8")
        bad_f.write_text("# Broken skill\nUses MESHY_API_KEY and drops everything.\n", encoding="utf-8")

        st: dict[str, Any] = {}
        hc = run_hillclimb(base_f, evals_p, candidate_paths=[bad_f], state=st, repo_root=ROOT, dry_run=False)
        assert not hc["promoted_any"], "regressive candidate must never be promoted"
        assert hc["rounds"][0]["comparison"]["regression_detected"] is True
        assert hc["rounds"][0]["retracted"] is True
        assert base_f.read_text(encoding="utf-8") == base_txt, "retraction must preserve baseline SKILL.md"
        assert len(st.get("pareto_frontier") or []) >= 1

    print(json.dumps({
        "self_test": "PASS",
        "eval_cases": rep["total"],
        "pass_rate": rep["pass_rate"],
        "mean_score": rep["mean_score"],
        "token_estimate": rep["token_estimate"],
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open Agent Skills evaluator & /hillclimb CLI for AgentRig.")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic CI self-test")
    sub = ap.add_subparsers(dest="cmd")

    p_eval = sub.add_parser("eval", help="Evaluate SKILL.md against evals/evals.json")
    p_eval.add_argument("--skill", default=str(ROOT / "docs" / "agentrig" / "SKILL.md"))
    p_eval.add_argument("--evals", default=str(ROOT / "docs" / "agentrig" / "evals" / "evals.json"))

    p_cmp = sub.add_parser("compare", help="A/B compare baseline vs. candidate SKILL.md")
    p_cmp.add_argument("--baseline", required=True)
    p_cmp.add_argument("--candidate", required=True)
    p_cmp.add_argument("--evals", default=str(ROOT / "docs" / "agentrig" / "evals" / "evals.json"))

    p_hc = sub.add_parser("hillclimb", help="Iteratively evaluate candidate skill edits, promote gains, retract regressions")
    p_hc.add_argument("--skill", default=str(ROOT / "docs" / "agentrig" / "SKILL.md"))
    p_hc.add_argument("--evals", default=str(ROOT / "docs" / "agentrig" / "evals" / "evals.json"))
    p_hc.add_argument("--candidate", action="append", default=[], help="Candidate SKILL.md file(s) to A/B test")
    p_hc.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.cmd == "eval":
        rep = evaluate_skill(Path(args.skill), Path(args.evals))
        print(json.dumps(rep, indent=2))
        return 0 if rep["pass_rate"] >= 1.0 else 1
    if args.cmd == "compare":
        b = evaluate_skill(Path(args.baseline), Path(args.evals))
        c = evaluate_skill(Path(args.candidate), Path(args.evals))
        res = compare_skill_versions(b, c)
        print(json.dumps({"baseline": b, "candidate": c, "comparison": res}, indent=2))
        return 1 if res["regression_detected"] else 0
    if args.cmd == "hillclimb":
        res = run_hillclimb(
            Path(args.skill),
            Path(args.evals),
            candidate_paths=[Path(x) for x in args.candidate],
            dry_run=bool(args.dry_run),
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
