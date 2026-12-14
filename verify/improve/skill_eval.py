"""Baseline-vs-candidate evals for the self-evolving AgentRig skill.

The skill used to grow append-only: `skills/state.yml` gained lessons, but
nothing measured whether a change helped. This module adds:

1. A fixed, versioned test set (`skills/evals/evals.json`). Each case is a real
   authoring prompt plus the facts the skill must supply for it.
2. A deterministic scorer. It renders the exact prompt context an authoring run
   builds (`skill_state.format_prompt_knowledge` + `lessons_text`) and checks
   the required and forbidden terms.
3. Baseline-vs-candidate comparison: pass rate per side, which cases regressed,
   which improved.
4. Retraction: when a candidate loses a fact the baseline had, the baseline
   lesson/rule that supplied it is restored, and the case is re-scored. If it
   still regresses, the cross-asset knowledge rolls back to the baseline.
5. A Pareto frontier over (pass rate, context size) candidates.

Everything here is offline and deterministic, so CI can gate on it: no API key,
no judge, no network.

CLI:
    python verify/improve/skill_eval.py --state skills/state.yml
    python verify/improve/skill_eval.py --state skills/state.yml \\
        --baseline skills/state.baseline.yml --hillclimb
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import skill_state  # noqa: E402

DEFAULT_EVALS = ROOT / "skills" / "evals" / "evals.json"
DEFAULT_RESULTS = ROOT / "skills" / "evals" / "results.json"

MAX_EVAL_HISTORY = 40
KNOWLEDGE_KEYS = ("lessons", "part_craft_rules", "skeleton_archetypes")


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").lower()).strip()


def load_cases(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{p}: eval set must hold a non-empty 'cases' list")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, raw in enumerate(cases):
        if not isinstance(raw, dict):
            raise ValueError(f"{p}: case #{i} is not an object")
        cid = str(raw.get("id") or "").strip()
        if not cid:
            raise ValueError(f"{p}: case #{i} has no id")
        if cid in seen:
            raise ValueError(f"{p}: duplicate case id {cid!r}")
        seen.add(cid)
        if not (raw.get("must_include") or raw.get("must_include_any") or raw.get("must_exclude")):
            raise ValueError(f"{p}: case {cid!r} has no must_include / must_include_any / must_exclude")
        out.append(dict(raw))
    return out


def build_context(state: dict[str, Any], case: dict[str, Any]) -> str:
    """The prompt context an authoring run sees for this case."""
    fam = str(case.get("rig_family") or "").strip().lower()
    chunks: list[str] = []
    structured = skill_state.format_prompt_knowledge(
        state, rig_family=fam, query=str(case.get("prompt") or ""),
    )
    if structured:
        chunks.append(structured)
    lessons = skill_state.lessons_text(state, limit=int(case.get("lesson_limit") or 40))
    if lessons:
        chunks.append("Field lessons:\n" + lessons)
    return "\n\n".join(chunks)


def score_case(state: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    ctx = _norm(build_context(state, case))
    missing = [str(n) for n in (case.get("must_include") or []) if _norm(n) not in ctx]
    any_of = [str(n) for n in (case.get("must_include_any") or [])]
    if any_of and not any(_norm(n) in ctx for n in any_of):
        missing.append("any-of: " + " | ".join(any_of))
    forbidden = [str(n) for n in (case.get("must_exclude") or []) if _norm(n) in ctx]
    return {
        "id": str(case.get("id")),
        "prompt": str(case.get("prompt") or ""),
        "tags": list(case.get("tags") or []),
        "pass": not missing and not forbidden,
        "missing": missing,
        "forbidden": forbidden,
        "context_chars": len(ctx),
    }


def run_evals(state: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, Any]:
    results = [score_case(state, c) for c in cases]
    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    by_tag: dict[str, dict[str, int]] = {}
    for case, res in zip(cases, results):
        for tag in (case.get("tags") or ["untagged"]):
            slot = by_tag.setdefault(str(tag), {"passed": 0, "total": 0})
            slot["total"] += 1
            slot["passed"] += 1 if res["pass"] else 0
    gaps = [r["id"] for c, r in zip(cases, results) if c.get("known_gap") and not r["pass"]]
    return {
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "passed": passed,
        "total": total,
        "context_chars": max((r["context_chars"] for r in results), default=0),
        "by_tag": by_tag,
        "results": results,
        "failures": [r["id"] for r in results if not r["pass"]],
        "known_gaps": gaps,
    }


def _summary_only(eval_run: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in eval_run.items() if k != "results"}


def compare(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    base = run_evals(baseline, cases)
    cand = run_evals(candidate, cases)
    base_pass = {r["id"] for r in base["results"] if r["pass"]}
    cand_pass = {r["id"] for r in cand["results"] if r["pass"]}
    regressions = sorted(base_pass - cand_pass)
    gains = sorted(cand_pass - base_pass)
    reasons: list[str] = []
    if regressions:
        reasons.append(f"{len(regressions)} case(s) regressed: {', '.join(regressions[:5])}")
    if cand["pass_rate"] < base["pass_rate"]:
        reasons.append(
            f"pass rate fell {base['pass_rate']:.0%} -> {cand['pass_rate']:.0%}"
        )
    return {
        "verdict": "keep" if not reasons else "reject",
        "reasons": reasons,
        "baseline": _summary_only(base),
        "candidate": _summary_only(cand),
        "regressions": regressions,
        "gains": gains,
        "growth": round(cand["context_chars"] / max(1, base["context_chars"]), 3),
        "restored": [],
    }


def _lost_needles(result: dict[str, Any]) -> list[str]:
    needles: list[str] = []
    for item in result.get("missing") or []:
        if item.startswith("any-of: "):
            needles += [n.strip() for n in item[len("any-of: "):].split("|") if n.strip()]
        else:
            needles.append(item)
    return [_norm(n) for n in needles if n]


def _baseline_entries(state: dict[str, Any]):
    for lesson in state.get("lessons") or []:
        yield "lesson", "", str(lesson)
    for zone, rules in (state.get("part_craft_rules") or {}).items():
        for rule in rules or []:
            yield "rule", str(zone), str(rule)
    for fam, arch in (state.get("skeleton_archetypes") or {}).items():
        for rule in (arch or {}).get("skeleton_rules") or []:
            yield "archetype", str(fam), str(rule)


def restore_regressed_rules(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Re-add the baseline lessons/rules that supplied a fact the candidate lost."""
    out = copy.deepcopy(candidate)
    for case in cases:
        if not score_case(baseline, case)["pass"] or score_case(out, case)["pass"]:
            continue
        needles = _lost_needles(score_case(out, case))
        if not needles:
            continue
        for kind, zone, text in _baseline_entries(baseline):
            blob = _norm(text)
            if not any(n in blob for n in needles):
                continue
            if kind == "lesson":
                lessons = list(out.get("lessons") or [])
                if text not in lessons:
                    lessons.append(text)
                    out["lessons"] = skill_state._dedupe_rules(lessons, cap=skill_state.MAX_LESSONS)
            elif kind == "rule":
                pcr = out.setdefault("part_craft_rules", {})
                rules = list(pcr.get(zone) or [])
                if text not in rules:
                    rules.append(text)
                    pcr[zone] = skill_state._dedupe_rules(rules, cap=12)
            else:
                arches = out.setdefault("skeleton_archetypes", {})
                arch = arches.setdefault(zone, {})
                rules = list(arch.get("skeleton_rules") or [])
                if text not in rules:
                    rules.append(text)
                    arch["skeleton_rules"] = skill_state._dedupe_rules(rules, cap=skill_state.MAX_SKELETON_RULES)
    return out


def gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    cases: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Accept a candidate skill only if it does not regress. Returns (state, record)."""
    record = compare(baseline, candidate, cases)
    accepted = copy.deepcopy(candidate)
    if record["verdict"] == "keep":
        return accepted, record

    repaired = restore_regressed_rules(baseline, candidate, cases)
    repaired_rec = compare(baseline, repaired, cases)
    if repaired_rec["verdict"] == "keep":
        repaired_rec["verdict"] = "keep_repaired"
        repaired_rec["restored"] = _restored_entries(baseline, candidate, repaired)
        return repaired, repaired_rec

    rolled = copy.deepcopy(candidate)
    for key in KNOWLEDGE_KEYS:
        rolled[key] = copy.deepcopy(baseline.get(key) or ({} if key != "lessons" else []))
    rolled_rec = compare(baseline, rolled, cases)
    rolled_rec["verdict"] = "rolled_back"
    rolled_rec["restored"] = _restored_entries(baseline, candidate, rolled)
    return rolled, rolled_rec


def _restored_entries(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    accepted: dict[str, Any],
) -> list[dict[str, str]]:
    before = {t for _, _, t in _baseline_entries(candidate)}
    out: list[dict[str, str]] = []
    for kind, zone, text in _baseline_entries(baseline):
        if text in before:
            continue
        if text in {t for _, _, t in _baseline_entries(accepted)}:
            out.append({"kind": kind, "zone": zone, "text": text[:160]})
    return out


def pareto_frontier(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep candidates that no other candidate beats on pass rate and context size."""
    frontier: list[dict[str, Any]] = []
    for entry in entries:
        rate = float(entry.get("pass_rate") or 0.0)
        chars = int(entry.get("context_chars") or 0)
        dominated = False
        for other in entries:
            if other is entry:
                continue
            o_rate = float(other.get("pass_rate") or 0.0)
            o_chars = int(other.get("context_chars") or 0)
            if o_rate >= rate and o_chars <= chars and (o_rate > rate or o_chars < chars):
                dominated = True
                break
        if not dominated:
            frontier.append(dict(entry))
    return frontier


def record_evals(state: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Store the eval verdict in `state["evals"]` so the notebook shows it."""
    ev = state.setdefault("evals", {})
    cand = record.get("candidate") or {}
    ev["pass_rate"] = cand.get("pass_rate")
    ev["passed"] = cand.get("passed")
    ev["total"] = cand.get("total")
    ev["verdict"] = record.get("verdict")
    ev["baseline_pass_rate"] = (record.get("baseline") or {}).get("pass_rate")
    history = list(ev.get("history") or [])
    history.append({
        "run": int(state.get("run") or 0),
        "verdict": record.get("verdict"),
        "pass_rate": cand.get("pass_rate"),
        "baseline_pass_rate": (record.get("baseline") or {}).get("pass_rate"),
        "regressions": list(record.get("regressions") or [])[:10],
        "gains": list(record.get("gains") or [])[:10],
        "restored": list(record.get("restored") or [])[:10],
    })
    ev["history"] = history[-MAX_EVAL_HISTORY:]
    return state


def evaluate_state(
    state_path: Path | str,
    evals_path: Path | str = DEFAULT_EVALS,
) -> dict[str, Any]:
    state = skill_state.load(Path(state_path))
    return run_evals(state, load_cases(evals_path))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run AgentRig skill evals and gate skill edits.")
    ap.add_argument("--state", type=Path, default=ROOT / "skills" / "state.yml")
    ap.add_argument("--baseline", type=Path, default=None,
                    help="baseline state.yml; when set, --state is the candidate")
    ap.add_argument("--candidate", type=Path, action="append", default=[],
                    help="candidate state.yml (repeatable; highest pass rate wins)")
    ap.add_argument("--evals", type=Path, default=DEFAULT_EVALS)
    ap.add_argument("--out", type=Path, default=DEFAULT_RESULTS,
                    help="where the results JSON is written")
    ap.add_argument("--hillclimb", action="store_true",
                    help="write the best non-regressing candidate back to --state")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    cases = load_cases(args.evals)
    baseline = skill_state.load(args.baseline) if args.baseline else skill_state.load(args.state)
    candidates = [Path(p) for p in (args.candidate or [])]
    if not candidates and args.baseline:
        candidates = [args.state]

    payload: dict[str, Any] = {
        "evals": str(args.evals),
        "cases": len(cases),
        "baseline": _summary_only(run_evals(baseline, cases)),
        "candidates": [],
    }

    rc = 0
    accepted = baseline
    accepted_rec: dict[str, Any] | None = None
    frontier_inputs: list[dict[str, Any]] = []
    for cpath in candidates:
        cand_state = skill_state.load(cpath)
        rec = compare(baseline, cand_state, cases)
        payload["candidates"].append({"path": str(cpath), **_summary_only(rec), "verdict": rec["verdict"]})
        frontier_inputs.append({"id": str(cpath), **(rec.get("candidate") or {})})
        if rec["verdict"] == "keep" and (accepted_rec is None or
                                         (rec["candidate"]["pass_rate"] > accepted_rec["candidate"]["pass_rate"])):
            accepted, accepted_rec = cand_state, rec
    if accepted_rec is None and candidates:
        accepted, accepted_rec = gate(baseline, skill_state.load(candidates[0]), cases)
        rc = 1
    if accepted_rec is None:
        # No candidate: score the current skill and record it so the notebook shows a pass rate.
        ev = run_evals(baseline, cases)
        accepted_rec = {
            "verdict": "keep",
            "baseline": _summary_only(ev),
            "candidate": _summary_only(ev),
            "regressions": [],
            "gains": [],
            "restored": [],
        }

    if accepted_rec is not None:
        record_evals(accepted, accepted_rec)
    payload["accepted"] = _summary_only(run_evals(accepted, cases))
    payload["verdict"] = accepted_rec.get("verdict") if accepted_rec else "keep"
    payload["pareto_frontier"] = pareto_frontier(frontier_inputs) if frontier_inputs else []
    payload["regressions"] = list((accepted_rec or {}).get("regressions") or [])
    payload["restored"] = list((accepted_rec or {}).get("restored") or [])

    if args.hillclimb:
        skill_state.save(args.state, accepted)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"accepted {payload['accepted']['passed']}/{payload['accepted']['total']} "
              f"({payload['accepted']['pass_rate']:.0%}) verdict={payload['verdict']}")
        for case_id in payload["regressions"]:
            print(f"  regression: {case_id}")
        for item in payload["restored"]:
            print(f"  restored {item['kind']} [{item['zone']}]: {item['text'][:90]}")
        print(f"results -> {args.out}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
