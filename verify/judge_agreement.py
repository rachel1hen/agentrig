#!/usr/bin/env python3
"""Agreement between the vision judge and a person, as Cohen's kappa. Stdlib only.

A canary shows the judge is not answering blindly; it does not show the judge is RIGHT.
That needs labels from a person. Workflow:

  1. Judge N renders (50 or more, including bad ones) and keep each report.json.
  2. A person answers the same questions, without seeing the judge's answers, into a JSON
     file:  {"<render-or-variant name>": {"<question id>": "yes" | "no"}, ...}
  3. python3 verify/judge_agreement.py --human labels.json --judge judge_answers.json

judge_answers.json has the same shape. Build it from judge reports with --from-report:
  python3 verify/judge_agreement.py --human labels.json --from-report name=path/report.json ...

Exit code 1 when kappa is below --min-kappa (default 0.6) or fewer than --min-items pairs
(default 50) were compared. Self-test: python3 verify/judge_agreement.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _norm(v) -> str | None:
    if isinstance(v, bool):
        return "yes" if v else "no"
    s = str(v or "").strip().lower()
    return s if s in ("yes", "no") else None


def cohen_kappa(a: list[str], b: list[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two equal, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in set(a) | set(b))
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0   # both used one label only: kappa says nothing
    return (observed - expected) / (1.0 - expected)


def answers_from_report(report: dict) -> dict[str, str]:
    """question id -> the judge's own yes/no (not whether it matched `want`). Canaries skipped."""
    out: dict[str, str] = {}
    for c in report.get("checks") or []:
        if c.get("canary") or c.get("got") is None:
            continue
        want, ok = _norm(c.get("want")), bool(c.get("ok"))
        if want is None:
            continue
        out[str(c.get("id"))] = want if ok else ("no" if want == "yes" else "yes")
    return out


def compare(human: dict, judge: dict) -> dict:
    h, j, skipped = [], [], 0
    per_q: dict[str, list[int]] = {}
    for name, answers in human.items():
        for qid, hv in (answers or {}).items():
            hn, jn = _norm(hv), _norm((judge.get(name) or {}).get(qid))
            if hn is None or jn is None:
                skipped += 1
                continue
            h.append(hn)
            j.append(jn)
            agree = per_q.setdefault(str(qid), [0, 0])
            agree[0] += int(hn == jn)
            agree[1] += 1
    if not h:
        raise ValueError("no question was answered by both the person and the judge")
    return {"pairs": len(h), "skipped": skipped,
            "agreement": round(sum(x == y for x, y in zip(h, j)) / len(h), 4),
            "kappa": round(cohen_kappa(h, j), 4),
            "judge_yes_rate": round(j.count("yes") / len(j), 4),
            "human_yes_rate": round(h.count("yes") / len(h), 4),
            "per_question": {q: {"agree": a, "of": n} for q, (a, n) in sorted(per_q.items())}}


def _self_test() -> None:
    a = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    b = ["yes"] * 20 + ["yes"] * 5 + ["no"] * 10 + ["no"] * 15
    assert abs(cohen_kappa(a, b) - 0.4) < 1e-12            # textbook table: observed 0.70, chance 0.50
    assert abs(cohen_kappa(["yes"] * 9 + ["no"], ["yes"] * 10)) < 1e-12   # 90% agreement, all chance
    rep = {"checks": [{"id": "c", "canary": True, "want": "no", "ok": True, "got": "no"},
                      {"id": "q1", "want": "yes", "ok": True, "got": "yes"},
                      {"id": "q2", "want": "no", "ok": False, "got": "yes"},
                      {"id": "q3", "want": "yes", "ok": False, "got": None}]}
    assert answers_from_report(rep) == {"q1": "yes", "q2": "yes"}
    out = compare({"r1": {"q1": "yes", "q2": "no", "q9": "yes"}}, {"r1": {"q1": "yes", "q2": "yes"}})
    assert out["pairs"] == 2 and out["skipped"] == 1 and out["agreement"] == 0.5
    assert out["per_question"]["q2"] == {"agree": 0, "of": 1}
    print("judge_agreement self-test passed")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human")
    ap.add_argument("--judge")
    ap.add_argument("--from-report", nargs="*", default=[], metavar="NAME=PATH")
    ap.add_argument("--min-kappa", type=float, default=0.6)
    ap.add_argument("--min-items", type=int, default=50)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        _self_test()
        return 0
    if not a.human or not (a.judge or a.from_report):
        ap.error("--human and one of --judge / --from-report are required")
    human = json.loads(Path(a.human).read_text(encoding="utf-8"))
    judge = json.loads(Path(a.judge).read_text(encoding="utf-8")) if a.judge else {}
    for item in a.from_report:
        name, _, path = item.partition("=")
        judge[name] = answers_from_report(json.loads(Path(path).read_text(encoding="utf-8")))
    out = compare(human, judge)
    print(json.dumps(out, indent=2))
    ok = out["pairs"] >= a.min_items and out["kappa"] >= a.min_kappa
    if not ok:
        print(f"NOT ENOUGH: need at least {a.min_items} pairs and kappa >= {a.min_kappa}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
