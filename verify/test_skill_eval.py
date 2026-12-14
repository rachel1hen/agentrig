"""Tests for the skill eval harness (no API key, no engine, no network).

Run: python verify/test_skill_eval.py
"""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import skill_eval  # noqa: E402
import skill_state  # noqa: E402

SOCKET_RULE = "Mount props on a positive +Z limb socket so the weapon tail points away from the torso."
GROUND_RULE = "Keep the lowest vertex at min_z = 0 so both soles rest on the ground plane."
FLOATING_FORBIDDEN = "floating feet are acceptable for stylized assets"

BASE_STATE = {
    "version": 2,
    "run": 3,
    "skeleton_archetypes": {
        "biped": {
            "rig_mode": "skinned",
            "clips_count": 5,
            "best_quality": 91.0,
            "verified_recipes": ["biped/v1"],
            "skeleton_rules": ["Keep the proven skinned biped skeleton and swap only outer parts."],
        }
    },
    "part_craft_rules": {
        "held_props_and_attachments": [SOCKET_RULE],
        "limbs_and_footwear": [GROUND_RULE],
    },
    "lessons": ["[biped/v1 socket] use positive socket at.z for props"],
}

CASES = [
    {
        "id": "socket",
        "prompt": "Build a knight with a greatsword in the right hand.",
        "rig_family": "biped",
        "tags": ["biped", "sockets"],
        "must_include": ["socket", "positive"],
    },
    {
        "id": "grounding",
        "prompt": "Build a grounded biped.",
        "rig_family": "biped",
        "tags": ["biped", "grounding"],
        "must_include": ["min_z", "ground"],
        "must_exclude": ["floating feet"],
    },
]


def test_scoring_required_and_forbidden() -> None:
    res = skill_eval.score_case(BASE_STATE, CASES[0])
    assert res["pass"], res
    assert res["missing"] == [] and res["forbidden"] == []

    bare = {"version": 2, "lessons": [], "part_craft_rules": {}, "skeleton_archetypes": {}}
    res = skill_eval.score_case(bare, CASES[0])
    assert not res["pass"]
    assert "socket" in res["missing"] and "positive" in res["missing"]

    noisy = copy.deepcopy(BASE_STATE)
    noisy["lessons"].append(FLOATING_FORBIDDEN)
    res = skill_eval.score_case(noisy, CASES[1])
    assert not res["pass"] and res["forbidden"] == ["floating feet"], res


def test_run_evals_summary() -> None:
    summary = skill_eval.run_evals(BASE_STATE, CASES)
    assert summary["passed"] == 2 and summary["total"] == 2
    assert summary["pass_rate"] == 1.0
    assert summary["failures"] == []
    assert summary["context_chars"] > 0


def test_regression_detected() -> None:
    cand = copy.deepcopy(BASE_STATE)
    cand["part_craft_rules"] = {}
    cand["lessons"] = ["[biped/v1] promoted cape_width-0.9 (quality 91): cape_width=0.9"]
    rec = skill_eval.compare(BASE_STATE, cand, CASES)
    assert rec["verdict"] == "reject", rec
    assert "socket" in rec["regressions"]
    assert rec["candidate"]["pass_rate"] < rec["baseline"]["pass_rate"]
    assert rec["reasons"]


def test_gate_repaired_keeps_gain_and_restores_rule() -> None:
    cand = copy.deepcopy(BASE_STATE)
    cand["part_craft_rules"] = {"held_props_and_attachments": []}
    cand["lessons"] = [
        "[biped/v1] promoted cape_width-0.9 (quality 91): cape_width=0.9",
        "[biped/v1] New lesson: bevel every plate edge by 2 mm.",
    ]
    accepted, rec = skill_eval.gate(BASE_STATE, cand, CASES)
    assert rec["verdict"] == "keep_repaired", rec
    assert rec["restored"], rec
    assert rec["candidate"]["pass_rate"] == rec["baseline"]["pass_rate"]
    assert any("New lesson: bevel every plate edge" in l for l in accepted["lessons"])
    assert any("positive +Z limb socket" in r for r in accepted["part_craft_rules"]["held_props_and_attachments"])


def test_gate_rolls_back_on_forbidden_lesson() -> None:
    cand = copy.deepcopy(BASE_STATE)
    cand["lessons"] = list(BASE_STATE["lessons"]) + [FLOATING_FORBIDDEN]
    accepted, rec = skill_eval.gate(BASE_STATE, cand, CASES)
    assert rec["verdict"] == "rolled_back", rec
    assert FLOATING_FORBIDDEN not in accepted["lessons"]
    assert rec["candidate"]["pass_rate"] == 1.0


def test_pareto_frontier_keeps_nondominated() -> None:
    entries = [
        {"id": "small", "pass_rate": 0.9, "context_chars": 1000},
        {"id": "big", "pass_rate": 1.0, "context_chars": 1400},
        {"id": "bloated", "pass_rate": 0.9, "context_chars": 1800},
        {"id": "cheap", "pass_rate": 0.8, "context_chars": 800},
        {"id": "middling", "pass_rate": 0.85, "context_chars": 1200},
    ]
    ids = {e["id"] for e in skill_eval.pareto_frontier(entries)}
    assert ids == {"big", "cheap", "small"}, ids


def test_eval_set_covers_known_gaps() -> None:
    cases = skill_eval.load_cases(ROOT / "skills" / "evals" / "evals.json")
    state = skill_state.load(ROOT / "skills" / "state.yml")
    summary = skill_eval.run_evals(state, cases)
    assert summary["total"] >= 10
    # At most one case may stay a declared gap; a new failure must be declared, not hidden.
    assert summary["passed"] >= summary["total"] - 1, summary
    assert summary["known_gaps"] == summary["failures"], summary


def test_cli_hillclimb_and_invalid_set() -> None:
    cand = copy.deepcopy(BASE_STATE)
    cand["lessons"] = [FLOATING_FORBIDDEN]
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        base_p, cand_p, out_p = td_path / "base.yml", td_path / "cand.yml", td_path / "results.json"
        skill_state.save(base_p, BASE_STATE, force=True)
        skill_state.save(cand_p, cand, force=True)
        with redirect_stdout(io.StringIO()):
            rc = skill_eval.main([
                "--state", str(cand_p), "--baseline", str(base_p),
                "--evals", str(ROOT / "skills" / "evals" / "evals.json"),
                "--out", str(out_p), "--hillclimb",
            ])
        assert rc in (0, 1)
        payload = json.loads(out_p.read_text(encoding="utf-8"))
        assert "accepted" in payload and "pareto_frontier" in payload

        bad = td_path / "bad.json"
        bad.write_text(json.dumps({"cases": [{"id": "x"}]}), encoding="utf-8")
        try:
            skill_eval.load_cases(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("eval case without checks must be rejected")


def main() -> int:
    tests = [
        test_scoring_required_and_forbidden,
        test_run_evals_summary,
        test_regression_detected,
        test_gate_repaired_keeps_gain_and_restores_rule,
        test_gate_rolls_back_on_forbidden_lesson,
        test_pareto_frontier_keeps_nondominated,
        test_eval_set_covers_known_gaps,
        test_cli_hillclimb_and_invalid_set,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
