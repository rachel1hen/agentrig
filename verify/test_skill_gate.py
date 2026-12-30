#!/usr/bin/env python3
"""The core SKILL.md may only be rewritten by the loop after an A/B eval shows no regression.
Offline. Run: python3 verify/test_skill_gate.py"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import skill_eval  # noqa: E402
import skill_state as ss  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def _fake_repo() -> Path:
    tmp = Path(tempfile.mkdtemp())
    shutil.copytree(ROOT / "docs" / "agentrig", tmp / "docs" / "agentrig")
    return tmp


def _sync_with_block(repo: Path, block_text: str) -> tuple[bool, dict, str, str]:
    """Run the real sync_skill_doc with the evolved block replaced by block_text."""
    doc = repo / ss.SKILL_DOC_REL
    before = doc.read_text(encoding="utf-8")
    state: dict = {}
    saved = ss.render_evolved_skill_section
    ss.render_evolved_skill_section = lambda _state: block_text
    try:
        ss.sync_skill_doc(state, repo_root=repo)
    finally:
        ss.render_evolved_skill_section = saved
    return doc.read_text(encoding="utf-8") != before, state, before, doc.read_text(encoding="utf-8")


def test_harmless_edit_is_applied() -> None:
    repo = _fake_repo()
    changed, state, _before, after = _sync_with_block(repo, "## Evolved field notes\n- Keep trunk taper between 0.6 and 0.8.")
    gate = state.get("skill_gate") or {}
    check("a harmless evolved block is written", changed and "Keep trunk taper" in after, str(gate))
    check("the gate decision is recorded", gate.get("apply") is True and gate.get("verdict") in ("NEUTRAL", "PROMOTE"), str(gate))
    mirror = (repo / ss.CLAUDE_SKILL_REL).read_text(encoding="utf-8")
    check("the mirror receives the accepted text", "Keep trunk taper" in mirror)


def test_regressive_edit_is_rejected() -> None:
    repo = _fake_repo()
    # MESHY_API_KEY is a forbidden term in the eval set (hosted 3D API): this edit regresses a case.
    changed, state, before, after = _sync_with_block(repo, "## Evolved field notes\n- Set MESHY_API_KEY and call the hosted API.")
    gate = state.get("skill_gate") or {}
    check("an edit that fails an eval case is NOT written", not changed and after == before, str(gate))
    check("the rejection is recorded with the regressed case",
          gate.get("apply") is False and gate.get("verdict") == "REGRESSION" and bool(gate.get("regressed_cases")), str(gate))
    hist = state.get("eval_history") or []
    check("eval_history logs the rejected edit", bool(hist) and hist[-1].get("regression_detected") is True, str(hist))
    mirror = repo / ss.CLAUDE_SKILL_REL
    check("the mirror does not receive the rejected text",
          mirror.is_file() and "MESHY_API_KEY and call" not in mirror.read_text(encoding="utf-8"))


def test_bloating_edit_is_rejected() -> None:
    repo = _fake_repo()
    changed, state, _before, _after = _sync_with_block(repo, "## Evolved field notes\n" + ("- padding lesson text\n" * 4000))
    gate = state.get("skill_gate") or {}
    check("an edit that blows the token budget is NOT written", not changed and gate.get("apply") is False, str(gate))


def test_crashing_eval_is_not_a_pass() -> None:
    repo = _fake_repo()
    saved = skill_eval.evaluate_skill
    skill_eval.evaluate_skill = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        changed, state, _b, _a = _sync_with_block(repo, "## Evolved field notes\n- anything")
    finally:
        skill_eval.evaluate_skill = saved
    gate = state.get("skill_gate") or {}
    check("an eval that crashes blocks the edit", not changed and gate.get("verdict") == "ERROR", str(gate))


def test_failure_lessons_dedupe_and_retract_on_pass() -> None:
    st = dict(ss.DEFAULT)
    dspec = {"subject": {"name": "Wizard", "archetype": "biped"}}
    fail1 = {
        "overall_score": 22.0,
        "passed": 5,
        "total": 5,
        "status": "fail_reference_mismatch",
        "perceived_subject": "rounded conical creature on a circular base",
        "learned_lessons": [
            "Previous attempt for Wizard scored 22.0/100 and looked like 'rounded conical creature' instead of Wizard",
            "Fix reference image mismatch: No wizard subject in generated panels",
        ],
    }
    fail2 = {
        "overall_score": 22.0,
        "passed": 5,
        "total": 5,
        "status": "fail_reference_mismatch",
        "perceived_subject": "abstract segmented artifact with wireframe overlays",
        "learned_lessons": [
            "Previous attempt for Wizard scored 22.0/100 and looked like 'abstract segmented artifact' instead of Wizard",
            "Fix reference image mismatch: no wizard figure present",
        ],
    }
    ss.record_design_spec_knowledge(st, dspec, fail1)
    ss.record_design_spec_knowledge(st, dspec, fail2)
    wiz_fails = [l for l in (st.get("lessons") or []) if "Failed <50 quality gate for Wizard" in l]
    check("repeated <50 failures replace rather than accumulate per subject", len(wiz_fails) == 1, str(wiz_fails))
    mat_rules = (st.get("part_craft_rules") or {}).get("materials_and_surface") or []
    check("raw Previous attempt echoes do not pollute part_craft_rules",
          not any("Previous attempt for Wizard" in r for r in mat_rules), str(mat_rules))
    ss.record_design_spec_knowledge(st, dspec, {"overall_score": 84.0, "passed": 5, "total": 5, "status": "pass"})
    wiz_after_pass = [l for l in (st.get("lessons") or []) if "Wizard" in l and "<50" in l]
    check("passing >=50 retracts prior <50 failure lesson for that subject", len(wiz_after_pass) == 0, str(wiz_after_pass))


def test_reference_differences_stay_out_of_shared_rules() -> None:
    st = {**ss.DEFAULT, "lessons": ["[biped] Stage-5 silhouette watch-out: Match reference image: old hat stars"],
          "part_craft_rules": {"head_and_crown": ["Ensure silhouette: Match reference image: old hat stars"]}}
    ss.record_design_spec_knowledge(st, {"subject": {"name": "Wizard", "archetype": "biped"}}, {
        "overall_score": 91.0, "passed": 5, "total": 6, "status": "pass",
        "missed_points": [
            {"id": "reference_fidelity", "category": "silhouette", "question": "Match reference image: hat star density"},
            {"id": "ground", "category": "skeleton", "question": "Does the figure rest on the ground plane?"},
        ]})
    blob = str(st.get("lessons")) + str(st.get("part_craft_rules"))
    check("reference-photo differences are not shared rules, old ones are removed", "star" not in blob, blob)
    check("a general missed checkpoint is still learned", "rest on the ground plane" in blob, blob)


if __name__ == "__main__":
    test_harmless_edit_is_applied()
    test_regressive_edit_is_rejected()
    test_bloating_edit_is_rejected()
    test_crashing_eval_is_not_a_pass()
    test_failure_lessons_dedupe_and_retract_on_pass()
    test_reference_differences_stay_out_of_shared_rules()
    print(f"\n{'All skill gate tests passed.' if not FAILS else f'FAILED: {len(FAILS)} check(s)'}")
    sys.exit(1 if FAILS else 0)
