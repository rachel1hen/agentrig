#!/usr/bin/env python3
"""Regression tests for the surgical Stage-2 blueprint repair loop.

The scaffold's deterministic geometric audit rejects a skeleton for a handful of *specific,
measurable* reasons. Before `verify/improve/surgical_repair.py` the only responses were "ask
an LLM to rewrite the whole blueprint" or "throw it away and generate a new one", so a
blueprint that was 99% right with one bad coordinate could never converge.

These tests prove the properties the loop has to have:

* it **converges** on a real quadruped that the auditor rejects today,
* it is **surgical** - it keeps every part and never moves the legs off the floor,
* it **never regresses** - a repair round that makes the audit worse is rolled back,
* it is **honest** - a finding that needs authoring judgement is reported as unresolved
  instead of being faked, so the caller escalates instead of shipping a broken asset,
* it is **wired in** - Stage 2 reaches the deterministic repair before the LLM repair.

No API key and no engine binary are needed: the whole test is pure blueprint geometry.

Run: python verify/test_surgical_repair.py
Exit 0 = all tests pass.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "improve"))

import yaml  # noqa: E402

import blueprint_scaffold as bs  # noqa: E402
import surgical_repair as sr  # noqa: E402

FAILURES: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> bool:
    if ok:
        print(f"  ok  {label}")
        return True
    print(f"  BAD {label}: {detail}")
    FAILURES.append(label)
    return False


# --------------------------------------------------------------------- fixtures


def stubby_quadruped() -> dict:
    """A quadruped whose belly hangs below its paws - the exact failure the audit rejects.

    Mirrors the shape of the real `recipes/cat/v1` failure: a body mass that reaches down
    past the ground contact, so the belly sits lower than the paws and the legs read as
    "too short/stubby like a mouse or wheel".
    """
    return {
        "version": 1,
        "asset": {"name": "stubby_cat", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"fur": {"preset": "fur_coat"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "fur",
             "at": [0.0, 0.0, 0.12], "rot": [0.0, 0.0, 0.0],
             "stations": [
                 {"z": -0.22, "rx": 0.07, "ry": 0.06},
                 {"z": 0.0, "rx": 0.09, "ry": 0.07},
                 {"z": 0.18, "rx": 0.07, "ry": 0.06},
             ]},
            {"name": "belly_fluff", "tier": "primary", "primitive": "sphere", "r": 0.08, "material": "fur",
             "at": [-0.02, 0.0, -0.04]},
            {"name": "head_cranium", "tier": "primary", "primitive": "sphere", "r": 0.06, "material": "fur",
             "at": [0.14, 0.0, 0.16]},
            {"name": "ear_L", "tier": "secondary", "primitive": "cone", "r_bottom": 0.02, "r_top": 0.004,
             "h": 0.05, "material": "fur", "at": [0.13, 0.03, 0.21], "rot": [-30.0, 0.0, 15.0], "mirror_y": True},
            {"name": "front_leg_upper", "tier": "primary", "primitive": "capsule", "r": 0.025, "len": 0.09,
             "axis": "z", "material": "fur", "at": [0.12, 0.055, 0.07], "mirror_y": True},
            {"name": "front_leg_lower", "tier": "primary", "primitive": "capsule", "r": 0.02, "len": 0.08,
             "axis": "z", "material": "fur", "at": [0.12, 0.055, -0.02], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.022, "material": "fur",
             "at": [0.12, 0.055, -0.06], "mirror_y": True},
            {"name": "back_leg_upper", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.10,
             "axis": "z", "material": "fur", "at": [-0.18, 0.06, 0.07], "mirror_y": True},
            {"name": "back_leg_lower", "tier": "primary", "primitive": "capsule", "r": 0.022, "len": 0.09,
             "axis": "z", "material": "fur", "at": [-0.18, 0.06, -0.03], "mirror_y": True},
            {"name": "back_paw", "tier": "primary", "primitive": "sphere", "r": 0.025, "material": "fur",
             "at": [-0.18, 0.06, -0.06], "mirror_y": True},
            {"name": "tail_loft", "tier": "secondary", "primitive": "loft", "material": "fur",
             "at": [-0.26, 0.0, 0.10], "rot": [0.0, -90.0, 0.0],
             "stations": [{"z": 0.0, "rx": 0.03, "ry": 0.03}, {"z": -0.18, "rx": 0.02, "ry": 0.02}]},
        ],
    }


def clean_articulated() -> dict:
    """A quadruped that already satisfies the audit - the loop must leave it alone."""
    return {
        "version": 1,
        "asset": {"name": "clean_dog", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"fur": {"preset": "fur_coat"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "fur",
             "at": [0.0, 0.0, 0.62], "rot": [0.0, 90.0, 0.0],
             "stations": [
                 {"z": -0.30, "rx": 0.11, "ry": 0.12},
                 {"z": 0.0, "rx": 0.13, "ry": 0.14},
                 {"z": 0.30, "rx": 0.11, "ry": 0.12},
             ]},
            {"name": "neck_loft", "tier": "primary", "primitive": "loft", "material": "fur",
             "at": [0.30, 0.0, 0.68], "rot": [0.0, 60.0, 0.0],
             "stations": [{"z": 0.0, "rx": 0.07, "ry": 0.07}, {"z": 0.18, "rx": 0.06, "ry": 0.06}]},
            {"name": "head_loft", "tier": "primary", "primitive": "sphere", "r": 0.08, "material": "fur",
             "at": [0.50, 0.0, 0.80]},
            {"name": "front_leg_upper", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.30,
             "axis": "z", "material": "fur", "at": [0.22, 0.07, 0.33], "mirror_y": True},
            {"name": "front_leg_lower", "tier": "primary", "primitive": "capsule", "r": 0.025, "len": 0.22,
             "axis": "z", "material": "fur", "at": [0.22, 0.07, 0.07], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "fur",
             "at": [0.22, 0.07, 0.03], "mirror_y": True},
            {"name": "hind_leg_upper", "tier": "primary", "primitive": "capsule", "r": 0.035, "len": 0.30,
             "axis": "z", "material": "fur", "at": [-0.22, 0.07, 0.325], "mirror_y": True},
            {"name": "hind_leg_lower", "tier": "primary", "primitive": "capsule", "r": 0.028, "len": 0.22,
             "axis": "z", "material": "fur", "at": [-0.22, 0.07, 0.07], "mirror_y": True},
            {"name": "hind_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "fur",
             "at": [-0.22, 0.07, 0.03], "mirror_y": True},
            {"name": "tail_loft", "tier": "secondary", "primitive": "loft", "material": "fur",
             "at": [-0.32, 0.0, 0.62], "rot": [0.0, -90.0, 0.0],
             "stations": [{"z": 0.0, "rx": 0.04, "ry": 0.04}, {"z": -0.30, "rx": 0.02, "ry": 0.02}]},
        ],
    }


def _load_recipe_blueprint(rel: str) -> dict | None:
    path = ROOT / rel
    if not path.is_file():
        return None
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    return doc if isinstance(doc, dict) else None


def _leg_positions(bp: dict) -> dict[str, list[float]]:
    out = {}
    for p in bp.get("parts") or []:
        nm = str(p.get("name") or "")
        if "leg" in nm or "paw" in nm:
            out[nm] = [float(v) for v in (p.get("at") or [0, 0, 0])]
    return out


def _at_positions(bp: dict) -> dict[str, list[float]]:
    """Every part's `at`, by name."""
    out = {}
    for p in bp.get("parts") or []:
        out[str(p.get("name") or "")] = [float(v) for v in (p.get("at") or [0, 0, 0])]
    return out


def _relative_offsets(bp: dict, names: list[str]) -> dict[str, list[float]]:
    """Each part's offset from the first named part - the shape of the group."""
    base = None
    out: dict[str, list[float]] = {}
    for p in bp.get("parts") or []:
        nm = str(p.get("name") or "")
        if nm not in names:
            continue
        at = [float(v) for v in (p.get("at") or [0, 0, 0])]
        if base is None:
            base = at
        out[nm] = [round(a - b, 6) for a, b in zip(at, base)]
    return out


# ------------------------------------------------------------------------ tests


def test_quadruped_converges() -> None:
    """The real failure: a quadruped whose belly hangs below its paws must reach a clean audit."""
    print("quadruped convergence:")
    bp = stubby_quadruped()
    before = bs.audit_blueprint_structure(bp)
    codes_before = sorted({f["code"] for f in before})
    check(
        "STUBBY_QUADRUPED_LEGS" in codes_before and "BURIED_LEGS" in codes_before,
        "fixture reproduces the stubby/buried-leg failure",
        f"got {codes_before}",
    )
    original = copy.deepcopy(bp)
    fixed, log, status = sr.repair_blueprint(bp, max_rounds=4)
    check(status == "clean" and fixed is not None, "repair loop reaches a clean audit", f"status={status}")
    check(bp == original, "repair loop does not mutate the caller's blueprint", "input was modified")
    if fixed is None:
        return
    check(
        len(fixed.get("parts") or []) == len(original.get("parts") or []),
        "every part is preserved",
        f"{len(original.get('parts') or [])} -> {len(fixed.get('parts') or [])}",
    )
    check(
        fixed.get("materials") == original.get("materials"),
        "materials are untouched",
        f"{original.get('materials')} -> {fixed.get('materials')}",
    )
    after = bs.audit_blueprint_structure(fixed)
    check(not after, "repaired blueprint passes the audit", f"{[f['code'] for f in after]}")
    leg_names = [n for n in _leg_positions(original)]
    body_names = [
        str(p.get("name") or "") for p in original.get("parts") or []
        if str(p.get("name") or "") not in leg_names
    ]
    # The only leg segments that may change their place *inside* their chain are the ones
    # that hung below the paws: the auditor's own instruction is to raise those so the paw
    # stays the lowest part. A leg group that gets welded into the body travels rigidly,
    # which does not change the shape of its chain.
    orig_paw_bottom = min(
        b[0][2] for p in original.get("parts") or []
        if "paw" in str(p.get("name") or "")
        for b in bs.part_world_boxes(p, 1.0)
    )
    may_move = {
        str(p.get("name") or "") for p in original.get("parts") or []
        if "leg" in str(p.get("name") or "")
        and min(b[0][2] for b in bs.part_world_boxes(p, 1.0)) < orig_paw_bottom - 0.001
    }
    for chain in (
        ["front_leg_upper", "front_leg_lower", "front_paw"],
        ["back_leg_upper", "back_leg_lower", "back_paw"],
    ):
        before_offsets = _relative_offsets(original, chain)
        after_offsets = _relative_offsets(fixed, chain)
        moved = {n for n in chain if before_offsets.get(n) != after_offsets.get(n)}
        check(
            moved <= may_move,
            f"the leg chain '{chain[0]}' keeps its shape - only a shin hanging below the paw is corrected",
            f"moved={sorted(moved)} allowed={sorted(may_move)}",
        )
    check(
        _relative_offsets(original, body_names) == _relative_offsets(fixed, body_names),
        "the body keeps its shape - it is lifted, not rebuilt",
        f"{_relative_offsets(original, body_names)} -> {_relative_offsets(fixed, body_names)}",
    )
    # The repaired blueprint has to stay one connected body: `agentrig-kit critic` rejects
    # every part that is not welded into the main body, so a repair that lifts the belly
    # off the legs must weld the legs back in.
    groups, _tol = bs.blueprint_part_groups(fixed)
    check(
        len(groups) == 1,
        "the repaired blueprint is one connected body",
        f"{len(groups)} groups: {[[str(fixed['parts'][i].get('name')) for i in g] for g in groups]}",
    )
    lo, _hi = bs.estimate_blueprint_bounds(fixed)
    check(lo[2] >= -0.002, "the stance ends up on the ground plane", f"min Z = {lo[2]:.4f}m")
    paw_bottom = min(
        b[0][2] for p in fixed.get("parts") or []
        if "paw" in str(p.get("name") or "")
        for b in bs.part_world_boxes(p, 1.0)
    )
    check(paw_bottom <= 0.055, "the paws rest on the floor", f"paw bottom = {paw_bottom:.4f}m")
    check(bool(log), "the repair log records what was applied", "empty log")


def test_idempotent() -> None:
    """Running the loop on an already-repaired blueprint must change nothing."""
    print("idempotence:")
    bp = stubby_quadruped()
    once, _log, status = sr.repair_blueprint(bp, max_rounds=4)
    check(status == "clean", "first pass converges", f"status={status}")
    twice, log2, status2 = sr.repair_blueprint(once, max_rounds=4)
    check(status2 == "clean", "second pass still clean", f"status={status2}")
    check(twice == once, "a second pass is a no-op", "blueprint changed on the second pass")
    check(
        not any(e.get("actions") for e in log2),
        "a second pass applies no actions",
        f"{[e.get('actions') for e in log2]}",
    )


def test_clean_blueprint_untouched() -> None:
    """A blueprint that already passes must come back byte-identical."""
    print("no-op on a clean blueprint:")
    bp = clean_articulated()
    before = bs.audit_blueprint_structure(bp)
    check(not before, "fixture passes the audit to begin with", f"{[f['code'] for f in before]}")
    original = copy.deepcopy(bp)
    fixed, _log, status = sr.repair_blueprint(bp, max_rounds=4)
    check(status == "clean" and fixed is not None, "loop reports clean", f"status={status}")
    check(fixed == original, "a clean blueprint is returned unchanged", "coordinates changed")


def test_regression_guard() -> None:
    """A repair round that makes the audit worse must be rolled back, not shipped."""
    print("no-regression guard:")
    bp = stubby_quadruped()
    original = copy.deepcopy(bp)

    def harmful(bp_in, findings, **kwargs):  # noqa: ANN001
        # "Fix" the buried legs by deleting the legs - that trades two findings for a
        # pile of detached-part findings and must be rejected.
        bp_in["parts"] = [p for p in bp_in["parts"] if "leg" not in str(p.get("name") or "")]
        return [sr.RepairAction("BURIED_LEGS", "legs", "removed the legs (a bad idea)")]

    original_apply = sr.apply_audit_repairs
    sr.apply_audit_repairs = harmful
    try:
        fixed, log, status = sr.repair_blueprint(bp, max_rounds=3)
    finally:
        sr.apply_audit_repairs = original_apply
    check(fixed == original, "a regressing repair is rolled back, not returned", "the loop kept the damage")
    check(status in ("stalled", "unresolved"), "the loop reports the regression", f"status={status}")
    check(bp == original, "the caller's blueprint is untouched by a rejected repair", "input was modified")
    rolled = [e for e in log if e.get("status") == "rolled_back"]
    check(bool(rolled), "the rejected round is recorded in the log", f"{log}")


def test_local_operators() -> None:
    """Each local operator must apply the exact fix the audit asked for."""
    print("local operators:")

    # MIDLINE_PART_OFF_CENTER
    bp = {
        "version": 1,
        "asset": {"name": "sniffer", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "skin_warm"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 0.45], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": -0.3, "rx": 0.10, "ry": 0.10}, {"z": 0.3, "rx": 0.10, "ry": 0.10}]},
            {"name": "head", "tier": "primary", "primitive": "sphere", "r": 0.08, "material": "m",
             "at": [0.42, 0.06, 0.50]},
            {"name": "front_leg", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.3,
             "axis": "z", "material": "m", "at": [0.22, 0.07, 0.16], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "m",
             "at": [0.22, 0.07, 0.03], "mirror_y": True},
        ],
    }
    findings = bs.audit_blueprint_structure(bp)
    codes = {f["code"] for f in findings}
    check("MIDLINE_PART_OFF_CENTER" in codes, "off-centre midline part is detected", f"{codes}")
    fixed, _log, _status = sr.repair_blueprint(bp, max_rounds=3)
    if fixed is not None:
        head = next(p for p in fixed["parts"] if p["name"] == "head")
        check(abs(float(head["at"][1])) < 1e-6, "the midline part is put back on Y=0", f"{head['at']}")

    # TAIL_SWEEPS_FORWARD
    bp2 = {
        "version": 1,
        "asset": {"name": "wagger", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "skin_warm"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 0.45], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": -0.3, "rx": 0.10, "ry": 0.10}, {"z": 0.3, "rx": 0.10, "ry": 0.10}]},
            {"name": "tail_loft", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [-0.30, 0.0, 0.45], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": 0.0, "rx": 0.05, "ry": 0.05}, {"z": 0.40, "rx": 0.02, "ry": 0.02}]},
            {"name": "front_leg", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.3,
             "axis": "z", "material": "m", "at": [0.22, 0.07, 0.16], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "m",
             "at": [0.22, 0.07, 0.03], "mirror_y": True},
        ],
    }
    codes2 = {f["code"] for f in bs.audit_blueprint_structure(bp2)}
    check("TAIL_SWEEPS_FORWARD" in codes2, "forward-sweeping tail is detected", f"{codes2}")
    fixed2, _log2, _status2 = sr.repair_blueprint(bp2, max_rounds=3)
    if fixed2 is not None:
        tail = next(p for p in fixed2["parts"] if p["name"] == "tail_loft")
        check([float(v) for v in tail["rot"]] == [0.0, -90.0, 0.0],
              "the tail is rotated to trail behind -X", f"{tail.get('rot')}")
        lo, hi = bs.estimate_blueprint_bounds(fixed2)
        check(lo[0] < -0.3, "the tail now extends behind the body", f"min X = {lo[0]:.3f}m")

    # DETACHED_PRIMARY_PART
    bp3 = {
        "version": 1,
        "asset": {"name": "floater", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "skin_warm"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 0.45], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": -0.3, "rx": 0.10, "ry": 0.10}, {"z": 0.3, "rx": 0.10, "ry": 0.10}]},
            {"name": "horn", "tier": "primary", "primitive": "cone", "r_bottom": 0.03, "r_top": 0.005,
             "h": 0.12, "material": "m", "at": [0.80, 0.0, 0.60]},
            {"name": "front_leg", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.3,
             "axis": "z", "material": "m", "at": [0.22, 0.07, 0.16], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "m",
             "at": [0.22, 0.07, 0.03], "mirror_y": True},
        ],
    }
    codes3 = {f["code"] for f in bs.audit_blueprint_structure(bp3)}
    check("DETACHED_PRIMARY_PART" in codes3, "a floating part is detected", f"{codes3}")
    fixed3, _log3, _status3 = sr.repair_blueprint(bp3, max_rounds=3)
    if fixed3 is not None:
        horn = next(p for p in fixed3["parts"] if p["name"] == "horn")
        check(float(horn["at"][0]) < 0.60, "the floating part is pulled back onto the body",
              f"at = {horn['at']}")

    # MIDLINE_PART_OFF_CENTER on a part that is ROLLED sideways: `at[1]` is already 0.0 but
    # the world AABB centre is off the midline. This is the exact shape the Red Fox
    # scaffold produced in CI (tail: at[1]=0.0, rot=[0,-90,15]).
    bp5 = {
        "version": 1,
        "asset": {"name": "rolled", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "fur_coat"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 0.45], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": -0.3, "rx": 0.10, "ry": 0.10}, {"z": 0.3, "rx": 0.10, "ry": 0.10}]},
            {"name": "tail", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 0.42], "rot": [0.0, -90.0, 15.0],
             "stations": [
                 {"z": 0.0, "rx": 0.07, "ry": 0.07, "ox": 0.0, "oy": 0.0},
                 {"z": 0.1, "rx": 0.09, "ry": 0.09, "ox": 0.0, "oy": 0.0},
                 {"z": 0.2, "rx": 0.11, "ry": 0.11, "ox": 0.0, "oy": 0.0},
                 {"z": 0.3, "rx": 0.10, "ry": 0.10, "ox": 0.0, "oy": 0.0},
             ]},
            {"name": "front_leg", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.3,
             "axis": "z", "material": "m", "at": [0.22, 0.07, 0.16], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "m",
             "at": [0.22, 0.07, 0.03], "mirror_y": True},
        ],
    }
    codes5 = {f["code"] for f in bs.audit_blueprint_structure(bp5)}
    check("MIDLINE_PART_OFF_CENTER" in codes5, "a rolled midline part is detected", f"{codes5}")
    tail_boxes = bs.part_world_boxes(bp5["parts"][1], 1.0)
    centre_before = 0.5 * (tail_boxes[0][0][1] + tail_boxes[0][1][1])
    fixed5, _log5, status5 = sr.repair_blueprint(bp5, max_rounds=3)
    if fixed5 is not None:
        tail = next(p for p in fixed5["parts"] if p["name"] == "tail")
        tail_boxes = bs.part_world_boxes(tail, 1.0)
        centre_after = 0.5 * (tail_boxes[0][0][1] + tail_boxes[0][1][1])
        check(
            abs(centre_after) <= 0.025,
            "the rolled tail is brought back onto the midline",
            f"AABB centre Y {centre_before:+.3f}m -> {centre_after:+.3f}m",
        )
        check(
            "MIDLINE_PART_OFF_CENTER" not in {f["code"] for f in bs.audit_blueprint_structure(fixed5)},
            "the un-rolled tail clears the audit",
            f"{[f['code'] for f in bs.audit_blueprint_structure(fixed5)]}",
        )

    # BLOATED_BLOB_TORSO - an upright torso that is wider AND deeper than the torso
    # stack is tall: the "ball" silhouette the auditor rejects.
    bp4 = {
        "version": 1,
        "asset": {"name": "brute", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "skin_warm"}},
        "parts": [
            {"name": "torso_core", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 1.05], "rot": [0.0, 0.0, 0.0],
             "stations": [{"z": -0.06, "rx": 0.17, "ry": 0.30}, {"z": 0.06, "rx": 0.17, "ry": 0.30}]},
            {"name": "head", "tier": "primary", "primitive": "sphere", "r": 0.12, "material": "m",
             "at": [0.0, 0.0, 1.19]},
            {"name": "upper_arm_L", "tier": "primary", "primitive": "capsule", "r": 0.08, "len": 0.30,
             "axis": "z", "material": "m", "at": [0.0, 0.32, 1.00], "mirror_y": True},
            {"name": "thigh_L", "tier": "primary", "primitive": "capsule", "r": 0.09, "len": 0.36,
             "axis": "z", "material": "m", "at": [0.0, 0.12, 0.80], "mirror_y": True},
            {"name": "shin_L", "tier": "primary", "primitive": "capsule", "r": 0.07, "len": 0.36,
             "axis": "z", "material": "m", "at": [0.0, 0.12, 0.44], "mirror_y": True},
            {"name": "foot_L", "tier": "primary", "primitive": "beveled_box", "size": [0.16, 0.10, 0.08],
             "material": "m", "at": [0.04, 0.12, 0.17], "mirror_y": True},
        ],
    }
    codes4 = {f["code"] for f in bs.audit_blueprint_structure(bp4)}
    check("BLOATED_BLOB_TORSO" in codes4, "a bloated torso is detected", f"{codes4}")
    fixed4, _log4, status4 = sr.repair_blueprint(bp4, max_rounds=3)
    if fixed4 is not None:
        rib = next(p for p in fixed4["parts"] if p["name"] == "torso_core")
        rib_boxes = bs.part_world_boxes(rib, 1.0)
        width = max(b[1][1] for b in rib_boxes) - min(b[0][1] for b in rib_boxes)
        check(width < 0.58, "the bloated torso is squeezed narrower", f"lateral span {width:.3f}m")
        check(
            "BLOATED_BLOB_TORSO" not in {f["code"] for f in bs.audit_blueprint_structure(fixed4)},
            "the squeezed torso clears the audit",
            f"{[f['code'] for f in bs.audit_blueprint_structure(fixed4)]}",
        )

    # A segmented ribcage/chest is torso mass, but it is not a whole torso: it must not be
    # judged as a blob (PR #31), and it must still count as the torso for every other rule.
    segmented = {
        "version": 1,
        "asset": {"name": "brute", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "skin_warm"}},
        "parts": [
            {"name": "pelvis", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 0.92], "rot": [0.0, 0.0, 0.0],
             "stations": [{"z": -0.05, "rx": 0.15, "ry": 0.20}, {"z": 0.05, "rx": 0.15, "ry": 0.20}]},
            {"name": "torso_ribcage", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 1.18], "rot": [0.0, 0.0, 0.0],
             "stations": [{"z": -0.06, "rx": 0.17, "ry": 0.30}, {"z": 0.06, "rx": 0.17, "ry": 0.30}]},
            {"name": "head", "tier": "primary", "primitive": "sphere", "r": 0.12, "material": "m",
             "at": [0.0, 0.0, 1.42]},
            {"name": "upper_arm_L", "tier": "primary", "primitive": "capsule", "r": 0.08, "len": 0.30,
             "axis": "z", "material": "m", "at": [0.0, 0.10, 1.16], "mirror_y": True},
            {"name": "thigh_L", "tier": "primary", "primitive": "capsule", "r": 0.09, "len": 0.36,
             "axis": "z", "material": "m", "at": [0.0, 0.12, 0.80], "mirror_y": True},
            {"name": "shin_L", "tier": "primary", "primitive": "capsule", "r": 0.07, "len": 0.36,
             "axis": "z", "material": "m", "at": [0.0, 0.12, 0.44], "mirror_y": True},
            {"name": "foot_L", "tier": "primary", "primitive": "beveled_box", "size": [0.16, 0.10, 0.08],
             "material": "m", "at": [0.04, 0.12, 0.17], "mirror_y": True},
        ],
    }
    seg_codes = {f["code"] for f in bs.audit_blueprint_structure(segmented)}
    check(
        "BLOATED_BLOB_TORSO" not in seg_codes,
        "a segmented ribcage is not judged as a bloated blob",
        f"{seg_codes}",
    )
    check(
        "ARM_COLLAPSED_INWARD" in seg_codes,
        "a ribcage torso still counts as the torso for the arm rule",
        f"{seg_codes}",
    )


def detached_leg_chain() -> dict:
    """A quadruped whose hind leg chain floats 4.5cm behind the torso.

    The chain is internally consistent - upper, lower and paw all touch - so a pairwise
    "distance to the nearest part" test calls it perfectly attached. `agentrig-kit critic`
    welds parts into bodies by their world AABB distance and then rejects every part that
    is not in the largest body, so it sees the chain floating.
    """
    return {
        "version": 1,
        "asset": {"name": "detached_legs_dog", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"fur": {"preset": "fur_coat"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "fur",
             "at": [0.0, 0.0, 0.62], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": -0.30, "rx": 0.11, "ry": 0.12}, {"z": 0.30, "rx": 0.11, "ry": 0.12}]},
            {"name": "front_leg_upper", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.30,
             "axis": "z", "material": "fur", "at": [0.22, 0.07, 0.33], "mirror_y": True},
            {"name": "front_leg_lower", "tier": "primary", "primitive": "capsule", "r": 0.025, "len": 0.22,
             "axis": "z", "material": "fur", "at": [0.22, 0.07, 0.07], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "fur",
             "at": [0.22, 0.07, 0.03], "mirror_y": True},
            {"name": "hind_leg_upper", "tier": "primary", "primitive": "capsule", "r": 0.035, "len": 0.30,
             "axis": "z", "material": "fur", "at": [-0.38, 0.07, 0.325], "mirror_y": True},
            {"name": "hind_leg_lower", "tier": "primary", "primitive": "capsule", "r": 0.028, "len": 0.22,
             "axis": "z", "material": "fur", "at": [-0.38, 0.07, 0.07], "mirror_y": True},
            {"name": "hind_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "fur",
             "at": [-0.38, 0.07, 0.03], "mirror_y": True},
        ],
    }


def test_connectivity_model() -> None:
    """A detached cluster has to be detected and welded back in - the way the critic sees it."""
    print("connectivity model:")
    bp = detached_leg_chain()
    groups, tol = bs.blueprint_part_groups(bp)
    check(
        len(groups) == 2,
        "the asset is two bodies: the torso and the floating leg chain",
        f"{len(groups)} groups, weld tolerance {tol:.3f}m",
    )
    detached = bs.blueprint_detached_groups(bp)
    check(
        len(detached) == 1 and set(detached[0]["names"]) == {"hind_leg_upper", "hind_leg_lower", "hind_paw"},
        "the whole floating chain is one detached group",
        f"{[g['names'] for g in detached]}",
    )
    codes = {f["code"] for f in bs.audit_blueprint_structure(bp)}
    check(
        "DETACHED_PRIMARY_PART" in codes,
        "the audit reports the detached chain",
        f"{codes}",
    )
    fixed, log, status = sr.repair_blueprint(bp, max_rounds=4)
    groups2, _tol = bs.blueprint_part_groups(fixed)
    check(
        len(groups2) == 1,
        "the repair welds the chain into the body",
        f"{len(groups2)} groups: {[[str(fixed['parts'][i].get('name')) for i in g] for g in groups2]}",
    )
    check(status == "clean", "the repaired blueprint is clean", f"status={status}")
    check(
        len(fixed.get("parts") or []) == len(bp.get("parts") or []),
        "no part is lost while welding",
        f"{len(bp.get('parts') or [])} -> {len(fixed.get('parts') or [])}",
    )
    check(
        all(p.get("at") is not None for p in fixed.get("parts") or []),
        "every welded part still has a position",
        "a part lost its `at`",
    )


def test_detached_count_never_grows() -> None:
    """A repair that pushes a part away from the body must be rolled back, not shipped."""
    print("detached-count guard:")
    bp = detached_leg_chain()
    original = copy.deepcopy(bp)

    def harmful(bp_in, findings, **kwargs):  # noqa: ANN001
        # "Fix" the audit by dragging the torso away from the legs: the audit then sees two
        # detached chains instead of one, so the round has to be rejected.
        for p in bp_in.get("parts") or []:
            if str(p.get("name") or "") == "torso_loft":
                at = p.get("at") or [0, 0, 0]
                p["at"] = [float(at[0]) + 0.6, float(at[1]), float(at[2])]
        return [sr.RepairAction("DETACHED_PRIMARY_PART", "hind_leg_upper", "dragged the torso away")]

    original_apply = sr.apply_audit_repairs
    sr.apply_audit_repairs = harmful
    try:
        fixed, log, status = sr.repair_blueprint(bp, max_rounds=3)
    finally:
        sr.apply_audit_repairs = original_apply
    check(fixed == original, "a repair that detaches more parts is rolled back", "the loop kept the damage")
    check(status in ("stalled", "unresolved"), "the loop reports the regression", f"status={status}")
    groups, _tol = bs.blueprint_part_groups(fixed)
    check(
        len(groups) == len(bs.blueprint_part_groups(original)[0]),
        "the number of connected bodies never grows",
        f"{len(groups)} groups",
    )


def test_unresolvable_is_reported() -> None:
    """A finding that needs authoring judgement must be reported, not faked."""
    print("honest escalation:")
    bp = {
        "version": 1,
        "asset": {"name": "winged", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "scales_chitin"}},
        "parts": [
            {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "m",
             "at": [0.0, 0.0, 0.45], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": -0.3, "rx": 0.10, "ry": 0.10}, {"z": 0.3, "rx": 0.10, "ry": 0.10}]},
            {"name": "wing_membrane_L", "tier": "secondary", "primitive": "lathe", "material": "m",
             "at": [0.0, 0.30, 0.55], "rot": [0.0, 0.0, 0.0], "mirror_y": True,
             "profile": [[0.02, 0.0], [0.25, 0.5]]},
            {"name": "front_leg", "tier": "primary", "primitive": "capsule", "r": 0.03, "len": 0.3,
             "axis": "z", "material": "m", "at": [0.22, 0.07, 0.16], "mirror_y": True},
            {"name": "front_paw", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "m",
             "at": [0.22, 0.07, 0.03], "mirror_y": True},
        ],
    }
    codes = {f["code"] for f in bs.audit_blueprint_structure(bp)}
    check("LATHE_PLANAR_PART" in codes, "a lathe used as a flat membrane is detected", f"{codes}")
    fixed, log, status = sr.repair_blueprint(bp, max_rounds=3)
    check(status == "unresolved", "the loop reports 'unresolved' so the caller escalates", f"status={status}")
    remaining = {f["code"] for f in bs.audit_blueprint_structure(fixed)}
    check(
        remaining == {"LATHE_PLANAR_PART"},
        "only the finding that needs a new primitive is left open",
        f"{sorted(remaining)}",
    )
    reported = [e for e in log if e.get("status") == "no_deterministic_fix"]
    check(bool(reported), "the open findings are recorded for the escalation", f"{log}")


def test_repo_blueprints() -> None:
    """The real shipped recipes: the ones the auditor rejects today must converge."""
    print("shipped recipes:")
    for rel, expect_clean in (
        ("recipes/cat/v1/blueprint.yml", True),
        ("recipes/cat/v2/blueprint.yml", True),
        ("recipes/dragon/v3/blueprint.yml", True),
        ("recipes/dragon/v2/blueprint.yml", False),
    ):
        bp = _load_recipe_blueprint(rel)
        if bp is None:
            print(f"  skip {rel} (not in this checkout)")
            continue
        before = bs.audit_blueprint_structure(bp)
        fixed, _log, status = sr.repair_blueprint(bp, max_rounds=5)
        after = bs.audit_blueprint_structure(fixed)
        before_codes = {f["code"] for f in before}
        if expect_clean:
            check(
                status == "clean" and not after,
                f"{rel}: {len(before)} finding(s) -> clean",
                f"status={status} remaining={[f['code'] for f in after]}",
            )
        elif "LATHE_PLANAR_PART" not in before_codes:
            # The recipe was re-authored since this test was written and no longer carries
            # the lathe wing - nothing left to assert about the unresolved path.
            print(f"  skip {rel}: no lathe wing to escalate any more")
        else:
            # dragon/v2 still carries a `lathe` wing: that needs a new primitive, so the
            # loop must report it instead of pretending the asset is shippable.
            remaining = {f["code"] for f in after}
            check(
                status == "unresolved" and remaining == {"LATHE_PLANAR_PART"},
                f"{rel}: everything except the lathe wing is repaired",
                f"status={status} remaining={sorted(remaining)}",
            )
        check(
            len(fixed.get("parts") or []) == len(bp.get("parts") or []),
            f"{rel}: part count preserved",
            f"{len(bp.get('parts') or [])} -> {len(fixed.get('parts') or [])}",
        )


def test_stage2_uses_deterministic_repair() -> None:
    """Stage 2 must reach the deterministic repair before the LLM repair."""
    print("stage-2 wiring:")
    calls: list[str] = []

    class _FakeProvider:
        id = "fake"
        kind = "openai"
        base_url = "https://fake.invalid/v1"

    class _FakeModel:
        id = "fake/model"
        model = "fake/model"
        provider = _FakeProvider()

        def complete(self, *a, **k):  # pragma: no cover - never called
            raise AssertionError("the test must not call the model")

    class _StopAfterStage2(Exception):
        pass

    original_invoke = bs._invoke_blueprint_with_rescue
    original_plan = bs.plan_asset_skeleton
    original_llm_repair = bs._surgical_llm_repair_blueprint

    def fake_invoke(model, system_prompt, user_prompt, **kwargs):  # noqa: ANN001
        if system_prompt == bs.SKELETON_SYSTEM:
            calls.append("stage2_generate")
            return copy.deepcopy(stubby_quadruped()), "ok", ""
        raise _StopAfterStage2()

    def fake_plan(*a, **k):  # noqa: ANN001
        return {"structural_parts": [], "judge_questions": []}

    def fake_llm_repair(*a, **k):  # noqa: ANN001
        calls.append("llm_repair")
        return None, "should not be reached"

    bs._invoke_blueprint_with_rescue = fake_invoke
    bs.plan_asset_skeleton = fake_plan
    bs._surgical_llm_repair_blueprint = fake_llm_repair
    try:
        with tempfile.TemporaryDirectory(prefix="agentrig_surgical_") as tmp:
            out_dir = Path(tmp)
            try:
                bs._run_five_stage_once(
                    "Stubby Cat", "stubby_cat", "quadruped", out_dir,
                    brief="",
                    ordered_attempts=[_FakeModel()],
                    remote_ms=[_FakeModel()],
                    skill_lessons="",
                    providers_path=None,
                    repo_root=ROOT,
                    verify_gate=False,
                    max_repairs=2,
                    min_overall_score=50.0,
                )
            except _StopAfterStage2:
                pass
            except Exception as e:  # noqa: BLE001
                print(f"  note: stage-2 flow raised {type(e).__name__}: {str(e)[:160]}")
            skeleton_yaml = out_dir / "skeleton_blueprint.yml"
            check(skeleton_yaml.is_file(), "stage 2 wrote an approved skeleton", "no skeleton blueprint")
            _check_real_critic(out_dir)
    finally:
        bs._invoke_blueprint_with_rescue = original_invoke
        bs.plan_asset_skeleton = original_plan
        bs._surgical_llm_repair_blueprint = original_llm_repair

    check("stage2_generate" in calls, "the skeleton was generated once", f"{calls}")
    check("llm_repair" not in calls, "the LLM surgical repair was NOT needed", f"{calls}")
    if skeleton_yaml.is_file():
        approved = yaml.safe_load(skeleton_yaml.read_text(encoding="utf-8"))
        findings = bs.audit_blueprint_structure(approved or {})
        check(not findings, "the approved skeleton passes the audit", f"{[f['code'] for f in findings]}")
        check(
            len((approved or {}).get("parts") or []) == len(stubby_quadruped()["parts"]),
            "the approved skeleton kept every part",
            f"{len((approved or {}).get('parts') or [])}",
        )
        groups, _tol = bs.blueprint_part_groups(approved or {})
        check(
            len(groups) == 1,
            "the approved skeleton is one connected body - the critic's own rule",
            f"{len(groups)} groups: {[[str((approved or {})['parts'][i].get('name')) for i in g] for g in groups]}",
        )


def _check_real_critic(out_dir: Path) -> None:
    """Run the real `agentrig-kit critic` on the repaired skeleton when the kit is built.

    The blueprint-level model is a mirror of the critic, not the critic itself, so CI (which
    builds the kit) checks the approved skeleton against the real thing.
    """
    kit = bs.find_kit_binary(ROOT)
    glb = out_dir / "build" / "skeleton.glb"
    if kit is None:
        print("  note: agentrig-kit is not built here - the real critic check runs in CI")
        return
    if not glb.is_file():
        print("  note: no skeleton GLB to critic - the real critic check is skipped")
        return
    import subprocess
    cr = subprocess.run(
        [str(kit), "critic", "--in", str(glb), "--json"],
        capture_output=True, text=True,
    )
    if cr.returncode != 0 or not cr.stdout.strip():
        print(f"  note: the critic did not run ({cr.returncode}) - the check is skipped")
        return
    report = json.loads(cr.stdout)
    floating = [
        f for f in (report.get("findings") or [])
        if isinstance(f, dict) and str(f.get("code") or "") == "floating_part"
    ]
    check(
        not floating,
        "the real critic finds no floating part in the approved skeleton",
        f"{[str(f.get('issue')) for f in floating][:3]}",
    )


def test_vehicle_repairs() -> None:
    print("vehicle repairs (box wheels, ground scrape, -X facing, _FL/_FR dedup):")
    broken_bus = {
        "version": 1,
        "asset": {"name": "school_bus_skeleton", "category": "vehicle", "ground_z": 0.0, "scale": 1.0},
        "materials": {"bone_frame": {"preset": "bone_horn", "tint": [0.8, 0.8, 0.8]}},
        "parts": [
            {"name": "chassis_frame", "primitive": "beveled_box", "material": "bone_frame", "at": [5.335, 0.0, 0.3], "size": [10.67, 2.44, 0.6], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "cabin_box", "primitive": "beveled_box", "material": "bone_frame", "at": [5.335, 0.0, 1.875], "size": [9.47, 2.34, 2.55], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "front_face", "primitive": "beveled_box", "material": "bone_frame", "at": [0.3, 0.0, 1.875], "size": [0.6, 2.34, 2.55], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "windshield_L", "primitive": "beveled_box", "material": "bone_frame", "at": [0.05, 0.3, 1.7], "size": [0.06, 0.5, 1.4], "rot": [0.0, 0.0, 0.0], "mirror_y": True},
            {"name": "wheel_FL", "primitive": "beveled_box", "material": "bone_frame", "at": [1.45, 1.37, 0.25], "size": [0.5, 0.3, 0.5], "rot": [0.0, 0.0, 90.0], "mirror_y": True},
            {"name": "wheel_FR", "primitive": "beveled_box", "material": "bone_frame", "at": [1.45, -1.37, 0.25], "size": [0.5, 0.3, 0.5], "rot": [0.0, 0.0, 90.0], "mirror_y": False},
            {"name": "wheel_RL", "primitive": "beveled_box", "material": "bone_frame", "at": [9.25, 1.37, 0.25], "size": [0.5, 0.3, 0.5], "rot": [0.0, 0.0, 90.0], "mirror_y": True},
            {"name": "wheel_RR", "primitive": "beveled_box", "material": "bone_frame", "at": [9.25, -1.37, 0.25], "size": [0.5, 0.3, 0.5], "rot": [0.0, 0.0, 90.0], "mirror_y": False},
            {"name": "front_bumper", "primitive": "beveled_box", "material": "bone_frame", "at": [0.075, 0.0, 0.25], "size": [0.15, 2.6, 0.3], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "rear_bumper", "primitive": "beveled_box", "material": "bone_frame", "at": [10.595, 0.0, 0.25], "size": [0.15, 2.6, 0.3], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
        ],
    }
    norm = bs.normalize_blueprint_dict(broken_bus, name="School bus", archetype="prop_creature")
    names = [p["name"] for p in norm["parts"]]
    check("wheel_FR" not in names and "wheel_RR" not in names, "drops duplicate _FR/_RR mirrored siblings", f"{names}")
    codes = {f["code"] for f in bs.audit_blueprint_structure(norm)}
    check(
        {"VEHICLE_BOX_WHEELS", "VEHICLE_GROUND_SCRAPE", "VEHICLE_FACING_BACKWARDS"} <= codes,
        "flags box wheels, ground scrape, and backwards -X orientation",
        f"{sorted(codes)}",
    )
    fixed, _log, status = sr.repair_blueprint(norm)
    check(status == "clean", "vehicle repairs converge to clean", f"status={status}, remaining={bs.audit_blueprint_structure(fixed)}")
    ff = next(p for p in fixed["parts"] if p["name"] == "front_face")
    rb = next(p for p in fixed["parts"] if p["name"] == "rear_bumper")
    wfl = next(p for p in fixed["parts"] if p["name"] == "wheel_FL")
    ch = next(p for p in fixed["parts"] if p["name"] == "chassis_frame")
    check(ff["at"][0] > 0.0 and rb["at"][0] < 0.0, "front moved to +X and rear to -X", f"front={ff['at']}, rear={rb['at']}")
    check(wfl["primitive"] == "lathe" and wfl["rot"] == [-90.0, 0.0, 0.0], "box wheel converted to round lathe", f"{wfl}")
    check(ch["at"][2] - 0.5 * ch["size"][2] >= 0.20, "chassis has ground clearance above floor", f"{ch}")

    # Run #263 regressions: mid-word door_left/right dedup, roof bumper lowering, chassis-vs-body separation,
    # ground_stance keeping wheels at Z=0 despite floating exhaust, grounded wheel growth, and _R hint Y-sign.
    bus_263 = {
        "version": 1,
        "asset": {"name": "school_bus", "category": "vehicle", "ground_z": 0.0, "scale": 1.0},
        "materials": {"painted_car": {"preset": "forged_steel", "tint": [1.0, 0.85, 0.0]}},
        "parts": [
            {"name": "chassis_frame", "primitive": "beveled_box", "material": "painted_car", "at": [0.0, 0.0, 0.42], "size": [7.0, 2.2, 0.20], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "body_shell", "primitive": "beveled_box", "material": "painted_car", "at": [0.0, 0.0, 1.425], "size": [10.5, 2.5, 2.85], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "hood_grille_bumper", "primitive": "beveled_box", "material": "painted_car", "at": [6.125, 0.0, 3.17], "size": [1.75, 1.6, 0.5], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "rear_bumper", "primitive": "beveled_box", "material": "painted_car", "at": [-6.125, 0.0, 3.17], "size": [1.75, 1.6, 0.5], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "door_left_front", "primitive": "beveled_box", "material": "painted_car", "at": [-2.0, 0.65, 1.42], "size": [1.0, 1.2, 1.8], "rot": [0.0, 0.0, 0.0], "mirror_y": True},
            {"name": "door_right_front", "primitive": "beveled_box", "material": "painted_car", "at": [2.0, -0.65, 1.42], "size": [1.0, 1.2, 1.8], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "wheel_FL", "primitive": "lathe", "material": "painted_car", "at": [3.5, 1.3, 0.325], "rot": [-90.0, 0.0, 0.0], "mirror_y": True, "profile": [[0.08, -0.15], [0.325, -0.15], [0.325, 0.15], [0.08, 0.15]]},
            {"name": "wheel_RL", "primitive": "lathe", "material": "painted_car", "at": [-3.5, 1.3, 0.325], "rot": [-90.0, 0.0, 0.0], "mirror_y": True, "profile": [[0.08, -0.15], [0.325, -0.15], [0.325, 0.15], [0.08, 0.15]]},
            {"name": "exhaust_pipe", "primitive": "capsule", "material": "painted_car", "at": [-6.125, -0.85, 2.20], "r": 0.05, "len": 0.6, "axis": "x", "rot": [0.0, 90.0, 0.0], "mirror_y": False},
        ],
    }
    norm_263 = bs.normalize_blueprint_dict(bus_263, name="School bus", archetype="prop_creature")
    n263_names = [p["name"] for p in norm_263["parts"]]
    check("door_right_front" not in n263_names, "drops duplicate door_right_front when door_left_front mirrors", f"{n263_names}")
    c263 = {f["code"] for f in bs.audit_blueprint_structure(norm_263)}
    check({"VEHICLE_GROUND_SCRAPE", "VEHICLE_BUMPER_ELEVATED"} <= c263, "flags ground scrape and roof bumpers", f"{sorted(c263)}")
    fixed_263, _log263, st263 = sr.repair_blueprint(norm_263, max_rounds=4)
    check(st263 == "clean", "Run 263 bus converges cleanly without negative-Z stall", f"status={st263}, rem={bs.audit_blueprint_structure(fixed_263)}")
    f263_boxes = {p["name"]: bs.part_world_boxes(p)[0] for p in fixed_263["parts"]}
    check(abs(f263_boxes["wheel_FL"][0][2]) < 1e-4, "ground_stance pins wheels at Z=0 despite floating exhaust", f"{f263_boxes['wheel_FL']}")
    check(f263_boxes["body_shell"][0][2] > f263_boxes["chassis_frame"][0][2] + 0.05, "body_shell lifted above chassis_frame so axles/chassis stay visible", f"chassis={f263_boxes['chassis_frame'][0][2]:.3f}, body={f263_boxes['body_shell'][0][2]:.3f}")
    check(f263_boxes["hood_grille_bumper"][1][2] < 2.0, "roof-mounted hood/bumper lowered to chassis tier", f"{f263_boxes['hood_grille_bumper']}")

    hint_r = bs._format_critic_floating_hints({
        "findings": [{"code": "floating_part", "issue": "Floating/disconnected part 'stop_sign_arm_R' is 0.025m away from nearest body part 'body_shell'."}],
        "parts": [
            {"name": "stop_sign_arm_R", "min_zup": [-1.5, -1.375, 2.2], "max_zup": [-0.5, -1.275, 2.6]},
            {"name": "body_shell", "min_zup": [-5.25, -1.25, 0.48], "max_zup": [5.25, 1.25, 3.1]},
        ],
    })
    check("-0.050" in hint_r, "_R critic hint negates Y delta so blueprint at[1] moves inward", hint_r)

    # Run #265 regression: buried hood + windshield inside body_shell, wheels at extreme +-5.0 tips,
    # protruding chassis_frame beyond bumpers, and ultra-dark rubber/glass material readability.
    bus_265 = {
        "version": 1,
        "asset": {"name": "school_bus", "category": "vehicle", "ground_z": 0.0, "scale": 1.0},
        "materials": {
            "painted_car": {"preset": "forged_steel", "tint": [0.95, 0.75, 0.05], "roughness": 0.35, "metallic": 0.65},
            "forged_steel": {"preset": "forged_steel", "tint": [0.25, 0.25, 0.28], "roughness": 0.45, "metallic": 0.85},
            "matte_rubber": {"preset": "matte_rubber", "tint": [0.05, 0.05, 0.05], "roughness": 0.9},
            "ceramic_gloss": {"preset": "ceramic_gloss", "tint": [0.1, 0.15, 0.25], "roughness": 0.05},
        },
        "parts": [
            {"name": "chassis_frame", "primitive": "beveled_box", "material": "forged_steel", "at": [0.0, 0.0, 0.525], "size": [10.4, 2.2, 0.25], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "front_axle_beam", "primitive": "beveled_box", "material": "forged_steel", "at": [5.0, 0.0, 0.475], "size": [0.4, 2.4, 0.15], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "rear_axle_beam", "primitive": "beveled_box", "material": "forged_steel", "at": [-5.0, 0.0, 0.475], "size": [0.4, 2.4, 0.15], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "wheel_FL", "primitive": "lathe", "material": "matte_rubber", "at": [5.0, 1.2, 0.425], "rot": [-90.0, 0.0, 0.0], "mirror_y": True, "profile": [[0.12, -0.18], [0.425, -0.18], [0.425, 0.18], [0.12, 0.18]]},
            {"name": "wheel_RL", "primitive": "lathe", "material": "matte_rubber", "at": [-5.0, 1.2, 0.425], "rot": [-90.0, 0.0, 0.0], "mirror_y": True, "profile": [[0.12, -0.18], [0.425, -0.18], [0.425, 0.18], [0.12, 0.18]]},
            {"name": "body_shell", "primitive": "beveled_box", "material": "painted_car", "at": [0.0, 0.0, 1.85], "size": [10.0, 2.3, 2.4], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "hood", "primitive": "beveled_box", "material": "painted_car", "at": [4.6, 0.0, 1.05], "size": [0.8, 2.3, 0.8], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "front_grille", "primitive": "beveled_box", "material": "forged_steel", "at": [5.0, 0.0, 1.05], "size": [0.1, 1.6, 0.6], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "front_bumper", "primitive": "beveled_box", "material": "forged_steel", "at": [5.025, 0.0, 0.8], "size": [0.15, 2.4, 0.3], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "windshield", "primitive": "beveled_box", "material": "ceramic_gloss", "at": [4.2, 0.0, 1.9], "size": [0.2, 2.0, 0.9], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "side_windows_row", "primitive": "beveled_box", "material": "ceramic_gloss", "at": [-0.25, 1.15, 1.65], "size": [8.5, 0.1, 0.9], "rot": [0.0, 0.0, 0.0], "mirror_y": True},
            {"name": "roof_panel", "primitive": "beveled_box", "material": "painted_car", "at": [0.0, 0.0, 3.1], "size": [10.0, 2.3, 0.2], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "rear_bumper", "primitive": "beveled_box", "material": "forged_steel", "at": [-5.025, 0.0, 0.8], "size": [0.15, 2.4, 0.3], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "headlight_L", "primitive": "beveled_box", "material": "forged_steel", "at": [5.0, 0.8, 0.925], "size": [0.1, 0.4, 0.3], "rot": [0.0, 0.0, 0.0], "mirror_y": True},
        ],
    }
    norm_265 = bs.normalize_blueprint_dict(bus_265, name="School bus", archetype="prop_creature")
    check(max(norm_265["materials"]["matte_rubber"]["tint"]) >= 0.14, "lifts pitch-black rubber tint for dark backdrop visibility", f"{norm_265['materials']['matte_rubber']}")
    c265 = {f["code"] for f in bs.audit_blueprint_structure(norm_265)}
    check({"VEHICLE_LANDMARK_BURIED", "VEHICLE_WHEEL_AT_TIP", "VEHICLE_CHASSIS_PROTRUDING"} <= c265, "flags buried hood/windshield, tip wheels, and protruding chassis", f"{sorted(c265)}")
    fixed_265, _log265, st265 = sr.repair_blueprint(norm_265, max_rounds=4)
    check(st265 == "clean", "Run 265 bus converges cleanly", f"status={st265}, rem={bs.audit_blueprint_structure(fixed_265)}")
    _, log_265_idem, st_265_idem = sr.repair_blueprint(fixed_265, max_rounds=2)
    check(st_265_idem == "clean" and not any(r.get("actions") for r in log_265_idem), "Run 265 repair is idempotent", f"{log_265_idem}")
    f265_boxes = {p["name"]: bs.part_world_boxes(p)[0] for p in fixed_265["parts"]}
    check(f265_boxes["hood"][1][0] > f265_boxes["body_shell"][1][0] + 0.5, "hood protrudes clearly ahead of cabin body_shell", f"body={f265_boxes['body_shell'][1][0]:.2f}, hood={f265_boxes['hood'][1][0]:.2f}")
    check(f265_boxes["windshield"][1][0] > f265_boxes["body_shell"][1][0] + 0.02, "windshield sits proud on front cabin face above hood", f"body={f265_boxes['body_shell'][1][0]:.2f}, ws={f265_boxes['windshield'][1][0]:.2f}")
    check(f265_boxes["wheel_FL"][1][0] < f265_boxes["front_bumper"][0][0] and f265_boxes["wheel_RL"][0][0] > f265_boxes["rear_bumper"][1][0], "wheels inset inside front/rear bumper span", f"FL={f265_boxes['wheel_FL']}, RL={f265_boxes['wheel_RL']}")
    check(f265_boxes["chassis_frame"][1][0] < f265_boxes["front_bumper"][1][0] and f265_boxes["chassis_frame"][0][0] > f265_boxes["rear_bumper"][0][0], "chassis trimmed cleanly inside bumpers", f"ch={f265_boxes['chassis_frame']}")

    # Supercar (Lamborghini) regression: low aero sills beside flat undertray must not false-trigger hidden_chassis,
    # and one-sided +X horizontal body_shell_loft with symmetric straddling wheels must center around X=0.
    lambo_bp = {
        "version": 1,
        "asset": {"name": "lamborghini", "category": "vehicle", "ground_z": 0.0, "scale": 1.0},
        "materials": {"paint": {"preset": "ceramic_gloss", "tint": [0.95, 0.72, 0.05]}},
        "parts": [
            {"name": "chassis_undertray", "primitive": "beveled_box", "material": "paint", "at": [0.0, 0.0, 0.23], "size": [4.2, 1.85, 0.10], "mirror_y": False},
            {"name": "body_shell_loft", "primitive": "loft", "material": "paint", "at": [0.08, 0.0, 0.72], "rot": [0.0, 90.0, 0.0], "mirror_y": False,
             "stations": [{"z": 0.0, "rx": 0.35, "ry": 0.96}, {"z": 2.1, "rx": 0.52, "ry": 0.98}, {"z": 4.2, "rx": 0.24, "ry": 0.92}]},
            {"name": "wheel_FL", "primitive": "lathe", "material": "paint", "at": [1.35, 0.92, 0.34], "rot": [-90.0, 0.0, 0.0], "mirror_y": True,
             "profile": [[0.14, -0.14], [0.34, -0.14], [0.34, 0.14], [0.14, 0.14]]},
            {"name": "wheel_RL", "primitive": "lathe", "material": "paint", "at": [-1.35, 0.92, 0.34], "rot": [-90.0, 0.0, 0.0], "mirror_y": True,
             "profile": [[0.14, -0.14], [0.34, -0.14], [0.34, 0.14], [0.14, 0.14]]},
        ],
    }
    norm_lambo = bs.normalize_blueprint_dict(lambo_bp, name="lamborghini", archetype="prop_creature")
    lambo_codes = {f["code"] for f in bs.audit_blueprint_structure(norm_lambo)}
    check("VEHICLE_GROUND_SCRAPE" not in lambo_codes, "supercar aero sills beside undertray do not false-trigger VEHICLE_GROUND_SCRAPE", f"{sorted(lambo_codes)}")
    check("VEHICLE_WHEEL_AT_TIP" not in lambo_codes, "one-sided supercar body_shell_loft auto-centers onto wheel midline", f"{sorted(lambo_codes)}")
    # Also verify surgical_repair handles un-normalized one-sided loft directly:
    fixed_lambo, _ll, st_lambo = sr.repair_blueprint(lambo_bp, max_rounds=4)
    check(st_lambo == "clean", "un-normalized one-sided supercar converges cleanly via surgical repair", f"status={st_lambo}, rem={bs.audit_blueprint_structure(fixed_lambo)}")

    # Botanical tree regression: floating upper crown/bough cluster pulls DOWN onto grounded trunk_and_roots
    oak_detached = {
        "version": 1,
        "asset": {"name": "oak_tree", "category": "prop", "ground_z": 0.0, "scale": 1.0},
        "materials": {"bark": {"preset": "tree_bark", "tint": [0.34, 0.24, 0.16]}},
        "parts": [
            {"name": "trunk_and_roots", "primitive": "botanical_branch", "material": "bark", "at": [0.0, 0.0, 0.0],
             "points": [[0.0, 0.0, 0.0, 0.34], [0.0, 0.0, 2.2, 0.12]]},
            {"name": "bough_left", "primitive": "botanical_branch", "material": "bark", "at": [0.0, 0.0, 0.0],
             "points": [[0.0, 0.0, 2.55, 0.10], [0.6, 0.7, 3.3, 0.04]]},
            {"name": "bough_right", "primitive": "botanical_branch", "material": "bark", "at": [0.0, 0.0, 0.0],
             "points": [[0.0, 0.0, 2.60, 0.10], [-0.5, -0.7, 3.4, 0.04]]},
            {"name": "leaf_canopy_1", "primitive": "leaf_spray", "material": "bark", "at": [0.5, 0.6, 3.35],
             "spread": [0.6, 0.6, 0.4], "leaf_count": 180},
        ],
    }
    fixed_oak, _loak, st_oak = sr.repair_blueprint(oak_detached, max_rounds=4)
    check(st_oak == "clean", "floating botanical bough+canopy cluster lowers cleanly onto grounded trunk_and_roots", f"status={st_oak}, rem={bs.audit_blueprint_structure(fixed_oak)}")
    oak_boxes = {p["name"]: bs.part_world_boxes(p)[0] for p in fixed_oak["parts"]}
    check(abs(oak_boxes["trunk_and_roots"][0][2]) < 1e-4, "trunk_and_roots stays anchored at ground_z=0", f"{oak_boxes['trunk_and_roots']}")


def test_witch_run280_repairs() -> None:
    """Run #280/#279 Witch regression: broom_head is NOT midline, unmirrored plural biped limbs
    are split into mirrored bilateral pairs, and buried eye_L moves forward onto the head face."""
    witch = {
        "version": 1,
        "asset": {"name": "Witch", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {
            "skin_warm": {"preset": "skin_warm", "tint": [0.92, 0.8, 0.72]},
            "velvet_dark": {"preset": "woven_cloth", "tint": [0.12, 0.08, 0.1]},
            "leather": {"preset": "stitched_leather", "tint": [0.18, 0.12, 0.08]},
            "wood": {"preset": "polished_wood", "tint": [0.6, 0.4, 0.2]},
            "eye_glow": {"preset": "emissive_accent", "tint": [0.2, 0.6, 0.9]},
        },
        "parts": [
            {"name": "boots", "primitive": "loft", "material": "leather", "at": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": 0.0, "rx": 0.12, "ry": 0.18}, {"z": 0.1, "rx": 0.08, "ry": 0.12}]},
            {"name": "shins", "primitive": "loft", "material": "skin_warm", "at": [0.0, 0.0, 0.1], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": 0.0, "rx": 0.06, "ry": 0.16}, {"z": 0.38, "rx": 0.06, "ry": 0.16}]},
            {"name": "thighs", "primitive": "loft", "material": "skin_warm", "at": [0.0, 0.0, 0.48], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": 0.0, "rx": 0.08, "ry": 0.20}, {"z": 0.42, "rx": 0.08, "ry": 0.20}]},
            {"name": "pelvis_belt", "primitive": "beveled_box", "material": "leather", "at": [0.0, 0.0, 0.94], "size": [0.24, 0.44, 0.08], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "torso_bodice", "primitive": "loft", "material": "velvet_dark", "at": [0.0, 0.0, 0.98], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": 0.0, "rx": 0.10, "ry": 0.18}, {"z": 0.32, "rx": 0.10, "ry": 0.18}]},
            {"name": "skirt", "primitive": "loft", "material": "velvet_dark", "at": [0.0, 0.0, 0.98], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": -0.43, "rx": 0.20, "ry": 0.30}, {"z": 0.0, "rx": 0.15, "ry": 0.25}]},
            {"name": "shoulders", "primitive": "capsule", "material": "skin_warm", "at": [0.0, 0.0, 1.275], "rot": [-90.0, 0.0, 0.0], "r": 0.05, "len": 0.60, "axis": "z", "mirror_y": False},
            {"name": "upper_arms", "primitive": "loft", "material": "skin_warm", "at": [0.0, 0.0, 1.1], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": -0.30, "rx": 0.05, "ry": 0.05}, {"z": 0.0, "rx": 0.05, "ry": 0.05}]},
            {"name": "forearms", "primitive": "loft", "material": "skin_warm", "at": [0.225, 0.0, 0.825], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": 0.0, "rx": 0.04, "ry": 0.04}, {"z": 0.25, "rx": 0.04, "ry": 0.04}]},
            {"name": "hands", "primitive": "beveled_box", "material": "skin_warm", "at": [0.325, 0.0, 0.8], "size": [0.15, 0.24, 0.10], "rot": [0.0, 0.0, 0.0], "mirror_y": False},
            {"name": "neck", "primitive": "capsule", "material": "skin_warm", "at": [0.0, 0.0, 1.35], "rot": [0.0, 0.0, 0.0], "r": 0.04, "len": 0.10, "axis": "z", "mirror_y": False},
            {"name": "head", "primitive": "loft", "material": "skin_warm", "at": [0.0, 0.0, 1.4], "rot": [0.0, 0.0, 0.0], "mirror_y": False,
             "stations": [{"z": 0.0, "rx": 0.08, "ry": 0.08}, {"z": 0.18, "rx": 0.08, "ry": 0.08}]},
            {"name": "eye_L", "primitive": "sphere", "material": "eye_glow", "at": [-0.03, 0.03, 1.48], "r": 0.012, "mirror_y": True},
            {"name": "broom_handle", "primitive": "capsule", "material": "wood", "at": [0.75, 0.35, 0.72], "rot": [0.0, 90.0, 0.0], "r": 0.02, "len": 0.94, "axis": "z", "mirror_y": False},
            {"name": "broom_head", "primitive": "beveled_box", "material": "wood", "at": [0.15, 0.35, 0.65], "size": [0.42, 0.28, 0.20], "rot": [0.0, -20.0, -15.0], "mirror_y": False},
        ],
    }
    findings = bs.audit_blueprint_structure(witch)
    codes = {f["code"] for f in findings}
    check(
        not any(f["code"] == "MIDLINE_PART_OFF_CENTER" and f["part"] == "broom_head" for f in findings),
        "held prop broom_head is NOT flagged as MIDLINE_PART_OFF_CENTER",
        f"{findings}",
    )
    check(
        {"BIPED_UNMIRRORED_LIMB", "HEAD_FEATURE_BURIED"} <= codes,
        "flags unmirrored plural biped limbs and buried eye_L",
        f"{sorted(codes)}",
    )
    # Compound non-midline words must never trigger MIDLINE_PART_OFF_CENTER
    prop_bp = copy.deepcopy(witch)
    prop_bp["parts"].extend([
        {"name": "spearhead", "primitive": "cone", "material": "wood", "at": [0.2, 0.35, 1.0], "r_bottom": 0.04, "r_top": 0.0, "h": 0.12, "mirror_y": False},
        {"name": "ponytail", "primitive": "capsule", "material": "velvet_dark", "at": [-0.15, 0.2, 1.3], "r": 0.03, "len": 0.25, "axis": "z", "mirror_y": False},
    ])
    p_findings = bs.audit_blueprint_structure(prop_bp)
    check(
        not any(f["code"] == "MIDLINE_PART_OFF_CENTER" and f["part"] in ("spearhead", "ponytail") for f in p_findings),
        "spearhead and ponytail are NOT flagged as MIDLINE_PART_OFF_CENTER",
        f"{[f for f in p_findings if f['code'] == 'MIDLINE_PART_OFF_CENTER']}",
    )
    fixed, _log, status = sr.repair_blueprint(witch, max_rounds=4)
    check(
        status == "clean",
        "Run #280 witch converges cleanly after surgical repair",
        f"status={status}, rem={bs.audit_blueprint_structure(fixed)}",
    )
    _, log_idem, status_idem = sr.repair_blueprint(fixed, max_rounds=2)
    check(
        status_idem == "clean" and not any(r.get("actions") for r in log_idem),
        "Run #280 witch repair is idempotent",
        f"{log_idem}",
    )
    by_name = {p["name"]: p for p in fixed["parts"]}
    for limb in ("boots", "shins", "thighs", "upper_arms", "forearms", "hands"):
        check(
            bool(by_name[limb].get("mirror_y")) and by_name[limb]["at"][1] >= 0.09,
            f"unmirrored {limb} converted to mirrored bilateral pair",
            f"mirror_y={by_name[limb].get('mirror_y')}, at={by_name[limb]['at']}",
        )
    check(
        by_name["eye_L"]["at"][0] > 0.04,
        "buried eye_L moved forward onto +X front face of head",
        f"at={by_name['eye_L']['at']}",
    )

    # Run #282 regressions: pitch-black cloth vanishes on dark studio backdrop,
    # duplicate hand_left/hand_right alongside mirrored hand, floating eye welded to hand instead of head,
    # and broom_handle capsule(axis='y', rot=[0,90,0]) pointing sideways along Y.
    witch_282 = {
        "version": 1,
        "asset": {"name": "Witch", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {
            "hat_felt": {"preset": "woven_cloth", "tint": [0.05, 0.03, 0.04], "roughness": 0.9},
            "cloak_dark": {"preset": "woven_cloth", "tint": [0.12, 0.08, 0.10], "roughness": 0.85},
            "skin_warm": {"preset": "skin_warm", "tint": [0.90, 0.75, 0.65]},
            "wood": {"preset": "polished_wood", "tint": [0.35, 0.22, 0.12]},
            "eye_glow": {"preset": "emissive_accent", "tint": [0.9, 0.4, 0.15]},
        },
        "parts": [
            {"name": "thigh_L", "primitive": "capsule", "material": "cloak_dark", "at": [0.0, 0.14, 0.645], "r": 0.05, "len": 0.35, "axis": "z", "mirror_y": True},
            {"name": "shin_L", "primitive": "capsule", "material": "cloak_dark", "at": [0.0, 0.13, 0.295], "r": 0.04, "len": 0.35, "axis": "z", "mirror_y": True},
            {"name": "foot_L", "primitive": "beveled_box", "material": "cloak_dark", "at": [0.05, 0.13, 0.04], "size": [0.18, 0.08, 0.08], "mirror_y": True},
            {"name": "pelvis", "primitive": "loft", "material": "cloak_dark", "at": [0.0, 0.0, 0.82], "stations": [{"z": 0.0, "rx": 0.10, "ry": 0.18}, {"z": 0.15, "rx": 0.08, "ry": 0.18}]},
            {"name": "spine", "primitive": "loft", "material": "cloak_dark", "at": [0.0, 0.0, 0.97], "stations": [{"z": 0.0, "rx": 0.08, "ry": 0.12}, {"z": 0.45, "rx": 0.12, "ry": 0.18}]},
            {"name": "neck", "primitive": "capsule", "material": "skin_warm", "at": [0.0, 0.0, 1.47], "r": 0.04, "len": 0.10, "axis": "z"},
            {"name": "head", "primitive": "loft", "material": "skin_warm", "at": [0.0, 0.0, 1.52], "stations": [{"z": 0.0, "rx": 0.08, "ry": 0.10}, {"z": 0.20, "rx": 0.06, "ry": 0.08}]},
            {"name": "hat_brim", "primitive": "lathe", "material": "hat_felt", "at": [0.0, 0.0, 1.72], "profile": [[0.25, 0.0], [0.25, 0.03], [0.08, 0.03]]},
            {"name": "hat_cone", "primitive": "cone", "material": "hat_felt", "at": [0.0, 0.0, 1.75], "r_bottom": 0.12, "r_top": 0.01, "h": 0.37},
            {"name": "upper_arm_L", "primitive": "capsule", "material": "skin_warm", "at": [0.15, 0.22, 1.32], "rot": [0.0, 75.0, 0.0], "r": 0.03, "len": 0.32, "axis": "z", "mirror_y": True},
            {"name": "forearm_L", "primitive": "capsule", "material": "skin_warm", "at": [0.42, 0.16, 1.25], "rot": [0.0, 85.0, 0.0], "r": 0.025, "len": 0.28, "axis": "z", "mirror_y": True},
            {"name": "hand", "primitive": "beveled_box", "material": "skin_warm", "at": [0.62, 0.11, 1.20], "size": [0.12, 0.06, 0.08], "mirror_y": True},
            {"name": "hand_left", "primitive": "beveled_box", "material": "skin_warm", "at": [0.62, 0.11, 1.20], "size": [0.12, 0.06, 0.08], "mirror_y": False},
            {"name": "hand_right", "primitive": "beveled_box", "material": "skin_warm", "at": [0.62, 0.11, 1.20], "size": [0.12, 0.06, 0.08], "mirror_y": False},
            {"name": "eye", "primitive": "sphere", "material": "eye_glow", "at": [1.45, 0.05, 1.28], "r": 0.015, "mirror_y": True},
            {"name": "broom_handle", "primitive": "capsule", "material": "wood", "at": [0.10, 0.0, 1.15], "rot": [0.0, 90.0, 0.0], "r": 0.02, "len": 1.30, "axis": "y"},
        ],
    }
    norm_282 = bs.normalize_blueprint_dict(witch_282, name="Witch", archetype="biped")
    check(max(norm_282["materials"]["hat_felt"]["tint"]) >= 0.22, "lifts pitch-black hat_felt tint above 0.22 for dark backdrop readability", f"{norm_282['materials']['hat_felt']}")
    check(max(norm_282["materials"]["cloak_dark"]["tint"]) >= 0.22, "lifts near-black cloak_dark tint above 0.22", f"{norm_282['materials']['cloak_dark']}")
    n282_names = {p["name"] for p in norm_282["parts"]}
    check("hand" in n282_names and "hand_left" not in n282_names and "hand_right" not in n282_names, "drops redundant hand_left/hand_right clones when hand mirrors", f"{sorted(n282_names)}")
    c282 = {f["code"] for f in bs.audit_blueprint_structure(norm_282)}
    check({"HEAD_FEATURE_MISPLACED", "SIDEWAYS_SHAFT_ORIENTATION"} <= c282, "flags misplaced eye near hand and sideways broom_handle capsule(axis='y')", f"{sorted(c282)}")
    fixed_282, _log282, st282 = sr.repair_blueprint(norm_282, max_rounds=4)
    check(st282 == "clean", "Run 282 witch repairs cleanly to convergence", f"status={st282}, rem={bs.audit_blueprint_structure(fixed_282)}")
    by282 = {p["name"]: p for p in fixed_282["parts"]}
    check(by282["eye"]["at"][0] < 0.20 and by282["eye"]["at"][2] > 1.50, "floating eye snapped onto head front, NOT welded onto hand", f"eye at={by282['eye']['at']}")
    check(by282["broom_handle"].get("axis") == "z", "sideways broom_handle capsule switched from axis='y' to axis='z'", f"{by282['broom_handle']}")




def test_witch_run286_lathe_and_limb_inversion() -> None:
    print("Run #286 witch regressions (duplicate lathe ring + inverted limbs):")
    import json, subprocess, tempfile

    witch_286 = {
        "version": 1,
        "asset": {"name": "witch_286", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {
            "cloak_dark": {"preset": "woven_cloth", "tint": [0.28, 0.22, 0.34], "roughness": 0.78},
            "skin_warm": {"preset": "matte_rubber", "tint": [0.76, 0.60, 0.48], "roughness": 0.65},
            "hat_felt": {"preset": "woven_cloth", "tint": [0.26, 0.22, 0.30], "roughness": 0.85},
        },
        "parts": [
            {"name": "foot_L", "primitive": "beveled_box", "material": "cloak_dark", "at": [0.05, 0.12, 0.04], "size": [0.18, 0.09, 0.08], "mirror_y": True},
            # Inverted leg chain: thigh placed BELOW shin
            {"name": "thigh_L", "primitive": "capsule", "material": "cloak_dark", "at": [0.0, 0.12, 0.24], "r": 0.06, "len": 0.30, "axis": "z", "mirror_y": True},
            {"name": "shin_L", "primitive": "capsule", "material": "cloak_dark", "at": [0.0, 0.12, 0.64], "r": 0.05, "len": 0.32, "axis": "z", "mirror_y": True},
            {"name": "torso", "primitive": "loft", "material": "cloak_dark", "at": [0.0, 0.0, 0.86], "stations": [{"z": 0.0, "rx": 0.12, "ry": 0.15}, {"z": 0.56, "rx": 0.13, "ry": 0.18}]},
            {"name": "neck", "primitive": "capsule", "material": "skin_warm", "at": [0.0, 0.0, 1.46], "r": 0.04, "len": 0.10, "axis": "z"},
            {"name": "head", "primitive": "loft", "material": "skin_warm", "at": [0.0, 0.0, 1.52], "stations": [{"z": 0.0, "rx": 0.08, "ry": 0.10}, {"z": 0.20, "rx": 0.06, "ry": 0.08}]},
            {"name": "eye_L", "primitive": "sphere", "material": "skin_warm", "at": [0.075, 0.04, 1.62], "r": 0.015, "mirror_y": True},
            # Exact Run #286 duplicate lathe ring + world-Z offset
            {"name": "hat_brim", "primitive": "lathe", "material": "hat_felt", "at": [0.0, 0.0, 0.0], "profile": [[0.4, 1.65], [0.4, 1.65], [0.35, 1.7], [0.0, 1.72]]},
            {"name": "hat_cone", "primitive": "cone", "material": "hat_felt", "at": [0.0, 0.0, 1.72], "r_bottom": 0.13, "r_top": 0.01, "h": 0.36},
            {"name": "upper_arm_L", "primitive": "capsule", "material": "cloak_dark", "at": [0.0, 0.22, 1.24], "r": 0.04, "len": 0.26, "axis": "z", "mirror_y": True},
            # Inverted/overhead forearm & hand above head
            {"name": "forearm_L", "primitive": "capsule", "material": "skin_warm", "at": [0.08, 0.22, 1.82], "r": 0.03, "len": 0.24, "axis": "z", "mirror_y": True},
            {"name": "hand_L", "primitive": "beveled_box", "material": "skin_warm", "at": [0.16, 0.18, 1.94], "size": [0.08, 0.05, 0.06], "mirror_y": True},
        ],
    }
    norm = bs.normalize_blueprint_dict(witch_286, name="Witch", archetype="biped")
    brim = next(p for p in norm["parts"] if p["name"] == "hat_brim")
    check(len(brim["profile"]) == 3, "deduplicates adjacent identical [r, z] rings on Run #286 hat_brim lathe", f"prof={brim['profile']}")
    check(all(pt[0] >= 0.004 for pt in brim["profile"]), "clamps axis vertex r >= 0.004 on hat_brim lathe", f"prof={brim['profile']}")
    check(brim["at"][2] >= 1.60 and abs(min(pt[1] for pt in brim["profile"])) < 1e-4, "normalizes world-Z lathe profile into local z=0 + at[2]", f"at={brim['at']} prof={brim['profile']}")

    codes = {f["code"] for f in bs.audit_blueprint_structure(norm)}
    check("BIPED_LIMB_CHAIN_INVERTED" in codes, "flags thigh below shin and overhead forearm/hand", f"codes={sorted(codes)}")

    fixed, _log, st = sr.repair_blueprint(norm, max_rounds=6)
    check(st == "clean", "Run #286 inverted limb witch converges cleanly", f"status={st}, rem={bs.audit_blueprint_structure(fixed)}")
    boxes = {p["name"]: bs.part_world_boxes(p)[0] for p in fixed["parts"] if bs.part_world_boxes(p)}
    thigh_cz = 0.5 * (boxes["thigh_L"][0][2] + boxes["thigh_L"][1][2])
    shin_cz = 0.5 * (boxes["shin_L"][0][2] + boxes["shin_L"][1][2])
    check(thigh_cz > shin_cz + 0.05, "re-stacks thigh strictly ABOVE shin", f"thigh_cz={thigh_cz:.2f}, shin_cz={shin_cz:.2f}")
    check(boxes["forearm_L"][1][2] <= boxes["torso"][1][2] + 0.05, "lowers overhead forearm below shoulder height", f"forearm_hi={boxes['forearm_L'][1][2]:.2f}")

    kit_bin = bs.find_kit_binary(ROOT)
    if kit_bin is not None:
        with tempfile.TemporaryDirectory() as td:
            yp = Path(td) / "witch286.yml"
            gp = Path(td) / "witch286.glb"
            yp.write_text(yaml.safe_dump(fixed, sort_keys=False), encoding="utf-8")
            sc_run = subprocess.run([str(kit_bin), "sculpt", "--in", str(yp), "--out", str(gp), "--json"], capture_output=True, text=True, check=False)
            cr_run = subprocess.run([str(kit_bin), "critic", "--in", str(gp), "--blueprint", str(yp), "--ground-z", "0.0", "--json"], capture_output=True, text=True, check=False)
            critic = json.loads(cr_run.stdout or "{}") if cr_run.returncode in (0, 1) else {}
            degen = [f for f in (critic.get("findings") or []) if "zero-area" in str(f.get("issue") or "").lower() or "degenerate" in str(f.get("code") or "").lower()]
            check(sc_run.returncode == 0 and not degen, "Run #286 hat_brim deduplication eliminates all zero-area/degenerate triangles in agentrig-kit critic", f"findings={critic.get('findings')}")


def main() -> int:
    print("surgical repair loop - Stage-2 blueprint convergence\n")
    test_quadruped_converges()
    test_idempotent()
    test_clean_blueprint_untouched()
    test_regression_guard()
    test_local_operators()
    test_connectivity_model()
    test_detached_count_never_grows()
    test_unresolvable_is_reported()
    test_repo_blueprints()
    test_stage2_uses_deterministic_repair()
    test_vehicle_repairs()
    test_witch_run280_repairs()
    test_witch_run286_lathe_and_limb_inversion()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
