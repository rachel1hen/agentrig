#!/usr/bin/env python3
"""Surgical repair loop for scaffold Stage-2 blueprint audit failures.

The scaffold's deterministic geometric audit (`blueprint_scaffold.audit_blueprint_structure`)
rejects a skeleton for a small number of *specific, measurable* reasons: a part off the
midline, a tail sweeping forward through the body, a paw floating 11cm above the floor, a
belly that hangs below the paws. Every one of those findings already carries the exact
numeric fix it wants ("translate `at` by [+0.21, 0, 0]m", "raise the belly to Z >= 0.22m").

Before this module the only two responses to an audit failure were "ask an LLM to rewrite
the whole blueprint" or "throw the blueprint away and generate a new one". Neither converges:
the LLM rewrites every part and usually breaks something else, and a fresh generation starts
from zero and can fail on the same rule again. So a blueprint that was 99% right but had one
bad coordinate could never be finished.

This module applies the computed fix to the flagged part (or part group) and re-audits, in a
loop:

    audit -> repair -> audit -> repair -> ... until clean, stalled, or out of budget

Design rules:

* **Surgical.** A repair only ever touches the part(s) the audit flagged (plus the parts
  that are rigidly attached to them). Every other part keeps its exact coordinates, so
  already-approved work survives and the LLM's next prompt only has to fix what is left.
* **Deterministic first.** The audit already computed the numbers, so the fix is applied
  arithmetically instead of being re-guessed by a language model. This is free, fast and
  reproducible.
* **Never regress.** A round that does not strictly reduce the weighted finding count, or
  that introduces a *new kind* of defect, is rolled back. The loop can only make the
  blueprint better or leave it alone.
* **Honest escalation.** Findings that need authoring judgement (replacing a primitive,
  rebuilding a leg chain, rotating a torso that was authored on the wrong axis) are NOT
  faked. The loop reports them as unresolved so the caller can escalate to the LLM surgical
  repair - or, as a last resort, to a fresh generation - with the parts preserved.

Nothing in this module touches `crates/` or the engine: it is a pure blueprint-coordinate
transform built on the auditor's own geometry helpers.
"""

from __future__ import annotations

import copy
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# `blueprint_scaffold` is imported as a module (not `from ... import name`) on purpose:
# `blueprint_scaffold` imports this module lazily from inside its functions, so a module
# object binding keeps both import orders safe. All attribute access happens at call time.
import blueprint_scaffold as bs  # noqa: E402

# The auditor's own name patterns are the single source of truth for "which parts are the
# torso / the legs", so a repair can never disagree with the audit about what it is fixing.
# The torso set itself comes from `bs.blueprint_torso_indexes()` - it applies the auditor's
# garment exclusion too, which a bare name regex cannot express.
_TORSO_RE = bs._TORSO_NAME_RE
_LEG_RE = bs._LEG_NAME_RE
_HEAD_NECK_RE = bs._HEAD_NECK_RE
#: The ground-contact parts (what actually stands on the floor).
_PAW_RE = re.compile(r"(?:^|_)(?:paw|hoof|foot)(?:_|$|\d)", re.I)

#: Parts further apart than this (metres) are considered disconnected - the same threshold
#: the auditor uses for `DETACHED_PRIMARY_PART`.
CONNECT_GAP_M = 0.06
#: Minimum solid overlap (metres) a repair aims for when re-seating a detached part.
OVERLAP_M = 0.025
#: Weight per finding severity, used to decide whether a repair round made things better.
_SEVERITY_WEIGHT = {"critical": 3, "major": 2, "minor": 1}


@dataclass(frozen=True)
class RepairAction:
    """One applied repair, recorded so CI logs and the scaffold report can show what moved."""

    code: str
    part: str
    summary: str
    detail: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "part": self.part,
            "summary": self.summary,
            "detail": self.detail,
        }


@dataclass
class _Ctx:
    """Precomputed geometry for one blueprint, so operators never re-walk the part list."""

    bp: dict[str, Any]
    scale: float
    ground_z: float
    parts: list[dict[str, Any]] = field(default_factory=list)
    boxes: list[list[tuple[list[float], list[float]]]] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    by_name: dict[str, dict[str, Any]] = field(default_factory=dict)
    torso_idx: set[int] = field(default_factory=set)
    leg_idx: set[int] = field(default_factory=set)
    body_idx: set[int] = field(default_factory=set)
    leg_group_idx: set[int] = field(default_factory=set)

    def index_of(self, part: dict[str, Any]) -> int:
        for i, p in enumerate(self.parts):
            if p is part:
                return i
        return -1

    def boxes_of(self, part: dict[str, Any]) -> list[tuple[list[float], list[float]]]:
        idx = self.index_of(part)
        return self.boxes[idx] if idx >= 0 else []

    @property
    def body_parts(self) -> list[dict[str, Any]]:
        """The body group: torso, head, neck, tail and the props attached to them."""
        return [p for i, p in enumerate(self.parts) if i in self.body_idx]


# --------------------------------------------------------------------------- helpers


def _name(part: dict[str, Any]) -> str:
    return str(part.get("name") or "")


def _as_float(val: Any, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _vec3(val: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[float]:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return [_as_float(val[0], default[0]), _as_float(val[1], default[1]), _as_float(val[2], default[2])]
    return list(default)


def _shift(part: dict[str, Any], dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> bool:
    """Translate a part in *local* blueprint units. Returns False when `at` is unusable."""
    at = part.get("at")
    if not isinstance(at, (list, tuple)) or len(at) < 3:
        return False
    try:
        part["at"] = [
            round(float(at[0]) + dx, 5),
            round(float(at[1]) + dy, 5),
            round(float(at[2]) + dz, 5),
        ]
    except (TypeError, ValueError):
        return False
    return True


def _gap(a_lo: list[float], a_hi: list[float], b_lo: list[float], b_hi: list[float]) -> tuple[float, list[float]]:
    """Euclidean gap between two AABBs and the translation that closes it (mirrors the auditor)."""
    return bs._aabb_gap(a_lo, a_hi, b_lo, b_hi)


def _set_at(part: dict[str, Any], index: int, value: float) -> bool:
    """Set one component of a part's `at` in local blueprint units."""
    at = part.get("at")
    if not isinstance(at, (list, tuple)) or len(at) <= index:
        return False
    try:
        new_at = [float(v) for v in at]
    except (TypeError, ValueError):
        return False
    new_at[index] = round(float(value), 5)
    part["at"] = new_at
    return True


def _boxes_gap(a: list[tuple[list[float], list[float]]], b: list[tuple[list[float], list[float]]]) -> tuple[float, list[float]]:
    """Smallest gap between two parts' AABB sets, with the direction that closes it."""
    best_d = math.inf
    best_vec = [0.0, 0.0, 0.0]
    for a_lo, a_hi in a:
        for b_lo, b_hi in b:
            d, vec = _gap(a_lo, a_hi, b_lo, b_hi)
            if d < best_d:
                best_d, best_vec = d, vec
    return best_d, best_vec


def _build_ctx(bp: dict[str, Any]) -> _Ctx:
    scale = max(0.05, _as_float((bp.get("asset") or {}).get("scale"), 1.0))
    ground_z = _as_float((bp.get("asset") or {}).get("ground_z"), 0.0)
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    ctx = _Ctx(bp=bp, scale=scale, ground_z=ground_z, parts=parts)
    for p in parts:
        ctx.boxes.append(bs.part_world_boxes(p, scale))
        ctx.names.append(_name(p))
        ctx.by_name.setdefault(_name(p), p)
    for i, p in enumerate(parts):
        nm = _name(p)
        if _LEG_RE.search(nm):
            ctx.leg_idx.add(i)
    # The auditor decides which parts are the torso (`blueprint_torso_indexes`), including its
    # garment exclusion - use the same set, or a repair could compute its target from a
    # different torso than the audit measures.
    ctx.torso_idx = bs.blueprint_torso_indexes(bp)
    ctx.body_idx, ctx.leg_group_idx = _split_body_and_legs(ctx)
    return ctx


def _flat_boxes(ctx: _Ctx, indices: set[int] | list[int]) -> list[tuple[list[float], list[float]]]:
    """Flatten the per-part AABB lists of the given part indices into one flat list."""
    out: list[tuple[list[float], list[float]]] = []
    for i in indices:
        if 0 <= i < len(ctx.boxes):
            out.extend(ctx.boxes[i])
    return out


def _split_body_and_legs(ctx: _Ctx) -> tuple[set[int], set[int]]:
    """Split the parts into "body" and "everything else" using the contact graph.

    The body is the connected component (gap <= CONNECT_GAP_M) that contains the torso,
    computed with the leg parts removed first. Removing the legs is what keeps the two
    apart: a hip joint physically touches both the belly and the upper leg, so a plain
    "connected to the torso" rule would drag the whole creature into one group and leave
    nothing that could be lifted independently.

    Everything that is not body - the leg chains plus the claws and toes that hang off
    them - stays with the floor and is never lifted.
    """
    n = len(ctx.parts)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for i in range(n):
        if i in ctx.leg_idx:
            continue
        for j in range(i + 1, n):
            if j in ctx.leg_idx:
                continue
            d, _ = _boxes_gap(ctx.boxes[i], ctx.boxes[j])
            if d <= CONNECT_GAP_M:
                union(i, j)

    body_roots = {find(i) for i in ctx.torso_idx}
    body_idx = {i for i in range(n) if i not in ctx.leg_idx and find(i) in body_roots}
    leg_group_idx = set(range(n)) - body_idx
    return body_idx, leg_group_idx


def _finding_weight(findings: list[dict[str, str]]) -> int:
    return sum(_SEVERITY_WEIGHT.get(str(f.get("severity") or "").lower(), 1) for f in findings)


# ------------------------------------------------------------------- global operators


def ground_stance(bp: dict[str, Any], *, tolerance: float = 0.005) -> float:
    """Put the creature's stance on the ground plane. Returns the applied world shift.

    Every audit finding is a *difference* between parts, so the translation itself cannot
    change any of them - but it does decide whether a paw counts as "resting on the ground
    Z=0.0" (the auditor's `MISPLACED_PAW` check is the one absolute-Z test in the suite).
    Models routinely author a whole creature below Z=0, so the first thing a repair does is
    seat it on the floor, exactly like `agentrig-kit critic` does later in the pipeline.

    Two steps, in this order:

    1. No leg segment may hang below the paws. `agentrig-kit` auto-grounds the *mesh*, so a
       shin that dips under the paw lifts the paw off the floor again - which is precisely
       the `MISPLACED_PAW` defect the auditor warns about. The auditor's own fix hint says
       to raise those segments, so this does the same.
    2. Translate the whole blueprint so the paws rest exactly on `asset.ground_z`. The
       contact height comes from the paws, not from the lowest point of the whole asset, so
       a drooping tail cannot drag the body off the floor.
    """
    ctx = _build_ctx(bp)
    if not ctx.parts:
        return 0.0
    paw_idx = {i for i, p in enumerate(ctx.parts) if _PAW_RE.search(_name(p))}
    if paw_idx:
        paw_bottom = min(lo[2] for i in paw_idx for lo, _hi in ctx.boxes[i])
        for i in sorted(ctx.leg_idx - paw_idx):
            o_bottom = min(lo[2] for lo, _hi in ctx.boxes[i])
            if o_bottom < paw_bottom - 0.001:
                _shift(ctx.parts[i], dz=(paw_bottom + 0.02 - o_bottom) / ctx.scale)
    wheel_idx = {i for i, p in enumerate(ctx.parts) if bs._WHEEL_NAME_RE.search(_name(p))}
    if wheel_idx:
        contact_idx = wheel_idx
    elif paw_idx:
        contact_idx = paw_idx
    elif ctx.leg_idx:
        contact_idx = ctx.leg_group_idx
    else:
        contact_idx = set()
    if not contact_idx:
        lo, _hi = bs.estimate_blueprint_bounds(bp)
        dz = ctx.ground_z - lo[2]
        if abs(dz) <= tolerance:
            return 0.0
        for p in ctx.parts:
            _shift(p, dz=dz / ctx.scale)
        return dz
    contact = min(lo[2] for i in contact_idx for lo, _hi in ctx.boxes[i])
    dz = ctx.ground_z - contact
    if abs(dz) <= tolerance:
        return 0.0
    local = dz / ctx.scale
    for p in ctx.parts:
        _shift(p, dz=local)
    return dz


# ------------------------------------------------------------------ local operators


def _op_midline(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """MIDLINE_PART_OFF_CENTER: restore bilateral symmetry on an unpaired midline part.

    The auditor measures the part's world AABB centre, not its `at[1]`. For a part that is
    rolled sideways about Z (a tail swept to one side) `at[1]` can already be 0.0 while the
    AABB centre sits off the midline - zeroing `at[1]` would then be a no-op and the repair
    would never converge. So the sideways roll is removed first ("unpaired midline parts
    MUST have rot[0] = 0 and rot[2] = 0 - use Y pitch only, NEVER tilt sideways"), and only
    a part that is still off-centre after that gets translated.
    """
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None

    def _centre_y() -> float:
        lo, hi = boxes[0]
        return 0.5 * (lo[1] + hi[1])

    cy = _centre_y()
    if abs(cy) <= 0.025:
        return None
    rot = _vec3(part.get("rot"))
    if abs(rot[0]) > 1e-6 or abs(rot[2]) > 1e-6:
        # Un-roll the part: the roll is what pushed its AABB off the midline.
        part["rot"] = [0.0, rot[1], 0.0]
        new_boxes = bs.part_world_boxes(part, ctx.scale)
        if new_boxes:
            lo, hi = new_boxes[0]
            new_cy = 0.5 * (lo[1] + hi[1])
            if abs(new_cy) <= 0.025:
                return RepairAction(
                    "MIDLINE_PART_OFF_CENTER", f.get("part", ""),
                    "removed the sideways roll that pushed the part off the midline",
                    f"rot [{rot[0]:.1f}, {rot[1]:.1f}, {rot[2]:.1f}] -> [0.0, {rot[1]:.1f}, 0.0], "
                    f"AABB centre Y {cy:+.3f}m -> {new_cy:+.3f}m",
                )
            cy = new_cy
    delta = -cy
    if abs(delta) <= 1e-6:
        return None
    if not _shift(part, dy=delta / ctx.scale):
        return None
    return RepairAction(
        "MIDLINE_PART_OFF_CENTER", f.get("part", ""),
        "moved part back onto the midline",
        f"at[1] += {delta / ctx.scale:+.3f}m (AABB centre Y {cy:+.3f}m -> 0.000m)",
    )


def _op_detached(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """DETACHED_PRIMARY_PART: weld a detached group back onto the main body.

    `agentrig-kit critic` rejects every part that is not part of the main connected body, so
    a detached cluster has to travel as one: shifting a single member breaks the cluster apart
    again (a leg chain that is internally consistent but floating from the hip).
    """
    groups = bs.blueprint_detached_groups(bp)
    if not groups:
        return None
    name = str(f.get("part") or "")
    target = next((g for g in groups if name in g["names"]), None)
    if target is None:
        return None
    gap = float(target["gap"])
    if gap <= 0.0:
        return None
    vec = [float(v) for v in target["delta"]]
    nearest = str(target["nearest"])
    # Seat the group with a solid overlap so the critic sees one body.
    factor = (gap + OVERLAP_M) / gap
    world = [vec[k] * factor for k in range(3)]
    # ... but a part that carries the ground contact may not be lifted off the floor.
    limit = bs.blueprint_max_lift(bp, list(target["members"]))
    if world[2] > 0.0 and limit < math.inf:
        member_parts = [ctx.parts[i] for i in target["members"] if 0 <= i < len(ctx.parts)]
        all_wheels = bool(member_parts) and all(bs._WHEEL_NAME_RE.search(_name(mp)) for mp in member_parts)
        if all_wheels and world[2] > limit + 0.01:
            grew = 0
            max_wheel_top = -math.inf
            wheel_min_z_all = math.inf
            for i in target["members"]:
                part = ctx.parts[i] if 0 <= i < len(ctx.parts) else None
                if part is None:
                    continue
                pbs = ctx.boxes_of(part)
                if not pbs:
                    continue
                w_lo_z = min(b[0][2] for b in pbs)
                w_hi_z = max(b[1][2] for b in pbs)
                wheel_min_z_all = min(wheel_min_z_all, w_lo_z)
                cur_r = max(0.04, 0.5 * (w_hi_z - w_lo_z))
                new_r = min(0.58, max(cur_r, cur_r + 0.5 * world[2]))
                ratio = new_r / cur_r
                prim = bs._PRIMITIVE_ALIASES.get(str(part.get("primitive") or "").lower(), str(part.get("primitive") or "").lower())
                if prim == "lathe" and isinstance(part.get("profile"), list) and ratio > 1.005:
                    part["profile"] = [
                        [round(_as_float(pt[0], 0.05) * ratio, 5), _as_float(pt[1], 0.0)]
                        for pt in part["profile"]
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2
                    ]
                    _shift(part, dx=world[0] / ctx.scale, dy=world[1] / ctx.scale, dz=(new_r - cur_r) / ctx.scale)
                    grew += 1
                    max_wheel_top = max(max_wheel_top, w_lo_z + 2.0 * new_r)
                elif prim == "capsule" and ratio > 1.005:
                    part["r"] = round(_as_float(part.get("r"), 0.15) * ratio, 5)
                    _shift(part, dx=world[0] / ctx.scale, dy=world[1] / ctx.scale, dz=(new_r - cur_r) / ctx.scale)
                    grew += 1
                    max_wheel_top = max(max_wheel_top, w_lo_z + 2.0 * new_r)
                else:
                    max_wheel_top = max(max_wheel_top, w_hi_z)
            if grew > 0:
                nearest_part = ctx.by_name.get(nearest)
                if nearest_part is not None:
                    nboxes = ctx.boxes_of(nearest_part)
                    if nboxes and nboxes[0][0][2] > max_wheel_top - 0.015:
                        drop = (nboxes[0][0][2] - (max_wheel_top - OVERLAP_M))
                        min_allowed_drop_z = wheel_min_z_all + max(0.22, 0.46 * max(0.12, max_wheel_top - wheel_min_z_all))
                        if nboxes[0][0][2] - drop >= min_allowed_drop_z:
                            for op in ctx.parts:
                                if not bs._WHEEL_NAME_RE.search(_name(op)):
                                    _shift(op, dz=-drop / ctx.scale)
                return RepairAction(
                    "DETACHED_PRIMARY_PART", f.get("part", ""),
                    f"scaled grounded wheel(s) upward to weld cleanly into '{nearest}'",
                    f"expanded tire radius while keeping Z=ground_z contact ({grew} wheel(s))",
                )
        elif world[2] > limit + 0.01 and (
            gap > limit + 0.002
            or any(
                str(mp.get("primitive") or "") == "botanical_branch"
                or re.search(r"(?:^|_)(?:trunk|root|plinth|foundation)(?:_|$|\d)", _name(mp), re.I)
                for mp in member_parts
            )
        ):
            nearest_part = ctx.by_name.get(nearest)
            nearest_idx = ctx.index_of(nearest_part) if nearest_part is not None else -1
            groups_all, _tol = bs.blueprint_part_groups(bp)
            nearest_grp = next((g for g in groups_all if nearest_idx in g), None)
            if nearest_grp and bs.blueprint_max_lift(bp, nearest_grp) == math.inf:
                moved_upper = 0
                for ui in nearest_grp:
                    up = ctx.parts[ui] if 0 <= ui < len(ctx.parts) else None
                    if up is None:
                        continue
                    local_u = [-world[k] / ctx.scale for k in range(3)]
                    at_u = up.get("at")
                    if (not up.get("mirror_y")) and isinstance(at_u, list) and abs(_as_float(at_u[1], 0.0)) < 0.015:
                        local_u[1] = 0.0
                    if _shift(up, *local_u):
                        moved_upper += 1
                if moved_upper > 0:
                    return RepairAction(
                        "DETACHED_PRIMARY_PART", f.get("part", ""),
                        f"lowered detached upper group ({moved_upper} part(s)) onto grounded '{f.get('part', '')}'",
                        f"upper cluster at += [{-world[0]:+.3f}, {-world[1]:+.3f}, {-world[2]:+.3f}]m "
                        f"(gap {gap:.3f}m -> 0.000m, {OVERLAP_M * 1000:.0f}mm overlap)",
                    )
        world[2] = min(world[2], limit)
    moved = 0
    for i in target["members"]:
        part = ctx.parts[i] if 0 <= i < len(ctx.parts) else None
        if part is None:
            continue
        local = [world[k] / ctx.scale for k in range(3)]
        at = part.get("at")
        if (not part.get("mirror_y")) and isinstance(at, list) and abs(_as_float(at[1], 0.0)) < 0.015:
            local[1] = 0.0  # a midline part never moves sideways
        if _shift(part, *local):
            moved += 1
    if not moved:
        return None
    return RepairAction(
        "DETACHED_PRIMARY_PART", f.get("part", ""),
        f"welded the detached group ({len(target['members'])} part(s)) into '{nearest}'",
        f"at += [{world[0]:+.3f}, {world[1]:+.3f}, {world[2]:+.3f}]m "
        f"(gap {gap:.3f}m -> 0.000m, {OVERLAP_M * 1000:.0f}mm overlap, {moved} part(s) moved)",
    )


def _op_tail_forward(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """TAIL_SWEEPS_FORWARD: point the tail backwards (-X) and re-anchor it at the rear pelvis."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    if not torso_boxes:
        return None
    rear_x = min(lo[0] for lo, _hi in torso_boxes)
    part["rot"] = [0.0, -90.0, 0.0]
    _set_at(part, 0, rear_x / ctx.scale)
    return RepairAction(
        "TAIL_SWEEPS_FORWARD", f.get("part", ""),
        "rotated the tail to trail behind -X and re-anchored it at the rear pelvis",
        f"rot -> [0, -90, 0], at[0] -> {rear_x / ctx.scale:.3f}m (rear pelvis X)",
    )


def _op_wing_vertical(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """WING_VERTICAL_STICKS: lay a wing out laterally instead of pointing it at the sky."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    part["rot"] = [-90.0, 0.0, -15.0]
    return RepairAction(
        "WING_VERTICAL_STICKS", f.get("part", ""),
        "rotated the wing to sweep outward along +Y",
        "rot -> [-90, 0, -15]",
    )


def _op_torso_tilt(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """TORSO_SIDEWAYS_TILT: restore bilateral symmetry on a midline torso part."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    rot = _vec3(part.get("rot"))
    if abs(rot[0]) <= 25.0 and abs(rot[2]) <= 30.0:
        return None
    # When Stage-1/2 accidentally puts forward lean (~15..30 deg) into X roll instead of Y pitch,
    # rescue a bounded forward Y pitch rather than keeping sideways roll.
    new_ry = max(-20.0, min(20.0, abs(rot[0]))) if (abs(rot[0]) >= 10.0 and abs(rot[1]) < 1.0) else rot[1]
    part["rot"] = [0.0, round(new_ry, 2), 0.0]
    return RepairAction(
        "TORSO_SIDEWAYS_TILT", f.get("part", ""),
        "removed the sideways roll/twist from a midline torso part",
        f"rot [{rot[0]:.1f}, {rot[1]:.1f}, {rot[2]:.1f}] -> [0.0, {new_ry:.1f}, 0.0]",
    )


def _op_arm_collapsed(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """ARM_COLLAPSED_INWARD: push a paired arm back out to the shoulder line."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    if not torso_boxes:
        return None
    half_y = max(max(abs(lo[1]), abs(hi[1])) for lo, hi in torso_boxes)
    target_center = half_y + 0.08
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    center_y = 0.5 * (boxes[0][0][1] + boxes[0][1][1])
    delta = target_center - center_y
    if delta <= 1e-6:
        return None
    if not _shift(part, dy=delta / ctx.scale):
        return None
    return RepairAction(
        "ARM_COLLAPSED_INWARD", f.get("part", ""),
        "pushed the collapsed arm outward to the shoulder line",
        f"at[1] += {delta / ctx.scale:+.3f}m (centre Y {center_y:.3f}m -> {target_center:.3f}m)",
    )


def _op_biped_limb_chain_inverted(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """BIPED_LIMB_CHAIN_INVERTED: re-stack thigh above shin or lower distal arm below shoulder."""
    nm = f.get("part", "")
    part = ctx.by_name.get(nm)
    if part is None:
        return None
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    if not torso_boxes:
        return None
    if re.search(r"(?:thigh|femur|upper_?leg)", nm, re.I):
        shins = [
            (p, ctx.boxes_of(p)[0])
            for p in ctx.parts
            if ctx.boxes_of(p) and re.search(r"(?:^|_)(?:shin|calf|tibia|lower_?leg)(?:_|$)", _name(p), re.I)
        ]
        t_boxes = ctx.boxes_of(part)
        if not shins or not t_boxes:
            return None
        sp, sb = shins[0]
        t_lo, t_hi = t_boxes[0]
        s_lo, s_hi = sb
        torso_min_z = min(b[0][2] for b in torso_boxes)
        sh_h = max(0.20, s_hi[2] - s_lo[2])
        th_h = max(0.20, t_hi[2] - t_lo[2])
        # Stack thigh directly below torso hip, and shin overlapping right below thigh
        new_t_lo = torso_min_z - th_h + 0.04
        new_s_lo = max(0.05, new_t_lo - sh_h + 0.04)
        ds_z = (new_s_lo - s_lo[2]) / ctx.scale
        dt_z = (new_t_lo - t_lo[2]) / ctx.scale
        moved = False
        if abs(ds_z) > 1e-3 and _shift(sp, dz=ds_z):
            moved = True
        if abs(dt_z) > 1e-3 and _shift(part, dz=dt_z):
            moved = True
        if not moved:
            return None
        return RepairAction(
            "BIPED_LIMB_CHAIN_INVERTED", nm,
            "stacked shin cleanly below thigh between foot and hip",
            f"shin dZ={ds_z:+.3f}m, thigh dZ={dt_z:+.3f}m",
        )
    if re.search(r"(?:forearm|lower_?arm|wrist|hand)", nm, re.I):
        pboxes = ctx.boxes_of(part)
        if not pboxes:
            return None
        lo, hi = pboxes[0]
        torso_max_z = max(b[1][2] for b in torso_boxes)
        upper_arms = [
            ctx.boxes_of(p)[0]
            for p in ctx.parts
            if ctx.boxes_of(p) and re.search(r"(?:upper_?arm|bicep|shoulder)", _name(p), re.I)
        ]
        if re.search(r"(?:wrist|hand)", nm, re.I):
            forearms = [
                ctx.boxes_of(p)[0]
                for p in ctx.parts
                if ctx.boxes_of(p) and re.search(r"(?:forearm|lower_?arm)", _name(p), re.I)
            ]
            if forearms and forearms[0][1][2] <= torso_max_z + 0.05:
                target_hi = forearms[0][0][2] + 0.04
            elif upper_arms:
                target_hi = upper_arms[0][0][2] - 0.14
            else:
                target_hi = torso_max_z - 0.28
        elif upper_arms:
            target_hi = min(torso_max_z - 0.06, upper_arms[0][0][2] + 0.04)
        else:
            target_hi = torso_max_z - 0.10
        dz = (target_hi - hi[2]) / ctx.scale
        if dz >= -0.02 or not _shift(part, dz=dz):
            return None
        return RepairAction(
            "BIPED_LIMB_CHAIN_INVERTED", nm,
            "lowered distal arm/hand below shoulder height",
            f"dZ={dz:+.3f}m",
        )
    return None

def _op_arm_above_shoulder(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """ARM_ABOVE_SHOULDER: lower an overhead-centered upper arm capsule down onto the shoulder socket."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    if not torso_boxes:
        return None
    torso_top = max(hi[2] for _lo, hi in torso_boxes)
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    arm_top = max(b[1][2] for b in boxes)
    delta = (torso_top + 0.02) - arm_top
    if delta >= -0.02:
        return None
    if not _shift(part, dz=delta / ctx.scale):
        return None
    return RepairAction(
        "ARM_ABOVE_SHOULDER", f.get("part", ""),
        "lowered overhead upper arm onto shoulder socket",
        f"at[2] += {delta / ctx.scale:+.3f}m (top Z {arm_top:.3f}m -> {torso_top + 0.02:.3f}m)",
    )


def _op_leg_collapsed(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """LEG_COLLAPSED_INWARD: separate a midline-collapsed paired leg out to hip width."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    half_y = max((max(abs(lo[1]), abs(hi[1])) for lo, hi in torso_boxes), default=0.24)
    target_center = max(0.11, min(0.20, half_y * 0.48))
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    center_y = 0.5 * (boxes[0][0][1] + boxes[0][1][1])
    delta = target_center - center_y
    if delta <= 1e-6:
        return None
    if not isinstance(part.get("at"), (list, tuple)):
        part["at"] = [0.0, 0.0, 0.0]
    if not _shift(part, dy=delta / ctx.scale):
        return None
    return RepairAction(
        "LEG_COLLAPSED_INWARD", f.get("part", ""),
        "separated collapsed paired leg out to hip width",
        f"at[1] += {delta / ctx.scale:+.3f}m (centre Y {center_y:.3f}m -> {target_center:.3f}m)",
    )


def _op_biped_unmirrored_limb(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """BIPED_UNMIRRORED_LIMB: split an unmirrored midline plural biped limb into a mirrored +Y pair."""
    nm = f.get("part", "")
    part = ctx.by_name.get(nm)
    if part is None or part.get("mirror_y"):
        return None
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    torso_half_y = max((max(abs(lo[1]), abs(hi[1])) for lo, hi in torso_boxes), default=0.18)
    is_arm = bool(re.search(r"(?:arm|hand)", nm, re.I))
    target_y = (
        max(0.20, torso_half_y * 0.68 + 0.08)
        if is_arm
        else max(0.10, min(0.18, torso_half_y * 0.60))
    )
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    center_y = 0.5 * (boxes[0][0][1] + boxes[0][1][1])
    half_y_part = 0.5 * (boxes[0][1][1] - boxes[0][0][1])
    trimmed = False
    if half_y_part > target_y * 0.72:
        prim = str(part.get("primitive") or "")
        if prim == "beveled_box" and isinstance(part.get("size"), list) and len(part["size"]) == 3:
            part["size"][1] = round(max(0.05, float(part["size"][1]) * 0.50), 4)
            trimmed = True
        elif prim == "loft" and isinstance(part.get("stations"), list):
            for st in part["stations"]:
                if isinstance(st, dict) and "ry" in st:
                    st["ry"] = round(max(0.035, float(st["ry"]) * 0.50), 4)
                    trimmed = True
    part["mirror_y"] = True
    if not isinstance(part.get("at"), (list, tuple)):
        part["at"] = [0.0, 0.0, 0.0]
    delta = target_y - center_y
    if not _shift(part, dy=delta / ctx.scale):
        return None
    note = " and narrowed lateral span" if trimmed else ""
    return RepairAction(
        "BIPED_UNMIRRORED_LIMB", nm,
        f"converted unmirrored plural limb into a mirrored bilateral pair{note}",
        f"mirror_y=true, at[1] += {delta / ctx.scale:+.3f}m (centre Y {center_y:.3f}m -> {target_y:.3f}m)",
    )


def _op_head_feature_misplaced(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """HEAD_FEATURE_MISPLACED: snap a detached eye/facial feature directly onto the +X front face of `head`."""
    nm = f.get("part", "")
    part = ctx.by_name.get(nm)
    if part is None:
        return None
    _prop_excl = re.compile(
        r"(?:^|_)(?:broom|staff|wand|sword|axe|spear|bow|arrow|hammer|mace|shield|lantern|torch|cane|club|scythe|pickaxe|dovetail|ponytail|pigtail|braid)(?:_|$|\d)",
        re.I,
    )
    head_box = None
    for i, p in enumerate(ctx.parts):
        pnm = _name(p)
        if re.search(r"(?:^|_)head(?:_|$|\d)", pnm, re.I) and not _prop_excl.search(pnm):
            if ctx.boxes[i]:
                head_box = ctx.boxes[i][0]
                break
    if head_box is None:
        return None
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    hlo, hhi = head_box
    head_cx = 0.5 * (hlo[0] + hhi[0])
    head_cy = 0.5 * (hlo[1] + hhi[1])
    head_cz = 0.5 * (hlo[2] + hhi[2])
    head_hx = max(0.04, 0.5 * (hhi[0] - hlo[0]))
    head_hy = max(0.04, 0.5 * (hhi[1] - hlo[1]))
    head_hz = max(0.04, 0.5 * (hhi[2] - hlo[2]))
    f_cx = 0.5 * (boxes[0][0][0] + boxes[0][1][0])
    f_cy = 0.5 * (boxes[0][0][1] + boxes[0][1][1])
    f_cz = 0.5 * (boxes[0][0][2] + boxes[0][1][2])
    target_x = head_cx + head_hx * 0.88
    target_y = (head_cy + max(0.025, head_hy * 0.42)) if part.get("mirror_y") else head_cy
    target_z = head_cz + head_hz * 0.12
    dx = (target_x - f_cx) / ctx.scale
    dy = (target_y - f_cy) / ctx.scale
    dz = (target_z - f_cz) / ctx.scale
    if not _shift(part, dx=dx, dy=dy, dz=dz):
        return None
    return RepairAction(
        "HEAD_FEATURE_MISPLACED", nm,
        "snapped misplaced facial feature onto +X front face of head",
        f"moved center from [{f_cx:+.2f}, {f_cy:+.2f}, {f_cz:+.2f}] to [{target_x:+.2f}, {target_y:+.2f}, {target_z:+.2f}]",
    )


def _op_sideways_shaft(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """SIDEWAYS_SHAFT_ORIENTATION: fix capsule(axis='y', rot=[0,+-90,0]) shaft so it points along X."""
    nm = f.get("part", "")
    part = ctx.by_name.get(nm)
    if part is None or str(part.get("primitive") or "") != "capsule":
        return None
    old_axis = str(part.get("axis") or "z")
    if old_axis.lower() != "y":
        return None
    part["axis"] = "z"
    return RepairAction(
        "SIDEWAYS_SHAFT_ORIENTATION", nm,
        "changed capsule axis from 'y' to 'z' so rot aligns shaft fore-and-aft along X",
        "axis='y' -> axis='z'",
    )


def _op_head_feature_buried(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """HEAD_FEATURE_BURIED: shift a buried eye/facial feature forward onto the +X front face of the head."""
    nm = f.get("part", "")
    part = ctx.by_name.get(nm)
    if part is None:
        return None
    _prop_excl = re.compile(
        r"(?:^|_)(?:broom|staff|wand|sword|axe|spear|bow|arrow|hammer|mace|shield|lantern|torch|cane|club|scythe|pickaxe|dovetail|ponytail|pigtail|braid)(?:_|$|\d)",
        re.I,
    )
    head_box = None
    for i, p in enumerate(ctx.parts):
        pnm = _name(p)
        if re.search(r"(?:^|_)head(?:_|$|\d)", pnm, re.I) and not _prop_excl.search(pnm):
            if ctx.boxes[i]:
                head_box = ctx.boxes[i][0]
                break
    if head_box is None:
        return None
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    hlo, hhi = head_box
    head_cx = 0.5 * (hlo[0] + hhi[0])
    head_hx = max(0.04, 0.5 * (hhi[0] - hlo[0]))
    eye_cx = 0.5 * (boxes[0][0][0] + boxes[0][1][0])
    target_x = head_cx + head_hx * 0.88
    delta_x = target_x - eye_cx
    if delta_x <= 1e-4:
        return None
    if not _shift(part, dx=delta_x / ctx.scale):
        return None
    return RepairAction(
        "HEAD_FEATURE_BURIED", nm,
        "moved buried facial feature forward onto the +X front face of the head",
        f"at[0] += {delta_x / ctx.scale:+.3f}m (centre X {eye_cx:+.3f}m -> {target_x:+.3f}m)",
    )


def _op_protruding_secondary(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """PROTRUDING_SECONDARY_BEFORE_FACE: pull a floating prop back behind the muzzle."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    head_front = None
    for i, p in enumerate(ctx.parts):
        if _HEAD_NECK_RE.search(_name(p)):
            mx = max(b[1][0] for b in ctx.boxes[i])
            head_front = mx if head_front is None else max(head_front, mx)
    if head_front is None:
        return None
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    max_x = max(b[1][0] for b in boxes)
    target = head_front - 0.15
    delta = target - max_x
    if delta >= 0.0:
        return None
    if not _shift(part, dx=delta / ctx.scale):
        return None
    return RepairAction(
        "PROTRUDING_SECONDARY_BEFORE_FACE", f.get("part", ""),
        "pulled the prop back behind the face",
        f"at[0] += {delta / ctx.scale:+.3f}m (front X {max_x:.3f}m -> {target:.3f}m)",
    )


def _op_loft_double_offset(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """LOFT_STATION_DOUBLE_OFFSET: re-zero a loft's stations to local coordinates."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    stations = part.get("stations")
    if not isinstance(stations, list) or not stations:
        return None
    zs = [_as_float(st.get("z"), 0.0) for st in stations if isinstance(st, dict)]
    if not zs:
        return None
    z0 = min(zs)
    if abs(z0) < 1e-6:
        return None
    rot = _vec3(part.get("rot"))
    ux, uy, uz = bs._rot_xyz(0.0, 0.0, 1.0, rot[0], rot[1], rot[2])
    for st in stations:
        if isinstance(st, dict):
            st["z"] = round(_as_float(st.get("z"), 0.0) - z0, 5)
    # Keep the part exactly where it was: the local +Z axis moved by z0, so `at` moves back.
    at = part.get("at")
    if isinstance(at, (list, tuple)) and len(at) >= 3:
        at[0] = round(_as_float(at[0], 0.0) + z0 * ux, 5)
        at[1] = round(_as_float(at[1], 0.0) + z0 * uy, 5)
        at[2] = round(_as_float(at[2], 0.0) + z0 * uz, 5)
    return RepairAction(
        "LOFT_STATION_DOUBLE_OFFSET", f.get("part", ""),
        "re-zeroed loft stations to local Z and re-anchored the part",
        f"stations.z -= {z0:.3f}m, at += [{z0 * ux:+.3f}, {z0 * uy:+.3f}, {z0 * uz:+.3f}]m",
    )


def _op_inverted_limb(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """INVERTED_VERTICAL_LIMB_LOFT: stand an upside-down limb upright, in place."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    stations = part.get("stations")
    if not isinstance(stations, list) or not stations:
        return None
    zs = [_as_float(st.get("z"), 0.0) for st in stations if isinstance(st, dict)]
    if not zs:
        return None
    z_lo, z_hi = min(zs), max(zs)
    rot = _vec3(part.get("rot"))
    _ux, _uy, uz = bs._rot_xyz(0.0, 0.0, 1.0, rot[0], rot[1], rot[2])
    at = part.get("at")
    if not isinstance(at, (list, tuple)) or len(at) < 3:
        return None
    span = abs(z_hi - z_lo)
    if uz < -0.75:
        world_bottom = _as_float(at[2], 0.0) + z_hi * uz
        span_adj = span * max(abs(uz), 0.2)
        # Reverse the station order so the wide end stays at the bottom, and re-zero Z locally.
        new_stations = []
        for st in reversed(stations):
            if not isinstance(st, dict):
                continue
            copy_st = dict(st)
            copy_st["z"] = round((z_hi - _as_float(st.get("z"), 0.0)) * max(abs(uz), 0.2), 5)
            new_stations.append(copy_st)
    else:
        # Rotated horizontal vertical-leg loft (e.g., rot=[0, 90, 0]): stand upright at rot=[0, 0, 0].
        world_bottom = _as_float(at[2], 0.0) - 0.5 * span
        span_adj = span
        new_stations = []
        for st in stations:
            if not isinstance(st, dict):
                continue
            copy_st = dict(st)
            copy_st["z"] = round(_as_float(st.get("z"), 0.0) - z_lo, 5)
            new_stations.append(copy_st)
    part["stations"] = new_stations
    part["rot"] = [0.0, 0.0, 0.0]
    part["at"] = [
        _as_float(at[0], 0.0), _as_float(at[1], 0.0), round(world_bottom, 5),
    ]
    return RepairAction(
        "INVERTED_VERTICAL_LIMB_LOFT", f.get("part", ""),
        "stood the limb upright and re-zeroed its stations",
        f"rot -> [0, 0, 0], stations.z -> 0..{span_adj:.3f}m, at[2] -> {world_bottom:.3f}m",
    )


def _op_wing_cloth(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """WOVEN_CLOTH_WING_MEMBRANE: replace plaid woven_cloth with stitched_leather or scales_chitin."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    mats = bp.get("materials")
    if not isinstance(mats, dict):
        mats = {}
        bp["materials"] = mats
    old_mat = str(part.get("material") or "")
    for mk, mv in mats.items():
        if isinstance(mv, dict) and str(mv.get("preset") or "") in ("stitched_leather", "scales_chitin"):
            part["material"] = mk
            return RepairAction(
                "WOVEN_CLOTH_WING_MEMBRANE", f.get("part", ""),
                "switched wing membrane off woven_cloth",
                f"material {old_mat} -> {mk}",
            )
    mats["wing_leather_auto"] = {"preset": "stitched_leather", "tint": [0.32, 0.14, 0.12], "roughness": 0.62}
    part["material"] = "wing_leather_auto"
    return RepairAction(
        "WOVEN_CLOTH_WING_MEMBRANE", f.get("part", ""),
        "switched wing membrane to stitched_leather preset",
        f"material {old_mat} -> wing_leather_auto",
    )


def _op_misplaced_paw(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """MISPLACED_PAW: drop a floating paw onto the ground plane.

    The auditor flags a paw that sits above Z=0.055m, and warns that any leg segment
    reaching below the paw will make the auto-grounding lift the paw off the floor again.
    So the segments are raised first and the paw is dropped afterwards.
    """
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    bottom = min(b[0][2] for b in boxes)
    if bottom <= 0.055 + 1e-6:
        return None  # already resting on the floor
    paw_idx = {ctx.index_of(part)}
    raised: list[str] = []
    for i in sorted(ctx.leg_idx - paw_idx):
        o_bottom = min(lo[2] for lo, _hi in ctx.boxes[i])
        if o_bottom < ctx.ground_z - 0.001:
            if _shift(ctx.parts[i], dz=(ctx.ground_z + 0.02 - o_bottom) / ctx.scale):
                raised.append(_name(ctx.parts[i]))
    drop = ctx.ground_z - bottom
    if drop <= 1e-4:
        return None
    if not _shift(part, dz=drop / ctx.scale):
        return None
    extra = f", raised {', '.join(raised)} so the paw stays the lowest part" if raised else ""
    return RepairAction(
        "MISPLACED_PAW", f.get("part", ""),
        "dropped the paw onto the ground plane",
        f"at[2] += {drop / ctx.scale:+.3f}m (bottom {bottom:.3f}m -> {ctx.ground_z:.3f}m){extra}",
    )


def _local_axis_for_world(rot: list[float], world_axis: int) -> int:
    """Which local axis maps onto a world axis under this Euler rotation.

    The part's `scale` vector is applied in LOCAL space, so squeezing "the world Y width"
    of a loft rotated 90 degrees about Y means scaling local Z, not local Y.
    """
    best_axis, best_dot = 0, -2.0
    for local in range(3):
        v = [0.0, 0.0, 0.0]
        v[local] = 1.0
        rx, ry, rz = bs._rot_xyz(*v, rot[0], rot[1], rot[2])
        dot = (rx, ry, rz)[world_axis]
        if dot > best_dot:
            best_axis, best_dot = local, dot
    return best_axis


def _op_bloated_torso(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """BLOATED_BLOB_TORSO: squash an over-wide torso back to a believable silhouette.

    The auditor flags a torso that is wider laterally than the body is long (quadruped) or
    wider than the torso stack is tall (upright). The offending axis is squeezed with the
    part's own `scale` vector, and the result is verified - a rotated part can map its
    local axes anywhere, so the squeeze is only kept if it actually narrowed the part.
    """
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    span_y = max(b[1][1] for b in boxes) - min(b[0][1] for b in boxes)
    span_x = max(b[1][0] for b in boxes) - min(b[0][0] for b in boxes)
    span_z = max(b[1][2] for b in boxes) - min(b[0][2] for b in boxes)
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    if not torso_boxes:
        return None
    torso_x = max(hi[0] for _lo, hi in torso_boxes) - min(lo[0] for lo, _hi in torso_boxes)
    torso_z = max(hi[2] for _lo, hi in torso_boxes) - min(lo[2] for lo, _hi in torso_boxes)
    all_lo, all_hi = bs.estimate_blueprint_bounds(ctx.bp)
    total_x = max(0.05, all_hi[0] - all_lo[0])
    upright = str((ctx.bp.get("asset") or {}).get("category") or "").strip().lower() == "biped"

    if upright:
        eff_z = max(span_z, torso_z, 0.25)
        too_wide = span_y > 1.45 * eff_z
        too_deep = span_x > 1.15 * max(span_y, 0.14) and span_x > 0.70 * eff_z
        if too_wide:
            axis, current, target = 1, span_y, 1.40 * eff_z
        elif too_deep:
            axis, current, target = 0, span_x, 0.65 * eff_z
        else:
            return None
    else:
        eff_x = max(span_x, torso_x, 0.18)
        if not (span_y > 1.15 * eff_x and span_y > 0.42 * total_x):
            return None
        axis, current, target = 1, span_y, min(1.10 * eff_x, 0.40 * total_x)

    if target >= current or current <= 1e-6:
        return None
    factor = max(0.35, min(0.95, target / current))
    rot = _vec3(part.get("rot"))
    local_axis = _local_axis_for_world(rot, axis)
    before_scale = part.get("scale")
    scale = _vec3(before_scale, (1.0, 1.0, 1.0))
    scale[local_axis] = round(scale[local_axis] * factor, 5)
    part["scale"] = scale
    # Verify the squeeze actually took effect on the world axis we meant to narrow.
    new_boxes = bs.part_world_boxes(part, ctx.scale)
    new_lo = [min(b[0][k] for b in new_boxes) for k in range(3)]
    new_hi = [max(b[1][k] for b in new_boxes) for k in range(3)]
    new_span = new_hi[axis] - new_lo[axis]
    if new_span > current * 0.98:
        if before_scale is None:
            part.pop("scale", None)
        else:
            part["scale"] = before_scale
        return None
    return RepairAction(
        "BLOATED_BLOB_TORSO", f.get("part", ""),
        "squeezed the bloated torso back to a believable silhouette",
        f"{'XYZ'[axis]} span {current:.3f}m -> {new_span:.3f}m (target <= {target:.3f}m, "
        f"local scale[{local_axis}] x{factor:.2f})",
    )


def _op_body_clearance(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """BURIED_LEGS / STUBBY_QUADRUPED_LEGS: lift the body so the belly clears the legs.

    The legs define the floor; the body is raised until the auditor's own clearance rule
    holds. The lift is solved as a fixed point (raising the body also raises the torso top,
    which raises the required clearance) and is capped so the body can never float off the
    leg chains - a body that detaches is worse than a body that is still too low.
    """
    torso_boxes = _flat_boxes(ctx, ctx.torso_idx)
    leg_boxes = _flat_boxes(ctx, ctx.leg_idx)
    if not torso_boxes or not leg_boxes:
        return None
    torso_min = min(lo[2] for lo, _hi in torso_boxes)
    torso_max = max(hi[2] for _lo, hi in torso_boxes)
    leg_min = min(lo[2] for lo, _hi in leg_boxes)
    leg_max = max(hi[2] for _lo, hi in leg_boxes)
    leg_span = max(0.05, leg_max - leg_min)
    all_lo, all_hi = bs.estimate_blueprint_bounds(ctx.bp)
    total_z = max(0.05, all_hi[2] - all_lo[2])

    base_exposed = torso_min - leg_min            # may be negative (belly below the paws)
    torso_top = max(0.20, torso_max - leg_min)

    # Need base_exposed + d >= 0.24 * (torso_top + d)   ->  d >= (0.24*torso_top - base)/0.76
    d_stubby = (0.24 * torso_top - base_exposed) / 0.76
    # Need base_exposed + d >= 0.11 * (total_z + d)      ->  d >= (0.11*total_z - base)/0.89
    d_buried = (0.11 * total_z - base_exposed) / 0.89
    # Need base_exposed + d >= 0.25 * leg_span
    d_legfrac = 0.25 * leg_span - base_exposed
    need = max(d_stubby, d_buried, d_legfrac)
    if need <= 0.002:
        return None  # the clearance already holds - never nudge the body for nothing
    lift = need * 1.05 + 0.005

    # Never lift the body off its own legs.
    cap = (leg_max + 0.02) - torso_min
    if lift > cap:
        lift = max(0.0, cap)
    if lift <= 0.002:
        return None

    local = lift / ctx.scale
    moved = 0
    for p in ctx.body_parts:
        if _shift(p, dz=local):
            moved += 1
    if not moved:
        return None
    return RepairAction(
        f.get("code", "BURIED_LEGS"), f.get("part", "body"),
        f"lifted the body so the belly clears the legs by {lift:.3f}m",
        f"{moved} part(s) raised {local:+.3f}m (belly bottom {torso_min:.3f}m -> {torso_min + lift:.3f}m, "
        f"legs span {leg_span:.3f}m)",
    )


#: Findings that need authoring judgement (a new primitive, a rebuilt limb, a reshaped
#: torso). The deterministic loop reports them as unresolved instead of faking a fix.
UNRESOLVABLE_CODES = frozenset({
    "LATHE_PLANAR_PART",
})


def _op_tree_box_or_blob(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """TREE_BOX_PRIMITIVE / TREE_BLOB_CANOPY: upgrade blocky boxes or lollipop spheres/cones into botanical_branch / leaf_spray."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    nm = str(part.get("name") or "tree_part")
    tbs = ctx.boxes_of(part)
    blo, bhi = tbs[0] if tbs else ([-0.4, -0.4, 0.0], [0.4, 0.4, 0.8])
    is_wood = bool(re.search(r"(?:trunk|root|bough|branch|limb|stem|twig)", nm, re.I)) and not re.search(r"(?:leaf|leaves|foliage|canopy|crown|blossom)", nm, re.I)
    if is_wood:
        part["primitive"] = "botanical_branch"
        cx = 0.5 * (blo[0] + bhi[0])
        cy = 0.5 * (blo[1] + bhi[1])
        z0, z1 = blo[2], max(blo[2] + 0.4, bhi[2])
        rad = max(0.06, 0.25 * min(bhi[0] - blo[0], bhi[1] - blo[1]))
        part["at"] = [0.0, 0.0, 0.0]
        part["rot"] = [0.0, 0.0, 0.0]
        part["scale"] = [1.0, 1.0, 1.0]
        part["points"] = [
            [round(cx, 4), round(cy, 4), round(z0, 4), round(rad * 1.3, 4)],
            [round(cx + 0.04, 4), round(cy + 0.02, 4), round(0.5 * (z0 + z1), 4), round(rad * 0.85, 4)],
            [round(cx + 0.08, 4), round(cy - 0.02, 4), round(z1, 4), round(rad * 0.45, 4)],
        ]
        part["segments"] = 16
        part["flute_count"] = 6
        part["flute_amp"] = 0.22
        part["fork_depth"] = 2
        part["fork_count"] = 3
        for stale in ("size", "bevel", "r", "r_bottom", "r_top", "h", "len", "axis"):
            part.pop(stale, None)
        return RepairAction(str(f.get("code") or "TREE_BOX_PRIMITIVE"), nm, "converted blocky trunk/branch into fluted botanical_branch", "primitive=botanical_branch")

    asset_nm = str((bp.get("asset") or {}).get("name") or "")
    lstyle = bs._infer_leaf_style(asset_nm, nm)
    part["primitive"] = "leaf_spray"
    part["at"] = [round(0.5 * (blo[0] + bhi[0]), 4), round(0.5 * (blo[1] + bhi[1]), 4), round(0.5 * (blo[2] + bhi[2]), 4)]
    part["rot"] = [0.0, 0.0, 0.0]
    part["scale"] = [1.0, 1.0, 1.0]
    part["spread"] = [
        round(max(0.28, 0.52 * (bhi[0] - blo[0])), 4),
        round(max(0.28, 0.52 * (bhi[1] - blo[1])), 4),
        round(max(0.22, 0.52 * (bhi[2] - blo[2])), 4),
    ]
    part["leaf_count"] = 180
    part["leaf_len"] = 0.13
    part["leaf_width"] = 0.068
    part["leaf_style"] = lstyle
    part["twig_branches"] = 5
    for stale in ("size", "bevel", "r", "r_bottom", "r_top", "h", "rings", "segments", "subdiv_levels", "smooth_passes"):
        part.pop(stale, None)
    return RepairAction(str(f.get("code") or "TREE_BLOB_CANOPY"), nm, "converted blob/box canopy into sculpted 3D leaf_spray", f"primitive=leaf_spray style={lstyle}")


def _op_vehicle_box_wheels(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_BOX_WHEELS: convert rectangular `beveled_box` wheels into round `lathe` tires."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    boxes = ctx.boxes_of(part)
    if not boxes:
        return None
    lo, hi = boxes[0]
    sx = max(0.05, hi[0] - lo[0])
    sy = max(0.05, hi[1] - lo[1])
    sz = max(0.05, hi[2] - lo[2])
    diam_w = max(sz, 0.36)
    tire_w = max(0.14, min(sx, sy, 0.45)) / ctx.scale
    radius = (0.5 * diam_w) / ctx.scale
    cx = 0.5 * (lo[0] + hi[0]) / ctx.scale
    cy = 0.5 * (lo[1] + hi[1]) / ctx.scale
    cz = (lo[2] / ctx.scale) + radius
    hub_r = round(max(0.02, radius * 0.14), 4)
    sh_r = round(radius * 0.86, 4)
    outer_r = round(radius, 4)
    hw = 0.5 * tire_w
    cw = 0.36 * tire_w
    part["primitive"] = "lathe"
    part["at"] = [round(cx, 5), round(cy, 5), round(cz, 5)]
    part["rot"] = [-90.0, 0.0, 0.0]
    part["scale"] = [1.0, 1.0, 1.0]
    part["segments"] = 24
    part["profile"] = [
        [hub_r, round(-hw, 4)],
        [sh_r, round(-hw, 4)],
        [outer_r, round(-cw, 4)],
        [outer_r, round(cw, 4)],
        [sh_r, round(hw, 4)],
        [hub_r, round(hw, 4)],
    ]
    for stale in ("size", "bevel", "axis", "radius", "length"):
        part.pop(stale, None)
    return RepairAction(
        "VEHICLE_BOX_WHEELS", f.get("part", ""),
        "converted box wheel into a cylindrical lathe tire",
        f"primitive=lathe r={outer_r:.3f}m w={tire_w:.3f}m rot=[-90, 0, 0]",
    )


def _op_vehicle_wheel_orientation(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_WHEEL_ORIENTATION: align cylindrical wheel axle along world Y so it rolls along X."""
    part = ctx.by_name.get(f.get("part", ""))
    if part is None:
        return None
    prim = str(part.get("primitive") or "").strip().lower()
    prim = bs._PRIMITIVE_ALIASES.get(prim, prim)
    if prim == "capsule":
        part["axis"] = "y"
        part["rot"] = [0.0, 0.0, 0.0]
    else:
        part["rot"] = [-90.0, 0.0, 0.0]
        prof = part.get("profile")
        if prim == "lathe" and isinstance(prof, list) and prof:
            zs = [_as_float(pt[1], 0.0) for pt in prof if isinstance(pt, (list, tuple)) and len(pt) >= 2]
            if zs:
                zmid = 0.5 * (min(zs) + max(zs))
                if abs(zmid) > 0.01:
                    part["profile"] = [[pt[0], round(_as_float(pt[1], 0.0) - zmid, 4)] for pt in prof]
    return RepairAction(
        "VEHICLE_WHEEL_ORIENTATION", f.get("part", ""),
        "aligned wheel axle along world Y",
        f"primitive={prim} rot={part.get('rot')}",
    )


def _op_vehicle_ground_scrape(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_GROUND_SCRAPE: lift/trim chassis & cabin bottom off the floor while keeping axles visible and wheel welds."""
    wheel_boxes = [
        b for p, pbs in zip(ctx.parts, ctx.boxes)
        if bs._WHEEL_NAME_RE.search(_name(p))
        for b in pbs
    ]
    if not wheel_boxes:
        return None
    wheel_min_z = min(b[0][2] for b in wheel_boxes)
    wheel_max_z = max(b[1][2] for b in wheel_boxes)
    wheel_h = max(0.12, wheel_max_z - wheel_min_z)
    is_sport = bs._is_sports_car_subject(str((bp.get("asset") or {}).get("name") or ""), "")
    if is_sport:
        frame_clear = min(0.065, max(0.04, 0.12 * wheel_h))
        cabin_clear = min(0.085, max(0.055, frame_clear + 0.015))
    else:
        frame_clear = min(max(0.20, 0.48 * wheel_h), max(0.14, wheel_max_z - 0.08))
    frame_lo_z = wheel_min_z + frame_clear
    chassis_boxes = [
        pbs[0] for p, pbs in zip(ctx.parts, ctx.boxes)
        if re.search(r"(?:chassis|frame|undercarriage|subframe)", _name(p), re.I)
        and not bs._WHEEL_NAME_RE.search(_name(p))
    ]
    chassis_top = max(frame_lo_z + 0.10, max(b[1][2] for b in chassis_boxes)) if chassis_boxes else wheel_max_z
    if not is_sport:
        if chassis_boxes:
            cabin_clear = min(max(0.24, 0.72 * wheel_h), max(frame_clear + 0.08, min(wheel_max_z - 0.05, chassis_top - wheel_min_z - 0.04)))
        else:
            cabin_clear = min(max(0.22, 0.56 * wheel_h), max(0.15, wheel_max_z - 0.06))
    cabin_lo_z = wheel_min_z + cabin_clear

    def _raise_part_bottom(p: dict[str, Any], lo: list[float], hi: list[float], target_lo_z: float) -> bool:
        prim = str(p.get("primitive") or "").strip().lower()
        prim = bs._PRIMITIVE_ALIASES.get(prim, prim)
        sz = p.get("size")
        rot = _vec3(p.get("rot"))
        if (
            prim == "beveled_box"
            and isinstance(sz, (list, tuple)) and len(sz) >= 3
            and abs(rot[0]) < 5.0 and abs(rot[1]) < 5.0
            and hi[2] >= target_lo_z + 0.10
        ):
            sc = _vec3(p.get("scale"), (1.0, 1.0, 1.0))
            new_h_world = hi[2] - target_lo_z
            new_cz_world = 0.5 * (target_lo_z + hi[2])
            p["size"] = [sz[0], sz[1], round(new_h_world / (ctx.scale * max(sc[2], 0.01)), 5)]
            _set_at(p, 2, new_cz_world / ctx.scale)
            return True
        dz = target_lo_z - lo[2]
        return _shift(p, dz=dz / ctx.scale)

    moved: list[str] = []
    highest_new_lo = frame_lo_z
    for p, pbs in zip(ctx.parts, ctx.boxes):
        nm = _name(p)
        if not bs._VEH_BODY_NAME_RE.search(nm) or bs._WHEEL_NAME_RE.search(nm):
            continue
        is_cabin = bool(re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage)", nm, re.I)) and not bool(
            re.search(r"(?:chassis|frame|undercarriage|subframe)", nm, re.I)
        )
        target_lo_z = cabin_lo_z if is_cabin else frame_lo_z
        lo, hi = pbs[0]
        if lo[2] >= target_lo_z - 0.005:
            continue
        if _raise_part_bottom(p, lo, hi, target_lo_z):
            moved.append(nm)
            highest_new_lo = max(highest_new_lo, target_lo_z)
    if not moved:
        return None
    for p, pbs in zip(ctx.parts, ctx.boxes):
        nm = _name(p)
        if re.search(r"(?:bumper|grille|undercarriage|step)", nm, re.I) and not bs._WHEEL_NAME_RE.search(nm):
            blo, bhi = pbs[0]
            if bhi[2] < frame_lo_z + 0.04:
                _shift(p, dz=(frame_lo_z + 0.04 - bhi[2]) / ctx.scale)
    return RepairAction(
        "VEHICLE_GROUND_SCRAPE", f.get("part", "chassis"),
        "created underbody ground clearance above wheel bottom",
        f"raised bottom of {', '.join(moved)} to Z={highest_new_lo:.3f}m",
    )


def _op_vehicle_bumper_elevated(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_BUMPER_ELEVATED: move roof-mounted bumpers/hood/grille/lights down to chassis height."""
    body_boxes = [
        pbs[0] for p, pbs in zip(ctx.parts, ctx.boxes)
        if bs._VEH_BODY_NAME_RE.search(_name(p)) and not bs._WHEEL_NAME_RE.search(_name(p))
    ]
    wheel_boxes = [
        b for p, pbs in zip(ctx.parts, ctx.boxes)
        if bs._WHEEL_NAME_RE.search(_name(p))
        for b in pbs
    ]
    if not body_boxes:
        return None
    body_lo_z = min(b[0][2] for b in body_boxes)
    body_hi_z = max(b[1][2] for b in body_boxes)
    wheel_max_z = max((b[1][2] for b in wheel_boxes), default=body_lo_z + 0.4)
    target_mid_z = max(body_lo_z + 0.25, 0.5 * (body_lo_z + wheel_max_z) + 0.20)
    target_mid_z = min(target_mid_z, body_lo_z + 0.35 * max(0.5, body_hi_z - body_lo_z))
    pname = str(f.get("part") or "")
    target = ctx.by_name.get(pname)
    if target is None:
        return None
    tboxes = ctx.boxes_of(target)
    if not tboxes:
        return None
    t_cz = 0.5 * (tboxes[0][0][2] + tboxes[0][1][2])
    dz = target_mid_z - t_cz
    if dz > -0.15:
        return None
    moved = [pname]
    _shift(target, dz=dz / ctx.scale)
    # Bring along only small secondary trim/lamps welded to the elevated bumper/hood (never pull another bumper up/down twice)
    for op, obxs in zip(ctx.parts, ctx.boxes):
        onm = _name(op)
        if op is target or bs._WHEEL_NAME_RE.search(onm) or bs._VEH_BODY_NAME_RE.search(onm):
            continue
        if re.search(r"(?:roof|mirror|window|door|beacon|lightbar|sign|bumper|hood)", onm, re.I):
            continue
        oc_z = 0.5 * (obxs[0][0][2] + obxs[0][1][2])
        if oc_z > body_lo_z + 0.55 * max(0.5, body_hi_z - body_lo_z) and _boxes_gap(tboxes, obxs)[0] <= 0.06:
            _shift(op, dz=dz / ctx.scale)
            moved.append(onm)
    return RepairAction(
        "VEHICLE_BUMPER_ELEVATED", pname,
        "lowered bumper/grille assembly from roof down to chassis height",
        f"shifted {', '.join(moved)} by dZ={dz:+.3f}m",
    )


def _op_vehicle_facing_backwards(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_FACING_BACKWARDS: flip X around center and center at X=0.0 so front faces +X."""
    all_lo, all_hi = bs.estimate_blueprint_bounds(bp)
    mid_x_world = 0.5 * (all_lo[0] + all_hi[0])
    mid_x_local = mid_x_world / ctx.scale
    for p in ctx.parts:
        at = p.get("at")
        if not isinstance(at, (list, tuple)) or len(at) < 3:
            continue
        prim = str(p.get("primitive") or "").strip().lower()
        prim = bs._PRIMITIVE_ALIASES.get(prim, prim)
        rot = _vec3(p.get("rot"))
        new_x = round(mid_x_local - _as_float(at[0], 0.0), 5)
        new_y = _as_float(at[1], 0.0)
        x_sym = (
            (prim == "beveled_box" and abs(rot[0]) < 1.0 and abs(rot[1]) < 1.0 and abs(rot[2] % 90.0) < 1.0)
            or (prim in ("lathe", "capsule", "sphere", "torus") and abs(rot[1]) < 1.0 and abs(rot[2]) < 1.0)
        )
        if not x_sym:
            new_rz = round(((rot[2] + 360.0) % 360.0) - 180.0, 4)
            p["rot"] = [rot[0], rot[1], new_rz]
            if not p.get("mirror_y"):
                new_y = round(-new_y, 5)
        p["at"] = [new_x, new_y, _as_float(at[2], 0.0)]
    return RepairAction(
        "VEHICLE_FACING_BACKWARDS", "front",
        "flipped vehicle X coordinates around center so front faces +X",
        f"mirrored X around {mid_x_world:.3f}m and centered at X=0.0",
    )


def _set_world_box_x(p: dict[str, Any], target_lo_x: float, target_hi_x: float, global_scale: float) -> bool:
    """Resize/reposition a chassis part along world X (`beveled_box`, `loft` along X, `capsule` along X)."""
    prim = bs._PRIMITIVE_ALIASES.get(str(p.get("primitive") or "").strip().lower(), str(p.get("primitive") or "").strip().lower())
    sz = p.get("size")
    rot = _vec3(p.get("rot"))
    if target_hi_x - target_lo_x < 0.05:
        return False
    sc = _vec3(p.get("scale"), (1.0, 1.0, 1.0))
    new_span_x = target_hi_x - target_lo_x
    new_cx = 0.5 * (target_lo_x + target_hi_x) / global_scale
    if (
        prim == "beveled_box"
        and isinstance(sz, (list, tuple)) and len(sz) >= 3
        and abs(rot[0]) < 5.0 and abs(rot[1]) < 5.0 and abs(rot[2]) < 5.0
    ):
        new_sx = new_span_x / (global_scale * max(sc[0], 0.01))
        p["size"] = [round(new_sx, 5), sz[1], sz[2]]
        return _set_at(p, 0, new_cx)
    if prim == "capsule":
        ax = str(p.get("axis") or "z").strip().lower()
        is_x_aligned = (ax == "x") or (ax == "z" and abs(abs(rot[1]) - 90.0) < 10.0 and abs(rot[0]) < 10.0)
        if is_x_aligned:
            r_val = _as_float(p.get("r"), 0.04)
            new_len = max(0.05, new_span_x / global_scale - 2.0 * r_val)
            p["len"] = round(new_len, 5)
            return _set_at(p, 0, new_cx)
    if prim == "loft" and isinstance(p.get("stations"), list) and len(p["stations"]) >= 2:
        if abs(abs(rot[1]) - 90.0) < 10.0 and abs(rot[0]) < 10.0:
            sts = p["stations"]
            zs = [_as_float(s.get("z"), 0.0) for s in sts if isinstance(s, dict)]
            if zs and (max(zs) - min(zs)) > 0.05:
                half = 0.5 * new_span_x / (global_scale * max(sc[2], 0.01))
                z0, z1 = min(zs), max(zs)
                z_span = z1 - z0
                for s in sts:
                    if isinstance(s, dict):
                        t = (_as_float(s.get("z"), 0.0) - z0) / z_span
                        s["z"] = round(-half + 2.0 * half * t, 5)
                return _set_at(p, 0, new_cx)
    return False


def _op_vehicle_chassis_protruding(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_CHASSIS_PROTRUDING: trim chassis rails cleanly inside the front/rear bumpers & body ends."""
    cab_hood_boxes = [
        pbs[0] for p, pbs in zip(ctx.parts, ctx.boxes)
        if (
            re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage|hood|bonnet|nose|bumper)", _name(p), re.I)
            and not re.search(r"(?:chassis|frame|undercarriage|subframe)", _name(p), re.I)
            and not bs._WHEEL_NAME_RE.search(_name(p))
        )
    ]
    if not cab_hood_boxes:
        return None
    outer_lo_x = min(b[0][0] for b in cab_hood_boxes)
    outer_hi_x = max(b[1][0] for b in cab_hood_boxes)
    pname = str(f.get("part") or "chassis_frame")
    target = ctx.by_name.get(pname)
    if target is None:
        return None
    tbs = ctx.boxes_of(target)
    if not tbs:
        return None
    ch_lo_x, ch_hi_x = tbs[0][0][0], tbs[0][1][0]
    new_lo_x = max(ch_lo_x, outer_lo_x + 0.12)
    new_hi_x = min(ch_hi_x, outer_hi_x - 0.12)
    if new_hi_x <= new_lo_x + 0.5:
        return None
    if new_lo_x <= ch_lo_x + 0.005 and new_hi_x >= ch_hi_x - 0.005:
        return None
    if not _set_world_box_x(target, new_lo_x, new_hi_x, ctx.scale):
        return None
    # Also slightly tuck overly wide chassis beams inward so wheel arches/tires read cleanly from the side
    cab_ws = [
        pbs[0][1][1] - pbs[0][0][1]
        for p, pbs in zip(ctx.parts, ctx.boxes)
        if re.search(r"(?:body|shell|cabin|cab)", _name(p), re.I)
    ]
    has_axles = any(re.search(r"axle", _name(p), re.I) for p in ctx.parts)
    sz = target.get("size")
    if cab_ws and has_axles and isinstance(sz, list) and len(sz) >= 3:
        max_cab_w = max(cab_ws)
        cur_w = tbs[0][1][1] - tbs[0][0][1]
        if cur_w > 0.80 * max_cab_w:
            sc = _vec3(target.get("scale"), (1.0, 1.0, 1.0))
            target["size"] = [sz[0], round(0.70 * max_cab_w / (ctx.scale * max(sc[1], 0.01)), 5), sz[2]]
    return RepairAction(
        "VEHICLE_CHASSIS_PROTRUDING", pname,
        "trimmed chassis frame inside front and rear bumpers",
        f"X span [{ch_lo_x:.2f}, {ch_hi_x:.2f}] -> [{new_lo_x:.2f}, {new_hi_x:.2f}]",
    )


def _op_vehicle_landmark_buried(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_LANDMARK_BURIED: expose buried hood/nose, windshield, and grille/lamps."""
    pname = str(f.get("part") or "")
    target = ctx.by_name.get(pname)
    if target is None:
        return None
    tboxes = ctx.boxes_of(target)
    if not tboxes:
        return None
    tb = tboxes[0]
    cab_items = [
        (p, pbs[0]) for p, pbs in zip(ctx.parts, ctx.boxes)
        if re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage|front_?face)", _name(p), re.I)
        and not re.search(r"(?:chassis|frame|undercarriage|subframe)", _name(p), re.I)
    ]
    hood_items = [
        (p, pbs[0]) for p, pbs in zip(ctx.parts, ctx.boxes)
        if re.search(r"(?:^|_)(?:hood|bonnet|nose|engine_hood)(?:_|$|\d)", _name(p), re.I)
        and not re.search(r"(?:bumper|grille|ornament|scoop|mirror|light|lamp)", _name(p), re.I)
    ]
    if not cab_items:
        return None
    cab_lo_x = min(b[0][0] for _p, b in cab_items)
    cab_hi_x = max(b[1][0] for _p, b in cab_items)
    cab_len = max(0.5, cab_hi_x - cab_lo_x)
    cab_w = max(b[1][1] - b[0][1] for _p, b in cab_items)

    # Case A: buried hood/nose inside body_shell/cabin
    if re.search(r"(?:^|_)(?:hood|bonnet|nose|engine_hood)(?:_|$|\d)", pname, re.I):
        h_lo_x, h_hi_x = tb[0][0], tb[1][0]
        new_cab_hi_x = h_lo_x + 0.06
        if (new_cab_hi_x - cab_lo_x) >= max(2.0, 0.55 * cab_len) and (h_hi_x - new_cab_hi_x) >= 0.50:
            trimmed: list[str] = []
            for p, pb in zip(ctx.parts, ctx.boxes):
                nm = _name(p)
                b = pb[0]
                if b[1][0] <= new_cab_hi_x + 0.02:
                    continue
                if re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage|roof_?panel|roof)", nm, re.I) and not re.search(
                    r"(?:chassis|frame|bumper|hood|grille|headlight|beacon|hatch|rack)", nm, re.I
                ):
                    if _set_world_box_x(p, b[0][0], new_cab_hi_x, ctx.scale):
                        trimmed.append(nm)
                elif re.search(r"(?:window|door|step)", nm, re.I) and not re.search(r"(?:windshield|windscreen)", nm, re.I):
                    if b[0][0] < new_cab_hi_x - 0.35:
                        if _set_world_box_x(p, b[0][0], new_cab_hi_x - 0.08, ctx.scale):
                            trimmed.append(nm)
                    else:
                        _shift(p, dx=(new_cab_hi_x - 0.08 - b[1][0]) / ctx.scale)
                        trimmed.append(nm)
                elif re.search(r"mirror", nm, re.I):
                    _shift(p, dx=(new_cab_hi_x - 0.16 - 0.5 * (b[0][0] + b[1][0])) / ctx.scale)
                    trimmed.append(nm)
            # Ensure windshield sits proud on the trimmed cabin front above the hood
            for p, pb in zip(ctx.parts, ctx.boxes):
                nm = _name(p)
                b = pb[0]
                if re.search(r"(?:^|_)(?:windshield|windscreen|front_glass)(?:_|$|\d)", nm, re.I):
                    target_lo = new_cab_hi_x - 0.08
                    target_hi = new_cab_hi_x + 0.08
                    if not _set_world_box_x(p, target_lo, target_hi, ctx.scale):
                        _shift(p, dx=(target_hi - b[1][0]) / ctx.scale)
                    trimmed.append(nm)
            # Slightly step hood width inward vs cab width so nose shoulders read clearly in front/3/4 views
            hood_w = tb[1][1] - tb[0][1]
            hsz = target.get("size")
            if cab_w >= 1.5 and hood_w >= 0.96 * cab_w and isinstance(hsz, list) and len(hsz) >= 3:
                hsc = _vec3(target.get("scale"), (1.0, 1.0, 1.0))
                target["size"] = [hsz[0], round(0.88 * cab_w / (ctx.scale * max(hsc[1], 0.01)), 5), hsz[2]]
            # Ensure headlights aren't buried inside front_bumper vertically
            bumper_hi_z = max(
                (pb[0][1][2] for p, pb in zip(ctx.parts, ctx.boxes) if re.search(r"front_?bumper", _name(p), re.I)),
                default=tb[0][2],
            )
            for p, pb in zip(ctx.parts, ctx.boxes):
                nm = _name(p)
                if re.search(r"(?:headlight|headlamp)", nm, re.I):
                    b = pb[0]
                    if b[0][2] < bumper_hi_z - 0.03 and tb[1][2] >= bumper_hi_z + 0.25:
                        _shift(p, dz=(bumper_hi_z + 0.02 - b[0][2]) / ctx.scale)
            return RepairAction(
                "VEHICLE_LANDMARK_BURIED", pname,
                "trimmed cabin/roof back behind hood so front nose and windshield protrude clearly",
                f"cabin front X -> {new_cab_hi_x:.2f}m; adjusted {', '.join(trimmed) or pname}",
            )
        # Fallback: push hood + front details forward beyond cab_hi_x
        target_hi_x = cab_hi_x + max(0.75, 0.08 * cab_len)
        dx = target_hi_x - h_hi_x
        if h_lo_x + dx > cab_hi_x - 0.08:
            # Stretch/extend hood back edge to stay overlapped into cabin if needed
            _set_world_box_x(target, min(h_lo_x + dx, cab_hi_x - 0.08), target_hi_x, ctx.scale)
        else:
            _shift(target, dx=dx / ctx.scale)
        moved = [pname]
        for p, pb in zip(ctx.parts, ctx.boxes):
            nm = _name(p)
            if p is target:
                continue
            if re.search(r"(?:front_?bumper|front_?grille|grille|headlight|headlamp)", nm, re.I):
                _shift(p, dx=dx / ctx.scale)
                moved.append(nm)
        return RepairAction(
            "VEHICLE_LANDMARK_BURIED", pname,
            "extended hood and front details forward ahead of cabin face",
            f"shifted {', '.join(moved)} by dX={dx:+.3f}m",
        )

    # Case B: buried windshield
    if re.search(r"(?:^|_)(?:windshield|windscreen|front_glass)(?:_|$|\d)", pname, re.I):
        sx_w = max(0.10, tb[1][0] - tb[0][0])
        target_hi = cab_hi_x + max(0.05, 0.45 * sx_w)
        target_lo = min(cab_hi_x - 0.04, target_hi - sx_w)
        if not _set_world_box_x(target, target_lo, target_hi, ctx.scale):
            _shift(target, dx=(target_hi - tb[1][0]) / ctx.scale)
        return RepairAction(
            "VEHICLE_LANDMARK_BURIED", pname,
            "moved windshield proud onto front cabin face",
            f"{pname} X=[{target_lo:.2f}, {target_hi:.2f}] (cab max X={cab_hi_x:.2f})",
        )

    # Case C: buried front_grille / headlight
    front_face_x = max([cab_hi_x] + [b[1][0] for _p, b in hood_items])
    sx_f = max(0.08, tb[1][0] - tb[0][0])
    target_hi = front_face_x + max(0.04, 0.40 * sx_f)
    target_lo = min(front_face_x - 0.03, target_hi - sx_f)
    if not _set_world_box_x(target, target_lo, target_hi, ctx.scale):
        _shift(target, dx=(target_hi - tb[1][0]) / ctx.scale)
    return RepairAction(
        "VEHICLE_LANDMARK_BURIED", pname,
        "brought front vehicle detail proud in front of hood/body face",
        f"{pname} X=[{target_lo:.2f}, {target_hi:.2f}]",
    )


def _op_vehicle_wheel_at_tip(bp: dict[str, Any], f: dict[str, str], ctx: _Ctx) -> RepairAction | None:
    """VEHICLE_WHEEL_AT_TIP: inset front/rear wheels & axle beams cleanly inside the wheelbase."""
    pname = str(f.get("part") or "")
    target = ctx.by_name.get(pname)
    if target is None:
        return None
    tbs = ctx.boxes_of(target)
    if not tbs:
        return None
    wb = tbs[0]
    wx = 0.5 * (wb[0][0] + wb[1][0])
    wheel_boxes = [
        b for p, pbs in zip(ctx.parts, ctx.boxes)
        if bs._WHEEL_NAME_RE.search(_name(p))
        for b in pbs
    ]
    w_diam = max(0.18, max(b[1][2] for b in wheel_boxes) - min(b[0][2] for b in wheel_boxes)) if wheel_boxes else (wb[1][2] - wb[0][2])

    wheel_cxs = [
        0.5 * (pbs[0][0][0] + pbs[0][1][0])
        for p, pbs in zip(ctx.parts, ctx.boxes)
        if bs._WHEEL_NAME_RE.search(_name(p)) and pbs
    ]
    centered_any: list[str] = []
    wheels_straddle_x = len(wheel_cxs) >= 2 and min(wheel_cxs) < -0.35 and max(wheel_cxs) > 0.35
    if wheels_straddle_x:
        wheel_mid_x = 0.5 * (min(wheel_cxs) + max(wheel_cxs))
        for p, pbs in zip(ctx.parts, ctx.boxes):
            nm = _name(p)
            if not re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage|chassis|undertray|frame|roof)", nm, re.I):
                continue
            if re.search(r"(?:hood|bonnet|bumper|grille|spoiler|wing|diffuser|splitter|mirror|headlight|taillight|window)", nm, re.I):
                continue
            lo_x, hi_x = pbs[0][0][0], pbs[0][1][0]
            if (hi_x - lo_x) >= 1.5 and (lo_x > -0.15 or hi_x < 0.15):
                dx_w = wheel_mid_x - 0.5 * (lo_x + hi_x)
                if _shift(p, dx=dx_w / ctx.scale):
                    centered_any.append(nm)
        if centered_any:
            ctx = _build_ctx(bp)
            target = ctx.by_name.get(pname)
            tbs = ctx.boxes_of(target) if target is not None else []
            if not tbs:
                return RepairAction(
                    "VEHICLE_WHEEL_AT_TIP", pname,
                    "centered off-axis main vehicle body/chassis loft around wheel midline X=0",
                    f"shifted {', '.join(centered_any)} toward X={wheel_mid_x:.2f}m",
                )
            wb = tbs[0]
            wx = 0.5 * (wb[0][0] + wb[1][0])

    cab_items = [
        (p, pbs[0]) for p, pbs in zip(ctx.parts, ctx.boxes)
        if re.search(r"(?:body|shell|cabin|cab|hull|coach|carriage|fuselage)", _name(p), re.I)
        and not re.search(r"(?:chassis|frame|undercarriage|subframe)", _name(p), re.I)
    ]
    hood_items = [
        (p, pbs[0]) for p, pbs in zip(ctx.parts, ctx.boxes)
        if re.search(r"(?:^|_)(?:hood|bonnet|nose|engine_hood)(?:_|$|\d)", _name(p), re.I)
        and not re.search(r"(?:bumper|grille|ornament|scoop|mirror|light|lamp)", _name(p), re.I)
    ]
    shell_boxes = [b for _p, b in (cab_items + hood_items)]
    if not shell_boxes:
        return None
    sh_lo_x = min(b[0][0] for b in shell_boxes)
    sh_hi_x = max(b[1][0] for b in shell_boxes)
    sh_len = max(0.5, sh_hi_x - sh_lo_x)
    cab_hi_x = max((b[1][0] for _p, b in cab_items), default=sh_hi_x)

    if wx > 0.0:
        protruding_hoods = [b for _p, b in hood_items if b[1][0] > cab_hi_x + 0.25]
        if protruding_hoods:
            h_lo = min(b[0][0] for b in protruding_hoods)
            h_hi = max(b[1][0] for b in protruding_hoods)
            target_x = max(h_lo + 0.28 * w_diam, min(h_hi - max(0.58 * w_diam, 0.055 * sh_len), 0.55 * h_hi + 0.45 * h_lo))
        else:
            target_x = sh_hi_x - max(0.88 * w_diam, 0.11 * sh_len)
        if wheels_straddle_x:
            target_x = max(0.25, target_x)
    else:
        target_x = sh_lo_x + max(1.10 * w_diam, 0.14 * sh_len)
        if wheels_straddle_x:
            target_x = min(-0.25, target_x)

    dx = target_x - wx
    if abs(dx) < 0.05:
        if wheels_straddle_x and centered_any:
            return RepairAction(
                "VEHICLE_WHEEL_AT_TIP", pname,
                "centered off-axis main vehicle body/chassis loft around wheel midline X=0",
                f"shifted {', '.join(centered_any)} toward wheel midline",
            )
        return None

    moved = [pname]
    _shift(target, dx=dx / ctx.scale)
    # Move matching axle beam / hub along with the wheel
    for p, pbs in zip(ctx.parts, ctx.boxes):
        nm = _name(p)
        if p is target:
            continue
        if re.search(r"(?:axle|hub|rim|fender)", nm, re.I):
            px = 0.5 * (pbs[0][0][0] + pbs[0][1][0])
            if abs(px - wx) <= 0.45:
                _shift(p, dx=dx / ctx.scale)
                moved.append(nm)
    return RepairAction(
        "VEHICLE_WHEEL_AT_TIP", pname,
        "inset vehicle wheels and axle inward off extreme bumper tip into wheelbase",
        f"shifted {', '.join(moved)} from X={wx:.2f}m to X={target_x:.2f}m (dX={dx:+.3f}m)",
    )


def _operator_for(code: str) -> Callable[[dict[str, Any], dict[str, str], _Ctx], RepairAction | None] | None:
    return {
        "MIDLINE_PART_OFF_CENTER": _op_midline,
        "DETACHED_PRIMARY_PART": _op_detached,
        "TAIL_SWEEPS_FORWARD": _op_tail_forward,
        "WING_VERTICAL_STICKS": _op_wing_vertical,
        "TORSO_SIDEWAYS_TILT": _op_torso_tilt,
        "ARM_COLLAPSED_INWARD": _op_arm_collapsed,
        "ARM_ABOVE_SHOULDER": _op_arm_above_shoulder,
        "BIPED_LIMB_CHAIN_INVERTED": _op_biped_limb_chain_inverted,
        "LEG_COLLAPSED_INWARD": _op_leg_collapsed,
        "BIPED_UNMIRRORED_LIMB": _op_biped_unmirrored_limb,
        "HEAD_FEATURE_MISPLACED": _op_head_feature_misplaced,
        "SIDEWAYS_SHAFT_ORIENTATION": _op_sideways_shaft,
        "HEAD_FEATURE_BURIED": _op_head_feature_buried,
        "PROTRUDING_SECONDARY_BEFORE_FACE": _op_protruding_secondary,
        "LOFT_STATION_DOUBLE_OFFSET": _op_loft_double_offset,
        "INVERTED_VERTICAL_LIMB_LOFT": _op_inverted_limb,
        "WOVEN_CLOTH_WING_MEMBRANE": _op_wing_cloth,
        "MISPLACED_PAW": _op_misplaced_paw,
        "BLOATED_BLOB_TORSO": _op_bloated_torso,
        "BURIED_LEGS": _op_body_clearance,
        "STUBBY_QUADRUPED_LEGS": _op_body_clearance,
        "TREE_BOX_PRIMITIVE": _op_tree_box_or_blob,
        "TREE_BLOB_CANOPY": _op_tree_box_or_blob,
        "VEHICLE_BOX_WHEELS": _op_vehicle_box_wheels,
        "VEHICLE_WHEEL_ORIENTATION": _op_vehicle_wheel_orientation,
        "VEHICLE_GROUND_SCRAPE": _op_vehicle_ground_scrape,
        "VEHICLE_FACING_BACKWARDS": _op_vehicle_facing_backwards,
        "VEHICLE_BUMPER_ELEVATED": _op_vehicle_bumper_elevated,
        "VEHICLE_CHASSIS_PROTRUDING": _op_vehicle_chassis_protruding,
        "VEHICLE_LANDMARK_BURIED": _op_vehicle_landmark_buried,
        "VEHICLE_WHEEL_AT_TIP": _op_vehicle_wheel_at_tip,
    }.get(code)


#: Order in which findings are repaired inside one round. The stance comes first: a paw
#: that floats at mid-leg is a stance problem, and welding it into the leg before the leg
#: is straightened only moves it further away from the floor.
_FINDING_PRIORITY: dict[str, int] = {
    "VEHICLE_FACING_BACKWARDS": 5,
    "TREE_BOX_PRIMITIVE": 4,
    "TREE_BLOB_CANOPY": 4,
    "VEHICLE_BOX_WHEELS": 8,
    "VEHICLE_WHEEL_ORIENTATION": 9,
    "MISPLACED_PAW": 10,
    "VEHICLE_BUMPER_ELEVATED": 11,
    "VEHICLE_CHASSIS_PROTRUDING": 11,
    "VEHICLE_GROUND_SCRAPE": 12,
    "VEHICLE_LANDMARK_BURIED": 13,
    "VEHICLE_WHEEL_AT_TIP": 14,
    "TORSO_SIDEWAYS_TILT": 15,
    "TELESCOPED_LEG_SEGMENTS": 20,
    "HEAD_FEATURE_MISPLACED": 18,
    "SIDEWAYS_SHAFT_ORIENTATION": 22,
    "BIPED_UNMIRRORED_LIMB": 24,
    "ARM_ABOVE_SHOULDER": 28,
    "BIPED_LIMB_CHAIN_INVERTED": 25,
    "HEAD_FEATURE_BURIED": 35,
    "LOFT_STATION_DOUBLE_OFFSET": 30,
    "INVERTED_VERTICAL_LIMB_LOFT": 30,
    "MIDLINE_PART_OFF_CENTER": 40,
    "DETACHED_PRIMARY_PART": 80,
}


def apply_audit_repairs(
    bp: dict[str, Any],
    findings: list[dict[str, str]],
    *,
    max_actions: int = 32,
) -> list[RepairAction]:
    """Apply every deterministic repair the given audit findings allow. Mutates `bp`.

    The application is a small fixpoint: a repair can open a new finding (lifting the body
    off the ground can weld the legs out of the hip socket), so the blueprint is re-audited
    after every action and the fresh findings are worked through as well.
    """
    ctx = _build_ctx(bp)
    actions: list[RepairAction] = []
    handled: set[tuple[str, str]] = set()
    pending: list[dict[str, str]] = _sort_findings(findings)
    while pending and len(actions) < max_actions:
        finding = pending.pop(0)
        code = str(finding.get("code") or "")
        if code in UNRESOLVABLE_CODES:
            continue
        handler = _operator_for(code)
        if handler is None:
            continue
        key = (code, str(finding.get("part") or ""))
        if key in handled:
            continue
        handled.add(key)
        try:
            action = handler(bp, finding, ctx)
        except Exception:  # noqa: BLE001 - a broken operator must never kill the scaffold
            action = None
        if action is None:
            continue
        actions.append(action)
        # Rebuild the geometry: the next finding must be judged against the blueprint
        # as it is now, not against the geometry from before this repair.
        ctx = _build_ctx(bp)
        pending = _sort_findings(pending + _fresh_findings(bp, handled))
    return actions


def _sort_findings(findings: list[dict[str, str]]) -> list[dict[str, str]]:
    """Findings in repair order (stable: same priority keeps the auditor's order)."""
    return sorted(findings, key=lambda f: _FINDING_PRIORITY.get(str(f.get("code") or ""), 50))


def _fresh_findings(bp: dict[str, Any], handled: set[tuple[str, str]]) -> list[dict[str, str]]:
    """Audit findings that no repair has handled yet, for the blueprint as it is now."""
    out: list[dict[str, str]] = []
    for f in bs.audit_blueprint_structure(bp):
        key = (str(f.get("code") or ""), str(f.get("part") or ""))
        if key in handled:
            continue
        out.append(f)
    return out


def repair_blueprint(
    bp: dict[str, Any],
    *,
    max_rounds: int = 4,
    max_actions_per_round: int = 32,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """Run the surgical repair loop on a blueprint.

    Returns ``(blueprint, action_log, status)``:

    * ``"clean"`` - the audit passes; the returned blueprint is the fixed one.
    * ``"unresolved"`` - findings remain that deterministic repairs cannot fix. The returned
      blueprint still carries every repair that *did* work, so the caller can hand it to the
      LLM surgical repair instead of throwing the parts away.
    * ``"stalled"`` - a repair round regressed the audit and was rolled back; the returned
      blueprint is the last state that was known to be no worse than the input.

    The input blueprint is never mutated.
    """
    working = copy.deepcopy(bp)
    log: list[dict[str, Any]] = []
    status = "unresolved"

    for round_no in range(1, max(1, int(max_rounds)) + 1):
        findings = bs.audit_blueprint_structure(working)
        detached_before = len(bs.blueprint_detached_groups(working))
        if not findings:
            status = "clean"
            break
        before_weight = _finding_weight(findings)
        before_codes = {str(f.get("code") or "") for f in findings}
        candidate = copy.deepcopy(working)
        # Seat the stance first, then judge the blueprint in the pose it will actually ship.
        ground_stance(candidate)
        live_findings = bs.audit_blueprint_structure(candidate)
        actions = apply_audit_repairs(candidate, live_findings, max_actions=max_actions_per_round)
        after = bs.audit_blueprint_structure(candidate)
        after_codes = {str(f.get("code") or "") for f in after}
        after_weight = _finding_weight(after)
        detached_after = len(bs.blueprint_detached_groups(candidate))
        introduced = sorted(after_codes - before_codes)
        # A round is only kept when the blueprint got better *and* nothing new broke. A
        # repair that welds a part out of the body is a regression even when the weighted
        # finding count went down, so the detached-part count may never grow.
        improved = (
            after_weight < before_weight
            and not introduced
            and detached_after <= detached_before
        )
        log.append({
            "round": round_no,
            "status": "applied" if improved else "rolled_back",
            "actions": [a.as_dict() for a in actions],
            "findings_before": sorted(before_codes),
            "findings_after": sorted(after_codes),
            "weight_before": before_weight,
            "weight_after": after_weight,
            "detached_before": detached_before,
            "detached_after": detached_after,
        })
        if not improved:
            if not actions:
                log[-1]["status"] = "no_deterministic_fix"
            status = "stalled" if actions else "unresolved"
            break
        working = candidate
    else:
        status = "unresolved"

    if status != "clean" and not bs.audit_blueprint_structure(working):
        status = "clean"
    return working, log, status


def summarize_repair_log(log: list[dict[str, Any]]) -> str:
    """One-line-per-round human summary for CI logs."""
    lines: list[str] = []
    for entry in log:
        actions = entry.get("actions") or []
        if actions:
            detail = "; ".join(f"{a['code']}->{a['part']}" for a in actions)
        else:
            detail = ", ".join(entry.get("findings") or [])
        lines.append(f"round {entry.get('round')} [{entry.get('status')}] {detail}")
    return " | ".join(lines)


def format_findings_for_llm(findings: list[dict[str, str]]) -> str:
    """Render audit findings as a numbered, machine-readable checklist for the LLM repair."""
    if not findings:
        return ""
    lines = []
    for i, f in enumerate(findings, 1):
        lines.append(
            f"{i}. [{f.get('code', '')}] part='{f.get('part', '')}'\n"
            f"   problem: {f.get('issue', '')}\n"
            f"   required fix: {f.get('fix_hint', '')}"
        )
    return "\n".join(lines)
