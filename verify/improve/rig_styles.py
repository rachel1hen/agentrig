"""Joint-spanning 3D rigging, 2-bone IK, Bezier wire sweeps, bone-drift audit,
and curated look-dev style harmonies for AgentRig.

Engineering primitives adapted from the MIT-licensed `petergpt/cpp-3d-styles`
project (`library/source/97/athlete.hpp`, `scripts/check_bones.cpp`, and
`references/rendering.md` / `motion.md`):
  1. Connected skeleton joint graph + exact 2-bone `knee()` IK + `bone(a, b)`
     orthonormal frame compilation -> eliminates floating limbs, upside-down
     vertical legs, and loft double-offset bugs by construction.
  2. Tapered Bezier `wire` / `spline` tubes compiled into smooth `agentrig-kit`
     `loft` geometry for tails, hair/braids, horns, broomsticks, capes, straps.
  3. Rigid bone-length drift checker (`audit_bone_length_drift`) ensuring joint
     links stay rigid within tolerance across poses or Stage 2 -> Stage 3 edits.
  4. Curated 3D look-dev material harmonies + neutral clay/plaster inspection
     guidance for Stage 1 (Design Spec) and Stage 4 (Skin & Tone / PBR Polish).
"""
from __future__ import annotations

import copy
import math
import re
from typing import Any


# ---------------------------------------------------------------------------
# Vector & Euler XYZ math (exact match to Rust `kit/agentrig-kit/src/geom.rs`)
# R = Rz(rz) * Ry(ry) * Rx(rx)
# ---------------------------------------------------------------------------

Vec3 = tuple[float, float, float]


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _v_unit(a: Vec3, fallback: Vec3 = (0.0, 0.0, 1.0)) -> Vec3:
    l = _v_len(a)
    if l < 1e-8 or not math.isfinite(l):
        return fallback
    return (a[0] / l, a[1] / l, a[2] / l)


def _as_f(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _as_v3(val: Any, default: Vec3 = (0.0, 0.0, 0.0)) -> Vec3:
    if isinstance(val, (list, tuple)) and len(val) >= 3:
        return (_as_f(val[0], default[0]), _as_f(val[1], default[1]), _as_f(val[2], default[2]))
    return default


def reach_target(origin: Vec3, target: Vec3, max_dist: float) -> Vec3:
    """Port of `Athlete::reach(a, b, d)`: clamp endpoint to reachable limb length."""
    d_vec = _v_sub(target, origin)
    dist = _v_len(d_vec)
    if dist <= max_dist or dist < 1e-8:
        return target
    return _v_add(origin, _v_scale(d_vec, max_dist / dist))


def solve_two_bone_ik(
    origin: Vec3,
    target: Vec3,
    bend_dir: Vec3,
    len_a: float,
    len_b: float,
) -> Vec3:
    """Exact 2-bone IK hinge solver (port of `Athlete::knee` from `97/athlete.hpp`).

    Given hip/shoulder `origin`, ankle/wrist `target`, anatomical `bend_dir`
    (e.g. `[1, 0, 0]` for forward knee, `[-1, 0, 0]` for backward elbow/hock),
    and segment lengths `len_a`, `len_b`, returns the exact 3D joint position so
    both bone lengths are preserved with zero stretching.
    """
    a = max(0.01, float(len_a))
    b = max(0.01, float(len_b))
    diff = _v_sub(target, origin)
    raw_d = _v_len(diff)
    lo = abs(a - b) + 1e-4
    hi = a + b - 1e-4
    d = max(lo, min(hi, raw_d))
    x_hat = _v_unit(diff, (0.0, 0.0, -1.0))
    # Project bend_dir perpendicular to bone chord x_hat
    bend_proj = _v_sub(bend_dir, _v_scale(x_hat, _v_dot(bend_dir, x_hat)))
    if _v_len(bend_proj) < 1e-6:
        fallback = (1.0, 0.0, 0.0) if abs(x_hat[0]) < 0.85 else (0.0, 0.0, 1.0)
        bend_proj = _v_sub(fallback, _v_scale(x_hat, _v_dot(fallback, x_hat)))
    y_hat = _v_unit(bend_proj, (1.0, 0.0, 0.0))
    t = (a * a - b * b + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, a * a - t * t))
    return _v_add(origin, _v_add(_v_scale(x_hat, t), _v_scale(y_hat, h)))


def bone_basis_and_euler(
    joint_a: Vec3,
    joint_b: Vec3,
    side_hint: Vec3 | None = None,
) -> tuple[Vec3, Vec3, Vec3, list[float], float]:
    """Construct right-handed orthonormal bone basis `(X_col, Y_col, Z_col)` with
    `Z_col = unit(joint_b - joint_a)` and extract exact Euler XYZ degrees
    `[rx, ry, rz]` matching Rust `agentrig-kit/src/geom.rs` (`R = Rz*Ry*Rx`).
    """
    diff = _v_sub(joint_b, joint_a)
    bone_len = _v_len(diff)
    z_col = _v_unit(diff, (0.0, 0.0, 1.0))

    # Choose lateral Y reference so local X stays forward-facing and local Y stays lateral
    if side_hint is not None and _v_len(side_hint) > 1e-6:
        ref_y = _v_unit(side_hint)
    else:
        ref_y = (0.0, 1.0, 0.0) if abs(z_col[1]) < 0.90 else (1.0, 0.0, 0.0)

    x_col = _v_cross(ref_y, z_col)
    if _v_len(x_col) < 1e-6:
        alt = (1.0, 0.0, 0.0) if abs(z_col[0]) < 0.90 else (0.0, 0.0, 1.0)
        x_col = _v_cross(alt, z_col)
    x_col = _v_unit(x_col, (1.0, 0.0, 0.0))
    y_col = _v_unit(_v_cross(z_col, x_col), (0.0, 1.0, 0.0))

    # Matrix M = [x_col, y_col, z_col] (columns are local axes in world coords)
    # Matches geom.rs:
    #   m[0][0]=cz*cy, m[1][0]=sz*cy, m[2][0]=-sy
    #   m[2][1]=cy*sx, m[2][2]=cy*cx
    m00, m01 = x_col[0], y_col[0]
    m10, m11 = x_col[1], y_col[1]
    m20, m21, m22 = x_col[2], y_col[2], z_col[2]

    sy = max(-1.0, min(1.0, -m20))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-6:
        rx = math.atan2(m21, m22)
        rz = math.atan2(m10, m00)
    else:
        rx = 0.0
        rz = math.atan2(-m01, m11)

    rot_deg = [
        round(math.degrees(rx), 3),
        round(math.degrees(ry), 3),
        round(math.degrees(rz), 3),
    ]
    return x_col, y_col, z_col, rot_deg, bone_len


# ---------------------------------------------------------------------------
# Joint Graph Resolution & Bone-Spanning / Bezier-Wire Compilation
# ---------------------------------------------------------------------------

def resolve_joint_graph(raw_joints: dict[str, Any]) -> dict[str, Vec3]:
    """Resolve a hierarchical skeleton joint map into exact world 3D positions.

    Supported joint definitions:
      - `{"at": [x, y, z]}` or `[x, y, z]` (world position)
      - `{"parent": "pelvis", "offset": [dx, dy, dz]}` (relative chain)
      - `{"ik_from": "hip_L", "ik_to": "ankle_L", "bend": [1,0,0], "len_a": 0.25, "len_b": 0.23}`
      - `{"mid_of": ["a", "b"], "t": 0.5, "offset": [0,0,0]}` (interpolated landmark)
    """
    if not isinstance(raw_joints, dict):
        return {}
    resolved: dict[str, Vec3] = {}
    pending: dict[str, Any] = dict(raw_joints)

    # Multi-pass topological resolution (handles arbitrary parent/IK order)
    for _ in range(max(4, len(pending) + 2)):
        progressed = False
        for jname in list(pending.keys()):
            spec = pending[jname]
            if isinstance(spec, (list, tuple)) and len(spec) >= 3:
                resolved[jname] = _as_v3(spec)
                del pending[jname]
                progressed = True
            elif isinstance(spec, dict):
                if "ik_from" in spec and "ik_to" in spec:
                    a_nm = str(spec["ik_from"])
                    b_nm = str(spec["ik_to"])
                    if a_nm in resolved and b_nm in resolved:
                        ja, jb = resolved[a_nm], resolved[b_nm]
                        bend = _as_v3(spec.get("bend"), (1.0, 0.0, 0.0))
                        dist = max(0.02, _v_len(_v_sub(jb, ja)))
                        la = _as_f(spec.get("len_a"), dist * 0.55)
                        lb = _as_f(spec.get("len_b"), dist * 0.55)
                        resolved[jname] = solve_two_bone_ik(ja, jb, bend, la, lb)
                        del pending[jname]
                        progressed = True
                elif "parent" in spec:
                    pnm = str(spec["parent"])
                    if pnm in resolved:
                        off = _as_v3(spec.get("offset") or spec.get("delta"), (0.0, 0.0, 0.0))
                        resolved[jname] = _v_add(resolved[pnm], off)
                        del pending[jname]
                        progressed = True
                elif "mid_of" in spec and isinstance(spec["mid_of"], (list, tuple)) and len(spec["mid_of"]) >= 2:
                    a_nm, b_nm = str(spec["mid_of"][0]), str(spec["mid_of"][1])
                    if a_nm in resolved and b_nm in resolved:
                        t = max(0.0, min(1.0, _as_f(spec.get("t"), 0.5)))
                        ja, jb = resolved[a_nm], resolved[b_nm]
                        base = _v_add(_v_scale(ja, 1.0 - t), _v_scale(jb, t))
                        off = _as_v3(spec.get("offset"), (0.0, 0.0, 0.0))
                        resolved[jname] = _v_add(base, off)
                        del pending[jname]
                        progressed = True
                elif "at" in spec or "pos" in spec:
                    resolved[jname] = _as_v3(spec.get("at") or spec.get("pos"))
                    del pending[jname]
                    progressed = True
                else:
                    # Unknown dict shape -> fallback origin
                    resolved[jname] = (0.0, 0.0, 0.0)
                    del pending[jname]
                    progressed = True
        if not pending or not progressed:
            break

    # Any unresolved cyclic/missing-parent joint falls back to its `at` or origin
    for jname, spec in pending.items():
        if isinstance(spec, dict) and ("at" in spec or "pos" in spec):
            resolved[jname] = _as_v3(spec.get("at") or spec.get("pos"))
        else:
            resolved[jname] = (0.0, 0.0, 0.0)

    # Provide automatic mirrored `_R` lookups for `_L` joints if not explicitly defined
    for jname, pos in list(resolved.items()):
        if jname.endswith("_L"):
            rname = jname[:-2] + "_R"
            if rname not in resolved:
                resolved[rname] = (pos[0], -pos[1], pos[2])
    return resolved


def _eval_bezier(pts: list[Vec3], t: float) -> Vec3:
    """De Casteljau evaluation of an arbitrary-order 3D Bezier curve (port of `bez`)."""
    cur = list(pts)
    while len(cur) > 1:
        nxt: list[Vec3] = []
        for i in range(len(cur) - 1):
            a, b = cur[i], cur[i + 1]
            nxt.append((
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ))
        cur = nxt
    return cur[0]


def _compile_bone_part(part: dict[str, Any], joints: dict[str, Vec3]) -> dict[str, Any]:
    """Compile a bone-spanning part (`from_joint` -> `to_joint`) into an exact
    `agentrig-kit` `loft` with local-zero `stations` and exact `at` + `rot`.
    """
    out = dict(part)
    ja_name = str(out.pop("from_joint", "") or "")
    jb_name = str(out.pop("to_joint", "") or "")
    side_raw = out.pop("side_hint", None)
    ov_start = max(0.0, min(0.12, _as_f(out.pop("overlap_start", None), 0.025)))
    ov_end = max(0.0, min(0.12, _as_f(out.pop("overlap_end", None), 0.025)))
    rings = out.pop("rings", None)
    r_start = out.pop("r_start", None)
    r_end = out.pop("r_end", None)
    r_mid = out.pop("r_mid", None)

    if ja_name not in joints or jb_name not in joints:
        return out

    ja = joints[ja_name]
    jb = joints[jb_name]
    # Canonicalize predominantly vertical downward bones (e.g. hip -> knee, shoulder -> elbow)
    # to sweep UPWARD (+Z) so emitted lofts always stay upright (`rot ~ [0, +/-pitch, 0]`, never inverted 180 deg).
    raw_diff = _v_sub(jb, ja)
    raw_len = _v_len(raw_diff)
    if raw_len > 1e-4 and raw_diff[2] < -0.55 * raw_len:
        ja, jb = jb, ja
        ja_name, jb_name = jb_name, ja_name
        ov_start, ov_end = ov_end, ov_start
        r_start, r_end = r_end, r_start
        if isinstance(rings, list):
            flipped_rings = []
            for idx_r, rg in enumerate(rings):
                if isinstance(rg, dict):
                    rg2 = dict(rg)
                    default_t = idx_r / max(1, len(rings) - 1)
                    tv = _as_f(rg2.get("t", rg2.get("u", default_t)), default_t)
                    rg2["t"] = round(1.0 - tv, 5)
                    flipped_rings.append(rg2)
            rings = flipped_rings
    side_hint = _as_v3(side_raw) if side_raw is not None else None
    _xc, _yc, _zc, rot_deg, bone_len = bone_basis_and_euler(ja, jb, side_hint=side_hint)
    if bone_len < 0.008:
        bone_len = 0.04

    # Prevent bottom leg bone from poking below Z=0 when ending on a ground/paw/foot joint
    if re.search(r"(?:paw|foot|hoof|boot|sole|ankle)", jb_name, re.I) and jb[2] <= 0.06:
        ov_end = min(ov_end, max(0.0, jb[2] - 0.004))
    if re.search(r"(?:paw|foot|hoof|boot|sole|ankle)", ja_name, re.I) and ja[2] <= 0.06:
        ov_start = min(ov_start, max(0.0, ja[2] - 0.004))

    stations: list[dict[str, float]] = []
    if isinstance(rings, list) and len(rings) >= 2:
        # Sort by normalized parameter `t` in [0..1] (allows slight negative/over-1 for overlap)
        parsed_rings: list[tuple[float, dict[str, Any]]] = []
        for idx, rg in enumerate(rings):
            if not isinstance(rg, dict):
                continue
            default_t = idx / max(1, len(rings) - 1)
            tv = _as_f(rg.get("t", rg.get("u", default_t)), default_t)
            parsed_rings.append((tv, rg))
        parsed_rings.sort(key=lambda pair: pair[0])
        # Map [min_t .. max_t] onto [-ov_start .. bone_len + ov_end] when rings use [0..1]
        z_start = -ov_start
        z_span = bone_len + ov_start + ov_end
        last_z = -1e9
        for tv, rg in parsed_rings:
            z_val = z_start + tv * z_span
            if z_val <= last_z + 0.003:
                z_val = last_z + 0.004
            last_z = z_val
            r_def = max(0.01, abs(_as_f(rg.get("r", 0.05), 0.05)))
            rx_v = max(0.008, abs(_as_f(rg.get("rx", r_def), r_def)))
            ry_v = max(0.008, abs(_as_f(rg.get("ry", rx_v), rx_v)))
            stations.append({
                "z": round(z_val, 5),
                "rx": round(rx_v, 5),
                "ry": round(ry_v, 5),
                "ox": round(_as_f(rg.get("ox", rg.get("shift", 0.0)), 0.0), 5),
                "oy": round(_as_f(rg.get("oy", 0.0), 0.0), 5),
                "squareness": round(max(1.2, min(8.0, _as_f(rg.get("squareness"), 2.0))), 3),
            })
    else:
        # Build a clean 3-station anatomical taper from `r_start` -> `r_mid` -> `r_end`
        base_r = max(0.012, abs(_as_f(out.get("r", out.get("radius", 0.05)), 0.05)))
        rs = max(0.008, abs(_as_f(r_start, base_r)))
        re_ = max(0.008, abs(_as_f(r_end, base_r * 0.85)))
        rm = max(0.008, abs(_as_f(r_mid, max(rs, re_) * 1.12)))
        z0 = -ov_start
        zm = bone_len * 0.5
        z1 = bone_len + ov_end
        stations = [
            {"z": round(z0, 5), "rx": round(rs, 5), "ry": round(rs, 5), "ox": 0.0, "oy": 0.0, "squareness": 2.0},
            {"z": round(zm, 5), "rx": round(rm, 5), "ry": round(rm, 5), "ox": 0.0, "oy": 0.0, "squareness": 2.0},
            {"z": round(z1, 5), "rx": round(re_, 5), "ry": round(re_, 5), "ox": 0.0, "oy": 0.0, "squareness": 2.0},
        ]

    # Re-zero stations so z starts at 0.0 and shift `at` along bone Z by stations[0]["z"]
    # (keeps every compiled loft strictly local-zero compliant!)
    z_shift = stations[0]["z"]
    origin = _v_add(ja, _v_scale(_zc, z_shift))
    for st in stations:
        st["z"] = round(st["z"] - z_shift, 5)

    out["primitive"] = "loft"
    out["at"] = [round(origin[0], 5), round(origin[1], 5), round(origin[2], 5)]
    out["rot"] = rot_deg
    out["scale"] = [1.0, 1.0, 1.0]
    out["stations"] = stations
    out["segments"] = int(max(12, min(32, round(_as_f(out.get("segments"), 20)))))
    out.setdefault("subdiv_levels", 1)
    out.setdefault("smooth_passes", 2)
    return out


def _compile_wire_part(part: dict[str, Any], joints: dict[str, Vec3]) -> dict[str, Any]:
    """Compile a Bezier/spline `wire` primitive (port of `Athlete::wire`/`spline`)
    into a smooth curved `agentrig-kit` `loft` along the start->end chord basis.
    """
    out = dict(part)
    raw_pts = out.pop("points", None) or out.pop("control_points", None) or []
    pts: list[Vec3] = []
    if isinstance(raw_pts, list):
        for item in raw_pts:
            if isinstance(item, str) and item in joints:
                pts.append(joints[item])
            elif isinstance(item, (list, tuple)) and len(item) >= 3:
                pts.append(_as_v3(item))
    if len(pts) < 2:
        return out

    samples = int(max(4, min(16, round(_as_f(out.pop("samples", 8), 8)))))
    r_start = max(0.006, abs(_as_f(out.pop("r_start", out.get("r", 0.04)), 0.04)))
    r_end = max(0.005, abs(_as_f(out.pop("r_end", r_start * 0.35), r_start * 0.35)))
    radii = out.pop("radii", None)
    out.pop("r", None)

    p0, p1 = pts[0], pts[-1]
    if _v_len(_v_sub(p1, p0)) < 0.01:
        # Closed/looped curve -> orient along midpoint direction
        mid = pts[len(pts) // 2]
        x_col, y_col, z_col, rot_deg, _ = bone_basis_and_euler(p0, mid)
    else:
        x_col, y_col, z_col, rot_deg, _ = bone_basis_and_euler(p0, p1)

    sampled: list[tuple[float, float, float, float]] = []
    for i in range(samples):
        t = i / max(1, samples - 1)
        wp = _eval_bezier(pts, t)
        rel = _v_sub(wp, p0)
        lx = _v_dot(rel, x_col)
        ly = _v_dot(rel, y_col)
        lz = _v_dot(rel, z_col)
        if isinstance(radii, list) and len(radii) >= 2:
            pos = t * (len(radii) - 1)
            lo_i = min(len(radii) - 1, int(math.floor(pos)))
            hi_i = min(len(radii) - 1, lo_i + 1)
            frac = pos - lo_i
            rad = max(0.005, _as_f(radii[lo_i], r_start) * (1.0 - frac) + _as_f(radii[hi_i], r_end) * frac)
        else:
            rad = max(0.005, r_start * (1.0 - t) + r_end * t)
        sampled.append((lz, lx, ly, rad))

    # Guarantee strictly increasing local z (zero-area protection) & local-zero start
    z0 = sampled[0][0]
    stations: list[dict[str, float]] = []
    last_z = -1e9
    for lz, lx, ly, rad in sampled:
        z_adj = lz - z0
        if z_adj <= last_z + 0.004:
            z_adj = last_z + 0.005
        last_z = z_adj
        stations.append({
            "z": round(z_adj, 5),
            "rx": round(rad, 5),
            "ry": round(rad, 5),
            "ox": round(lx, 5),
            "oy": round(ly, 5),
            "squareness": 2.0,
        })

    origin = _v_add(p0, _v_scale(z_col, z0))
    out["primitive"] = "loft"
    out["at"] = [round(origin[0], 5), round(origin[1], 5), round(origin[2], 5)]
    out["rot"] = rot_deg
    out["scale"] = [1.0, 1.0, 1.0]
    out["stations"] = stations
    out["segments"] = int(max(10, min(24, round(_as_f(out.get("segments"), 16)))))
    out.setdefault("subdiv_levels", 1)
    out.setdefault("smooth_passes", 2)
    return out


def compile_joint_blueprint(bp: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Vec3]]:
    """Compile any joint-graph / bone-spanning / Bezier-wire / joint-anchored
    parts in `bp` into pure `agentrig-kit` Blueprint geometry.

    Pass-through if `bp` contains no `joints`, `from_joint`, `anchor_joint`, or
    `wire`/`spline` primitives. Returns `(compiled_bp, resolved_joints)`.
    """
    if not isinstance(bp, dict):
        return bp, {}
    raw_joints = bp.get("joints")
    parts = bp.get("parts")
    if not isinstance(parts, list):
        return bp, {}

    has_joint_syntax = bool(isinstance(raw_joints, dict) and raw_joints) or any(
        isinstance(p, dict) and (
            p.get("from_joint")
            or p.get("anchor_joint")
            or str(p.get("primitive") or "").lower() in ("wire", "spline", "bone_volume", "volume")
        )
        for p in parts
    )
    if not has_joint_syntax:
        return bp, {}

    joints = resolve_joint_graph(raw_joints if isinstance(raw_joints, dict) else {})
    compiled = copy.deepcopy(bp)
    compiled.pop("joints", None)  # Keep emitted `blueprint.yml` 100% pure `agentrig-kit` schema

    new_parts: list[dict[str, Any]] = []
    for p in compiled.get("parts") or []:
        if not isinstance(p, dict):
            continue
        prim = str(p.get("primitive") or "").strip().lower()
        if p.get("from_joint") and p.get("to_joint"):
            new_parts.append(_compile_bone_part(p, joints))
        elif prim in ("wire", "spline"):
            new_parts.append(_compile_wire_part(p, joints))
        else:
            p_out = dict(p)
            anchor = str(p_out.pop("anchor_joint", "") or "")
            offset = p_out.pop("offset", None)
            if anchor and anchor in joints:
                base = joints[anchor]
                off = _as_v3(offset, (0.0, 0.0, 0.0))
                pos = _v_add(base, off)
                p_out["at"] = [round(pos[0], 5), round(pos[1], 5), round(pos[2], 5)]
            new_parts.append(p_out)

    compiled["parts"] = new_parts
    return compiled, joints


# ---------------------------------------------------------------------------
# Rigid Bone-Length Drift Auditor (port of `cpp-3d-styles/scripts/check_bones.cpp`)
# ---------------------------------------------------------------------------

def audit_bone_length_drift(
    frames: list[tuple[float, list[Vec3]]],
    *,
    limit_pct: float = 1.0,
) -> dict[str, Any]:
    """Audit a rigid joint chain across pose frames (exact logic of `check_bones.cpp`).

    Each frame is `(time, [j0, j1, j2, ...])` where frame 0 is the reference pose.
    Returns `{"passed": bool, "limit_pct": float, "links": [...], "drifted": [...]}`.
    """
    if len(frames) < 2:
        return {"passed": True, "limit_pct": limit_pct, "links": [], "drifted": [], "note": "single frame"}
    ref_t, ref_pts = frames[0]
    if len(ref_pts) < 2:
        return {"passed": True, "limit_pct": limit_pct, "links": [], "drifted": []}

    ref_lens = [_v_len(_v_sub(ref_pts[i + 1], ref_pts[i])) for i in range(len(ref_pts) - 1)]
    peaks = [{"link": f"{i}-{i + 1}", "ref_len": round(rl, 5), "peak_len": round(rl, 5), "drift_pct": 0.0, "at_time": ref_t} for i, rl in enumerate(ref_lens)]

    for t, pts in frames[1:]:
        if len(pts) != len(ref_pts):
            continue
        for i, rl in enumerate(ref_lens):
            if rl < 1e-8:
                continue
            cur_len = _v_len(_v_sub(pts[i + 1], pts[i]))
            drift = 100.0 * abs(cur_len - rl) / rl
            if drift > peaks[i]["drift_pct"]:
                peaks[i]["drift_pct"] = round(drift, 4)
                peaks[i]["peak_len"] = round(cur_len, 5)
                peaks[i]["at_time"] = t

    drifted = [p for p in peaks if p["drift_pct"] > limit_pct]
    return {
        "passed": len(drifted) == 0,
        "limit_pct": limit_pct,
        "links": peaks,
        "drifted": drifted,
    }


def audit_stage2_to_stage3_bone_drift(
    stage2_joints: dict[str, Vec3],
    stage3_joints: dict[str, Vec3],
    bone_pairs: list[tuple[str, str]],
    *,
    limit_pct: float = 8.0,
) -> list[str]:
    """Verify Stage-3 mesh joints preserve Stage-2 approved skeleton bone lengths."""
    issues: list[str] = []
    for a, b in bone_pairs:
        if a in stage2_joints and b in stage2_joints and a in stage3_joints and b in stage3_joints:
            l2 = _v_len(_v_sub(stage2_joints[b], stage2_joints[a]))
            l3 = _v_len(_v_sub(stage3_joints[b], stage3_joints[a]))
            if l2 > 0.01:
                pct = 100.0 * abs(l3 - l2) / l2
                if pct > limit_pct:
                    issues.append(
                        f"Bone '{a}->{b}' length drifted {pct:.1f}% from Stage-2 skeleton ({l2:.3f}m -> {l3:.3f}m; limit {limit_pct:.0f}%)."
                    )
    return issues


# ---------------------------------------------------------------------------
# Curated 3D Look-Dev & Surface Style Harmonies (from `cpp-3d-styles` craft)
# ---------------------------------------------------------------------------

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "sculpted_organic_fur": {
        "label": "Sculpted Organic Fur & Satin Hide",
        "inspiration": "cpp-3d-styles needle-felt / warm fibre breakup + crisp anatomical edge contrast",
        "stage2_cast_note": "Inspect anatomy in neutral warm plaster (`#FAECD5`, roughness 0.85) before painting coat markings.",
        "materials": {
            "primary_coat": {"preset": "fur_warm", "tint": [0.76, 0.56, 0.34], "roughness": 0.84, "metallic": 0.0, "wear": 0.12},
            "secondary_underbelly": {"preset": "fur_warm", "tint": [0.92, 0.85, 0.72], "roughness": 0.88, "metallic": 0.0, "wear": 0.05},
            "dark_ears_points": {"preset": "fur_warm", "tint": [0.36, 0.24, 0.16], "roughness": 0.82, "metallic": 0.0, "wear": 0.10},
            "nose_paw_leather": {"preset": "dark_leather", "tint": [0.16, 0.13, 0.12], "roughness": 0.38, "metallic": 0.02, "wear": 0.15},
            "glossy_eye": {"preset": "gloss_ceramic", "tint": [0.06, 0.05, 0.05], "roughness": 0.08, "metallic": 0.05, "wear": 0.0},
        },
        "look_dev_rules": [
            "Separate coat value into 3 tonal zones (rich mid-tone back/flanks, lighter warm cream chest/muzzle, deeper ear/paw accents).",
            "Keep fur roughness high (0.80-0.90) so the glossy nose (0.35) and specular eyes (0.08) read sharply on close-up.",
        ],
    },
    "enchanted_fabric_velvet": {
        "label": "Enchanted Velvet, Carved Wood & Brass",
        "inspiration": "cpp-3d-styles gouache/velvet folds + polished brass pinstripe inlay on dark wood",
        "stage2_cast_note": "Inspect robe/hat/limb silhouette in matte clay first so draped volumes read cleanly from 360 degrees.",
        "materials": {
            "robe_velvet": {"preset": "woven_cloth", "tint": [0.20, 0.13, 0.30], "roughness": 0.88, "metallic": 0.0, "wear": 0.18},
            "cloak_accent": {"preset": "woven_cloth", "tint": [0.42, 0.14, 0.24], "roughness": 0.84, "metallic": 0.0, "wear": 0.12},
            "skin_tone": {"preset": "organic_skin", "tint": [0.84, 0.72, 0.62], "roughness": 0.66, "metallic": 0.0, "wear": 0.05},
            "carved_wood": {"preset": "wood_oak", "tint": [0.34, 0.21, 0.12], "roughness": 0.68, "metallic": 0.0, "wear": 0.25},
            "brass_buckle": {"preset": "polished_brass", "tint": [0.86, 0.68, 0.28], "roughness": 0.24, "metallic": 0.92, "wear": 0.20},
            "arcane_glow": {"preset": "emissive_accent", "tint": [0.98, 0.76, 0.26], "roughness": 0.18, "metallic": 0.0, "wear": 0.0},
        },
        "look_dev_rules": [
            "Contrast ultra-matte deep plum/indigo woven cloth (roughness 0.86) against burnished brass buckles (metallic 0.92, roughness 0.24).",
            "Anchor glowing lantern/gem/crystal focal accents on the staff, buckle, or eyes so the silhouette pops against dark backgrounds.",
        ],
    },
    "forged_bronze_patina": {
        "label": "Forged Iron, Oiled Leather & Matte Hide",
        "inspiration": "cpp-3d-styles hammered metal glints + matte organic skin & weathered bone",
        "stage2_cast_note": "Verify athletic shoulder-to-waist taper and grounded stance in plaster before layering armor.",
        "materials": {
            "primary_hide": {"preset": "organic_skin", "tint": [0.34, 0.46, 0.26], "roughness": 0.72, "metallic": 0.0, "wear": 0.18},
            "forged_iron": {"preset": "forged_iron", "tint": [0.30, 0.32, 0.35], "roughness": 0.36, "metallic": 0.88, "wear": 0.42},
            "oiled_leather": {"preset": "dark_leather", "tint": [0.28, 0.18, 0.11], "roughness": 0.58, "metallic": 0.0, "wear": 0.32},
            "bone_tusk": {"preset": "bone_horn", "tint": [0.88, 0.83, 0.70], "roughness": 0.52, "metallic": 0.0, "wear": 0.20},
            "eye_ember": {"preset": "emissive_accent", "tint": [0.95, 0.36, 0.10], "roughness": 0.15, "metallic": 0.0, "wear": 0.0},
        },
        "look_dev_rules": [
            "Keep skin/hide matte (0.70-0.78 roughness, 0 metallic) so brushed forged iron pauldrons and weapon blades catch crisp rim light.",
            "Use warm ivory bone/tusks and bright eye focal accents to separate the head clearly from dark shoulder armor.",
        ],
    },
    "chitin_scales_biolum": {
        "label": "Sculpted Scales, Horn & Ember Core",
        "inspiration": "cpp-3d-styles high-relief tessellated scales + translucent glowing vents",
        "stage2_cast_note": "Prove wingspan, arched neck, and trailing tail in neutral clay before detailing scales.",
        "materials": {
            "primary_scales": {"preset": "dragon_scales", "tint": [0.52, 0.14, 0.12], "roughness": 0.44, "metallic": 0.18, "wear": 0.24},
            "belly_plates": {"preset": "bone_horn", "tint": [0.78, 0.66, 0.46], "roughness": 0.62, "metallic": 0.04, "wear": 0.20},
            "wing_membrane": {"preset": "dark_leather", "tint": [0.34, 0.11, 0.10], "roughness": 0.66, "metallic": 0.0, "wear": 0.18},
            "obsidian_horns": {"preset": "carved_stone", "tint": [0.16, 0.15, 0.17], "roughness": 0.40, "metallic": 0.10, "wear": 0.22},
            "ember_eye": {"preset": "emissive_accent", "tint": [1.0, 0.68, 0.14], "roughness": 0.12, "metallic": 0.0, "wear": 0.0},
        },
        "look_dev_rules": [
            "Differentiate satin dorsal scales (roughness 0.42) from rougher leathery wing membranes (0.66) and pale ventral armor plates.",
        ],
    },
    "weathered_masonry_slate": {
        "label": "Weathered Limestone, Dark Slate & Timber",
        "inspiration": "cpp-3d-styles chiseled stone masonry + architectural linework shadow contrast",
        "stage2_cast_note": "Lock tower heights, foundation plinth, and gate aperture in plain stone first.",
        "materials": {
            "cut_stone": {"preset": "carved_stone", "tint": [0.64, 0.62, 0.58], "roughness": 0.86, "metallic": 0.0, "wear": 0.36},
            "roof_slate": {"preset": "roof_slate", "tint": [0.22, 0.27, 0.35], "roughness": 0.62, "metallic": 0.06, "wear": 0.25},
            "heavy_oak": {"preset": "wood_oak", "tint": [0.35, 0.23, 0.14], "roughness": 0.74, "metallic": 0.0, "wear": 0.30},
            "iron_grate": {"preset": "forged_iron", "tint": [0.20, 0.21, 0.23], "roughness": 0.45, "metallic": 0.85, "wear": 0.38},
            "torch_flame": {"preset": "emissive_accent", "tint": [1.0, 0.64, 0.18], "roughness": 0.15, "metallic": 0.0, "wear": 0.0},
        },
        "look_dev_rules": [
            "Separate pale masonry walls from dark blue-grey slate spires and deep recessed oak/iron gatehouses for strong value hierarchy.",
        ],
    },
    "brushed_chassis_anodized": {
        "label": "Machined Alloy, Rubber & Tinted Glass",
        "inspiration": "cpp-3d-styles streamlined metal trim + travelling highlights over matte chassis",
        "stage2_cast_note": "Check wheel/leg stance and aerodynamic silhouette in plain grey primer before metallic finishes.",
        "materials": {
            "chassis_paint": {"preset": "ceramic_gloss", "tint": [0.90, 0.64, 0.06], "roughness": 0.14, "metallic": 0.42, "wear": 0.02},
            "machined_alloy": {"preset": "brushed_titanium", "tint": [0.68, 0.70, 0.74], "roughness": 0.24, "metallic": 0.92, "wear": 0.06},
            "matte_rubber": {"preset": "matte_rubber", "tint": [0.16, 0.17, 0.19], "roughness": 0.86, "metallic": 0.0, "wear": 0.10},
            "visor_glass": {"preset": "ceramic_gloss", "tint": [0.12, 0.26, 0.38], "roughness": 0.06, "metallic": 0.25, "wear": 0.0},
            "headlight_led": {"preset": "emissive_accent", "tint": [0.95, 0.96, 1.0], "roughness": 0.10, "metallic": 0.0, "wear": 0.0},
        },
        "look_dev_rules": [
            "Keep automotive painted hull panels factory-smooth ceramic_gloss clearcoat (roughness 0.12-0.18, wear <= 0.02) contrasted against matte charcoal rubber tires (0.86), smoked glass (0.06), and bright emissive headlamps/taillights.",
        ],
    },
    "botanical_bark_foliage": {
        "label": "Furrowed Bark, Living Wood & Veined Botanical Foliage",
        "inspiration": "Botanical hero tree look-dev: deeply fissured matte bark + translucent sun-dappled veined leaves",
        "stage2_cast_note": "Verify root buttress flare, curved tapering trunk, and asymmetric multi-tier boughs in matte plaster before adding leaf sprays.",
        "materials": {
            "trunk_bark": {"preset": "tree_bark", "tint": [0.34, 0.24, 0.16], "roughness": 0.91, "metallic": 0.0, "wear": 0.26},
            "branch_wood": {"preset": "tree_bark", "tint": [0.38, 0.28, 0.19], "roughness": 0.88, "metallic": 0.0, "wear": 0.22},
            "canopy_leaves": {"preset": "foliage_leaf", "tint": [0.22, 0.48, 0.19], "roughness": 0.72, "metallic": 0.0, "wear": 0.16},
            "sunlit_leaves": {"preset": "foliage_leaf", "tint": [0.34, 0.58, 0.22], "roughness": 0.68, "metallic": 0.0, "wear": 0.14},
            "blossom_accent": {"preset": "foliage_leaf", "tint": [0.92, 0.66, 0.74], "roughness": 0.64, "metallic": 0.0, "wear": 0.08},
        },
        "look_dev_rules": [
            "Keep bark deeply furrowed and matte (roughness ~0.90, metallic 0.0) from root buttress through primary boughs and twigs.",
            "Layer 2-3 slightly varied foliage greens (deep shaded inner canopy + sunlit outer shoots, or cherry blossom pink) on `foliage_leaf` double-sided leaf sprays.",
        ],
    },
    "carved_wood_brass_inlay": {
        "label": "Hand-Carved Walnut & Brass Trim",
        "inspiration": "cpp-3d-styles #01a dark walnut grain + streamlined polished brass inlay glints",
        "stage2_cast_note": "Prove clean sculptural proportions and resting base at Z=0 before applying wood/brass polish.",
        "materials": {
            "dark_walnut": {"preset": "wood_oak", "tint": [0.34, 0.21, 0.13], "roughness": 0.56, "metallic": 0.0, "wear": 0.18},
            "warm_maple": {"preset": "wood_oak", "tint": [0.72, 0.56, 0.38], "roughness": 0.62, "metallic": 0.0, "wear": 0.10},
            "brass_inlay": {"preset": "polished_brass", "tint": [0.88, 0.72, 0.32], "roughness": 0.22, "metallic": 0.94, "wear": 0.14},
            "fabric_pad": {"preset": "woven_cloth", "tint": [0.58, 0.22, 0.18], "roughness": 0.84, "metallic": 0.0, "wear": 0.12},
        },
        "look_dev_rules": [
            "Let streamlined brass bands catch travelling edge highlights against satin dark walnut volumes.",
        ],
    },
}


def select_look_dev_style(name: str, archetype: str, brief: str = "") -> dict[str, Any]:
    """Choose the best curated 3D look-dev harmony for any asset request."""
    blob = f"{name} {archetype} {brief}".lower()
    if archetype == "architecture" or re.search(r"\b(castle|tower|fortress|temple|house|bridge|cathedral|gate|ruin)\b", blob):
        key = "weathered_masonry_slate"
    elif re.search(r"\b(witch|wizard|mage|sorcer|warlock|necromancer|cleric|priest|ghost|vampire)\b", blob):
        key = "enchanted_fabric_velvet"
    elif re.search(r"\b(dragon|wyvern|drake|lizard|dinosaur|rex|hydra|serpent|griffin|gargoyle|insect|beetle|scorpion)\b", blob):
        key = "chitin_scales_biolum"
    elif re.search(r"\b(mech|robot|cyborg|android|drone|car|sedan|suv|lamborghini|ferrari|porsche|bugatti|mclaren|aston_martin|corvette|supercar|hypercar|sports_car|coupe|roadster|race_car|f1|truck|pickup|bus|school_bus|van|taxi|ambulance|firetruck|fire_truck|tank|tractor|tram|trolley|locomotive|train|wagon|carriage|rover|spaceship|starfighter|jet|bike|motorcycle|helicopter|boat|ship|yacht|submarine|vehicle)\b", blob):
        key = "brushed_chassis_anodized"
    elif re.search(r"\b(orc|goblin|troll|ogre|knight|warrior|samurai|viking|gladiator|paladin|soldier|barbarian|dwarf|elf|pirate|cowboy|astronaut)\b", blob):
        key = "forged_bronze_patina"
    elif re.search(r"\b(tree|oak|pine|maple|birch|willow|sakura|cherry_blossom|cherry_tree|redwood|sequoia|cedar|spruce|fir|cypress|palm|banyan|bonsai|sapling|baobab|ash_tree|elm|aspen|apple_tree|olive_tree)\b", blob) and not re.search(r"\b(treehouse|tree_house|cat_tree|shoe_tree|family_tree|tech_tree|skill_tree)\b", blob):
        key = "botanical_bark_foliage"
    elif archetype == "quadruped" or re.search(r"\b(dog|puppy|wolf|fox|cat|kitten|lion|tiger|bear|deer|horse|rabbit|panda|otter|owl|bird|squirrel)\b", blob):
        key = "sculpted_organic_fur"
    else:
        key = "carved_wood_brass_inlay"
    preset = copy.deepcopy(STYLE_PRESETS[key])
    preset["id"] = key
    return preset


def format_joint_schema_guide() -> str:
    """Return an asset-neutral structural anchor guide for the Blueprint author.

    The same Stage-2/3 prompt path serves creatures, vehicles, machines, props, and
    architecture; examples must therefore explain the graph mechanics without
    assuming humanoid anatomy or a particular asset.
    """
    return "\n".join([
        "CONNECTED STRUCTURAL ANCHOR GRAPH (PREFERRED — REDUCES FLOATING OR MISALIGNED PARTS):",
        'You may include a top-level `"joints"` map of named structural landmarks and anchor dependent parts to it:',
        '  - Root anchor: `"root_anchor": {"at": [0.0, 0.0, 0.5]}` (place it at the primary load-bearing reference point).',
        '  - Child anchor: `"node_front": {"parent": "root_anchor", "offset": [0.4, 0.0, 0.0]}` (offset is relative to its parent).',
        '  - Connected member: `{"name": "structural_member", "tier": "primary", "material": "base", "from_joint": "root_anchor", "to_joint": "node_front", "rings": [{"t": 0.0, "rx": 0.06, "ry": 0.06}, {"t": 1.0, "rx": 0.04, "ry": 0.04}]}`.',
        '  - Anchored component: `{"name": "attached_component", "anchor_joint": "node_front", "offset": [0.0, 0.0, 0.05], "primitive": "beveled_box", "size": [0.1, 0.1, 0.1]}`.',
        '  - Swept path: use `wire` with a point list for curved structural runs when appropriate (cables, rails, hoses, tails, cables, or trim).',
        '  - Use IK only when the asset actually contains an articulated chain that needs it; do not create humanoid joints for rigid structures.',
        "Name anchors after the real structural role from Stage 1 (for example, a frame node, support hub, wall junction, or limb socket).",
        "Use `joints`, `from_joint`/`to_joint`, and `anchor_joint` to encode true parent-child relationships; do not add a joint graph where simple connected geometry is clearer.",
    ])
