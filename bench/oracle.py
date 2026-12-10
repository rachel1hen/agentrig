#!/usr/bin/env python3
"""
Independent external grading oracle for BoneDry benchmarks.
Uses ONLY stdlib + numpy + scipy + trimesh (zero BoneDry code) to verify
exported glTF 2.0 (.glb) animations, skins, exact polyhedral inertia,
closed-loop kinematics, gear ratios, IK waypoints, and dense swept collisions.
"""
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


# =============================================================================
# Pure-Python glTF 2.0 .glb parser (Y-up -> Z-up conversion)
# =============================================================================
def _gltf_to_zup_vec(v):
    # glTF (x, y, z) -> Z-up (x, -z, y)
    return np.array([v[0], -v[2], v[1]], dtype=np.float64)


def _gltf_to_zup_quat_xyzw(q):
    # Basis change B = Rx(+90 deg): B * R_gltf * B^T
    b = Rotation.from_euler("x", 90.0, degrees=True)
    r = Rotation.from_quat(q)  # xyzw
    rz = b * r * b.inv()
    return rz


def parse_glb(path: Path):
    raw = Path(path).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError("Invalid GLB magic header")
    version, total_len = struct.unpack_from("<II", raw, 4)
    if version != 2:
        raise ValueError(f"Unsupported GLB version {version}")

    off = 12
    gltf = None
    bin_chunk = b""
    while off + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        payload = raw[off:off + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(payload.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_chunk = payload
        off += clen
    if gltf is None:
        raise ValueError("Missing GLB JSON chunk")

    def read_accessor(acc_idx):
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = acc["componentType"]
        atype = acc["type"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[atype]
        dtype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[ctype]
        itemsize = np.dtype(dtype).itemsize
        stride = bv.get("byteStride", 0)
        if stride == 0 or stride == ncomp * itemsize:
            arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * ncomp, offset=start)
            return arr.reshape((count, ncomp)) if ncomp > 1 else arr.copy()
        out = np.empty((count, ncomp), dtype=dtype)
        for i in range(count):
            row = np.frombuffer(bin_chunk, dtype=dtype, count=ncomp, offset=start + i * stride)
            out[i] = row
        return out if ncomp > 1 else out.reshape((count,))

    return gltf, bin_chunk, read_accessor


def _node_local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
    M = np.eye(4, dtype=np.float64)
    if "scale" in node:
        s = node["scale"]
        M = M @ np.diag([s[0], s[1], s[2], 1.0])
    if "rotation" in node:
        r = Rotation.from_quat(node["rotation"]).as_matrix()
        R = np.eye(4)
        R[:3, :3] = r
        M = R @ M
    if "translation" in node:
        t = node["translation"]
        T = np.eye(4)
        T[:3, 3] = t
        M = T @ M
    return M


def sample_glb_animation(path: Path):
    """
    Parse a GLB and return:
      - times: np.ndarray of timestamps
      - tracks: dict[node_name] -> {'pos': (N,3) Z-up, 'rot': list[Rotation] Z-up, 'raw_q': (N,4)}
      - meshes: dict[node_name] -> trimesh.Trimesh in node local Z-up coordinates
      - gltf: raw glTF dict
      - read_accessor: callable
    """
    gltf, _, read_accessor = parse_glb(path)
    nodes = gltf.get("nodes", [])
    anims = gltf.get("animations", [])
    if not anims:
        raise ValueError("GLB contains no animations")
    anim = anims[0]

    # Build parent map
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    # Collect per-node channel data
    node_t = {}
    node_r = {}
    times_ref = None
    quat_flips = 0

    for ch in anim.get("channels", []):
        tgt = ch.get("target", {})
        if "node" not in tgt:
            continue
        ni = tgt["node"]
        pth = tgt["path"]
        samp = anim["samplers"][ch["sampler"]]
        ts = read_accessor(samp["input"]).astype(np.float64)
        vals = read_accessor(samp["output"]).astype(np.float64)
        if times_ref is None or len(ts) > len(times_ref):
            times_ref = ts
        if pth == "translation":
            node_t[ni] = (ts, vals)
        elif pth == "rotation":
            # Check raw hemisphere continuity
            for k in range(len(vals) - 1):
                if float(np.dot(vals[k], vals[k + 1])) < -1e-4:
                    quat_flips += 1
            node_r[ni] = (ts, vals)

    if times_ref is None or len(times_ref) < 2:
        raise ValueError("Animation has fewer than 2 keyframes")

    # Build local meshes per node (in Z-up)
    meshes_local = {}
    for i, n in enumerate(nodes):
        if "mesh" not in n:
            continue
        mdef = gltf["meshes"][n["mesh"]]
        verts_all, faces_all = [], []
        base_v = 0
        for prim in mdef.get("primitives", []):
            pos = read_accessor(prim["attributes"]["POSITION"]).astype(np.float64)
            pos_z = np.column_stack([pos[:, 0], -pos[:, 2], pos[:, 1]])
            verts_all.append(pos_z)
            if "indices" in prim:
                idx = read_accessor(prim["indices"]).astype(np.int64).reshape((-1, 3)) + base_v
            else:
                idx = np.arange(len(pos), dtype=np.int64).reshape((-1, 3)) + base_v
            faces_all.append(idx)
            base_v += len(pos)
        if verts_all:
            V = np.vstack(verts_all)
            F = np.vstack(faces_all)
            name = n.get("name", f"node_{i}")
            meshes_local[name] = trimesh.Trimesh(vertices=V, faces=F, process=False)

    # Evaluate world transforms at each timestamp in times_ref (converting glTF Y-up -> Z-up)
    B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    B_inv = B.T

    def eval_local(ni, t):
        n = nodes[ni]
        M = _node_local_matrix(n)
        # Decompose default TRS if animated
        t_vec = np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        r_quat = np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
        s_vec = np.array(n.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        animated = False
        if ni in node_t:
            animated = True
            ts, vs = node_t[ni]
            t_vec = np.array([np.interp(t, ts, vs[:, k]) for k in range(3)], dtype=np.float64)
        if ni in node_r:
            animated = True
            ts, qs = node_r[ni]
            idx = int(np.searchsorted(ts, t, side="right")) - 1
            idx = max(0, min(len(ts) - 2, idx))
            dt = max(1e-12, ts[idx + 1] - ts[idx])
            u = float(np.clip((t - ts[idx]) / dt, 0.0, 1.0))
            q0 = qs[idx]
            q1 = qs[idx + 1]
            if np.dot(q0, q1) < 0.0:
                q1 = -q1
            q = (1.0 - u) * q0 + u * q1
            nrm = np.linalg.norm(q)
            r_quat = q / nrm if nrm > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])
        if not animated:
            return M
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = Rotation.from_quat(r_quat).as_matrix() @ np.diag(s_vec)
        out[:3, 3] = t_vec
        return out

    def eval_world_yup(ni, t, cache):
        if ni in cache:
            return cache[ni]
        loc = eval_local(ni, t)
        if ni in parent:
            w = eval_world_yup(parent[ni], t, cache) @ loc
        else:
            w = loc
        cache[ni] = w
        return w

    tracks = {}
    for i, n in enumerate(nodes):
        name = n.get("name", f"node_{i}")
        tracks[name] = {"pos": [], "rot": [], "mat": []}

    for t in times_ref:
        cache = {}
        for i, n in enumerate(nodes):
            name = n.get("name", f"node_{i}")
            W_yup = eval_world_yup(i, float(t), cache)
            W_zup = B @ W_yup @ B_inv
            tracks[name]["pos"].append(W_zup[:3, 3].copy())
            tracks[name]["rot"].append(Rotation.from_matrix(W_zup[:3, :3]))
            tracks[name]["mat"].append(W_zup)

    for name in tracks:
        tracks[name]["pos"] = np.array(tracks[name]["pos"], dtype=np.float64)

    return {
        "times": times_ref,
        "tracks": tracks,
        "meshes": meshes_local,
        "quat_flips": quat_flips,
        "gltf": gltf,
        "read_accessor": read_accessor,
    }


def _rot_angle_deg(r0: Rotation, r1: Rotation) -> float:
    rel = r0.inv() * r1
    return float(np.degrees(rel.magnitude()))


def _check_loop_closure(tracks, names, pos_tol=0.005, rot_tol_deg=3.0):
    max_dp, max_dr = 0.0, 0.0
    for nm in names:
        tr = tracks[nm]
        dp = float(np.linalg.norm(tr["pos"][-1] - tr["pos"][0]))
        dr = _rot_angle_deg(tr["rot"][0], tr["rot"][-1])
        max_dp = max(max_dp, dp)
        max_dr = max(max_dr, dr)
    return max_dp <= pos_tol and max_dr <= rot_tol_deg, max_dp, max_dr


# =============================================================================
# Task Oracles (T1 .. T5)
# =============================================================================
def grade_t1_four_bar(glb_path: Path):
    """T1: 5-12-13 Grashof 4-bar crank-rocker closed-loop kinematics."""
    data = sample_glb_animation(glb_path)
    tr = data["tracks"]
    req = ["ground", "crank", "coupler", "rocker"]
    missing = [r for r in req if r not in tr]
    if missing:
        return {"pass": False, "error": f"missing nodes: {missing}"}

    # Ground must remain static
    g_disp = float(np.max(np.linalg.norm(tr["ground"]["pos"] - tr["ground"]["pos"][0], axis=1)))

    # Compute total swept crank angle around Y (or dominant axis)
    crank_rots = tr["crank"]["rot"]
    swept_deg = sum(_rot_angle_deg(crank_rots[k], crank_rots[k + 1]) for k in range(len(crank_rots) - 1))

    # Measure exact pin-closure distance between coupler(+0.13,0,0) and rocker(0,0,+0.10)
    # In rest pose (frame 0), infer exact pin offset in each link's local frame so any valid origin convention works!
    # We evaluate world pin C_0 = (0.24, 0, 0.24) in frame-0 local coordinates of coupler and rocker,
    # OR use the midpoint of closest points on frame 0 if shifted, and verify rigid pin distance stays < 2 mm!
    M_c0 = tr["coupler"]["mat"][0]
    M_r0 = tr["rocker"]["mat"][0]
    # Standard pin locations relative to coupler/rocker centers at t=0:
    # Let's check actual world pin C = (0.24, 0.0, 0.24) and B = (0.0, 0.0, 0.14)
    pin_c_world0 = np.array([0.24, 0.0, 0.24, 1.0])
    pin_b_world0 = np.array([0.0, 0.0, 0.14, 1.0])
    c_loc_c = np.linalg.inv(M_c0) @ pin_c_world0
    r_loc_c = np.linalg.inv(M_r0) @ pin_c_world0
    c_loc_b = np.linalg.inv(M_c0) @ pin_b_world0
    k_loc_b = np.linalg.inv(tr["crank"]["mat"][0]) @ pin_b_world0

    max_pin_c_err = 0.0
    max_pin_b_err = 0.0
    for fi in range(len(data["times"])):
        pc1 = (tr["coupler"]["mat"][fi] @ c_loc_c)[:3]
        pc2 = (tr["rocker"]["mat"][fi] @ r_loc_c)[:3]
        max_pin_c_err = max(max_pin_c_err, float(np.linalg.norm(pc1 - pc2)))
        pb1 = (tr["coupler"]["mat"][fi] @ c_loc_b)[:3]
        pb2 = (tr["crank"]["mat"][fi] @ k_loc_b)[:3]
        max_pin_b_err = max(max_pin_b_err, float(np.linalg.norm(pb1 - pb2)))

    # Rocker must oscillate (non-trivial rocking amplitude > 15 deg)
    rocker_rots = tr["rocker"]["rot"]
    rocker_amp = max(_rot_angle_deg(rocker_rots[0], r) for r in rocker_rots)

    loop_ok, max_dp, max_dr = _check_loop_closure(tr, req)

    passed = (
        g_disp < 1e-3
        and swept_deg >= 340.0
        and rocker_amp >= 15.0
        and max_pin_c_err < 0.002
        and max_pin_b_err < 0.002
        and loop_ok
    )
    return {
        "pass": passed,
        "ground_disp_m": round(g_disp, 6),
        "crank_swept_deg": round(swept_deg, 2),
        "rocker_amp_deg": round(rocker_amp, 2),
        "max_pin_c_err_m": round(max_pin_c_err, 6),
        "max_pin_b_err_m": round(max_pin_b_err, 6),
        "loop_dp_m": round(max_dp, 6),
        "loop_dr_deg": round(max_dr, 3),
        "quat_flips": data["quat_flips"],
    }


def grade_t2_forma_gearbox(glb_path: Path, urdf_path: Path = None):
    """T2: Live Forma 2:1 counter-rotating gearbox + fixed output arm + exact mass."""
    data = sample_glb_animation(glb_path)
    tr = data["tracks"]
    req = ["base", "drive_gear", "pinion_gear", "output_arm"]
    missing = [r for r in req if r not in tr]
    if missing:
        return {"pass": False, "error": f"missing nodes: {missing}"}

    base_disp = float(np.max(np.linalg.norm(tr["base"]["pos"] - tr["base"]["pos"][0], axis=1)))

    # Unwrap Z rotation of drive_gear and pinion_gear
    def unwrap_z(rots):
        angles = [0.0]
        for k in range(len(rots) - 1):
            drot = rots[k].inv() * rots[k + 1]
            rv = drot.as_rotvec()
            # signed angle along world Z
            z_axis_local = rots[k].inv().apply(np.array([0.0, 0.0, 1.0]))
            da = float(np.dot(rv, z_axis_local))
            angles.append(angles[-1] + np.degrees(da))
        return np.array(angles)

    ang_d = unwrap_z(tr["drive_gear"]["rot"])
    ang_p = unwrap_z(tr["pinion_gear"]["rot"])

    drive_total = abs(float(ang_d[-1] - ang_d[0]))
    # Gear ratio must be -2.0 (pinion = -2 * drive) at every frame
    ratio_err_deg = float(np.max(np.abs(ang_p - (-2.0 * ang_d))))

    # Pinion shaft axis (0.0885, 0, 0.044) must stay stationary in world space (< 2 mm drift)
    pinion_axis0 = np.array([0.0885, 0.0, 0.044, 1.0])
    p_loc = np.linalg.inv(tr["pinion_gear"]["mat"][0]) @ pinion_axis0
    pinion_axis_drift = max(
        float(np.linalg.norm((tr["pinion_gear"]["mat"][fi] @ p_loc)[:3] - pinion_axis0[:3]))
        for fi in range(len(data["times"]))
    )

    # Output arm must stay rigidly attached to pinion_gear
    rel0 = np.linalg.inv(tr["pinion_gear"]["mat"][0]) @ tr["output_arm"]["mat"][0]
    arm_lock_err = 0.0
    for fi in range(len(data["times"])):
        expected = tr["pinion_gear"]["mat"][fi] @ rel0
        actual = tr["output_arm"]["mat"][fi]
        arm_lock_err = max(arm_lock_err, float(np.linalg.norm(expected[:3, 3] - actual[:3, 3])))

    loop_ok, max_dp, max_dr = _check_loop_closure(tr, req)

    # Optional URDF exact mass verification vs trimesh on reference fixture
    mass_rel_err = None
    urdf_ok = True
    if urdf_path is not None:
        if not urdf_path.exists():
            urdf_ok = False
        else:
            root = ET.parse(urdf_path).getroot()
            masses = {}
            for lk in root.findall("link"):
                inert = lk.find("inertial")
                if inert is not None and inert.find("mass") is not None:
                    masses[lk.attrib["name"]] = float(inert.find("mass").attrib["value"])
            # Compare total steel mass at 7850 kg/m^3 against trimesh reference
            ref_scene = trimesh.load(Path(__file__).parent / "fixtures" / "forma_gearbox.glb")
            ref_vol = sum(abs(g.volume) for g in ref_scene.geometry.values())
            ref_mass = ref_vol * 7850.0
            got_mass = sum(masses.values())
            mass_rel_err = abs(got_mass - ref_mass) / max(1e-9, ref_mass)
            urdf_ok = len(masses) == 4 and mass_rel_err < 0.02

    passed = (
        base_disp < 1e-3
        and drive_total >= 345.0
        and ratio_err_deg <= 4.0
        and pinion_axis_drift < 0.002
        and arm_lock_err < 0.002
        and loop_ok
        and urdf_ok
    )
    return {
        "pass": passed,
        "base_disp_m": round(base_disp, 6),
        "drive_total_deg": round(drive_total, 2),
        "max_gear_ratio_err_deg": round(ratio_err_deg, 3),
        "pinion_axis_drift_m": round(pinion_axis_drift, 6),
        "arm_lock_err_m": round(arm_lock_err, 6),
        "loop_dp_m": round(max_dp, 6),
        "loop_dr_deg": round(max_dr, 3),
        "mass_rel_err": None if mass_rel_err is None else round(mass_rel_err, 6),
        "urdf_ok": urdf_ok,
        "quat_flips": data["quat_flips"],
    }


def _convex_sat_distance(v1: np.ndarray, f1: np.ndarray, v2: np.ndarray, f2: np.ndarray):
    """Exact 3D Separating Axis Theorem check for two convex polyhedra.
    Returns (collided: bool, separating_gap: float).
    """
    def normals_and_edges(v, f):
        p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        nrm = np.cross(p1 - p0, p2 - p0)
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        valid = (lens[:, 0] > 1e-10)
        nrm = nrm[valid] / lens[valid]
        # deduplicate directions (up to sign)
        uniq_n = []
        for n in nrm:
            if not any(abs(float(np.dot(n, u))) > 0.999 for u in uniq_n):
                uniq_n.append(n)
        edges = np.vstack([p1 - p0, p2 - p1, p0 - p2])
        elens = np.linalg.norm(edges, axis=1, keepdims=True)
        evalid = (elens[:, 0] > 1e-10)
        edges = edges[evalid] / elens[evalid]
        uniq_e = []
        for e in edges:
            if not any(abs(float(np.dot(e, u))) > 0.999 for u in uniq_e):
                uniq_e.append(e)
        return uniq_n, uniq_e

    n1, e1 = normals_and_edges(v1, f1)
    n2, e2 = normals_and_edges(v2, f2)
    axes = list(n1) + list(n2)
    for a in e1:
        for b in e2:
            c = np.cross(a, b)
            cn = float(np.linalg.norm(c))
            if cn > 1e-7:
                axes.append(c / cn)

    max_sep = -float("inf")
    for ax in axes:
        p1 = v1 @ ax
        p2 = v2 @ ax
        sep = max(float(p1.min() - p2.max()), float(p2.min() - p1.max()))
        if sep > max_sep:
            max_sep = sep
    return (max_sep < -1e-6), max(0.0, max_sep)


def grade_t3_ik_arm(glb_path: Path):
    """T3: 3-DOF articulated robot arm tracking 3D waypoints smoothly."""
    data = sample_glb_animation(glb_path)
    tr = data["tracks"]
    req = ["base", "shoulder", "elbow", "wrist"]
    missing = [r for r in req if r not in tr]
    if missing:
        return {"pass": False, "error": f"missing nodes: {missing}"}

    base_disp = float(np.max(np.linalg.norm(tr["base"]["pos"] - tr["base"]["pos"][0], axis=1)))

    # Convention-agnostic wrist tip: +X end face center of wrist mesh (or default (+0.07, 0, 0))
    if "wrist" in data["meshes"]:
        wb = data["meshes"]["wrist"].bounds
        tip_local = np.array([wb[1][0], 0.5 * (wb[0][1] + wb[1][1]), 0.5 * (wb[0][2] + wb[1][2]), 1.0])
    else:
        tip_local = np.array([0.07, 0.0, 0.0, 1.0])
    tips = np.array([(m @ tip_local)[:3] for m in tr["wrist"]["mat"]])

    waypoints = [
        np.array([0.30, 0.00, 0.32]),
        np.array([0.24, 0.16, 0.40]),
        np.array([0.28, -0.14, 0.26]),
    ]
    wp_errs = [float(np.min(np.linalg.norm(tips - wp, axis=1))) for wp in waypoints]
    max_wp_err = max(wp_errs)

    # Convention-agnostic elbow-wrist joint connectivity:
    # elbow +X face center must coincide with wrist -X face center across ALL frames
    if "elbow" in data["meshes"] and "wrist" in data["meshes"]:
        eb = data["meshes"]["elbow"].bounds
        wb = data["meshes"]["wrist"].bounds
        e_loc = np.array([eb[1][0], 0.5 * (eb[0][1] + eb[1][1]), 0.5 * (eb[0][2] + eb[1][2]), 1.0])
        w_loc = np.array([wb[0][0], 0.5 * (wb[0][1] + wb[1][1]), 0.5 * (wb[0][2] + wb[1][2]), 1.0])
    else:
        e_loc = np.array([0.12, 0.0, 0.0, 1.0])
        w_loc = np.array([-0.07, 0.0, 0.0, 1.0])
    max_joint_gap = 0.0
    for fi in range(len(data["times"])):
        p1 = (tr["elbow"]["mat"][fi] @ e_loc)[:3]
        p2 = (tr["wrist"]["mat"][fi] @ w_loc)[:3]
        max_joint_gap = max(max_joint_gap, float(np.linalg.norm(p1 - p2)))

    loop_ok, max_dp, max_dr = _check_loop_closure(tr, req, pos_tol=0.008, rot_tol_deg=5.0)
    passed = (
        base_disp < 1e-3
        and max_wp_err < 0.025
        and max_joint_gap < 0.005
        and loop_ok
    )
    return {
        "pass": passed,
        "base_disp_m": round(base_disp, 6),
        "waypoint_errs_m": [round(e, 5) for e in wp_errs],
        "max_wp_err_m": round(max_wp_err, 5),
        "max_joint_gap_m": round(max_joint_gap, 6),
        "loop_dp_m": round(max_dp, 6),
        "quat_flips": data["quat_flips"],
    }


def grade_t4_swept_collision_safe(glb_path: Path):
    """T4: Swept arm actuation with >=45 deg sweep and ZERO dense-substep arm-post collision."""
    data = sample_glb_animation(glb_path)
    tr = data["tracks"]
    req = ["base", "arm", "post"]
    missing = [r for r in req if r not in tr]
    if missing:
        return {"pass": False, "error": f"missing nodes: {missing}"}

    # Verify post remains at its specified obstacle position (0.20, 0.16, 0.14) and has non-trivial size
    if "arm" not in data["meshes"] or "post" not in data["meshes"]:
        return {"pass": False, "error": "missing arm/post mesh geometry in GLB"}
    m_arm = data["meshes"]["arm"]
    m_post = data["meshes"]["post"]

    post0 = m_post.copy()
    post0.apply_transform(tr["post"]["mat"][0])
    post_center = post0.bounds.mean(axis=0)
    post_ext = post0.bounds[1] - post0.bounds[0]
    post_disp = float(np.max(np.linalg.norm(tr["post"]["pos"] - tr["post"]["pos"][0], axis=1)))
    post_ok = (
        post_disp < 1e-3
        and float(np.linalg.norm(post_center - np.array([0.20, 0.16, 0.14]))) < 0.015
        and float(np.min(post_ext)) >= 0.045
    )

    arm0 = m_arm.copy()
    arm0.apply_transform(tr["arm"]["mat"][0])
    arm_ext = arm0.bounds[1] - arm0.bounds[0]
    arm_ok = float(np.max(arm_ext)) >= 0.25

    arm_rots = tr["arm"]["rot"]
    swept_deg = max(_rot_angle_deg(arm_rots[0], r) for r in arm_rots)

    # Exact 3D SAT collision check on convex hulls across all frames + 4 slerp substeps per interval
    h_arm = m_arm.convex_hull
    h_post = m_post.convex_hull
    collided = False
    min_gap = float("inf")
    n = len(data["times"])
    for fi in range(n - 1):
        p0, p1 = tr["arm"]["pos"][fi], tr["arm"]["pos"][fi + 1]
        r0, r1 = tr["arm"]["rot"][fi], tr["arm"]["rot"][fi + 1]
        q0, q1 = r0.as_quat(), r1.as_quat()
        if np.dot(q0, q1) < 0:
            q1 = -q1
        M_post = tr["post"]["mat"][fi]
        vp = (M_post[:3, :3] @ h_post.vertices.T).T + M_post[:3, 3]

        for sub in (0.0, 0.25, 0.5, 0.75, 1.0):
            ps = (1.0 - sub) * p0 + sub * p1
            qs = (1.0 - sub) * q0 + sub * q1
            qs /= np.linalg.norm(qs)
            R_arm = Rotation.from_quat(qs).as_matrix()
            va = (R_arm @ h_arm.vertices.T).T + ps
            hit, gap = _convex_sat_distance(va, h_arm.faces, vp, h_post.faces)
            min_gap = min(min_gap, gap)
            if hit:
                collided = True
                break
        if collided:
            break

    passed = (
        post_ok
        and arm_ok
        and swept_deg >= 45.0
        and not collided
    )
    return {
        "pass": passed,
        "post_ok": post_ok,
        "arm_ok": arm_ok,
        "arm_swept_deg": round(swept_deg, 2),
        "collided": collided,
        "min_gap_m": round(min_gap, 5) if math.isfinite(min_gap) else None,
        "quat_flips": data["quat_flips"],
    }


def grade_t5_biped_skin(glb_path: Path):
    """T5: Skinned glTF 2.0 biped walk cycle with valid skins, normalized weights & loop closure."""
    data = sample_glb_animation(glb_path)
    gltf = data["gltf"]
    read_acc = data["read_accessor"]
    skins = gltf.get("skins", [])
    if not skins:
        return {"pass": False, "error": "no glTF skins found"}
    skin = skins[0]
    joints = skin.get("joints", [])
    if len(joints) < 10:
        return {"pass": False, "error": f"too few joints ({len(joints)})"}

    ibm = read_acc(skin["inverseBindMatrices"])
    if not np.all(np.isfinite(ibm)):
        return {"pass": False, "error": "NaN/Inf in inverseBindMatrices"}

    # Check JOINTS_0 & WEIGHTS_0 normalization on skinned mesh
    weights_ok = False
    for m in gltf.get("meshes", []):
        for prim in m.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "WEIGHTS_0" in attrs and "JOINTS_0" in attrs:
                w = read_acc(attrs["WEIGHTS_0"]).astype(np.float64)
                sums = np.sum(w, axis=1)
                if np.all(np.isfinite(w)) and np.max(np.abs(sums - 1.0)) < 1e-2:
                    weights_ok = True

    # Check pelvis/root motion & loop closure
    j_names = [gltf["nodes"][ji].get("name", f"node_{ji}") for ji in joints]
    max_motion = max(
        float(np.max(np.linalg.norm(data["tracks"][nm]["pos"] - data["tracks"][nm]["pos"][0], axis=1)))
        for nm in j_names if nm in data["tracks"]
    )
    loop_ok, max_dp, max_dr = _check_loop_closure(data["tracks"], [n for n in j_names if n in data["tracks"]], pos_tol=0.01, rot_tol_deg=4.0)

    passed = weights_ok and max_motion >= 0.05 and loop_ok and data["quat_flips"] == 0
    return {
        "pass": passed,
        "joint_count": len(joints),
        "weights_normalized": weights_ok,
        "max_joint_motion_m": round(max_motion, 4),
        "loop_dp_m": round(max_dp, 6),
        "loop_dr_deg": round(max_dr, 3),
        "quat_flips": data["quat_flips"],
    }


# =============================================================================
# Skinning-quality metrics recomputed from an exported .glb (numpy only).
# Independent mirror of crates/bonedry-bind/src/skin_metrics.rs, which follows the
# PIS reference evaluation code (Yin, Lei & Liu, NeurIPS 2026, MIT):
#   fragility  = per-vertex edge-stretch variance + 0.5 * normal (1 - cos) variance
#   surface    = per-face 3x2 tangent gradient -> ARAP membrane, sigma-ratio, |log area|
#   motion     = amplitude ratios / direction cosine / NRMTE between two weightings
# Random poses: every non-root skin joint gets a uniform-random axis and an angle in
# U(-max_angle, max_angle) about its rest head, propagated down the bone tree, then LBS.
# The SplitMix64 stream and draw order (angle, cos_polar, azimuth per joint) match Rust.
# =============================================================================
_MASK64 = (1 << 64) - 1
_FRAGILITY_ALPHA = 0.5
# glTF Y-up -> BoneDry Z-up: v_z = C^T v_y with C mapping (x, y, z)_z -> (x, z, -y)_y.
_C_ZUP_TO_Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))


def _rodrigues(axis, angle):
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _to_zup4(M_y):
    C4 = np.eye(4)
    C4[:3, :3] = _C_ZUP_TO_Y
    return C4.T @ M_y @ C4


def load_skinned_glb(path: Path):
    """Return one dict per skinned mesh node, all in BoneDry Z-up (no animation applied)."""
    gltf, _, read_acc = parse_glb(path)
    nodes = gltf.get("nodes", [])
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    def world_rest_yup(i):
        M = _node_local_matrix(nodes[i])
        while i in parent:
            i = parent[i]
            M = _node_local_matrix(nodes[i]) @ M
        return M

    by_name = {n.get("name"): i for i, n in enumerate(nodes)}
    out = []
    for n in nodes:
        if "skin" not in n or "mesh" not in n:
            continue
        skin = gltf["skins"][n["skin"]]
        jnodes = list(skin["joints"])
        prim = gltf["meshes"][n["mesh"]]["primitives"][0]
        attrs = prim["attributes"]
        pos = read_acc(attrs["POSITION"]).astype(np.float64) @ _C_ZUP_TO_Y  # row-vector C^T
        faces = read_acc(prim["indices"]).astype(np.int64).reshape(-1, 3)
        joints = read_acc(attrs["JOINTS_0"]).astype(np.int64)
        weights = read_acc(attrs["WEIGHTS_0"]).astype(np.float64)
        ibm_y = read_acc(skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
        ibm = np.stack([_to_zup4(m) for m in ibm_y])
        rest_world = np.stack([_to_zup4(world_rest_yup(j)) for j in jnodes])

        # Skin-joint parent: nearest ancestor (via extras.bonedry_parent) that is a skin joint.
        skin_index = {ni: k for k, ni in enumerate(jnodes)}
        parents = []
        for ni in jnodes:
            p, guard = None, 0
            cur = nodes[ni].get("extras", {}).get("bonedry_parent")
            while cur is not None and guard <= len(nodes):
                ci = by_name.get(cur)
                if ci is None:
                    break
                if ci in skin_index:
                    p = skin_index[ci]
                    break
                cur = nodes[ci].get("extras", {}).get("bonedry_parent")
                guard += 1
            parents.append(p)

        out.append({
            "name": n.get("name", ""),
            "positions": pos,
            "faces": faces,
            "joints": joints,
            "weights": weights,
            "ibm": ibm,
            "rest_world": rest_world,
            "parents": parents,
        })
    return out


def sample_skin_poses(rest_world, parents, n_poses=16, max_angle=0.5, seed=0):
    """(n_poses, J, 4, 4) posed world transforms of the skin joints."""
    J = len(parents)
    depth = []
    for k in range(J):
        d, c = 0, k
        while parents[c] is not None and d <= J:
            c, d = parents[c], d + 1
        depth.append(d)
    order = sorted(range(J), key=lambda k: (depth[k], k))
    rng = SplitMix64(seed)
    poses = np.empty((n_poses, J, 4, 4))
    for b in range(n_poses):
        rots = []
        for k in range(J):
            angle = (2.0 * rng.next_f64() - 1.0) * max_angle
            z = 2.0 * rng.next_f64() - 1.0
            phi = 2.0 * math.pi * rng.next_f64()
            r = math.sqrt(max(1.0 - z * z, 0.0))
            rots.append(_rodrigues((r * math.cos(phi), r * math.sin(phi), z), angle))
        for k in order:
            p = parents[k]
            if p is None:
                poses[b, k] = rest_world[k]
            else:
                R4 = np.eye(4)
                R4[:3, :3] = rots[k]
                poses[b, k] = poses[b, p] @ np.linalg.inv(rest_world[p]) @ rest_world[k] @ R4
    return poses


def lbs(positions, joints, weights, joint_world, ibm):
    skin = joint_world @ ibm  # (J, 4, 4)
    ph = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
    out = np.zeros((len(positions), 3))
    for k in range(joints.shape[1]):
        M = skin[joints[:, k]]  # (V, 4, 4)
        out += weights[:, k:k + 1] * np.einsum("vij,vj->vi", M, ph)[:, :3]
    return out


def _unique_edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(e, axis=0)


def _normalize(v, eps):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def fragility_per_vertex(rest, faces, posed):
    nv = len(rest)
    edges = _unique_edges(faces)
    i, j = edges[:, 0], edges[:, 1]
    rest_len = np.maximum(np.linalg.norm(rest[i] - rest[j], axis=1), 1e-6)
    stretch = np.clip(np.linalg.norm(posed[:, i] - posed[:, j], axis=2) / rest_len, 0.0, 5.0)
    var_e = stretch.var(axis=0)  # population variance over poses
    s_sum = np.zeros(nv)
    deg = np.zeros(nv)
    np.add.at(s_sum, i, var_e)
    np.add.at(s_sum, j, var_e)
    np.add.at(deg, i, 1.0)
    np.add.at(deg, j, 1.0)
    stretch_var = s_sum / np.maximum(deg, 1.0)

    a, b, c = posed[:, faces[:, 0]], posed[:, faces[:, 1]], posed[:, faces[:, 2]]
    fn = _normalize(np.cross(b - a, c - a), 1e-8)
    vn = np.zeros_like(posed)
    for k in range(3):
        np.add.at(vn, (slice(None), faces[:, k]), fn)
    vn = _normalize(vn, 1e-12)
    vn_mean = _normalize(vn.mean(axis=0), 1e-12)
    normal_var = (1.0 - np.clip(np.sum(vn * vn_mean[None], axis=2), -1.0, 1.0)).mean(axis=0)
    return stretch_var + _FRAGILITY_ALPHA * normal_var, stretch_var, normal_var


def _bbox_diag(p):
    return float(np.linalg.norm(p.max(axis=0) - p.min(axis=0))) if len(p) else 0.0


def surface_metrics(rest, faces, posed):
    e1 = rest[faces[:, 1]] - rest[faces[:, 0]]
    e2 = rest[faces[:, 2]] - rest[faces[:, 0]]
    e3 = rest[faces[:, 2]] - rest[faces[:, 1]]
    doubled = np.linalg.norm(np.cross(e1, e2), axis=1)
    denom = np.maximum((e1 ** 2).sum(1) + (e2 ** 2).sum(1) + (e3 ** 2).sum(1), 1e-20)
    keep = 2.0 * math.sqrt(3.0) * doubled / denom > 1e-4
    f, e1, e2 = faces[keep], e1[keep], e2[keep]
    u = _normalize(e1, 1e-12)
    n = _normalize(np.cross(e1, e2), 1e-12)
    v = np.cross(n, u)
    A = np.sum(e1 * u, 1) + 1e-10
    B = np.sum(e2 * u, 1)
    Cc = np.sum(e1 * v, 1)
    D = np.sum(e2 * v, 1) + 1e-10
    det = A * D - B * Cc
    i00, i01, i10, i11 = D / det, -B / det, -Cc / det, A / det

    p1 = posed[:, f[:, 1]] - posed[:, f[:, 0]]
    p2 = posed[:, f[:, 2]] - posed[:, f[:, 0]]
    g0 = p1 * i00[None, :, None] + p2 * i10[None, :, None]
    g1 = p1 * i01[None, :, None] + p2 * i11[None, :, None]
    a, b, d = (g0 * g0).sum(2), (g0 * g1).sum(2), (g1 * g1).sum(2)
    mean = 0.5 * (a + d)
    disc = np.sqrt(0.25 * (a - d) ** 2 + b * b)
    s1 = np.sqrt(np.maximum(mean + disc, 0.0))
    s2 = np.sqrt(np.maximum(mean - disc, 0.0))

    edges = _unique_edges(faces)
    rl = np.maximum(np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1), 1e-12)
    ok = rl > 1e-7 * _bbox_diag(rest)
    edges, rl = edges[ok], rl[ok]
    strain = np.abs(np.linalg.norm(posed[:, edges[:, 0]] - posed[:, edges[:, 1]], axis=2) / rl - 1.0).ravel()

    has = s1.size > 0
    return {
        "arap_membrane": float(np.mean(0.5 * ((s1 - 1.0) ** 2 + (s2 - 1.0) ** 2))) if has else 0.0,
        "jacobian_anisotropy": float(np.mean(s1 / np.maximum(s2, 1e-8))) if has else 0.0,
        "log_area_change": float(np.mean(np.abs(np.log(np.maximum(s1 * s2, 1e-8))))) if has else 0.0,
        "edge_strain_mean": float(strain.mean()) if strain.size else 0.0,
        "edge_strain_p95": float(np.quantile(strain, 0.95)) if strain.size else 0.0,
        "valid_faces": int(keep.sum()),
        "total_faces": int(len(faces)),
    }


def _stats(x):
    if len(x) == 0:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0}
    return {"mean": float(np.mean(x)), "median": float(np.median(x)),
            "p90": float(np.quantile(x, 0.9)), "max": float(np.max(x))}


def _deform_all(sm, poses):
    return np.stack([lbs(sm["positions"], sm["joints"], sm["weights"], P, sm["ibm"]) for P in poses])


def skin_quality(sm, n_poses=16, max_angle=0.5, seed=0):
    rest = lbs(sm["positions"], sm["joints"], sm["weights"], sm["rest_world"], sm["ibm"])
    poses = sample_skin_poses(sm["rest_world"], sm["parents"], n_poses, max_angle, seed)
    posed = _deform_all(sm, poses)
    frag, stretch, normal = fragility_per_vertex(rest, sm["faces"], posed)
    return {
        "mesh": sm["name"],
        "vertices": int(len(rest)),
        "joints": int(len(sm["parents"])),
        "pose": {"n_poses": n_poses, "max_angle": max_angle, "seed": seed},
        "fragility": _stats(frag),
        "stretch_var_mean": float(stretch.mean()) if len(stretch) else 0.0,
        "normal_var_mean": float(normal.mean()) if len(normal) else 0.0,
        "surface": surface_metrics(rest, sm["faces"], posed),
    }


def _dense_weights(sm):
    J = len(sm["parents"])
    W = np.zeros((len(sm["positions"]), J))
    for k in range(sm["joints"].shape[1]):
        np.add.at(W, (np.arange(len(W)), sm["joints"][:, k]), sm["weights"][:, k])
    return W


def motion_preservation(sm0, sm1, n_poses=64, max_angle=0.5, seed=0):
    rest = lbs(sm0["positions"], sm0["joints"], sm0["weights"], sm0["rest_world"], sm0["ibm"])
    poses = sample_skin_poses(sm0["rest_world"], sm0["parents"], n_poses, max_angle, seed)
    x0, x1 = _deform_all(sm0, poses), _deform_all(sm1, poses)
    w0, w1 = _dense_weights(sm0), _dense_weights(sm1)
    d0, d1 = x0 - rest[None], x1 - rest[None]
    a0 = np.sqrt((d0 ** 2).sum(axis=(0, 2)))
    a1 = np.sqrt((d1 ** 2).sum(axis=(0, 2)))
    valid = a0 > 1e-5 * _bbox_diag(rest)
    if not valid.any():
        valid = np.ones_like(valid)
    q75 = np.quantile(a0[valid], 0.75)
    high = valid & (a0 >= q75)
    blend = valid & (w0.max(axis=1) < 0.9)
    if not blend.any():
        blend = valid

    def ratio(mask):
        den = float((a0[mask] ** 2).sum())
        return math.sqrt(float((a1[mask] ** 2).sum()) / den) if den > 0 else 1.0

    arg = w0.argmax(axis=1)
    part = []
    for j in range(w0.shape[1]):
        g = arg == j
        if g.sum() >= 8:
            c0 = np.sqrt((d0[:, g].mean(axis=1) ** 2).sum())
            c1 = np.sqrt((d1[:, g].mean(axis=1) ** 2).sum())
            part.append(c1 / max(c0, 1e-12))
    cos = (d0 * d1).sum(axis=(0, 2)) / np.maximum(a0 * a1, 1e-12)
    disp_sq = float((a0 ** 2).sum())
    return {
        "global_amplitude_ratio": ratio(np.ones_like(valid)),
        "high_motion_amplitude_ratio": ratio(high),
        "blend_amplitude_ratio": ratio(blend),
        "vertex_median_amplitude_ratio": float(np.median(a1[valid] / np.maximum(a0[valid], 1e-12))),
        "part_centroid_amplitude_ratio": float(np.median(part)) if part else 1.0,
        "direction_cosine": float(cos[valid].mean()),
        "high_motion_direction_cosine": float(cos[high].mean()) if high.any() else 1.0,
        "trajectory_nrmte": math.sqrt(float(((x1 - x0) ** 2).sum()) / disp_sq) if disp_sq > 0 else 0.0,
        "weight_l1_change": float(np.abs(w1 - w0).mean()) if w0.size else 0.0,
    }


def skin_quality_from_glb(glb_path: Path, final_glb: Path = None, n_poses=16, motion_poses=64,
                          max_angle=0.5, seed=0):
    """Metrics for every skinned mesh in `glb_path`; with `final_glb`, also motion preservation
    of its weights relative to `glb_path` (same mesh order, mesh and skeleton)."""
    initial = load_skinned_glb(glb_path)
    reports = [skin_quality(sm, n_poses, max_angle, seed) for sm in initial]
    if final_glb is not None:
        final = load_skinned_glb(final_glb)
        for rep, s0, s1 in zip(reports, initial, final):
            rep["motion"] = motion_preservation(s0, s1, motion_poses, max_angle, seed)
    return {"pass": bool(reports), "skins": reports}


if __name__ == "__main__":
    task = sys.argv[1]
    glb = Path(sys.argv[2])
    extra = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    fn = {
        "T1": lambda: grade_t1_four_bar(glb),
        "T2": lambda: grade_t2_forma_gearbox(glb, extra),
        "T3": lambda: grade_t3_ik_arm(glb),
        "T4": lambda: grade_t4_swept_collision_safe(glb),
        "T5": lambda: grade_t5_biped_skin(glb),
        # Skinning-quality metrics (fragility / ARAP / area / sigma-ratio; motion vs `extra`).
        "SKINQ": lambda: skin_quality_from_glb(glb, extra),
    }[task]
    res = fn()
    print(json.dumps(res, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else str(o)))
    sys.exit(0 if bool(res.get("pass")) else 1)
