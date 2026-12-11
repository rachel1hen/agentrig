"""Procedural 3D geometry primitives and modifiers in BoneDry Z-up meters."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .textures import PbrMaterial

# Canonical joint heads in BoneDry Z-up meters (+X forward, +Y left, +Z up), matching
# crates/bonedry-bind/src/biped.rs so authored armor/body plates never trip LOOP_SEAM_ROT.
BIPED_BONES: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "pelvis": ((0.0, 0.0, 0.88), (0.0, 0.0, 1.06)),
    "spine": ((0.0, 0.0, 1.06), (0.0, 0.0, 1.28)),
    "chest": ((0.0, 0.0, 1.28), (0.0, 0.0, 1.48)),
    "head": ((0.0, 0.0, 1.48), (0.0, 0.0, 1.68)),
    "thigh_L": ((0.0, 0.11, 0.88), (0.0, 0.11, 0.46)),
    "shin_L": ((0.0, 0.11, 0.46), (0.0, 0.11, 0.05)),
    "foot_L": ((0.0, 0.11, 0.05), (0.11, 0.11, 0.04)),
    "thigh_R": ((0.0, -0.11, 0.88), (0.0, -0.11, 0.46)),
    "shin_R": ((0.0, -0.11, 0.46), (0.0, -0.11, 0.05)),
    "foot_R": ((0.0, -0.11, 0.05), (0.11, -0.11, 0.04)),
    "upper_arm_L": ((0.0, 0.21, 1.38), (0.0, 0.36, 1.13)),
    "forearm_L": ((0.0, 0.36, 1.13), (0.0, 0.48, 0.90)),
    "upper_arm_R": ((0.0, -0.21, 1.38), (0.0, -0.36, 1.13)),
    "forearm_R": ((0.0, -0.36, 1.13), (0.0, -0.48, 0.90)),
}

# Canonical gait link heads matching crates/bonedry-bind/src/quadruped.rs.
QUADRUPED_BONES: dict[str, tuple[float, float, float]] = {
    "pelvis": (-0.28, 0.0, 0.78),
    "spine": (0.0, 0.0, 0.82),
    "chest": (0.28, 0.0, 0.84),
    "neck": (0.46, 0.0, 0.98),
    "head": (0.58, 0.0, 1.12),
    "thigh_FL": (0.26, 0.12, 0.72),
    "shin_FL": (0.26, 0.12, 0.36),
    "thigh_FR": (0.26, -0.12, 0.72),
    "shin_FR": (0.26, -0.12, 0.36),
    "thigh_BL": (-0.28, 0.13, 0.72),
    "shin_BL": (-0.28, 0.13, 0.36),
    "thigh_BR": (-0.28, -0.13, 0.72),
    "shin_BR": (-0.28, -0.13, 0.36),
}


@dataclass
class MeshPart:
    """One named watertight/clean mesh part in BoneDry Z-up meters."""

    name: str
    positions: np.ndarray  # (V, 3) float64
    normals: np.ndarray    # (V, 3) float64
    uvs: np.ndarray        # (V, 2) float32
    indices: np.ndarray    # (T, 3) uint32
    material: PbrMaterial
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)


def _rot_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return mz @ my @ mx


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, np.maximum(n, 1e-9))


# Volume-preserving Taubin smoothing constants (matching Sculta's low-pass filter).
TAUBIN_LAMBDA: float = 0.2863
TAUBIN_MU: float = -0.3008


def _weld_canonical_vertices(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Group coincident 3D vertices (e.g. UV seams / cube face borders) into canonical IDs."""
    if len(pos) == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
    q = np.rint(pos * 1e4).astype(np.int64)
    _, first_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return inv.astype(np.int64), pos[first_idx].astype(np.float64)


def _build_canonical_topology(
    pos: np.ndarray,
    tris: np.ndarray,
    crease_deg: float | None,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], list[tuple[int, int]]], dict[tuple[int, int], bool], list[list[int]], list[list[int]]]:
    v_to_c, c_pos = _weld_canonical_vertices(pos)
    n_canon = len(c_pos)
    c_tris = v_to_c[tris]
    v0 = c_pos[c_tris[:, 0]]
    v1 = c_pos[c_tris[:, 1]]
    v2 = c_pos[c_tris[:, 2]]
    fn_unit = _normalize(np.cross(v1 - v0, v2 - v0))

    edge_adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fi in range(len(c_tris)):
        c0, c1, c2 = int(c_tris[fi, 0]), int(c_tris[fi, 1]), int(c_tris[fi, 2])
        for u, v, opp in ((c0, c1, c2), (c1, c2, c0), (c2, c0, c1)):
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            edge_adj.setdefault(key, []).append((fi, opp))

    cos_thresh = math.cos(math.radians(max(1.0, min(179.0, float(crease_deg))))) if crease_deg is not None else None
    sharp_edges: dict[tuple[int, int], bool] = {}
    all_sets: list[set[int]] = [set() for _ in range(n_canon)]
    crease_sets: list[set[int]] = [set() for _ in range(n_canon)]

    for (u, v), adj in edge_adj.items():
        if len(adj) != 2:
            is_sharp = True
        elif cos_thresh is not None:
            is_sharp = float(np.dot(fn_unit[adj[0][0]], fn_unit[adj[1][0]])) < cos_thresh
        else:
            is_sharp = False
        sharp_edges[(u, v)] = is_sharp
        all_sets[u].add(v)
        all_sets[v].add(u)
        if is_sharp:
            crease_sets[u].add(v)
            crease_sets[v].add(u)

    all_nbrs = [sorted(s) for s in all_sets]
    crease_nbrs = [sorted(s) for s in crease_sets]
    return v_to_c, c_pos, edge_adj, sharp_edges, all_nbrs, crease_nbrs


def _subdivide_loop_arrays(
    pos: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    levels: int = 1,
    crease_deg: float | None = 45.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crease-aware Loop triangle subdivision (Hoppe/DeRose crease & corner rules)."""
    cur_pos = np.asarray(pos, dtype=np.float64)
    cur_uvs = np.asarray(uvs, dtype=np.float32)
    cur_tris = np.asarray(tris, dtype=np.uint32)
    for _ in range(max(0, min(int(levels), 2))):
        if len(cur_tris) == 0:
            break
        v_to_c, c_pos, edge_adj, sharp_edges, all_nbrs, crease_nbrs = _build_canonical_topology(
            cur_pos, cur_tris, crease_deg
        )
        n_canon = len(c_pos)
        updated_c = c_pos.copy()
        for c in range(n_canon):
            cn = crease_nbrs[c]
            if len(cn) >= 3 or len(cn) == 1:
                continue
            if len(cn) == 2:
                updated_c[c] = 0.75 * c_pos[c] + 0.125 * (c_pos[cn[0]] + c_pos[cn[1]])
            else:
                nb = all_nbrs[c]
                k = len(nb)
                if k >= 3:
                    beta = (3.0 / 16.0) if k == 3 else (3.0 / (8.0 * k))
                    updated_c[c] = (1.0 - k * beta) * c_pos[c] + beta * np.sum(c_pos[nb], axis=0)

        canon_mid: dict[tuple[int, int], np.ndarray] = {}
        for (u, v), adj in edge_adj.items():
            if not sharp_edges.get((u, v), True) and len(adj) == 2:
                w0, w1 = adj[0][1], adj[1][1]
                canon_mid[(u, v)] = 0.375 * (c_pos[u] + c_pos[v]) + 0.125 * (c_pos[w0] + c_pos[w1])
            else:
                canon_mid[(u, v)] = 0.5 * (c_pos[u] + c_pos[v])

        next_pos: list[np.ndarray] = [updated_c[int(v_to_c[i])] for i in range(len(cur_pos))]
        next_uvs: list[np.ndarray] = [cur_uvs[i] for i in range(len(cur_uvs))]
        raw_mid_cache: dict[tuple[int, int], int] = {}
        next_tris: list[list[int]] = []

        def get_mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            mid_id = raw_mid_cache.get(key)
            if mid_id is not None:
                return mid_id
            ca, cb = int(v_to_c[a]), int(v_to_c[b])
            if ca == cb:
                mp = updated_c[ca]
            else:
                ckey = (ca, cb) if ca < cb else (cb, ca)
                mp = canon_mid.get(ckey, 0.5 * (c_pos[ca] + c_pos[cb]))
            muv = 0.5 * (cur_uvs[a] + cur_uvs[b])
            mid_id = len(next_pos)
            next_pos.append(mp)
            next_uvs.append(muv)
            raw_mid_cache[key] = mid_id
            return mid_id

        for tri in cur_tris:
            i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
            m01 = get_mid(i0, i1)
            m12 = get_mid(i1, i2)
            m20 = get_mid(i2, i0)
            next_tris.append([i0, m01, m20])
            next_tris.append([m01, i1, m12])
            next_tris.append([m20, m12, i2])
            next_tris.append([m01, m12, m20])

        cur_pos = np.asarray(next_pos, dtype=np.float64)
        cur_uvs = np.asarray(next_uvs, dtype=np.float32)
        cur_tris = np.asarray(next_tris, dtype=np.uint32)
    return cur_pos, cur_uvs, cur_tris


def _taubin_smooth_arrays(
    pos: np.ndarray,
    tris: np.ndarray,
    passes: int = 2,
    crease_deg: float | None = 45.0,
    lam: float = TAUBIN_LAMBDA,
    mu: float = TAUBIN_MU,
) -> np.ndarray:
    """Crease-preserving, volume-preserving Taubin smoothing (lambda=0.2863, mu=-0.3008)."""
    iters = max(0, min(int(passes), 8))
    if iters == 0 or len(tris) == 0:
        return np.asarray(pos, dtype=np.float64)
    v_to_c, c_pos, _, _, all_nbrs, crease_nbrs = _build_canonical_topology(pos, tris, crease_deg)
    n_canon = len(c_pos)
    for _ in range(iters):
        for factor in (float(lam), float(mu)):
            prev = c_pos.copy()
            for c in range(n_canon):
                cn = crease_nbrs[c]
                if len(cn) >= 3 or len(cn) == 1:
                    continue
                nb = cn if len(cn) == 2 else all_nbrs[c]
                if not nb:
                    continue
                avg = np.mean(prev[nb], axis=0)
                c_pos[c] = prev[c] + (avg - prev[c]) * factor
    return c_pos[v_to_c]


def compute_smooth_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Seam-welded, area-weighted smooth vertex normals."""
    if len(pos) == 0 or len(tris) == 0:
        return np.zeros_like(pos)
    v_to_c, c_pos = _weld_canonical_vertices(pos)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    c_acc = np.zeros_like(c_pos)
    np.add.at(c_acc, v_to_c[tris[:, 0]], fn)
    np.add.at(c_acc, v_to_c[tris[:, 1]], fn)
    np.add.at(c_acc, v_to_c[tris[:, 2]], fn)
    lens = np.linalg.norm(c_acc, axis=1, keepdims=True)
    bad = lens[:, 0] < 1e-8
    c_acc = np.divide(c_acc, np.maximum(lens, 1e-8))
    if np.any(bad):
        c_acc[bad] = [0.0, 0.0, 1.0]
    return c_acc[v_to_c]


def split_sharp_edges(
    pos: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
    crease_deg: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute seam-welded crease-aware normals by splitting vertices where face angles exceed `crease_deg`."""
    if len(tris) == 0:
        return pos, np.zeros_like(pos), uvs, tris
    v_to_c, c_pos = _weld_canonical_vertices(pos)
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn_raw = np.cross(v1 - v0, v2 - v0)
    fn_unit = _normalize(fn_raw)
    cos_thresh = math.cos(math.radians(crease_deg))

    # Build canonical-vertex -> incident faces list so UV seam borders blend seamlessly!
    canon_faces: list[list[int]] = [[] for _ in range(len(c_pos))]
    for fi, tri in enumerate(tris):
        canon_faces[int(v_to_c[int(tri[0])])].append(fi)
        canon_faces[int(v_to_c[int(tri[1])])].append(fi)
        canon_faces[int(v_to_c[int(tri[2])])].append(fi)

    new_pos: list[np.ndarray] = []
    new_nrm: list[np.ndarray] = []
    new_uv: list[np.ndarray] = []
    new_tris = np.zeros_like(tris)
    cache: dict[tuple[int, tuple[int, ...]], int] = {}

    for fi, tri in enumerate(tris):
        nf = fn_unit[fi]
        for k in range(3):
            vi = int(tri[k])
            ci = int(v_to_c[vi])
            inc = canon_faces[ci]
            group = tuple(f for f in inc if float(np.dot(nf, fn_unit[f])) >= cos_thresh)
            if not group:
                group = (fi,)
            key = (vi, group)
            ni = cache.get(key)
            if ni is None:
                avg = np.sum(fn_raw[list(group)], axis=0)
                norm = float(np.linalg.norm(avg))
                nvec = avg / norm if norm > 1e-9 else nf
                ni = len(new_pos)
                new_pos.append(pos[vi])
                new_nrm.append(nvec)
                new_uv.append(uvs[vi])
                cache[key] = ni
            new_tris[fi, k] = ni

    return (
        np.asarray(new_pos, dtype=np.float64),
        np.asarray(new_nrm, dtype=np.float64),
        np.asarray(new_uv, dtype=np.float32),
        new_tris.astype(np.uint32),
    )


def _auto_uvs_cylindrical(pos: np.ndarray, axis: str = "z", scale: float = 2.0) -> np.ndarray:
    if len(pos) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    bb_min = pos.min(axis=0)
    bb_max = pos.max(axis=0)
    span = np.maximum(bb_max - bb_min, 1e-4)
    if axis == "z":
        ang = np.arctan2(pos[:, 1], pos[:, 0]) / (2.0 * np.pi) + 0.5
        v = (pos[:, 2] - bb_min[2]) / span[2]
    elif axis == "x":
        ang = np.arctan2(pos[:, 2], pos[:, 1]) / (2.0 * np.pi) + 0.5
        v = (pos[:, 0] - bb_min[0]) / span[0]
    else:
        ang = np.arctan2(pos[:, 2], pos[:, 0]) / (2.0 * np.pi) + 0.5
        v = (pos[:, 1] - bb_min[1]) / span[1]
    return np.stack([ang * scale, v * scale], axis=1).astype(np.float32)


def _auto_uvs_triplanar(pos: np.ndarray, nrm: np.ndarray, scale: float = 2.0) -> np.ndarray:
    if len(pos) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    an = np.abs(nrm)
    dom = np.argmax(an, axis=1)
    uv = np.zeros((len(pos), 2), dtype=np.float32)
    m0 = dom == 0
    m1 = dom == 1
    m2 = dom == 2
    uv[m0, 0] = pos[m0, 1] * scale
    uv[m0, 1] = pos[m0, 2] * scale
    uv[m1, 0] = pos[m1, 0] * scale
    uv[m1, 1] = pos[m1, 2] * scale
    uv[m2, 0] = pos[m2, 0] * scale
    uv[m2, 1] = pos[m2, 1] * scale
    return uv


def _finalize_part(
    name: str,
    pos: np.ndarray,
    uvs: np.ndarray | None,
    tris: np.ndarray,
    material: PbrMaterial,
    *,
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    crease_deg: float | None = 42.0,
    uv_scale: float = 2.0,
    axis: str = "z",
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    if rot != (0.0, 0.0, 0.0):
        rm = _rot_matrix(*rot)
        pos = pos @ rm.T
    if at != (0.0, 0.0, 0.0):
        pos = pos + np.asarray(at, dtype=np.float64)[None, :]
    if uvs is None:
        n_tmp = compute_smooth_normals(pos, tris)
        uvs = _auto_uvs_triplanar(pos, n_tmp, scale=uv_scale)
    if subdiv_levels > 0:
        pos, uvs, tris = _subdivide_loop_arrays(pos, uvs, tris, levels=subdiv_levels, crease_deg=crease_deg)
    if smooth_passes > 0:
        pos = _taubin_smooth_arrays(pos, tris, passes=smooth_passes, crease_deg=crease_deg)
    if crease_deg is not None and crease_deg < 179.0:
        pos, nrm, uvs, tris = split_sharp_edges(pos, uvs, tris, crease_deg=crease_deg)
    else:
        nrm = compute_smooth_normals(pos, tris)
    return MeshPart(
        name=name,
        positions=pos.astype(np.float64),
        normals=nrm.astype(np.float64),
        uvs=uvs.astype(np.float32),
        indices=tris.astype(np.uint32),
        material=material,
    )


def box_beveled(
    name: str,
    size: tuple[float, float, float],
    *,
    material: PbrMaterial,
    bevel: float = 0.008,
    segs: int = 2,
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    crease_deg: float = 48.0,
    uv_scale: float = 2.5,
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    """Build a smoothly beveled / chamfered box centered at `at`."""
    sx, sy, sz = size
    b = max(0.0, min(float(bevel), 0.42 * min(sx, sy, sz)))
    if b < 1e-5 or segs < 1:
        # Fallback cleanly to subdivided clean box
        hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
        verts = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ], dtype=np.float64)
        tris = np.array([
            [0, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7], [1, 2, 6], [1, 6, 5],
        ], dtype=np.uint32)
        return _finalize_part(name, verts, None, tris, material, at=at, rot=rot,
                              crease_deg=crease_deg, uv_scale=uv_scale,
                              subdiv_levels=subdiv_levels, smooth_passes=smooth_passes)

    # Construct a beveled box as a high-res rounded-corner prism mesh via spherical-clamp projection
    # of a subdivided cube grid (`n` subdivisions per face -> crisp flat faces + round bevel edges).
    n = max(4, segs * 4)
    grid = np.linspace(-1.0, 1.0, n + 1)
    ix = np.array([0.5 * sx - b, 0.5 * sy - b, 0.5 * sz - b], dtype=np.float64)
    pts_list: list[np.ndarray] = []
    tris_list: list[list[int]] = []

    def add_face(axes: tuple[int, int, int], sign: float) -> None:
        a0, a1, a2 = axes
        base = len(pts_list)
        for j in range(n + 1):
            for i in range(n + 1):
                u = grid[i]
                v = grid[j]
                raw = np.zeros(3, dtype=np.float64)
                raw[a0] = u * (0.5 * sx if a0 == 0 else (0.5 * sy if a0 == 1 else 0.5 * sz))
                raw[a1] = v * (0.5 * sx if a1 == 0 else (0.5 * sy if a1 == 1 else 0.5 * sz))
                raw[a2] = sign * (0.5 * sx if a2 == 0 else (0.5 * sy if a2 == 1 else 0.5 * sz))
                clamped = np.clip(raw, -ix, ix)
                delta = raw - clamped
                dlen = float(np.linalg.norm(delta))
                p = clamped + (delta / dlen) * b if dlen > 1e-9 else raw
                pts_list.append(p)
        stride = n + 1
        for j in range(n):
            for i in range(n):
                p00 = base + j * stride + i
                p10 = p00 + 1
                p01 = p00 + stride
                p11 = p01 + 1
                tris_list.append([p00, p10, p11])
                tris_list.append([p00, p11, p01])

    # Right-handed axis triplets so all outward normals follow CCW winding:
    # +X: (y, z, x), -X: (z, y, x), +Y: (z, x, y), -Y: (x, z, y), +Z: (x, y, z), -Z: (y, x, z)
    add_face((1, 2, 0), +1.0)
    add_face((2, 1, 0), -1.0)
    add_face((2, 0, 1), +1.0)
    add_face((0, 2, 1), -1.0)
    add_face((0, 1, 2), +1.0)
    add_face((1, 0, 2), -1.0)

    pos = np.asarray(pts_list, dtype=np.float64)
    tris = np.asarray(tris_list, dtype=np.uint32)
    return _finalize_part(name, pos, None, tris, material, at=at, rot=rot,
                          crease_deg=crease_deg, uv_scale=uv_scale,
                          subdiv_levels=subdiv_levels, smooth_passes=smooth_passes)


def lathe(
    name: str,
    profile_rz: list[tuple[float, float]],
    *,
    material: PbrMaterial,
    segs: int = 24,
    axis: str = "z",
    cap_bottom: bool = True,
    cap_top: bool = True,
    oval: tuple[float, float] = (1.0, 1.0),
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    crease_deg: float | None = 45.0,
    uv_scale: float = 2.0,
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    """Revolve a `[(radius, height), ...]` profile around `axis` with optional elliptical scale."""
    segs = max(8, int(segs))
    n_prof = len(profile_rz)
    if n_prof < 2:
        raise ValueError("lathe() needs at least 2 (r, z) points")
    ox, oy = oval
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    tris: list[list[int]] = []

    z0 = profile_rz[0][1]
    z1 = profile_rz[-1][1]
    zspan = max(abs(z1 - z0), 1e-4)

    def map_pt(px: float, py: float, pz: float) -> tuple[float, float, float]:
        if axis == "z":
            return (px, py, pz)
        if axis == "x":
            return (pz, px, py)
        return (py, pz, px)

    for ri, (rad, h) in enumerate(profile_rz):
        v_coord = ((h - z0) / zspan) * uv_scale
        for si in range(segs + 1):
            u_frac = si / segs
            ang = 2.0 * math.pi * u_frac
            px = rad * ox * math.cos(ang)
            py = rad * oy * math.sin(ang)
            verts.append(map_pt(px, py, h))
            uvs.append((u_frac * uv_scale, v_coord))

    ring_w = segs + 1
    for ri in range(n_prof - 1):
        r0 = ri * ring_w
        r1 = (ri + 1) * ring_w
        for si in range(segs):
            a = r0 + si
            b = r0 + si + 1
            c = r1 + si
            d = r1 + si + 1
            tris.append([a, b, d])
            tris.append([a, d, c])

    if cap_bottom and profile_rz[0][0] > 1e-5:
        c_idx = len(verts)
        verts.append(map_pt(0.0, 0.0, profile_rz[0][1]))
        uvs.append((0.5 * uv_scale, 0.0))
        for si in range(segs):
            tris.append([c_idx, si + 1, si])

    if cap_top and profile_rz[-1][0] > 1e-5:
        c_idx = len(verts)
        verts.append(map_pt(0.0, 0.0, profile_rz[-1][1]))
        uvs.append((0.5 * uv_scale, uv_scale))
        top_r = (n_prof - 1) * ring_w
        for si in range(segs):
            tris.append([c_idx, top_r + si, top_r + si + 1])

    return _finalize_part(
        name,
        np.asarray(verts, dtype=np.float64),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        material,
        at=at,
        rot=rot,
        crease_deg=crease_deg,
        uv_scale=uv_scale,
        subdiv_levels=subdiv_levels,
        smooth_passes=smooth_passes,
    )


def cone(
    name: str,
    r_bottom: float,
    r_top: float,
    h: float,
    *,
    material: PbrMaterial,
    segs: int = 24,
    axis: str = "z",
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    crease_deg: float = 40.0,
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    """Tapered frustum/cone centered at `at`."""
    hh = 0.5 * h
    prof = [(max(r_bottom, 1e-4), -hh), (max(r_top, 1e-4), hh)]
    return lathe(name, prof, material=material, segs=segs, axis=axis,
                 cap_bottom=r_bottom > 1e-4, cap_top=r_top > 1e-4,
                 at=at, rot=rot, crease_deg=crease_deg,
                 subdiv_levels=subdiv_levels, smooth_passes=smooth_passes)


def sphere(
    name: str,
    r: float = 0.1,
    *,
    material: PbrMaterial,
    rings: int = 12,
    segs: int = 24,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    """Smooth UV sphere/ellipsoid centered at `at`."""
    rings = max(6, int(rings))
    segs = max(8, int(segs))
    sx, sy, sz = scale
    prof: list[tuple[float, float]] = []
    for k in range(1, rings):
        phi = -0.5 * math.pi + math.pi * (k / rings)
        prof.append((r * math.cos(phi), r * math.sin(phi)))
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    tris: list[list[int]] = []
    for ri, (rad, h) in enumerate(prof):
        v = (ri + 1) / rings
        for si in range(segs + 1):
            u = si / segs
            ang = 2.0 * math.pi * u
            verts.append((rad * math.cos(ang) * sx, rad * math.sin(ang) * sy, h * sz))
            uvs.append((u * 2.0, v * 2.0))
    ring_w = segs + 1
    for ri in range(len(prof) - 1):
        r0 = ri * ring_w
        r1 = (ri + 1) * ring_w
        for si in range(segs):
            a, b, c, d = r0 + si, r0 + si + 1, r1 + si, r1 + si + 1
            tris.append([a, b, d])
            tris.append([a, d, c])
    bot_pole = len(verts)
    verts.append((0.0, 0.0, -r * sz))
    uvs.append((1.0, 0.0))
    for si in range(segs):
        tris.append([bot_pole, si + 1, si])
    top_pole = len(verts)
    verts.append((0.0, 0.0, r * sz))
    uvs.append((1.0, 2.0))
    top_r = (len(prof) - 1) * ring_w
    for si in range(segs):
        tris.append([top_pole, top_r + si, top_r + si + 1])
    return _finalize_part(
        name,
        np.asarray(verts, dtype=np.float64),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        material,
        at=at,
        rot=rot,
        crease_deg=None,
        subdiv_levels=subdiv_levels,
        smooth_passes=smooth_passes,
    )


def torus(
    name: str,
    major_r: float,
    minor_r: float,
    *,
    material: PbrMaterial,
    major_segs: int = 24,
    minor_segs: int = 12,
    axis: str = "z",
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    """Smooth torus / collar ring centered at `at`."""
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    tris: list[list[int]] = []
    for i in range(major_segs + 1):
        u = i / major_segs
        theta = 2.0 * math.pi * u
        ct, st = math.cos(theta), math.sin(theta)
        for j in range(minor_segs + 1):
            v = j / minor_segs
            phi = 2.0 * math.pi * v
            r = major_r + minor_r * math.cos(phi)
            z = minor_r * math.sin(phi)
            x, y = r * ct, r * st
            pt = (x, y, z) if axis == "z" else ((z, x, y) if axis == "x" else (y, z, x))
            verts.append(pt)
            uvs.append((u * 3.0, v))
    stride = minor_segs + 1
    for i in range(major_segs):
        for j in range(minor_segs):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = a + 1
            d = b + 1
            tris.append([a, b, d])
            tris.append([a, d, c])
    return _finalize_part(
        name,
        np.asarray(verts, dtype=np.float64),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        material,
        at=at,
        rot=rot,
        crease_deg=None,
        subdiv_levels=subdiv_levels,
        smooth_passes=smooth_passes,
    )


def loft(
    name: str,
    stations: list[dict],
    *,
    material: PbrMaterial,
    segs: int = 24,
    cap_start: bool = True,
    cap_end: bool = True,
    crease_deg: float | None = 50.0,
    uv_scale: float = 2.0,
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    """Loft a smooth multi-station tube/limb/cuirass through ordered cross-section dicts.

    Each station is ``{"pos": (x, y, z), "rx": float, "ry": float}`` (with optional
    ``yaw_deg`` and ``front_bulge`` / ``back_flat`` shaping factors for anatomical plates).
    """
    if len(stations) < 2:
        raise ValueError("loft() needs at least 2 stations")
    segs = max(8, int(segs))
    centers = [np.asarray(s["pos"], dtype=np.float64) for s in stations]
    verts: list[np.ndarray] = []
    uvs: list[tuple[float, float]] = []
    tris: list[list[int]] = []

    arc_lens = [0.0]
    for i in range(1, len(centers)):
        arc_lens.append(arc_lens[-1] + float(np.linalg.norm(centers[i] - centers[i - 1])))
    tot_len = max(arc_lens[-1], 1e-4)

    for si_idx, st in enumerate(stations):
        c = centers[si_idx]
        if si_idx == 0:
            tang = centers[1] - centers[0]
        elif si_idx == len(stations) - 1:
            tang = centers[-1] - centers[-2]
        else:
            tang = centers[si_idx + 1] - centers[si_idx - 1]
        tlen = float(np.linalg.norm(tang))
        tang = tang / tlen if tlen > 1e-8 else np.array([0.0, 0.0, 1.0])

        ref = np.array([1.0, 0.0, 0.0]) if abs(float(tang[0])) < 0.85 else np.array([0.0, 1.0, 0.0])
        side_y = np.cross(tang, ref)
        side_y /= max(float(np.linalg.norm(side_y)), 1e-8)
        front_x = np.cross(side_y, tang)
        front_x /= max(float(np.linalg.norm(front_x)), 1e-8)
        # Ensure +X generally corresponds to cosine=1 when station rises along +Z.
        if front_x[0] < 0.0 and abs(tang[2]) > 0.5:
            front_x = -front_x
            side_y = -side_y

        yaw = math.radians(float(st.get("yaw_deg", 0.0)))
        if abs(yaw) > 1e-6:
            fx = front_x * math.cos(yaw) + side_y * math.sin(yaw)
            sy = -front_x * math.sin(yaw) + side_y * math.cos(yaw)
            front_x, side_y = fx, sy

        rx = float(st.get("rx", st.get("r", 0.08)))
        ry = float(st.get("ry", st.get("r", 0.08)))
        bulge = float(st.get("front_bulge", 0.0))
        v_coord = (arc_lens[si_idx] / tot_len) * uv_scale

        for k in range(segs + 1):
            u = k / segs
            ang = 2.0 * math.pi * u
            ca, sa = math.cos(ang), math.sin(ang)
            r_scale = 1.0 + bulge * max(0.0, ca) ** 2
            p = c + front_x * (rx * r_scale * ca) + side_y * (ry * sa)
            verts.append(p)
            uvs.append((u * uv_scale, v_coord))

    ring_w = segs + 1
    for i in range(len(stations) - 1):
        r0 = i * ring_w
        r1 = (i + 1) * ring_w
        for k in range(segs):
            a, b, c_i, d = r0 + k, r0 + k + 1, r1 + k, r1 + k + 1
            tris.append([a, b, d])
            tris.append([a, d, c_i])

    if cap_start:
        ci = len(verts)
        verts.append(centers[0])
        uvs.append((0.5 * uv_scale, 0.0))
        for k in range(segs):
            tris.append([ci, k + 1, k])

    if cap_end:
        ci = len(verts)
        verts.append(centers[-1])
        uvs.append((0.5 * uv_scale, uv_scale))
        top_r = (len(stations) - 1) * ring_w
        for k in range(segs):
            tris.append([ci, top_r + k, top_r + k + 1])

    return _finalize_part(
        name,
        np.asarray(verts, dtype=np.float64),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
        material,
        crease_deg=crease_deg,
        uv_scale=uv_scale,
        subdiv_levels=subdiv_levels,
        smooth_passes=smooth_passes,
    )


def _poly_signed_area(pts: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _ear_clip(pts: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple CCW 2D polygon."""
    idx = list(range(len(pts)))
    if _poly_signed_area(pts) < 0:
        idx.reverse()

    def cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def in_tri(p: tuple[float, float], a: tuple[float, float],
               b: tuple[float, float], c: tuple[float, float]) -> bool:
        c1 = cross(a, b, p)
        c2 = cross(b, c, p)
        c3 = cross(c, a, p)
        return c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9

    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < len(pts) * len(pts) + 16:
        guard += 1
        clipped = False
        m = len(idx)
        for i in range(m):
            i0, i1, i2 = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cross(a, b, c) <= 1e-10:
                continue
            if any(in_tri(pts[k], a, b, c) for k in idx if k not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(i)
            clipped = True
            break
        if not clipped:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def extrude_poly(
    name: str,
    poly_xy: list[tuple[float, float]],
    depth: float,
    *,
    material: PbrMaterial,
    bevel: float = 0.0,
    arch_bend_x: float = 0.0,
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    crease_deg: float = 40.0,
    uv_scale: float = 2.0,
    subdiv_levels: int = 0,
    smooth_passes: int = 0,
) -> MeshPart:
    """Extrude a closed 2D `(x, y)` silhouette along `Z` with optional chamfer bevel & curvature."""
    pts = list(poly_xy)
    if _poly_signed_area(pts) < 0:
        pts.reverse()
    n = len(pts)
    cap_tris = _ear_clip(pts)
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    hz = 0.5 * depth

    def shrink(pt: tuple[float, float], amount: float) -> tuple[float, float]:
        dx, dy = pt[0] - cx, pt[1] - cy
        d = math.hypot(dx, dy)
        if d < 1e-8:
            return pt
        s = max(0.05, (d - amount) / d)
        return (cx + dx * s, cy + dy * s)

    verts: list[list[float]] = []
    tris: list[list[int]] = []

    if bevel > 1e-5 and bevel < 0.45 * depth:
        inner = [shrink(p, bevel) for p in pts]
        z_levels = [
            (-hz, inner),
            (-hz + bevel, pts),
            (hz - bevel, pts),
            (hz, inner),
        ]
    else:
        z_levels = [(-hz, pts), (hz, pts)]

    for z_val, ring in z_levels:
        for x, y in ring:
            bend = arch_bend_x * ((y - cy) ** 2 + (x - cx) ** 2)
            verts.append([x, y, z_val + bend])

    # Cap triangles
    for a, b, c in cap_tris:
        tris.append([a, c, b])  # bottom face (-Z)
    top_off = (len(z_levels) - 1) * n
    for a, b, c in cap_tris:
        tris.append([top_off + a, top_off + b, top_off + c])  # top face (+Z)

    # Side walls connecting rings
    for r in range(len(z_levels) - 1):
        r0 = r * n
        r1 = (r + 1) * n
        for i in range(n):
            ni = (i + 1) % n
            a, b, c_i, d = r0 + i, r0 + ni, r1 + i, r1 + ni
            tris.append([a, b, d])
            tris.append([a, d, c_i])

    return _finalize_part(
        name,
        np.asarray(verts, dtype=np.float64),
        None,
        np.asarray(tris, dtype=np.uint32),
        material,
        at=at,
        rot=rot,
        crease_deg=crease_deg,
        uv_scale=uv_scale,
        subdiv_levels=subdiv_levels,
        smooth_passes=smooth_passes,
    )


def subdivide_loop(
    part: MeshPart,
    levels: int = 1,
    *,
    crease_deg: float | None = 45.0,
) -> MeshPart:
    """Apply crease-aware Loop subdivision (Hoppe/DeRose rules) to a `MeshPart` and recompute normals."""
    pos, uvs, tris = _subdivide_loop_arrays(
        part.positions, part.uvs, part.indices, levels=levels, crease_deg=crease_deg
    )
    if crease_deg is not None and crease_deg < 179.0:
        pos, nrm, uvs, tris = split_sharp_edges(pos, uvs, tris, crease_deg=crease_deg)
    else:
        nrm = compute_smooth_normals(pos, tris)
    return MeshPart(
        name=part.name,
        positions=pos.astype(np.float64),
        normals=nrm.astype(np.float64),
        uvs=uvs.astype(np.float32),
        indices=tris.astype(np.uint32),
        material=part.material,
        translation=part.translation,
    )


def taubin_smooth(
    part: MeshPart,
    passes: int = 2,
    *,
    crease_deg: float | None = 45.0,
    lam: float = TAUBIN_LAMBDA,
    mu: float = TAUBIN_MU,
) -> MeshPart:
    """Apply volume-preserving, crease-preserving Taubin smoothing (`λ=0.2863, μ=-0.3008`) to a `MeshPart`."""
    pos = _taubin_smooth_arrays(
        part.positions, part.indices, passes=passes, crease_deg=crease_deg, lam=lam, mu=mu
    )
    uvs = part.uvs.copy()
    tris = part.indices.copy()
    if crease_deg is not None and crease_deg < 179.0:
        pos, nrm, uvs, tris = split_sharp_edges(pos, uvs, tris, crease_deg=crease_deg)
    else:
        nrm = compute_smooth_normals(pos, tris)
    return MeshPart(
        name=part.name,
        positions=pos.astype(np.float64),
        normals=nrm.astype(np.float64),
        uvs=uvs.astype(np.float32),
        indices=tris.astype(np.uint32),
        material=part.material,
        translation=part.translation,
    )


def mirror_y(part: MeshPart, name: str) -> MeshPart:
    """Mirror a right/left `MeshPart` across the X-Z symmetry plane (`Y -> -Y`), keeping outward winding."""
    pos = part.positions.copy()
    pos[:, 1] = -pos[:, 1]
    nrm = part.normals.copy()
    nrm[:, 1] = -nrm[:, 1]
    # Negative determinant flip reverses triangle winding -> swap [1, 2] to keep outward normals.
    tris = part.indices[:, [0, 2, 1]].copy()
    return MeshPart(
        name=name,
        positions=pos,
        normals=nrm,
        uvs=part.uvs.copy(),
        indices=tris,
        material=part.material,
        translation=(part.translation[0], -part.translation[1], part.translation[2]),
    )


@dataclass
class AssemblyBuilder:
    """Collects named `MeshPart` entries and writes a multi-part `.glb`."""

    name: str = "assembly"
    parts: list[MeshPart] = field(default_factory=list)

    def add(self, part: MeshPart) -> MeshPart:
        self.parts.append(part)
        return part

    def add_both(self, part_l: MeshPart, suffix_l: str = "_L", suffix_r: str = "_R") -> None:
        self.parts.append(part_l)
        r_name = part_l.name[:-len(suffix_l)] + suffix_r if part_l.name.endswith(suffix_l) else part_l.name + suffix_r
        self.parts.append(mirror_y(part_l, r_name))

    def part_names(self) -> list[str]:
        return [p.name for p in self.parts]
