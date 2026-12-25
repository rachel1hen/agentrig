#!/usr/bin/env python3
"""Hybrid Front Focal Mesh Extractor & Rigged Body Composer for AgentRig.

Extracts the clean front/head focal shell from a single-image 3D reconstruction
(e.g. TripoSR or AGENTRIG_GEN3D_ENDPOINT output), bakes any per-vertex COLOR_0
into an embedded PBR baseColorTexture PNG, computes smooth normals/UVs/tangents,
and attaches the sculpted focal shell cleanly onto AgentRig's procedural
rigged body GLB (`build/<slug>_mesh.glb`) prior to BoneDry skinning and graft.
"""

from __future__ import annotations

import json
import math
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np


_HEAD_NODE_RE = re.compile(r"(head|skull|face|mask|snout|muzzle|helmet|crown|brow|crest)", re.I)


def _align4_bytes(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def load_glb_raw(path: Path | str) -> tuple[dict[str, Any], bytes, list[tuple[int, bytes]]]:
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"{path}: not a valid binary glTF 2.0 (.glb)")
    off = 12
    gltf: dict[str, Any] = {}
    bin_bytes = b""
    trailing: list[tuple[int, bytes]] = []
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        payload = data[off:off + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(payload.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_bytes = payload
        else:
            trailing.append((ctype, payload))
        off += clen
    return gltf, bin_bytes, trailing


def write_glb_raw(path: Path | str, gltf: dict[str, Any], bin_bytes: bytes | bytearray) -> Path:
    bdata = bytearray(bin_bytes)
    _align4_bytes(bdata)
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(bdata)
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (-len(jbytes)) % 4
    jchunk = jbytes + b" " * jpad
    bchunk = bytes(bdata)
    total = 12 + 8 + len(jchunk) + 8 + len(bchunk)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<III", 0x46546C67, 2, total)
    jhdr = struct.pack("<II", len(jchunk), 0x4E4F534A)
    bhdr = struct.pack("<II", len(bchunk), 0x004E4942)
    out.write_bytes(header + jhdr + jchunk + bhdr + bchunk)
    return out


def _read_accessor(gltf: dict[str, Any], bin_bytes: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    count = int(acc["count"])
    comp = int(acc["componentType"])
    atype = str(acc["type"])
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[atype]
    dtype_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    np_dt = dtype_map[comp]
    elem_sz = np.dtype(np_dt).itemsize * ncomp
    stride = int(bv.get("byteStride") or elem_sz)
    base = int(bv.get("byteOffset") or 0) + int(acc.get("byteOffset") or 0)
    if stride == elem_sz:
        arr = np.frombuffer(bin_bytes, dtype=np_dt, count=count * ncomp, offset=base)
        arr = arr.reshape((count, ncomp)) if ncomp > 1 else arr.reshape((count,))
    else:
        arr = np.empty((count, ncomp) if ncomp > 1 else (count,), dtype=np_dt)
        for i in range(count):
            arr[i] = np.frombuffer(bin_bytes, dtype=np_dt, count=ncomp, offset=base + i * stride)
    if acc.get("normalized") and np.issubdtype(np_dt, np.integer):
        maxv = float(np.iinfo(np_dt).max)
        return arr.astype(np.float32) / maxv
    return np.array(arr, copy=True)


def _encode_rgb_png(rgb_hw3: np.ndarray) -> bytes:
    """Pure-Python + NumPy PNG encoder for an (H, W, 3) uint8 RGB image."""
    arr = np.clip(rgb_hw3, 0, 255).astype(np.uint8)
    h, w, _ = arr.shape
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        rows.extend(arr[y].tobytes())
    comp = zlib.compress(bytes(rows), level=6)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")


def _bake_vertex_colors_png(
    uvs: np.ndarray,
    colors_rgb: np.ndarray | None,
    fallback_rgb: tuple[float, float, float] = (0.68, 0.64, 0.60),
    size: int = 128,
) -> tuple[bytes, list[float]]:
    """Bake per-vertex RGB [0..1] onto a padded 2D PNG texture + return median dominant RGB."""
    if colors_rgb is None or len(colors_rgb) == 0:
        r, g, b = [int(round(max(0.0, min(1.0, c)) * 255.0)) for c in fallback_rgb]
        tex = np.zeros((size, size, 3), dtype=np.uint8)
        tex[:, :, 0] = r
        tex[:, :, 1] = g
        tex[:, :, 2] = b
        return _encode_rgb_png(tex), [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3)]

    cols = np.clip(colors_rgb[:, :3].astype(np.float32), 0.0, 1.0)
    dom = np.median(cols, axis=0)
    dom_rgb = [round(float(dom[0]), 3), round(float(dom[1]), 3), round(float(dom[2]), 3)]

    accum = np.zeros((size, size, 3), dtype=np.float64)
    counts = np.zeros((size, size), dtype=np.int32)
    px = np.clip((uvs[:, 0] * (size - 1)).astype(np.int32), 0, size - 1)
    py = np.clip((uvs[:, 1] * (size - 1)).astype(np.int32), 0, size - 1)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = 2 if (dx == 0 and dy == 0) else 1
            yy = np.clip(py + dy, 0, size - 1)
            xx = np.clip(px + dx, 0, size - 1)
            np.add.at(accum, (yy, xx), cols * w)
            np.add.at(counts, (yy, xx), w)

    mask = counts > 0
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[mask] = (accum[mask] / counts[mask, None]).astype(np.float32)
    filled = mask.copy()
    # Multi-pass 4-neighbor dilation fills interior UV triangles & gutters cleanly
    for _ in range(10):
        empty = ~filled
        if not np.any(empty):
            break
        nb_sum = np.zeros_like(img)
        nb_cnt = np.zeros((size, size), dtype=np.int32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys = slice(max(0, dy), size + min(0, dy))
            xs = slice(max(0, dx), size + min(0, dx))
            yd = slice(max(0, -dy), size + min(0, -dy))
            xd = slice(max(0, -dx), size + min(0, -dx))
            m = filled[ys, xs]
            nb_sum[yd, xd] += np.where(m[:, :, None], img[ys, xs], 0.0)
            nb_cnt[yd, xd] += m.astype(np.int32)
        upd = empty & (nb_cnt > 0)
        if not np.any(upd):
            break
        img[upd] = nb_sum[upd] / nb_cnt[upd, None]
        filled[upd] = True
    if np.any(~filled):
        img[~filled] = dom
    return _encode_rgb_png(np.clip(img * 255.0, 0, 255).astype(np.uint8)), dom_rgb


def _compute_smooth_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    nrm = np.zeros_like(pos, dtype=np.float64)
    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(nrm, tris[:, 0], fn)
    np.add.at(nrm, tris[:, 1], fn)
    np.add.at(nrm, tris[:, 2], fn)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    bad = lens[:, 0] < 1e-8
    nrm = np.divide(nrm, np.maximum(lens, 1e-8))
    nrm[bad] = np.array([1.0, 0.0, 0.0])
    return nrm.astype(np.float32)


def _compute_tangents(pos_y: np.ndarray, nrm_y: np.ndarray, uv: np.ndarray, tris: np.ndarray) -> np.ndarray:
    vcount = len(pos_y)
    tan1 = np.zeros((vcount, 3), dtype=np.float64)
    tan2 = np.zeros((vcount, 3), dtype=np.float64)
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1 = pos_y[i1] - pos_y[i0]
    e2 = pos_y[i2] - pos_y[i0]
    du1 = (uv[i1, 0] - uv[i0, 0]).astype(np.float64)
    dv1 = (uv[i1, 1] - uv[i0, 1]).astype(np.float64)
    du2 = (uv[i2, 0] - uv[i0, 0]).astype(np.float64)
    dv2 = (uv[i2, 1] - uv[i0, 1]).astype(np.float64)
    denom = du1 * dv2 - du2 * dv1
    inv = np.where(np.abs(denom) > 1e-9, 1.0 / np.where(np.abs(denom) > 1e-9, denom, 1.0), 0.0)
    sdir = (dv2[:, None] * e1 - dv1[:, None] * e2) * inv[:, None]
    tdir = (du1[:, None] * e2 - du2[:, None] * e1) * inv[:, None]
    np.add.at(tan1, i0, sdir)
    np.add.at(tan1, i1, sdir)
    np.add.at(tan1, i2, sdir)
    np.add.at(tan2, i0, tdir)
    np.add.at(tan2, i1, tdir)
    np.add.at(tan2, i2, tdir)
    n = nrm_y.astype(np.float64)
    t_ortho = tan1 - n * np.sum(n * tan1, axis=1, keepdims=True)
    tl = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    bad = tl[:, 0] < 1e-8
    t_ortho = np.divide(t_ortho, np.maximum(tl, 1e-8))
    if np.any(bad):
        ref = np.where(np.abs(n[:, 0:1]) < 0.85, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        fb = np.cross(n[bad], ref[bad])
        fbl = np.linalg.norm(fb, axis=1, keepdims=True)
        t_ortho[bad] = np.divide(fb, np.maximum(fbl, 1e-8))
    w = np.where(np.sum(np.cross(n, t_ortho) * tan2, axis=1) < 0.0, -1.0, 1.0)
    out = np.empty((vcount, 4), dtype=np.float32)
    out[:, :3] = t_ortho.astype(np.float32)
    out[:, 3] = w.astype(np.float32)
    return out


def _read_mesh_geometry_zup(raw_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Load positions in Z-up `(X=fwd, Y=left, Z=up)`, triangles, and optional RGB vertex colors."""
    gltf, bin_bytes, _ = load_glb_raw(raw_path)
    all_pos: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    all_col: list[np.ndarray] = []
    has_any_col = False
    v_offset = 0

    for mesh in (gltf.get("meshes") or []):
        for prim in (mesh.get("primitives") or []):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos_y = _read_accessor(gltf, bin_bytes, int(attrs["POSITION"])).astype(np.float32)
            # glTF Y-up (x, y, z) where +z faces camera -> AgentRig Z-up (+X=fwd, +Y=left, +Z=up):
            pos_z = np.empty_like(pos_y)
            pos_z[:, 0] = pos_y[:, 2]
            pos_z[:, 1] = -pos_y[:, 0]
            pos_z[:, 2] = pos_y[:, 1]

            if "indices" in prim:
                idx = _read_accessor(gltf, bin_bytes, int(prim["indices"])).reshape(-1).astype(np.uint32)
            else:
                idx = np.arange(len(pos_z), dtype=np.uint32)
            tris = idx[: (len(idx) // 3) * 3].reshape((-1, 3)) + v_offset

            col_arr = None
            if "COLOR_0" in attrs:
                c = _read_accessor(gltf, bin_bytes, int(attrs["COLOR_0"])).astype(np.float32)
                if len(c) == len(pos_z):
                    col_arr = c[:, :3]
                    has_any_col = True

            all_pos.append(pos_z)
            all_tris.append(tris)
            all_col.append(col_arr if col_arr is not None else np.full((len(pos_z), 3), 0.68, dtype=np.float32))
            v_offset += len(pos_z)

    if not all_pos or not all_tris:
        raise ValueError(f"{raw_path}: no triangle primitives found")
    pos = np.vstack(all_pos)
    tris = np.vstack(all_tris)
    cols = np.vstack(all_col) if has_any_col else None
    return pos, tris, cols


def extract_front_focal_mesh(
    raw_glb: Path | str,
    out_glb: Path | str,
    *,
    mode: str = "head_bust",
    z_min_frac: float = 0.56,
    x_min_frac: float = -0.15,
    max_tris: int = 8000,
    fallback_rgb: tuple[float, float, float] = (0.68, 0.64, 0.60),
) -> dict[str, Any]:
    """Extract the sculpted front/head focal shell from a raw TripoSR GLB into `out_glb`."""
    raw_p = Path(raw_glb)
    out_p = Path(out_glb)
    pos, tris, cols = _read_mesh_geometry_zup(raw_p)

    pmin = pos.min(axis=0)
    pmax = pos.max(axis=0)
    cx = 0.5 * (pmin[0] + pmax[0])
    cy = 0.5 * (pmin[1] + pmax[1])
    pos = pos - np.array([cx, cy, pmin[2]], dtype=np.float32)

    pmin = pos.min(axis=0)
    pmax = pos.max(axis=0)
    span = np.maximum(pmax - pmin, 1e-4)
    h = float(span[2])

    eff_z_frac = float(z_min_frac) if mode == "head_bust" else 0.0
    z_cut = pmin[2] + eff_z_frac * h
    x_cut = float(x_min_frac) * (0.5 * float(span[0]))
    v_keep = (pos[:, 2] >= z_cut) & (pos[:, 0] >= x_cut)

    t_keep = v_keep[tris[:, 0]] & v_keep[tris[:, 1]] & v_keep[tris[:, 2]]
    kept_tris = tris[t_keep]

    if len(kept_tris) < 16:
        v_keep = pos[:, 2] >= z_cut
        t_keep = v_keep[tris[:, 0]] | v_keep[tris[:, 1]] | v_keep[tris[:, 2]]
        kept_tris = tris[t_keep]
    if len(kept_tris) < 16:
        kept_tris = tris

    if max_tris > 0 and len(kept_tris) > max_tris:
        step = max(2, int(math.ceil(len(kept_tris) / max_tris)))
        kept_tris = kept_tris[::step]

    uniq, inv = np.unique(kept_tris.reshape(-1), return_inverse=True)
    f_pos = pos[uniq].astype(np.float32)
    f_tris = inv.reshape((-1, 3)).astype(np.uint32)
    f_cols = cols[uniq] if cols is not None else None

    fmin = f_pos.min(axis=0)
    fmax = f_pos.max(axis=0)
    fspan = np.maximum(fmax - fmin, 1e-4)
    f_pos[:, 0] -= 0.5 * (fmin[0] + fmax[0])
    f_pos[:, 1] -= 0.5 * (fmin[1] + fmax[1])
    f_pos[:, 2] -= fmin[2]

    yz_span = max(float(fspan[1]), float(fspan[2]), 1e-4)
    u = 0.5 - (f_pos[:, 1] / yz_span) * 0.9
    v = 0.95 - (f_pos[:, 2] / yz_span) * 0.9
    uvs = np.column_stack([np.clip(u, 0.02, 0.98), np.clip(v, 0.02, 0.98)]).astype(np.float32)

    png_bytes, dom_rgb = _bake_vertex_colors_png(uvs, f_cols, fallback_rgb=fallback_rgb, size=128)
    nrm_z = _compute_smooth_normals(f_pos, f_tris)

    def to_yup(arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr, dtype=np.float32)
        out[:, 0] = arr[:, 0]
        out[:, 1] = arr[:, 2]
        out[:, 2] = -arr[:, 1]
        return out

    pos_y = to_yup(f_pos)
    nrm_y = to_yup(nrm_z)
    tan_y = _compute_tangents(pos_y, nrm_y, uvs, f_tris)
    flat_idx = f_tris.reshape(-1).astype(np.uint32)

    buf = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def add_arr(arr: np.ndarray, atype: str, ctype: int, target: int | None = None, minmax: bool = False) -> int:
        _align4_bytes(buf)
        raw = np.ascontiguousarray(arr).tobytes()
        off = len(buf)
        buf.extend(raw)
        bv_idx = len(bvs)
        bv_obj: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv_obj["target"] = target
        bvs.append(bv_obj)
        acc_idx = len(accs)
        acc_obj: dict[str, Any] = {"bufferView": bv_idx, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax and len(arr) > 0:
            acc_obj["min"] = [float(x) for x in arr.min(axis=0)]
            acc_obj["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(acc_obj)
        return acc_idx

    def add_bytes(raw: bytes) -> int:
        _align4_bytes(buf)
        off = len(buf)
        buf.extend(raw)
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        return bv_idx

    pos_acc = add_arr(pos_y, "VEC3", 5126, 34962, minmax=True)
    nrm_acc = add_arr(nrm_y, "VEC3", 5126, 34962)
    uv_acc = add_arr(uvs, "VEC2", 5126, 34962)
    tan_acc = add_arr(tan_y, "VEC4", 5126, 34962)
    idx_acc = add_arr(flat_idx, "SCALAR", 5125, 34963)
    img_bv = add_bytes(png_bytes)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "agentrig-hybrid-front"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0]}],
        "nodes": [{"name": "front_focal", "mesh": 0}],
        "meshes": [{
            "name": "front_focal",
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc, "TANGENT": tan_acc},
                "indices": idx_acc,
                "material": 0,
            }],
        }],
        "materials": [{
            "name": "front_focal_mat",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.05,
                "roughnessFactor": 0.65,
            },
        }],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": img_bv, "mimeType": "image/png"}],
        "textures": [{"sampler": 0, "source": 0}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }
    write_glb_raw(out_p, gltf, buf)

    fmin2 = f_pos.min(axis=0).tolist()
    fmax2 = f_pos.max(axis=0).tolist()
    return {
        "status": "ok",
        "mode": mode,
        "out_glb": str(out_p),
        "triangle_count": int(len(f_tris)),
        "vertex_count": int(len(f_pos)),
        "front_tint": dom_rgb,
        "bounds_zup": {"min": [round(x, 4) for x in fmin2], "max": [round(x, 4) for x in fmax2]},
    }


def _find_body_anchor_yup(body_gltf: dict[str, Any], body_bin: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Find world-space Y-up min/max anchor box of head/crown nodes (or upper-front body zone)."""
    meshes = body_gltf.get("meshes") or []
    head_mins: list[np.ndarray] = []
    head_maxs: list[np.ndarray] = []
    all_mins: list[np.ndarray] = []
    all_maxs: list[np.ndarray] = []

    for node in (body_gltf.get("nodes") or []):
        m_idx = node.get("mesh")
        if m_idx is None or int(m_idx) >= len(meshes):
            continue
        mesh = meshes[int(m_idx)]
        name = str(node.get("name") or mesh.get("name") or "")
        t = np.array(node.get("translation") or [0.0, 0.0, 0.0], dtype=np.float32)
        for prim in (mesh.get("primitives") or []):
            p_idx = (prim.get("attributes") or {}).get("POSITION")
            if p_idx is None:
                continue
            pts = _read_accessor(body_gltf, body_bin, int(p_idx)).astype(np.float32) + t
            if len(pts) == 0:
                continue
            lo = pts.min(axis=0)
            hi = pts.max(axis=0)
            all_mins.append(lo)
            all_maxs.append(hi)
            if _HEAD_NODE_RE.search(name):
                head_mins.append(lo)
                head_maxs.append(hi)

    if head_mins:
        return np.min(np.vstack(head_mins), axis=0), np.max(np.vstack(head_maxs), axis=0)
    if all_mins:
        glo = np.min(np.vstack(all_mins), axis=0)
        ghi = np.max(np.vstack(all_maxs), axis=0)
        span = ghi - glo
        lo = np.array([glo[0] + 0.1 * span[0], glo[1] + 0.68 * span[1], -0.25 * span[2]], dtype=np.float32)
        hi = np.array([ghi[0], ghi[1], 0.25 * span[2]], dtype=np.float32)
        return lo, hi
    return np.array([-0.15, 1.35, -0.15], dtype=np.float32), np.array([0.2, 1.75, 0.15], dtype=np.float32)


def compose_hybrid_glb(
    body_glb: Path | str,
    front_glb: Path | str,
    out_glb: Path | str,
) -> dict[str, Any]:
    """Attach `front_glb` (`front_focal`) snugly onto `body_glb`'s head/front anchor and save `out_glb`."""
    b_gltf, b_bin, _ = load_glb_raw(body_glb)
    f_gltf, f_bin, _ = load_glb_raw(front_glb)

    if any(str(n.get("name") or "") == "front_focal" for n in (b_gltf.get("nodes") or [])):
        if Path(body_glb).resolve() != Path(out_glb).resolve():
            write_glb_raw(out_glb, b_gltf, b_bin)
        return {"status": "already_composed", "out_glb": str(out_glb)}

    anchor_lo, anchor_hi = _find_body_anchor_yup(b_gltf, b_bin)
    anchor_span = np.maximum(anchor_hi - anchor_lo, 0.05)

    f_pts_list = []
    for fmesh in (f_gltf.get("meshes") or []):
        for fprim in (fmesh.get("primitives") or []):
            pidx = (fprim.get("attributes") or {}).get("POSITION")
            if pidx is not None:
                f_pts_list.append(_read_accessor(f_gltf, f_bin, int(pidx)).astype(np.float32))
    if not f_pts_list:
        raise ValueError(f"{front_glb}: missing POSITION vertices")
    f_all = np.vstack(f_pts_list)
    f_lo = f_all.min(axis=0)
    f_hi = f_all.max(axis=0)
    f_span = np.maximum(f_hi - f_lo, 1e-4)

    # Cap scale uniformly across all three axes so wide/deep TripoSR front shells
    # cannot balloon horizontally past the procedural head/crown anchor.
    scale = min(
        float(anchor_span[1] * 1.05 / max(float(f_span[1]), 1e-4)),
        float(anchor_span[0] * 1.15 / max(float(f_span[0]), 1e-4)),
        float(anchor_span[2] * 1.15 / max(float(f_span[2]), 1e-4)),
    )
    scale = max(0.05, min(20.0, scale))

    f_mid = 0.5 * (f_lo + f_hi)
    a_mid = 0.5 * (anchor_lo + anchor_hi)
    dx = float(a_mid[0] + 0.015 - f_mid[0] * scale)
    dy = float(a_mid[1] - f_mid[1] * scale)
    dz = float(a_mid[2] - f_mid[2] * scale)
    shift = np.array([dx, dy, dz], dtype=np.float32)

    f_mut = bytearray(f_bin)
    transformed_accs: set[int] = set()
    for fmesh in (f_gltf.get("meshes") or []):
        for fprim in (fmesh.get("primitives") or []):
            pidx = (fprim.get("attributes") or {}).get("POSITION")
            if pidx is None or int(pidx) in transformed_accs:
                continue
            transformed_accs.add(int(pidx))
            acc = f_gltf["accessors"][int(pidx)]
            bv = f_gltf["bufferViews"][acc["bufferView"]]
            pts = _read_accessor(f_gltf, f_bin, int(pidx)).astype(np.float32)
            pts_world = pts * scale + shift
            base = int(bv.get("byteOffset") or 0) + int(acc.get("byteOffset") or 0)
            stride = int(bv.get("byteStride") or 12)
            raw_pts = pts_world.astype(np.float32)
            if stride == 12:
                bbytes = raw_pts.tobytes()
                f_mut[base:base + len(bbytes)] = bbytes
            else:
                for i in range(len(raw_pts)):
                    f_mut[base + i * stride: base + i * stride + 12] = raw_pts[i].tobytes()
            acc["min"] = [float(x) for x in raw_pts.min(axis=0)]
            acc["max"] = [float(x) for x in raw_pts.max(axis=0)]

    merged_bin = bytearray(b_bin)
    _align4_bytes(merged_bin)
    f_bin_off = len(merged_bin)
    merged_bin.extend(f_mut)
    _align4_bytes(merged_bin)

    bvs = list(b_gltf.get("bufferViews") or [])
    bv_base = len(bvs)
    for fbv in (f_gltf.get("bufferViews") or []):
        nbv = dict(fbv)
        nbv["buffer"] = 0
        nbv["byteOffset"] = int(fbv.get("byteOffset") or 0) + f_bin_off
        bvs.append(nbv)

    accs = list(b_gltf.get("accessors") or [])
    acc_base = len(accs)
    for facc in (f_gltf.get("accessors") or []):
        nacc = dict(facc)
        nacc["bufferView"] = int(facc["bufferView"]) + bv_base
        accs.append(nacc)

    imgs = list(b_gltf.get("images") or [])
    img_base = len(imgs)
    for fimg in (f_gltf.get("images") or []):
        nimg = dict(fimg)
        if "bufferView" in nimg:
            nimg["bufferView"] = int(nimg["bufferView"]) + bv_base
        imgs.append(nimg)

    samplers = list(b_gltf.get("samplers") or [])
    samp_base = len(samplers)
    for fs in (f_gltf.get("samplers") or []):
        samplers.append(dict(fs))

    texs = list(b_gltf.get("textures") or [])
    tex_base = len(texs)
    for ft in (f_gltf.get("textures") or []):
        nft = dict(ft)
        if "source" in nft:
            nft["source"] = int(nft["source"]) + img_base
        if "sampler" in nft:
            nft["sampler"] = int(nft["sampler"]) + samp_base
        texs.append(nft)

    mats = list(b_gltf.get("materials") or [])
    mat_base = len(mats)
    for fm in (f_gltf.get("materials") or []):
        nfm = json.loads(json.dumps(fm))
        pbr = nfm.get("pbrMetallicRoughness") or {}
        if isinstance(pbr.get("baseColorTexture"), dict):
            pbr["baseColorTexture"]["index"] = int(pbr["baseColorTexture"]["index"]) + tex_base
        mats.append(nfm)

    meshes = list(b_gltf.get("meshes") or [])
    mesh_base = len(meshes)
    for fmesh in (f_gltf.get("meshes") or []):
        nm = json.loads(json.dumps(fmesh))
        for p in (nm.get("primitives") or []):
            attrs = p.get("attributes") or {}
            for k, v in list(attrs.items()):
                attrs[k] = int(v) + acc_base
            if "indices" in p:
                p["indices"] = int(p["indices"]) + acc_base
            if "material" in p:
                p["material"] = int(p["material"]) + mat_base
        meshes.append(nm)

    nodes = list(b_gltf.get("nodes") or [])
    new_node_idx = len(nodes)
    nodes.append({"name": "front_focal", "mesh": mesh_base})

    scenes = list(b_gltf.get("scenes") or [{"name": "Scene", "nodes": []}])
    s_idx = int(b_gltf.get("scene") or 0)
    if nodes and isinstance(nodes[0].get("children"), list):
        nodes[0]["children"].append(new_node_idx)
    else:
        scenes[s_idx].setdefault("nodes", []).append(new_node_idx)

    out_gltf = dict(b_gltf)
    out_gltf["bufferViews"] = bvs
    out_gltf["accessors"] = accs
    out_gltf["materials"] = mats
    out_gltf["meshes"] = meshes
    out_gltf["nodes"] = nodes
    out_gltf["scenes"] = scenes
    out_gltf["buffers"] = [{"byteLength": len(merged_bin)}]
    if imgs:
        out_gltf["images"] = imgs
    if samplers:
        out_gltf["samplers"] = samplers
    if texs:
        out_gltf["textures"] = texs

    write_glb_raw(out_glb, out_gltf, merged_bin)
    return {
        "status": "composed",
        "out_glb": str(out_glb),
        "scale": round(scale, 4),
        "shift_yup": [round(float(x), 4) for x in shift.tolist()],
        "anchor_yup": {
            "min": [round(float(x), 4) for x in anchor_lo.tolist()],
            "max": [round(float(x), 4) for x in anchor_hi.tolist()],
        },
    }


def _transform_gltf_yup_positions(
    gltf: dict[str, Any],
    bin_bytes: bytes,
    *,
    min_height: float = 0.65,
    max_height: float = 2.4,
) -> tuple[dict[str, Any], bytearray, list[float], list[float]]:
    """Center X/Z at 0, ground min_y=0.0, and clamp height in-place on a multi-mesh Y-up GLB."""
    meshes = gltf.get("meshes") or []
    pts_all: list[np.ndarray] = []
    for mesh in meshes:
        for prim in (mesh.get("primitives") or []):
            pidx = (prim.get("attributes") or {}).get("POSITION")
            if pidx is not None:
                pts_all.append(_read_accessor(gltf, bin_bytes, int(pidx)).astype(np.float32))
    if not pts_all:
        raise ValueError("GLB contains zero POSITION vertices")
    stacked = np.vstack(pts_all)
    lo = stacked.min(axis=0)
    hi = stacked.max(axis=0)
    cx = float(0.5 * (lo[0] + hi[0]))
    cz = float(0.5 * (lo[2] + hi[2]))
    y_min = float(lo[1])
    h = max(1e-4, float(hi[1] - lo[1]))
    scale = 1.0
    if h < min_height:
        scale = float(min_height) / h
    elif h > max_height:
        scale = float(max_height) / h

    mut = bytearray(bin_bytes)
    seen: set[int] = set()
    out_all: list[np.ndarray] = []
    for mesh in meshes:
        for prim in (mesh.get("primitives") or []):
            pidx = (prim.get("attributes") or {}).get("POSITION")
            if pidx is None or int(pidx) in seen:
                continue
            seen.add(int(pidx))
            acc = gltf["accessors"][int(pidx)]
            bv = gltf["bufferViews"][acc["bufferView"]]
            pts = _read_accessor(gltf, bin_bytes, int(pidx)).astype(np.float32)
            pts[:, 0] = (pts[:, 0] - cx) * scale
            pts[:, 1] = (pts[:, 1] - y_min) * scale
            pts[:, 2] = (pts[:, 2] - cz) * scale
            base = int(bv.get("byteOffset") or 0) + int(acc.get("byteOffset") or 0)
            stride = int(bv.get("byteStride") or 12)
            raw_pts = pts.astype(np.float32)
            if stride == 12:
                bbytes = raw_pts.tobytes()
                mut[base:base + len(bbytes)] = bbytes
            else:
                for i in range(len(raw_pts)):
                    mut[base + i * stride: base + i * stride + 12] = raw_pts[i].tobytes()
            acc["min"] = [float(x) for x in raw_pts.min(axis=0)]
            acc["max"] = [float(x) for x in raw_pts.max(axis=0)]
            out_all.append(raw_pts)
    all_out = np.vstack(out_all)
    return gltf, mut, [round(float(x), 4) for x in all_out.min(axis=0)], [round(float(x), 4) for x in all_out.max(axis=0)]


def prepare_neural_full_glb(
    raw_glb: Path | str,
    out_glb: Path | str,
    *,
    fallback_rgb: tuple[float, float, float] = (0.68, 0.64, 0.60),
    bake_size: int = 512,
    min_height: float = 0.65,
    max_height: float = 2.4,
) -> dict[str, Any]:
    """Normalize a full neural GLB (TripoSR/Hunyuan3D/TRELLIS.2): ground Y=0, keep +X front, bake COLOR_0 -> PBR PNG."""
    raw_p = Path(raw_glb)
    out_p = Path(out_glb)
    gltf, bin_bytes, _ = load_glb_raw(raw_p)

    # If the generator already supplied PBR textures (Hunyuan3D/TRELLIS.2), keep them and just ground/center cleanly.
    if gltf.get("images") and gltf.get("textures"):
        gltf_g, mut_bin, nmin, nmax = _transform_gltf_yup_positions(
            gltf, bin_bytes, min_height=min_height, max_height=max_height,
        )
        write_glb_raw(out_p, gltf_g, mut_bin)
        tri_total = sum(
            int(gltf_g["accessors"][int(p["indices"])]["count"]) // 3
            for m in (gltf_g.get("meshes") or [])
            for p in (m.get("primitives") or [])
            if "indices" in p
        )
        return {
            "status": "ok",
            "mode": "full_asset",
            "out_glb": str(out_p),
            "triangle_count": int(tri_total),
            "images": len(gltf_g.get("images") or []),
            "bounds_yup": {"min": nmin, "max": nmax},
        }

    # Vertex-colored neural mesh (TripoSR): preserve +X front / +Y up, ground Y=0, bake COLOR_0 -> PBR texture + TANGENT.
    all_pos: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_col: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    has_any_col = False
    v_off = 0
    meshes = gltf.get("meshes") or []
    for mesh in meshes:
        for prim in (mesh.get("primitives") or []):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos_y = _read_accessor(gltf, bin_bytes, int(attrs["POSITION"])).astype(np.float32)
            n = len(pos_y)
            if n == 0:
                continue
            if "indices" in prim:
                idx = _read_accessor(gltf, bin_bytes, int(prim["indices"])).reshape(-1).astype(np.uint32)
            else:
                idx = np.arange(n, dtype=np.uint32)
            tris = idx[: (len(idx) // 3) * 3].reshape((-1, 3)) + v_off

            nrm_y = (
                _read_accessor(gltf, bin_bytes, int(attrs["NORMAL"])).astype(np.float32)
                if "NORMAL" in attrs
                else None
            )
            uv_y = (
                _read_accessor(gltf, bin_bytes, int(attrs["TEXCOORD_0"])).astype(np.float32)
                if "TEXCOORD_0" in attrs
                else None
            )
            col_arr = None
            if "COLOR_0" in attrs:
                c = _read_accessor(gltf, bin_bytes, int(attrs["COLOR_0"])).astype(np.float32)
                if len(c) == n:
                    col_arr = c[:, :3]
                    has_any_col = True

            all_pos.append(pos_y)
            all_tris.append(tris)
            all_nrm.append(nrm_y if (nrm_y is not None and len(nrm_y) == n) else np.zeros((n, 3), dtype=np.float32))
            all_uv.append(uv_y if (uv_y is not None and len(uv_y) == n) else np.full((n, 2), -1.0, dtype=np.float32))
            all_col.append(col_arr if col_arr is not None else np.full((n, 3), fallback_rgb, dtype=np.float32))
            v_off += n

    if not all_pos or not all_tris:
        raise ValueError(f"{raw_p}: no triangle primitives found")

    pos = np.vstack(all_pos).astype(np.float32)
    tris = np.vstack(all_tris).astype(np.uint32)
    cols = np.vstack(all_col) if has_any_col else None
    uvs = np.vstack(all_uv).astype(np.float32)

    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    cx = float(0.5 * (lo[0] + hi[0]))
    cz = float(0.5 * (lo[2] + hi[2]))
    y_min = float(lo[1])
    h = max(1e-4, float(hi[1] - lo[1]))
    scale = 1.0
    if h < min_height:
        scale = float(min_height) / h
    elif h > max_height:
        scale = float(max_height) / h
    pos[:, 0] = (pos[:, 0] - cx) * scale
    pos[:, 1] = (pos[:, 1] - y_min) * scale
    pos[:, 2] = (pos[:, 2] - cz) * scale

    # Synthesize clean planar/cylindrical UVs only if original TEXCOORD_0 was missing
    if float(uvs.min()) < 0.0 or float(uvs.max() - uvs.min()) < 0.05:
        span_yz = max(float(pos[:, 2].max() - pos[:, 2].min()), float(pos[:, 1].max()), 1e-4)
        u = np.clip(0.5 + (pos[:, 2] / span_yz) * 0.45, 0.02, 0.98)
        v = np.clip(0.96 - (pos[:, 1] / span_yz) * 0.90, 0.02, 0.98)
        uvs = np.column_stack([u, v]).astype(np.float32)
    else:
        uvs = np.clip(uvs, 0.0, 1.0).astype(np.float32)

    nrm = np.vstack(all_nrm).astype(np.float32)
    nlens = np.linalg.norm(nrm, axis=1)
    if float(np.min(nlens)) < 0.5:
        nrm = _compute_smooth_normals(pos, tris)
    else:
        nrm = (nrm / np.maximum(nlens[:, None], 1e-8)).astype(np.float32)

    tan = _compute_tangents(pos, nrm, uvs, tris)
    png_bytes, dom_rgb = _bake_vertex_colors_png(uvs, cols, fallback_rgb=fallback_rgb, size=bake_size)
    flat_idx = tris.reshape(-1).astype(np.uint32)

    buf = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def add_arr(arr: np.ndarray, atype: str, ctype: int, target: int | None = None, minmax: bool = False) -> int:
        _align4_bytes(buf)
        raw_b = np.ascontiguousarray(arr).tobytes()
        off = len(buf)
        buf.extend(raw_b)
        bv_idx = len(bvs)
        bv_obj: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_b)}
        if target is not None:
            bv_obj["target"] = target
        bvs.append(bv_obj)
        acc_idx = len(accs)
        acc_obj: dict[str, Any] = {"bufferView": bv_idx, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax and len(arr) > 0:
            acc_obj["min"] = [float(x) for x in arr.min(axis=0)]
            acc_obj["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(acc_obj)
        return acc_idx

    def add_bytes(raw_b: bytes) -> int:
        _align4_bytes(buf)
        off = len(buf)
        buf.extend(raw_b)
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw_b)})
        return bv_idx

    pos_acc = add_arr(pos, "VEC3", 5126, 34962, minmax=True)
    nrm_acc = add_arr(nrm, "VEC3", 5126, 34962)
    uv_acc = add_arr(uvs, "VEC2", 5126, 34962)
    tan_acc = add_arr(tan, "VEC4", 5126, 34962)
    idx_acc = add_arr(flat_idx, "SCALAR", 5125, 34963)
    img_bv = add_bytes(png_bytes)

    out_gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "agentrig-neural-full"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0]}],
        "nodes": [{"name": "neural_sculpt", "mesh": 0}],
        "meshes": [{
            "name": "neural_sculpt",
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc, "TANGENT": tan_acc},
                "indices": idx_acc,
                "material": 0,
            }],
        }],
        "materials": [{
            "name": "neural_sculpt_pbr",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.04,
                "roughnessFactor": 0.78,
            },
        }],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": img_bv, "mimeType": "image/png"}],
        "textures": [{"sampler": 0, "source": 0}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }
    write_glb_raw(out_p, out_gltf, buf)
    nmin = [round(float(x), 4) for x in pos.min(axis=0)]
    nmax = [round(float(x), 4) for x in pos.max(axis=0)]
    return {
        "status": "ok",
        "mode": "full_asset",
        "out_glb": str(out_p),
        "triangle_count": int(len(tris)),
        "vertex_count": int(len(pos)),
        "front_tint": dom_rgb,
        "images": 1,
        "bounds_yup": {"min": nmin, "max": nmax},
    }
