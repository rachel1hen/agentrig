#!/usr/bin/env python3
"""Hybrid Front Focal Mesh Extractor & Rigged Body Composer for AgentRig.

Extracts the clean front/head focal shell from a single-image 3D reconstruction
(e.g. TripoSR or AGENTRIG_GEN3D_ENDPOINT output), bakes any per-vertex COLOR_0
into an embedded PBR baseColorTexture PNG, computes smooth normals/UVs/tangents,
and attaches the sculpted focal shell cleanly onto AgentRig's procedural
rigged body GLB (`build/<slug>_mesh.glb`) prior to rigging and graft.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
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


def _bake_vertex_colors_rgb(
    uvs: np.ndarray,
    colors_rgb: np.ndarray | None,
    fallback_rgb: tuple[float, float, float] = (0.68, 0.64, 0.60),
    size: int = 128,
    tris: np.ndarray | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Bake per-vertex RGB [0..1] onto a padded 2D PNG texture + return median dominant RGB."""
    if colors_rgb is None or len(colors_rgb) == 0:
        r, g, b = [int(round(max(0.0, min(1.0, c)) * 255.0)) for c in fallback_rgb]
        tex = np.zeros((size, size, 3), dtype=np.uint8)
        tex[:, :, 0] = r
        tex[:, :, 1] = g
        tex[:, :, 2] = b
        return tex.astype(np.float32) / 255.0, [round(r / 255.0, 3), round(g / 255.0, 3), round(b / 255.0, 3)]

    cols = colors_rgb[:, :3].astype(np.float32)
    if float(cols.max()) > 1.01:
        cols = cols / 255.0
    cols = np.clip(cols, 0.0, 1.0)
    dom = np.median(cols, axis=0)
    dom_rgb = [round(float(dom[0]), 3), round(float(dom[1]), 3), round(float(dom[2]), 3)]

    accum = np.zeros((size, size, 3), dtype=np.float64)
    counts = np.zeros((size, size), dtype=np.int32)
    splat_uv = uvs
    splat_col = cols
    if tris is not None and len(tris) > 0:
        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        c_uv = (uvs[i0] + uvs[i1] + uvs[i2]) / 3.0
        c_col = (cols[i0] + cols[i1] + cols[i2]) / 3.0
        m01_uv = 0.5 * (uvs[i0] + uvs[i1])
        m01_col = 0.5 * (cols[i0] + cols[i1])
        m12_uv = 0.5 * (uvs[i1] + uvs[i2])
        m12_col = 0.5 * (cols[i1] + cols[i2])
        m20_uv = 0.5 * (uvs[i2] + uvs[i0])
        m20_col = 0.5 * (cols[i2] + cols[i0])
        splat_uv = np.vstack([uvs, c_uv, m01_uv, m12_uv, m20_uv])
        splat_col = np.vstack([cols, c_col, m01_col, m12_col, m20_col])
    px = np.clip((splat_uv[:, 0] * (size - 1)).astype(np.int32), 0, size - 1)
    py = np.clip((splat_uv[:, 1] * (size - 1)).astype(np.int32), 0, size - 1)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = 2 if (dx == 0 and dy == 0) else 1
            yy = np.clip(py + dy, 0, size - 1)
            xx = np.clip(px + dx, 0, size - 1)
            np.add.at(accum, (yy, xx), splat_col * w)
            np.add.at(counts, (yy, xx), w)

    mask = counts > 0
    img = np.zeros((size, size, 3), dtype=np.float32)
    img[mask] = (accum[mask] / counts[mask, None]).astype(np.float32)
    filled = mask.copy()
    # Multi-pass 4-neighbor dilation fills interior UV triangles & gutters cleanly
    for _ in range(24):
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
    return np.clip(img, 0.0, 1.0).astype(np.float32), dom_rgb


def _bake_vertex_colors_png(
    uvs: np.ndarray,
    colors_rgb: np.ndarray | None,
    fallback_rgb: tuple[float, float, float] = (0.68, 0.64, 0.60),
    size: int = 128,
    tris: np.ndarray | None = None,
) -> tuple[bytes, list[float]]:
    """Bake per-vertex RGB [0..1] onto a padded 2D PNG texture + return median dominant RGB."""
    rgb, dom_rgb = _bake_vertex_colors_rgb(uvs, colors_rgb, fallback_rgb=fallback_rgb, size=size, tris=tris)
    return _encode_rgb_png(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)), dom_rgb


def _bake_sobel_normal_png(rgb_hw3: np.ndarray, strength: float = 2.0) -> bytes:
    """Derive a tangent-space PBR normal map PNG via Rec.601 luminance + Sobel relief gradients."""
    h = (
        0.299 * rgb_hw3[:, :, 0]
        + 0.587 * rgb_hw3[:, :, 1]
        + 0.114 * rgb_hw3[:, :, 2]
    ).astype(np.float32)
    # Mild 3x3 box pre-filter keeps voxel/splat noise out while preserving facial/crease contours
    hp = np.pad(h, 1, mode="edge")
    hs = (
        hp[:-2, :-2] + hp[:-2, 1:-1] + hp[:-2, 2:]
        + hp[1:-1, :-2] + 2.0 * hp[1:-1, 1:-1] + hp[1:-1, 2:]
        + hp[2:, :-2] + hp[2:, 1:-1] + hp[2:, 2:]
    ) / 10.0
    p = np.pad(hs, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.125
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.125
    nx = -gx * float(strength)
    ny = -gy * float(strength)
    nz = np.ones_like(nx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    n_rgb = np.stack(
        [
            0.5 + 0.5 * (nx * inv_len),
            0.5 + 0.5 * (ny * inv_len),
            0.5 + 0.5 * (nz * inv_len),
        ],
        axis=-1,
    )
    return _encode_rgb_png(np.clip(n_rgb * 255.0, 0, 255).astype(np.uint8))


def _find_agentrig_kit_bin() -> str | None:
    env_bin = os.environ.get("AGENTRIG_KIT_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    root = Path(__file__).resolve().parents[2]
    for cand in (
        root / "kit" / "target" / "release" / "agentrig-kit",
        root / "kit" / "target" / "debug" / "agentrig-kit",
    ):
        if cand.is_file():
            return str(cand)
    return shutil.which("agentrig-kit")


def _try_rust_polish_glb(raw_p: Path) -> tuple[dict[str, Any], bytes, bool] | None:
    """Run `agentrig-kit polish` on raw neural GLB if binary is built/available; return loaded (gltf, bin, True) or None."""
    kit_bin = _find_agentrig_kit_bin()
    if not kit_bin:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="kit_polish_") as td:
            out_p = Path(td) / "polished.glb"
            res = subprocess.run(
                [
                    kit_bin,
                    "polish",
                    "--in",
                    str(raw_p),
                    "--out",
                    str(out_p),
                    "--taubin-passes",
                    "2",
                    "--sharpen",
                    "0.18",
                    "--crease-deg",
                    "45",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if res.returncode == 0 and out_p.is_file() and out_p.stat().st_size > 0:
                gltf, bin_bytes, _ = load_glb_raw(out_p)
                return gltf, bin_bytes, True
    except Exception:  # noqa: BLE001
        return None
    return None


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
        for tk in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            if isinstance(nfm.get(tk), dict) and "index" in nfm[tk]:
                nfm[tk]["index"] = int(nfm[tk]["index"]) + tex_base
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


def _load_reference_fg_luma(ref_path: Path, size: int = 48) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Load `ref_path` into a `(size, size)` foreground mask, luma grid [0..1], and median fg luma."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(ref_path) as im:
            im = im.convert("RGBA")
            arr = np.asarray(im.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        if float(alpha.min()) < 0.90:
            fg = alpha >= 0.35
        else:
            border = np.concatenate([luma[0, :], luma[-1, :], luma[:, 0], luma[:, -1]])
            border_rgb = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
            bg = float(np.median(border))
            bg_rgb = np.median(border_rgb, axis=0)
            dist = np.abs(luma - bg) + np.max(np.abs(rgb - bg_rgb[None, None, :]), axis=2) * 0.35
            fg = dist > 0.085
            if int(np.sum(fg)) < 16:
                fg = np.abs(luma - bg) > 0.04
        if int(np.sum(fg)) < 8:
            return None
        return fg, luma, float(np.median(luma[fg]))
    except Exception:
        return None


def _auto_align_yup_front_yaw(
    pos: np.ndarray,
    nrm: np.ndarray,
    cols: np.ndarray | None,
    *,
    ref_image: Path | None = None,
    is_triposr_raw: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Select the cardinal Y-rotation (0/90/180/270 deg, det=+1) whose +X view best matches `ref_image` / lit front."""
    if cols is None or len(pos) == 0:
        return pos, nrm, 0
    lums = (0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]).astype(np.float32)
    ref_info = _load_reference_fg_luma(ref_image) if (ref_image is not None and ref_image.is_file()) else None

    def _rot_y(arr: np.ndarray, deg: int) -> np.ndarray:
        if deg == 0 or len(arr) == 0:
            return arr
        out = np.empty_like(arr)
        if deg == 90:
            out[:, 0] = arr[:, 2]
            out[:, 1] = arr[:, 1]
            out[:, 2] = -arr[:, 0]
        elif deg == 180:
            out[:, 0] = -arr[:, 0]
            out[:, 1] = arr[:, 1]
            out[:, 2] = -arr[:, 2]
        else:  # 270
            out[:, 0] = -arr[:, 2]
            out[:, 1] = arr[:, 1]
            out[:, 2] = arr[:, 0]
        return out

    # TripoSR canonical camera faces +X, so never spin TripoSR meshes 90/270 deg sideways (only test 0/180 deg).
    cands = (0, 180) if is_triposr_raw else ((0, 90, 180, 270) if ref_info is not None else (0,))
    if ref_info is None:
        if len(cands) == 1:
            return pos, nrm, 0
        span_x = max(1e-4, float(pos[:, 0].max() - pos[:, 0].min()))
        mid_x = 0.5 * float(pos[:, 0].min() + pos[:, 0].max())
        pos_m = pos[:, 0] > (mid_x + 0.12 * span_x)
        neg_m = pos[:, 0] < (mid_x - 0.12 * span_x)
        if np.any(pos_m) and np.any(neg_m):
            lp = float(np.mean(lums[pos_m]))
            ln = float(np.mean(lums[neg_m]))
            if ln - lp > 0.08:
                return _rot_y(pos, 180), _rot_y(nrm, 180), 180
        return pos, nrm, 0

    ref_fg, ref_luma, _ = ref_info
    N = ref_fg.shape[0]
    rys, rxs = np.where(ref_fg)
    rx0, rx1 = int(rxs.min()), int(rxs.max())
    ry0, ry1 = int(rys.min()), int(rys.max())
    rw = max(1, rx1 - rx0)
    rh = max(1, ry1 - ry0)

    best_deg = 0
    best_score = -1e9
    zero_score = -1e9
    for deg in cands:
        rp = _rot_y(pos, deg)
        span_x = max(1e-4, float(rp[:, 0].max() - rp[:, 0].min()))
        mid_x = 0.5 * float(rp[:, 0].min() + rp[:, 0].max())
        f_mask = rp[:, 0] > (mid_x + 0.10 * span_x)
        b_mask = rp[:, 0] < (mid_x - 0.10 * span_x)
        lum_adv = (float(np.mean(lums[f_mask])) - float(np.mean(lums[b_mask]))) if (np.any(f_mask) and np.any(b_mask)) else 0.0

        # Orthographic +X view: screen_right = -Z, screen_up = +Y
        u = -rp[:, 2]
        v = rp[:, 1]
        umin, umax = float(u.min()), float(u.max())
        vmin, vmax = float(v.min()), float(v.max())
        ix = np.clip(((u - umin) / max(1e-6, umax - umin) * rw + rx0).astype(np.int32), 0, N - 1)
        iy = np.clip(((vmax - v) / max(1e-6, vmax - vmin) * rh + ry0).astype(np.int32), 0, N - 1)
        zbuf = np.full((N, N), -1e9, dtype=np.float32)
        lbuf = np.full((N, N), -1.0, dtype=np.float32)
        # Depth sort ascending so frontmost (+X max) wins vectorized assignment
        order = np.argsort(rp[:, 0], kind="mergesort")
        oi = order
        zbuf[iy[oi], ix[oi]] = rp[oi, 0]
        lbuf[iy[oi], ix[oi]] = lums[oi]
        mf = lbuf >= 0.0
        inter = int(np.sum(mf & ref_fg))
        union = int(np.sum(mf | ref_fg))
        iou = inter / max(1, union)
        corr = 0.0
        if inter >= 16:
            mr = ref_luma[mf & ref_fg]
            mm = lbuf[mf & ref_fg]
            mr_c = mr - float(np.mean(mr))
            mm_c = mm - float(np.mean(mm))
            denom = float(np.sqrt(np.sum(mr_c * mr_c) * np.sum(mm_c * mm_c)))
            if denom > 1e-6:
                corr = float(np.sum(mr_c * mm_c)) / denom
        sc = 0.55 * iou + 0.30 * max(0.0, corr) + 0.35 * lum_adv
        if deg == 0:
            zero_score = sc
        if sc > best_score:
            best_score = sc
            best_deg = deg

    margin = 0.10 if (is_triposr_raw and best_deg == 180) else 0.04
    if best_deg != 0 and (best_score - zero_score) <= margin:
        best_deg = 0
    return _rot_y(pos, best_deg), _rot_y(nrm, best_deg), best_deg


def _calibrate_vertex_luma_to_ref(
    pos: np.ndarray,
    cols: np.ndarray | None,
    ref_image: Path | None,
) -> np.ndarray | None:
    """Gently lift baked front vertex colors when single-view reconstruction is markedly darker than `ref_image`."""
    if cols is None or len(cols) == 0 or ref_image is None or not ref_image.is_file():
        return cols
    ref_info = _load_reference_fg_luma(ref_image)
    if ref_info is None:
        return cols
    _, _, ref_med = ref_info
    front_m = pos[:, 0] >= 0.0
    sample = cols[front_m] if np.any(front_m) else cols
    lums = 0.299 * sample[:, 0] + 0.587 * sample[:, 1] + 0.114 * sample[:, 2]
    mesh_med = float(np.median(lums))
    if mesh_med <= 1e-4 or (ref_med - mesh_med) <= 0.08:
        return cols
    gain = min(1.38, max(1.0, ref_med / mesh_med))
    return np.clip(cols * gain, 0.02, 0.96).astype(np.float32)



def _load_reference_fg_rgba(ref_path: Path | None, size: int = 384) -> tuple[np.ndarray, np.ndarray] | None:
    """Load `ref_path` cropped to its foreground bounding box -> `(fg_mask (size,size), rgb (size,size,3))`."""
    if ref_path is None or not Path(ref_path).is_file():
        return None
    try:
        from PIL import Image  # type: ignore[import-not-found]
        with Image.open(ref_path) as im:
            im = im.convert("RGBA")
            arr = np.asarray(im, dtype=np.float32) / 255.0
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        if float(alpha.min()) < 0.90:
            fg = alpha >= 0.35
        else:
            border = np.concatenate([luma[0, :], luma[-1, :], luma[:, 0], luma[:, -1]])
            border_rgb = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0)
            bg = float(np.median(border))
            bg_rgb = np.median(border_rgb, axis=0)
            dist = np.abs(luma - bg) + np.max(np.abs(rgb - bg_rgb[None, None, :]), axis=2) * 0.40
            fg = dist > 0.085
            if int(np.sum(fg)) < 24:
                fg = np.abs(luma - bg) > 0.04
        ys, xs = np.where(fg)
        if len(ys) < 16:
            return None
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop_rgb = np.clip(rgb[y0:y1, x0:x1] * 255.0, 0, 255).astype(np.uint8)
        crop_fg = (fg[y0:y1, x0:x1].astype(np.uint8) * 255)
        res_rgb = np.asarray(
            Image.fromarray(crop_rgb, mode="RGB").resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        res_fg = np.asarray(
            Image.fromarray(crop_fg, mode="L").resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        return (res_fg >= 0.45), np.clip(res_rgb, 0.0, 1.0).astype(np.float32)
    except Exception:  # noqa: BLE001
        return None


def _project_front_reference_onto_atlas(
    alb_rgb: np.ndarray,
    pos: np.ndarray,
    nrm: np.ndarray,
    uvs: np.ndarray,
    ref_path: Path | None,
    *,
    sharpness: float = 0.72,
) -> tuple[np.ndarray, bool]:
    """Blend crisp orthographic front reference pixels onto the front-hemisphere UV atlas (`u < 0.50`)."""
    sh = max(0.0, min(1.0, float(sharpness)))
    if sh <= 0.01 or ref_path is None or len(pos) < 8 or len(uvs) != len(pos):
        return alb_rgb, False
    ref_data = _load_reference_fg_rgba(ref_path, size=min(512, max(128, alb_rgb.shape[0])))
    if ref_data is None:
        return alb_rgb, False
    ref_fg, ref_rgb = ref_data
    front_mask = (uvs[:, 0] > 0.005) & (uvs[:, 0] < 0.495)
    if int(np.sum(front_mask)) < 12:
        front_mask = pos[:, 0] >= float(0.5 * (pos[:, 0].min() + pos[:, 0].max()))
    if int(np.sum(front_mask)) < 12:
        return alb_rgb, False
    fz = pos[front_mask, 2]
    fy = pos[front_mask, 1]
    fu = uvs[front_mask, 0]
    fv = uvs[front_mask, 1]
    z_span = max(1e-4, float(fz.max() - fz.min()))
    y_span = max(1e-4, float(fy.max() - fy.min()))
    # Linear fit u = a_u * z + b_u, v = a_v * y + b_v
    if float(np.std(fz)) < 1e-4 or float(np.std(fy)) < 1e-4:
        return alb_rgb, False
    a_u, b_u = np.polyfit(fz, fu, 1)
    a_v, b_v = np.polyfit(fy, fv, 1)
    if abs(a_u) < 1e-4 or abs(a_v) < 1e-4:
        return alb_rgb, False

    tex_h, tex_w = alb_rgb.shape[:2]
    # Splat frontness normal weight onto UV canvas so grazing side edges stay softly blended
    fnx = np.clip(nrm[front_mask, 0], 0.0, 1.0)
    f_grid = np.zeros((tex_h, tex_w), dtype=np.float32)
    f_cnt = np.zeros((tex_h, tex_w), dtype=np.int32)
    upx = np.clip((fu * (tex_w - 1)).astype(np.int32), 0, tex_w - 1)
    upy = np.clip((fv * (tex_h - 1)).astype(np.int32), 0, tex_h - 1)
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            yy = np.clip(upy + dy, 0, tex_h - 1)
            xx = np.clip(upx + dx, 0, tex_w - 1)
            np.add.at(f_grid, (yy, xx), fnx)
            np.add.at(f_cnt, (yy, xx), 1)
    front_weight = np.where(f_cnt > 0, f_grid / np.maximum(f_cnt, 1), 0.72)
    # Propagate nonzero weights slightly for triangle interiors
    for _ in range(4):
        empty = f_cnt == 0
        if not np.any(empty):
            break
        acc = np.zeros_like(front_weight)
        cnt = np.zeros_like(f_cnt)
        for dy, dx in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            ys = slice(max(0, dy), tex_h + min(0, dy))
            xs = slice(max(0, dx), tex_w + min(0, dx))
            yd = slice(max(0, -dy), tex_h + min(0, -dy))
            xd = slice(max(0, -dx), tex_w + min(0, -dx))
            m = f_cnt[ys, xs] > 0
            acc[yd, xd] += np.where(m, front_weight[ys, xs], 0.0)
            cnt[yd, xd] += m.astype(np.int32)
        upd = empty & (cnt > 0)
        if not np.any(upd):
            break
        front_weight[upd] = acc[upd] / cnt[upd]
        f_cnt[upd] = 1

    u_min_f, u_max_f = float(fu.min()), float(fu.max())
    v_min_f, v_max_f = float(fv.min()), float(fv.max())
    y_min_f, y_max_f = float(fy.min()), float(fy.max())
    z_min_f, z_max_f = float(fz.min()), float(fz.max())

    u_coords = np.linspace(0.0, 1.0, tex_w, dtype=np.float32)[None, :]
    v_coords = np.linspace(0.0, 1.0, tex_h, dtype=np.float32)[:, None]
    in_atlas = (
        (u_coords >= max(0.005, u_min_f - 0.02))
        & (u_coords <= min(0.495, u_max_f + 0.02))
        & (v_coords >= max(0.005, v_min_f - 0.02))
        & (v_coords <= min(0.995, v_max_f + 0.02))
    )
    z_world = (u_coords - float(b_u)) / float(a_u)
    y_world = (v_coords - float(b_v)) / float(a_v)
    # Camera looks from +X toward -X: screen-left is +Z (ix=0), screen-right is -Z (ix=1)
    ix_norm = (z_max_f - z_world) / z_span
    iy_norm = (y_max_f - y_world) / y_span
    valid_proj = in_atlas & (ix_norm >= 0.0) & (ix_norm <= 1.0) & (iy_norm >= 0.0) & (iy_norm <= 1.0)
    if not np.any(valid_proj):
        return alb_rgb, False

    rh, rw = ref_rgb.shape[:2]
    ix_f = np.clip(ix_norm * (rw - 1), 0.0, rw - 1.001)
    iy_f = np.clip(iy_norm * (rh - 1), 0.0, rh - 1.001)
    ix0 = np.floor(ix_f).astype(np.int32)
    iy0 = np.floor(iy_f).astype(np.int32)
    fx = (ix_f - ix0)[:, :, None]
    fy_i = (iy_f - iy0)[:, :, None]
    ix1 = np.minimum(ix0 + 1, rw - 1)
    iy1 = np.minimum(iy0 + 1, rh - 1)
    sampled_rgb = (
        ref_rgb[iy0, ix0] * (1.0 - fx) * (1.0 - fy_i)
        + ref_rgb[iy0, ix1] * fx * (1.0 - fy_i)
        + ref_rgb[iy1, ix0] * (1.0 - fx) * fy_i
        + ref_rgb[iy1, ix1] * fx * fy_i
    )
    sampled_fg = ref_fg[np.round(iy_f).astype(np.int32), np.round(ix_f).astype(np.int32)]

    # Smoothly roll off projection near grazing side edges (|n_x| -> 0) so side profiles do not smear front pixels
    fw_clean = np.clip((front_weight - 0.08) / 0.92, 0.0, 1.0)
    blend = np.where(valid_proj & sampled_fg, sh * np.power(fw_clean, 1.25), 0.0)
    out_rgb = alb_rgb * (1.0 - blend[:, :, None]) + sampled_rgb * blend[:, :, None]
    return np.clip(out_rgb, 0.0, 1.0).astype(np.float32), True


def _detect_focal_landmarks(
    ref_path: Path | None,
    *,
    subject_hint: str = "",
    archetype_hint: str = "",
    focal_mode: str = "auto",
) -> dict[str, Any]:
    """Detect symmetric eye landmarks & optional horn/crest peak from cropped reference image."""
    mode = (focal_mode or "auto").strip().lower()
    if mode == "off":
        return {"eyes": [], "horn": None}
    subj = (subject_hint or "").strip().lower()
    arch = (archetype_hint or "").strip().lower()
    non_creature = any(k in subj for k in ("tree", "oak", "pine", "castle", "tower", "house", "sword", "axe", "shield", "car", "bus", "ship", "rock"))
    if non_creature or arch in ("architecture", "foliage", "vehicle", "weapon", "tool"):
        return {"eyes": [], "horn": None}
    is_character = (
        arch in ("biped", "quadruped", "prop_creature", "creature")
        or any(k in subj for k in ("goblin", "wizard", "unicorn", "ganesha", "elf", "orc", "hero", "knight", "dragon", "cat", "dog", "fox", "monster"))
        or mode in ("eyes_only", "head_and_horn")
    )
    if not is_character:
        return {"eyes": [], "horn": None}

    ref_data = _load_reference_fg_rgba(ref_path, size=128)
    eyes: list[tuple[float, float, float]] = []
    horn: dict[str, float] | None = None
    has_horn_kw = any(k in subj for k in ("unicorn", "horn", "narwhal", "rhino", "triceratops", "demon", "imp"))

    if ref_data is not None:
        fg, rgb = ref_data
        h, w = fg.shape
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        # Local contrast relative to 9x9 neighborhood in upper head region [0.14*H..0.46*H]
        pad = np.pad(luma, 4, mode="edge")
        blur = np.zeros_like(luma)
        for dy in range(9):
            for dx in range(9):
                blur += pad[dy : dy + h, dx : dx + w]
        blur /= 81.0
        contrast = np.abs(luma - blur) * fg.astype(np.float32)
        y_lo, y_hi = int(0.16 * h), int(0.44 * h)
        lx_lo, lx_hi = int(0.24 * w), int(0.47 * w)
        rx_lo, rx_hi = int(0.53 * w), int(0.76 * w)
        left_patch = contrast[y_lo:y_hi, lx_lo:lx_hi]
        right_patch = contrast[y_lo:y_hi, rx_lo:rx_hi]
        if left_patch.size > 0 and right_patch.size > 0:
            ly_r, lx_r = np.unravel_index(int(np.argmax(left_patch)), left_patch.shape)
            ry_r, rx_r = np.unravel_index(int(np.argmax(right_patch)), right_patch.shape)
            l_val = float(left_patch[ly_r, lx_r])
            r_val = float(right_patch[ry_r, rx_r])
            ly_n = (y_lo + int(ly_r)) / float(h)
            lx_n = (lx_lo + int(lx_r)) / float(w)
            ry_n = (y_lo + int(ry_r)) / float(h)
            rx_n = (rx_lo + int(rx_r)) / float(w)
            if l_val > 0.06 and r_val > 0.06 and abs(ly_n - ry_n) < 0.07:
                avg_y = 0.5 * (ly_n + ry_n)
                eyes = [(lx_n, avg_y, 0.026), (rx_n, avg_y, 0.026)]
        if not eyes and mode in ("eyes_only", "head_and_horn"):
            eyes = [(0.39, 0.27, 0.025), (0.61, 0.27, 0.025)]

        if mode == "head_and_horn" or (mode == "auto" and has_horn_kw):
            top_band = fg[: int(0.24 * h), int(0.32 * w) : int(0.68 * w)]
            tys, txs = np.where(top_band)
            if len(tys) >= 4:
                tip_idx = int(np.argmin(tys))
                tip_y = float(tys[tip_idx]) / float(h)
                tip_x = (int(0.32 * w) + float(txs[tip_idx])) / float(w)
                base_y = min(0.26, max(tip_y + 0.10, 0.18))
                base_x = 0.50 * (tip_x + 0.50)
                horn = {"tip_x": tip_x, "tip_y": tip_y, "base_x": base_x, "base_y": base_y}
    else:
        if mode in ("eyes_only", "head_and_horn"):
            eyes = [(0.39, 0.27, 0.025), (0.61, 0.27, 0.025)]
        if mode == "head_and_horn" or has_horn_kw:
            horn = {"tip_x": 0.50, "tip_y": 0.03, "base_x": 0.50, "base_y": 0.18}
    return {"eyes": eyes, "horn": horn}


def _build_uv_sphere_geom(
    center: np.ndarray,
    radius: float,
    rings: int = 10,
    segs: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build outward-wound UV sphere `(pos, nrm, uv, tris)` in glTF Y-up."""
    verts: list[list[float]] = []
    nrms: list[list[float]] = []
    uvs: list[list[float]] = []
    for r_i in range(rings + 1):
        phi = math.pi * (r_i / float(rings))
        sp = math.sin(phi)
        cp = math.cos(phi)
        for s_i in range(segs + 1):
            theta = 2.0 * math.pi * (s_i / float(segs))
            nx = sp * math.cos(theta)
            ny = cp
            nz = sp * math.sin(theta)
            verts.append([center[0] + radius * nx, center[1] + radius * ny, center[2] + radius * nz])
            nrms.append([nx, ny, nz])
            uvs.append([s_i / float(segs), r_i / float(rings)])
    tris: list[list[int]] = []
    stride = segs + 1
    for r_i in range(rings):
        for s_i in range(segs):
            a = r_i * stride + s_i
            b = a + stride
            c = a + 1
            d = b + 1
            if r_i > 0:
                tris.append([a, b, c])
            if r_i < rings - 1:
                tris.append([c, b, d])
    pos_a = np.asarray(verts, dtype=np.float32)
    nrm_a = np.asarray(nrms, dtype=np.float32)
    uv_a = np.asarray(uvs, dtype=np.float32)
    tri_a = np.asarray(tris, dtype=np.uint32)
    # Verify outward winding via signed volume relative to center
    rel = pos_a - center[None, :]
    v0, v1, v2 = rel[tri_a[:, 0]], rel[tri_a[:, 1]], rel[tri_a[:, 2]]
    if float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) < 0.0:
        tri_a = tri_a[:, [0, 2, 1]]
    return pos_a, nrm_a, uv_a, tri_a


def _build_fluted_horn_geom(
    base_pos: np.ndarray,
    tip_pos: np.ndarray,
    base_radius: float,
    rings: int = 10,
    segs: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build tapered fluted horn `(pos, nrm, uv, tris)` from `base_pos` to `tip_pos`."""
    axis = tip_pos - base_pos
    alen = max(1e-4, float(np.linalg.norm(axis)))
    u_ax = axis / alen
    ref_vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(u_ax, ref_vec))) > 0.9:
        ref_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    t1 = np.cross(u_ax, ref_vec)
    t1 = t1 / max(1e-6, float(np.linalg.norm(t1)))
    t2 = np.cross(u_ax, t1)

    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    for r_i in range(rings + 1):
        t = r_i / float(rings)
        rad = max(0.002, base_radius * ((1.0 - t) ** 0.85))
        c = base_pos + axis * t
        twist = t * 2.4 * math.pi
        for s_i in range(segs + 1):
            ang = 2.0 * math.pi * (s_i / float(segs))
            flute = 1.0 + 0.08 * math.cos(5.0 * ang + twist) * (1.0 - 0.5 * t)
            rr = rad * flute
            p = c + (t1 * math.cos(ang) + t2 * math.sin(ang)) * rr
            verts.append([float(p[0]), float(p[1]), float(p[2])])
            uvs.append([s_i / float(segs), t])
    # Base cap center + tip point
    base_center_idx = len(verts)
    verts.append([float(base_pos[0]), float(base_pos[1]), float(base_pos[2])])
    uvs.append([0.5, 0.0])

    tris: list[list[int]] = []
    stride = segs + 1
    for r_i in range(rings):
        for s_i in range(segs):
            a = r_i * stride + s_i
            b = a + stride
            c = a + 1
            d = b + 1
            tris.append([a, c, b])
            tris.append([c, d, b])
    for s_i in range(segs):
        tris.append([base_center_idx, s_i + 1, s_i])

    pos_a = np.asarray(verts, dtype=np.float32)
    uv_a = np.asarray(uvs, dtype=np.float32)
    tri_a = np.asarray(tris, dtype=np.uint32)
    mid = 0.5 * (base_pos + tip_pos)
    rel = pos_a - mid[None, :]
    v0, v1, v2 = rel[tri_a[:, 0]], rel[tri_a[:, 1]], rel[tri_a[:, 2]]
    if float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2)))) < 0.0:
        tri_a = tri_a[:, [0, 2, 1]]
    nrm_a = _compute_smooth_normals(pos_a, tri_a)
    return pos_a, nrm_a, uv_a, tri_a


def _inject_procedural_focal_parts(
    pos: np.ndarray,
    *,
    ref_path: Path | None,
    subject_hint: str = "",
    archetype_hint: str = "",
    focal_mode: str = "auto",
) -> list[dict[str, Any]]:
    """Build anchored procedural `eye_L`, `eye_R`, and `horn_crest` parts snapped onto `+X` surface."""
    lm = _detect_focal_landmarks(
        ref_path,
        subject_hint=subject_hint,
        archetype_hint=archetype_hint,
        focal_mode=focal_mode,
    )
    if not lm["eyes"] and not lm["horn"]:
        return []
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    h_world = max(0.2, float(hi[1] - lo[1]))
    x_mid = float(0.5 * (lo[0] + hi[0]))
    z_min, z_max = float(lo[2]), float(hi[2])
    y_min, y_max = float(lo[1]), float(hi[1])
    z_span = max(1e-4, z_max - z_min)
    y_span = max(1e-4, y_max - y_min)
    front_pts = pos[pos[:, 0] >= x_mid - 0.05 * float(hi[0] - lo[0])]
    if len(front_pts) < 12:
        front_pts = pos

    def _snap_front_x(y_t: float, z_t: float, search_r: float) -> float:
        d2 = (front_pts[:, 1] - y_t) ** 2 + (front_pts[:, 2] - z_t) ** 2
        near = front_pts[d2 <= (search_r * search_r)]
        if len(near) == 0:
            idx_best = int(np.argmin(d2))
            return float(front_pts[idx_best, 0])
        return float(np.percentile(near[:, 0], 85.0))

    parts: list[dict[str, Any]] = []
    for idx, (ix_n, iy_n, rad_n) in enumerate(lm["eyes"][:2]):
        z_t = z_max - float(ix_n) * z_span
        y_t = y_max - float(iy_n) * y_span
        r_eye = max(0.014, min(0.042, float(rad_n) * h_world))
        x_surf = _snap_front_x(y_t, z_t, max(0.06 * h_world, r_eye * 2.5))
        sclera_center = np.array([x_surf - 0.15 * r_eye, y_t, z_t], dtype=np.float32)
        sp, sn, suv, stri = _build_uv_sphere_geom(sclera_center, r_eye, rings=10, segs=12)
        side_name = "eye_L" if z_t >= 0.0 else "eye_R"
        if idx == 1 and parts and parts[-1]["name"] == side_name:
            side_name = "eye_R" if side_name == "eye_L" else "eye_L"
        parts.append({
            "name": side_name,
            "pos": sp, "nrm": sn, "uv": suv, "tris": stri,
            "base_color": [0.94, 0.94, 0.90, 1.0],
            "roughness": 0.16,
            "metallic": 0.02,
        })
        pupil_center = np.array([x_surf + 0.45 * r_eye, y_t, z_t], dtype=np.float32)
        pp, pn, puv, ptri = _build_uv_sphere_geom(pupil_center, 0.56 * r_eye, rings=8, segs=10)
        parts.append({
            "name": f"{side_name}_pupil",
            "pos": pp, "nrm": pn, "uv": puv, "tris": ptri,
            "base_color": [0.05, 0.05, 0.07, 1.0],
            "roughness": 0.06,
            "metallic": 0.05,
        })

    if lm["horn"]:
        hn = lm["horn"]
        z_base = z_max - float(hn["base_x"]) * z_span
        y_base = y_max - float(hn["base_y"]) * y_span
        z_tip = z_max - float(hn["tip_x"]) * z_span
        y_tip = max(y_max + 0.02 * h_world, y_max - float(hn["tip_y"]) * y_span)
        x_base = _snap_front_x(y_base, z_base, 0.08 * h_world) - 0.015 * h_world
        base_pos = np.array([x_base, y_base, z_base], dtype=np.float32)
        tip_pos = np.array([x_base + 0.09 * h_world, y_tip, z_tip], dtype=np.float32)
        hp, hnrm, huv, htri = _build_fluted_horn_geom(base_pos, tip_pos, base_radius=max(0.018, 0.032 * h_world))
        parts.append({
            "name": "horn_crest",
            "pos": hp, "nrm": hnrm, "uv": huv, "tris": htri,
            "base_color": [0.95, 0.90, 0.78, 1.0],
            "roughness": 0.30,
            "metallic": 0.08,
        })
    return parts


def prepare_neural_full_glb(
    raw_glb: Path | str,
    out_glb: Path | str,
    *,
    fallback_rgb: tuple[float, float, float] = (0.68, 0.64, 0.60),
    bake_size: int = 1024,
    min_height: float = 0.65,
    max_height: float = 2.4,
    source_backend: str = "",
    polish: bool = True,
    ref_image: Path | str | None = None,
    uv_front_sharpness: float = 0.72,
    procedural_focal_parts: str = "auto",
    subject_hint: str = "",
    archetype_hint: str = "",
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

    polished_by_kit = False
    if polish:
        polished_res = _try_rust_polish_glb(raw_p)
        if polished_res is not None:
            gltf, bin_bytes, polished_by_kit = polished_res
    # Vertex-colored neural mesh (TripoSR): orient upright (+Y up, +X front), ground Y=0, bake COLOR_0 -> PBR albedo + Sobel normal PNG + TANGENT.
    is_triposr_raw = str(source_backend or "").strip().lower() == "triposr"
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
            if is_triposr_raw:
                # TripoSR extract_mesh GLB has canonical Z-up with +X facing the input camera (+Y screen-right).
                # Proper rotation (det = +1) into glTF Y-up (+X front, +Y up, -Z screen-right):
                # (x_raw, y_raw, z_raw) -> (+x_raw, +z_raw, -y_raw).
                pos_rot = np.empty_like(pos_y)
                pos_rot[:, 0] = pos_y[:, 0]
                pos_rot[:, 1] = pos_y[:, 2]
                pos_rot[:, 2] = -pos_y[:, 1]
                pos_y = pos_rot
            n = len(pos_y)
            if n == 0:
                continue
            if "indices" in prim:
                idx = _read_accessor(gltf, bin_bytes, int(prim["indices"])).reshape(-1).astype(np.uint32)
            else:
                idx = np.arange(n, dtype=np.uint32)
            tris = idx[: (len(idx) // 3) * 3].reshape((-1, 3)) + v_off

            nrm_y = (
                None if is_triposr_raw else (
                    _read_accessor(gltf, bin_bytes, int(attrs["NORMAL"])).astype(np.float32)
                    if "NORMAL" in attrs
                    else None
                )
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
                    c3 = c[:, :3]
                    if float(c3.max()) > 1.01:
                        c3 = c3 / 255.0
                    col_arr = c3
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
    # Remove tiny detached floating speckles (< 2.5% of largest shell) from neural sculpt imports
    if len(tris) >= 32 and len(pos) >= 16:
        q_pos = np.round(pos, 4)
        _, inv_w = np.unique(q_pos, axis=0, return_inverse=True)
        n_w = int(inv_w.max()) + 1 if len(inv_w) else 0
        if n_w > 0:
            par = list(range(n_w))
            def _find_w(x: int) -> int:
                while par[x] != x:
                    par[x] = par[par[x]]
                    x = par[x]
                return x
            t_w = inv_w[tris]
            for a, b, c in t_w:
                ra, rb, rc = _find_w(int(a)), _find_w(int(b)), _find_w(int(c))
                if ra != rb:
                    par[rb] = ra
                if ra != rc:
                    par[rc] = ra
            roots = [_find_w(i) for i in range(n_w)]
            t_roots = [roots[int(t_w[ti, 0])] for ti in range(len(t_w))]
            counts: dict[int, int] = {}
            for r in t_roots:
                counts[r] = counts.get(r, 0) + 1
            if len(counts) > 1:
                best_r, best_c = max(counts.items(), key=lambda kv: kv[1])
                min_keep = max(24, int(best_c * 0.025))
                keep_mask = np.array([counts[r] >= min_keep for r in t_roots], dtype=bool)
                if int(np.sum(keep_mask)) >= 12 and not bool(np.all(keep_mask)):
                    tris = tris[keep_mask]
    cols = np.vstack(all_col) if has_any_col else None
    uvs = np.vstack(all_uv).astype(np.float32)
    nrm = np.vstack(all_nrm).astype(np.float32)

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

    ref_p = Path(ref_image) if ref_image else None
    pos, nrm, aligned_yaw_deg = _auto_align_yup_front_yaw(
        pos, nrm, cols, ref_image=ref_p, is_triposr_raw=is_triposr_raw,
    )
    if aligned_yaw_deg != 0:
        # Re-center X/Z cleanly after cardinal yaw rotation
        lo2, hi2 = pos.min(axis=0), pos.max(axis=0)
        pos[:, 0] -= float(0.5 * (lo2[0] + hi2[0]))
        pos[:, 2] -= float(0.5 * (lo2[2] + hi2[2]))
    cols = _calibrate_vertex_luma_to_ref(pos, cols, ref_p)

    # Ensure outward triangle winding (protects against skimage vs torchmcubes sign conventions).
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    signed_vol6 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
    if signed_vol6 < -1e-6:
        tris = tris[:, [0, 2, 1]]
        nrm = np.zeros_like(pos)

    # Always synthesize non-overlapping Front/Back Split-Hemisphere UVs when baking COLOR_0
    # (or when TEXCOORD_0 is missing) so fragmented Blender Smart-UV charts NEVER smear back colors across the face.
    if has_any_col or float(uvs.min()) < 0.0 or float(uvs.max() - uvs.min()) < 0.05:
        tri_cx = (pos[tris[:, 0], 0] + pos[tris[:, 1], 0] + pos[tris[:, 2], 0]) / 3.0
        front_mask = tri_cx >= 0.0
        front_tris = tris[front_mask]
        back_tris = tris[~front_mask]
        span_yz = max(float(pos[:, 2].max() - pos[:, 2].min()), float(pos[:, 1].max()), 1e-4)
        new_pos_parts: list[np.ndarray] = []
        new_nrm_parts: list[np.ndarray] = []
        new_uv_parts: list[np.ndarray] = []
        new_col_parts: list[np.ndarray] = []
        new_tri_parts: list[np.ndarray] = []
        v_base = 0
        for is_front, sub_tris in ((True, front_tris), (False, back_tris)):
            if len(sub_tris) == 0:
                continue
            uniq, inv = np.unique(sub_tris.reshape(-1), return_inverse=True)
            sp = pos[uniq]
            sn = nrm[uniq]
            st = inv.reshape((-1, 3)).astype(np.uint32) + v_base
            # Front (+X): left atlas [0.02..0.48]; Back (-X): right atlas [0.52..0.98]
            z_norm = np.clip(sp[:, 2] / span_yz, -0.5, 0.5)
            u_center = 0.25 if is_front else 0.75
            u_dir = 0.42 if is_front else -0.42
            u_sub = np.clip(u_center + z_norm * u_dir, 0.02 if is_front else 0.52, 0.48 if is_front else 0.98)
            v_sub = np.clip(0.97 - (sp[:, 1] / span_yz) * 0.92, 0.03, 0.97)
            new_pos_parts.append(sp)
            new_nrm_parts.append(sn)
            new_uv_parts.append(np.column_stack([u_sub, v_sub]).astype(np.float32))
            if cols is not None:
                new_col_parts.append(cols[uniq])
            new_tri_parts.append(st)
            v_base += len(uniq)
        pos = np.vstack(new_pos_parts).astype(np.float32)
        nrm = np.vstack(new_nrm_parts).astype(np.float32)
        uvs = np.vstack(new_uv_parts).astype(np.float32)
        tris = np.vstack(new_tri_parts).astype(np.uint32)
        cols = np.vstack(new_col_parts).astype(np.float32) if new_col_parts else None
    else:
        uvs = np.clip(uvs, 0.0, 1.0).astype(np.float32)

    nlens = np.linalg.norm(nrm, axis=1)
    if float(np.min(nlens)) < 0.5:
        nrm = _compute_smooth_normals(pos, tris)
    else:
        nrm = (nrm / np.maximum(nlens[:, None], 1e-8)).astype(np.float32)

    tan = _compute_tangents(pos, nrm, uvs, tris)
    alb_rgb, dom_rgb = _bake_vertex_colors_rgb(uvs, cols, fallback_rgb=fallback_rgb, size=bake_size, tris=tris)
    alb_rgb, ref_uv_projected = _project_front_reference_onto_atlas(
        alb_rgb, pos, nrm, uvs, ref_p, sharpness=uv_front_sharpness,
    )
    png_bytes = _encode_rgb_png(np.clip(alb_rgb * 255.0, 0, 255).astype(np.uint8))
    nrm_png_bytes = _bake_sobel_normal_png(alb_rgb, strength=2.4)
    # Packed glTF ORM texture: R = cavity AO, G = micro-detail roughness map, B = metallic
    luma_m = (0.299 * alb_rgb[:, :, 0] + 0.587 * alb_rgb[:, :, 1] + 0.114 * alb_rgb[:, :, 2]).astype(np.float32)
    gx_m = np.abs(np.roll(luma_m, -1, axis=1) - np.roll(luma_m, 1, axis=1))
    gy_m = np.abs(np.roll(luma_m, -1, axis=0) - np.roll(luma_m, 1, axis=0))
    grad_m = np.clip(np.hypot(gx_m, gy_m) * 3.5, 0.0, 1.0)
    ao_chan = np.clip(0.68 + 0.32 * luma_m - 0.18 * grad_m, 0.45, 1.0)
    rough_chan = np.clip(0.86 + 0.14 * (1.0 - grad_m) - 0.12 * (luma_m - 0.5), 0.70, 1.0)
    orm_rgb = np.stack([ao_chan, rough_chan, np.full_like(ao_chan, 0.03)], axis=-1)
    orm_png_bytes = _encode_rgb_png(np.clip(orm_rgb * 255.0, 0, 255).astype(np.uint8))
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
    nrm_img_bv = add_bytes(nrm_png_bytes)
    orm_img_bv = add_bytes(orm_png_bytes)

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
                "metallicFactor": 0.03,
                "roughnessFactor": 0.58,
                "metallicRoughnessTexture": {"index": 2},
            },
            "normalTexture": {"index": 1, "scale": 0.90},
            "occlusionTexture": {"index": 2, "strength": 0.85},
        }],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [
            {"bufferView": img_bv, "mimeType": "image/png"},
            {"bufferView": nrm_img_bv, "mimeType": "image/png"},
            {"bufferView": orm_img_bv, "mimeType": "image/png"},
        ],
        "textures": [
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
            {"sampler": 0, "source": 2},
        ],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }
    focal_parts = _inject_procedural_focal_parts(
        pos,
        ref_path=ref_p,
        subject_hint=subject_hint or out_p.stem,
        archetype_hint=archetype_hint,
        focal_mode=procedural_focal_parts,
    )
    focal_names: list[str] = []
    extra_tris = 0
    extra_verts = 0
    for fp in focal_parts:
        f_pos = fp["pos"]
        f_nrm = fp["nrm"]
        f_uv = fp["uv"]
        f_tri = fp["tris"]
        f_tan = _compute_tangents(f_pos, f_nrm, f_uv, f_tri)
        fp_acc = add_arr(f_pos, "VEC3", 5126, 34962, minmax=True)
        fn_acc = add_arr(f_nrm, "VEC3", 5126, 34962)
        fu_acc = add_arr(f_uv, "VEC2", 5126, 34962)
        ft_acc = add_arr(f_tan, "VEC4", 5126, 34962)
        fi_acc = add_arr(f_tri.reshape(-1).astype(np.uint32), "SCALAR", 5125, 34963)
        mat_idx = len(out_gltf["materials"])
        out_gltf["materials"].append({
            "name": f"{fp['name']}_pbr",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": fp["base_color"],
                "metallicFactor": float(fp["metallic"]),
                "roughnessFactor": float(fp["roughness"]),
            },
        })
        mesh_idx = len(out_gltf["meshes"])
        out_gltf["meshes"].append({
            "name": fp["name"],
            "primitives": [{
                "attributes": {"POSITION": fp_acc, "NORMAL": fn_acc, "TEXCOORD_0": fu_acc, "TANGENT": ft_acc},
                "indices": fi_acc,
                "material": mat_idx,
            }],
        })
        node_idx = len(out_gltf["nodes"])
        out_gltf["nodes"].append({"name": fp["name"], "mesh": mesh_idx})
        out_gltf["scenes"][0]["nodes"].append(node_idx)
        focal_names.append(fp["name"])
        extra_tris += int(len(f_tri))
        extra_verts += int(len(f_pos))
    out_gltf["buffers"][0]["byteLength"] = len(buf)
    write_glb_raw(out_p, out_gltf, buf)
    nmin = [round(float(x), 4) for x in pos.min(axis=0)]
    nmax = [round(float(x), 4) for x in pos.max(axis=0)]
    return {
        "status": "ok",
        "mode": "full_asset",
        "out_glb": str(out_p),
        "triangle_count": int(len(tris) + extra_tris),
        "vertex_count": int(len(pos) + extra_verts),
        "front_tint": dom_rgb,
        "images": 3,
        "normal_texture": True,
        "roughness_texture": True,
        "occlusion_texture": True,
        "polished_by_kit": polished_by_kit,
        "aligned_yaw_deg": aligned_yaw_deg,
        "ref_uv_projected": bool(ref_uv_projected),
        "focal_parts_added": focal_names,
        "bounds_yup": {"min": nmin, "max": nmax},
    }
def _decode_png_rgb_float(raw_bytes: bytes) -> np.ndarray | None:
    """Decode PNG bytes into (H, W, 3) float32 [0..1] RGB array."""
    import io
    try:
        from PIL import Image  # type: ignore[import-not-found]
        with Image.open(io.BytesIO(raw_bytes)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            return arr
    except Exception:  # noqa: BLE001
        return None


def polish_neural_glb_surface(
    src_glb: Path | str,
    out_glb: Path | str,
    *,
    normal_strength: float = 2.6,
    normal_scale: float = 0.95,
    ao_floor: float = 0.42,
    ao_strength: float = 0.88,
    roughness_base: float = 0.84,
    roughness_range: float = 0.14,
    roughness_factor: float = 0.56,
    metallic_factor: float = 0.03,
    contrast_boost: float = 1.06,
    luma_gain: float = 1.03,
) -> dict[str, Any]:
    """Re-bake albedo, Sobel normal, and packed ORM surface maps on an existing baked GLB without altering mesh geometry."""
    src_p = Path(src_glb)
    out_p = Path(out_glb)
    gltf, bin_bytes, _ = load_glb_raw(src_p)
    bvs = list(gltf.get("bufferViews") or [])
    imgs = list(gltf.get("images") or [])
    mats = list(gltf.get("materials") or [])
    if not imgs or not mats:
        raise ValueError(f"{src_p}: expected baked glTF with images and materials")

    # Find baseColor image index (defaults to 0)
    mat0 = dict(mats[0])
    pbr0 = dict(mat0.get("pbrMetallicRoughness") or {})
    texs = list(gltf.get("textures") or [])
    alb_img_idx = 0
    bc_tex = pbr0.get("baseColorTexture")
    if isinstance(bc_tex, dict) and bc_tex.get("index") is not None:
        t_idx = int(bc_tex["index"])
        if 0 <= t_idx < len(texs) and texs[t_idx].get("source") is not None:
            alb_img_idx = int(texs[t_idx]["source"])
    alb_img_idx = max(0, min(len(imgs) - 1, alb_img_idx))
    alb_bv_idx = imgs[alb_img_idx].get("bufferView")
    if alb_bv_idx is None:
        raise ValueError(f"{src_p}: image {alb_img_idx} lacks bufferView")
    abv = bvs[int(alb_bv_idx)]
    off0 = int(abv.get("byteOffset") or 0)
    len0 = int(abv.get("byteLength") or 0)
    alb_rgb = _decode_png_rgb_float(bin_bytes[off0 : off0 + len0])
    if alb_rgb is None:
        raise ValueError(f"{src_p}: failed to decode baseColor PNG")

    # Apply non-destructive tonal & micro-relief calibration
    alb_tuned = np.clip((alb_rgb - 0.5) * float(contrast_boost) + 0.5, 0.0, 1.0)
    alb_tuned = np.clip(alb_tuned * float(luma_gain), 0.02, 0.98).astype(np.float32)

    png_bytes = _encode_rgb_png(np.clip(alb_tuned * 255.0, 0, 255).astype(np.uint8))
    nrm_png_bytes = _bake_sobel_normal_png(alb_tuned, strength=float(normal_strength))
    luma_m = (0.299 * alb_tuned[:, :, 0] + 0.587 * alb_tuned[:, :, 1] + 0.114 * alb_tuned[:, :, 2]).astype(np.float32)
    gx_m = np.abs(np.roll(luma_m, -1, axis=1) - np.roll(luma_m, 1, axis=1))
    gy_m = np.abs(np.roll(luma_m, -1, axis=0) - np.roll(luma_m, 1, axis=0))
    grad_m = np.clip(np.hypot(gx_m, gy_m) * 3.5, 0.0, 1.0)
    ao_lo = max(0.15, min(0.90, float(ao_floor)))
    ao_chan = np.clip(ao_lo + (1.0 - ao_lo) * (0.45 + 0.55 * luma_m) - 0.18 * grad_m, ao_lo, 1.0)
    rough_chan = np.clip(
        float(roughness_base) + float(roughness_range) * (1.0 - grad_m) - 0.12 * (luma_m - 0.5),
        0.12,
        1.0,
    )
    met_val = max(0.0, min(1.0, float(metallic_factor)))
    orm_rgb = np.stack([ao_chan, rough_chan, np.full_like(ao_chan, met_val)], axis=-1)
    orm_png_bytes = _encode_rgb_png(np.clip(orm_rgb * 255.0, 0, 255).astype(np.uint8))

    # Rebuild compact buffer keeping all non-image bufferViews untouched in order, then appending 3 fresh PNGs
    old_img_bvs = {int(im["bufferView"]) for im in imgs if im.get("bufferView") is not None}
    new_buf = bytearray()
    new_bvs: list[dict[str, Any]] = []
    bv_remap: dict[int, int] = {}
    for old_idx, bv in enumerate(bvs):
        if old_idx in old_img_bvs:
            continue
        _align4_bytes(new_buf)
        o_off = int(bv.get("byteOffset") or 0)
        o_len = int(bv.get("byteLength") or 0)
        n_off = len(new_buf)
        new_buf.extend(bin_bytes[o_off : o_off + o_len])
        nbv = dict(bv)
        nbv["buffer"] = 0
        nbv["byteOffset"] = n_off
        nbv["byteLength"] = o_len
        bv_remap[old_idx] = len(new_bvs)
        new_bvs.append(nbv)

    for acc in gltf.get("accessors") or []:
        if "bufferView" in acc and int(acc["bufferView"]) in bv_remap:
            acc["bufferView"] = bv_remap[int(acc["bufferView"])]

    def _add_img_bv(raw_b: bytes) -> int:
        _align4_bytes(new_buf)
        off = len(new_buf)
        new_buf.extend(raw_b)
        idx = len(new_bvs)
        new_bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw_b)})
        return idx

    alb_bv = _add_img_bv(png_bytes)
    nrm_bv = _add_img_bv(nrm_png_bytes)
    orm_bv = _add_img_bv(orm_png_bytes)

    gltf["bufferViews"] = new_bvs
    gltf["buffers"] = [{"byteLength": len(new_buf)}]
    gltf["images"] = [
        {"bufferView": alb_bv, "mimeType": "image/png"},
        {"bufferView": nrm_bv, "mimeType": "image/png"},
        {"bufferView": orm_bv, "mimeType": "image/png"},
    ]
    if not gltf.get("samplers"):
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    gltf["textures"] = [
        {"sampler": 0, "source": 0},
        {"sampler": 0, "source": 1},
        {"sampler": 0, "source": 2},
    ]
    pbr0["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
    pbr0["baseColorTexture"] = {"index": 0}
    pbr0["metallicFactor"] = float(met_val)
    pbr0["roughnessFactor"] = float(max(0.08, min(1.0, roughness_factor)))
    pbr0["metallicRoughnessTexture"] = {"index": 2}
    mat0["pbrMetallicRoughness"] = pbr0
    mat0["normalTexture"] = {"index": 1, "scale": float(normal_scale)}
    mat0["occlusionTexture"] = {"index": 2, "strength": float(max(0.0, min(1.0, ao_strength)))}
    mats[0] = mat0
    gltf["materials"] = mats

    write_glb_raw(out_p, gltf, bytes(new_buf))
    return {
        "status": "ok",
        "mode": "neural_polish",
        "out_glb": str(out_p),
        "images": 3,
        "normal_texture": True,
        "roughness_texture": True,
        "occlusion_texture": True,
    }


def refine_neural_glb_with_reference(
    src_glb: Path | str,
    out_glb: Path | str,
    *,
    ref_image: Path | str | None = None,
    uv_front_sharpness: float = 0.84,
    procedural_focal_parts: str = "auto",
    subject_hint: str = "",
    archetype_hint: str = "",
    normal_strength: float = 2.8,
    normal_scale: float = 0.95,
    contrast_boost: float = 1.06,
    luma_gain: float = 1.03,
) -> dict[str, Any]:
    """Unlock & refine an already-baked neural GLB: project crisp front ref UV texture & attach procedural focal sub-parts."""
    src_p = Path(src_glb)
    out_p = Path(out_glb)
    gltf, bin_bytes, _ = load_glb_raw(src_p)
    meshes = gltf.get("meshes") or []
    if not meshes:
        raise ValueError(f"{src_p}: no meshes found")
    # Keep only base neural_sculpt geometry so repeated refinements remain idempotent
    base_mesh = meshes[0]
    for m in meshes:
        if str(m.get("name") or "").lower() in ("neural_sculpt", "mesh", "object"):
            base_mesh = m
            break
    prim0 = (base_mesh.get("primitives") or [{}])[0]
    attrs = prim0.get("attributes") or {}
    if "POSITION" not in attrs:
        raise ValueError(f"{src_p}: missing POSITION attribute")
    pos = _read_accessor(gltf, bin_bytes, int(attrs["POSITION"])).astype(np.float32)
    nrm = (
        _read_accessor(gltf, bin_bytes, int(attrs["NORMAL"])).astype(np.float32)
        if "NORMAL" in attrs
        else np.zeros_like(pos)
    )
    uvs = (
        _read_accessor(gltf, bin_bytes, int(attrs["TEXCOORD_0"])).astype(np.float32)
        if "TEXCOORD_0" in attrs
        else np.full((len(pos), 2), -1.0, dtype=np.float32)
    )
    if "indices" in prim0:
        idx = _read_accessor(gltf, bin_bytes, int(prim0["indices"])).reshape(-1).astype(np.uint32)
    else:
        idx = np.arange(len(pos), dtype=np.uint32)
    tris = idx[: (len(idx) // 3) * 3].reshape((-1, 3)).astype(np.uint32)

    images = list(gltf.get("images") or [])
    bvs = list(gltf.get("bufferViews") or [])
    alb_rgb: np.ndarray | None = None
    if images:
        bv0 = bvs[int(images[0]["bufferView"])]
        off = int(bv0.get("byteOffset") or 0)
        ln = int(bv0.get("byteLength") or 0)
        alb_rgb = _decode_png_rgb_float(bin_bytes[off : off + ln])
    if alb_rgb is None:
        alb_rgb = np.full((512, 512, 3), 0.65, dtype=np.float32)

    if abs(float(contrast_boost) - 1.0) > 1e-3 or abs(float(luma_gain) - 1.0) > 1e-3:
        mean_rgb = np.mean(alb_rgb, axis=(0, 1), keepdims=True)
        alb_rgb = np.clip((alb_rgb - mean_rgb) * float(contrast_boost) + mean_rgb * float(luma_gain), 0.0, 1.0)

    ref_p = Path(ref_image) if ref_image else None
    alb_rgb, ref_uv_projected = _project_front_reference_onto_atlas(
        alb_rgb, pos, nrm, uvs, ref_p, sharpness=uv_front_sharpness,
    )
    png_bytes = _encode_rgb_png(np.clip(alb_rgb * 255.0, 0, 255).astype(np.uint8))
    nrm_png_bytes = _bake_sobel_normal_png(alb_rgb, strength=float(normal_strength))
    luma_m = (0.299 * alb_rgb[:, :, 0] + 0.587 * alb_rgb[:, :, 1] + 0.114 * alb_rgb[:, :, 2]).astype(np.float32)
    gx_m = np.abs(np.roll(luma_m, -1, axis=1) - np.roll(luma_m, 1, axis=1))
    gy_m = np.abs(np.roll(luma_m, -1, axis=0) - np.roll(luma_m, 1, axis=0))
    grad_m = np.clip(np.hypot(gx_m, gy_m) * 3.5, 0.0, 1.0)
    ao_chan = np.clip(0.68 + 0.32 * luma_m - 0.18 * grad_m, 0.45, 1.0)
    rough_chan = np.clip(0.86 + 0.14 * (1.0 - grad_m) - 0.12 * (luma_m - 0.5), 0.70, 1.0)
    orm_rgb = np.stack([ao_chan, rough_chan, np.full_like(ao_chan, 0.03)], axis=-1)
    orm_png_bytes = _encode_rgb_png(np.clip(orm_rgb * 255.0, 0, 255).astype(np.uint8))

    nlens = np.linalg.norm(nrm, axis=1)
    if float(np.min(nlens)) < 0.5:
        nrm = _compute_smooth_normals(pos, tris)
    else:
        nrm = (nrm / np.maximum(nlens[:, None], 1e-8)).astype(np.float32)
    tan = _compute_tangents(pos, nrm, uvs, tris)

    buf = bytearray()
    out_bvs: list[dict[str, Any]] = []
    out_accs: list[dict[str, Any]] = []

    def add_arr(arr: np.ndarray, atype: str, ctype: int, target: int | None = None, minmax: bool = False) -> int:
        _align4_bytes(buf)
        raw_b = np.ascontiguousarray(arr).tobytes()
        off = len(buf)
        buf.extend(raw_b)
        bv_idx = len(out_bvs)
        bv_obj: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_b)}
        if target is not None:
            bv_obj["target"] = target
        out_bvs.append(bv_obj)
        acc_idx = len(out_accs)
        acc_obj: dict[str, Any] = {"bufferView": bv_idx, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax and len(arr) > 0:
            acc_obj["min"] = [float(x) for x in arr.min(axis=0)]
            acc_obj["max"] = [float(x) for x in arr.max(axis=0)]
        out_accs.append(acc_obj)
        return acc_idx

    def add_bytes(raw_b: bytes) -> int:
        _align4_bytes(buf)
        off = len(buf)
        buf.extend(raw_b)
        bv_idx = len(out_bvs)
        out_bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw_b)})
        return bv_idx

    pos_acc = add_arr(pos, "VEC3", 5126, 34962, minmax=True)
    nrm_acc = add_arr(nrm, "VEC3", 5126, 34962)
    uv_acc = add_arr(uvs, "VEC2", 5126, 34962)
    tan_acc = add_arr(tan, "VEC4", 5126, 34962)
    idx_acc = add_arr(tris.reshape(-1).astype(np.uint32), "SCALAR", 5125, 34963)
    img_bv = add_bytes(png_bytes)
    nrm_img_bv = add_bytes(nrm_png_bytes)
    orm_img_bv = add_bytes(orm_png_bytes)

    out_gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "agentrig-neural-refined"},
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
                "metallicFactor": 0.03,
                "roughnessFactor": 0.56,
                "metallicRoughnessTexture": {"index": 2},
            },
            "normalTexture": {"index": 1, "scale": float(normal_scale)},
            "occlusionTexture": {"index": 2, "strength": 0.85},
        }],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [
            {"bufferView": img_bv, "mimeType": "image/png"},
            {"bufferView": nrm_img_bv, "mimeType": "image/png"},
            {"bufferView": orm_img_bv, "mimeType": "image/png"},
        ],
        "textures": [
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
            {"sampler": 0, "source": 2},
        ],
        "accessors": out_accs,
        "bufferViews": out_bvs,
        "buffers": [{"byteLength": len(buf)}],
    }

    focal_parts = _inject_procedural_focal_parts(
        pos,
        ref_path=ref_p,
        subject_hint=subject_hint or src_p.stem,
        archetype_hint=archetype_hint,
        focal_mode=procedural_focal_parts,
    )
    focal_names: list[str] = []
    extra_tris = 0
    extra_verts = 0
    for fp in focal_parts:
        f_pos = fp["pos"]
        f_nrm = fp["nrm"]
        f_uv = fp["uv"]
        f_tri = fp["tris"]
        f_tan = _compute_tangents(f_pos, f_nrm, f_uv, f_tri)
        fp_acc = add_arr(f_pos, "VEC3", 5126, 34962, minmax=True)
        fn_acc = add_arr(f_nrm, "VEC3", 5126, 34962)
        fu_acc = add_arr(f_uv, "VEC2", 5126, 34962)
        ft_acc = add_arr(f_tan, "VEC4", 5126, 34962)
        fi_acc = add_arr(f_tri.reshape(-1).astype(np.uint32), "SCALAR", 5125, 34963)
        mat_idx = len(out_gltf["materials"])
        out_gltf["materials"].append({
            "name": f"{fp['name']}_pbr",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": fp["base_color"],
                "metallicFactor": float(fp["metallic"]),
                "roughnessFactor": float(fp["roughness"]),
            },
        })
        mesh_idx = len(out_gltf["meshes"])
        out_gltf["meshes"].append({
            "name": fp["name"],
            "primitives": [{
                "attributes": {"POSITION": fp_acc, "NORMAL": fn_acc, "TEXCOORD_0": fu_acc, "TANGENT": ft_acc},
                "indices": fi_acc,
                "material": mat_idx,
            }],
        })
        node_idx = len(out_gltf["nodes"])
        out_gltf["nodes"].append({"name": fp["name"], "mesh": mesh_idx})
        out_gltf["scenes"][0]["nodes"].append(node_idx)
        focal_names.append(fp["name"])
        extra_tris += int(len(f_tri))
        extra_verts += int(len(f_pos))
    out_gltf["buffers"][0]["byteLength"] = len(buf)
    write_glb_raw(out_p, out_gltf, buf)
    return {
        "status": "ok",
        "mode": "neural_refined",
        "out_glb": str(out_p),
        "triangle_count": int(len(tris) + extra_tris),
        "vertex_count": int(len(pos) + extra_verts),
        "ref_uv_projected": bool(ref_uv_projected),
        "focal_parts_added": focal_names,
    }
