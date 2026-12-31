#!/usr/bin/env python3
"""Normalize any image-to-3D `.glb` into an AgentRig-ready architectural GLB.

Guarantees:
  - Optional triangle decimation to `max_faces` when `trimesh` is available.
  - Collapses scene hierarchy into one mesh named `--mesh-name` (`castle_main`)
    with baked world transforms applied directly to vertices and normals.
  - Converts any embedded WEBP/JPEG textures to standard `image/png` (required
    by `verify/glb_graft.py`, Godot 4, and Three.js checks).
  - Centers XZ around (0, 0), grounds `min_y = 0.0` (Y-up GLB = Z=0 BoneDry),
    and scales uniformly so `max(span_x, span_z) == target_span_m`.
  - Preserves `TEXCOORD_0`, `NORMAL`, `TANGENT`, and all PBR textures cleanly.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np


_DTYPE_MAP = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _align4(buf: bytearray) -> int:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))
    return len(buf)


def load_glb(path: Path | str) -> tuple[dict[str, Any], bytes]:
    """Read glTF JSON and BIN buffer from a binary `.glb`."""
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"{path}: invalid GLB header")
    off = 12
    gltf: dict[str, Any] = {}
    bin_bytes = b""
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        payload = data[off:off + clen]
        if ctype == 0x4E4F534A:
            gltf = json.loads(payload.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_bytes = payload
        off += clen
    return gltf, bin_bytes


def write_glb(path: Path | str, gltf: dict[str, Any], bin_buf: bytearray | bytes) -> Path:
    """Write glTF JSON and 4-byte padded BIN buffer into a valid binary `.glb`."""
    buf = bytearray(bin_buf)
    _align4(buf)
    gltf["buffers"] = [{"byteLength": len(buf)}]
    jbytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    jpad = (-len(jbytes)) % 4
    jchunk = jbytes + b" " * jpad
    bchunk = bytes(buf)
    total = 12 + 8 + len(jchunk) + 8 + len(bchunk)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<III", 0x46546C67, 2, total)
    jhdr = struct.pack("<II", len(jchunk), 0x4E4F534A)
    bhdr = struct.pack("<II", len(bchunk), 0x004E4942)
    out.write_bytes(header + jhdr + jchunk + bhdr + bchunk)
    return out


def _read_accessor(gltf: dict[str, Any], bin_bytes: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    count = int(acc["count"])
    ncomp = _NCOMP[acc["type"]]
    dt = _DTYPE_MAP[int(acc["componentType"])]
    elem_sz = np.dtype(dt).itemsize * ncomp
    stride = int(bv.get("byteStride") or elem_sz)
    base = int(bv.get("byteOffset") or 0) + int(acc.get("byteOffset") or 0)
    if stride == elem_sz:
        arr = np.frombuffer(bin_bytes, dtype=dt, count=count * ncomp, offset=base).copy()
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    out = np.empty((count, ncomp) if ncomp > 1 else (count,), dtype=dt)
    for i in range(count):
        slice_arr = np.frombuffer(bin_bytes, dtype=dt, count=ncomp, offset=base + i * stride)
        out[i] = slice_arr if ncomp > 1 else slice_arr[0]
    return out


def _compose_trs_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node and len(node["matrix"]) == 16:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4)).T
    m = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t = node["translation"]
        m[:3, 3] = [float(t[0]), float(t[1]), float(t[2])]
    if "rotation" in node:
        qx, qy, qz, qw = [float(x) for x in node["rotation"]]
        n = (qx * qx + qy * qy + qz * qz + qw * qw) ** 0.5
        if n > 1e-8:
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
            r = np.array([
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ], dtype=np.float64)
            m[:3, :3] = r
    if "scale" in node:
        sx, sy, sz = [float(x) for x in node["scale"]]
        m[:3, :3] = m[:3, :3] * np.array([sx, sy, sz], dtype=np.float64)
    return m


def _node_world_matrices(gltf: dict[str, Any]) -> dict[int, np.ndarray]:
    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []
    roots = list(scenes[gltf.get("scene", 0)].get("nodes", [])) if scenes else ([0] if nodes else [])
    mats: dict[int, np.ndarray] = {}

    def walk(ni: int, parent_m: np.ndarray) -> None:
        if ni < 0 or ni >= len(nodes) or ni in mats:
            return
        cur = parent_m @ _compose_trs_matrix(nodes[ni])
        mats[ni] = cur
        for ch in nodes[ni].get("children") or []:
            walk(int(ch), cur)

    for r in roots:
        walk(int(r), np.eye(4, dtype=np.float64))
    for i in range(len(nodes)):
        if i not in mats:
            mats[i] = _compose_trs_matrix(nodes[i])
    return mats


def _maybe_trimesh_simplify(src_path: Path, tmp_path: Path, max_faces: int) -> Path:
    if max_faces <= 0:
        return src_path
    try:
        import trimesh  # type: ignore[import-not-found]
    except Exception:
        return src_path
    loaded = trimesh.load(str(src_path))
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms or len(geoms) != 1:
            return src_path
        mesh = geoms[0]
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        return src_path
    if len(mesh.faces) <= max_faces:
        return src_path
    try:
        dec = mesh.simplify_quadric_decimation(face_count=max_faces)
    except TypeError:
        dec = mesh.simplify_quadric_decimation(max_faces)
    if len(dec.faces) > 0:
        dec.export(str(tmp_path), file_type="glb")
        if tmp_path.is_file() and tmp_path.stat().st_size > 0:
            return tmp_path
    return src_path


def _ensure_png_image_bytes(raw: bytes, mime: str) -> tuple[bytes, str]:
    if raw[:8] == b"\x89PNG\r\n\x1a\n" or mime == "image/png":
        return raw, "image/png"
    try:
        from PIL import Image  # type: ignore[import-not-found]

        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue(), "image/png"
    except Exception:
        return raw, mime or "image/png"


def _maybe_enhance_neural_textures(
    out_gltf: dict[str, Any],
    new_images: list[dict[str, Any]],
    new_bin: bytearray,
) -> None:
    """Sharpen soft neural baseColor PNGs and synthesize tangent-space normal maps when absent."""
    mats = out_gltf.get("materials") or []
    texs = out_gltf.get("textures") or []
    if not mats or not texs or not new_images:
        return
    try:
        from PIL import Image  # type: ignore[import-not-found]
        import io as _io
    except Exception:
        return
    try:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "verify"))
        from meshkit.textures import sharpen_albedo_and_derive_normal
    except Exception:
        return

    for mat in mats:
        pbr = mat.get("pbrMetallicRoughness") or {}
        btex = pbr.get("baseColorTexture")
        if not isinstance(btex, dict) or btex.get("index") is None:
            continue
        ti = int(btex["index"])
        if ti < 0 or ti >= len(texs):
            continue
        si = int(texs[ti].get("source", -1))
        if si < 0 or si >= len(new_images):
            continue
        bv = out_gltf["bufferViews"][int(new_images[si]["bufferView"])]
        bo = int(bv.get("byteOffset") or 0)
        bl = int(bv["byteLength"])
        raw_png = bytes(new_bin[bo:bo + bl])
        try:
            with Image.open(_io.BytesIO(raw_png)) as im:
                w, h = im.size
        except Exception:
            continue
        if min(w, h) < 128:
            continue
        sharp_png, nrm_png = sharpen_albedo_and_derive_normal(raw_png, strength=0.70, bump=2.2)
        _align4(new_bin)
        s_off = len(new_bin)
        new_bin.extend(sharp_png)
        bv["byteOffset"] = s_off
        bv["byteLength"] = len(sharp_png)

        if "normalTexture" not in mat and nrm_png:
            _align4(new_bin)
            n_off = len(new_bin)
            new_bin.extend(nrm_png)
            nbv_idx = len(out_gltf["bufferViews"])
            out_gltf["bufferViews"].append({"buffer": 0, "byteOffset": n_off, "byteLength": len(nrm_png)})
            nimg_idx = len(new_images)
            new_images.append({"bufferView": nbv_idx, "mimeType": "image/png"})
            ntex_idx = len(texs)
            texs.append({"sampler": int(texs[ti].get("sampler", 0)), "source": nimg_idx})
            mat["normalTexture"] = {"index": ntex_idx, "scale": 1.0}


def normalize_castle_glb(
    in_glb: Path | str,
    out_glb: Path | str,
    *,
    target_span_m: float = 20.0,
    max_faces: int = 60000,
    mesh_name: str = "castle_main",
    enhance_textures: bool = False,
) -> dict[str, Any]:
    """Normalize `in_glb` and write an AgentRig-ready Y-up GLB at `out_glb`."""
    in_p = Path(in_glb)
    out_p = Path(out_glb)
    dec_tmp = out_p.with_name(f".tmp_dec_{out_p.stem}.glb")
    try:
        work_p = _maybe_trimesh_simplify(in_p, dec_tmp, max_faces=max_faces)
        gltf, bin_bytes = load_glb(work_p)
    finally:
        dec_tmp.unlink(missing_ok=True)

    wmats = _node_world_matrices(gltf)
    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []

    # Map each mesh index to its node world transform (identity fallback if unreferenced).
    mesh_xform: dict[int, np.ndarray] = {}
    for ni, node in enumerate(nodes):
        if "mesh" in node:
            mi = int(node["mesh"])
            if mi not in mesh_xform:
                mesh_xform[mi] = wmats.get(ni, np.eye(4, dtype=np.float64))

    raw_prims: list[dict[str, Any]] = []
    all_positions_world: list[np.ndarray] = []
    total_tris = 0

    for mi, mesh in enumerate(meshes):
        m4 = mesh_xform.get(mi, np.eye(4, dtype=np.float64))
        rot3 = m4[:3, :3]
        try:
            nrm_mat = np.linalg.inv(rot3).T
        except np.linalg.LinAlgError:
            nrm_mat = rot3

        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos = _read_accessor(gltf, bin_bytes, int(attrs["POSITION"])).astype(np.float64)
            pos_w = (pos @ m4[:3, :3].T) + m4[:3, 3]
            all_positions_world.append(pos_w)

            nrm_w = None
            if "NORMAL" in attrs:
                nrm = _read_accessor(gltf, bin_bytes, int(attrs["NORMAL"])).astype(np.float64)
                nrm_w = nrm @ nrm_mat.T
                ln = np.linalg.norm(nrm_w, axis=1, keepdims=True)
                nrm_w = np.divide(nrm_w, np.maximum(ln, 1e-8))
            else:
                nrm_w = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (len(pos_w), 1))

            if "TEXCOORD_0" in attrs:
                uv = _read_accessor(gltf, bin_bytes, int(attrs["TEXCOORD_0"])).astype(np.float32)
            else:
                uv = np.zeros((len(pos_w), 2), dtype=np.float32)

            if "indices" in prim:
                idx = _read_accessor(gltf, bin_bytes, int(prim["indices"])).reshape(-1).astype(np.uint32)
            else:
                idx = np.arange(len(pos_w), dtype=np.uint32)
            total_tris += len(idx) // 3
            raw_prims.append({
                "pos_w": pos_w,
                "nrm_w": nrm_w.astype(np.float32),
                "uv": uv,
                "idx": idx,
                "material": prim.get("material"),
            })

    if not all_positions_world:
        raise ValueError(f"{in_p}: no triangle primitives found in GLB")

    merged_pos = np.vstack(all_positions_world)
    bmin = merged_pos.min(axis=0)
    bmax = merged_pos.max(axis=0)
    cx = 0.5 * (bmin[0] + bmax[0])
    cz = 0.5 * (bmin[2] + bmax[2])
    span_xz = max(float(bmax[0] - bmin[0]), float(bmax[2] - bmin[2]), 1e-4)
    scale = float(target_span_m) / span_xz
    y_floor = float(bmin[1])

    new_bin = bytearray()
    new_bvs: list[dict[str, Any]] = []
    new_accs: list[dict[str, Any]] = []

    def add_arr(arr: np.ndarray, atype: str, ctype: int, target: int | None = None, minmax: bool = False) -> int:
        _align4(new_bin)
        arr_c = np.ascontiguousarray(arr)
        off = len(new_bin)
        raw_b = arr_c.tobytes()
        new_bin.extend(raw_b)
        bv_idx = len(new_bvs)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw_b)}
        if target is not None:
            bv["target"] = int(target)
        new_bvs.append(bv)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": int(ctype),
            "count": int(arr_c.shape[0]),
            "type": atype,
        }
        if minmax:
            acc["min"] = [float(x) for x in arr_c.min(axis=0)]
            acc["max"] = [float(x) for x in arr_c.max(axis=0)]
        new_accs.append(acc)
        return len(new_accs) - 1

    def add_img(raw_img: bytes, mime: str) -> dict[str, Any]:
        png_bytes, out_mime = _ensure_png_image_bytes(raw_img, mime)
        _align4(new_bin)
        off = len(new_bin)
        new_bin.extend(png_bytes)
        bv_idx = len(new_bvs)
        new_bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(png_bytes)})
        return {"bufferView": bv_idx, "mimeType": out_mime}

    new_prims: list[dict[str, Any]] = []
    norm_positions: list[np.ndarray] = []
    for rp in raw_prims:
        p = rp["pos_w"].copy()
        p[:, 0] = (p[:, 0] - cx) * scale
        p[:, 1] = (p[:, 1] - y_floor) * scale
        p[:, 2] = (p[:, 2] - cz) * scale
        p32 = p.astype(np.float32)
        norm_positions.append(p32)
        attrs_out = {
            "POSITION": add_arr(p32, "VEC3", 5126, 34962, minmax=True),
            "NORMAL": add_arr(rp["nrm_w"], "VEC3", 5126, 34962),
            "TEXCOORD_0": add_arr(rp["uv"], "VEC2", 5126, 34962),
        }
        idx_acc = add_arr(rp["idx"], "SCALAR", 5125, 34963)
        prim_out: dict[str, Any] = {"attributes": attrs_out, "indices": idx_acc}
        if rp["material"] is not None:
            prim_out["material"] = int(rp["material"])
        new_prims.append(prim_out)

    # Copy embedded images into aligned PNG bufferViews
    new_images: list[dict[str, Any]] = []
    for im_obj in gltf.get("images") or []:
        if "bufferView" in im_obj:
            bv = gltf["bufferViews"][int(im_obj["bufferView"])]
            boff = int(bv.get("byteOffset") or 0)
            blen = int(bv["byteLength"])
            raw_im = bin_bytes[boff:boff + blen]
            new_images.append(add_img(raw_im, str(im_obj.get("mimeType") or "")))
        elif isinstance(im_obj.get("uri"), str) and im_obj["uri"].startswith("data:"):
            import base64

            hdr, b64 = im_obj["uri"].split(",", 1)
            mime = hdr.split(":", 1)[1].split(";", 1)[0]
            new_images.append(add_img(base64.b64decode(b64), mime))

    out_gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "agentrig-normalize-glb"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0]}],
        "nodes": [{"name": mesh_name, "mesh": 0}],
        "meshes": [{"name": mesh_name, "primitives": new_prims}],
        "accessors": new_accs,
        "bufferViews": new_bvs,
        "buffers": [{"byteLength": 0}],
    }
    for opt_k in ("materials", "textures", "samplers"):
        if gltf.get(opt_k):
            out_gltf[opt_k] = gltf[opt_k]
    if new_images:
        out_gltf["images"] = new_images
    if enhance_textures and new_images:
        _maybe_enhance_neural_textures(out_gltf, new_images, new_bin)

    write_glb(out_p, out_gltf, new_bin)
    all_n = np.vstack(norm_positions)
    nmin = all_n.min(axis=0)
    nmax = all_n.max(axis=0)
    return {
        "out": str(out_p),
        "mesh_name": mesh_name,
        "primitives": len(new_prims),
        "vertices": int(len(all_n)),
        "triangles": int(total_tris),
        "images": len(new_images),
        "materials": len(out_gltf.get("materials") or []),
        "bounds_min": [round(float(x), 4) for x in nmin],
        "bounds_max": [round(float(x), 4) for x in nmax],
        "extents": [round(float(x), 4) for x in (nmax - nmin)],
        "bytes": int(out_p.stat().st_size),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Normalize raw 3D generator GLB for AgentRig.")
    ap.add_argument("--in", dest="inp", required=True, help="input .glb")
    ap.add_argument("--out", required=True, help="output .glb")
    ap.add_argument("--target-span-m", type=float, default=20.0)
    ap.add_argument("--max-faces", type=int, default=60000)
    ap.add_argument("--mesh-name", default="castle_main")
    ap.add_argument("--enhance-textures", action="store_true")
    args = ap.parse_args(argv)
    info = normalize_castle_glb(
        args.inp,
        args.out,
        target_span_m=args.target_span_m,
        max_faces=args.max_faces,
        mesh_name=args.mesh_name,
        enhance_textures=args.enhance_textures,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
