"""Graft UV coordinates (`TEXCOORD_0`), tangents (`TANGENT`), and embedded PBR textures
from an authored/sculpted source GLB onto BoneDry-exported `.glb` files.

BoneDry's `load("mesh.glb") | skeleton(...) | bind_skin(...)` preserves exact per-mesh
vertex count, vertex order, and mesh names (`gvb.rs` clones `TriMesh` untouched), while
stripping UVs and texture maps. This module restores them across `.glb`, `.godot.glb`,
`.unity.glb`, and `.ue.glb` cleanly in pure Python + NumPy without editing `crates/`.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import glb_validate  # noqa: E402
from meshkit.glb_io import compute_tangents, load_glb  # noqa: E402

CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


def _read_png_bytes(gltf: dict, bin_bytes: bytes, img_idx: int) -> bytes | None:
    imgs = gltf.get("images") or []
    if not isinstance(img_idx, int) or img_idx < 0 or img_idx >= len(imgs):
        return None
    img = imgs[img_idx]
    bv_idx = img.get("bufferView")
    if not isinstance(bv_idx, int):
        return None
    bvs = gltf.get("bufferViews") or []
    if bv_idx < 0 or bv_idx >= len(bvs):
        return None
    bv = bvs[bv_idx]
    off = int(bv.get("byteOffset", 0))
    ln = int(bv.get("byteLength", 0))
    if off < 0 or off + ln > len(bin_bytes):
        return None
    return bin_bytes[off:off + ln]


def _extract_source_parts(source_glb: Path) -> tuple[dict, bytes, dict[str, list[dict]]]:
    gltf, bin_bytes, _ = load_glb(source_glb)
    by_name: dict[str, list[dict]] = {}
    materials = gltf.get("materials") or []
    for mesh in gltf.get("meshes") or []:
        mname = str(mesh.get("name") or "")
        if not mname:
            continue
        entries = []
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs or "TEXCOORD_0" not in attrs:
                continue
            pos, _ = glb_validate._accessor_slice(gltf, bin_bytes, attrs["POSITION"])
            uv, _ = glb_validate._accessor_slice(gltf, bin_bytes, attrs["TEXCOORD_0"])
            uv_f32 = uv.astype(np.float32)
            mi = prim.get("material")
            mat_def = dict(materials[mi]) if isinstance(mi, int) and 0 <= mi < len(materials) else {}
            entries.append({
                "pos_count": int(pos.shape[0]),
                "uv": uv_f32,
                "material": mat_def,
            })
        if entries:
            by_name[mname] = entries
    return gltf, bin_bytes, by_name


def _write_glb_chunks(path: Path, doc: dict, bin_buf: bytearray,
                      trailing: list[tuple[int, bytes]]) -> None:
    while len(bin_buf) % 4 != 0:
        bin_buf.extend(b"\x00")
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (-len(json_bytes)) % 4
    json_bytes += b" " * pad
    chunks = [(CHUNK_JSON, json_bytes), (CHUNK_BIN, bytes(bin_buf))] + trailing
    total = 12 + sum(8 + len(pl) for _, pl in chunks)
    out = bytearray(struct.pack("<III", 0x46546C67, 2, total))
    for ctype, pl in chunks:
        out.extend(struct.pack("<II", len(pl), ctype))
        out.extend(pl)
    path.write_bytes(bytes(out))


def _triplanar_uvs(pos: np.ndarray, nrm: np.ndarray | None = None, scale: float = 2.0) -> np.ndarray:
    """Generate clean triplanar `TEXCOORD_0` UVs for engine-synthesized meshes lacking UVs."""
    if len(pos) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if nrm is not None and len(nrm) == len(pos):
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
    return np.stack([pos[:, 0] * scale, pos[:, 1] * scale], axis=1).astype(np.float32)


def graft_glb(source_glb: Path, target_glb: Path) -> dict:
    """Copy matching `TEXCOORD_0`, compute native-space `TANGENT`, and embed source PBR textures."""
    src_doc, src_bin, src_parts = _extract_source_parts(source_glb)
    if not src_parts:
        return {"file": target_glb.name, "grafted_meshes": 0, "textures": 0}

    tgt_doc, tgt_bin, trailing = load_glb(target_glb)
    bin_buf = bytearray(tgt_bin)
    bvs = tgt_doc.setdefault("bufferViews", [])
    accs = tgt_doc.setdefault("accessors", [])
    mats = tgt_doc.setdefault("materials", [])
    textures = tgt_doc.setdefault("textures", [])
    images = tgt_doc.setdefault("images", [])
    samplers = tgt_doc.setdefault("samplers", [])

    def align4() -> None:
        while len(bin_buf) % 4 != 0:
            bin_buf.extend(b"\x00")

    def push_bytes(raw: bytes, target: int | None = None) -> int:
        align4()
        off = len(bin_buf)
        bin_buf.extend(raw)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(bvs)
        bvs.append(bv)
        return idx

    def push_f32_vec(arr: np.ndarray, acc_type: str) -> int:
        raw = np.ascontiguousarray(arr.astype(np.float32)).tobytes()
        bv_idx = push_bytes(raw, target=34962)
        acc_idx = len(accs)
        accs.append({
            "bufferView": bv_idx,
            "componentType": 5126,
            "count": int(arr.shape[0]),
            "type": acc_type,
        })
        return acc_idx

    src_tex_map: dict[int, int] = {}
    src_samp_map: dict[int, int] = {}
    src_textures = src_doc.get("textures") or []
    src_samplers = src_doc.get("samplers") or []

    def copy_texture(src_tex_idx: int) -> int | None:
        if src_tex_idx in src_tex_map:
            return src_tex_map[src_tex_idx]
        if not (0 <= src_tex_idx < len(src_textures)):
            return None
        stex = src_textures[src_tex_idx]
        simg = stex.get("source")
        png = _read_png_bytes(src_doc, src_bin, simg)
        if not png:
            return None
        bv_idx = push_bytes(png)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        ssamp_i = stex.get("sampler", 0)
        if ssamp_i not in src_samp_map:
            samp_obj = (
                dict(src_samplers[ssamp_i])
                if isinstance(ssamp_i, int) and 0 <= ssamp_i < len(src_samplers)
                else {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
            )
            src_samp_map[ssamp_i] = len(samplers)
            samplers.append(samp_obj)
        tex_idx = len(textures)
        textures.append({"sampler": src_samp_map[ssamp_i], "source": img_idx})
        src_tex_map[src_tex_idx] = tex_idx
        return tex_idx

    grafted = 0
    for mesh in tgt_doc.get("meshes") or []:
        mname = str(mesh.get("name") or "")
        src_entries = src_parts.get(mname)
        for pi, prim in enumerate(mesh.get("primitives") or []):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            tgt_pos, _ = glb_validate._accessor_slice(tgt_doc, tgt_bin, attrs["POSITION"])
            src = None
            if src_entries:
                cand = src_entries[min(pi, len(src_entries) - 1)]
                if int(tgt_pos.shape[0]) == cand["pos_count"]:
                    src = cand
            if src is None and "TEXCOORD_0" in attrs:
                continue
            tgt_nrm = (
                glb_validate._accessor_slice(tgt_doc, tgt_bin, attrs["NORMAL"])[0]
                if "NORMAL" in attrs else None
            )
            uv = src["uv"] if src is not None else _triplanar_uvs(tgt_pos, tgt_nrm)
            attrs["TEXCOORD_0"] = push_f32_vec(uv, "VEC2")

            if tgt_nrm is not None:
                if "indices" in prim:
                    idx_flat, _ = glb_validate._accessor_slice(tgt_doc, tgt_bin, prim["indices"])
                    tris = idx_flat.reshape(-1, 3).astype(np.uint32)
                else:
                    tris = np.arange(tgt_pos.shape[0], dtype=np.uint32).reshape(-1, 3)
                tan = compute_tangents(tgt_pos, tgt_nrm, uv, tris)
                attrs["TANGENT"] = push_f32_vec(tan, "VEC4")

            src_mat = src["material"] if src is not None else None
            if src_mat:
                mi = prim.get("material")
                if not isinstance(mi, int) or mi < 0 or mi >= len(mats):
                    mi = len(mats)
                    mats.append({})
                    prim["material"] = mi
                tmat = mats[mi]
                if src_mat.get("name"):
                    tmat["name"] = src_mat["name"]
                spbr = src_mat.get("pbrMetallicRoughness") or {}
                tpbr = tmat.setdefault("pbrMetallicRoughness", {})
                for fk in ("baseColorFactor", "metallicFactor", "roughnessFactor"):
                    if fk in spbr:
                        tpbr[fk] = spbr[fk]
                if "baseColorTexture" in spbr and isinstance(spbr["baseColorTexture"], dict):
                    nt = copy_texture(spbr["baseColorTexture"].get("index"))
                    if nt is not None:
                        tpbr["baseColorTexture"] = {"index": nt}
                if "metallicRoughnessTexture" in spbr and isinstance(spbr["metallicRoughnessTexture"], dict):
                    nt = copy_texture(spbr["metallicRoughnessTexture"].get("index"))
                    if nt is not None:
                        tpbr["metallicRoughnessTexture"] = {"index": nt}
                if "normalTexture" in src_mat and isinstance(src_mat["normalTexture"], dict):
                    nt = copy_texture(src_mat["normalTexture"].get("index"))
                    if nt is not None:
                        tmat["normalTexture"] = {"index": nt}
                if "occlusionTexture" in src_mat and isinstance(src_mat["occlusionTexture"], dict):
                    ot = copy_texture(src_mat["occlusionTexture"].get("index"))
                    if ot is not None:
                        strength = src_mat["occlusionTexture"].get("strength")
                        tmat["occlusionTexture"] = {"index": ot, **({"strength": strength} if strength is not None else {})}
                if "emissiveTexture" in src_mat and isinstance(src_mat["emissiveTexture"], dict):
                    nt = copy_texture(src_mat["emissiveTexture"].get("index"))
                    if nt is not None:
                        tmat["emissiveTexture"] = {"index": nt}
                if "emissiveFactor" in src_mat:
                    tmat["emissiveFactor"] = src_mat["emissiveFactor"]
                if src_mat.get("doubleSided"):
                    tmat["doubleSided"] = True
            grafted += 1

    if grafted:
        tgt_doc["buffers"] = [{"byteLength": len(bin_buf)}]
        _write_glb_chunks(target_glb, tgt_doc, bin_buf, trailing)
    return {
        "file": target_glb.name,
        "grafted_meshes": grafted,
        "textures": len(src_tex_map),
        "images": len(images),
    }


def graft_exports(source_glb: Path, outs: list[Path]) -> list[dict]:
    """Apply `graft_glb()` to every `.glb` in `outs`, non-fatally."""
    summaries = []
    if not source_glb.exists():
        return summaries
    for o in outs:
        if o.suffix.lower() != ".glb" or not o.exists():
            continue
        try:
            summaries.append(graft_glb(source_glb, o))
        except Exception as e:  # noqa: BLE001 — structural gate runs immediately after
            summaries.append({"file": o.name, "error": f"{type(e).__name__}: {e}"[:200]})
    return summaries

def ensure_uvs_glb(target_glb: Path) -> dict:
    """Synthesize triplanar `TEXCOORD_0` + `TANGENT` on any mesh primitives lacking UVs."""
    tgt_doc, tgt_bin, trailing = load_glb(target_glb)
    bin_buf = bytearray(tgt_bin)
    bvs = tgt_doc.setdefault("bufferViews", [])
    accs = tgt_doc.setdefault("accessors", [])

    def push_f32_vec(arr: np.ndarray, acc_type: str) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.extend(b"\x00")
        raw = np.ascontiguousarray(arr.astype(np.float32)).tobytes()
        off = len(bin_buf)
        bin_buf.extend(raw)
        bv_idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": 34962})
        acc_idx = len(accs)
        accs.append({"bufferView": bv_idx, "componentType": 5126, "count": int(arr.shape[0]), "type": acc_type})
        return acc_idx

    added = 0
    for mesh in tgt_doc.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs or "TEXCOORD_0" in attrs:
                continue
            tgt_pos, _ = glb_validate._accessor_slice(tgt_doc, tgt_bin, attrs["POSITION"])
            tgt_nrm = (
                glb_validate._accessor_slice(tgt_doc, tgt_bin, attrs["NORMAL"])[0]
                if "NORMAL" in attrs else None
            )
            uv = _triplanar_uvs(tgt_pos, tgt_nrm)
            attrs["TEXCOORD_0"] = push_f32_vec(uv, "VEC2")
            if tgt_nrm is not None:
                if "indices" in prim:
                    idx_flat, _ = glb_validate._accessor_slice(tgt_doc, tgt_bin, prim["indices"])
                    tris = idx_flat.reshape(-1, 3).astype(np.uint32)
                else:
                    tris = np.arange(tgt_pos.shape[0], dtype=np.uint32).reshape(-1, 3)
                tan = compute_tangents(tgt_pos, tgt_nrm, uv, tris)
                attrs["TANGENT"] = push_f32_vec(tan, "VEC4")
            added += 1
    if added:
        tgt_doc["buffers"] = [{"byteLength": len(bin_buf)}]
        _write_glb_chunks(target_glb, tgt_doc, bin_buf, trailing)
    return {"file": target_glb.name, "synthesized_uv_meshes": added}


def ensure_uvs_exports(outs: list[Path]) -> list[dict]:
    """Ensure every exported `.glb` carries `TEXCOORD_0` + `TANGENT`, non-fatally."""
    summaries = []
    for o in outs:
        if o.suffix.lower() != ".glb" or not o.exists():
            continue
        try:
            summaries.append(ensure_uvs_glb(o))
        except Exception as e:  # noqa: BLE001
            summaries.append({"file": o.name, "error": f"{type(e).__name__}: {e}"[:200]})
    return summaries
