"""Fast NumPy binary glTF 2.0 (.glb) serializer & coordinate converter for `verify/meshkit`."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .geom import AssemblyBuilder, MeshPart
from .textures import PbrMaterial


def _zup_to_yup(vec: np.ndarray) -> np.ndarray:
    """Convert BoneDry RH Z-up `(x, y, z)` -> glTF RH Y-up `(x, z, -y)`."""
    if len(vec) == 0:
        return vec.astype(np.float32)
    out = np.empty_like(vec, dtype=np.float32)
    out[:, 0] = vec[:, 0]
    out[:, 1] = vec[:, 2]
    out[:, 2] = -vec[:, 1]
    return out


def compute_tangents(
    pos_yup: np.ndarray,
    nrm_yup: np.ndarray,
    uvs: np.ndarray,
    tris: np.ndarray,
) -> np.ndarray:
    """Compute MikkTSpace-compatible per-vertex glTF `VEC4` `(tx, ty, tz, sign)` tangents."""
    vcount = len(pos_yup)
    tan1 = np.zeros((vcount, 3), dtype=np.float64)
    tan2 = np.zeros((vcount, 3), dtype=np.float64)
    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    p0, p1, p2 = pos_yup[i0], pos_yup[i1], pos_yup[i2]
    w0, w1, w2 = uvs[i0], uvs[i1], uvs[i2]

    e1 = p1 - p0
    e2 = p2 - p0
    du1 = (w1[:, 0] - w0[:, 0]).astype(np.float64)
    dv1 = (w1[:, 1] - w0[:, 1]).astype(np.float64)
    du2 = (w2[:, 0] - w0[:, 0]).astype(np.float64)
    dv2 = (w2[:, 1] - w0[:, 1]).astype(np.float64)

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

    n = nrm_yup.astype(np.float64)
    t_ortho = tan1 - n * np.sum(n * tan1, axis=1, keepdims=True)
    tlens = np.linalg.norm(t_ortho, axis=1, keepdims=True)
    bad = tlens[:, 0] < 1e-8
    t_ortho = np.divide(t_ortho, np.maximum(tlens, 1e-8))
    if np.any(bad):
        # Construct deterministic fallback orthogonal tangent for degenerate UVs.
        ref = np.where(np.abs(n[:, 0:1]) < 0.85, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        fb = np.cross(n[bad], ref[bad])
        fbl = np.linalg.norm(fb, axis=1, keepdims=True)
        t_ortho[bad] = np.divide(fb, np.maximum(fbl, 1e-8))

    w = np.where(np.sum(np.cross(n, t_ortho) * tan2, axis=1) < 0.0, -1.0, 1.0)
    out = np.empty((vcount, 4), dtype=np.float32)
    out[:, :3] = t_ortho.astype(np.float32)
    out[:, 3] = w.astype(np.float32)
    return out


class _GlbBin:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.buffer_views: list[dict] = []
        self.accessors: list[dict] = []

    def _align4(self) -> None:
        rem = len(self.buf) % 4
        if rem:
            self.buf.extend(b"\x00" * (4 - rem))

    def add_bytes(self, data: bytes) -> int:
        self._align4()
        off = len(self.buf)
        self.buf.extend(data)
        bv = len(self.buffer_views)
        self.buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data)})
        return bv

    def add_array(self, arr: np.ndarray, *, acc_type: str, comp_type: int,
                  target: int | None = None, minmax: bool = False) -> int:
        self._align4()
        raw = np.ascontiguousarray(arr).tobytes()
        off = len(self.buf)
        self.buf.extend(raw)
        bv = len(self.buffer_views)
        bv_obj: dict = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv_obj["target"] = target
        self.buffer_views.append(bv_obj)
        acc = len(self.accessors)
        acc_obj: dict = {
            "bufferView": bv,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if minmax and len(arr) > 0:
            acc_obj["min"] = [float(x) for x in arr.min(axis=0)]
            acc_obj["max"] = [float(x) for x in arr.max(axis=0)]
        self.accessors.append(acc_obj)
        return acc


def write_glb(builder_or_parts: AssemblyBuilder | list[MeshPart], path: Path | str,
              *, name: str = "assembly", include_tangents: bool = True) -> Path:
    """Serialize an `AssemblyBuilder` or list of `MeshPart`s into a binary `.glb`."""
    if isinstance(builder_or_parts, AssemblyBuilder):
        parts = builder_or_parts.parts
        root_name = builder_or_parts.name
    else:
        parts = list(builder_or_parts)
        root_name = name

    bin_b = _GlbBin()
    images: list[dict] = []
    textures: list[dict] = []
    samplers: list[dict] = [{
        "magFilter": 9729,  # LINEAR
        "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
        "wrapS": 10497,     # REPEAT
        "wrapT": 10497,
    }]

    mat_cache: dict[int, int] = {}
    materials: list[dict] = []

    def add_png(png_bytes: bytes) -> int:
        bv = bin_b.add_bytes(png_bytes)
        img_idx = len(images)
        images.append({"bufferView": bv, "mimeType": "image/png"})
        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})
        return tex_idx

    def intern_material(m: PbrMaterial) -> int:
        key = id(m)
        if key in mat_cache:
            return mat_cache[key]
        pbr: dict = {
            "baseColorFactor": [float(c) for c in m.base_color],
            "metallicFactor": float(m.metallic),
            "roughnessFactor": float(m.roughness),
        }
        if m.albedo_png:
            pbr["baseColorTexture"] = {"index": add_png(m.albedo_png)}
        if m.mr_png:
            pbr["metallicRoughnessTexture"] = {"index": add_png(m.mr_png)}
        mat_obj: dict = {"name": m.name, "pbrMetallicRoughness": pbr}
        if m.normal_png:
            mat_obj["normalTexture"] = {"index": add_png(m.normal_png)}
        if m.double_sided:
            mat_obj["doubleSided"] = True
        if any(abs(c) > 1e-6 for c in m.emissive):
            mat_obj["emissiveFactor"] = [float(c) for c in m.emissive]
        idx = len(materials)
        materials.append(mat_obj)
        mat_cache[key] = idx
        return idx

    nodes: list[dict] = [{"name": root_name, "children": []}]
    meshes: list[dict] = []

    for part in parts:
        pos_y = _zup_to_yup(part.positions)
        nrm_y = _zup_to_yup(part.normals)
        uv = part.uvs.astype(np.float32)
        flat_idx = part.indices.reshape(-1).astype(np.uint32)

        pos_acc = bin_b.add_array(pos_y, acc_type="VEC3", comp_type=5126, target=34962, minmax=True)
        nrm_acc = bin_b.add_array(nrm_y, acc_type="VEC3", comp_type=5126, target=34962)
        uv_acc = bin_b.add_array(uv, acc_type="VEC2", comp_type=5126, target=34962)
        attrs: dict = {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc}
        if include_tangents:
            tan_y = compute_tangents(pos_y, nrm_y, uv, part.indices)
            attrs["TANGENT"] = bin_b.add_array(tan_y, acc_type="VEC4", comp_type=5126, target=34962)
        idx_acc = bin_b.add_array(flat_idx, acc_type="SCALAR", comp_type=5125, target=34963)
        mat_idx = intern_material(part.material)

        m_idx = len(meshes)
        meshes.append({
            "name": part.name,
            "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx}],
        })
        node_idx = len(nodes)
        node: dict = {"name": part.name, "mesh": m_idx}
        if part.translation != (0.0, 0.0, 0.0):
            tx, ty, tz = part.translation
            node["translation"] = [float(tx), float(tz), float(-ty)]
        nodes.append(node)
        nodes[0]["children"].append(node_idx)

    bin_b._align4()
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "agentrig-meshkit"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": [0]}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": bin_b.accessors,
        "bufferViews": bin_b.buffer_views,
        "buffers": [{"byteLength": len(bin_b.buf)}],
    }
    if textures:
        gltf["samplers"] = samplers
        gltf["images"] = images
        gltf["textures"] = textures

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad = (-len(json_bytes)) % 4
    json_chunk = json_bytes + b" " * pad
    bin_chunk = bytes(bin_b.buf)
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    j_hdr = struct.pack("<II", len(json_chunk), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_chunk), 0x004E4942)
    out.write_bytes(header + j_hdr + json_chunk + b_hdr + bin_chunk)
    return out


def load_glb(path: Path | str) -> tuple[dict, bytes, list[tuple[int, bytes]]]:
    """Read `(gltf_json, bin_bytes, trailing_chunks)` from a `.glb` file."""
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"{path}: invalid GLB header")
    off = 12
    gltf: dict = {}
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
