#!/usr/bin/env python3
"""Structural validator for glTF 2.0 binary (.glb) exports.

This is AgentRig's always-on gate. It parses the container and the glTF JSON
directly and asserts the properties that make an animated skinned mesh usable
by a game engine. It has no dependency beyond numpy, so it runs locally and in
CI identically and can never be unavailable.

Deliberately *not* checked here: whether the animation looks right. That is the
vision judge's job. This file proves the data is well-formed; nothing more.

Exit 0 = pass, 1 = fail (failures printed one per line).
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

_COMPONENT = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_COMPONENT_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_NUM_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

WEIGHT_SUM_TOL = 2e-3          # bone weights per vertex must sum to 1
QUAT_UNIT_TOL = 2e-3           # unit quaternions
MATRIX_FINITE = True


class GlbError(Exception):
    pass


def parse_glb(path: Path) -> tuple[dict, bytes]:
    """Return (gltf_json, bin_chunk_bytes) after validating the container."""
    raw = path.read_bytes()
    problems: list[str] = []

    if len(raw) < 12:
        raise GlbError(f"{path.name}: file too short for a GLB header ({len(raw)} bytes)")
    magic, version, total = struct.unpack_from("<III", raw, 0)
    if magic != GLB_MAGIC:
        raise GlbError(f"{path.name}: bad magic 0x{magic:08X}, expected glTF")
    if version != 2:
        raise GlbError(f"{path.name}: unsupported glTF container version {version}")
    if total != len(raw):
        problems.append(f"{path.name}: header length {total} != actual file size {len(raw)}")

    offset = 12
    gltf = None
    bin_bytes = b""
    seen_bin = False
    while offset < len(raw):
        if offset + 8 > len(raw):
            problems.append(f"{path.name}: truncated chunk header at {offset}")
            break
        clen, ctype = struct.unpack_from("<II", raw, offset)
        offset += 8
        if offset + clen > len(raw):
            problems.append(f"{path.name}: chunk of {clen} bytes overruns file at {offset}")
            break
        chunk = raw[offset:offset + clen]
        offset += clen
        if clen % 4 != 0:
            problems.append(f"{path.name}: chunk length {clen} is not 4-byte aligned")
        if ctype == CHUNK_JSON:
            try:
                gltf = json.loads(chunk.decode("utf-8"))
            except Exception as e:  # noqa: BLE001 - report and stop
                raise GlbError(f"{path.name}: JSON chunk is not valid UTF-8 JSON: {e}") from e
        elif ctype == CHUNK_BIN:
            if seen_bin:
                problems.append(f"{path.name}: more than one BIN chunk")
            seen_bin = True
            bin_bytes = chunk
        else:
            problems.append(f"{path.name}: unknown chunk type 0x{ctype:08X}")
        offset += (4 - (clen % 4)) % 4

    if gltf is None:
        raise GlbError(f"{path.name}: no JSON chunk found")
    if problems:
        raise GlbError("; ".join(problems))
    return gltf, bin_bytes


def _accessor_slice(gltf: dict, bin_bytes: bytes, index: int):
    """Read accessor `index` into a numpy array, or raise GlbError."""
    acc = gltf["accessors"][index]
    ctype = acc.get("componentType")
    if ctype not in _COMPONENT:
        raise GlbError(f"accessor {index}: unsupported componentType {ctype}")
    atype = acc.get("type")
    if atype not in _NUM_COMPONENTS:
        raise GlbError(f"accessor {index}: unsupported type {atype}")
    ncomp = _NUM_COMPONENTS[atype]
    count = acc.get("count", 0)
    if count <= 0:
        raise GlbError(f"accessor {index}: non-positive count {count}")

    dtype = _COMPONENT[ctype]
    bv = gltf["bufferViews"][acc["bufferView"]] if "bufferView" in acc else None
    if bv is None:
        # Accessor with no bufferView must be all zeros per spec.
        return np.zeros((count, ncomp), dtype=dtype), True
    if bv.get("buffer", 0) != 0:
        raise GlbError(f"accessor {index}: references non-zero buffer index {bv['buffer']}")
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride") or (_COMPONENT_SIZE[ctype] * ncomp)
    need = start + stride * (count - 1) + _COMPONENT_SIZE[ctype] * ncomp
    if need > len(bin_bytes):
        raise GlbError(
            f"accessor {index}: needs {need} bytes of BIN but only {len(bin_bytes)} present"
        )
    out = np.empty((count, ncomp), dtype=dtype)
    for i in range(count):
        base = start + i * stride
        out[i] = np.frombuffer(
            bin_bytes, dtype=dtype, count=ncomp, offset=base
        )
    normalized = bool(acc.get("normalized", False))
    return out, normalized


def _check_indices(problems: list[str], gltf: dict, name: str, idx: int, n: int) -> None:
    if not isinstance(idx, int) or idx < 0 or idx >= n:
        problems.append(f"{name}: index {idx!r} out of range [0, {n})")


def validate(path: Path) -> tuple[list[str], dict]:
    """Return (problems, summary). problems empty means the file is sound."""
    problems: list[str] = []
    gltf, bin_bytes = parse_glb(path)
    name = path.name
    summary: dict = {}

    asset = gltf.get("asset", {})
    if str(asset.get("version", "")) != "2.0":
        problems.append(f"{name}: asset.version is not 2.0 (got {asset.get('version')!r})")

    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    anims = gltf.get("animations", [])
    skins = gltf.get("skins", [])
    summary.update(
        accessors=len(accessors), meshes=len(meshes), nodes=len(nodes),
        animations=len(anims), skins=len(skins), bin_bytes=len(bin_bytes),
    )

    # --- structural index resolution -------------------------------------
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            _check_indices(problems, gltf, f"{name} node[{i}].children", child, len(nodes))
        if "mesh" in node:
            _check_indices(problems, gltf, f"{name} node[{i}].mesh", node["mesh"], len(meshes))
        if "skin" in node:
            _check_indices(problems, gltf, f"{name} node[{i}].skin", node["skin"], len(skins))
    for s in scenes:
        for root in s.get("nodes", []):
            _check_indices(problems, gltf, f"{name} scene.nodes", root, len(nodes))

    # --- skin joint indices ---------------------------------------------
    for i, skin in enumerate(skins):
        for j in skin.get("joints", []):
            _check_indices(problems, gltf, f"{name} skin[{i}].joints", j, len(nodes))
        if "inverseBindMatrices" in skin:
            _check_indices(
                problems, gltf, f"{name} skin[{i}].inverseBindMatrices",
                skin["inverseBindMatrices"], len(accessors),
            )

    if not meshes:
        problems.append(f"{name}: no meshes in file")

    # Two legitimate rig representations exist in glTF and this engine emits
    # both: a skinned mesh (JOINTS_0/WEIGHTS_0 + skins), and a rigid node
    # hierarchy where each bone carries its own mesh and animation drives node
    # transforms. Both are valid; only which one a recipe needs differs, and
    # that is expressed by the manifest, not assumed here.
    rig_mode = "skinned" if skins else ("rigid" if anims else "static")
    summary["rig_mode"] = rig_mode
    if rig_mode == "static":
        problems.append(f"{name}: no skins and no animations — not a rig")

    # --- per-accessor numeric content -----------------------------------
    cache: dict[int, tuple[np.ndarray, bool]] = {}

    def read(idx: int):
        if idx not in cache:
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= len(accessors):
                raise GlbError(f"{name}: accessor index {idx!r} out of range [0, {len(accessors)})")
            cache[idx] = _accessor_slice(gltf, bin_bytes, idx)
        return cache[idx]

    for i, acc in enumerate(accessors):
        try:
            arr, _ = read(i)
        except GlbError as e:
            problems.append(str(e))
            continue
        if not np.all(np.isfinite(arr.astype(np.float64))):
            problems.append(f"{name}: accessor {i} ({acc.get('type')}) contains non-finite values")

    # --- mesh primitive attributes --------------------------------------
    for mi, mesh in enumerate(meshes):
        for pi, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                problems.append(f"{name}: mesh[{mi}].primitive[{pi}] has no POSITION")
                continue
            try:
                pos, _ = read(attrs["POSITION"])
            except GlbError as e:
                problems.append(str(e))
                continue
            n = pos.shape[0]
            if n == 0:
                problems.append(f"{name}: mesh[{mi}].primitive[{pi}] has 0 vertices")
            summary.setdefault("prim_vertex_counts", []).append(n)

            if "NORMAL" in attrs:
                try:
                    nrm, _ = read(attrs["NORMAL"])
                    if nrm.shape[0] != n:
                        problems.append(
                            f"{name}: mesh[{mi}].primitive[{pi}] NORMAL count {nrm.shape[0]} != POSITION {n}"
                        )
                    lengths = np.linalg.norm(nrm.astype(np.float64), axis=1)
                    if n and (np.min(lengths) < 0.5 or np.max(lengths) > 2.0):
                        problems.append(
                            f"{name}: mesh[{mi}].primitive[{pi}] NORMAL magnitudes "
                            f"{np.min(lengths):.3f}..{np.max(lengths):.3f} not unit-ish"
                        )
                except GlbError as e:
                    problems.append(str(e))

            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                try:
                    joints, _ = read(attrs["JOINTS_0"])
                    weights, _ = read(attrs["WEIGHTS_0"])
                    if joints.shape[0] != n or weights.shape[0] != n:
                        problems.append(
                            f"{name}: mesh[{mi}].primitive[{pi}] JOINTS_0/WEIGHTS_0 vertex count mismatch"
                        )
                    else:
                        sums = weights.astype(np.float64).sum(axis=1)
                        bad = np.where(np.abs(sums - 1.0) > WEIGHT_SUM_TOL)[0]
                        if bad.size:
                            problems.append(
                                f"{name}: mesh[{mi}].primitive[{pi}] {bad.size} vertices have "
                                f"bone weights not summing to 1 (worst {float(np.max(np.abs(sums[bad] - 1.0))):.4f})"
                            )
                        summary["skinned_vertices"] = n
                except GlbError as e:
                    problems.append(str(e))
            elif mi == 0 and skins:
                # Only a defect for a skinned rig. In rigid mode each bone
                # legitimately carries its own unskinned mesh.
                problems.append(
                    f"{name}: mesh[{mi}].primitive[{pi}] is unskinned (no JOINTS_0/WEIGHTS_0)"
                )

            if "indices" in prim:
                try:
                    idxs, _ = read(prim["indices"])
                    flat = idxs.reshape(-1).astype(np.int64)
                    if flat.size == 0:
                        problems.append(f"{name}: mesh[{mi}].primitive[{pi}] empty index buffer")
                    elif flat.max() >= n:
                        problems.append(
                            f"{name}: mesh[{mi}].primitive[{pi}] index {int(flat.max())} >= vertex count {n}"
                        )
                except GlbError as e:
                    problems.append(str(e))

    # --- animations ------------------------------------------------------
    for ai, anim in enumerate(anims):
        channels = anim.get("channels", [])
        if not channels:
            problems.append(f"{name}: animation[{ai}] has no channels")
        for ci, ch in enumerate(channels):
            if "sampler" not in ch or "target" not in ch:
                problems.append(f"{name}: animation[{ai}].channel[{ci}] missing sampler/target")
                continue
            si = ch["sampler"]
            if si >= len(anim.get("samplers", [])):
                problems.append(f"{name}: animation[{ai}].channel[{ci}] sampler {si} out of range")
                continue
            sampler = anim["samplers"][si]
            try:
                times, _ = read(sampler["input"])
                if times.ndim == 2:
                    t = times.reshape(-1)
                else:
                    t = times
                t = t.astype(np.float64)
                if t.size > 1 and not np.all(np.diff(t) > 0):
                    problems.append(
                        f"{name}: animation[{ai}] channel[{ci}] keyframe times not strictly increasing"
                    )
                if not np.all(np.isfinite(t)):
                    problems.append(f"{name}: animation[{ai}] channel[{ci}] non-finite keyframe times")
                outv, _ = read(sampler["output"])
                if not np.all(np.isfinite(outv.astype(np.float64))):
                    problems.append(
                        f"{name}: animation[{ai}] channel[{ci}] non-finite output values"
                    )
                if outv.shape[1] == 4:  # rotation track
                    q = outv.astype(np.float64)
                    norms = np.linalg.norm(q, axis=1)
                    if norms.size and (
                        np.nanmin(norms) < 1.0 - QUAT_UNIT_TOL or np.nanmax(norms) > 1.0 + QUAT_UNIT_TOL
                    ):
                        problems.append(
                            f"{name}: animation[{ai}] channel[{ci}] quaternions not unit-length "
                            f"(|q| range {float(np.nanmin(norms)):.4f}..{float(np.nanmax(norms)):.4f})"
                        )
                summary.setdefault("anim_channel_count", 0)
                summary["anim_channel_count"] += 1
            except GlbError as e:
                problems.append(str(e))

    return problems, summary


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: glb_validate.py <file.glb> [...]", file=sys.stderr)
        return 2
    all_problems: list[str] = []
    for a in argv[1:]:
        p = Path(a)
        if not p.exists():
            print(f"FAIL {a}: missing file")
            all_problems.append(f"{a}: missing")
            continue
        try:
            problems, summary = validate(p)
        except GlbError as e:
            print(f"FAIL {a}: {e}")
            all_problems.append(str(e))
            continue
        if problems:
            for line in problems:
                print(f"FAIL {line}")
            all_problems.extend(problems)
        else:
            print(
                f"PASS {p.name}: {summary.get('meshes', 0)} meshes, "
                f"{summary.get('nodes', 0)} nodes, {summary.get('skins', 0)} skins, "
                f"{summary.get('anim_channel_count', 0)} animated channels, "
                f"bin {summary.get('bin_bytes', 0)} B"
            )
    return 1 if all_problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))