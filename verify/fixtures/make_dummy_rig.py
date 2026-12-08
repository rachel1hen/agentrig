#!/usr/bin/env python3
"""Build a minimal but valid animated skinned GLB, for testing the validator.

The validator has to be proven in both directions. Its failure path is easy to
demonstrate (any CAD export is unskinned), but a checker that never passes a
correct file is just as broken as one that passes a wrong one. This fixture
gives the test suite a known-good rig.

The output is deliberately ugly: one 8-vertex quad strip, two bones, one
rotation track. It exists to exercise the container, not to look good.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np


def build() -> bytes:
    # 8 vertices across a vertical strip so the mesh has real extent.
    positions = np.array(
        [[0.55, -0.4, 0.05], [0.55, 0.4, 0.05], [-0.55, -0.4, 0.05], [-0.55, 0.4, 0.05],
         [0.7, -0.5, 0.0], [0.7, 0.5, 0.0], [-0.7, -0.5, 0.0], [-0.7, 0.5, 0.0]],
        dtype=np.float32,
    )
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (8, 1))
    indices = np.array([0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7], dtype=np.uint16)

    # Four bone influences per vertex, weights summing to exactly 1.
    joints = np.array(
        [[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0],
         [0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
        dtype=np.uint16,
    )
    weights = np.array(
        [[0.7, 0.3, 0.0, 0.0], [0.7, 0.3, 0.0, 0.0], [0.3, 0.7, 0.0, 0.0], [0.3, 0.7, 0.0, 0.0],
         [0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]],
        dtype=np.float32,
    )
    ibm = np.tile(np.eye(4, dtype=np.float32), (2, 1))
    times = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float32)
    # Unit quaternions XYZW for a small swing; deliberately non-identity so the
    # unit-length check has something to bite on.
    angles = np.linspace(0.0, np.pi / 2, len(times))
    quats = np.zeros((len(times), 4), dtype=np.float32)
    quats[:, 0] = np.sin(angles / 2)
    quats[:, 3] = np.cos(angles / 2)

    blobs: list[tuple[bytes, int]] = []  # (bytes, alignment)
    buf = bytearray()
    views = []

    def push(arr: np.ndarray, target=None) -> int:
        """Append an array as a BIN region padded to 4 bytes; return bufferView."""
        nonlocal buf, views
        pad = (-len(arr.tobytes())) % 4
        offset = len(buf)
        buf.extend(arr.tobytes())
        buf.extend(b"\x00" * pad)
        idx = len(views)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": arr.nbytes,
                      **({"target": target} if target else {})})
        return idx

    acc: list[dict] = []

    def accessor(bview, ctype, atype, count, mn=None, mx=None, **extra) -> int:
        acc.append({"bufferView": bview, "componentType": ctype, "count": count,
                    "type": atype, **({"min": mn, "max": mx} if mn else {}), **extra})
        return len(acc) - 1

    a_pos = accessor(push(positions), 5126, "VEC3", len(positions),
                     mn=list(map(float, positions.min(0))), mx=list(map(float, positions.max(0))))
    a_nrm = accessor(push(normals), 5126, "VEC3", len(normals))
    a_jnt = accessor(push(joints), 5123, "VEC4", len(joints))
    a_wgt = accessor(push(weights), 5126, "VEC4", len(weights))
    a_idx = accessor(push(indices, 34963), 5123, "SCALAR", len(indices))
    # MAT4 accesses four array rows per element, so the accessor count is
    # rows // 4. Passing len() here silently produces an over-long accessor.
    a_ibm = accessor(push(ibm), 5126, "MAT4", len(ibm) // 4)
    a_tim = accessor(push(times), 5126, "SCALAR", len(times),
                     mn=[float(times.min())], mx=[float(times.max())])
    a_rot = accessor(push(quats), 5126, "VEC4", len(quats))

    gltf = {
        "asset": {"version": "2.0", "generator": "agentrig-test-fixture"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "armature", "children": [1, 2]},
            {"name": "bone_root", "translation": [0.0, -0.4, 0.0]},
            {"name": "bone_child", "translation": [0.0, 0.8, 0.0]},
            {"name": "body", "mesh": 0, "skin": 0},
        ],
        "meshes": [{
            "name": "quadruped_stub",
            "primitives": [{
                "attributes": {"POSITION": a_pos, "NORMAL": a_nrm,
                               "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt},
                "indices": a_idx,
                "mode": 4,
            }],
        }],
        "skins": [{"name": "stub_skin", "joints": [1, 2], "inverseBindMatrices": a_ibm,
                   "skeleton": 0}],
        "animations": [{
            "name": "idle",
            "samplers": [{"input": a_tim, "output": a_rot, "interpolation": "LINEAR"}],
            "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}],
        }],
        "accessors": acc,
        "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }

    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js_pad = b" " * ((-len(js)) % 4)
    bin_bytes = bytes(buf)

    total = 12 + 8 + len(js) + len(js_pad) + 8 + len(bin_bytes)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total))
    out.extend(struct.pack("<II", len(js) + len(js_pad), 0x4E4F534A))
    out.extend(js)
    out.extend(js_pad)
    out.extend(struct.pack("<II", len(bin_bytes), 0x004E4942))
    out.extend(bin_bytes)
    return bytes(out)


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "dummy_rig.glb")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(build())
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")