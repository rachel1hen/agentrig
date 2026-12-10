#!/usr/bin/env python3
"""Regression tests for the GLB structural gate.

A validator that never passes is as useless as one that passes anything, so
these tests prove both directions: a known-good rig passes, and each of the
specific corruptions we claim to catch actually fails with the expected
message.

Run: python verify/test_glb_validate.py
Exit 0 = all tests pass.
"""

from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))

import numpy as np  # noqa: E402

import make_dummy_rig as fixture  # noqa: E402
from glb_validate import parse_glb, validate  # noqa: E402

WORK = Path(tempfile.gettempdir()) / "agentrig_tests"
WORK.mkdir(exist_ok=True)


def write_good(name: str = "good.glb") -> Path:
    p = WORK / name
    p.write_bytes(fixture.build())
    return p


def patch_accessor(path: Path, accessor_index: int, mutate) -> Path:
    """Rewrite one accessor's raw bytes in the BIN chunk; return the new path."""
    raw = bytearray(path.read_bytes())
    mlen, _ = struct.unpack_from("<II", raw, 12)
    js = json.loads(bytes(raw[20:20 + mlen]))
    bin_start = 20 + mlen + 8

    acc = js["accessors"][accessor_index]
    bv = js["bufferViews"][acc["bufferView"]]
    start = bin_start + bv["byteOffset"] + acc.get("byteOffset", 0)
    count = acc["count"]
    ctype = acc["componentType"]
    a_type = acc["type"]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a_type]
    dtype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
             5125: np.uint32, 5126: np.float32}[ctype]
    itemsize = np.dtype(dtype).itemsize

    arr = np.empty((count, ncomp), dtype=dtype)
    for i in range(count):
        arr[i] = np.frombuffer(raw, dtype=dtype, count=ncomp, offset=start + i * itemsize * ncomp)
    arr = mutate(arr)

    # Patch data in place; corruptions are same-length by construction.
    for i in range(count):
        flat = arr[i].astype(dtype)
        raw[start + i * itemsize * ncomp: start + i * itemsize * ncomp + flat.nbytes] = flat.tobytes()

    out = WORK / f"patched_{path.stem}_{accessor_index}.glb"
    out.write_bytes(bytes(raw))
    return out


def expect_pass(path: Path, label: str) -> bool:
    problems, summary = validate(path)
    if problems:
        print(f"  BAD {label}: expected PASS, got: {problems}")
        return False
    print(f"  ok  {label}: PASS ({summary.get('skins', 0)} skin, "
          f"{summary.get('anim_channel_count', 0)} anim channels)")
    return True


def expect_fail(path: Path, label: str, needle: str) -> bool:
    try:
        problems, _ = validate(path)
    except Exception as e:  # noqa: BLE001
        print(f"  BAD {label}: raised {e!r} instead of failing cleanly")
        return False
    if not problems:
        print(f"  BAD {label}: expected FAIL, but the file passed")
        return False
    if not any(needle in p for p in problems):
        print(f"  BAD {label}: failed, but not for the expected reason. Got: {problems}")
        return False
    print(f"  ok  {label}: FAIL as expected ({needle})")
    return True


def write_static(name: str = "static.glb") -> Path:
    """Copy the good fixture with skins and animations stripped -> static mesh."""
    raw = bytearray(fixture.build())
    mlen, _ = struct.unpack_from("<II", raw, 12)
    doc = json.loads(bytes(raw[20:20 + mlen]))
    doc.pop("skins", None)
    doc.pop("animations", None)
    for n in doc.get("nodes", []):
        n.pop("skin", None)
    bin_chunk = raw[20 + mlen:]
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + len(bin_chunk)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total))
    out.extend(struct.pack("<II", len(js), 0x4E4F534A))
    out.extend(js)
    out.extend(bin_chunk)
    p = WORK / name
    p.write_bytes(bytes(out))
    return p


def main() -> int:
    failures = 0
    good = write_good()
    static = write_static()

    print("positive path:")
    if not expect_pass(good, "known-good rig"):
        failures += 1
    print("negative path (fixture corruption):")
    if not expect_fail(static, "static mesh (no skins/anims)", "not a rig"):
        failures += 1
    if not expect_fail(
        patch_accessor(good, 3, lambda a: a * 0.0), "zeroed bone weights", "not summing to 1"
    ):
        failures += 1
    if not expect_fail(
        patch_accessor(good, 2, lambda a: np.full_like(a, 99)), "out-of-range JOINTS_0",
        "JOINTS_0 index out of range",
    ):
        failures += 1
    if not expect_fail(
        patch_accessor(good, 7, lambda a: a * 3.0), "non-unit quaternions", "unit-length"
    ):
        failures += 1
    if not expect_fail(
        patch_accessor(good, 6, lambda a: a[::-1].copy()), "reversed keyframe times",
        "strictly increasing",
    ):
        failures += 1
    if not expect_fail(
        patch_accessor(good, 0, lambda a: a * np.inf), "non-finite positions", "non-finite",
    ):
        failures += 1

    print(f"\n{'ALL TESTS PASSED' if failures == 0 else str(failures) + ' TEST(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())