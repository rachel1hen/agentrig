#!/usr/bin/env python3
"""Parity and smoke tests for Rust accelerators (`agentrig-kit graph|caveman|metrics`)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import sys
sys.path.insert(0, str(ROOT / "verify"))
import image_metrics as im  # noqa: E402


def _make_png(path: Path, w: int, h: int, bg: tuple[int, int, int], box_color: tuple[int, int, int], box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    raw_rows = bytearray()
    for y in range(h):
        raw_rows.append(0)  # filter None
        for x in range(w):
            c = box_color if (x0 <= x < x1 and y0 <= y < y1) else bg
            raw_rows.extend(c)
    comp = zlib.compress(bytes(raw_rows))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")
    path.write_bytes(png)


def test_python_and_optional_rust_image_metrics_parity() -> None:
    with tempfile.TemporaryDirectory() as td:
        pa = Path(td) / "a.png"
        pb = Path(td) / "b.png"
        _make_png(pa, 32, 32, (28, 30, 34), (210, 80, 50), (8, 8, 24, 24))
        _make_png(pb, 32, 32, (28, 30, 34), (200, 90, 60), (10, 8, 26, 24))

        prev = os.environ.get("AGENTRIG_DISABLE_RUST_METRICS")
        try:
            os.environ["AGENTRIG_DISABLE_RUST_METRICS"] = "1"
            py_same = im.compare_images(pa, pa)
            py_diff = im.compare_images(pa, pb)
            py_fg = im.compare_foreground_to_reference(pa, pb, size=64)
        finally:
            if prev is None:
                os.environ.pop("AGENTRIG_DISABLE_RUST_METRICS", None)
            else:
                os.environ["AGENTRIG_DISABLE_RUST_METRICS"] = prev

        assert py_same["ssim"] == 1.0, py_same
        assert py_same["silhouette_iou"] == 1.0, py_same
        assert py_diff["similarity_score_0_100"] < 99.0, py_diff
        assert py_fg["aspect_match"] > 0.9, py_fg

        kit = im._find_kit_bin()
        if kit is not None:
            rust_diff = im.compare_images(pa, pb)
            rust_fg = im.compare_foreground_to_reference(pa, pb, size=64)
            for k in ("ssim", "silhouette_iou", "diff_pixel_ratio", "similarity_score_0_100"):
                assert abs(float(rust_diff[k]) - float(py_diff[k])) <= 0.02, (k, rust_diff, py_diff)
            assert abs(float(rust_diff["delta_e"]) - float(py_diff["delta_e"])) <= 0.1, (rust_diff, py_diff)
            assert abs(float(rust_fg["fg_similarity_score_0_100"]) - float(py_fg["fg_similarity_score_0_100"])) <= 0.25, (rust_fg, py_fg)


def test_optional_rust_graph_and_caveman_cli() -> None:
    kit = im._find_kit_bin()
    if kit is None:
        return
    g = subprocess.run(
        [str(kit), "graph", "stats", "--root", str(ROOT), "--json"],
        capture_output=True, text=True, check=True, timeout=20,
    )
    gdata = json.loads(g.stdout)
    assert gdata["repo_files"] >= 20, gdata
    assert gdata["rust_loc"] > 0, gdata

    q = subprocess.run(
        [str(kit), "graph", "query", "handoff_reason_then_local", "--root", str(ROOT), "--json"],
        capture_output=True, text=True, check=True, timeout=20,
    )
    qdata = json.loads(q.stdout)
    assert qdata["total_matches"] >= 1, qdata
    assert any("cloud_local_handoff.py" in m["path"] for m in qdata["matches"]), qdata

    c = subprocess.run(
        [
            str(kit), "caveman", "--mode", "full", "--json", "--text",
            "In order to test this pipeline, make sure you never drop `cloud_local_handoff` at [1.0, 2.0, 3.0].",
        ],
        capture_output=True, text=True, check=True, timeout=10,
    )
    cdata = json.loads(c.stdout)
    assert "`cloud_local_handoff`" in cdata["text"], cdata
    assert "[1.0, 2.0, 3.0]" in cdata["text"], cdata
    assert "never" in cdata["text"], cdata
    assert cdata["stats"]["saved_pct"] >= 10.0, cdata


def main() -> int:
    test_python_and_optional_rust_image_metrics_parity()
    test_optional_rust_graph_and_caveman_cli()
    print("test_rust_accelerators: 2/2 passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
