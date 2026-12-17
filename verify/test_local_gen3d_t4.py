#!/usr/bin/env python3
"""Offline tests for AgentRig Colab T4 wiring (normalize_glb, local_gen3d runners,
full_asset blueprint preservation, preserve_source_mesh guard, and castle pipeline)."""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import blueprint_scaffold  # noqa: E402
import glb_validate  # noqa: E402
import local_gen3d  # noqa: E402
import meshkit  # noqa: E402
import normalize_glb  # noqa: E402
import run_pipeline  # noqa: E402
import scene_precheck  # noqa: E402


def _make_png(rgba: tuple[int, int, int, int] = (130, 125, 115, 255)) -> bytes:
    def _ck(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0)
    row = b"\x00" + bytes(rgba) * 2
    idat = zlib.compress(row * 2)
    return b"\x89PNG\r\n\x1a\n" + _ck(b"IHDR", ihdr) + _ck(b"IDAT", idat) + _ck(b"IEND", b"")


def _write_unscaled_castle_glb(path: Path) -> Path:
    mat = meshkit.PbrMaterial(
        name="castle_pbr",
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.0,
        roughness=0.85,
        albedo_png=_make_png(),
    )
    part = meshkit.box_beveled(
        name="raw_part",
        size=(2.0, 2.0, 1.2),
        at=(1.5, -0.8, 0.2),  # uncentered & hovering above Z=0
        material=mat,
    )
    meshkit.write_glb([part], path, name="raw_scene")
    return path


def test_normalize_glb_grounds_scales_and_preserves_png() -> None:
    with tempfile.TemporaryDirectory(prefix="norm_glb_test_") as td:
        tdir = Path(td)
        raw_p = _write_unscaled_castle_glb(tdir / "raw.glb")
        norm_p = tdir / "norm.glb"
        info = normalize_glb.normalize_castle_glb(raw_p, norm_p, target_span_m=20.0, max_faces=0)
        assert norm_p.is_file()
        assert info["mesh_name"] == "castle_main"
        assert info["images"] == 1, info
        assert abs(info["bounds_min"][1]) < 1e-3, info["bounds_min"]
        span_xz = max(info["extents"][0], info["extents"][2])
        assert abs(span_xz - 20.0) < 1e-2, info["extents"]

        pre = scene_precheck.programmatic_precheck(norm_p, tri_budget=60000, require_uvs=True)
        assert pre["status"] == "PASS", pre
        gltf, _ = glb_validate.parse_glb(norm_p)
        assert gltf["images"][0]["mimeType"] == "image/png"
        assert gltf["meshes"][0]["name"] == "castle_main"
    print("  ok normalize_glb grounds min_y=0, scales 20m XZ, keeps image/png PBR")


def test_agentrig_generate_castle_with_local_runners() -> None:
    import agentrig_generate_castle as gen_mod

    with tempfile.TemporaryDirectory(prefix="castle_e2e_test_") as td:
        tdir = Path(td)
        bin_dir = tdir / "bin"
        bin_dir.mkdir()
        raw_fixture = _write_unscaled_castle_glb(tdir / "fixture_raw.glb")
        norm_fixture = tdir / "fixture_norm.glb"
        normalize_glb.normalize_castle_glb(raw_fixture, norm_fixture, target_span_m=20.0, max_faces=0)

        # Create mock CLI wrappers implementing local_gen3d's agentrig-<backend> contract
        wrapper_py = tdir / "mock_runner.py"
        wrapper_py.write_text(
            "import argparse, shutil\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--device', default='cuda')\n"
            "ap.add_argument('--out', required=True)\n"
            "ap.add_argument('--image', default='')\n"
            "ap.add_argument('--prompt', default='')\n"
            "a, _ = ap.parse_known_args()\n"
            f"shutil.copy2(r'{norm_fixture}', a.out)\n",
            encoding="utf-8",
        )
        for name in ("agentrig-trellis2", "agentrig-hunyuan3d"):
            if os.name == "nt":
                (bin_dir / f"{name}.bat").write_text(f'@"{sys.executable}" "{wrapper_py}" %*\n', encoding="utf-8")
            else:
                wp = bin_dir / name
                wp.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{wrapper_py}" "$@"\n', encoding="utf-8")
                wp.chmod(0o755)

        prev_path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(bin_dir) + os.pathsep + prev_path
        try:
            prof = local_gen3d.ComputeProfile(
                device="cuda",
                gpu_name="Mock T4",
                vram_gb=16.0,
                available_generators=["trellis2", "hunyuan3d", "local_blender_procedural"],
                recommended_tier="gpu_open_weight_3d",
            )
            ref_img = ROOT / "docs" / "agentrig" / "refs" / "castle_ref_1.jpg"
            template_r = ROOT / "scripts" / "templates" / "castle_v1"
            target_r = tdir / "out_recipe"
            summary = gen_mod.run_castle_pipeline(
                backends=["trellis2", "hunyuan3d"],
                reference_image=ref_img,
                template_recipe=template_r,
                work_dir=tdir / "work",
                target_recipe=target_r,
                record_skill=False,
                run_renders=False,
                profile=prof,
            )
            assert summary["status"] == "ok", summary
            assert len(summary["candidates"]) == 2, summary
            assert all(c["generated"] and c["precheck"]["status"] == "PASS" for c in summary["candidates"]), summary
            assert (target_r / "castle_source.glb").is_file()
            assert (target_r / "stage_comparison.json").is_file()
            assert (target_r / "manifest.yml").is_file()
            if run_pipeline.find_engine():
                assert all((c.get("pipeline") or {}).get("status") == "PASS" for c in summary["candidates"]), summary
        finally:
            os.environ["PATH"] = prev_path
    print("  ok agentrig_generate_castle end-to-end via local_gen3d + run_pipeline")


def test_full_asset_architecture_and_preserve_source_mesh_flag() -> None:
    import yaml

    man = yaml.safe_load((ROOT / "scripts" / "templates" / "castle_v1" / "manifest.yml").read_text(encoding="utf-8"))
    assert man.get("preserve_source_mesh") is True, man
    # Check AST of both Colab runners compiles cleanly & format templates have no unescaped keys
    import runners.trellis2_runner as t2_mod
    import runners.hunyuan3d21_runner as hy_mod
    t2_formatted = t2_mod._TRELLIS2_CODE.format(t2_dir="/tmp/t2", cfg_dir="/tmp/cfg", rgba_path="/tmp/a.png", seed=42, max_faces=60000, raw_glb="/tmp/r.glb")
    compile(t2_formatted, "t2_formatted", "exec")
    hy_shape = hy_mod._SHAPE_CODE.format(hy3d_dir="/tmp/hy", rgba_path="/tmp/a.png", steps=35, octree_res=256, shape_glb="/tmp/s.glb")
    compile(hy_shape, "hy_shape", "exec")
    hy_paint = hy_mod._PAINT_CODE.format(hy3d_dir="/tmp/hy", paint_dir="/tmp/p", shape_glb="/tmp/s.glb", max_faces=60000, rgba_path="/tmp/a.png", raw_glb="/tmp/r.glb")
    compile(hy_paint, "hy_paint", "exec")
    for runner in ("trellis2_runner.py", "hunyuan3d21_runner.py"):
        src = (ROOT / "scripts" / "runners" / runner).read_text(encoding="utf-8")
        compile(src, runner, "exec")
    nb = json.loads((ROOT / "scripts" / "colab_castle_t4.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 4
    joined = "\n".join("".join(c.get("source") or []) for c in nb["cells"])
    assert "agentrig_generate_castle.py" in joined
    assert "castle_moat_greenery" not in joined
    # Ensure blueprint_scaffold supports full_asset CLI choice & run_improve checks preserve_source_mesh
    bp_src = (ROOT / "verify" / "improve" / "blueprint_scaffold.py").read_text(encoding="utf-8")
    assert '"full_asset"' in bp_src
    imp_src = (ROOT / "verify" / "improve" / "run_improve.py").read_text(encoding="utf-8")
    assert "preserve_source_mesh" in imp_src
    # Verify strict_backend runs only requested failing backend & saves full .log tail
    with tempfile.TemporaryDirectory(prefix="strict_gen3d_") as td2:
        t2dir = Path(td2)
        bdir = t2dir / "bin"
        bdir.mkdir()
        fail_py = t2dir / "fail_runner.py"
        fail_py.write_text("import sys; print('HEAD_NOISE '*30); sys.stderr.write('TRACE_END_SENTINEL\\n'); sys.exit(1)\n", encoding="utf-8")
        if os.name == "nt":
            (bdir / "agentrig-trellis2.bat").write_text(f'@"{sys.executable}" "{fail_py}" %*\n', encoding="utf-8")
            (bdir / "agentrig-hunyuan3d.bat").write_text(f'@"{sys.executable}" "{fail_py}" %*\n', encoding="utf-8")
        else:
            for nm in ("agentrig-trellis2", "agentrig-hunyuan3d"):
                p = bdir / nm
                p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fail_py}" "$@"\n', encoding="utf-8")
                p.chmod(0o755)
        old_p = os.environ.get("PATH", "")
        os.environ["PATH"] = str(bdir) + os.pathsep + old_p
        try:
            p_mock = local_gen3d.ComputeProfile(device="cuda", available_generators=["trellis2", "hunyuan3d", "local_blender_procedural"])
            out_fail = t2dir / "fail.glb"
            res_fail = local_gen3d.generate_local_mesh(prompt="castle", out_glb=out_fail, prefer_backend="trellis2", profile=p_mock, strict_backend=True)
            assert len([n for n in res_fail.notes if n.startswith("hunyuan3d:")]) == 0, res_fail.notes
            assert any("TRACE_END_SENTINEL" in n for n in res_fail.notes), res_fail.notes
            assert out_fail.with_suffix(".log").is_file()
        finally:
            os.environ["PATH"] = old_p
    # Test local_gen3d runner fallback via AGENTRIG_TRELLIS2_DIR & AGENTRIG_HUNYUAN3D_DIR detection
    with tempfile.TemporaryDirectory(prefix="detect_gen3d_") as td:
        tdir = Path(td)
        t2d = tdir / "T2"
        h3d = tdir / "HY3D"
        t2d.mkdir()
        h3d.mkdir()
        prev = {k: os.environ.get(k) for k in ("AGENTRIG_TRELLIS2_DIR", "AGENTRIG_HUNYUAN3D_DIR")}
        try:
            os.environ["AGENTRIG_TRELLIS2_DIR"] = str(t2d)
            os.environ["AGENTRIG_HUNYUAN3D_DIR"] = str(h3d)
            gens = local_gen3d._detect_local_generators("cuda")
            assert "trellis2" in gens and "hunyuan3d" in gens, gens
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    print("  ok template manifest, runners, notebook, preserve_source_mesh, and full_asset wiring verified")


def main() -> int:
    print("test_local_gen3d_t4:")
    test_normalize_glb_grounds_scales_and_preserves_png()
    test_agentrig_generate_castle_with_local_runners()
    test_full_asset_architecture_and_preserve_source_mesh_flag()
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
