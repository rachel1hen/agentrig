#!/usr/bin/env python3
"""Optimized local CPU & GPU runner for Stability AI SPAR3D & SF3D + AR3W weight distillation.

Supports:
  - `spar3d`: Stable Point-Aware 3D (`stabilityai/stable-point-aware-3d`)
  - `sf3d`:   Stable Fast 3D (`stabilityai/stable-fast-3d`, fast feed-forward UV + PBR)
  - Weight distillation (`--export-ar3w <path>`): distills every generated GLB into
    AgentRig's portable `.ar3w` / `ar3w_weights.json` bank so native Rust `agentrig-kit reconstruct`
    can run CPU-only image-to-3D reconstruction using learned SPAR3D/SF3D/TripoSR 3D depth priors.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _configure_cpu_env() -> int:
    threads = max(1, int(os.cpu_count() or 2))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    return threads


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Optimized SPAR3D / SF3D CPU+GPU runner and AR3W weight distiller")
    ap.add_argument("--backend", choices=("spar3d", "sf3d"), default="spar3d", help="Neural backend (spar3d or sf3d)")
    ap.add_argument("--repo-dir", required=True, help="Local checkout directory of SPAR3D or SF3D")
    ap.add_argument("--image", required=True, help="Path to reference image")
    ap.add_argument("--output-dir", required=True, help="Output directory (writes <output-dir>/0/mesh.glb)")
    ap.add_argument("--device", default="cpu", help="Compute device (cpu or cuda:0)")
    ap.add_argument("--texture-resolution", type=int, default=512, help="Baked PBR UV texture size (default: 512)")
    ap.add_argument("--foreground-ratio", type=float, default=0.85, help="Foreground framing ratio (default: 0.85)")
    ap.add_argument("--remesh", choices=("none", "triangle", "quad"), default="none", help="Optional remesh mode")
    ap.add_argument("--seed", type=int, default=42, help="Point diffusion seed for SPAR3D")
    ap.add_argument("--export-ar3w", default="", help="Optional path to append distilled AR3W weight bank entry")
    ap.add_argument("--subject", default="", help="Optional subject label when distilling weights")
    return ap


def _export_ar3w(glb_path: Path, ar3w_path: Path, *, subject: str, backend: str, foreground_ratio: float, tex_res: int) -> None:
    improve_dir = ROOT / "verify" / "improve"
    if str(improve_dir) not in sys.path:
        sys.path.insert(0, str(improve_dir))
    import skill_3d_memory as s3d  # noqa: E402

    state: dict = {}
    if ar3w_path.is_file():
        import json
        try:
            raw = json.loads(ar3w_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                pri = raw.get("priors") if isinstance(raw.get("priors"), dict) else raw.get("learned_3d_priors")
                if isinstance(pri, dict):
                    state["learned_3d_priors"] = pri
        except Exception:
            pass
    s3d.record_glb_3d_prior(
        state,
        glb_path,
        name=subject or glb_path.stem,
        score=88.0,
        backend=backend,
        foreground_ratio=foreground_ratio,
        mc_resolution=tex_res,
    )
    s3d.export_ar3w_weight_pack(state, ar3w_path, sources=[backend])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    threads = _configure_cpu_env()
    repo_dir = Path(args.repo_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_path = Path(args.image).resolve()
    if not img_path.is_file():
        print(f"error: image not found: {img_path}", file=sys.stderr)
        return 2

    entry = repo_dir / "run.py"
    if not entry.is_file():
        print(f"error: {args.backend} run.py not found in {repo_dir}", file=sys.stderr)
        return 2

    cmd = [
        sys.executable,
        str(entry),
        str(img_path),
        "--output-dir", str(out_dir),
        "--device", "cpu" if args.device == "cpu" else args.device,
        "--texture-resolution", str(max(256, min(1024, int(args.texture_resolution)))),
        "--foreground-ratio", f"{float(args.foreground_ratio):.2f}",
    ]
    if args.remesh != "none":
        cmd += ["--remesh_option", args.remesh]
    if args.backend == "spar3d":
        cmd += ["--seed", str(args.seed)]

    t0 = time.monotonic()
    print(f"[{args.backend}_fast] running on device={args.device} threads={threads}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(repo_dir), check=False)
    if proc.returncode != 0:
        return proc.returncode

    mesh_out = out_dir / "0" / "mesh.glb"
    if not mesh_out.is_file():
        cands = sorted(out_dir.rglob("*.glb"))
        if cands:
            mesh_out = cands[0]
    if not mesh_out.is_file():
        print(f"error: {args.backend} completed rc=0 but wrote no GLB under {out_dir}", file=sys.stderr)
        return 3

    if args.export_ar3w:
        _export_ar3w(
            mesh_out,
            Path(args.export_ar3w).resolve(),
            subject=args.subject or img_path.stem,
            backend=args.backend,
            foreground_ratio=float(args.foreground_ratio),
            tex_res=int(args.texture_resolution),
        )
    print(f"[{args.backend}_fast] done in {time.monotonic() - t0:.2f}s -> {mesh_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
