"""mesh_script for recipes/castle/v1 — installs the GPU-generated castle mesh.

The source of truth is `recipes/castle/v1/castle_source.glb`, a textured PBR mesh
generated image-to-3D by TRELLIS.2 / Hunyuan3D 2.1 on Colab T4 via AgentRig's
`local_gen3d` pipeline from `docs/agentrig/refs/castle_ref_1.jpg` and normalized
to AgentRig conventions (20m architectural span, grounded at min_y=0, +X forward,
PNG PBR textures). This script installs it into `build/castle_mesh.glb` using only
AST-sandbox-allowed stdlib (`pathlib`) so `verify/run_pipeline.py` can graft
UVs/tangents/PBR textures across BoneDry exports.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def repo_root() -> Path:
    candidates = [*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents]
    for p in candidates:
        if (p / "verify" / "meshkit").exists():
            return p
    raise SystemExit(
        "castle mesh.py: repo root (verify/meshkit) not found from "
        f"{Path(__file__).resolve()} or {Path.cwd()}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="absolute path of the mesh GLB to write")
    args = ap.parse_args()

    src = Path(__file__).resolve().parent / "castle_source.glb"
    if not src.exists() or src.stat().st_size == 0:
        src = repo_root() / "recipes" / "castle" / "v1" / "castle_source.glb"
    if not src.exists() or src.stat().st_size == 0:
        raise SystemExit(f"castle mesh.py: missing source mesh {src}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    out.write_bytes(data)
    print(f"castle mesh.py: installed {src.name} -> {out} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
