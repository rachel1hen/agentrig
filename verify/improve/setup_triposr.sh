#!/usr/bin/env bash
set -euo pipefail

# Optional idempotent setup for local CPU/GPU TripoSR single-image front-shell reconstruction.
# Installs into .triposr/ so AgentRig's pure-Rust workspace stays isolated and zero-bloat.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRIPOSR_ROOT="${AGENTRIG_TRIPOSR_CACHE:-${ROOT_DIR}/.triposr}"
REPO_DIR="${TRIPOSR_ROOT}/TripoSR"
VENV_DIR="${TRIPOSR_ROOT}/venv"

mkdir -p "${TRIPOSR_ROOT}"

FREE_MB="$(df -Pm "${TRIPOSR_ROOT}" | awk 'NR==2 {print $4}' || echo 0)"
if [ "${FREE_MB:-0}" -lt 4200 ] && [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "[setup_triposr] WARNING: only ${FREE_MB}MB free disk (<4200MB); skipping TripoSR install to protect runner disk."
  exit 1
fi

if [ -d "${REPO_DIR}" ] && [ ! -f "${REPO_DIR}/run.py" ]; then
  rm -rf "${REPO_DIR}"
fi
if [ ! -d "${REPO_DIR}/.git" ]; then
  GIT_TERMINAL_PROMPT=0 git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git "${REPO_DIR}"
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  python3 -m venv "${VENV_DIR}"
fi

PY="${VENV_DIR}/bin/python"
"${PY}" -m pip install --no-cache-dir --upgrade pip wheel setuptools >/dev/null

if ! "${PY}" -c "import torch" >/dev/null 2>&1; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    "${PY}" -m pip install --no-cache-dir torch torchvision
  else
    "${PY}" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
  fi
fi

# Core runtime dependencies without blocking if torchmcubes C++ compilation fails on minimal CPU runners
"${PY}" -m pip install --no-cache-dir --no-deps rembg==2.0.59 || true
"${PY}" -m pip install --no-cache-dir opencv-python-headless jsonschema tqdm xatlas moderngl trimesh einops "transformers>=4.35.0,<5.0.0" omegaconf "huggingface_hub>=0.26.0,<1.0.0" onnxruntime scikit-image pillow scipy imageio pymatting pooch

_install_mc_shim=0
if ! "${PY}" -c "import torchmcubes" >/dev/null 2>&1; then
  if ! "${PY}" -m pip install --no-cache-dir git+https://github.com/tatsy/torchmcubes.git >/dev/null 2>&1; then
    _install_mc_shim=1
  fi
fi
# Always heal cached torchmcubes fallback shims that returned (x, y, z) instead of tatsy/torchmcubes (z, y, x) order
if "${PY}" -c "import torch, torchmcubes; v=torch.zeros((8,8,8),dtype=torch.float32); v[5:8,2:5,0:3]=1.0; vt,_=torchmcubes.marching_cubes(v,0.5); m=vt.float().mean(0); raise SystemExit(0 if float(m[0]) < float(m[2]) else 1)" >/dev/null 2>&1; then
  :
else
  _install_mc_shim=1
fi
if [ "${_install_mc_shim}" = "1" ]; then
  SITE_DIR="$("${PY}" -c "import site; print(site.getsitepackages()[0])")"
  cat > "${SITE_DIR}/torchmcubes.py" <<'SHIM'
"""CPU fallback shim for torchmcubes backed by scikit-image marching_cubes.

tatsy/torchmcubes returns vertices in (z, y, x) order so TripoSR's
`tsr/models/isosurface.py` swaps `v_pos = v_pos[..., [2, 1, 0]]` back to (x, y, z).
skimage returns (x, y, z) directly, so we permute verts[:, [2, 1, 0]] to match torchmcubes.
"""
import numpy as np
import torch
from skimage.measure import marching_cubes as _sk_mc


def marching_cubes(volume, thresh=0.0):
    vol = volume.detach().cpu().numpy() if torch.is_tensor(volume) else np.asarray(volume, dtype=np.float32)
    verts, faces, _normals, _vals = _sk_mc(vol, level=float(thresh))
    verts_zyx = np.ascontiguousarray(verts[:, [2, 1, 0]].astype(np.float32))
    return torch.from_numpy(verts_zyx), torch.from_numpy(np.ascontiguousarray(faces.astype(np.int64)))
SHIM
  echo "[setup_triposr] installed scikit-image (z,y,x) marching_cubes fallback shim for torchmcubes"
fi

"${PY}" -c "import cv2, jsonschema, rembg, xatlas, moderngl, torchmcubes, trimesh, transformers, einops, omegaconf, huggingface_hub; from transformers import ViTConfig, ViTModel; m = ViTModel(ViTConfig(num_hidden_layers=1, hidden_size=64, num_attention_heads=4, intermediate_size=128)); assert any(k.startswith('encoder.layer.0.attention.attention.query.') for k in m.state_dict()), list(m.state_dict())[:5]"
echo "[setup_triposr] ready at ${REPO_DIR} (python=${PY})"
