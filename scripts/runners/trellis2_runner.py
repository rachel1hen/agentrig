#!/usr/bin/env python3
"""AgentRig Colab T4 runner for TRELLIS.2 (`agentrig-trellis2` / local_gen3d).

Tuned for Colab free tier (16 GB T4 `sm_75` VRAM + 12.7 GB CPU RAM):
  - Drops 1024 flow models from `pipeline_t4.json` so model loading fits 12.7 GB RAM.
  - Uses ungated `camenduru/dinov3-vitl16-pretrain-lvd1689m` & `ZhengPeng7/BiRefNet` when needed.
  - Casts flow models from bfloat16 -> float16 for Turing (`sm_75`) compatibility.
  - Patches sparse full & windowed attention to PyTorch SDPA before pipeline import if
    `xformers` is unavailable for the container Torch build.
  - Exports PNG PBR textures (`extension_webp=False`) and normalizes via `scripts/normalize_glb.py`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_T2_DIR = Path(os.environ.get("AGENTRIG_TRELLIS2_DIR") or "/content/TRELLIS.2")


def _ensure_rgba(src_img: Path, dst_rgba: Path) -> Path:
    from PIL import Image  # type: ignore[import-not-found]

    im = Image.open(src_img)
    if im.mode == "RGBA":
        alpha = im.getchannel("A")
        lo, _ = alpha.getextrema()
        if lo < 250:
            im.save(dst_rgba, format="PNG")
            return dst_rgba
    try:
        from rembg import remove  # type: ignore[import-not-found]

        cut = remove(im.convert("RGB"))
        cut.save(dst_rgba, format="PNG")
        return dst_rgba
    except Exception:
        im.convert("RGBA").save(dst_rgba, format="PNG")
        return dst_rgba


_TRELLIS2_CODE = """
import os, sys, json, types, time
_T0 = time.time()
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"
os.environ["FLEX_GEMM_USE_AUTOTUNE_CACHE"] = "0"
os.environ["FLEX_GEMM_AUTOSAVE_AUTOTUNE_CACHE"] = "0"
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import torch
import torch.nn.functional as F

def _mem_stat(tag):
    vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
    print(f"[trellis2] {{tag}} | dt={{time.time()-_T0:.1f}}s | gpu_alloc={{vram_mb:.0f}} MB", flush=True)

try:
    import xformers.ops  # noqa: F401
    # Test realistic TRELLIS.2 head_dim=64 on T4 sm_75
    _q = torch.zeros((1, 16, 4, 64), device="cuda", dtype=torch.float16)
    xformers.ops.memory_efficient_attention(_q, _q, _q)
    del _q
    os.environ["ATTN_BACKEND"] = "xformers"
    os.environ["SPARSE_ATTN_BACKEND"] = "xformers"
    print("TRELLIS.2: using native xformers backend", flush=True)
except Exception as _xf_err:
    print(f"TRELLIS.2: xformers unavailable/incompatible ({{_xf_err}}); installing batched PyTorch SDPA xops shim", flush=True)
    os.environ["ATTN_BACKEND"] = "sdpa"
    os.environ["SPARSE_ATTN_BACKEND"] = "xformers"

    class _BlockDiagMask:
        def __init__(self, q_lens, kv_lens):
            self.q_lens = [int(x) for x in q_lens]
            self.kv_lens = [int(x) for x in kv_lens]

        @classmethod
        def from_seqlens(cls, q_seqlen, kv_seqlen=None):
            ql = q_seqlen.tolist() if hasattr(q_seqlen, "tolist") else list(q_seqlen)
            kvl = ql if kv_seqlen is None else (kv_seqlen.tolist() if hasattr(kv_seqlen, "tolist") else list(kv_seqlen))
            return cls(ql, kvl)

    def _sdpa_mea(q, k, v, attn_bias=None, **_kw):
        # q, k, v shaped [B, M, H, C]
        if attn_bias is None:
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
        ql = attn_bias.q_lens
        kvl = attn_bias.kv_lens
        if len(ql) == 1:
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
        # Batched padded SDPA on GPU (avoids thousands of serial Python kernel launches for sparse windows)
        max_q = max(ql)
        max_k = max(kvl)
        if len(ql) > 4 and max_q <= 512 and max_k <= 512 and q.shape[0] == 1:
            nw = len(ql)
            h, d = q.shape[2], q.shape[3]
            q_pad = q.new_zeros((nw, max_q, h, d))
            k_pad = k.new_zeros((nw, max_k, h, d))
            v_pad = v.new_zeros((nw, max_k, h, d))
            kmask = torch.zeros((nw, 1, 1, max_k), device=q.device, dtype=torch.bool)
            qs = torch.split(q[0], ql, dim=0)
            ks = torch.split(k[0], kvl, dim=0)
            vs = torch.split(v[0], kvl, dim=0)
            for wi, (qi, ki, vi, li, lk) in enumerate(zip(qs, ks, vs, ql, kvl)):
                q_pad[wi, :li] = qi
                k_pad[wi, :lk] = ki
                v_pad[wi, :lk] = vi
                kmask[wi, 0, 0, :lk] = True
            out_pad = F.scaled_dot_product_attention(
                q_pad.transpose(1, 2), k_pad.transpose(1, 2), v_pad.transpose(1, 2),
                attn_mask=kmask,
            ).transpose(1, 2)
            return torch.cat([out_pad[wi, :li] for wi, li in enumerate(ql)], dim=0).unsqueeze(0)
        qs = torch.split(q, ql, dim=1)
        ks = torch.split(k, kvl, dim=1)
        vs = torch.split(v, kvl, dim=1)
        outs = [
            F.scaled_dot_product_attention(qi.transpose(1, 2), ki.transpose(1, 2), vi.transpose(1, 2)).transpose(1, 2)
            for qi, ki, vi in zip(qs, ks, vs)
        ]
        return torch.cat(outs, dim=1)

    _fmha = types.ModuleType("xformers.ops.fmha")
    _fmha.BlockDiagonalMask = _BlockDiagMask
    _xops = types.ModuleType("xformers.ops")
    _xops.fmha = _fmha
    _xops.memory_efficient_attention = _sdpa_mea
    _xf = types.ModuleType("xformers")
    _xf.ops = _xops
    sys.modules["xformers"] = _xf
    sys.modules["xformers.ops"] = _xops
    sys.modules["xformers.ops.fmha"] = _fmha

sys.path.insert(0, r"{t2_dir}")
from pathlib import Path
from PIL import Image
from huggingface_hub import hf_hub_download

cfg_p = Path(r"{cfg_dir}")
cfg_p.mkdir(parents=True, exist_ok=True)
orig_cfg = json.loads(Path(hf_hub_download("microsoft/TRELLIS.2-4B", "pipeline.json")).read_text(encoding="utf-8"))
args = orig_cfg["args"]
models = args["models"]
# Allow selecting 1024_cascade via AGENTRIG_T2_PIPELINE=1024_cascade when enough RAM/VRAM exists.
_T2_PIPELINE_MODE = os.environ.get("AGENTRIG_T2_PIPELINE", "512")
if _T2_PIPELINE_MODE == "512":
    for drop_k in ("shape_slat_flow_model_1024", "tex_slat_flow_model_1024"):
        models.pop(drop_k, None)
for k, v in list(models.items()):
    if v.startswith("ckpts/"):
        models[k] = "microsoft/TRELLIS.2-4B/" + v
args["default_pipeline_type"] = _T2_PIPELINE_MODE if _T2_PIPELINE_MODE in ("512", "1024", "1024_cascade") else "512"
args["low_vram"] = True

dino_repo = args["image_cond_model"]["args"]["model_name"]
try:
    hf_hub_download(dino_repo, "config.json")
except Exception:
    print("Using ungated DINOv3 mirror: camenduru/dinov3-vitl16-pretrain-lvd1689m")
    args["image_cond_model"]["args"]["model_name"] = "camenduru/dinov3-vitl16-pretrain-lvd1689m"

args["rembg_model"]["args"]["model_name"] = "ZhengPeng7/BiRefNet"
(cfg_p / "pipeline_t4.json").write_text(json.dumps(orig_cfg, indent=2), encoding="utf-8")

# Avoid downloading/loading 885 MB BiRefNet since input rgba_path is already alpha-masked
import trellis2.pipelines.rembg as _t2_rembg
class _NoopBiRefNet:
    def __init__(self, **_kw):
        pass
    def to(self, _d):
        return self
    def cuda(self):
        return self
    def cpu(self):
        return self
    def __call__(self, image):
        return image
_t2_rembg.BiRefNet = _NoopBiRefNet

_orig_torch_load = torch.load
def _unsafe_torch_load(*a, **kw):
    kw["weights_only"] = False
    return _orig_torch_load(*a, **kw)
torch.load = _unsafe_torch_load

from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.representations import MeshWithVoxel
import trellis2.models as _t2_models
import gc
import o_voxel

# Bypass FlexGEMM nested Triton autotune (which exhausts T4 sm_75 shared mem / hangs for >850s)
# using row-chunked cuBLAS explicit_gemm + chunked pure-PyTorch CUDA hashmap grid_sample_3d.
import trellis2.modules.sparse.conv.config as _t2_conv_cfg
_t2_conv_cfg.FLEX_GEMM_ALGO = "explicit_gemm"
import flex_gemm
flex_gemm.ops.spconv.set_algorithm(flex_gemm.ops.spconv.Algorithm.EXPLICIT_GEMM)
from flex_gemm.ops.spconv.submanifold_conv3d import SubMConv3dFunction

@staticmethod
def _chunked_explicit_conv_fwd(feats, neighbor_cache, weight, bias=None):
    assert feats.is_contiguous(), "Input features should be contiguous"
    neighbor_map = neighbor_cache["neighbor_map"]
    n_vox = feats.shape[0]
    co, kw, kh, kd, ci = weight.shape
    v_vol = kd * kh * kw
    w_mat = weight.view(co, v_vol * ci).transpose(0, 1)
    max_elems = 150_000_000  # ~300 MB fp16 temp im2col cap on 16 GB T4
    if n_vox * v_vol * ci <= max_elems:
        im2col = torch.zeros((n_vox * v_vol, ci), device=feats.device, dtype=feats.dtype)
        flat_nm = neighbor_map.reshape(-1)
        mask = flat_nm != 0xFFFFFFFF
        im2col[mask] = feats[flat_nm.long()[mask]]
        im2col = im2col.view(n_vox, v_vol * ci)
        return torch.addmm(bias, im2col, w_mat) if bias is not None else torch.mm(im2col, w_mat)
    chunk = max(4096, max_elems // (v_vol * max(ci, 1)))
    out = torch.empty((n_vox, co), device=feats.device, dtype=feats.dtype)
    for s in range(0, n_vox, chunk):
        e = min(n_vox, s + chunk)
        m = e - s
        im2col = torch.zeros((m * v_vol, ci), device=feats.device, dtype=feats.dtype)
        flat_nm = neighbor_map[s:e].reshape(-1)
        mask = flat_nm != 0xFFFFFFFF
        im2col[mask] = feats[flat_nm.long()[mask]]
        im2col = im2col.view(m, v_vol * ci)
        out[s:e] = torch.addmm(bias, im2col, w_mat) if bias is not None else torch.mm(im2col, w_mat)
    return out

SubMConv3dFunction._sparse_submanifold_conv_forward = _chunked_explicit_conv_fwd

from flex_gemm.ops.grid_sample import grid_sample_3d_torch as _gs3d_torch
import flex_gemm.ops.grid_sample as _fg_gs
import o_voxel.postprocess as _ov_post
import trellis2.representations.mesh.base as _t2_mesh_base

def _chunked_grid_sample_3d(feats, coords, shape, grid, mode="trilinear"):
    total_q = int(grid.shape[1]) if grid.dim() >= 2 else 0
    chunk_q = 524288
    if total_q <= chunk_q:
        return _gs3d_torch(feats, coords, shape, grid, mode=mode)
    outs = []
    for s in range(0, total_q, chunk_q):
        e = min(total_q, s + chunk_q)
        outs.append(_gs3d_torch(feats, coords, shape, grid[:, s:e, :], mode=mode))
    return torch.cat(outs, dim=1)

_fg_gs.grid_sample_3d = _chunked_grid_sample_3d
_ov_post.grid_sample_3d = _chunked_grid_sample_3d
_t2_mesh_base.grid_sample_3d = _chunked_grid_sample_3d
print("TRELLIS.2: using chunked explicit_gemm spconv + grid_sample_3d_torch (zero Triton autotune)", flush=True)

# Load sub-models strictly sequentially & unload after each step so peak CPU RAM < 5 GB (fits 12.7 GB Colab VM)
models_map = dict(args["models"])
Trellis2ImageTo3DPipeline.model_names_to_load = []
pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(cfg_p), config_file="pipeline_t4.json")
pipe.low_vram = True
pipe._device = torch.device("cuda")

def _load_stage(*keys):
    for k in keys:
        if k in pipe.models:
            continue
        m = _t2_models.from_pretrained(models_map[k])
        m.eval()
        if hasattr(m, "convert_to") and getattr(m, "dtype", None) == torch.bfloat16:
            m.convert_to(torch.float16)
        for p in m.parameters():
            if p.dtype == torch.bfloat16:
                p.data = p.data.half()
        for b in m.buffers():
            if b.dtype == torch.bfloat16:
                b.data = b.data.half()
        if hasattr(m, "dtype") and m.dtype == torch.bfloat16:
            m.dtype = torch.float16
        pipe.models[k] = m

def _drop_stage(*keys):
    for k in keys:
        pipe.models.pop(k, None)
    gc.collect()
    torch.cuda.empty_cache()

img = Image.open(r"{rgba_path}").convert("RGBA")
with torch.no_grad():
    _mem_stat("stage 1/6: image_cond (DINOv3)")
    img_proc = pipe.preprocess_image(img)
    torch.manual_seed({seed})
    cond_512 = pipe.get_cond([img_proc], 512)
    pipe.image_cond_model = None
    gc.collect()
    torch.cuda.empty_cache()

    _mem_stat("stage 2/6: sparse_structure")
    _load_stage("sparse_structure_flow_model", "sparse_structure_decoder")
    coords = pipe.sample_sparse_structure(cond_512, 32, 1)
    _drop_stage("sparse_structure_flow_model", "sparse_structure_decoder")

    _mem_stat("stage 3/6: shape_slat_flow_512")
    _load_stage("shape_slat_flow_model_512")
    shape_slat = pipe.sample_shape_slat(cond_512, pipe.models["shape_slat_flow_model_512"], coords)
    _drop_stage("shape_slat_flow_model_512")

    _mem_stat("stage 4/6: tex_slat_flow_512")
    _load_stage("tex_slat_flow_model_512")
    tex_slat = pipe.sample_tex_slat(cond_512, pipe.models["tex_slat_flow_model_512"], shape_slat)
    _drop_stage("tex_slat_flow_model_512")

    _mem_stat("stage 5/6: load shape_slat_decoder")
    _load_stage("shape_slat_decoder")
    _mem_stat("stage 5/6: decode_shape_slat")
    meshes, subs = pipe.decode_shape_slat(shape_slat, 512)
    _drop_stage("shape_slat_decoder")

    _mem_stat("stage 6/6: load tex_slat_decoder")
    _load_stage("tex_slat_decoder")
    _mem_stat("stage 6/6: decode_tex_slat")
    tex_voxels = pipe.decode_tex_slat(tex_slat, subs)
    _drop_stage("tex_slat_decoder")

    _mem_stat("stage 6/6: fill_holes + simplify")
    out_meshes = []
    for m, v in zip(meshes, tex_voxels):
        m.fill_holes()
        out_meshes.append(MeshWithVoxel(
            m.vertices, m.faces,
            origin=[-0.5, -0.5, -0.5],
            voxel_size=1.0 / 512,
            coords=v.coords[:, 1:],
            attrs=v.feats,
            voxel_shape=torch.Size([*v.shape, *v.spatial_shape]),
            layout=pipe.pbr_attr_layout,
        ))
    mesh = out_meshes[0]

mesh.simplify(1000000)
_mem_stat("stage 6/6: o_voxel.postprocess.to_glb")

glb = o_voxel.postprocess.to_glb(
    vertices=mesh.vertices,
    faces=mesh.faces,
    attr_volume=mesh.attrs,
    coords=mesh.coords,
    attr_layout=mesh.layout,
    voxel_size=mesh.voxel_size,
    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target={max_faces},
    texture_size=2048,
    remesh=True,
    remesh_band=1,
    remesh_project=0.1,
    verbose=True,
)
_mem_stat("stage 6/6: export raw glb")
glb.export(r"{raw_glb}", extension_webp=False)
_mem_stat("done")
print("TRELLIS.2 raw PNG PBR GLB exported:", r"{raw_glb}", flush=True)
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AgentRig TRELLIS.2 T4 runner")
    ap.add_argument("--image", required=True, help="Input reference image path")
    ap.add_argument("--out", required=True, help="Normalized output GLB path")
    ap.add_argument("--prompt", default="", help="Optional text prompt (ignored; image-conditioned)")
    ap.add_argument("--device", default="cuda", help="Target compute device")
    ap.add_argument("--t2-dir", default=str(DEFAULT_T2_DIR))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-span-m", type=float, default=20.0)
    ap.add_argument("--max-faces", type=int, default=80000)
    ap.add_argument("--pipeline", default=os.environ.get("AGENTRIG_T2_PIPELINE", "512"), choices=["512", "1024", "1024_cascade"])
    args = ap.parse_args(argv)

    t2_dir = Path(args.t2_dir).resolve()
    if not t2_dir.is_dir():
        raise SystemExit(f"TRELLIS.2 directory not found: {t2_dir}")

    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    py_exe = os.environ.get("AGENTRIG_TRELLIS2_PYTHON") or sys.executable

    with tempfile.TemporaryDirectory(prefix="agentrig_t2_") as tmp:
        tdir = Path(tmp)
        rgba_p = _ensure_rgba(Path(args.image).resolve(), tdir / "ref_rgba.png")
        cfg_dir = tdir / "cfg"
        raw_glb = tdir / "raw_pbr.glb"

        run_py = tdir / "step_trellis2.py"
        run_py.write_text(
            _TRELLIS2_CODE.format(
                t2_dir=str(t2_dir),
                cfg_dir=str(cfg_dir),
                rgba_path=str(rgba_p),
                seed=args.seed,
                max_faces=args.max_faces,
                raw_glb=str(raw_glb),
            ),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["AGENTRIG_T2_PIPELINE"] = str(args.pipeline)
        subprocess.run([py_exe, str(run_py)], cwd=str(t2_dir), env=env, check=True)

        norm_script = ROOT / "scripts" / "normalize_glb.py"
        subprocess.run(
            [
                py_exe, str(norm_script),
                "--in", str(raw_glb),
                "--out", str(out_p),
                "--target-span-m", str(args.target_span_m),
                "--max-faces", str(args.max_faces),
                "--mesh-name", "castle_main",
                "--enhance-textures",
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
