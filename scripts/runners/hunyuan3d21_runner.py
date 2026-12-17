#!/usr/bin/env python3
"""AgentRig Colab T4 runner for Hunyuan3D 2.1 (`agentrig-hunyuan3d` / local_gen3d).

Runs Hunyuan3D 2.1 Shape + Low-VRAM PBR Paint in separate subprocesses (15 GB T4 safe),
patches `basicsr`/`torchvision.transforms.functional_tensor` and optional `bpy` imports,
packs OBJ + JPG PBR maps into GLB via `trimesh.visual.material.PBRMaterial`, and
normalizes via `scripts/normalize_glb.py`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HY3D_DIR = Path(os.environ.get("AGENTRIG_HUNYUAN3D_DIR") or "/content/Hunyuan3D-2.1")


def _ensure_rgba(src_img: Path, dst_rgba: Path) -> Path:
    from PIL import Image  # type: ignore[import-not-found]

    im = Image.open(src_img)
    if im.mode == "RGBA":
        alpha = im.getchannel("A")
        lo, hi = alpha.getextrema()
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


def _patch_mesh_utils_bpy(hy3d_dir: Path) -> None:
    mu_path = hy3d_dir / "hy3dpaint" / "DifferentiableRenderer" / "mesh_utils.py"
    if not mu_path.is_file():
        return
    src = mu_path.read_text(encoding="utf-8")
    if "HAS_BPY" not in src:
        patched = src.replace(
            "import bpy",
            "try:\n    import bpy\n    HAS_BPY = True\nexcept ImportError:\n    bpy = None\n    HAS_BPY = False",
        )
        mu_path.write_text(patched, encoding="utf-8")


_SHAPE_CODE = """
import gc, os, sys, yaml, torch
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
_orig_torch_load = torch.load
def _unsafe_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    if kwargs.get("map_location") == "cpu":
        kwargs.setdefault("mmap", True)
    return _orig_torch_load(*args, **kwargs)
torch.load = _unsafe_torch_load

sys.path.insert(0, r"{hy3d_dir}/hy3dshape")
from PIL import Image
from hy3dshape.pipelines import Hunyuan3DDiTPipeline, Hunyuan3DDiTFlowMatchingPipeline
from hy3dshape.utils import instantiate_from_config

# Memory-safe sequential loader so 7.3 GB Hunyuan3D-2.1 fp16 DiT fits inside Colab's 12.7 GB CPU RAM
@classmethod
def _lowram_from_single_file(cls, ckpt_path, config_path, device="cuda", dtype=torch.float16, use_safetensors=None, **kwargs):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = instantiate_from_config(config["model"])
        model.load_state_dict(ckpt["model"], assign=True)
        ckpt.pop("model", None)
        gc.collect()
        model = model.to(device=device, dtype=dtype)

        vae = instantiate_from_config(config["vae"])
        vae.load_state_dict(ckpt["vae"], strict=False)
        ckpt.pop("vae", None)
        gc.collect()
        vae = vae.to(device=device, dtype=dtype)
    finally:
        torch.set_default_dtype(prev_dtype)

    conditioner = instantiate_from_config(config["conditioner"])
    if "conditioner" in ckpt:
        conditioner.load_state_dict(ckpt["conditioner"])
    del ckpt
    gc.collect()
    conditioner = conditioner.to(device=device, dtype=dtype)
    image_processor = instantiate_from_config(config["image_processor"])
    scheduler = instantiate_from_config(config["scheduler"])
    return cls(vae=vae, model=model, scheduler=scheduler, conditioner=conditioner, image_processor=image_processor, device=device, dtype=dtype, **kwargs)

Hunyuan3DDiTPipeline.from_single_file = _lowram_from_single_file
print("[hy3d:shape] loading Hunyuan3D-2.1 shape pipeline...", flush=True)
pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
print(f"[hy3d:shape] loaded | gpu_alloc={{torch.cuda.memory_allocated()/1e6:.0f}} MB", flush=True)
im = Image.open(r"{rgba_path}").convert("RGBA")
mesh = pipe(image=im, num_inference_steps={steps}, octree_resolution={octree_res}, mc_algo="mc")[0]
mesh.export(r"{shape_glb}")
print("Hunyuan3D-2.1 shape saved:", len(mesh.vertices), len(mesh.faces), flush=True)
"""

_PAINT_CODE = """
import sys, os, gc, time, types, torch, numpy as np, trimesh
from PIL import Image
_PT0 = time.time()
def _pstat(tag):
    vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
    print(f"[hy3d:paint] {{tag}} | dt={{time.time()-_PT0:.1f}}s | gpu_alloc={{vram_mb:.0f}} MB", flush=True)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
_orig_torch_load = torch.load
def _unsafe_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    if kwargs.get("map_location") == "cpu":
        kwargs.setdefault("mmap", True)
    return _orig_torch_load(*args, **kwargs)
torch.load = _unsafe_torch_load

# Fix basicsr import on torchvision >= 0.17 (missing torchvision.transforms.functional_tensor)
try:
    import torchvision.transforms.functional_tensor  # noqa: F401
except Exception:
    import torchvision.transforms.functional as _tvf
    _ft = types.ModuleType("torchvision.transforms.functional_tensor")
    _ft.rgb_to_grayscale = _tvf.rgb_to_grayscale
    sys.modules["torchvision.transforms.functional_tensor"] = _ft

sys.path.insert(0, r"{hy3d_dir}/hy3dshape")
sys.path.insert(0, r"{hy3d_dir}/hy3dpaint")
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
from utils.uvwrap_utils import mesh_uv_wrap

conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
conf.render_size = 1024
conf.texture_size = 2048
conf.realesrgan_ckpt_path = r"{hy3d_dir}/hy3dpaint/ckpt/RealESRGAN_x4plus.pth"
conf.multiview_cfg_path = r"{hy3d_dir}/hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
conf.custom_pipeline = r"{hy3d_dir}/hy3dpaint/hunyuanpaintpbr"

def lowvram_load(self):
    torch.cuda.empty_cache()
    from utils.multiview_utils import multiviewDiffusionNet
    self.models["multiview_model"] = multiviewDiffusionNet(self.config)
    mv = self.models["multiview_model"]
    # Keep UNet + VAE directly on cuda without Accelerate cpu offload
    # (enable_model_cpu_offload leaves vae.device='cpu' -> hy3dpaint encode_images device mismatch).
    mv.pipeline.to("cuda")
    if getattr(mv.pipeline.unet, "use_learned_text_clip", False):
        for unused_comp in ("text_encoder", "image_encoder"):
            mod = getattr(mv.pipeline, unused_comp, None)
            if mod is not None:
                mod.to("cpu")
    orig_encode_images = mv.pipeline.encode_images
    def _safe_encode_images(images):
        vae_dev = next(mv.pipeline.vae.parameters()).device
        if images.device != vae_dev:
            images = images.to(device=vae_dev)
        return orig_encode_images(images)
    mv.pipeline.encode_images = _safe_encode_images
    if hasattr(mv, "dino_v2"):
        mv.dino_v2.to("cpu")
        orig_dino_fwd = mv.dino_v2.forward
        def _dino_cpu_cuda(*a, **kw):
            mv.dino_v2.to("cuda")
            with torch.no_grad():
                out = orig_dino_fwd(*a, **kw)
            mv.dino_v2.to("cpu")
            torch.cuda.empty_cache()
            return out
        mv.dino_v2.forward = _dino_cpu_cuda
    torch.cuda.empty_cache()
    _pstat("multiview ready")

Hunyuan3DPaintPipeline.load_models = lowvram_load
pipe = Hunyuan3DPaintPipeline(conf)

os.makedirs(r"{paint_dir}", exist_ok=True)
mesh = trimesh.load(r"{shape_glb}")
if isinstance(mesh, trimesh.Scene):
    mesh = max(mesh.geometry.values(), key=lambda g: len(g.faces))
if len(mesh.faces) > {max_faces}:
    try:
        mesh = mesh.simplify_quadric_decimation(face_count={max_faces})
    except TypeError:
        mesh = mesh.simplify_quadric_decimation({max_faces})
in_obj = os.path.join(r"{paint_dir}", "shape_dec.obj")
mesh.export(in_obj)
_pstat(f"1/5 uv_wrap ({{len(mesh.faces)}} faces)")
mesh_uv = mesh_uv_wrap(trimesh.load(in_obj))
pipe.render.load_mesh(mesh=mesh_uv)

_pstat("2/5 render normals & positions")
elevs, azims, weights = pipe.view_processor.bake_view_selection(
    conf.candidate_camera_elevs,
    conf.candidate_camera_azims,
    conf.candidate_view_weights,
    conf.max_selected_view_num,
)
normals = pipe.view_processor.render_normal_multiview(elevs, azims, use_abs_coor=True)
positions = pipe.view_processor.render_position_multiview(elevs, azims)

im = Image.open(r"{rgba_path}").convert("RGBA").resize((512, 512))
bg = Image.new("RGB", im.size, (255, 255, 255))
bg.paste(im, mask=im.getchannel("A"))
_pstat("3/5 multiview PBR diffusion")
mv_pbr = pipe.models["multiview_model"](
    [bg], normals + positions, prompt="high quality", custom_view_size=conf.resolution, resize_input=True
)

del pipe.models["multiview_model"]
gc.collect()
torch.cuda.empty_cache()

def _build_super_fn(conf):
    try:
        from utils.image_super_utils import imageSuperNet
        return imageSuperNet(conf)
    except Exception as _imp_err:
        print("RealESRGAN/basicsr unavailable, using Spandrel RRDBNet:", _imp_err)
        from spandrel import ModelLoader
        desc = ModelLoader().load_from_file(conf.realesrgan_ckpt_path)
        sr_mod = desc.model.eval().cuda().half()
        sr_dtype = next(sr_mod.parameters()).dtype
        def _run_sr(pil_img):
            arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=sr_dtype)
            with torch.no_grad():
                out = sr_mod(t).clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).float().cpu().numpy()
            del t
            return Image.fromarray((out * 255.0).round().astype(np.uint8))
        return _run_sr

_pstat("4/5 super-res + bake + inpaint")
super_net = _build_super_fn(conf)
albedo_views = [super_net(v).resize((conf.render_size, conf.render_size)) for v in mv_pbr["albedo"]]
mr_views = [super_net(v).resize((conf.render_size, conf.render_size)) for v in mv_pbr["mr"]]
del super_net
gc.collect()
torch.cuda.empty_cache()

tex_alb, mask_alb = pipe.view_processor.bake_from_multiview(albedo_views, elevs, azims, weights)
tex_mr, mask_mr = pipe.view_processor.bake_from_multiview(mr_views, elevs, azims, weights)
tex_alb = pipe.view_processor.texture_inpaint(tex_alb, (mask_alb.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))
tex_mr = pipe.view_processor.texture_inpaint(tex_mr, (mask_mr.squeeze(-1).cpu().numpy() * 255).astype(np.uint8))

_pstat("5/5 save OBJ + pack GLB")

pipe.render.set_texture(tex_alb, force_set=True)
pipe.render.set_texture_mr(tex_mr)
out_obj = os.path.join(r"{paint_dir}", "textured_castle.obj")
pipe.render.save_mesh(out_obj, downsample=True)

m_obj = trimesh.load(out_obj, process=False)
if isinstance(m_obj, trimesh.Scene):
    m_obj = max(m_obj.geometry.values(), key=lambda g: len(g.faces))
alb_im = Image.open(out_obj.replace(".obj", ".jpg")).convert("RGBA")
met_arr = np.array(Image.open(out_obj.replace(".obj", "_metallic.jpg")).convert("L"))
rgh_arr = np.array(Image.open(out_obj.replace(".obj", "_roughness.jpg")).convert("L"))
if met_arr.shape != rgh_arr.shape:
    rgh_arr = np.array(Image.fromarray(rgh_arr).resize((met_arr.shape[1], met_arr.shape[0])))
mr_rgb = np.stack([np.full_like(met_arr, 255), rgh_arr, met_arr], axis=-1)
pbr_mat = trimesh.visual.material.PBRMaterial(
    name="castle_pbr",
    baseColorTexture=alb_im,
    baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
    metallicRoughnessTexture=Image.fromarray(mr_rgb),
    metallicFactor=1.0,
    roughnessFactor=1.0,
)
m_obj.visual = trimesh.visual.TextureVisuals(uv=m_obj.visual.uv, material=pbr_mat)
m_obj.export(r"{raw_glb}", file_type="glb")
print("Hunyuan3D-2.1 raw textured GLB exported:", r"{raw_glb}")
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AgentRig Hunyuan3D 2.1 runner")
    ap.add_argument("--image", required=True, help="Input reference image path")
    ap.add_argument("--out", required=True, help="Normalized output GLB path")
    ap.add_argument("--prompt", default="", help="Optional text prompt (ignored; image-conditioned)")
    ap.add_argument("--device", default="cuda", help="Target compute device")
    ap.add_argument("--hy3d-dir", default=str(DEFAULT_HY3D_DIR))
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--octree-resolution", type=int, default=256)
    ap.add_argument("--target-span-m", type=float, default=20.0)
    ap.add_argument("--max-faces", type=int, default=60000)
    args = ap.parse_args(argv)

    hy3d_dir = Path(args.hy3d_dir).resolve()
    if not hy3d_dir.is_dir():
        raise SystemExit(f"Hunyuan3D-2.1 directory not found: {hy3d_dir}")
    _patch_mesh_utils_bpy(hy3d_dir)

    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    py_exe = os.environ.get("AGENTRIG_HUNYUAN3D_PYTHON") or sys.executable

    with tempfile.TemporaryDirectory(prefix="agentrig_hy3d_") as tmp:
        tdir = Path(tmp)
        rgba_p = _ensure_rgba(Path(args.image).resolve(), tdir / "ref_rgba.png")
        shape_glb = tdir / "shape.glb"
        paint_dir = tdir / "paint"
        raw_glb = tdir / "raw_pbr.glb"

        shape_py = tdir / "step_shape.py"
        shape_py.write_text(
            _SHAPE_CODE.format(
                hy3d_dir=str(hy3d_dir),
                rgba_path=str(rgba_p),
                steps=args.steps,
                octree_res=args.octree_resolution,
                shape_glb=str(shape_glb),
            ),
            encoding="utf-8",
        )
        subprocess.run([py_exe, str(shape_py)], cwd=str(hy3d_dir), check=True)

        paint_py = tdir / "step_paint.py"
        paint_py.write_text(
            _PAINT_CODE.format(
                hy3d_dir=str(hy3d_dir),
                paint_dir=str(paint_dir),
                shape_glb=str(shape_glb),
                max_faces=args.max_faces,
                rgba_path=str(rgba_p),
                raw_glb=str(raw_glb),
            ),
            encoding="utf-8",
        )
        subprocess.run([py_exe, str(paint_py)], cwd=str(hy3d_dir), check=True)

        norm_script = ROOT / "scripts" / "normalize_glb.py"
        subprocess.run(
            [
                py_exe, str(norm_script),
                "--in", str(raw_glb),
                "--out", str(out_p),
                "--target-span-m", str(args.target_span_m),
                "--max-faces", str(args.max_faces),
                "--mesh-name", "castle_main",
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
