#!/usr/bin/env python3
"""Optimized TripoSR inference runner for CPU and single-GPU local generation.

Speeds up CPU inference & marching-cubes extraction without changing raw coordinate conventions:
- Sets OMP / MKL / OpenBLAS thread counts and torch intra-op parallelism before importing torch.
- Wraps both triplane encoding and marching-cubes extraction in `torch.inference_mode()`.
- Chooses memory-adaptive `chunk_size` (16384 when >= 8 GiB RAM, else 8192) for vectorized
  density queries, plus `--mc-resolution 256` on CPU for crisp detail cleanly under budget.
- Exports TripoSR's raw canonical mesh to `<output-dir>/0/mesh.glb` so downstream
  `hybrid_front.prepare_neural_full_glb(..., source_backend="triposr")` applies exact
  orientation normalization, Rust `agentrig-kit polish`, and PBR + normal map baking.
"""
from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from pathlib import Path


def _configure_cpu_env() -> int:
    threads = max(1, int(os.cpu_count() or 2))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    return threads


def _detect_ram_gib() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and psize > 0:
            return (pages * psize) / (1024.0 ** 3)
    except Exception:
        pass
    return 0.0


def pick_chunk_size(device: str, ram_gib: float | None = None, explicit: int | None = None) -> int:
    """Choose vectorized renderer chunk size based on host RAM & device."""
    if explicit is not None and explicit > 0:
        return int(explicit)
    if device.startswith("cuda"):
        return 8192
    gb = _detect_ram_gib() if ram_gib is None else float(ram_gib)
    return 16384 if gb >= 8.0 else 8192


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Optimized TripoSR runner for CPU & GPU")
    ap.add_argument("--triposr-dir", required=True, help="Path to TripoSR repository checkout")
    ap.add_argument("--image", required=True, help="Path to foreground reference image")
    ap.add_argument("--output-dir", required=True, help="Output directory (writes <output-dir>/0/mesh.glb)")
    ap.add_argument("--device", default="cpu", help="Torch device (e.g. cpu, cuda:0)")
    ap.add_argument("--mc-resolution", type=int, default=256, help="Marching-cubes resolution (default: 256)")
    ap.add_argument("--chunk-size", type=int, default=0, help="Renderer chunk size (0 = auto)")
    ap.add_argument("--foreground-ratio", type=float, default=0.85, help="Foreground crop ratio (default: 0.85)")
    ap.add_argument("--no-remove-bg", action="store_true", help="Skip rembg background matting")
    ap.add_argument(
        "--pretrained-model",
        default="stabilityai/TripoSR",
        help="HF repo or local checkpoint directory (default: stabilityai/TripoSR)",
    )
    return ap


def _analyze_border_bg(border_rgb_arr):
    """Estimate uniform/smooth-gradient studio background stats from sampled border RGB pixels."""
    import numpy as np

    if len(border_rgb_arr) == 0:
        return None
    border_rgb = border_rgb_arr.astype(np.float32)
    bg_rgb = np.median(border_rgb, axis=0)
    border_dists = np.linalg.norm(border_rgb - bg_rgb[None, :], axis=1)
    if float(np.mean(border_dists <= 42.0)) < 0.55:
        return None
    spread = float(np.percentile(border_dists, 75))
    bg_tol = float(np.clip(18.0 + 1.1 * spread, 22.0, 28.0))
    step_tol = 14.0
    bg_chroma = float(np.max(bg_rgb) - np.min(bg_rgb))
    return bg_rgb, bg_tol, step_tol, bg_chroma


# How far a pixel the matting model marked as solid subject may be from the backdrop colour and
# still be treated as a leftover backdrop pocket. Pale subjects sit just outside this.
_SOLID_ALPHA = 200
_POCKET_TOL_MIN, _POCKET_TOL_MAX = 4.0, 7.0
# Removing more of the solid mask than this means the "backdrop" is really a pale subject.
_MAX_POCKET_SHARE = 0.60
_MAX_SHADOW_SHARE = 0.12


def _border_mask(h: int, w: int):
    import numpy as np

    mask = np.zeros((h, w), dtype=bool)
    mask[:2, :] = mask[-2:, :] = True
    mask[:, :2] = mask[:, -2:] = True
    return mask


def _flood_fill(seeds, eligible, rgb, step_tol: float):
    """Grow `seeds` through 4-connected `eligible` pixels whose colour changes by <= step_tol.

    Works on the whole frontier at once: a per-pixel Python loop takes over a minute on a phone
    photo with a low-end laptop CPU.
    """
    import numpy as np

    h, w = eligible.shape
    # A one-pixel closed frame replaces the bounds checks.
    open_px = np.zeros((h + 2, w + 2), dtype=bool)
    open_px[1:-1, 1:-1] = eligible & ~seeds
    vis = np.zeros((h + 2, w + 2), dtype=bool)
    vis[1:-1, 1:-1] = seeds
    colour = np.zeros((h + 2, w + 2, 3), dtype=np.float32)
    colour[1:-1, 1:-1] = rgb
    flat_open, flat_vis, flat_rgb = open_px.ravel(), vis.ravel(), colour.reshape(-1, 3)
    limit = float(step_tol) ** 2
    frontier = np.flatnonzero(flat_vis)
    while frontier.size:
        reached = []
        for step in (-(w + 2), w + 2, -1, 1):
            nxt = frontier + step
            ok = flat_open[nxt]
            src, nxt = frontier[ok], nxt[ok]
            diff = flat_rgb[nxt] - flat_rgb[src]
            nxt = nxt[np.einsum("ij,ij->i", diff, diff) <= limit]
            flat_open[nxt] = False
            flat_vis[nxt] = True
            reached.append(nxt)
        frontier = np.concatenate(reached)
    return vis[1:-1, 1:-1].copy()


def _protect_solid(vis, solid, max_share: float):
    """Drop solid-subject pixels from `vis` when it would remove too much of the solid mask."""
    import numpy as np

    share = float(np.sum(vis & solid)) / float(max(1, int(np.sum(solid))))
    return (vis & ~solid) if share > max_share else vis


def _floor_shadow_mask(rgb, chroma, dist_bg, bg_rgb, backdrop, solid):
    """Neutral cast shadows on a bright studio floor (lower 40% of the frame).

    Seeds are the side borders and the backdrop already found, never the bottom edge: a pale
    subject cropped by the bottom of the photo touches that edge just as a shadow would.
    """
    import numpy as np

    h, w = chroma.shape
    y_floor = int(0.60 * h)
    eligible = (
        (chroma <= 9.0)
        & (np.min(rgb, axis=2) >= 180.0)
        & (np.max(rgb, axis=2) <= float(np.min(bg_rgb)) - 8.0)
        & (dist_bg <= 75.0)
    )
    eligible[:y_floor, :] = False
    sides = np.zeros((h, w), dtype=bool)
    sides[y_floor:, :2] = sides[y_floor:, -2:] = True
    seeds = sides & eligible
    seeds[y_floor:, :] |= backdrop[y_floor:, :]
    shadow = _flood_fill(seeds, eligible, rgb, 10.0) & eligible
    return _protect_solid(shadow, solid, _MAX_SHADOW_SHARE)


def _drop_specks(out, total_px: float) -> None:
    """Clear tiny disconnected foreground specks in place (needs scikit-image)."""
    import numpy as np

    try:
        from skimage.measure import label as _cc_label
    except ImportError:
        return
    lbl = _cc_label(out[:, :, 3] > 0, connectivity=1)
    if int(lbl.max()) <= 1:
        return
    keep = np.bincount(lbl.ravel()) >= max(16, int(0.0005 * total_px))
    keep[0] = False
    kept_mask = keep[lbl]
    if float(np.sum(kept_mask)) / total_px >= 0.03:
        out[~kept_mask, 3] = 0


def _strip_opaque_backdrop(rgba_arr):
    """No matting result to trust: flood-fill the backdrop of a fully opaque image."""
    import numpy as np

    h, w, _ = rgba_arr.shape
    alpha = rgba_arr[:, :, 3]
    border = _border_mask(h, w)
    opaque_border = border & (alpha > 32)
    if float(np.sum(opaque_border)) / float(np.sum(border)) <= 0.25:
        return rgba_arr
    out = rgba_arr.copy()
    rgb = rgba_arr[:, :, :3].astype(np.float32)
    bg_info = _analyze_border_bg(rgb[opaque_border])
    if bg_info is None:
        return out
    bg_rgb, bg_tol, step_tol, bg_chroma = bg_info
    eligible = (np.linalg.norm(rgb - bg_rgb[None, None, :], axis=2) <= bg_tol) & (alpha > 32)
    if bg_chroma <= 18.0:
        eligible &= (np.max(rgb, axis=2) - np.min(rgb, axis=2)) <= 18.0
    vis = _flood_fill(border & eligible, eligible, rgb, step_tol)
    total_px = float(h * w)
    if np.sum(vis) / total_px >= 0.08 and np.sum((alpha > 32) & ~vis) / total_px >= 0.03:
        out[vis, 3] = 0
    return out


def _clean_matted_backdrop(rgba_arr, orig_rgb):
    """Remove backdrop the matting model left behind, without overruling its solid subject.

    Soft or cleared pixels follow the ordinary backdrop tolerance. Pixels marked solid are
    removed only when they are almost exactly the backdrop colour (a pocket between an arm and a
    wand) or a small floor shadow, and never when that would take a large part of the subject.
    """
    import numpy as np

    h, w, _ = rgba_arr.shape
    total_px = float(h * w)
    out = rgba_arr.copy()
    # Drop faint matting haze (<28 alpha) that stretches resize_foreground bboxes.
    if float(np.sum(out[:, :, 3] >= 28)) / total_px >= 0.03:
        out[out[:, :, 3] < 28, 3] = 0

    rgb = np.asarray(orig_rgb, dtype=np.float32)[:, :, :3]
    border = _border_mask(h, w)
    bg_info = _analyze_border_bg(rgb[border])
    if bg_info is None:
        return out
    bg_rgb, bg_tol, step_tol, bg_chroma = bg_info
    solid = rgba_arr[:, :, 3] >= _SOLID_ALPHA
    dist_bg = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=2)
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    spread = float(np.percentile(dist_bg[border], 75))
    pocket_tol = float(np.clip(1.5 * spread, _POCKET_TOL_MIN, _POCKET_TOL_MAX))
    eligible = dist_bg <= np.where(solid, pocket_tol, bg_tol)
    neutral_bg = bg_chroma <= 18.0
    if neutral_bg:
        eligible &= chroma <= 18.0

    vis = _protect_solid(_flood_fill(border & eligible, eligible, rgb, step_tol), solid, _MAX_POCKET_SHARE)
    if neutral_bg and float(np.min(bg_rgb)) >= 210.0:
        vis |= _floor_shadow_mask(rgb, chroma, dist_bg, bg_rgb, vis, solid)
    if np.sum(vis) / total_px >= 0.08 and np.sum((out[:, :, 3] >= 28) & ~vis) / total_px >= 0.03:
        out[vis, 3] = 0

    if neutral_bg:
        alpha = out[:, :, 3]
        halo = (alpha > 0) & (alpha < 140) & (dist_bg <= 38.0) & (chroma <= 18.0)
        if float(np.sum((alpha > 0) & ~halo)) / total_px >= 0.03:
            out[halo, 3] = 0
    _drop_specks(out, total_px)
    return out


def _strip_connected_border_backdrop(rgba_arr, orig_rgb=None):
    """Remove a uniform or smooth-gradient studio backdrop attached to the image border.

    `orig_rgb` is the photo before matting; when given, `rgba_arr` carries the matting result.
    """
    if rgba_arr.ndim != 3 or rgba_arr.shape[2] != 4 or min(rgba_arr.shape[:2]) < 4:
        return rgba_arr
    if orig_rgb is not None and orig_rgb.shape[:2] == rgba_arr.shape[:2]:
        return _clean_matted_backdrop(rgba_arr, orig_rgb)
    return _strip_opaque_backdrop(rgba_arr)


def _prepare_image(image_path: Path, foreground_ratio: float, remove_bg: bool):
    import numpy as np
    from PIL import Image
    from tsr.utils import remove_background, resize_foreground

    img = Image.open(image_path)
    orig_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    has_meaningful_alpha = False
    if img.mode in ("RGBA", "LA") or ("transparency" in img.info):
        rgba = img.convert("RGBA")
        alpha = np.asarray(rgba)[:, :, 3]
        if int(alpha.min()) < 245:
            has_meaningful_alpha = True
        img = rgba
    if remove_bg and not has_meaningful_alpha:
        try:
            import rembg

            session = rembg.new_session()
            img = remove_background(img, session)
        except Exception:
            img = img.convert("RGBA")
    else:
        img = img.convert("RGBA")

    if remove_bg and not has_meaningful_alpha:
        cleaned = _strip_connected_border_backdrop(
            np.asarray(img.convert("RGBA"), dtype=np.uint8),
            orig_rgb=orig_rgb,
        )
        img = Image.fromarray(cleaned, mode="RGBA")

    img = resize_foreground(img, float(foreground_ratio))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.shape[2] == 4:
        rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    else:
        rgb = arr[:, :, :3]
    return Image.fromarray((rgb * 255.0).clip(0, 255).astype(np.uint8))


def _ensure_torchmcubes_zyx_order() -> bool:
    """Ensure `torchmcubes.marching_cubes` returns (z, y, x) order matching TripoSR's [2, 1, 0] swap.

    If a cached fallback shim returns (x, y, z) directly from `skimage.measure.marching_cubes`,
    TripoSR's `tsr/models/isosurface.py` swaps X (depth) and Z (height) before querying triplane
    colors — tipping tall subjects onto their back and painting them solid studio white.
    Returns True if a wrap was applied.
    """
    try:
        import torch
        import torchmcubes
    except Exception:
        return False

    vol = torch.zeros((8, 8, 8), dtype=torch.float32)
    vol[5:8, 2:5, 0:3] = 1.0  # axis0 ~ 6, axis1 ~ 3, axis2 ~ 1
    try:
        verts, _faces = torchmcubes.marching_cubes(vol, 0.5)
    except Exception:
        return False
    if len(verts) == 0:
        return False
    v_mean = verts.float().mean(dim=0)
    if float(v_mean[0]) <= float(v_mean[2]):
        return False

    orig_mc = torchmcubes.marching_cubes

    def _wrapped_mc(volume, thresh=0.0):
        v, f = orig_mc(volume, thresh)
        return v[..., [2, 1, 0]].contiguous(), f

    torchmcubes.marching_cubes = _wrapped_mc
    iso_mod = sys.modules.get("tsr.models.isosurface")
    if iso_mod is not None and hasattr(iso_mod, "marching_cubes"):
        setattr(iso_mod, "marching_cubes", _wrapped_mc)
    print("triposr_fast: wrapped torchmcubes.marching_cubes to return (z, y, x) vertex order", flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    threads = _configure_cpu_env()
    args = build_parser().parse_args(argv)

    triposr_dir = Path(args.triposr_dir).resolve()
    if not triposr_dir.is_dir():
        print(f"error: --triposr-dir not found: {triposr_dir}", file=sys.stderr)
        return 2
    img_path = Path(args.image).resolve()
    if not img_path.is_file():
        print(f"error: --image not found: {img_path}", file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir).resolve()
    mesh_dir = out_dir / "0"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    out_glb = mesh_dir / "mesh.glb"

    sys.path.insert(0, str(triposr_dir))
    import torch
    _ensure_torchmcubes_zyx_order()
    from tsr.system import TSR

    device = str(args.device or "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    if device == "cpu":
        try:
            torch.set_num_threads(threads)
            torch.set_num_interop_threads(max(1, min(4, threads // 2)))
        except Exception:
            pass

    chunk_size = pick_chunk_size(
        device,
        explicit=(args.chunk_size if args.chunk_size > 0 else None),
    )

    t0 = time.perf_counter()
    model_source = args.pretrained_model
    if (triposr_dir / "model.ckpt").is_file() and (triposr_dir / "config.yaml").is_file():
        model_source = str(triposr_dir)

    model = TSR.from_pretrained(
        model_source,
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(chunk_size)
    model.to(device)
    model.eval()
    load_s = time.perf_counter() - t0

    proc_img = _prepare_image(
        img_path,
        foreground_ratio=float(args.foreground_ratio),
        remove_bg=(not args.no_remove_bg),
    )

    t1 = time.perf_counter()
    with torch.inference_mode():
        scene_codes = model([proc_img], device=device)
        encode_s = time.perf_counter() - t1
        t2 = time.perf_counter()
        sig = inspect.signature(model.extract_mesh)
        kwargs: dict[str, object] = {"resolution": int(args.mc_resolution)}
        if "has_vertex_color" in sig.parameters:
            kwargs["has_vertex_color"] = True
            meshes = model.extract_mesh(scene_codes, **kwargs)
        else:
            meshes = model.extract_mesh(scene_codes, True, resolution=int(args.mc_resolution))
    mc_s = time.perf_counter() - t2

    mesh = meshes[0]
    mesh.export(str(out_glb))
    v_cnt = int(len(getattr(mesh, "vertices", ())))
    f_cnt = int(len(getattr(mesh, "faces", ())))
    print(
        f"triposr_fast: device={device} threads={threads} chunk={chunk_size} "
        f"mc={args.mc_resolution} load={load_s:.2f}s encode={encode_s:.2f}s mc_time={mc_s:.2f}s "
        f"verts={v_cnt} tris={f_cnt} -> {out_glb}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
