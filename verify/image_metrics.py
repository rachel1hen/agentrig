#!/usr/bin/env python3
"""Deterministic Image & Pixel-Regression Metrics (SSIM, PSNR, CIE Lab ΔE, Silhouette IoU).

Provides zero-LLM-cost numeric render evaluation (3d-skill / Playwright snapshot style)
using pure Python + NumPy (with pure-Python PNG decoding fallback so zero extra C deps
are required on minimal runners).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

def _find_kit_bin() -> Path | None:
    root = Path(__file__).resolve().parent.parent
    for cand in (
        os.environ.get("AGENTRIG_KIT_BIN", ""),
        str(root / "kit" / "target" / "release" / "agentrig-kit"),
        str(root / "kit" / "target" / "debug" / "agentrig-kit"),
        shutil.which("agentrig-kit") or "",
    ):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _run_rust_metrics(args: list[str]) -> dict[str, Any] | None:
    if str(os.environ.get("AGENTRIG_DISABLE_RUST_METRICS", "")).lower() in ("1", "true", "yes"):
        return None
    kit = _find_kit_bin()
    if kit is None:
        return None
    try:
        proc = subprocess.run(
            [str(kit), "metrics", *args, "--json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, dict):
                return data
    except Exception:  # noqa: BLE001
        return None
    return None


try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_png_rgb_pure(path: Path) -> tuple[int, int, list[list[tuple[int, int, int]]]]:
    """Decode standard 8-bit RGB/RGBA/Grayscale PNG without requiring Pillow."""
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path.name}: not a valid PNG")
    pos = 8
    w = h = bit_depth = color_type = 0
    idat_chunks: list[bytes] = []
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack_from(">I4s", raw, pos)
        pos += 8
        cdata = raw[pos:pos + clen]
        pos += clen + 4
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, _comp, _filt, _inter = struct.unpack(">IIBBBBB", cdata)
        elif ctype == b"IDAT":
            idat_chunks.append(cdata)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (0, 2, 4, 6):
        raise ValueError(f"{path.name}: unsupported PNG format depth={bit_depth} color={color_type}")
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    stride = w * bpp
    decomp = zlib.decompress(b"".join(idat_chunks))
    prev = bytearray(stride)
    rows: list[list[tuple[int, int, int]]] = []
    idx = 0
    for _y in range(h):
        ftype = decomp[idx]
        idx += 1
        scan = bytearray(decomp[idx:idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth(left, up, up_left)) & 0xFF
        prev = scan
        row_px: list[tuple[int, int, int]] = []
        if color_type == 2:
            for x in range(0, stride, 3):
                row_px.append((scan[x], scan[x + 1], scan[x + 2]))
        elif color_type == 6:
            for x in range(0, stride, 4):
                row_px.append((scan[x], scan[x + 1], scan[x + 2]))
        elif color_type == 0:
            for x in range(stride):
                v = scan[x]
                row_px.append((v, v, v))
        else:
            for x in range(0, stride, 2):
                v = scan[x]
                row_px.append((v, v, v))
        rows.append(row_px)
    return w, h, rows


def load_rgb_array(path: Path) -> Any:
    """Load PNG as float64 RGB array (H, W, 3) in [0, 255]. Uses PIL if present else pure PNG decoder."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        im = Image.open(path).convert("RGB")
        if np is not None:
            return np.asarray(im, dtype=np.float64)
        w, h = im.size
        px = list(im.getdata())
        return [px[r * w:(r + 1) * w] for r in range(h)]
    except Exception:  # noqa: BLE001
        w, h, rows = _decode_png_rgb_pure(path)
        if np is not None:
            return np.asarray(rows, dtype=np.float64)
        return rows


def _resize_nearest(arr: Any, target_h: int, target_w: int) -> Any:
    if np is not None and isinstance(arr, np.ndarray):
        h, w = arr.shape[:2]
        if h == target_h and w == target_w:
            return arr
        ys = np.linspace(0, h - 1, target_h).astype(np.int64)
        xs = np.linspace(0, w - 1, target_w).astype(np.int64)
        return arr[np.ix_(ys, xs)]
    h = len(arr)
    w = len(arr[0]) if h else 0
    if h == target_h and w == target_w:
        return arr
    out = []
    for y in range(target_h):
        sy = int(y * (h - 1) / max(1, target_h - 1)) if target_h > 1 else 0
        row = []
        for x in range(target_w):
            sx = int(x * (w - 1) / max(1, target_w - 1)) if target_w > 1 else 0
            row.append(arr[sy][sx])
        out.append(row)
    return out


def _rgb_to_lab_np(rgb: Any) -> Any:
    """Convert float64 RGB [0..255] array to CIE Lab (D65)."""
    s = np.clip(rgb / 255.0, 0.0, 1.0)
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883
    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return np.stack([L, a, bb], axis=-1)


def _rgb_to_lab_scalar(r8: float, g8: float, b8: float) -> tuple[float, float, float]:
    def _lin(c: float) -> float:
        c = max(0.0, min(1.0, c / 255.0))
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = _lin(r8), _lin(g8), _lin(b8)
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883
    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (903.3 * t + 16.0) / 116.0
    fx, fy, fz = _f(x), _f(y), _f(z)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def compare_arrays(arr_a: Any, arr_b: Any, *, pixel_tol: float = 12.0) -> dict[str, Any]:
    """Compute SSIM, PSNR, mean CIE Lab ΔE, silhouette IoU, and diff-pixel ratio."""
    if np is not None and isinstance(arr_a, np.ndarray) and isinstance(arr_b, np.ndarray):
        th = min(arr_a.shape[0], arr_b.shape[0])
        tw = min(arr_a.shape[1], arr_b.shape[1])
        a = _resize_nearest(arr_a, th, tw)
        b = _resize_nearest(arr_b, th, tw)

        diff = a - b
        mse = float(np.mean(diff * diff))
        psnr = 60.0 if mse < 1e-9 else min(60.0, 10.0 * math.log10((255.0 * 255.0) / mse))

        # Luminance global+block SSIM
        ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        mu_a, mu_b = float(np.mean(ya)), float(np.mean(yb))
        var_a, var_b = float(np.var(ya)), float(np.var(yb))
        cov = float(np.mean((ya - mu_a) * (yb - mu_b)))
        ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / max(
            1e-9, (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
        )
        ssim = max(0.0, min(1.0, float(ssim)))

        # Mean CIE76 ΔE
        lab_a = _rgb_to_lab_np(a)
        lab_b = _rgb_to_lab_np(b)
        delta_e = float(np.mean(np.linalg.norm(lab_a - lab_b, axis=-1)))

        # Foreground silhouette IoU using corner median background estimate
        bg_a = np.median(np.stack([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]]), axis=0)
        bg_b = np.median(np.stack([b[0, 0], b[0, -1], b[-1, 0], b[-1, -1]]), axis=0)
        fg_a = np.linalg.norm(a - bg_a, axis=-1) > 18.0
        fg_b = np.linalg.norm(b - bg_b, axis=-1) > 18.0
        union = int(np.sum(fg_a | fg_b))
        inter = int(np.sum(fg_a & fg_b))
        iou = (inter / union) if union > 0 else (1.0 if mse < 1e-6 else 0.0)

        diff_px = np.max(np.abs(diff), axis=-1) > pixel_tol
        diff_ratio = float(np.mean(diff_px))
    else:
        # Pure-Python fallback when NumPy is absent
        ha, wa = len(arr_a), len(arr_a[0]) if arr_a else 0
        hb, wb = len(arr_b), len(arr_b[0]) if arr_b else 0
        th, tw = min(ha, hb), min(wa, wb)
        a = _resize_nearest(arr_a, th, tw)
        b = _resize_nearest(arr_b, th, tw)
        n = max(1, th * tw)
        mse_sum = 0.0
        de_sum = 0.0
        diff_cnt = 0
        ya_vals: list[float] = []
        yb_vals: list[float] = []
        bg_a = a[0][0]
        bg_b = b[0][0]
        inter = union = 0
        for y in range(th):
            for x in range(tw):
                ra, ga, ba = a[y][x]
                rb, gb, bb = b[y][x]
                dr, dg, db = ra - rb, ga - gb, ba - bb
                mse_sum += (dr * dr + dg * dg + db * db) / 3.0
                if max(abs(dr), abs(dg), abs(db)) > pixel_tol:
                    diff_cnt += 1
                ya_vals.append(0.299 * ra + 0.587 * ga + 0.114 * ba)
                yb_vals.append(0.299 * rb + 0.587 * gb + 0.114 * bb)
                la = _rgb_to_lab_scalar(ra, ga, ba)
                lb = _rgb_to_lab_scalar(rb, gb, bb)
                de_sum += math.sqrt((la[0] - lb[0]) ** 2 + (la[1] - lb[1]) ** 2 + (la[2] - lb[2]) ** 2)
                fa = math.sqrt((ra - bg_a[0]) ** 2 + (ga - bg_a[1]) ** 2 + (ba - bg_a[2]) ** 2) > 18.0
                fb = math.sqrt((rb - bg_b[0]) ** 2 + (gb - bg_b[1]) ** 2 + (bb - bg_b[2]) ** 2) > 18.0
                if fa or fb:
                    union += 1
                    if fa and fb:
                        inter += 1
        mse = mse_sum / n
        psnr = 60.0 if mse < 1e-9 else min(60.0, 10.0 * math.log10((255.0 * 255.0) / mse))
        mu_a = sum(ya_vals) / n
        mu_b = sum(yb_vals) / n
        var_a = sum((v - mu_a) ** 2 for v in ya_vals) / n
        var_b = sum((v - mu_b) ** 2 for v in yb_vals) / n
        cov = sum((va - mu_a) * (vb - mu_b) for va, vb in zip(ya_vals, yb_vals)) / n
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / max(
            1e-9, (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
        )
        ssim = max(0.0, min(1.0, ssim))
        delta_e = de_sum / n
        iou = (inter / union) if union > 0 else (1.0 if mse < 1e-6 else 0.0)
        diff_ratio = diff_cnt / n

    color_sim = max(0.0, 1.0 - min(delta_e, 50.0) / 50.0)
    similarity_score = round(100.0 * (0.45 * ssim + 0.35 * iou + 0.20 * color_sim), 2)
    return {
        "ssim": round(ssim, 4),
        "psnr_db": round(psnr, 2),
        "delta_e": round(delta_e, 2),
        "silhouette_iou": round(iou, 4),
        "diff_pixel_ratio": round(diff_ratio, 4),
        "similarity_score_0_100": similarity_score,
    }


def compare_images(img_a: Path, img_b: Path, *, pixel_tol: float = 12.0) -> dict[str, Any]:
    """Compare two PNG files deterministically (Rust `agentrig-kit metrics` fast-path + Python fallback)."""
    if img_a.suffix.lower() == ".png" and img_b.suffix.lower() == ".png":
        rust_res = _run_rust_metrics(["--a", str(img_a), "--b", str(img_b), "--pixel-tol", str(pixel_tol)])
        if rust_res is not None and "ssim" in rust_res:
            return rust_res
    return compare_arrays(load_rgb_array(img_a), load_rgb_array(img_b), pixel_tol=pixel_tol)


def _crop_foreground_box(arr: Any) -> tuple[Any, float]:
    """Crop non-background subject tight box via border-median estimation; returns (cropped_arr, w_over_h)."""
    if np is not None and isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[0] >= 8 and arr.shape[1] >= 8:
        h, w = int(arr.shape[0]), int(arr.shape[1])
        border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
        bg = np.median(border, axis=0)
        diff = np.sqrt(np.sum((arr - bg[None, None, :]) ** 2, axis=2))
        mask = diff > 22.0
        ys, xs = np.where(mask)
        if len(ys) < max(16, (h * w) // 250):
            return arr, float(w) / max(1.0, float(h))
        y0, y1 = max(0, int(ys.min()) - 4), min(h, int(ys.max()) + 5)
        x0, x1 = max(0, int(xs.min()) - 4), min(w, int(xs.max()) + 5)
        ch, cw = max(1, y1 - y0), max(1, x1 - x0)
        return arr[y0:y1, x0:x1, :], float(cw) / float(ch)
    rows = arr
    h = len(rows)
    w = len(rows[0]) if h else 0
    if h < 8 or w < 8:
        return rows, float(w) / max(1.0, float(h))
    border = list(rows[0]) + list(rows[-1]) + [rows[y][0] for y in range(h)] + [rows[y][-1] for y in range(h)]
    br = sorted(p[0] for p in border)[len(border) // 2]
    bg_g = sorted(p[1] for p in border)[len(border) // 2]
    bg_b = sorted(p[2] for p in border)[len(border) // 2]
    y0, y1, x0, x1, hits = h, 0, w, 0, 0
    for y in range(h):
        for x in range(w):
            r, g, b = rows[y][x]
            if ((r - br) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2) > 484.0:
                hits += 1
                if y < y0: y0 = y
                if y + 1 > y1: y1 = y + 1
                if x < x0: x0 = x
                if x + 1 > x1: x1 = x + 1
    if hits < max(16, (h * w) // 250) or y1 <= y0 or x1 <= x0:
        return rows, float(w) / max(1.0, float(h))
    y0, y1 = max(0, y0 - 4), min(h, y1 + 4)
    x0, x1 = max(0, x0 - 4), min(w, x1 + 4)
    cropped = [rows[y][x0:x1] for y in range(y0, y1)]
    return cropped, float(x1 - x0) / max(1.0, float(y1 - y0))


def _sobel_gradient_list(arr: Any) -> list[float]:
    if np is not None and isinstance(arr, np.ndarray):
        h, w = int(arr.shape[0]), int(arr.shape[1])
        rows = arr.tolist()
    else:
        rows = arr
        h = len(rows)
        w = len(rows[0]) if h else 0
    out = [0.0] * (w * h)
    if w < 3 or h < 3:
        return out
    luma = [
        0.299 * float(rows[y][x][0]) + 0.587 * float(rows[y][x][1]) + 0.114 * float(rows[y][x][2])
        for y in range(h)
        for x in range(w)
    ]
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            tl = luma[(y - 1) * w + (x - 1)]
            tc = luma[(y - 1) * w + x]
            tr = luma[(y - 1) * w + (x + 1)]
            ml = luma[y * w + (x - 1)]
            mr = luma[y * w + (x + 1)]
            bl = luma[(y + 1) * w + (x - 1)]
            bc = luma[(y + 1) * w + x]
            br = luma[(y + 1) * w + (x + 1)]
            gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br
            gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br
            out[y * w + x] = math.sqrt(gx * gx + gy * gy)
    return out


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (math.sqrt(na) * math.sqrt(nb))))


def _head_crop_similarity(a_rs: Any, b_rs: Any, size: int) -> float:
    head_h = min(size, max(8, (size * 42) // 100))
    ha = a_rs[:head_h, :, :] if (np is not None and isinstance(a_rs, np.ndarray)) else a_rs[:head_h]
    hb = b_rs[:head_h, :, :] if (np is not None and isinstance(b_rs, np.ndarray)) else b_rs[:head_h]
    hm = compare_arrays(ha, hb, pixel_tol=18.0)
    ea = _sobel_gradient_list(ha)
    eb = _sobel_gradient_list(hb)
    head_edge = _cosine_similarity(ea, eb)
    head_col = max(0.0, 1.0 - min(float(hm.get("delta_e", 0.0)), 50.0) / 50.0)
    return max(0.0, min(1.0, 0.35 * float(hm.get("ssim", 0.0)) + 0.45 * head_edge + 0.20 * head_col))


def compare_foreground_to_reference(render_png: Path, ref_png: Path, *, size: int = 128) -> dict[str, Any]:
    """Compare foreground-cropped render against foreground-cropped reference (handles framed studio/photo refs)."""
    if render_png.suffix.lower() == ".png" and ref_png.suffix.lower() == ".png":
        rust_fg = _run_rust_metrics(["--a", str(render_png), "--b", str(ref_png), "--foreground", "--fg-size", str(size)])
        if rust_fg is not None and "fg_similarity_score_0_100" in rust_fg:
            return rust_fg
    a_raw = load_rgb_array(render_png)
    b_raw = load_rgb_array(ref_png)
    a_crop, a_ar = _crop_foreground_box(a_raw)
    b_crop, b_ar = _crop_foreground_box(b_raw)
    a_rs = _resize_nearest(a_crop, size, size)
    b_rs = _resize_nearest(b_crop, size, size)
    m = compare_arrays(a_rs, b_rs, pixel_tol=18.0)
    edge_sim = _cosine_similarity(_sobel_gradient_list(a_rs), _sobel_gradient_list(b_rs))
    head_sim = _head_crop_similarity(a_rs, b_rs, size)
    ar_ratio = min(a_ar, b_ar) / max(1e-6, max(a_ar, b_ar))
    color_sim = max(0.0, 1.0 - min(float(m.get("delta_e", 0.0)), 50.0) / 50.0)
    feature_mix = (
        0.20 * float(m.get("silhouette_iou", 0.0))
        + 0.18 * float(m.get("ssim", 0.0))
        + 0.26 * edge_sim
        + 0.10 * color_sim
        + 0.26 * head_sim
    )
    detail_gate = max(0.55, min(1.0, 0.70 + 0.30 * (0.50 * edge_sim + 0.50 * head_sim)))
    fg_score = round(100.0 * feature_mix * (0.55 + 0.45 * ar_ratio) * detail_gate, 2)
    return {
        "fg_ssim": m.get("ssim"),
        "fg_delta_e": m.get("delta_e"),
        "fg_silhouette_iou": m.get("silhouette_iou"),
        "fg_edge_similarity": round(edge_sim, 4),
        "fg_head_crop_similarity": round(head_sim, 4),
        "render_aspect_w_over_h": round(a_ar, 3),
        "ref_aspect_w_over_h": round(b_ar, 3),
        "aspect_match": round(ar_ratio, 3),
        "fg_similarity_score_0_100": fg_score,
    }


def check_pixel_regression(
    current_png: Path,
    baseline_png: Path,
    *,
    max_diff_ratio: float = 0.05,
    min_ssim: float = 0.90,
    max_delta_e: float = 8.0,
) -> dict[str, Any]:
    """Deterministic Playwright/CI pixel regression gate against a baseline render."""
    if not baseline_png.is_file():
        return {"status": "SKIPPED", "reason": f"baseline not found: {baseline_png.name}"}
    if not current_png.is_file():
        return {"status": "FAIL", "reason": f"current render missing: {current_png.name}"}
    m = compare_images(current_png, baseline_png)
    problems: list[str] = []
    if m["diff_pixel_ratio"] > max_diff_ratio:
        problems.append(f"diff_pixel_ratio {m['diff_pixel_ratio']:.3f} > {max_diff_ratio:.3f}")
    if m["ssim"] < min_ssim:
        problems.append(f"ssim {m['ssim']:.4f} < {min_ssim:.4f}")
    if m["delta_e"] > max_delta_e:
        problems.append(f"delta_e {m['delta_e']:.2f} > {max_delta_e:.2f}")
    return {
        "status": "FAIL" if problems else "PASS",
        "metrics": m,
        "problems": problems,
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Deterministic SSIM / PSNR / ΔE / Silhouette IoU comparator.")
    ap.add_argument("current", help="Current PNG path")
    ap.add_argument("baseline", help="Baseline or reference PNG path")
    ap.add_argument("--gate", action="store_true", help="Exit 1 on pixel regression")
    ap.add_argument("--max-diff-ratio", type=float, default=0.05)
    ap.add_argument("--min-ssim", type=float, default=0.90)
    ap.add_argument("--max-delta-e", type=float, default=8.0)
    args = ap.parse_args(argv)
    if args.gate:
        res = check_pixel_regression(
            Path(args.current), Path(args.baseline),
            max_diff_ratio=args.max_diff_ratio, min_ssim=args.min_ssim, max_delta_e=args.max_delta_e,
        )
        print(json.dumps(res, indent=2))
        return 1 if res["status"] == "FAIL" else 0
    print(json.dumps(compare_images(Path(args.current), Path(args.baseline)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
