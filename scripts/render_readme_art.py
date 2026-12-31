#!/usr/bin/env python3
"""
Generate BoneDry's cohesive retina dark-obsidian OpenMono editorial
illustration suite from fresh zero-warning BoneDry renders (`/tmp/bd_art_src/`).

Small-screen-first taller proportions:
- Logical width `1280px` (output `1920px` crisp retina, 2x supersampled internally)
- Balanced taller aspect ratios (`~0.95:1` to `1.30:1`) so typography and renders
  stay large, breathable, and effortlessly readable on mobile and GitHub READMEs.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC = Path("/tmp/bd_art_src")
ASSETS = ROOT / "assets"

FONT_CANDIDATES = [
    Path("/tmp/openmono/extracted/OpenMono-1.001/ttf"),
    ROOT / "web" / "fonts",
]
FONT_DIR = next(
    (p for p in FONT_CANDIDATES if (p / "OpenMono-Bold.ttf").exists() or (p / "OpenMono-Bold.woff2").exists()),
    FONT_CANDIDATES[0],
)

SS = 2
OUT_W = 1920
LW = 1280

# Swiss-Obsidian Technical Palette (shared with bench/render_benchmark_chart.py)
BG = (6, 6, 7)
SURFACE_1 = (11, 11, 13)
SURFACE_2 = (16, 16, 19)
VIEW_BG = (12, 13, 16)
VIEW_GRID = (30, 33, 41)
BORDER = (32, 33, 38)
BORDER_HI = (62, 65, 74)
DOT_COL = (22, 23, 27)
CHIP_BG = (20, 21, 25)

TEXT_HI = (244, 245, 247)
TEXT_MID = (176, 180, 190)
TEXT_DIM = (118, 123, 134)

SIG_MINT = (112, 218, 140)
SIG_AMBER = (240, 170, 76)
SIG_BLUE = (96, 178, 246)
SIG_RED = (238, 88, 82)
SIG_PURPLE = (182, 136, 250)


def s(v: float) -> int:
    return int(round(v * SS))


_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(weight: str, sz: float) -> ImageFont.FreeTypeFont:
    key = (weight, s(sz))
    if key not in _FONT_CACHE:
        for ext in (".ttf", ".woff2"):
            cand = FONT_DIR / f"OpenMono-{weight}{ext}"
            if cand.exists():
                _FONT_CACHE[key] = ImageFont.truetype(str(cand), s(sz))
                break
        else:
            fallback = FONT_DIR / "OpenMono-Bold.woff2"
            _FONT_CACHE[key] = ImageFont.truetype(str(fallback), s(sz))
    return _FONT_CACHE[key]


def make_canvas(lw: int, lh: int) -> Image.Image:
    w, h = s(lw), s(lh)
    arr = np.full((h, w, 3), BG, dtype=np.uint8)
    step, off = s(32), s(16)
    arr[off::step, off::step] = DOT_COL
    arr[off + 1 :: step, off::step] = DOT_COL
    arr[off::step, off + 1 :: step] = DOT_COL
    img = Image.fromarray(arr, "RGB").convert("RGBA")
    d = ImageDraw.Draw(img)
    m, t = s(22), s(12)
    for cx, cy, sx, sy in [(m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)]:
        d.line([(cx, cy), (cx + sx * t, cy)], fill=(*BORDER_HI, 195), width=SS)
        d.line([(cx, cy), (cx, cy + sy * t)], fill=(*BORDER_HI, 195), width=SS)
    return img


def draw_panel(
    img: Image.Image,
    lbox: tuple[float, float, float, float],
    fill=SURFACE_1,
    outline=BORDER,
    radius: float = 12,
    ticks: bool = False,
    accent_top=None,
) -> None:
    x0, y0, x1, y1 = [s(v) for v in lbox]
    r = s(radius)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=(*fill, 255), outline=(*outline, 255), width=SS)
    sheen = accent_top if accent_top else BORDER_HI
    d.line([(x0 + r, y0 + SS), (x1 - r, y0 + SS)], fill=(*sheen, 165), width=SS)
    if ticks:
        tc = (*BORDER_HI, 150)
        for px, py in [(x0 + s(15), y0 + s(15)), (x1 - s(15), y0 + s(15))]:
            d.line([(px - s(4), py), (px + s(4), py)], fill=tc, width=SS)
            d.line([(px, py - s(4)), (px, py + s(4))], fill=tc, width=SS)
    img.alpha_composite(ov)


def draw_tag(
    img: Image.Image,
    lx: float,
    ly: float,
    text: str,
    bg=CHIP_BG,
    fg=TEXT_MID,
    fnt=None,
    pad_x: float = 12,
    pad_y: float = 6,
    outline=BORDER,
    right_align: bool = False,
) -> float:
    fnt = fnt or font("SemiBold", 13)
    px, py = s(pad_x), s(pad_y)
    d = ImageDraw.Draw(img)
    bb = d.textbbox((0, 0), text, font=fnt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    w, h = tw + px * 2, th + py * 2
    x = s(lx) - w if right_align else s(lx)
    y = s(ly)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle(
        [x, y, x + w, y + h],
        radius=s(6),
        fill=(*bg, 255),
        outline=(*outline, 255) if outline else None,
        width=SS if outline else 0,
    )
    img.alpha_composite(ov)
    d = ImageDraw.Draw(img)
    d.text((x + px - bb[0], y + py - bb[1]), text, font=fnt, fill=(*fg, 255))
    return (x + w) / SS


def text_l(draw: ImageDraw.ImageDraw, lx: float, ly: float, text: str, fnt, fill) -> None:
    bb = draw.textbbox((0, 0), text, font=fnt)
    draw.text((s(lx) - bb[0], s(ly) - bb[1]), text, font=fnt, fill=(*fill, 255))


def text_r(draw: ImageDraw.ImageDraw, rx: float, ly: float, text: str, fnt, fill) -> None:
    bb = draw.textbbox((0, 0), text, font=fnt)
    tw = bb[2] - bb[0]
    draw.text((s(rx) - tw - bb[0], s(ly) - bb[1]), text, font=fnt, fill=(*fill, 255))


def draw_dot_title(img: Image.Image, lx: float, ly: float, dot_col, title: str, sz: float = 19.5) -> None:
    d = ImageDraw.Draw(img)
    dsz = s(9)
    dy = s(ly + sz * 0.28)
    d.rounded_rectangle([s(lx), dy, s(lx) + dsz, dy + dsz], radius=s(2.5), fill=(*dot_col, 255))
    text_l(d, lx + 18, ly, title, font("Bold", sz), TEXT_HI)


def extract_cell(
    strip_path: Path,
    cell_idx: int,
    cols: int = 4,
    rows: int = 2,
    sub_crop: tuple[float, float, float, float] | None = None,
) -> Image.Image:
    im = Image.open(strip_path).convert("RGB")
    cw = im.width // cols
    ch = im.height // rows
    c = cell_idx % cols
    r = cell_idx // cols
    cell = im.crop((c * cw + 2, r * ch + 2, (c + 1) * cw - 2, (r + 1) * ch - 2))
    if sub_crop is not None:
        w, h = cell.size
        cell = cell.crop(
            (
                int(round(w * sub_crop[0])),
                int(round(h * sub_crop[1])),
                int(round(w * sub_crop[2])),
                int(round(h * sub_crop[3])),
            )
        )
    return cell


def dark_studio_relight(
    cell: Image.Image,
    is_2d: bool = False,
    tint_bg=VIEW_BG,
    tint_grid=VIEW_GRID,
    crop_pad: float = 0.20,
    aspect: float | None = None,
    erase_hud: bool = True,
) -> Image.Image:
    """Convert a light-canvas BoneDry contact-sheet cell into a crisp obsidian-studio render."""
    arr = np.array(cell, dtype=np.float32)
    h, w, _ = arr.shape

    if erase_hud:
        bg_sample = np.median(arr[4 : min(18, h), max(0, w // 2 - 20) : min(w, w // 2 + 20)].reshape(-1, 3), axis=0)
        if np.mean(bg_sample) < 210.0:
            bg_sample = np.array([242.0, 245.0, 249.0], dtype=np.float32)
        hud_w = min(w, 88 if is_2d else 76)
        hud_h = min(h, 24 if is_2d else 20)
        arr[0:hud_h, 0:hud_w] = bg_sample
        hit_w = min(w, 42)
        hit_h = min(h, 20)
        tr_patch = arr[0:hit_h, w - hit_w : w]
        is_red_stamp = (tr_patch[:, :, 0] > 160) & (tr_patch[:, :, 1] < 90) & (tr_patch[:, :, 2] < 90)
        if np.any(is_red_stamp):
            arr[0:hit_h, w - hit_w : w] = bg_sample

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    sat = maxc - minc
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # Cool-neutral light canvas + grid (protects warm cream/golden smear fans where r > b + 4)
    cool_neutral = b >= (r - 2.0)
    cand = (lum > 196.0) & (sat < 26.0) & cool_neutral
    if is_2d:
        ground_rows = np.where((np.mean((lum > 70) & (lum < 155) & (sat < 18), axis=1)) > 0.62)[0]
    else:
        ground_rows = np.array([], dtype=int)

    bg_mask = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if cand[0, x]:
            bg_mask[0, x] = True
            q.append((0, x))
        if cand[h - 1, x]:
            bg_mask[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if cand[y, 0]:
            bg_mask[y, 0] = True
            q.append((y, 0))
        if cand[y, w - 1]:
            bg_mask[y, w - 1] = True
            q.append((y, w - 1))

    pure_bg = (lum > 235.0) & (sat < 12.0) & (b >= r - 1.0)
    ys, xs = np.where(pure_bg & ~bg_mask)
    for y, x in zip(ys.tolist(), xs.tolist()):
        bg_mask[y, x] = True
        q.append((y, x))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg_mask[ny, nx] and cand[ny, nx]:
                bg_mask[ny, nx] = True
                q.append((ny, nx))

    bg_lum_ref = float(np.percentile(lum[bg_mask], 88)) if np.any(bg_mask) else 242.0
    grid_strength = np.clip((bg_lum_ref - lum) / 22.0, 0.0, 1.0)
    dark_bg = np.empty_like(arr)
    for c_i in range(3):
        dark_bg[:, :, c_i] = tint_bg[c_i] + grid_strength * (tint_grid[c_i] - tint_bg[c_i])

    out = arr.copy()
    out[bg_mask] = dark_bg[bg_mask]

    for gy in ground_rows:
        row_is_line = (lum[gy] > 70) & (lum[gy] < 165) & (sat[gy] < 20) & ~bg_mask[gy]
        out[gy, row_is_line] = np.array([58.0, 62.0, 74.0])

    # 2-pass anti-aliased edge de-fringing
    cur_bg = bg_mask.copy()
    for pass_i in range(2):
        padded = np.pad(cur_bg, 1, mode="constant", constant_values=False)
        adj_bg = (
            padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
        ) & ~cur_bg
        lum_thresh = 108.0 if pass_i == 0 else 150.0
        fringe = adj_bg & (lum > lum_thresh) & (sat < 48.0) & (b >= r - 6.0)
        if not np.any(fringe):
            break
        alpha = np.clip((bg_lum_ref - lum[fringe]) / 140.0, 0.0, 1.0)[:, None]
        if pass_i == 0:
            fg_dark = np.clip((arr[fringe] - (1.0 - alpha) * bg_lum_ref) / np.maximum(alpha, 0.18), 0.0, 220.0)
            out[fringe] = alpha * fg_dark + (1.0 - alpha) * dark_bg[fringe]
        else:
            out[fringe] = 0.65 * out[fringe] + 0.35 * dark_bg[fringe]
        cur_bg = cur_bg | fringe

    fg = ~bg_mask
    for gy in ground_rows:
        fg[gy] = False
    if np.any(fg):
        out[fg] = np.clip(out[fg] * 1.05, 0.0, 255.0)

    if crop_pad is not None and np.any(fg):
        fy, fx = np.where(fg)
        y0, y1 = int(fy.min()), int(fy.max()) + 1
        x0, x1 = int(fx.min()), int(fx.max()) + 1
        bw, bh = max(32, x1 - x0), max(32, y1 - y0)
        pad_x = int(round(bw * crop_pad))
        pad_y = int(round(bh * crop_pad))
        cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        cx1, cy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)

        if aspect is not None:
            cw_now = cx1 - cx0
            ch_now = cy1 - cy0
            if cw_now / max(1, ch_now) < aspect:
                need_w = min(w, int(round(ch_now * aspect)))
                mid_x = (cx0 + cx1) // 2
                cx0 = max(0, mid_x - need_w // 2)
                cx1 = min(w, cx0 + need_w)
                if cx1 - cx0 < need_w:
                    cx0 = max(0, cx1 - need_w)
            else:
                need_h = min(h, int(round(cw_now / aspect)))
                mid_y = (cy0 + cy1) // 2
                cy0 = max(0, mid_y - need_h // 2)
                cy1 = min(h, cy0 + need_h)
                if cy1 - cy0 < need_h:
                    cy0 = max(0, cy1 - need_h)

        out = out[cy0:cy1, cx0:cx1]

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def paste_viewport(
    canvas: Image.Image,
    lbox: tuple[float, float, float, float],
    render_img: Image.Image,
    radius: float = 9,
    outline=BORDER,
    stamp: str | None = None,
    stamp_col=TEXT_MID,
    stamp_bg=(14, 15, 19),
    right_stamp: tuple[str, tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]] | None = None,
    cover: bool = True,
    pad_bg=VIEW_BG,
) -> None:
    x0, y0, x1, y1 = [s(v) for v in lbox]
    tw, th = x1 - x0, y1 - y0
    src_ar = render_img.width / max(1, render_img.height)
    dst_ar = tw / max(1, th)

    if cover:
        if src_ar > dst_ar:
            nh = th
            nw = int(round(th * src_ar))
        else:
            nw = tw
            nh = int(round(tw / src_ar))
        resized = render_img.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = (nw - tw) // 2
        oy = (nh - th) // 2
        filled = resized.crop((ox, oy, ox + tw, oy + th)).convert("RGBA")
    else:
        if src_ar > dst_ar:
            nw = tw
            nh = int(round(tw / src_ar))
        else:
            nh = th
            nw = int(round(th * src_ar))
        resized = render_img.resize((nw, nh), Image.Resampling.LANCZOS)
        filled = Image.new("RGBA", (tw, th), (*pad_bg, 255))
        filled.paste(resized.convert("RGBA"), ((tw - nw) // 2, (th - nh) // 2))

    mask = Image.new("L", (tw, th), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, tw - 1, th - 1], radius=s(radius), fill=255)
    clipped = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    clipped.paste(filled, (0, 0), mask)
    canvas.alpha_composite(clipped, (x0, y0))

    ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.rounded_rectangle([x0, y0, x1, y1], radius=s(radius), fill=None, outline=(*outline, 255), width=SS)
    canvas.alpha_composite(ov)

    if stamp:
        draw_tag(
            canvas,
            lbox[0] + 13,
            lbox[1] + 13,
            stamp,
            bg=stamp_bg,
            fg=stamp_col,
            fnt=font("SemiBold", 12.5),
            pad_x=10,
            pad_y=5,
            outline=BORDER_HI,
        )
    if right_stamp:
        rtxt, rbg, rfg, rol = right_stamp
        draw_tag(
            canvas,
            lbox[2] - 13,
            lbox[1] + 13,
            rtxt,
            bg=rbg,
            fg=rfg,
            fnt=font("Bold", 12),
            pad_x=10,
            pad_y=5,
            outline=rol,
            right_align=True,
        )


def save_retina(img: Image.Image, out_path: Path, lw: int, lh: int) -> None:
    th = int(round(lh * (OUT_W / float(lw))))
    final = img.convert("RGB").resize((OUT_W, th), Image.Resampling.LANCZOS)
    final.save(out_path, optimize=True)
    print(f"Saved {out_path.relative_to(ROOT)} ({OUT_W}x{th}, ratio {OUT_W/th:.2f}:1)")


def draw_logo_mark(img: Image.Image, lx: float, ly: float) -> None:
    d = ImageDraw.Draw(img)
    pts = [(lx, ly + 20), (lx + 26, ly + 6), (lx + 54, ly + 19), (lx + 80, ly + 7)]
    for i in range(len(pts) - 1):
        d.line([(s(pts[i][0]), s(pts[i][1])), (s(pts[i + 1][0]), s(pts[i + 1][1]))], fill=(*TEXT_HI, 235), width=s(2.6))
    cols = [SIG_AMBER, TEXT_HI, TEXT_HI, SIG_MINT]
    for (px, py), c in zip(pts, cols):
        r = s(5.2)
        d.ellipse([s(px) - r, s(py) - r, s(px) + r, s(py) + r], fill=(*BG, 255), outline=(*c, 255), width=s(2.4))


def draw_header(
    img: Image.Image,
    kicker: str,
    kicker_col,
    kicker_ol,
    title: str,
    subtitle: str,
    right_note: str | None = None,
) -> None:
    draw_tag(img, 54, 42, kicker, fg=kicker_col, outline=kicker_ol, fnt=font("Bold", 12.5), pad_x=12, pad_y=6)
    d = ImageDraw.Draw(img)
    if right_note:
        text_r(d, LW - 54, 48, right_note, font("Medium", 13), TEXT_DIM)
    text_l(d, 54, 92, title, font("Bold", 32), TEXT_HI)
    text_l(d, 54, 138, subtitle, font("Regular", 15.5), TEXT_MID)


# =============================================================================
# 1. HERO BANNER (1280 x 1160 — Bold 2x2 Showcase!)
# =============================================================================
def build_hero():
    lw, lh = LW, 1160
    img = make_canvas(lw, lh)
    d = ImageDraw.Draw(img)

    text_l(d, 54, 44, "BONEDRY", font("ExtraBold", 44), TEXT_HI)
    draw_logo_mark(img, 282, 54)
    d = ImageDraw.Draw(img)
    text_l(d, 54, 102, "Headless 3D & 2D Rigging, Kinematics, Cloth & Animation Engine", font("Bold", 21), TEXT_HI)
    text_l(d, 54, 134, "Pure-Rust Native + WASM  ·  Z-up 3D & Y-up 2D  ·  Zero GPU  ·  4-Tool MCP", font("Regular", 14.5), TEXT_MID)

    pills = [
        ("22/22 0-WARN", (16, 28, 21), SIG_MINT, (40, 88, 56)),
        ("981-TOK SPEC", CHIP_BG, SIG_AMBER, BORDER_HI),
        ("693 KB WASM GZ", CHIP_BG, TEXT_HI, BORDER_HI),
        ("1.5 MB NATIVE", TEXT_HI, BG, TEXT_HI),
    ]
    cur_r = float(lw - 54)
    for txt, bg, fg, ol in pills:
        f = font("Bold", 12.5)
        bb = d.textbbox((0, 0), txt, font=f)
        pw = (bb[2] - bb[0]) / SS + 22
        cur_r -= pw
        draw_tag(img, cur_r, 52, txt, bg=bg, fg=fg, fnt=f, pad_x=11, pad_y=6, outline=ol)
        cur_r -= 10

    d = ImageDraw.Draw(img)
    d.line([(s(54), s(170)), (s(lw - 54), s(170))], fill=(*BORDER, 255), width=SS)

    cw = (lw - 108 - 22) / 2.0
    ch = 428
    vp_h = 312
    ar = (cw - 32) / vp_h

    cards = [
        (
            0, 0,
            "Mechanical & Robotics",
            "0.00 m err",
            SIG_AMBER,
            "Forma 2:1 gearbox · XPBD loops, gears & SDLS IK",
            dark_studio_relight(extract_cell(SRC / "forma_gearbox.png", 1), is_2d=False, crop_pad=0.22, aspect=ar),
            BORDER,
            None,
            True,
        ),
        (
            1, 0,
            "3D Combat, Weapons & Cloth",
            "0 foot slide",
            SIG_MINT,
            "Two-hand IK · blade smear fan · XPBD cape & hair",
            dark_studio_relight(extract_cell(SRC / "gamedev_3d_knight_equipped.png", 3), is_2d=False, crop_pad=0.20, aspect=ar),
            BORDER,
            None,
            True,
        ),
        (
            0, 1,
            "2D Physics, IK & Synced Duels",
            "Spine + Godot2D",
            SIG_BLUE,
            "SVG vectors · 2D XPBD cloth · hitbox-synced ragdoll",
            dark_studio_relight(extract_cell(SRC / "gamedev_2d_duel_pair.png", 2), is_2d=True, crop_pad=0.24, aspect=ar),
            BORDER,
            None,
            True,
        ),
        (
            1, 1,
            "Swept CCD & External Judge",
            "11/11 Blender",
            SIG_RED,
            "Rotational CA guard · zero-warning --strict gate",
            dark_studio_relight(
                extract_cell(SRC / "swept_ccd.png", 4),
                is_2d=False,
                tint_bg=(20, 11, 13),
                tint_grid=(46, 24, 28),
                crop_pad=0.24,
                aspect=ar,
            ),
            (72, 32, 34),
            ("SWEPT HIT", (38, 14, 16), SIG_RED, (112, 42, 46)),
            True,
        ),
    ]
    for ci, ri, title, stat, col, desc, frame, ol, rstamp, cov in cards:
        x0 = 54 + ci * (cw + 22)
        y0 = 194 + ri * (ch + 20)
        draw_panel(img, (x0, y0, x0 + cw, y0 + ch), fill=SURFACE_1, outline=ol, ticks=True, accent_top=col if (ci == 1 and ri == 1) else None)
        paste_viewport(img, (x0 + 16, y0 + 16, x0 + cw - 16, y0 + 16 + vp_h), frame, radius=8, outline=ol, right_stamp=rstamp, cover=cov)
        draw_dot_title(img, x0 + 20, y0 + 346, col, title, sz=18.5)
        d = ImageDraw.Draw(img)
        text_r(d, x0 + cw - 20, y0 + 350, stat, font("Bold", 13.5), col)
        text_l(d, x0 + 20, y0 + 382, desc, font("Regular", 14.5), TEXT_MID)

    tags = ["CLI + MCP", ".GLB", ".MJCF", ".URDF", ".USDA", ".UE5", ".GODOT 3D/2D", ".UNITY 3D/2D", ".SPINE", ".PUFFER"]
    tx = 54.0
    for ti, t in enumerate(tags):
        tx = draw_tag(img, tx, 1094, t, bg=CHIP_BG, fg=TEXT_HI if ti == 0 else TEXT_MID, fnt=font("SemiBold", 12), pad_x=10, pad_y=6) + 8

    save_retina(img, ASSETS / "readme_hero.png", lw, lh)


# =============================================================================
# 2. KINEMATICS (1280 x 1060 — 2 big top cards + full-width 2-frame piston below)
# =============================================================================
def build_kinematics():
    lw, lh = LW, 1060
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "MECHANICAL & ROBOTICS  //  RH Z-UP METERS",
        SIG_AMBER,
        (78, 56, 28),
        "Mechanical & Robotics Solvers",
        "Exact Blow & Binstock inertia  ·  Müller (2020) XPBD  ·  Buss & Kim SDLS Jacobian IK",
        "1.6e-5 m LOOP RESIDUAL",
    )

    cw = (lw - 108 - 22) / 2.0
    top_h = 412
    ar_top = (cw - 32) / 302.0
    top_cards = [
        (
            "Closed-Loop 4-Bar Linkage",
            "Müller XPBD · 1.6e-5 m residual · 0-warn loop",
            SIG_MINT,
            dark_studio_relight(extract_cell(SRC / "four_bar.png", 2), is_2d=False, crop_pad=0.22, aspect=ar_top),
            "t=0.57s",
        ),
        (
            "SDLS 3-DOF Robot Arm",
            "SVD null-space IK · < 1e-4 m tip · GJK/EPA guard",
            SIG_BLUE,
            dark_studio_relight(extract_cell(SRC / "ik_robot_arm.png", 3), is_2d=False, crop_pad=0.22, aspect=ar_top),
            "t=0.86s",
        ),
    ]
    for i, (title, sub, col, frame, ts) in enumerate(top_cards):
        x0 = 54 + i * (cw + 22)
        draw_panel(img, (x0, 186, x0 + cw, 186 + top_h), fill=SURFACE_1, outline=BORDER, ticks=True)
        paste_viewport(img, (x0 + 16, 202, x0 + cw - 16, 504), frame, radius=8, stamp=ts, stamp_col=col)
        draw_dot_title(img, x0 + 20, 522, col, title, sz=19)
        d = ImageDraw.Draw(img)
        text_l(d, x0 + 20, 556, sub, font("Regular", 14.5), TEXT_MID)

    # Bottom full-width 2-step Hydraulic Piston Boom panel
    by0, by1 = 620, 1010
    draw_panel(img, (54, by0, lw - 54, by1), fill=SURFACE_1, outline=BORDER, ticks=True)
    fw = (lw - 108 - 32 - 16) / 2.0
    ar_bot = fw / 276.0
    p_frames = [
        (dark_studio_relight(extract_cell(SRC / "piston_boom.png", 0), is_2d=False, crop_pad=0.22, aspect=ar_bot), "t=0.00s extended"),
        (dark_studio_relight(extract_cell(SRC / "piston_boom.png", 4), is_2d=False, crop_pad=0.22, aspect=ar_bot), "t=1.14s compressed"),
    ]
    for fi, (fr, ts) in enumerate(p_frames):
        fx0 = 70 + fi * (fw + 16)
        paste_viewport(img, (fx0, by0 + 16, fx0 + fw, by0 + 292), fr, radius=8, stamp=ts, stamp_col=SIG_AMBER if fi == 0 else TEXT_MID)
    draw_dot_title(img, 74, by0 + 312, SIG_AMBER, "Hydraulic Piston Boom", sz=19.5)
    d = ImageDraw.Draw(img)
    text_l(d, 74, by0 + 346, "Coaxial telescoping stroke bounds · exact solid inertia · zero cylinder penetration", font("Regular", 14.5), TEXT_MID)
    text_r(d, lw - 74, by0 + 316, "SLIDER + HINGE XPBD", font("SemiBold", 13), SIG_AMBER)

    save_retina(img, ASSETS / "readme_kinematics.png", lw, lh)


# =============================================================================
# 3. ORGANIC SKINNING, QUADRUPED GALLOP & FOLIAGE (1280 x 1240 — 3 stacked strips!)
# =============================================================================
def build_organic():
    lw, lh = LW, 1240
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "ORGANIC RIGGING  //  GVB + CoR + QUADRUPED + BOTANICAL",
        SIG_MINT,
        (40, 88, 56),
        "Organic Skinning, Quadruped Gaits & Foliage",
        "Geodesic Voxel Binding · Le & Hodgins CoR · C² Surveyor-Wheel & 15-Link Gallop",
        "0.00 m/s FOOT SLIDE",
    )

    rows = [
        (
            "GVB + CoR Biped Walk",
            "C² quintic Hermite swing · zero joint volume collapse · locked stance feet",
            "0.00 m/s slide",
            SIG_MINT,
            [
                (extract_cell(SRC / "biped_walk.png", 0), "t=0.00s"),
                (extract_cell(SRC / "biped_walk.png", 3), "t=0.22s"),
                (extract_cell(SRC / "biped_walk.png", 6), "t=0.44s"),
            ],
        ),
        (
            "15-Link Quadruped Gallop",
            "Rotary gallop · 4-leg 2-bone IK · spine pitch + tail counter-balance",
            "4-leg 2-bone IK",
            SIG_AMBER,
            [
                (extract_cell(SRC / "gamedev_3d_quadruped_gallop.png", 1), "t=0.08s"),
                (extract_cell(SRC / "gamedev_3d_quadruped_gallop.png", 4), "t=0.31s"),
                (extract_cell(SRC / "gamedev_3d_quadruped_gallop.png", 6), "t=0.46s"),
            ],
        ),
        (
            "RootCause Oak Wind Sway",
            "Cantilever multi-harmonic gust oscillation · seamless zero-warning loop",
            "0-warn loop",
            SIG_BLUE,
            [
                (extract_cell(SRC / "rootcause_oak_wind.png", 0), "t=0.00s"),
                (extract_cell(SRC / "rootcause_oak_wind.png", 3), "t=0.86s"),
                (extract_cell(SRC / "rootcause_oak_wind.png", 6), "t=1.71s"),
            ],
        ),
    ]

    rh = 324
    fw = (lw - 108 - 32 - 2 * 14) / 3.0
    vp_h = 222
    ar = fw / vp_h
    for ri, (title, sub, stat, col, frames) in enumerate(rows):
        y0 = 186 + ri * (rh + 20)
        draw_panel(img, (54, y0, lw - 54, y0 + rh), fill=SURFACE_1, outline=BORDER, ticks=True)
        for fi, (raw_cell, ts) in enumerate(frames):
            fx0 = 70 + fi * (fw + 14)
            fr = dark_studio_relight(raw_cell, is_2d=False, crop_pad=0.18, aspect=ar)
            paste_viewport(img, (fx0, y0 + 16, fx0 + fw, y0 + 16 + vp_h), fr, radius=8, stamp=ts, stamp_col=col if fi == 1 else TEXT_MID)
        draw_dot_title(img, 74, y0 + 252, col, title, sz=19)
        d = ImageDraw.Draw(img)
        text_r(d, lw - 74, y0 + 256, stat, font("Bold", 13.5), col)
        text_l(d, 74, y0 + 284, sub, font("Regular", 14.5), TEXT_MID)

    save_retina(img, ASSETS / "readme_organic.png", lw, lh)


# =============================================================================
# 4. 3D & 2D XPBD CLOTHING & HAIR PHYSICS (1280 x 1140 — Stacked 3D + 2D rows!)
# =============================================================================
def build_cloth_physics():
    lw, lh = LW, 1140
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "XPBD GARMENTS  //  3D & 2D CLOTH + HAIR",
        SIG_RED,
        (76, 34, 38),
        "3D & 2D XPBD Clothing & Hair Physics",
        "cloth_cape, cloth_skirt, cloth_panel & cloth_hair with gusts & capsule collisions.",
        "PERIODIC LOOP WARM-UP",
    )

    fw = (lw - 108 - 32 - 2 * 14) / 3.0
    vp_h = 312
    ar = fw / vp_h

    # Row 1: 3D Cloth & Hair
    y0 = 186
    draw_panel(img, (54, y0, lw - 54, y0 + 412), fill=SURFACE_1, outline=BORDER, ticks=True)
    frames_3d = [
        (dark_studio_relight(extract_cell(SRC / "3d_biped_cloth_cape.png", 1), is_2d=False, crop_pad=0.18, aspect=ar), "cape t=0.14s"),
        (dark_studio_relight(extract_cell(SRC / "3d_biped_cloth_cape.png", 5), is_2d=False, crop_pad=0.18, aspect=ar), "gust t=0.68s"),
        (dark_studio_relight(extract_cell(SRC / "gamedev_3d_duel_pair.png", 4, sub_crop=(0.14, 0.16, 0.47, 0.86)), is_2d=False, crop_pad=0.16, aspect=ar), "hair+cape"),
    ]
    for fi, (fr, ts) in enumerate(frames_3d):
        fx0 = 70 + fi * (fw + 14)
        paste_viewport(img, (fx0, y0 + 16, fx0 + fw, y0 + 16 + vp_h), fr, radius=8, stamp=ts, stamp_col=SIG_RED if fi < 2 else SIG_AMBER)
    draw_dot_title(img, 74, y0 + 344, SIG_RED, "3D Billowing Cape & Ponytail Hair", sz=19.5)
    d = ImageDraw.Draw(img)
    text_l(d, 74, y0 + 376, "Double-sided Z-buffered shading · glTF 2.0 morph targets & OpenUSD points.timeSamples", font("Regular", 14.5), TEXT_MID)

    # Row 2: 2D Cloth & Hair
    y1 = 620
    draw_panel(img, (54, y1, lw - 54, y1 + 412), fill=SURFACE_1, outline=BORDER, ticks=True)
    frames_2d = [
        (dark_studio_relight(extract_cell(SRC / "2d_biped_walk.png", 1), is_2d=True, crop_pad=0.20, aspect=ar), "walk t=0.14s"),
        (dark_studio_relight(extract_cell(SRC / "2d_biped_walk.png", 5), is_2d=True, crop_pad=0.20, aspect=ar), "billow t=0.71s"),
        (dark_studio_relight(extract_cell(SRC / "gamedev_2d_duel_pair.png", 1, sub_crop=(0.04, 0.14, 0.45, 0.90)), is_2d=True, crop_pad=0.18, aspect=ar), "hair+cloak"),
    ]
    for fi, (fr, ts) in enumerate(frames_2d):
        fx0 = 70 + fi * (fw + 14)
        paste_viewport(img, (fx0, y1 + 16, fx0 + fw, y1 + 16 + vp_h), fr, radius=8, stamp=ts, stamp_col=SIG_BLUE)
    draw_dot_title(img, 74, y1 + 344, SIG_BLUE, "2D Area-Preserving Cloak & Hair", sz=19.5)
    d = ImageDraw.Draw(img)
    text_l(d, 74, y1 + 376, "Triangle area conservation · Spine 4.2 deform, Godot Polygon2D & SMIL .anim.svg", font("Regular", 14.5), TEXT_MID)

    # Footer bar
    draw_panel(img, (54, 1054, lw - 54, 1104), fill=SURFACE_1, outline=BORDER, radius=9)
    d = ImageDraw.Draw(img)
    text_l(d, 76, 1071, "STRETCH · CROSS-HINGE BENDING · 2D AREA · COULOMB FRICTION · DRAG + LIFT", font("Medium", 13.5), TEXT_MID)
    text_r(d, lw - 76, 1071, "AUTO-SIMS ON FINALIZE", font("Bold", 13), SIG_MINT)

    save_retina(img, ASSETS / "readme_cloth_physics.png", lw, lh)


# =============================================================================
# 5. GAMEDEV COMBAT, WEAPONS, TWO-HAND IK & LAYERING (1280 x 1140 — 2x2 big pairs!)
# =============================================================================
def build_gamedev_combat():
    lw, lh = LW, 1140
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "GAMEDEV COMBAT  //  SOCKETS · WEAPONS · IK · LAYERING",
        SIG_AMBER,
        (78, 56, 28),
        "Weapons, Two-Hand IK, Hitboxes & Layering",
        "Procedural or custom .glb/.svg weapons with blade smears, hitboxes & 0-slide IK.",
        "pack_clips() · additive_layer()",
    )

    cw = (lw - 108 - 22) / 2.0
    ch = 442
    fw = (cw - 32 - 12) / 2.0
    vp_h = 318
    ar = fw / vp_h

    grid = [
        (
            0, 0,
            "3D Greatsword + Two-Hand IK",
            "equip(\"greatsword\") · two_hand_grip() · foot_lock()",
            SIG_AMBER,
            False,
            [
                (extract_cell(SRC / "gamedev_3d_knight_equipped.png", 1), "windup"),
                (extract_cell(SRC / "gamedev_3d_knight_equipped.png", 3), "strike fan"),
            ],
        ),
        (
            1, 0,
            "3D Masked Additive Layer",
            "Upper-body sword slash over lower-body run_cycle",
            SIG_MINT,
            False,
            [
                (extract_cell(SRC / "gamedev_3d_combat_hero.png", 0), "run+ready"),
                (extract_cell(SRC / "gamedev_3d_combat_hero.png", 6), "slash+cape"),
            ],
        ),
        (
            0, 1,
            "2D Greatsword + Blade Hitbox",
            "2D two_hand_grip IK · active hitbox · swoop trail",
            SIG_BLUE,
            True,
            [
                (extract_cell(SRC / "gamedev_2d_knight_equipped.png", 1), "guard"),
                (extract_cell(SRC / "gamedev_2d_knight_equipped.png", 3), "active hit"),
            ],
        ),
        (
            1, 1,
            "2D 4-Clip Combat Pack & Swaps",
            "pack_clips([slash,idle,walk,run]) · swap_slot()",
            SIG_PURPLE,
            True,
            [
                (extract_cell(SRC / "gamedev_2d_character_pack.png", 1), "windup"),
                (extract_cell(SRC / "gamedev_2d_character_pack.png", 3), "slash+cry"),
            ],
        ),
    ]

    for col_i, row_i, title, sub, col, is_2d, raw_frames in grid:
        x0 = 54 + col_i * (cw + 22)
        y0 = 186 + row_i * (ch + 22)
        draw_panel(img, (x0, y0, x0 + cw, y0 + ch), fill=SURFACE_1, outline=BORDER, ticks=True)
        for fi, (raw_cell, lbl) in enumerate(raw_frames):
            relit = dark_studio_relight(raw_cell, is_2d=is_2d, crop_pad=0.22 if is_2d else 0.18, aspect=ar)
            fx0 = x0 + 16 + fi * (fw + 12)
            paste_viewport(img, (fx0, y0 + 16, fx0 + fw, y0 + 16 + vp_h), relit, radius=8, stamp=lbl, stamp_col=col if fi == 1 else TEXT_MID)
        draw_dot_title(img, x0 + 20, y0 + 352, col, title, sz=18.5)
        d = ImageDraw.Draw(img)
        text_l(d, x0 + 20, y0 + 388, sub, font("Regular", 14), TEXT_MID)

    save_retina(img, ASSETS / "readme_gamedev_combat.png", lw, lh)


# =============================================================================
# 6. MULTI-CHARACTER SYNCED DUELS (1280 x 1340 — Two big 2x2 storyboards!)
# =============================================================================
def build_synced_duels():
    lw, lh = LW, 1340
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "CHOREOGRAPHY  //  pair_scene() · ragdoll_death() · lip_sync()",
        SIG_MINT,
        (40, 88, 56),
        "Synced Duels, Ragdoll Collapse & Facial Visemes",
        "Auto-sync Character B's velocity-matched ragdoll to Character A's blade hitbox.",
        "sync_hitbox=true · 0 QUAT_FLIP",
    )

    fw = (lw - 108 - 32 - 16) / 2.0
    fh = 224
    ar = fw / fh
    rows = [
        (
            186,
            "3D Synced Duel  ·  Knight (Cape + Hair + lip_sync) vs Shield Enemy",
            SIG_AMBER,
            False,
            SRC / "gamedev_3d_duel_pair.png",
            [(0, "0.00s stance"), (2, "0.30s hitbox impact"), (4, "0.61s knockback"), (6, "0.91s collapse")],
        ),
        (
            758,
            "2D Synced Duel  ·  Katana Hero + Ponytail vs Mirrored Enemy Ragdoll",
            SIG_BLUE,
            True,
            SRC / "gamedev_2d_duel_pair.png",
            [(0, "0.00s duel"), (2, "0.29s blade hit"), (4, "0.57s launch"), (7, "1.00s floor rest")],
        ),
    ]
    for ry, header, col, is_2d, src_png, specs in rows:
        rh = 548
        draw_panel(img, (54, ry, lw - 54, ry + rh), fill=SURFACE_1, outline=BORDER, ticks=True)
        draw_dot_title(img, 74, ry + 18, col, header, sz=17.5)
        for idx, (ci, lbl) in enumerate(specs):
            c = idx % 2
            r = idx // 2
            fx0 = 70 + c * (fw + 16)
            fy0 = ry + 60 + r * (fh + 14)
            relit = dark_studio_relight(extract_cell(src_png, ci), is_2d=is_2d, crop_pad=0.20, aspect=ar)
            paste_viewport(img, (fx0, fy0, fx0 + fw, fy0 + fh), relit, radius=8, stamp=lbl, stamp_col=col if idx == 1 else TEXT_MID)

    save_retina(img, ASSETS / "readme_synced_duels.png", lw, lh)


# =============================================================================
# 7. FIRST-CLASS 2D PHYSICS, SVG VECTOR SKINNING, IK & PROPS (1280 x 1100 — 2x2!)
# =============================================================================
def build_2d_physics_svg():
    lw, lh = LW, 1100
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "2D ENGINE  //  Y-UP METERS OR PIXELS",
        SIG_BLUE,
        (36, 62, 92),
        "First-Class 2D Physics, SVG Skinning & Props",
        "Bezier SVG import, biharmonic CoR skinning, 2D XPBD ragdolls, cars & linkages.",
        "SPINE · GODOT2D · UNITY2D · SVG",
    )

    cw = (lw - 108 - 22) / 2.0
    ch = 424
    vp_h = 304
    ar = (cw - 32) / vp_h
    cards = [
        (
            0, 0,
            "SVG Vector + CoR Skinning",
            "load_svg() Bezier paths · 2-bone IK · billowing scarf",
            SIG_MINT,
            dark_studio_relight(extract_cell(SRC / "2d_svg_character.png", 3), is_2d=True, crop_pad=0.20, aspect=ar),
            "SVG -> CoR",
        ),
        (
            1, 0,
            "Closed-Loop 4-Bar & Ropes",
            "2D XPBD cranks, rope_2d() & chest/door/sign props",
            SIG_AMBER,
            dark_studio_relight(extract_cell(SRC / "2d_four_bar.png", 2), is_2d=True, crop_pad=0.20, aspect=ar),
            "XPBD 4-bar",
        ),
        (
            0, 1,
            "Vehicle Suspension & Terrain",
            "Wheel + spring joints · SAT + EPA EdgeChain ground",
            SIG_BLUE,
            dark_studio_relight(extract_cell(SRC / "2d_car_suspension.png", 3, sub_crop=(0.08, 0.16, 0.92, 0.90)), is_2d=True, crop_pad=0.22, aspect=ar),
            "SAT + EPA",
        ),
        (
            1, 1,
            "2D XPBD Ragdoll Physics",
            "Articulated joint limits · flying cloak · floor bounce",
            SIG_RED,
            dark_studio_relight(extract_cell(SRC / "2d_ragdoll_physics.png", 1), is_2d=True, crop_pad=0.22, aspect=ar),
            "XPBD 2D",
        ),
    ]
    for ci, ri, title, sub, col, frame, ts in cards:
        x0 = 54 + ci * (cw + 22)
        y0 = 186 + ri * (ch + 22)
        draw_panel(img, (x0, y0, x0 + cw, y0 + ch), fill=SURFACE_1, outline=BORDER, ticks=True)
        paste_viewport(img, (x0 + 16, y0 + 16, x0 + cw - 16, y0 + 16 + vp_h), frame, radius=8, stamp=ts, stamp_col=col)
        draw_dot_title(img, x0 + 20, y0 + 340, col, title, sz=18.5)
        d = ImageDraw.Draw(img)
        text_l(d, x0 + 20, y0 + 374, sub, font("Regular", 14), TEXT_MID)

    save_retina(img, ASSETS / "readme_2d_physics_svg.png", lw, lh)


# =============================================================================
# 8. PROGRESSIVE DSL SPEC + SWEPT CCD & EXTERNAL JUDGE (1280 x 1060 — Stacked!)
# =============================================================================
def build_lint_and_code():
    lw, lh = LW, 1060
    img = make_canvas(lw, lh)

    # Top Card: BoneDry-Pipe DSL (big readable code!)
    draw_panel(img, (54, 46, lw - 54, 514), fill=SURFACE_1, outline=BORDER, ticks=True)
    d = ImageDraw.Draw(img)
    text_l(d, 82, 70, "BoneDry-Pipe", font("Bold", 24), TEXT_HI)
    text_r(d, lw - 82, 76, "981-tok core spec · 134-op GBNF · --2d | --gamedev | --robotics", font("Medium", 13.5), TEXT_DIM)
    d.line([(s(78), s(114)), (s(lw - 78), s(114))], fill=(*BORDER, 255), width=SS)

    code_lines = [
        ("01", "knight = biped_rig(\"knight\", res=28, mode=\"cor\")", TEXT_HI),
        ("02", "  | socket(\"weapon_R\", parent=\"forearm_R\", at=(0,0,0.25))", TEXT_MID),
        ("03", "  | equip(\"greatsword\", socket=\"weapon_R\")", SIG_AMBER),
        ("04", "  | cloth_cape(\"cape\", attach=\"chest\") | cloth_hair(\"hair\", attach=\"head\")", SIG_RED),
        ("05", "slash = knight | animate(name=\"slash\", duration=0.75, fps=30)", TEXT_HI),
        ("06", "  | swing_attack(arm=\"right\", damage=45) | two_hand_grip(arm=\"left\")", SIG_BLUE),
        ("07", "  | foot_lock(thresh=0.06) | lip_sync(\"For honor!\") | cloth_sim()", SIG_MINT),
        ("08", "  | lint(swept_collision=true, foot_slide=true, skin_collapse=true)", SIG_MINT),
    ]
    for i, (ln, txt, col) in enumerate(code_lines):
        cy = 138 + i * 44
        text_l(d, 82, cy, ln, font("Regular", 15), TEXT_DIM)
        text_l(d, 130, cy, txt, font("Medium", 15.5), col)

    # Bottom Card: Swept CCD + Verification Gate
    by0, by1 = 540, 1012
    draw_panel(img, (54, by0, lw - 54, by1), fill=SURFACE_1, outline=(74, 34, 36), ticks=True, accent_top=SIG_RED)
    draw_dot_title(img, 82, by0 + 24, SIG_RED, "Swept CCD, GJK/EPA & External Judge", sz=21)
    d = ImageDraw.Draw(img)
    text_r(d, lw - 82, by0 + 30, "EXITS: 0 ok · 1 err · 2 lint · 3 io", font("Medium", 13), TEXT_DIM)
    d.line([(s(78), s(by0 + 68)), (s(lw - 78), s(by0 + 68))], fill=(*BORDER, 255), width=SS)

    vp_x0, vp_y0, vp_x1, vp_y1 = 82, by0 + 90, 620, by1 - 24
    ccd_frame = dark_studio_relight(
        extract_cell(SRC / "swept_ccd.png", 4),
        is_2d=False,
        tint_bg=(22, 11, 13),
        tint_grid=(46, 24, 28),
        crop_pad=0.22,
        aspect=(vp_x1 - vp_x0) / float(vp_y1 - vp_y0),
    )
    paste_viewport(
        img,
        (vp_x0, vp_y0, vp_x1, vp_y1),
        ccd_frame,
        radius=9,
        outline=(76, 36, 38),
        right_stamp=("SWEPT HIT", (38, 14, 16), SIG_RED, (112, 42, 46)),
    )

    d = ImageDraw.Draw(img)
    rx = 656
    text_l(d, rx, by0 + 96, "Rotational CA Swept CCD", font("Bold", 21), TEXT_HI)
    text_l(d, rx, by0 + 134, "Zero missed mid-frame blade or link tunneling.", font("Regular", 15), TEXT_MID)
    text_l(d, rx, by0 + 160, "Zero-alloc GJK/EPA avoidance on Hullyeah UCX_* hulls.", font("Regular", 15), TEXT_MID)

    badges = [
        ("0-TOK WHEN CLEAN", (16, 28, 21), SIG_MINT, (40, 88, 56)),
        ("22/22 --DENY-WARNINGS", (16, 28, 21), SIG_MINT, (40, 88, 56)),
        ("11/11 BLENDER 5.3.0 OK", (18, 24, 34), SIG_BLUE, (42, 68, 98)),
        ("O(1) CoW ROLLBACK", CHIP_BG, TEXT_HI, BORDER_HI),
        ("URDF LOSS REPORT", (32, 24, 14), SIG_AMBER, (80, 58, 28)),
        ("134-OP EXACT GBNF", CHIP_BG, TEXT_MID, BORDER_HI),
    ]
    # 2 clean columns of badges on right
    for bi, (bt, bg, fg, ol) in enumerate(badges):
        col_i = bi % 2
        row_i = bi // 2
        bx = rx + col_i * 276
        by = by0 + 216 + row_i * 54
        draw_tag(img, bx, by, bt, bg=bg, fg=fg, fnt=font("Bold", 13), pad_x=13, pad_y=8, outline=ol)

    d = ImageDraw.Draw(img)
    text_l(d, rx, by1 - 52, "bench/verify_external.py validates glTF, USD, MJCF, URDF & Spine", font("Regular", 13.5), TEXT_DIM)

    save_retina(img, ASSETS / "readme_lint_and_code.png", lw, lh)


# =============================================================================
# 9. ZERO-GPU 8-FRAME CONTACT SHEET (1280 x 1180 — Crisp 2x4 grid!)
# =============================================================================
def build_contact_sheet():
    lw, lh = LW, 1180
    img = make_canvas(lw, lh)
    draw_panel(img, (48, 42, lw - 48, lh - 42), fill=SURFACE_1, outline=BORDER, ticks=False)
    d = ImageDraw.Draw(img)

    text_l(d, 76, 68, "Zero-GPU 8-Frame Contact Sheet", font("Bold", 24), TEXT_HI)
    text_l(d, 76, 104, "Live Forma CAD → BoneDry 2:1 Gearbox  ·  2×2 SSAA  ·  Native == WASM", font("Regular", 15), TEXT_MID)
    draw_tag(img, lw - 76, 72, "--STRICT --DENY-WARNINGS CLEAN", bg=(16, 28, 21), fg=SIG_MINT, outline=(40, 88, 56), right_align=True)

    times = ["0.00s", "0.29s", "0.57s", "0.86s", "1.14s", "1.43s", "1.71s", "2.00s"]
    fw = (lw - 152 - 16) / 2.0
    fh = 216
    for idx in range(8):
        c = idx % 2
        r = idx // 2
        fx0 = 76 + c * (fw + 16)
        fy0 = 148 + r * (fh + 14)
        fr = dark_studio_relight(extract_cell(SRC / "forma_gearbox.png", idx), is_2d=False, crop_pad=0.22, aspect=fw / fh)
        paste_viewport(img, (fx0, fy0, fx0 + fw, fy0 + fh), fr, radius=8, stamp=f"F{idx}  {times[idx]}", stamp_col=SIG_MINT if idx in (0, 7) else TEXT_MID)

    d = ImageDraw.Draw(img)
    ty = 1094
    text_l(d, 76, ty - 8, "t=0.00s", font("SemiBold", 14), SIG_MINT)
    sx0, sx1 = 166, 860
    d.line([(s(sx0), s(ty)), (s(sx1), s(ty))], fill=(*BORDER_HI, 255), width=s(2.4))
    for k in range(8):
        kx = sx0 + (sx1 - sx0) * (k / 7.0)
        kc = SIG_MINT if k in (0, 7) else (SIG_AMBER if k == 5 else TEXT_HI)
        d.rounded_rectangle([s(kx - 4.5), s(ty - 4.5), s(kx + 4.5), s(ty + 4.5)], radius=s(2), fill=(*kc, 255))
    text_r(d, lw - 76, ty - 8, "61 FRAMES @ 30 FPS · 360° LOOP", font("Medium", 13.5), TEXT_MID)

    save_retina(img, ASSETS / "readme_contact_sheet.png", lw, lh)


# =============================================================================
# 10. PUFFERLIB NATIVE RUST C-ABI RL + BOLLO POLICY BLEND (1280 x 1300 — 3 crisp 1x4 rows!)
# =============================================================================
def build_rl_stack():
    lw, lh = LW, 1300
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "PUFFERLIB RL  //  PURE-RUST C-ABI + BOLLO POLICY BLEND",
        SIG_MINT,
        (40, 88, 56),
        "Vectorized Rust RL & Quintic Policy Blending",
        "Compile any 3D or 2D rig to >1M-SPS C-ABI env, train MLP, blend in Native/WASM.",
        "48–61 KB .BDPOL.JSON",
    )

    def crop_px(path: Path, box: tuple[int, int, int, int]) -> Image.Image:
        return Image.open(path).convert("RGB").crop(box)

    cards = [
        (
            "3D Bipedal Push-Recovery",
            "3.90M raw SPS",
            "0.0% → 89.1% push survival · 61 KB compact MLP policy · zero Python at rollout",
            SIG_MINT,
            crop_px(ASSETS / "puffer_balance.telemetry.png", (0, 434, 1920, 796)),
        ),
        (
            "3D Forma 4-DOF Arm + Policy Blend",
            "1.10M raw SPS",
            "0.0% → 81.2% reach · 53 → 4.8 cm tip error · 51 KB policy · zero-pop quintic blend",
            SIG_AMBER,
            crop_px(ASSETS / "forma_arm_rl.telemetry.png", (0, 460, 1920, 818)),
        ),
        (
            "2D Arbitrary-Rig 3-DOF Arm",
            "2.51M raw SPS",
            "4.7% → 82.8% reach · 48 KB policy · unified 2D/3D .puffer.py C-ABI compiler",
            SIG_BLUE,
            crop_px(ASSETS / "readme_2d_arm_rl.telemetry.png", (0, 320, 1600, 638)),
        ),
    ]

    rh = 316
    vp_h = 222
    for i, (title, sps, sub, col, crop_img) in enumerate(cards):
        y0 = 186 + i * (rh + 20)
        draw_panel(img, (54, y0, lw - 54, y0 + rh), fill=SURFACE_1, outline=BORDER, ticks=True)
        paste_viewport(img, (70, y0 + 16, lw - 70, y0 + 16 + vp_h), crop_img, radius=8, outline=BORDER_HI, cover=False, pad_bg=(10, 11, 13))
        draw_dot_title(img, 74, y0 + 252, col, title, sz=19)
        d = ImageDraw.Draw(img)
        text_r(d, lw - 74, y0 + 255, sps, font("Bold", 15), col)
        text_l(d, 74, y0 + 282, sub, font("Regular", 14), TEXT_MID)

    draw_panel(img, (54, 1200, lw - 54, 1254), fill=SURFACE_1, outline=BORDER, radius=9)
    d = ImageDraw.Draw(img)
    text_l(d, 76, 1219, "agentrig-kit sculpt + direct_mesh  →  PBR + glTF + Godot/Unity/UE/USD", font("Medium", 13.5), TEXT_MID)
    text_r(d, lw - 76, 1219, "ZERO POSE POP", font("Bold", 13), SIG_MINT)

    save_retina(img, ASSETS / "readme_rl_stack.png", lw, lh)


# =============================================================================
# 11. PURE-RUST ECOSYSTEM & ARCHITECTURE (1280 x 960 — Clean 2x2 connected flow!)
# =============================================================================
def build_pipeline():
    lw, lh = LW, 960
    img = make_canvas(lw, lh)
    draw_header(
        img,
        "ECOSYSTEM  //  ZERO-TEMP-FILE UNIX PIPES (--in - --out -)",
        SIG_MINT,
        (40, 88, 56),
        "Pure-Rust 3D + 2D Agent & Gamedev Stack",
        "Shared Z-up meters, UCX_* convex hulls, Goal Planner & uniform exit codes.",
        "1.5 MB vs ~2.1 GB DCC",
    )

    nodes = [
        (
            0, 0, "01",
            "FORMA",
            "1.7 MB NATIVE · 0.8 MB WASM",
            ["Watertight CAD, CSG & bevels", "Parametric gears & assemblies", "Canonical Z-up meters"],
            "out: multi-part .glb",
            SIG_MINT,
        ),
        (
            1, 0, "02",
            "HULLYEAH",
            "913 KB NATIVE · 826 KB WASM",
            ["PBR ORM texture baking", "QEM LOD1 / LOD2 generation", "Exact UCX_* convex hulls"],
            "out: conditioned .glb",
            SIG_BLUE,
        ),
        (
            0, 1, "03",
            "BONEDRY",
            "1.5 MB · 693 KB WASM GZ",
            ["3D + 2D XPBD, IK & GVB+CoR", "XPBD cloth, weapons & duels", "PufferLib RL & swept CCD"],
            "out: 16 engine formats",
            SIG_AMBER,
        ),
        (
            1, 1, "04",
            "ENGINES",
            "ZERO MANUAL CLEANUP",
            ["Godot 4 3D/2D · Unity · UE5", "Spine 4.2 · OpenUSD · glTF", "MuJoCo · ROS 2 · Jolteon"],
            "11/11 Blender 5.3.0 OK",
            SIG_PURPLE,
        ),
    ]

    nw = (lw - 108 - 52) / 2.0
    nh = 328
    for ci, ri, step_num, name, pill, bullets, out_lbl, col in nodes:
        x0 = 54 + ci * (nw + 52)
        y0 = 192 + ri * (nh + 44)
        is_bd = name == "BONEDRY"
        draw_panel(img, (x0, y0, x0 + nw, y0 + nh), fill=SURFACE_1, outline=BORDER_HI if is_bd else BORDER, ticks=True, accent_top=col if is_bd else None)
        d = ImageDraw.Draw(img)
        text_l(d, x0 + 26, y0 + 26, f"{step_num}  {name}", font("ExtraBold", 28), TEXT_HI)
        draw_tag(img, x0 + 26, y0 + 72, pill, bg=CHIP_BG, fg=col if is_bd else TEXT_MID, fnt=font("SemiBold", 12.5), pad_x=11, pad_y=6)
        d = ImageDraw.Draw(img)
        for bi, btxt in enumerate(bullets):
            by = y0 + 126 + bi * 36
            d.ellipse([s(x0 + 28), s(by + 7), s(x0 + 35), s(by + 14)], fill=(*col, 225))
            text_l(d, x0 + 48, by, btxt, font("Regular", 15.5), TEXT_MID)
        d.line([(s(x0 + 24), s(y0 + nh - 68)), (s(x0 + nw - 24), s(y0 + nh - 68))], fill=(*BORDER, 255), width=SS)
        draw_dot_title(img, x0 + 26, y0 + nh - 48, col, out_lbl, sz=15.5)

    # Clean horizontal arrows between 01->02 and 03->04, plus vertical connector 02->03
    d = ImageDraw.Draw(img)
    for ay in (192 + nh / 2.0, 192 + nh + 44 + nh / 2.0):
        ax0, ax1 = 54 + nw + 10, 54 + nw + 42
        d.line([(s(ax0), s(ay)), (s(ax1), s(ay))], fill=(*BORDER_HI, 255), width=s(2.4))
        d.polygon([(s(ax1), s(ay)), (s(ax1 - 8), s(ay - 6)), (s(ax1 - 8), s(ay + 6))], fill=(*BORDER_HI, 255))
    # Subtle stepped flow connector from bottom of 02 to top of 03
    mid_y = 192 + nh + 22
    c2x = 54 + nw + 52 + nw / 2.0
    c3x = 54 + nw / 2.0
    d.line([(s(c2x), s(192 + nh + 4)), (s(c2x), s(mid_y)), (s(c3x), s(mid_y)), (s(c3x), s(192 + nh + 40))], fill=(*BORDER_HI, 220), width=s(2))
    d.polygon([(s(c3x), s(192 + nh + 42)), (s(c3x - 6), s(192 + nh + 33)), (s(c3x + 6), s(192 + nh + 33))], fill=(*BORDER_HI, 220))

    text_l(d, 54, 916, "22/22 --DENY-WARNINGS  ·  11/11 BLENDER 5.3.0  ·  981-TOK CORE SPEC  ·  134-OP GBNF", font("Medium", 13), TEXT_DIM)
    text_r(d, lw - 54, 916, "MIT / APACHE-2.0", font("Medium", 13), TEXT_DIM)

    save_retina(img, ASSETS / "readme_pipeline.png", lw, lh)


def main() -> None:
    build_hero()
    build_kinematics()
    build_organic()
    build_cloth_physics()
    build_gamedev_combat()
    build_synced_duels()
    build_2d_physics_svg()
    build_lint_and_code()
    build_contact_sheet()
    build_rl_stack()
    build_pipeline()


if __name__ == "__main__":
    main()
