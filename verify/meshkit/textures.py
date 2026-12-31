"""Procedural PBR texture bakery (albedo, metallicRoughness, normal) in pure Python + NumPy."""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np


@dataclass
class PbrMaterial:
    """Embedded PBR material definition compatible with glTF 2.0 metallic-roughness."""

    name: str
    base_color: tuple[float, float, float, float] = (0.7, 0.72, 0.76, 1.0)
    metallic: float = 0.0
    roughness: float = 0.85
    double_sided: bool = False
    albedo_png: bytes | None = None
    mr_png: bytes | None = None
    normal_png: bytes | None = None
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)


_PRESETS: dict[str, dict] = {
    "forged_steel": {
        "color": (0.60, 0.65, 0.72),
        "metallic": 0.90,
        "roughness": 0.26,
        "pattern": "brushed_hammer",
        "bump": 2.1,
        "rough_var": 0.14,
    },
    "brushed_titanium": {
        "color": (0.56, 0.60, 0.67),
        "metallic": 0.92,
        "roughness": 0.24,
        "pattern": "brushed_hammer",
        "bump": 1.8,
        "rough_var": 0.12,
    },
    "blackened_steel": {
        "color": (0.22, 0.24, 0.28),
        "metallic": 0.86,
        "roughness": 0.34,
        "pattern": "brushed_hammer",
        "bump": 2.2,
        "rough_var": 0.14,
    },
    "gilded_gold": {
        "color": (0.95, 0.74, 0.26),
        "metallic": 0.94,
        "roughness": 0.20,
        "pattern": "hammered",
        "bump": 1.6,
        "rough_var": 0.10,
    },
    "chainmail": {
        "color": (0.48, 0.51, 0.56),
        "metallic": 0.88,
        "roughness": 0.36,
        "pattern": "chain",
        "bump": 4.2,
        "rough_var": 0.22,
    },
    "stitched_leather": {
        "color": (0.34, 0.20, 0.12),
        "metallic": 0.0,
        "roughness": 0.70,
        "pattern": "leather",
        "bump": 2.9,
        "rough_var": 0.16,
    },
    "matte_rubber": {
        "color": (0.14, 0.15, 0.18),
        "metallic": 0.0,
        "roughness": 0.86,
        "pattern": "pores",
        "bump": 1.6,
        "rough_var": 0.10,
    },
    "woven_cloth": {
        "color": (0.72, 0.16, 0.14),
        "metallic": 0.0,
        "roughness": 0.90,
        "pattern": "weave",
        "bump": 2.4,
        "rough_var": 0.10,
    },
    "cream_tabard": {
        "color": (0.88, 0.84, 0.74),
        "metallic": 0.0,
        "roughness": 0.88,
        "pattern": "weave",
        "bump": 2.0,
        "rough_var": 0.09,
    },
    "tree_bark": {
        "base": (0.34, 0.24, 0.16),
        "rough": 0.91,
        "metal": 0.0,
        "bump": 2.4,
        "rough_var": 0.08,
        "pattern": "bark",
    },
    "polished_wood": {
        "color": (0.38, 0.24, 0.14),
        "metallic": 0.0,
        "roughness": 0.64,
        "pattern": "wood",
        "bump": 2.6,
        "rough_var": 0.14,
    },
    "carved_stone": {
        "color": (0.56, 0.54, 0.50),
        "metallic": 0.0,
        "roughness": 0.88,
        "pattern": "ashlar",
        "bump": 3.8,
        "rough_var": 0.16,
    },
    "brick_masonry": {
        "color": (0.56, 0.28, 0.21),
        "metallic": 0.0,
        "roughness": 0.90,
        "pattern": "ashlar",
        "bump": 4.0,
        "rough_var": 0.16,
    },
    "roof_slate": {
        "color": (0.24, 0.28, 0.35),
        "metallic": 0.05,
        "roughness": 0.72,
        "pattern": "slate",
        "bump": 3.4,
        "rough_var": 0.15,
    },
    "foliage_leaf": {
        "color": (0.22, 0.48, 0.19),
        "metallic": 0.0,
        "roughness": 0.78,
        "pattern": "foliage",
        "bump": 2.8,
        "rough_var": 0.16,
    },
    "fur_coat": {
        "color": (0.58, 0.40, 0.25),
        "metallic": 0.0,
        "roughness": 0.84,
        "pattern": "fur",
        "bump": 3.2,
        "rough_var": 0.16,
    },
    "scales_chitin": {
        "color": (0.24, 0.38, 0.26),
        "metallic": 0.16,
        "roughness": 0.42,
        "pattern": "scales",
        "bump": 3.8,
        "rough_var": 0.18,
    },
    "bone_horn": {
        "color": (0.84, 0.79, 0.66),
        "metallic": 0.0,
        "roughness": 0.50,
        "pattern": "horn",
        "bump": 2.6,
        "rough_var": 0.14,
    },
    "water_moat": {
        "color": (0.14, 0.34, 0.38),
        "metallic": 0.08,
        "roughness": 0.08,
        "pattern": "water",
        "bump": 1.1,
        "rough_var": 0.04,
    },
    "ceramic_gloss": {
        "color": (0.84, 0.86, 0.90),
        "metallic": 0.35,
        "roughness": 0.14,
        "pattern": "gloss",
        "bump": 0.02,
        "rough_var": 0.01,
    },
    "emissive_accent": {
        "color": (0.22, 0.85, 0.95),
        "metallic": 0.10,
        "roughness": 0.20,
        "pattern": "pores",
        "bump": 0.4,
        "rough_var": 0.04,
    },
    "skin_warm": {
        "color": (0.82, 0.66, 0.55),
        "metallic": 0.0,
        "roughness": 0.62,
        "pattern": "pores",
        "bump": 0.9,
        "rough_var": 0.08,
    },
}


def list_presets() -> list[str]:
    """Return all built-in procedural PBR material preset names."""
    return sorted(_PRESETS)


def encode_rgba_png(arr: np.ndarray) -> bytes:
    """Encode an `(H, W, 4)` uint8 array cleanly as an RGBA PNG."""
    h, w, c = arr.shape
    if c != 4:
        raise ValueError(f"expected RGBA image shape (H, W, 4), got {arr.shape}")
    raw = np.hstack([np.zeros((h, 1), dtype=np.uint8), arr.astype(np.uint8).reshape(h, w * 4)])
    comp = zlib.compress(raw.tobytes(), level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b"")


def _value_noise(h: int, w: int, scale: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gh = max(2, h // max(1, scale))
    gw = max(2, w // max(1, scale))
    grid = rng.uniform(0.0, 1.0, size=(gh, gw)).astype(np.float32)
    ys = np.linspace(0, gh, h, endpoint=False)
    xs = np.linspace(0, gw, w, endpoint=False)
    y0 = np.floor(ys).astype(int) % gh
    x0 = np.floor(xs).astype(int) % gw
    y1 = (y0 + 1) % gh
    x1 = (x0 + 1) % gw
    wy = (ys - np.floor(ys)).astype(np.float32)[:, None]
    wx = (xs - np.floor(xs)).astype(np.float32)[None, :]
    # Smoothstep weights for clean tileable interpolation.
    wy = wy * wy * (3.0 - 2.0 * wy)
    wx = wx * wx * (3.0 - 2.0 * wx)
    c00 = grid[np.ix_(y0, x0)]
    c10 = grid[np.ix_(y0, x1)]
    c01 = grid[np.ix_(y1, x0)]
    c11 = grid[np.ix_(y1, x1)]
    top = c00 * (1.0 - wx) + c10 * wx
    bot = c01 * (1.0 - wx) + c11 * wx
    return top * (1.0 - wy) + bot * wy


def _fbm(size: int, seed: int) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.45
    tot = 0.0
    scales = (max(8, size // 8), max(4, size // 16), max(2, size // 32), max(2, size // 64), max(1, size // 128))
    for oct_i, sc in enumerate(scales):
        acc += amp * _value_noise(size, size, sc, seed + oct_i * 97)
        tot += amp
        amp *= 0.54
    return acc / max(tot, 1e-6)


def _pattern_fields(pattern: str, size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(albedo_modulation, height_field)` in `[0, 1]` with crisp game-engine micro-detail."""
    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    noise = _fbm(size, seed)
    micro = _value_noise(size, size, max(1, size // 128), seed + 313)

    if pattern == "brushed_hammer":
        streak = 0.5 + 0.5 * np.sin(v * 2.0 * np.pi * 64.0 + noise * 3.0)
        hammer = _value_noise(size, size, max(4, size // 18), seed + 17)
        scratch = np.clip((np.abs(np.sin(u * 2.0 * np.pi * 24.0 + v * 6.0 + noise * 5.0)) - 0.96) * 20.0, 0.0, 1.0)
        height = np.clip(0.36 * noise + 0.34 * streak + 0.20 * hammer + 0.10 * micro - 0.14 * scratch, 0.0, 1.0)
        tint = 0.85 + 0.24 * (height - 0.5) + 0.08 * scratch
        return np.clip(tint, 0.70, 1.18), height

    if pattern == "hammered":
        hammer = _value_noise(size, size, max(4, size // 18), seed + 29)
        height = np.clip(0.58 * hammer + 0.28 * noise + 0.14 * micro, 0.0, 1.0)
        tint = 0.88 + 0.20 * (height - 0.5)
        return np.clip(tint, 0.76, 1.14), height

    if pattern == "chain":
        gx = u * 24.0
        gy = v * 24.0
        shift_x = np.where((np.floor(gy) % 2) > 0.5, gx + 0.5, gx)
        dx = shift_x - np.floor(shift_x) - 0.5
        dy = gy - np.floor(gy) - 0.5
        r = np.sqrt(dx * dx + dy * dy)
        ring = np.exp(-((r - 0.35) ** 2) / (2.0 * 0.075 * 0.075))
        height = np.clip(0.82 * ring + 0.18 * micro, 0.0, 1.0)
        tint = 0.48 + 0.68 * ring
        return np.clip(tint, 0.38, 1.18), height

    if pattern == "leather":
        cell = _value_noise(size, size, max(2, size // 40), seed + 51)
        crease = np.abs(cell - 0.5) * 2.0
        stitch_v = np.exp(-((np.abs(u - 0.06) * 110.0) ** 2)) + np.exp(-((np.abs(u - 0.94) * 110.0) ** 2))
        dash = 0.5 + 0.5 * np.sin(v * 2.0 * np.pi * 32.0)
        stitch = np.clip(stitch_v * dash, 0.0, 1.0)
        height = np.clip(0.42 * crease + 0.28 * noise + 0.16 * micro + 0.30 * stitch, 0.0, 1.0)
        tint = 0.80 + 0.26 * (crease - 0.4) - 0.12 * (1.0 - noise) + 0.20 * stitch
        return np.clip(tint, 0.64, 1.20), height

    if pattern == "weave":
        warp = np.sin(u * 2.0 * np.pi * 72.0)
        weft = np.sin(v * 2.0 * np.pi * 72.0)
        twill = 0.5 + 0.22 * np.sin((u + v) * 2.0 * np.pi * 48.0) + 0.28 * (warp * weft)
        height = np.clip(0.68 * twill + 0.20 * noise + 0.12 * micro, 0.0, 1.0)
        tint = 0.88 + 0.20 * (twill - 0.5) - 0.08 * (noise - 0.5)
        return np.clip(tint, 0.72, 1.14), height

    if pattern == "wood":
        rings = 0.5 + 0.5 * np.sin((u * 16.0 + noise * 3.8) * 2.0 * np.pi)
        grain = 0.5 + 0.5 * np.sin(u * 96.0 * np.pi + noise * 5.0)
        height = np.clip(0.52 * rings + 0.34 * grain + 0.14 * micro, 0.0, 1.0)
        tint = 0.78 + 0.30 * rings - 0.10 * (1.0 - grain)
        return np.clip(tint, 0.64, 1.14), height

    if pattern == "ashlar":
        row = np.floor(v * 8.0)
        col_off = (row % 2.0) * 0.5
        fu = np.mod(u * 5.0 + col_off, 1.0)
        fv = np.mod(v * 8.0, 1.0)
        edge = np.minimum(np.minimum(fu, 1.0 - fu), np.minimum(fv, 1.0 - fv))
        mortar = np.clip(edge / 0.05, 0.0, 1.0)
        block_var = _value_noise(size, size, max(8, size // 10), seed + 61)
        height = np.clip(mortar * (0.58 + 0.26 * noise + 0.16 * micro), 0.0, 1.0)
        tint = 0.54 + 0.48 * mortar * (0.80 + 0.28 * block_var - 0.10 * micro)
        return np.clip(tint, 0.48, 1.14), height

    if pattern == "slate":
        row = np.floor(v * 12.0)
        col_off = (row % 2.0) * 0.5
        fu = np.mod(u * 7.0 + col_off, 1.0)
        fv = np.mod(v * 12.0, 1.0)
        seam = np.clip(np.minimum(fu, 1.0 - fu) / 0.04, 0.0, 1.0) * np.clip(fv / 0.07, 0.0, 1.0)
        height = np.clip(seam * (0.42 + 0.38 * fv + 0.20 * micro), 0.0, 1.0)
        tint = 0.62 + 0.46 * height
        return np.clip(tint, 0.52, 1.12), height

    if pattern == "fur":
        strand = _value_noise(size, size, max(1, size // 96), seed + 13)
        streak = 0.5 + 0.5 * np.sin((u * 46.0 + noise * 3.5) * 2.0 * np.pi)
        clump = _value_noise(size, size, max(3, size // 16), seed + 29)
        height = np.clip(0.45 * streak + 0.30 * strand + 0.25 * clump, 0.0, 1.0)
        tint = 0.74 + 0.38 * (height - 0.45)
        return np.clip(tint, 0.62, 1.18), height

    if pattern == "scales":
        row = np.floor(v * 14.0)
        sx = np.abs(np.mod(u * 14.0 + np.where((row % 2.0) > 0.5, 0.5, 0.0), 1.0) - 0.5)
        sy = np.abs(np.mod(v * 14.0, 1.0) - 0.5)
        cell = np.clip(1.0 - (sx + sy) * 1.48, 0.0, 1.0)
        rim = cell * cell
        height = np.clip(0.76 * rim + 0.24 * micro, 0.0, 1.0)
        tint = 0.64 + 0.48 * height
        return np.clip(tint, 0.54, 1.16), height

    if pattern == "bark":
        warp = 2.2 * noise + 0.7 * micro
        furrow = 0.5 + 0.5 * np.sin((u * 14.0 + warp) * 2.0 * np.pi)
        crack = 0.5 + 0.5 * np.cos((v * 5.0 + micro * 2.0) * 2.0 * np.pi)
        height = np.clip(0.62 * (furrow ** 1.2) + 0.24 * crack + 0.14 * micro, 0.0, 1.0)
        tint = 0.62 + 0.48 * height
        return np.clip(tint, 0.48, 1.14), height

    if pattern == "foliage":
        uc = np.abs(u - 0.5)
        midrib = np.clip(1.0 - uc * 26.0, 0.0, 1.0)
        lat_vein = np.power(0.5 + 0.5 * np.sin((v * 9.0 - uc * 14.0) * 2.0 * np.pi), 3.0) * np.clip(1.0 - uc * 1.4, 0.0, 1.0)
        clump = _value_noise(size, size, max(2, size // 24), seed + 41)
        height = np.clip(0.42 * clump + 0.26 * midrib + 0.20 * lat_vein + 0.12 * micro, 0.0, 1.0)
        tint = 0.72 + 0.42 * (height - 0.45)
        return np.clip(tint, 0.56, 1.18), height

    if pattern == "horn":
        ridge = 0.5 + 0.5 * np.sin((v * 22.0 + noise * 1.5) * 2.0 * np.pi)
        grain = 0.5 + 0.5 * np.sin((u * 40.0 + noise * 2.0) * 2.0 * np.pi)
        height = np.clip(0.55 * ridge + 0.25 * grain + 0.20 * micro, 0.0, 1.0)
        tint = 0.80 + 0.28 * (height - 0.5)
        return np.clip(tint, 0.68, 1.14), height

    if pattern == "water":
        rip1 = np.sin((u * 14.0 + v * 6.0 + noise * 2.5) * 2.0 * np.pi)
        rip2 = np.cos((u * 9.0 - v * 16.0 + micro * 1.8) * 2.0 * np.pi)
        height = np.clip(0.5 + 0.28 * rip1 + 0.22 * rip2, 0.0, 1.0)
        tint = 0.88 + 0.18 * (height - 0.5)
        return np.clip(tint, 0.78, 1.12), height

    if pattern == "gloss":
        height = np.full((size, size), 0.5, dtype=np.float32)
        tint = np.ones((size, size), dtype=np.float32)
        return tint, height

    # Subtle skin / matte clay micro-detail
    height = 0.75 * noise + 0.25 * micro
    tint = 0.94 + 0.10 * (height - 0.5)
    return np.clip(tint, 0.86, 1.08), height


def _height_to_normal_rgba(height: np.ndarray, strength: float) -> np.ndarray:
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nz = np.ones_like(height)
    norm = np.sqrt(dx * dx + dy * dy + nz * nz)
    nx = (-dx / norm) * 0.5 + 0.5
    ny = (-dy / norm) * 0.5 + 0.5
    nz = (nz / norm) * 0.5 + 0.5
    rgba = np.ones((height.shape[0], height.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(nx * 255.0, 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(ny * 255.0, 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(nz * 255.0, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def _decode_png_rgba(png_bytes: bytes) -> np.ndarray | None:
    """Decode PNG bytes to `(H, W, 4)` uint8 RGBA via Pillow (pure stdlib zlib fallback for raw/RGB/RGBA)."""
    try:
        import io
        from PIL import Image  # type: ignore[import-not-found]

        im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        return np.asarray(im, dtype=np.uint8)
    except Exception:
        pass
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = bpp = ctype = 0
    idat = bytearray()
    while pos + 8 <= len(png_bytes):
        clen, tag = struct.unpack_from(">I4s", png_bytes, pos)
        pos += 8
        chunk = png_bytes[pos:pos + clen]
        pos += clen + 4
        if tag == b"IHDR" and len(chunk) >= 13:
            w, h, bpp, ctype = struct.unpack(">IIBB", chunk[:10])
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    if bpp != 8 or ctype not in (2, 6) or not w or not h:
        return None
    ch = 4 if ctype == 6 else 3
    raw = zlib.decompress(bytes(idat))
    stride = w * ch
    if len(raw) != (stride + 1) * h:
        return None
    out = np.zeros((h, w, ch), dtype=np.uint8)
    prev = np.zeros((stride,), dtype=np.uint8)
    for y in range(h):
        row_off = y * (stride + 1)
        flt = raw[row_off]
        cur = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=row_off + 1).copy()
        if flt == 1:
            for x in range(ch, stride):
                cur[x] = (int(cur[x]) + int(cur[x - ch])) & 0xFF
        elif flt == 2:
            cur = ((cur.astype(np.uint16) + prev.astype(np.uint16)) & 0xFF).astype(np.uint8)
        elif flt == 3:
            for x in range(stride):
                left = int(cur[x - ch]) if x >= ch else 0
                cur[x] = (int(cur[x]) + ((left + int(prev[x])) >> 1)) & 0xFF
        elif flt == 4:
            for x in range(stride):
                a = int(cur[x - ch]) if x >= ch else 0
                b = int(prev[x])
                c = int(prev[x - ch]) if x >= ch else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (int(cur[x]) + pr) & 0xFF
        prev = cur
        out[y] = cur.reshape((w, ch))
    if ch == 3:
        rgba = np.ones((h, w, 4), dtype=np.uint8) * 255
        rgba[:, :, :3] = out
        return rgba
    return out


def sharpen_albedo_and_derive_normal(
    png_bytes: bytes,
    *,
    strength: float = 0.65,
    bump: float = 2.0,
) -> tuple[bytes, bytes]:
    """Sharpen an embedded albedo PNG with multi-radius unsharp contrast and derive a tangent normal PNG."""
    rgba = _decode_png_rgba(png_bytes)
    if rgba is None or min(rgba.shape[0], rgba.shape[1]) < 16:
        fallback = bake_material("carved_stone", size=512)
        return png_bytes, fallback.normal_png or b""
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    # Separable 5x5 + 3x3 unsharp luminance contrast (no blur dependency)
    blur = (
        0.25 * rgb
        + 0.125 * (np.roll(rgb, 1, axis=0) + np.roll(rgb, -1, axis=0) + np.roll(rgb, 1, axis=1) + np.roll(rgb, -1, axis=1))
        + 0.0625 * (
            np.roll(np.roll(rgb, 1, axis=0), 1, axis=1)
            + np.roll(np.roll(rgb, 1, axis=0), -1, axis=1)
            + np.roll(np.roll(rgb, -1, axis=0), 1, axis=1)
            + np.roll(np.roll(rgb, -1, axis=0), -1, axis=1)
        )
    )
    blur2 = (
        0.25 * blur
        + 0.125 * (np.roll(blur, 2, axis=0) + np.roll(blur, -2, axis=0) + np.roll(blur, 2, axis=1) + np.roll(blur, -2, axis=1))
        + 0.0625 * (
            np.roll(np.roll(blur, 2, axis=0), 2, axis=1)
            + np.roll(np.roll(blur, 2, axis=0), -2, axis=1)
            + np.roll(np.roll(blur, -2, axis=0), 2, axis=1)
            + np.roll(np.roll(blur, -2, axis=0), -2, axis=1)
        )
    )
    detail = (rgb - blur) * float(strength) + (blur - blur2) * (0.45 * float(strength))
    sharp = np.clip(rgb + detail, 0.0, 1.0)
    out_rgba = rgba.copy()
    out_rgba[:, :, :3] = (sharp * 255.0).astype(np.uint8)

    lum = 0.299 * sharp[:, :, 0] + 0.587 * sharp[:, :, 1] + 0.114 * sharp[:, :, 2]
    nrm_rgba = _height_to_normal_rgba(lum, float(bump))
    return encode_rgba_png(out_rgba), encode_rgba_png(nrm_rgba)


def bake_material(
    preset: str,
    name: str | None = None,
    *,
    tint: tuple[float, float, float] | None = None,
    metallic: float | None = None,
    roughness: float | None = None,
    double_sided: bool = False,
    size: int = 512,
    seed: int = 7,
) -> PbrMaterial:
    """Create a glTF PBR material with baked albedo, metallicRoughness, and normal maps."""
    spec = _PRESETS.get(preset, _PRESETS["forged_steel"])
    rgb = np.array(tint if tint is not None else spec["color"], dtype=np.float32)
    m_val = float(spec["metallic"] if metallic is None else metallic)
    r_val = float(spec["roughness"] if roughness is None else roughness)

    albedo_mod, height = _pattern_fields(spec["pattern"], size, seed)
    albedo = np.ones((size, size, 4), dtype=np.uint8)
    for c in range(3):
        albedo[:, :, c] = np.clip(rgb[c] * albedo_mod * 255.0, 0, 255).astype(np.uint8)
    albedo[:, :, 3] = 255

    # glTF 2.0 metallicRoughnessTexture: G = roughness, B = metallic
    rough_map = np.clip(r_val + (0.5 - height) * spec["rough_var"], 0.04, 1.0)
    mr = np.zeros((size, size, 4), dtype=np.uint8)
    mr[:, :, 1] = np.clip(rough_map * 255.0, 0, 255).astype(np.uint8)
    mr[:, :, 2] = int(np.clip(m_val * 255.0, 0, 255))
    mr[:, :, 3] = 255

    normal_rgba = _height_to_normal_rgba(height, float(spec["bump"]))
    return PbrMaterial(
        name=name or preset,
        base_color=(float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0),
        metallic=m_val,
        roughness=r_val,
        double_sided=double_sided,
        albedo_png=encode_rgba_png(albedo),
        mr_png=encode_rgba_png(mr),
        normal_png=encode_rgba_png(normal_rgba),
    )
