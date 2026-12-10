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
        "color": (0.58, 0.63, 0.70),
        "metallic": 0.90,
        "roughness": 0.28,
        "pattern": "brushed_hammer",
        "bump": 1.6,
        "rough_var": 0.10,
    },
    "blackened_steel": {
        "color": (0.24, 0.25, 0.28),
        "metallic": 0.86,
        "roughness": 0.36,
        "pattern": "brushed_hammer",
        "bump": 1.8,
        "rough_var": 0.12,
    },
    "gilded_gold": {
        "color": (0.95, 0.74, 0.26),
        "metallic": 0.94,
        "roughness": 0.22,
        "pattern": "hammered",
        "bump": 1.3,
        "rough_var": 0.08,
    },
    "chainmail": {
        "color": (0.48, 0.51, 0.56),
        "metallic": 0.88,
        "roughness": 0.38,
        "pattern": "chain",
        "bump": 3.4,
        "rough_var": 0.18,
    },
    "stitched_leather": {
        "color": (0.34, 0.21, 0.13),
        "metallic": 0.0,
        "roughness": 0.74,
        "pattern": "leather",
        "bump": 2.4,
        "rough_var": 0.12,
    },
    "woven_cloth": {
        "color": (0.72, 0.16, 0.14),
        "metallic": 0.0,
        "roughness": 0.90,
        "pattern": "weave",
        "bump": 2.0,
        "rough_var": 0.07,
    },
    "cream_tabard": {
        "color": (0.86, 0.82, 0.72),
        "metallic": 0.0,
        "roughness": 0.88,
        "pattern": "weave",
        "bump": 1.6,
        "rough_var": 0.06,
    },
    "polished_wood": {
        "color": (0.38, 0.24, 0.14),
        "metallic": 0.0,
        "roughness": 0.68,
        "pattern": "wood",
        "bump": 2.0,
        "rough_var": 0.10,
    },
    "carved_stone": {
        "color": (0.56, 0.55, 0.52),
        "metallic": 0.0,
        "roughness": 0.88,
        "pattern": "ashlar",
        "bump": 3.0,
        "rough_var": 0.12,
    },
    "skin_warm": {
        "color": (0.82, 0.66, 0.55),
        "metallic": 0.0,
        "roughness": 0.62,
        "pattern": "pores",
        "bump": 0.7,
        "rough_var": 0.06,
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
    amp = 0.55
    tot = 0.0
    for oct_i, sc in enumerate((32, 16, 8, 4)):
        acc += amp * _value_noise(size, size, sc, seed + oct_i * 97)
        tot += amp
        amp *= 0.5
    return acc / max(tot, 1e-6)


def _pattern_fields(pattern: str, size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(albedo_modulation, height_field)` in `[0, 1]`."""
    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    noise = _fbm(size, seed)

    if pattern == "brushed_hammer":
        streak = 0.5 + 0.5 * np.sin(v * 2.0 * np.pi * 42.0 + noise * 2.2)
        hammer = _value_noise(size, size, max(4, size // 12), seed + 17)
        height = 0.45 * noise + 0.35 * streak + 0.20 * hammer
        tint = 0.86 + 0.22 * (height - 0.5)
        return np.clip(tint, 0.72, 1.15), height

    if pattern == "hammered":
        hammer = _value_noise(size, size, max(4, size // 14), seed + 29)
        height = 0.65 * hammer + 0.35 * noise
        tint = 0.90 + 0.18 * (height - 0.5)
        return np.clip(tint, 0.78, 1.12), height

    if pattern == "chain":
        gx = u * 18.0
        gy = v * 18.0
        shift_x = np.where((np.floor(gy) % 2) > 0.5, gx + 0.5, gx)
        dx = shift_x - np.floor(shift_x) - 0.5
        dy = gy - np.floor(gy) - 0.5
        r = np.sqrt(dx * dx + dy * dy)
        ring = np.exp(-((r - 0.34) ** 2) / (2.0 * 0.085 * 0.085))
        height = np.clip(0.8 * ring + 0.2 * noise, 0.0, 1.0)
        tint = 0.60 + 0.55 * ring
        return np.clip(tint, 0.45, 1.15), height

    if pattern == "leather":
        cell = _value_noise(size, size, max(2, size // 28), seed + 51)
        stitch_v = np.exp(-((np.abs(u - 0.06) * 80.0) ** 2)) + np.exp(-((np.abs(u - 0.94) * 80.0) ** 2))
        dash = 0.5 + 0.5 * np.sin(v * 2.0 * np.pi * 24.0)
        stitch = np.clip(stitch_v * dash, 0.0, 1.0)
        height = np.clip(0.45 * cell + 0.35 * noise + 0.35 * stitch, 0.0, 1.0)
        tint = 0.84 + 0.24 * cell - 0.12 * (1.0 - noise) + 0.18 * stitch
        return np.clip(tint, 0.68, 1.18), height

    if pattern == "weave":
        warp = np.sin(u * 2.0 * np.pi * 48.0)
        weft = np.sin(v * 2.0 * np.pi * 48.0)
        twill = 0.5 + 0.25 * np.sin((u + v) * 2.0 * np.pi * 32.0) + 0.25 * (warp * weft)
        height = np.clip(0.70 * twill + 0.30 * noise, 0.0, 1.0)
        tint = 0.88 + 0.18 * (twill - 0.5) - 0.08 * (noise - 0.5)
        return np.clip(tint, 0.74, 1.12), height

    if pattern == "wood":
        rings = 0.5 + 0.5 * np.sin((u * 12.0 + noise * 3.5) * 2.0 * np.pi)
        grain = 0.5 + 0.5 * np.sin(u * 60.0 * np.pi + noise * 4.0)
        height = 0.6 * rings + 0.4 * grain
        tint = 0.80 + 0.28 * rings - 0.08 * (1.0 - grain)
        return np.clip(tint, 0.68, 1.12), height

    if pattern == "ashlar":
        row = np.floor(v * 6.0)
        col_off = (row % 2.0) * 0.5
        fu = np.mod(u * 4.0 + col_off, 1.0)
        fv = np.mod(v * 6.0, 1.0)
        edge = np.minimum(np.minimum(fu, 1.0 - fu), np.minimum(fv, 1.0 - fv))
        mortar = np.clip(edge / 0.06, 0.0, 1.0)
        height = np.clip(mortar * (0.65 + 0.35 * noise), 0.0, 1.0)
        tint = 0.62 + 0.42 * mortar * (0.85 + 0.25 * noise)
        return np.clip(tint, 0.55, 1.10), height

    # Subtle skin / fine surface micro-detail
    height = noise
    tint = 0.95 + 0.08 * (noise - 0.5)
    return np.clip(tint, 0.88, 1.06), height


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


def bake_material(
    preset: str,
    name: str | None = None,
    *,
    tint: tuple[float, float, float] | None = None,
    metallic: float | None = None,
    roughness: float | None = None,
    double_sided: bool = False,
    size: int = 256,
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
