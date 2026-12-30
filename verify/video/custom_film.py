#!/usr/bin/env python3
"""Procedural custom-code film renderer (`custom_code` mode) for `agentrig-video`.

Implements `JamesDimachkie/make-the-film`'s signature custom-renderer workflow:
  - Self-contained, editable `film_renderer.py` driving picture + stereo sound on ONE shared clock.
  - Custom (model-written) scripts run in a child process under the OS sandbox of
    `verify/sandbox_exec.py`: no network, no API keys, writes confined. The AST check
    (`validate_film_code_ast`) is only a cheap first rejection. Without a working sandbox the
    custom script is refused and the built-in film is rendered instead.
  - Step 2 Proof-Frame check (`render_custom_film`) verifying non-blank, non-flat RGB output
    before committing to the full workprint or master render.
  - Pipes raw RGB24 frames + synced stereo WAV directly into colour-tagged H.264/AAC MP4
    (`bt709`, `yuv420p`, `-1.5 dBTP` WAV headroom so delivered AAC never clips).
  - Pure-Python stdlib fallback when NumPy/Pillow are absent so CI & local tests stay 100% hermetic.
"""
from __future__ import annotations

import ast
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

_WORKER_NS: dict[str, Any] | None = None


def _init_custom_worker(source: str) -> None:
    global _WORKER_NS
    ns, _ = _load_sandboxed_module(source)
    _WORKER_NS = ns


def _render_custom_frame_worker(args: tuple[float, float, int, int]) -> bytes:
    ts, duration, w, h = args
    assert _WORKER_NS is not None
    return _WORKER_NS["render_frame"](ts, duration, w, h, _WORKER_NS.get("DEFAULT_META"))


def _resolve_workers(workers: int | None = None) -> int:
    if workers is not None and int(workers) > 0:
        return max(1, min(4, int(workers)))
    return max(1, min(4, os.cpu_count() or 2))

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import sandbox_exec  # noqa: E402
import storyboard as sb  # noqa: E402

ALLOWED_IMPORTS = frozenset({
    "math",
    "struct",
    "cmath",
    "colorsys",
    "random",
    "itertools",
    "functools",
    "statistics",
    "numpy",
    "PIL",
    "PIL.Image",
    "PIL.ImageDraw",
    "PIL.ImageFilter",
    "PIL.ImageFont",
})

FORBIDDEN_CALLS = frozenset({
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
})

FORBIDDEN_ATTRS = frozenset({
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__import__",
    "system",
    "popen",
    "spawn",
    "fork",
})


def validate_film_code_ast(source: str) -> tuple[bool, list[str]]:
    """Statically verify custom Python film code is sandbox-safe before executing it."""
    errors: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, [f"syntax error at line {exc.lineno}: {exc.msg}"]

    has_render_frame = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "render_frame":
            has_render_frame = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                top = mod.split(".")[0]
                if mod not in ALLOWED_IMPORTS and top not in ALLOWED_IMPORTS:
                    errors.append(f"forbidden import: {mod}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if mod not in ALLOWED_IMPORTS and top not in ALLOWED_IMPORTS:
                errors.append(f"forbidden from-import: {mod}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in FORBIDDEN_CALLS:
                errors.append(f"forbidden builtin call: {fn.id}()")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                errors.append(f"forbidden attribute access: .{node.attr}")

    if not has_render_frame:
        errors.append("film renderer must define `def render_frame(t, duration, width, height, meta):`")
    return len(errors) == 0, errors


def _write_png_rgb(path: Path, width: int, height: int, rgb_bytes: bytes) -> Path:
    """Write an RGB24 buffer to PNG using pure stdlib zlib (zero external dependencies)."""
    stride = width * 3
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        raw[y * (stride + 1)] = 0
        src0 = y * stride
        raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgb_bytes[src0 : src0 + stride]

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b"")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(png)
    return dest


def _stitch_rgb_contact_sheet(
    tiles: list[tuple[int, int, bytes]],
    out_path: Path,
    *,
    cols: int = 3,
    gap: int = 8,
    bg: tuple[int, int, int] = (14, 17, 24),
) -> Path:
    """Stitch equal-sized RGB24 tiles into a clean grid PNG."""
    if not tiles:
        raise ValueError("no tiles to stitch")
    tw, th, _ = tiles[0]
    n = len(tiles)
    c = min(cols, n)
    r = (n + c - 1) // c
    W = c * tw + (c + 1) * gap
    H = r * th + (r + 1) * gap
    canvas = bytearray(bytes(bg) * (W * H))
    for idx, (w, h, buf) in enumerate(tiles):
        if w != tw or h != th:
            continue
        col = idx % c
        row = idx // c
        x0 = gap + col * (tw + gap)
        y0 = gap + row * (th + gap)
        for y in range(th):
            dst = ((y0 + y) * W + x0) * 3
            src = y * tw * 3
            canvas[dst : dst + tw * 3] = buf[src : src + tw * 3]
    return _write_png_rgb(out_path, W, H, bytes(canvas))


def _palette_from_prompt(prompt: str, hdri: str = "studio_softbox") -> dict[str, tuple[int, int, int]]:
    low = f"{prompt} {hdri}".lower()
    if any(k in low for k in ("neon", "cyber", "night", "twilight", "sci-fi", "quantum", "space")):
        return {
            "bg0": (8, 13, 28),
            "bg1": (20, 32, 64),
            "accent": (56, 214, 245),
            "accent2": (244, 114, 182),
            "glow": (253, 224, 71),
        }
    if any(k in low for k in ("gold", "forge", "ember", "sunset", "warm", "fire", "dragon", "knight")):
        return {
            "bg0": (22, 13, 12),
            "bg1": (56, 28, 18),
            "accent": (245, 158, 11),
            "accent2": (239, 68, 68),
            "glow": (254, 243, 199),
        }
    return {
        "bg0": (14, 20, 28),
        "bg1": (30, 46, 62),
        "accent": (52, 211, 153),
        "accent2": (96, 165, 250),
        "glow": (250, 245, 235),
    }


def default_procedural_film_code(spec: dict[str, Any]) -> str:
    """Return a clean, editable, sandbox-compliant Python procedural film script.

    Drives a physical cause-and-effect kinetic miniature (pendulum striker -> resonant ring
    cascade -> luminous radial shockwave -> calm harmonic resolution) on one shared clock `t`.
    Uses vectorized NumPy when available for high-speed HD renders and falls back to pure Python.
    """
    pal = _palette_from_prompt(
        str(spec.get("title") or "") + " " + str(spec.get("narration") or ""),
        str(spec.get("hdri") or ""),
    )
    meta_json = json.dumps({
        "title": str(spec.get("title") or "AgentRig Custom Film"),
        "causal_arc": str(spec.get("causal_arc") or "An impulse strikes the core, so every ring cascades into light."),
        "palette": pal,
        "shot_joins": [round(float(s.get("end", 0.0)), 3) for s in (spec.get("shots") or [])[:-1]],
    })
    return f'''"""Auto-generated editable `custom_code` film script (`agentrig-video` / `make-the-film`).

Edit `render_frame(t, duration, width, height, meta)` or `synthesize_stereo_audio(duration, sr, meta)`
and re-run via `verify/video/custom_film.py` to iterate on picture and synced sound on one clock.
"""
import math
import struct

try:
    import numpy as np
except Exception:
    np = None

DEFAULT_META = {meta_json}


def _smoothstep(a, b, x):
    u = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return u * u * (3.0 - 2.0 * u)


def _scene_state(t, duration):
    """Single shared causal clock driving BOTH picture and audio."""
    u = max(0.0, min(1.0, t / max(0.5, duration)))
    impact_u = 0.42
    if u < 0.32:
        k = _smoothstep(0.0, 0.32, u)
        arm_angle = -0.35 - 0.95 * k
        strike_energy = 0.08 * k
    elif u < impact_u:
        k = _smoothstep(0.32, impact_u, u)
        arm_angle = -1.30 + 1.30 * (k * k)
        strike_energy = 0.08 + 0.92 * k
    else:
        dt = u - impact_u
        arm_angle = 0.55 * math.sin(dt * 14.0) * math.exp(-dt * 4.5)
        strike_energy = math.exp(-dt * 3.2)

    ripple_r = max(0.0, (u - impact_u) * 1.85) if u >= impact_u else 0.0
    cam_zoom = 1.0 + 0.18 * _smoothstep(0.15, 0.45, u) - 0.10 * _smoothstep(0.68, 0.98, u)
    return u, arm_angle, strike_energy, ripple_r, cam_zoom


def render_frame(t, duration, width, height, meta=None):
    """Render one RGB24 frame (`bytes`, length `width * height * 3`) at time `t` seconds."""
    m = meta or DEFAULT_META
    pal = m.get("palette") or DEFAULT_META["palette"]
    bg0 = pal["bg0"]
    bg1 = pal["bg1"]
    acc = pal["accent"]
    acc2 = pal["accent2"]
    glow = pal["glow"]

    u, arm_angle, strike_energy, ripple_r, cam_zoom = _scene_state(t, duration)
    aspect = float(width) / float(max(1, height))

    pivot_x, pivot_y = -0.58 * min(1.0, aspect), -0.56
    arm_len = 0.62
    tip_x = pivot_x + math.sin(arm_angle + 0.92) * arm_len
    tip_y = pivot_y + math.cos(arm_angle + 0.92) * arm_len

    if np is not None:
        xs = np.linspace(-aspect, aspect, width, dtype=np.float32) / cam_zoom
        ys = np.linspace(-1.0, 1.0, height, dtype=np.float32) / cam_zoom
        xx, yy = np.meshgrid(xs, ys)

        rr = np.sqrt(xx * xx + yy * yy)
        grad = np.clip(1.0 - rr * 0.52 + 0.14 * (-yy), 0.0, 1.0)
        r = bg0[0] + (bg1[0] - bg0[0]) * grad
        g = bg0[1] + (bg1[1] - bg0[1]) * grad
        b = bg0[2] + (bg1[2] - bg0[2]) * grad

        floor_mask = yy > 0.38
        if np.any(floor_mask):
            fy = np.maximum(0.05, yy - 0.36)
            grid_x = np.abs(np.sin((xx / fy) * 3.14159 * 0.85))
            grid_z = np.abs(np.sin((1.0 / fy) * 1.4 - u * 4.0))
            grid_line = ((grid_x < 0.06) | (grid_z < 0.06)).astype(np.float32) * (0.28 * np.clip(1.0 - fy * 1.2, 0.0, 1.0))
            r = np.where(floor_mask, r + acc[0] * grid_line, r)
            g = np.where(floor_mask, g + acc[1] * grid_line, g)
            b = np.where(floor_mask, b + acc[2] * grid_line, b)

        core_r = 0.14 + 0.065 * strike_energy
        core_glow = np.exp(-((rr / max(0.04, core_r)) ** 2) * 1.8) * (0.55 + 0.85 * strike_energy)
        core_solid = np.clip((core_r - rr) * 36.0, 0.0, 1.0)
        r += acc[0] * core_glow + glow[0] * core_solid * 0.85
        g += acc[1] * core_glow + glow[1] * core_solid * 0.85
        b += acc[2] * core_glow + glow[2] * core_solid * 0.85

        if ripple_r > 0.01:
            for ring_i in range(3):
                rad = ripple_r - ring_i * 0.16
                if rad > 0.02:
                    fade = math.exp(-rad * 1.35) * (1.0 - ring_i * 0.22)
                    ring_band = np.exp(-(((rr - rad) / 0.032) ** 2)) * fade
                    c_use = acc if ring_i % 2 == 0 else acc2
                    r += c_use[0] * ring_band * 1.15
                    g += c_use[1] * ring_band * 1.15
                    b += c_use[2] * ring_band * 1.15

        for i in range(8):
            ang = i * (2.0 * math.pi / 8.0) + u * 1.45
            orbit_rad = 0.44 + 0.06 * math.sin(u * 6.283 + i)
            nx = math.cos(ang) * orbit_rad
            ny = math.sin(ang) * orbit_rad * 0.68
            d2 = (xx - nx) ** 2 + (yy - ny) ** 2
            excited = 1.0 if ripple_r >= orbit_rad * 0.85 else 0.25
            node_glow = np.exp(-d2 / (0.0028 + 0.003 * excited)) * (0.45 + 0.9 * excited)
            r += acc2[0] * node_glow + glow[0] * np.exp(-d2 / 0.0005) * excited
            g += acc2[1] * node_glow + glow[1] * np.exp(-d2 / 0.0005) * excited
            b += acc2[2] * node_glow + glow[2] * np.exp(-d2 / 0.0005) * excited

        dx = tip_x - pivot_x
        dy = tip_y - pivot_y
        l2 = max(1e-6, dx * dx + dy * dy)
        proj = np.clip(((xx - pivot_x) * dx + (yy - pivot_y) * dy) / l2, 0.0, 1.0)
        dist_seg = np.sqrt((xx - (pivot_x + proj * dx)) ** 2 + (yy - (pivot_y + proj * dy)) ** 2)
        arm_mask = np.clip((0.022 - dist_seg) * 90.0, 0.0, 1.0)
        r = r * (1.0 - arm_mask * 0.7) + glow[0] * arm_mask * 0.85
        g = g * (1.0 - arm_mask * 0.7) + glow[1] * arm_mask * 0.85
        b = b * (1.0 - arm_mask * 0.7) + glow[2] * arm_mask * 0.85

        d_tip = np.sqrt((xx - tip_x) ** 2 + (yy - tip_y) ** 2)
        orb = np.clip((0.075 - d_tip) * 50.0, 0.0, 1.0)
        orb_halo = np.exp(-((d_tip / 0.14) ** 2)) * (0.5 + 0.7 * strike_energy)
        r += acc[0] * orb_halo + glow[0] * orb
        g += acc[1] * orb_halo + glow[1] * orb
        b += acc[2] * orb_halo + glow[2] * orb

        vig = np.clip(1.08 - 0.28 * (rr * rr), 0.55, 1.0)
        rgb = np.stack([
            np.clip(r * vig, 0, 255),
            np.clip(g * vig, 0, 255),
            np.clip(b * vig, 0, 255),
        ], axis=-1).astype(np.uint8)
        return rgb.tobytes()

    out = bytearray(width * height * 3)
    inv_w = 2.0 * aspect / max(1, width - 1)
    inv_h = 2.0 / max(1, height - 1)
    idx = 0
    for py in range(height):
        y = (-1.0 + py * inv_h) / cam_zoom
        for px in range(width):
            x = (-aspect + px * inv_w) / cam_zoom
            dist = math.hypot(x, y)
            grad = max(0.0, min(1.0, 1.0 - dist * 0.55))
            r = bg0[0] + (bg1[0] - bg0[0]) * grad
            g = bg0[1] + (bg1[1] - bg0[1]) * grad
            b = bg0[2] + (bg1[2] - bg0[2]) * grad
            core = math.exp(-((dist / (0.16 + 0.06 * strike_energy)) ** 2) * 2.0) * (0.6 + 0.8 * strike_energy)
            r += acc[0] * core
            g += acc[1] * core
            b += acc[2] * core
            if ripple_r > 0.02:
                rb = math.exp(-(((dist - ripple_r) / 0.04) ** 2)) * math.exp(-ripple_r * 1.2)
                r += acc2[0] * rb
                g += acc2[1] * rb
                b += acc2[2] * rb
            dtip = math.hypot(x - tip_x, y - tip_y)
            if dtip < 0.09:
                k = (0.09 - dtip) / 0.09
                r += glow[0] * k
                g += glow[1] * k
                b += glow[2] * k
            out[idx] = int(max(0, min(255, r)))
            out[idx + 1] = int(max(0, min(255, g)))
            out[idx + 2] = int(max(0, min(255, b)))
            idx += 3
    return bytes(out)


def synthesize_stereo_audio(duration, sr=44100, meta=None):
    """Generate stereo int16 PCM bytes synced to `_scene_state` with safe -1.9 dBFS ceiling."""
    n = max(1, int(round(duration * sr)))
    impact_t = duration * 0.42
    chime_freqs = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50, 1174.66, 1318.51]
    peak_ceiling = 0.80

    if np is not None:
        t = np.arange(n, dtype=np.float64) / float(sr)
        u = t / max(0.5, duration)
        env_master = np.minimum(1.0, t / 0.12) * np.minimum(1.0, (duration - t) / 0.25)
        env_master = np.clip(env_master, 0.0, 1.0)

        left = 0.16 * np.sin(2.0 * math.pi * 130.81 * t) + 0.10 * np.sin(2.0 * math.pi * 196.00 * t)
        right = 0.16 * np.sin(2.0 * math.pi * 131.35 * t) + 0.10 * np.sin(2.0 * math.pi * 195.40 * t)

        pre = np.clip(1.0 - np.abs(u - 0.37) / 0.12, 0.0, 1.0)
        sweep = 0.22 * pre * np.sin(2.0 * math.pi * (110.0 + 380.0 * u) * t)
        left += sweep * 0.85
        right += sweep * 1.0

        dt_imp = np.maximum(0.0, t - impact_t)
        imp_mask = (t >= impact_t).astype(np.float64)
        sub_boom = imp_mask * 0.42 * np.exp(-dt_imp * 5.2) * np.sin(2.0 * math.pi * (95.0 - 40.0 * np.minimum(1.0, dt_imp)) * dt_imp)
        left += sub_boom
        right += sub_boom

        for idx, freq in enumerate(chime_freqs):
            ct = impact_t + 0.04 + idx * (duration * 0.055)
            cdt = np.maximum(0.0, t - ct)
            cm = (t >= ct).astype(np.float64)
            tone = cm * 0.16 * np.exp(-cdt * 3.8) * (np.sin(2.0 * math.pi * freq * cdt) + 0.35 * np.sin(2.0 * math.pi * freq * 2.0 * cdt))
            pan = 0.25 + 0.50 * (idx / max(1, len(chime_freqs) - 1))
            left += tone * (1.0 - pan * 0.6)
            right += tone * (0.4 + pan * 0.6)

        left *= env_master
        right *= env_master
        pk = max(1e-6, float(max(np.max(np.abs(left)), np.max(np.abs(right)))))
        scale = min(1.0, peak_ceiling / pk)
        pcm = np.empty((n, 2), dtype=np.int16)
        pcm[:, 0] = np.clip(left * scale * 32767.0, -32767, 32767).astype(np.int16)
        pcm[:, 1] = np.clip(right * scale * 32767.0, -32767, 32767).astype(np.int16)
        return pcm.tobytes()

    buf = bytearray(n * 4)
    for i in range(n):
        ti = i / float(sr)
        env = min(1.0, ti / 0.12) * min(1.0, max(0.0, (duration - ti) / 0.25))
        s_l = 0.20 * math.sin(2.0 * math.pi * 130.81 * ti)
        s_r = 0.20 * math.sin(2.0 * math.pi * 131.35 * ti)
        if ti >= impact_t:
            dt = ti - impact_t
            boom = 0.40 * math.exp(-dt * 5.0) * math.sin(2.0 * math.pi * 78.0 * dt)
            chime = 0.22 * math.exp(-dt * 3.2) * math.sin(2.0 * math.pi * 523.25 * dt)
            s_l += boom + chime * 0.9
            s_r += boom + chime
        li = int(max(-32767, min(32767, s_l * env * peak_ceiling * 32767.0)))
        ri = int(max(-32767, min(32767, s_r * env * peak_ceiling * 32767.0)))
        struct.pack_into("<hh", buf, i * 4, li, ri)
    return bytes(buf)
'''


def _safe_import(name: str, globals_dict: Any = None, locals_dict: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    top = str(name).split(".")[0]
    if name not in ALLOWED_IMPORTS and top not in ALLOWED_IMPORTS:
        raise ImportError(f"import '{name}' is blocked by custom_film sandbox")
    return __import__(name, globals_dict, locals_dict, fromlist, level)


def _load_sandboxed_module(source: str) -> tuple[dict[str, Any] | None, list[str]]:
    ok, errs = validate_film_code_ast(source)
    if not ok:
        return None, errs
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "__import__": _safe_import,
    }
    ns: dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(source, "<film_renderer.py>", "exec"), ns, ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return None, [f"runtime load error: {exc}"]
    if not callable(ns.get("render_frame")):
        return None, ["missing callable render_frame"]
    return ns, []


FRAMES_PER_BATCH = 12
BATCH_TIMEOUT_S = 300


class _BuiltinFilm:
    """The film script this module generates itself; trusted, so it runs in this process."""

    def __init__(self, source: str, duration: float) -> None:
        self.source, self.duration = source, duration
        ns, errs = _load_sandboxed_module(source)
        if ns is None:
            raise ValueError("; ".join(errs))
        self._ns, self._meta = ns, ns.get("DEFAULT_META")

    def frames(self, specs: list[tuple[float, int, int]]) -> list[bytes]:
        return [self._ns["render_frame"](ts, self.duration, w, h, self._meta) for ts, w, h in specs]

    def audio(self, sr: int) -> bytes | None:
        fn = self._ns.get("synthesize_stereo_audio")
        return fn(self.duration, sr, self._meta) if callable(fn) else None

    def stream(self, specs: list[tuple[float, int, int]], workers: int):
        if workers <= 1 or len(specs) < 8:
            for spec in specs:
                yield self.frames([spec])[0]
            return
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_custom_worker,
                                 initargs=(self.source,)) as pool:
            for i in range(0, len(specs), workers * 4):
                tasks = [(ts, self.duration, w, h) for ts, w, h in specs[i:i + workers * 4]]
                yield from pool.map(_render_custom_frame_worker, tasks)


class _SandboxedFilm:
    """A custom film script. It is never executed in this process."""

    def __init__(self, source: str, duration: float) -> None:
        ok, errs = validate_film_code_ast(source)
        if not ok:
            raise ValueError("; ".join(errs))
        self.source, self.duration = source, duration

    def _run(self, specs: list[tuple[float, int, int]], audio_sr: int = 0) -> tuple[list[bytes], bytes | None]:
        with tempfile.TemporaryDirectory(prefix="agentrig_film_") as td:
            wd = Path(td).resolve()
            (wd / "film.py").write_text(self.source, encoding="utf-8")
            (wd / "job.json").write_text(json.dumps(
                {"duration": self.duration, "frames": specs, "audio_sr": audio_sr}), encoding="utf-8")
            proc, _kind = sandbox_exec.run_untrusted(
                [sys.executable, str(HERE / "film_worker.py"), str(wd)], wd, timeout=BATCH_TIMEOUT_S,
                read_paths=[HERE.parent, Path(sys.prefix), Path(sys.base_prefix)],
            )
            if proc.returncode != 0:
                raise RuntimeError(f"film script failed rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
            frames = [self._read(wd / f"frame_{i}.rgb", w * h * 3) for i, (_ts, w, h) in enumerate(specs)]
            pcm = wd / "audio.pcm"
            return frames, (self._read(pcm) if audio_sr and pcm.exists() else None)

    @staticmethod
    def _read(path: Path, size: int | None = None) -> bytes:
        # The script controls this folder: a symlink could point at a file only the parent can read.
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"film script did not write {path.name}")
        if size is not None and path.stat().st_size != size:
            raise RuntimeError(f"{path.name}: expected {size} RGB bytes, got {path.stat().st_size}")
        return path.read_bytes()

    def frames(self, specs: list[tuple[float, int, int]]) -> list[bytes]:
        return self._run(specs)[0]

    def audio(self, sr: int) -> bytes | None:
        return self._run([], audio_sr=sr)[1]

    def stream(self, specs: list[tuple[float, int, int]], workers: int):
        batches = [specs[i:i + FRAMES_PER_BATCH] for i in range(0, len(specs), FRAMES_PER_BATCH)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(batches), workers):  # bounded: at most `workers` batches in memory
                for frames in pool.map(self.frames, batches[i:i + workers]):
                    yield from frames


def _prove_film(film: Any, duration: float, w: int, h: int) -> tuple[bool, dict[str, Any], bytes]:
    """Render one proof frame. (ok, stats, rgb bytes)"""
    try:
        rgb = film.frames([(duration * 0.44, w, h)])[0]
        ok, stats = _check_frame_non_degenerate(rgb, w, h)
        return ok, stats, rgb
    except Exception as exc:  # noqa: BLE001 - any failure of the script means "use the built-in film"
        return False, {"error": f"{type(exc).__name__}: {exc}"}, b""


def _check_frame_non_degenerate(rgb_bytes: bytes, width: int, height: int) -> tuple[bool, dict[str, Any]]:
    expected = width * height * 3
    if not isinstance(rgb_bytes, (bytes, bytearray)) or len(rgb_bytes) != expected:
        return False, {"error": f"expected {expected} RGB bytes, got {len(rgb_bytes) if isinstance(rgb_bytes, (bytes, bytearray)) else type(rgb_bytes).__name__}"}
    step = max(3, (len(rgb_bytes) // 600) // 3 * 3)
    lums: list[float] = []
    for i in range(0, len(rgb_bytes) - 2, step):
        lums.append(0.299 * rgb_bytes[i] + 0.587 * rgb_bytes[i + 1] + 0.114 * rgb_bytes[i + 2])
    mean_lum = sum(lums) / max(1, len(lums))
    var = sum((x - mean_lum) ** 2 for x in lums) / max(1, len(lums))
    std_lum = math.sqrt(var)
    ok = mean_lum >= 4.0 and std_lum >= 2.5
    return ok, {"mean_luma": round(mean_lum, 2), "std_luma": round(std_lum, 2)}


def _write_stereo_wav(wav_path: Path, pcm_bytes: bytes, sr: int = 44100) -> Path:
    dest = Path(wav_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    return dest


def render_custom_film(
    spec: dict[str, Any],
    outdir: Path,
    *,
    custom_code: str | None = None,
    diagnostic_only: bool = True,
    scale: float = 0.5,
    wav_path: Path | None = None,
    out_mp4: Path | None = None,
    workers: int = 0,
) -> dict[str, Any]:
    """Execute the `custom_code` pipeline: AST check -> Step 2 proof frame -> contact sheet -> parallel MP4 pipe."""
    eff_workers = _resolve_workers(workers)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    duration = max(1.0, float(spec.get("duration_s") or 6.0))
    fps = int(spec.get("fps") or 24)
    w, h = sb.resolve_resolution(str(spec.get("aspect") or "16:9"), scale=scale)
    try:
        import numpy  # noqa: F401
        has_numpy = True
    except Exception:  # noqa: BLE001
        has_numpy = False
    if not has_numpy and (w > 240 or h > 240):
        ratio = 180.0 / float(max(w, h))
        w = max(80, int(w * ratio) // 2 * 2)
        h = max(80, int(h * ratio) // 2 * 2)

    default_code = default_procedural_film_code(spec)
    proof_w = min(w, 320) // 2 * 2
    proof_h = min(h, 240) // 2 * 2
    sr = 44100 if has_numpy else 8000
    used_fallback = False
    fallback_reason = ""
    film: Any = None
    pcm: bytes | None = None
    sheet_frames: list[bytes] = []
    tile_w = min(w, 320) // 2 * 2
    tile_h = max(80, int(round(tile_w * (h / float(max(1, w))))) // 2 * 2)
    sheet_specs = [(ts, tile_w, tile_h) for ts in sb.sample_diagnostic_times(spec, count=6)]
    proof_ok, proof_stats, proof_rgb = False, {}, b""

    if custom_code and custom_code.strip():
        try:
            film = _SandboxedFilm(custom_code, duration)
        except ValueError as exc:
            fallback_reason = str(exc)
        else:
            proof_ok, proof_stats, proof_rgb = _prove_film(film, duration, proof_w, proof_h)
            if proof_ok:
                try:
                    pcm = film.audio(sr)
                    sheet_frames = film.frames(sheet_specs)
                except Exception as exc:  # noqa: BLE001 - same rule as the proof frame
                    proof_ok, fallback_reason = False, f"audio or contact sheet failed: {type(exc).__name__}: {exc}"
            else:
                fallback_reason = f"proof frame check failed: {proof_stats}"
        used_fallback = not proof_ok
    if not proof_ok:
        try:
            film = _BuiltinFilm(default_code, duration)
        except ValueError as exc:
            return {"status": "FAIL", "errors": [str(exc)]}
        proof_ok, proof_stats, proof_rgb = _prove_film(film, duration, proof_w, proof_h)
        pcm = film.audio(sr)
        sheet_frames = film.frames(sheet_specs)

    script_path = out / "film_renderer.py"
    script_path.write_text(film.source, encoding="utf-8")

    proof_path = _write_png_rgb(out / "proof_frame.png", proof_w, proof_h, proof_rgb) if proof_ok else None

    dest_wav = Path(wav_path) if wav_path else (out / "audio.wav")
    if pcm is not None:
        _write_stereo_wav(dest_wav, pcm, sr=sr)

    tiles = [(tile_w, tile_h, rgb) for rgb in sheet_frames]
    sheet_path = _stitch_rgb_contact_sheet(tiles, out / "contact_sheet.png", cols=3)

    mp4_rep: dict[str, Any] = {"status": "SKIPPED", "reason": "diagnostic_only=True"}
    if not diagnostic_only:
        ffmpeg = shutil.which("ffmpeg")
        target_mp4 = Path(out_mp4) if out_mp4 else (out / "output.mp4")
        if not ffmpeg:
            mp4_rep = {"status": "SKIPPED", "reason": "ffmpeg not installed"}
        else:
            total_frames = max(1, int(round(duration * fps)))
            cmd = [
                ffmpeg, "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                "-i", str(dest_wav),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", "-threads", "0",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(target_mp4),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            render_error = ""
            try:
                for rgb_frame in film.stream([(fi / float(fps), w, h) for fi in range(total_frames)], eff_workers):
                    proc.stdin.write(rgb_frame)
            except Exception as exc:  # noqa: BLE001 - reported below; a partial film is not a pass
                render_error = f"{type(exc).__name__}: {exc}"
            try:
                proc.stdin.close()
            except OSError as exc:
                render_error = render_error or f"{type(exc).__name__}: {exc}"
            stderr = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace").strip()
            rc = proc.wait(timeout=300)
            if render_error:
                target_mp4.unlink(missing_ok=True)
                rc, stderr = rc or 1, f"{render_error} {stderr}".strip()
            if rc == 0 and target_mp4.is_file():
                mp4_rep = {
                    "status": "PASS",
                    "mp4_path": str(target_mp4),
                    "frames_piped": total_frames,
                    "size_bytes": target_mp4.stat().st_size,
                    "width": w,
                    "height": h,
                    "fps": fps,
                }
            else:
                mp4_rep = {"status": "FAIL", "returncode": rc, "stderr": stderr[:400]}

    return {
        "status": "PASS" if proof_ok and sheet_path.is_file() else "FAIL",
        "renderer": "custom_code_numpy" if has_numpy else "custom_code_stdlib",
        "script_path": str(script_path),
        "proof_frame": str(proof_path) if proof_path else None,
        "proof_stats": proof_stats,
        "contact_sheet": str(sheet_path),
        "audio_wav": str(dest_wav),
        "used_fallback": used_fallback,
        "fallback_reason": fallback_reason,
        "mp4": mp4_rep,
        "width": w,
        "height": h,
        "workers_used": eff_workers,
    }
