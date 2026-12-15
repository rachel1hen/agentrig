#!/usr/bin/env python3
"""CPU-first 2D Editorial Explainer & Beat-Synced Tutorial renderer for `agentrig-video`.

Generates:
  1. Per-frame crisp SVG scenes (2D rigged character + stipple/paper grain + UI cards for
     `2d_explainer`, or beat-synced note cards + piano keys + animated 2D hand for `2d_tutorial`).
  2. Diagnostic PNG stills + stitched `contact_sheet.png` (via Playwright Chromium when available,
     with a deterministic pure-Python PNG fallback so headless CPU environments never fail).
  3. Final 30fps H.264/AAC MP4 muxing via `ffmpeg` when installed.
"""

from __future__ import annotations

import html
import json
import math
import os
import shutil
import struct
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def _resolve_workers(workers: int | None = None) -> int:
    if workers is not None and int(workers) > 0:
        return max(1, min(4, int(workers)))
    return max(1, min(4, os.cpu_count() or 2))

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent


def _ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def _active_caption(spec: dict[str, Any], t: float) -> str:
    for cap in (spec.get("captions") or []):
        t0 = float(cap.get("start", 0.0))
        t1 = float(cap.get("end", t0 + 1.0))
        if t0 <= t <= t1:
            return str(cap.get("text") or "").strip()
    return ""


def _active_shot(spec: dict[str, Any], t: float) -> dict[str, Any]:
    shots = spec.get("shots") or []
    for sh in shots:
        if float(sh.get("start", 0.0)) <= t <= float(sh.get("end", 9999.0)):
            return sh
    return shots[-1] if shots else {}


def _active_note(spec: dict[str, Any], t: float) -> dict[str, Any] | None:
    for n in (spec.get("notes") or []):
        t0 = float(n.get("t", 0.0))
        t1 = t0 + float(n.get("dur", 0.35))
        if t0 <= t <= t1:
            return n
    return None


def render_explainer_svg(spec: dict[str, Any], t: float, width: int = 540, height: int = 960) -> str:
    """Render one crisp 2D editorial explainer SVG frame at timestamp `t`."""
    dur = max(0.5, float(spec.get("duration_s") or 6.0))
    frac = max(0.0, min(1.0, t / dur))
    shot = _active_shot(spec, t)
    pose = str(shot.get("pose") or "point_up")
    char = spec.get("character") or {}
    hat_c = html.escape(str(char.get("hat_color") or "#E4673B"))
    sw_c = html.escape(str(char.get("sweater_color") or "#D9D6CF"))
    ink = html.escape(str(char.get("outline_color") or "#1E1D1B"))
    title = html.escape(str(spec.get("title") or "storytelling so"))
    accent = html.escape(str(spec.get("accent_word") or "addictive"))
    caption = html.escape(_active_caption(spec, t))

    # Smooth skeletal arm kinematics (shoulder -> elbow -> hand, guaranteed connected!)
    bob_y = math.sin(t * 2.6) * 5.0
    sh_x, sh_y = 335.0, 770.0 + bob_y
    if pose == "wave_open":
        ang1 = -1.15 + 0.25 * math.sin(t * 6.0)
        ang2 = ang1 - 0.35 + 0.22 * math.cos(t * 6.0)
    elif pose == "point_card":
        ang1 = -1.65 + 0.08 * math.sin(t * 3.0)
        ang2 = ang1 - 0.15
    else:
        ang1 = -1.25 + 0.10 * math.sin(t * 3.2)
        ang2 = ang1 - 0.28

    l1, l2 = 105.0, 95.0
    el_x = sh_x + l1 * math.cos(ang1)
    el_y = sh_y + l1 * math.sin(ang1)
    hd_x = el_x + l2 * math.cos(ang2)
    hd_y = el_y + l2 * math.sin(ang2)

    bar_w = int(310 * _ease_out_cubic(frac))
    mouth_ry = 8.0 + 4.0 * abs(math.sin(t * 7.5))

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <defs>
    <radialGradient id="paperBg" cx="50%" cy="35%" r="75%">
      <stop offset="0%" stop-color="#F6F1E7"/>
      <stop offset="100%" stop-color="#E7DFD2"/>
    </radialGradient>
    <filter id="cardShadow" x="-15%" y="-15%" width="130%" height="140%">
      <feDropShadow dx="0" dy="10" stdDeviation="12" flood-color="#E4673B" flood-opacity="0.18"/>
    </filter>
    <pattern id="stipple" width="6" height="6" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="0.8" fill="{ink}" opacity="0.14"/>
      <circle cx="5" cy="5" r="0.6" fill="{ink}" opacity="0.10"/>
    </pattern>
  </defs>
  <rect width="{width}" height="{height}" fill="url(#paperBg)"/>
  <rect width="{width}" height="{height}" fill="url(#stipple)" opacity="0.45"/>

  <!-- Editorial Headline -->
  <text x="270" y="185" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="38" font-weight="800" fill="{ink}">
    {title} <tspan font-family="Georgia, serif" font-style="italic" font-weight="500" fill="{hat_c}">{accent}</tspan>
  </text>

  <!-- Floating UI Video Card -->
  <g filter="url(#cardShadow)" transform="translate(88, 250)">
    <rect x="0" y="0" width="364" height="220" rx="26" fill="#FFFFFF" stroke="{hat_c}" stroke-width="2.5"/>
    <rect x="12" y="12" width="340" height="196" rx="18" fill="#181817"/>
    <circle cx="182" cy="100" r="24" fill="#FFFFFF" opacity="0.95"/>
    <polygon points="175,89 195,100 175,111" fill="#181817"/>
    <rect x="255" y="126" width="82" height="34" rx="17" fill="#FFFFFF"/>
    <text x="296" y="149" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="15" font-weight="700" fill="#181817">Skip &gt;</text>
    <rect x="26" y="182" width="310" height="7" rx="3.5" fill="#3B3A38"/>
    <rect x="26" y="182" width="{bar_w}" height="7" rx="3.5" fill="{hat_c}"/>
  </g>

  <!-- Articulated 2D Rigged Character -->
  <g transform="translate(0, {bob_y:.1f})">
    <!-- Linked 2-bone right arm -->
    <path d="M {sh_x:.1f} {sh_y:.1f} L {el_x:.1f} {el_y:.1f} L {hd_x:.1f} {hd_y:.1f}"
          fill="none" stroke="{ink}" stroke-width="46" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M {sh_x:.1f} {sh_y:.1f} L {el_x:.1f} {el_y:.1f} L {hd_x:.1f} {hd_y:.1f}"
          fill="none" stroke="{sw_c}" stroke-width="40" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="{hd_x:.1f}" cy="{hd_y:.1f}" r="18" fill="#FBF8F3" stroke="{ink}" stroke-width="3"/>
    <!-- Torso / Sweater -->
    <path d="M 150 960 L 160 760 Q 165 715 270 715 Q 375 715 380 760 L 390 960 Z"
          fill="{sw_c}" stroke="{ink}" stroke-width="3.5"/>
    <path d="M 150 960 L 160 760 Q 165 715 270 715 Q 375 715 380 760 L 390 960 Z" fill="url(#stipple)"/>
    <!-- Neck + Head -->
    <rect x="242" y="685" width="56" height="40" rx="14" fill="#FBF8F3" stroke="{ink}" stroke-width="3"/>
    <circle cx="192" cy="645" r="18" fill="#FBF8F3" stroke="{ink}" stroke-width="3"/>
    <circle cx="348" cy="645" r="18" fill="#FBF8F3" stroke="{ink}" stroke-width="3"/>
    <ellipse cx="270" cy="635" rx="74" ry="72" fill="#FBF8F3" stroke="{ink}" stroke-width="3.5"/>
    <!-- Eyes, Brows, Nose & Animated Mouth -->
    <rect x="225" y="606" width="24" height="6" rx="3" fill="{ink}"/>
    <rect x="291" y="606" width="24" height="6" rx="3" fill="{ink}"/>
    <circle cx="238" cy="628" r="8" fill="{ink}"/>
    <circle cx="302" cy="628" r="8" fill="{ink}"/>
    <circle cx="235" cy="625" r="2.5" fill="#FFFFFF"/>
    <circle cx="299" cy="625" r="2.5" fill="#FFFFFF"/>
    <path d="M 264 644 Q 270 652 276 644" fill="none" stroke="{ink}" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse cx="270" cy="672" rx="22" ry="{mouth_ry:.1f}" fill="#D85B4A" stroke="{ink}" stroke-width="2.5"/>
    <!-- Editorial Beanie / Cap -->
    <path d="M 192 595 Q 200 515 270 515 Q 340 515 348 595 Z" fill="{hat_c}" stroke="{ink}" stroke-width="3.5"/>
    <rect x="184" y="582" width="172" height="24" rx="12" fill="{hat_c}" stroke="{ink}" stroke-width="3.5"/>
  </g>

  <!-- Bottom Subtitle Banner -->
  {f'<rect x="36" y="885" width="468" height="46" rx="12" fill="#181817" opacity="0.82"/><text x="270" y="914" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="16" font-weight="600" fill="#FFFFFF">{caption}</text>' if caption else ''}
</svg>"""


def render_tutorial_svg(spec: dict[str, Any], t: float, width: int = 540, height: int = 960) -> str:
    """Render one beat-synced 2D tutorial/piano SVG frame at timestamp `t`."""
    title = html.escape(str(spec.get("title") or "Carol of the Bells"))
    subtitle = html.escape(str(spec.get("subtitle") or "EASY · ONE FINGER · RIGHT HAND"))
    cards = list(spec.get("card_sequence") or [3, 2, 3, 1])[:4]
    reps = int(spec.get("repeat_count") or 4)
    active = _active_note(spec, t)
    active_key = int(active["key"]) if active else 3
    active_step = int(active.get("step", 0)) if active else -1
    active_bar = int(active.get("bar", 0)) if active else 0
    caption = html.escape(_active_caption(spec, t))

    # Top numbered cue tiles
    tile_svg = []
    for idx, num in enumerate(cards):
        tx = 88 + idx * 94
        is_hit = idx == active_step
        fill = "#F4DFC8" if is_hit else "#FAF6EC"
        stroke = "#C44731" if is_hit else "#6B6153"
        sw = "3.5" if is_hit else "2"
        tile_svg.append(
            f'<rect x="{tx}" y="255" width="78" height="98" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{tx + 39}" y="318" text-anchor="middle" font-family="Georgia, serif" font-size="44" font-weight="700" fill="#231F1B">{num}</text>'
        )

    # Progress dots
    dots_svg = []
    for d in range(max(1, min(8, reps))):
        dx = 248 + d * 20
        col = "#C44731" if d <= active_bar else "#CFC6B8"
        dots_svg.append(f'<circle cx="{dx}" cy="392" r="6" fill="{col}" stroke="#594F43" stroke-width="1.5"/>')

    # Piano keys 1..8
    keys_svg = []
    key_w = 56
    start_x = 46
    for k in range(1, 9):
        kx = start_x + (k - 1) * key_w
        pressed = (active is not None and k == active_key)
        kfill = "#F3DFC6" if pressed else "#FCF8F0"
        ky = 556 if pressed else 550
        keys_svg.append(
            f'<rect x="{kx}" y="{ky}" width="{key_w - 3}" height="295" rx="4" fill="{kfill}" stroke="#2A2622" stroke-width="2.5"/>'
            f'<rect x="{kx + 11}" y="715" width="32" height="36" rx="6" fill="#FFFFFF" stroke="#4D453B" stroke-width="1.8"/>'
            f'<text x="{kx + 27}" y="741" text-anchor="middle" font-family="Georgia, serif" font-size="22" font-weight="700" fill="#231F1B">{k}</text>'
        )

    # Black keys overlay (standard piano pattern)
    black_positions = [0, 1, 3, 4, 5]
    black_svg = []
    for bp in black_positions:
        bx = start_x + bp * key_w + 38
        black_svg.append(f'<rect x="{bx}" y="550" width="32" height="150" rx="4" fill="#635B4F" stroke="#231F1B" stroke-width="2.5"/>')

    # Animated 2D pointing finger smoothly aligned to active_key
    finger_x = start_x + (active_key - 1) * key_w + 27
    press_offset = 10 if active is not None else 0
    finger_y = 768 + press_offset

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <rect width="{width}" height="{height}" fill="#EDE6D8"/>
  <!-- Editorial Top Card -->
  <rect x="34" y="64" width="472" height="390" rx="14" fill="#F7F1E5" stroke="#433C33" stroke-width="2.5"/>
  <text x="270" y="138" text-anchor="middle" font-family="Georgia, serif" font-size="38" font-weight="700" fill="#231F1B">{title}</text>
  <text x="270" y="176" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="14" font-weight="700" letter-spacing="2" fill="#B54935">{subtitle}</text>
  {''.join(tile_svg)}
  <text x="215" y="397" text-anchor="end" font-family="Georgia, serif" font-style="italic" font-size="16" fill="#4D453B">x{reps}</text>
  {''.join(dots_svg)}

  <!-- Piano Bed & Keys -->
  <rect x="0" y="510" width="{width}" height="450" fill="#5D5548"/>
  {''.join(keys_svg)}
  {''.join(black_svg)}

  <!-- Animated 2D Hand & Index Finger -->
  <g transform="translate({finger_x}, {finger_y})">
    <path d="M -14 0 Q 0 -22 14 0 L 22 110 L 65 180 L -45 180 L -22 110 Z"
          fill="#EBC7B2" stroke="#231F1B" stroke-width="2.8" stroke-linejoin="round"/>
    <ellipse cx="0" cy="-2" rx="8" ry="10" fill="#F4D9CA" stroke="#9B6E5B" stroke-width="1.5"/>
  </g>

  {f'<rect x="36" y="896" width="468" height="42" rx="10" fill="#1E1B18" opacity="0.82"/><text x="270" y="922" text-anchor="middle" font-family="Inter, Arial, sans-serif" font-size="15" font-weight="600" fill="#FFFFFF">{caption}</text>' if caption else ''}
</svg>"""


def _spring_ease(x: float) -> float:
    """Critically underdamped spring curve for snappy editorial pop-ins."""
    u = max(0.0, min(1.0, float(x)))
    return 1.0 - math.exp(-7.0 * u) * math.cos(10.5 * u)


def _sample_jaw_open(lipsync: dict[str, Any] | None, t: float) -> float:
    if not isinstance(lipsync, dict):
        return 0.18
    for c in lipsync.get("mouthCues") or []:
        if float(c.get("start", 0.0)) <= t <= float(c.get("end", 0.0)):
            ark = c.get("arkit") if isinstance(c.get("arkit"), dict) else {}
            return float(ark.get("jawOpen", 0.18))
    return 0.08


def render_scene_svg(
    spec: dict[str, Any],
    t: float,
    width: int = 540,
    height: int = 960,
    *,
    lipsync: dict[str, Any] | None = None,
) -> str:
    """General composable 2D scene-graph SVG renderer supporting arbitrary layered elements."""
    theme = spec.get("theme") or {}
    bg = str(theme.get("bg") or "#F3EFE8")
    ink = str(theme.get("ink") or "#181818")
    accent = str(theme.get("accent") or "#E86A33")
    shot = _active_shot(spec, t)
    local_t = max(0.0, t - float(shot.get("start", 0.0)))
    caption = _active_caption(spec, t)
    jaw = _sample_jaw_open(lipsync, t)

    elements = shot.get("elements") if isinstance(shot.get("elements"), list) else []
    if not elements:
        elements = [
            {"type": "headline", "text": shot.get("headline") or spec.get("title", ""), "emphasis": shot.get("emphasis", ""), "y": 0.18},
            {"type": "ui_card", "title": shot.get("manim_formula") or shot.get("card_title") or spec.get("title", ""), "progress": shot.get("card_progress", 0.65), "skip_cta": bool(shot.get("skip_cta", False)), "y": 0.44},
            {"type": "character_2d", "gesture": shot.get("gesture", "point_up"), "y": 0.80},
        ]

    layers: list[str] = []
    for idx, el in enumerate(elements):
        if not isinstance(el, dict):
            continue
        etype = str(el.get("type") or "").strip().lower()
        ey = float(el.get("y", 0.35)) * height
        ex = float(el.get("x", 0.50)) * width
        stagger = _spring_ease(min(1.0, max(0.0, local_t - idx * 0.07) / 0.42))

        if etype == "callout_badge":
            txt_b = html.escape(str(el.get("text") or "LOCAL CPU"))
            bw = max(140, min(width - 60, len(txt_b) * 11 + 36))
            layers.append(
                f'<g transform="translate({ex:.1f},{ey:.1f}) scale({0.85 + 0.15 * stagger:.3f})">'
                f'<rect x="{-bw / 2:.1f}" y="-18" width="{bw:.1f}" height="36" rx="18" fill="{accent}"/>'
                f'<text x="0" y="6" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="14" font-weight="800" fill="#FFFFFF">{txt_b}</text>'
                f"</g>"
            )
        elif etype == "headline":
            main_t = html.escape(str(el.get("text") or ""))
            emph_t = html.escape(str(el.get("emphasis") or ""))
            dy = (1.0 - stagger) * 18.0
            layers.append(
                f'<text x="{width * 0.5:.1f}" y="{ey + dy:.1f}" text-anchor="middle" '
                f'font-family="Inter,Helvetica,Arial,sans-serif" font-size="{int(width * 0.068)}" font-weight="800" fill="{ink}">'
                f'{main_t} <tspan font-family="Georgia,serif" font-style="italic" font-weight="600" fill="{accent}">{emph_t}</tspan></text>'
            )
        elif etype == "diagram_bars":
            bars = el.get("bars") if isinstance(el.get("bars"), list) else []
            card_w = width * 0.82
            card_x = (width - card_w) * 0.5
            card_h = max(130, 56 + len(bars) * 44)
            title_b = html.escape(str(el.get("title") or "Metrics"))
            parts = [
                f'<rect x="{card_x:.1f}" y="{ey:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="20" fill="#FFFFFF" stroke="{ink}" stroke-width="2.5"/>',
                f'<text x="{card_x + 20:.1f}" y="{ey + 32:.1f}" font-family="Inter,Arial,sans-serif" font-size="16" font-weight="800" fill="{ink}">{title_b}</text>',
            ]
            for bi, b in enumerate(bars[:5]):
                lbl = html.escape(str(b.get("label") or f"Item {bi + 1}"))
                val = max(0.05, min(1.0, float(b.get("value", 0.5)))) * stagger
                col = str(b.get("color") or accent)
                by = ey + 52 + bi * 42
                max_bw = card_w - 130
                parts.append(
                    f'<text x="{card_x + 20:.1f}" y="{by + 18:.1f}" font-family="Inter,Arial,sans-serif" font-size="13" font-weight="700" fill="{ink}">{lbl}</text>'
                    f'<rect x="{card_x + 108:.1f}" y="{by + 4:.1f}" width="{max_bw:.1f}" height="18" rx="9" fill="#E8E4DC"/>'
                    f'<rect x="{card_x + 108:.1f}" y="{by + 4:.1f}" width="{max_bw * val:.1f}" height="18" rx="9" fill="{col}"/>'
                )
            layers.append("".join(parts))
        elif etype == "diagram_nodes":
            nodes = el.get("nodes") if isinstance(el.get("nodes"), list) else []
            n_cnt = max(1, min(5, len(nodes)))
            step_y = 62
            nw = width * 0.68
            nx = (width - nw) * 0.5
            parts = []
            for ni, nlabel in enumerate(nodes[:5]):
                ny = ey + ni * step_y
                fill_n = accent if ni == n_cnt - 1 else "#FFFFFF"
                txt_c = "#FFFFFF" if ni == n_cnt - 1 else ink
                parts.append(
                    f'<rect x="{nx:.1f}" y="{ny:.1f}" width="{nw:.1f}" height="42" rx="14" fill="{fill_n}" stroke="{ink}" stroke-width="2.4"/>'
                    f'<text x="{width * 0.5:.1f}" y="{ny + 26:.1f}" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="15" font-weight="700" fill="{txt_c}">{html.escape(str(nlabel))}</text>'
                )
                if ni < n_cnt - 1:
                    parts.append(
                        f'<line x1="{width * 0.5:.1f}" y1="{ny + 42:.1f}" x2="{width * 0.5:.1f}" y2="{ny + step_y:.1f}" stroke="{ink}" stroke-width="2.4"/>'
                    )
            layers.append("".join(parts))
        elif etype == "ui_card":
            cw = width * 0.80
            ch = height * 0.19
            cx = (width - cw) * 0.5
            prog = max(0.05, min(1.0, float(el.get("progress", 0.5)) * stagger))
            title_c = html.escape(str(el.get("title") or spec.get("title", "")))
            layers.append(
                f'<rect x="{cx:.1f}" y="{ey:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="22" fill="#1C1E22" stroke="#FFFFFF" stroke-width="3"/>'
                f'<text x="{cx + 22:.1f}" y="{ey + 40:.1f}" font-family="Inter,Arial,sans-serif" font-size="18" font-weight="700" fill="#FFFFFF">{title_c}</text>'
                f'<rect x="{cx + 22:.1f}" y="{ey + ch - 30:.1f}" width="{cw - 44:.1f}" height="10" rx="5" fill="#3B3E46"/>'
                f'<rect x="{cx + 22:.1f}" y="{ey + ch - 30:.1f}" width="{(cw - 44) * prog:.1f}" height="10" rx="5" fill="{accent}"/>'
            )
        elif etype == "character_2d":
            cx = ex
            cy = ey
            head_r = width * 0.115
            mouth_h = max(4.0, 4.0 + jaw * 16.0)
            arm_angle = -26.0 + 10.0 * math.sin(t * 6.0)
            layers.append(
                f'<g transform="translate({cx:.1f},{cy:.1f})">'
                f'<path d="M {-head_r * 1.3:.1f} {head_r * 0.7:.1f} Q 0 {head_r * 0.4:.1f} {head_r * 1.3:.1f} {head_r * 0.7:.1f} L {head_r * 1.4:.1f} {head_r * 2.2:.1f} L {-head_r * 1.4:.1f} {head_r * 2.2:.1f} Z" fill="#D9D5CD" stroke="{ink}" stroke-width="3"/>'
                f'<g transform="translate({head_r * 1.15:.1f},{head_r * 0.9:.1f}) rotate({arm_angle:.1f})">'
                f'<rect x="-12" y="-76" width="24" height="82" rx="12" fill="#D9D5CD" stroke="{ink}" stroke-width="3"/>'
                f'<circle cx="0" cy="-84" r="13" fill="#FAF6F0" stroke="{ink}" stroke-width="3"/>'
                f"</g>"
                f'<circle cx="0" cy="0" r="{head_r:.1f}" fill="#FAF6F0" stroke="{ink}" stroke-width="3"/>'
                f'<path d="M {-head_r * 1.05:.1f} {-head_r * 0.28:.1f} C {-head_r * 0.95:.1f} {-head_r * 1.35:.1f}, {head_r * 0.95:.1f} {-head_r * 1.35:.1f}, {head_r * 1.05:.1f} {-head_r * 0.28:.1f} Z" fill="{accent}" stroke="{ink}" stroke-width="3"/>'
                f'<circle cx="{-head_r * 0.34:.1f}" cy="{-head_r * 0.05:.1f}" r="5.5" fill="{ink}"/>'
                f'<circle cx="{head_r * 0.34:.1f}" cy="{-head_r * 0.05:.1f}" r="5.5" fill="{ink}"/>'
                f'<ellipse cx="0" cy="{head_r * 0.36:.1f}" rx="{head_r * 0.26:.1f}" ry="{mouth_h:.1f}" fill="#D9534F" stroke="{ink}" stroke-width="2.5"/>'
                f"</g>"
            )
        elif etype == "custom_svg":
            raw_svg = str(el.get("svg") or "")
            if "<script" not in raw_svg.lower() and "onload" not in raw_svg.lower():
                layers.append(f'<g transform="translate({ex:.1f},{ey:.1f})">{raw_svg}</g>')

    cap_svg = ""
    if caption:
        cap_svg = (
            f'<rect x="{width * 0.06:.1f}" y="{height - 76:.1f}" width="{width * 0.88:.1f}" height="52" rx="14" fill="rgba(24,24,24,0.88)"/>'
            f'<text x="{width * 0.5:.1f}" y="{height - 44:.1f}" text-anchor="middle" font-family="Inter,Arial,sans-serif" font-size="16" font-weight="600" fill="#FFFFFF">{html.escape(caption[:60])}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="{bg}"/>'
        + "".join(layers)
        + cap_svg
        + "</svg>"
    )


def render_frame_svg(
    spec: dict[str, Any],
    t: float,
    width: int = 540,
    height: int = 960,
    *,
    lipsync: dict[str, Any] | None = None,
) -> str:
    mode = str(spec.get("mode") or "2d_explainer")
    if mode == "2d_tutorial":
        return render_tutorial_svg(spec, t, width=width, height=height)
    if mode in ("2d_scene", "remotion", "manim", "rive"):
        return render_scene_svg(spec, t, width=width, height=height, lipsync=lipsync)
    return render_explainer_svg(spec, t, width=width, height=height)


def _write_rgb_png(path: Path, width: int, height: int, pixels: bytearray) -> None:
    """Pure-Python 8-bit RGB PNG encoder (zero Pillow/numpy dependencies)."""
    stride = width * 3
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        row_start = y * stride
        raw.extend(pixels[row_start:row_start + stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _render_fallback_png(spec: dict[str, Any], t: float, out_png: Path, width: int = 180, height: int = 320) -> None:
    """Deterministic pure-Python raster preview when Playwright Chromium is absent."""
    mode = str(spec.get("mode") or "2d_explainer")
    dur = max(0.5, float(spec.get("duration_s") or 6.0))
    frac = max(0.0, min(1.0, t / dur))
    bg = (242, 235, 224) if mode == "2d_explainer" else (237, 230, 216)
    accent = (228, 103, 59) if mode == "2d_explainer" else (196, 71, 49)
    dark = (30, 29, 27)
    px = bytearray(bg * (width * height))

    def _fill_rect(x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
        r, g, b = rgb
        for y in range(max(0, y0), min(height, y1)):
            row = y * width * 3
            for x in range(max(0, x0), min(width, x1)):
                idx = row + x * 3
                px[idx] = r
                px[idx + 1] = g
                px[idx + 2] = b

    if mode == "2d_tutorial":
        # Card + highlighted tile + piano bed + active key
        _fill_rect(12, 20, width - 12, int(height * 0.48), (247, 241, 229))
        active = _active_note(spec, t)
        k = int(active["key"]) if active else 3
        step = int(active.get("step", 0)) if active else 0
        tx = 24 + step * 34
        _fill_rect(tx, 76, tx + 26, 118, accent)
        _fill_rect(0, int(height * 0.54), width, height, (93, 85, 72))
        kw = (width - 20) // 8
        for i in range(8):
            kx = 10 + i * kw
            col = accent if (i + 1 == k) else (252, 248, 240)
            _fill_rect(kx + 1, int(height * 0.58), kx + kw - 1, height - 18, col)
    else:
        # Floating video card + progress bar + character silhouette + moving arm
        _fill_rect(26, 74, width - 26, 150, dark)
        _fill_rect(34, 138, 34 + int((width - 68) * frac), 144, accent)
        _fill_rect(54, 210, width - 54, height, (217, 214, 207))
        _fill_rect(64, 174, width - 64, 210, (251, 248, 243))
        _fill_rect(62, 162, width - 62, 178, accent)
        arm_y = int(170 - 20 * math.sin(t * 3.0))
        _fill_rect(width - 54, arm_y, width - 34, 230, (217, 214, 207))

    _write_rgb_png(out_png, width, height, px)


def _find_playwright_node() -> tuple[str | None, Path | None]:
    node = shutil.which("node")
    pw = ROOT / "verify" / "web" / "node_modules" / "playwright"
    if node and pw.is_dir():
        return node, pw
    return None, None


def _render_svgs_with_playwright(
    svg_to_png: list[tuple[Path, Path]],
    width: int,
    height: int,
    *,
    workers: int = 0,
) -> bool:
    """Batch-render SVG files to PNGs in parallel Playwright pages if Chromium is present."""
    node, pw_dir = _find_playwright_node()
    if not node or not pw_dir or not svg_to_png:
        return False
    eff_w = min(_resolve_workers(workers), max(1, len(svg_to_png)))
    jobs = [{"svg": str(s), "png": str(p)} for s, p in svg_to_png]
    js = (
        f"const fs=require('fs'), {{chromium}}=require({json.dumps(str(pw_dir))});"
        f"const jobs={json.dumps(jobs)};"
        f"const W={eff_w};"
        "(async()=>{"
        "  const b=await chromium.launch({headless:true});"
        "  const chunkSize=Math.ceil(jobs.length/W);"
        "  const buckets=[];"
        "  for(let i=0;i<jobs.length;i+=chunkSize) buckets.push(jobs.slice(i,i+chunkSize));"
        "  await Promise.all(buckets.map(async (bucket)=>{"
        f"    const page=await b.newPage({{viewport:{{width:{width},height:{height}}}}});"
        "    for(const j of bucket){"
        "      const svg=fs.readFileSync(j.svg,'utf8');"
        "      await page.setContent('<html><body style=\"margin:0;padding:0;overflow:hidden\">'+svg+'</body></html>');"
        "      await page.screenshot({path:j.png});"
        "    }"
        "    await page.close();"
        "  }));"
        "  await b.close();"
        "})().catch(e=>{console.error(e);process.exit(1);});"
    )
    proc = subprocess.run([node, "-e", js], capture_output=True, text=True, timeout=360)
    return proc.returncode == 0 and all(p.is_file() for _, p in svg_to_png)


def _read_png_rgb_pure(path: Path) -> tuple[int, int, bytes]:
    """Decode an 8-bit RGB/RGBA PNG to (w, h, raw_rgb_bytes) without Pillow."""
    raw = path.read_bytes()
    pos = 8
    w = h = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack_from(">I4s", raw, pos)
        pos += 8
        cdata = raw[pos:pos + clen]
        pos += clen + 4
        if ctype == b"IHDR":
            w, h, _bd, color_type = struct.unpack_from(">IIBB", cdata, 0)
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    bpp = 3 if color_type == 2 else 4
    stride = w * bpp
    dec = zlib.decompress(bytes(idat))
    out_rows: list[bytearray] = []
    idx = 0
    for y in range(h):
        ftype = dec[idx]
        idx += 1
        scan = bytearray(dec[idx:idx + stride])
        idx += stride
        prev = out_rows[y - 1] if y > 0 else bytearray(stride)
        if ftype == 1:
            for x in range(bpp, stride):
                scan[x] = (scan[x] + scan[x - bpp]) & 0xFF
        elif ftype == 2:
            for x in range(stride):
                scan[x] = (scan[x] + prev[x]) & 0xFF
        elif ftype == 3:
            for x in range(stride):
                left = scan[x - bpp] if x >= bpp else 0
                scan[x] = (scan[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif ftype == 4:
            for x in range(stride):
                a = scan[x - bpp] if x >= bpp else 0
                b = prev[x]
                c = prev[x - bpp] if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                scan[x] = (scan[x] + pr) & 0xFF
        out_rows.append(scan)
    rgb = bytearray()
    for row in out_rows:
        if bpp == 3:
            rgb.extend(row)
        else:
            for x in range(0, stride, 4):
                rgb.extend(row[x:x + 3])
    return w, h, bytes(rgb)


def build_contact_sheet_png(frame_paths: list[Path], out_png: Path, *, cols: int = 3, pad: int = 8) -> Path | None:
    """Stitch diagnostic PNG stills into a single contact sheet PNG (pure Python, zero deps)."""
    imgs = [Path(p) for p in frame_paths if Path(p).is_file()]
    if not imgs:
        return None
    decoded = [_read_png_rgb_pure(p) for p in imgs]
    tw, th = decoded[0][0], decoded[0][1]
    cols = max(1, min(cols, len(decoded)))
    rows = (len(decoded) + cols - 1) // cols
    sheet_w = cols * tw + (cols + 1) * pad
    sheet_h = rows * th + (rows + 1) * pad
    canvas = bytearray((24, 24, 28) * (sheet_w * sheet_h))

    for i, (w, h, rgb) in enumerate(decoded):
        r = i // cols
        c = i % cols
        ox = pad + c * (tw + pad)
        oy = pad + r * (th + pad)
        cw = min(w, tw)
        ch = min(h, th)
        for y in range(ch):
            src_row = y * w * 3
            dst_row = ((oy + y) * sheet_w + ox) * 3
            canvas[dst_row:dst_row + cw * 3] = rgb[src_row:src_row + cw * 3]

    dest = Path(out_png)
    _write_rgb_png(dest, sheet_w, sheet_h, canvas)
    return dest


def mux_mp4_ffmpeg(
    frames_dir: Path,
    audio_wav: Path | None,
    out_mp4: Path,
    *,
    fps: int = 30,
    pattern: str = "f_%04d.png",
) -> dict[str, Any]:
    """Encode PNG frame sequence + WAV audio into H.264/AAC MP4 via ffmpeg (skips cleanly if absent)."""
    ff = shutil.which("ffmpeg")
    if not ff:
        return {"status": "SKIPPED", "reason": "ffmpeg not installed in this environment"}
    cmd = [
        ff, "-y",
        "-framerate", str(int(fps)),
        "-i", str(Path(frames_dir) / pattern),
    ]
    if audio_wav and Path(audio_wav).is_file():
        cmd += ["-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "0",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not Path(out_mp4).is_file():
        return {"status": "FAIL", "reason": proc.stderr[-300:] if proc.stderr else f"rc={proc.returncode}"}
    return {"status": "OK", "mp4_path": str(out_mp4), "bytes": Path(out_mp4).stat().st_size}


def render_2d_storyboard(
    spec: dict[str, Any],
    outdir: Path,
    *,
    diagnostic_only: bool = True,
    diagnostic_count: int = 6,
    scale: float = 0.5,
    lipsync: dict[str, Any] | None = None,
    workers: int = 0,
) -> dict[str, Any]:
    """Render diagnostic stills + contact_sheet.png (and optionally full frame sequence) in parallel on CPU."""
    from storyboard import resolve_resolution, sample_diagnostic_times

    eff_workers = _resolve_workers(workers)
    out = Path(outdir)
    stills_dir = out / "diagnostic_stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    w, h = resolve_resolution(spec.get("aspect", "9:16"), scale=scale)
    diag_times = sample_diagnostic_times(spec, count=diagnostic_count)

    svg_png_pairs: list[tuple[Path, Path]] = []
    diag_pngs: list[Path] = []
    for idx, t in enumerate(diag_times, start=1):
        svg_p = stills_dir / f"diag_{idx:02d}.svg"
        png_p = stills_dir / f"diag_{idx:02d}.png"
        svg_p.write_text(render_frame_svg(spec, t, width=w, height=h, lipsync=lipsync), encoding="utf-8")
        svg_png_pairs.append((svg_p, png_p))
        diag_pngs.append(png_p)

    used_playwright = _render_svgs_with_playwright(svg_png_pairs, w, h, workers=eff_workers)
    if not used_playwright:
        fw, fh = max(120, w // 3), max(120, h // 3)
        if eff_workers > 1 and len(diag_times) > 1:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                list(pool.map(lambda args: _render_fallback_png(spec, args[0], args[1], width=fw, height=fh), [(t, p) for t, (_, p) in zip(diag_times, svg_png_pairs)]))
        else:
            for t, (_, png_p) in zip(diag_times, svg_png_pairs):
                _render_fallback_png(spec, t, png_p, width=fw, height=fh)

    sheet_path = build_contact_sheet_png(diag_pngs, out / "contact_sheet.png", cols=3)

    full_frames: list[Path] = []
    if not diagnostic_only:
        fps = int(spec.get("fps") or 30)
        dur = float(spec.get("duration_s") or 6.0)
        nframes = max(1, int(round(dur * fps)))
        fdir = out / "frames"
        fdir.mkdir(parents=True, exist_ok=True)
        full_pairs: list[tuple[Path, Path]] = []
        for fi in range(nframes):
            t = fi / float(fps)
            sp = fdir / f"f_{fi + 1:04d}.svg"
            pp = fdir / f"f_{fi + 1:04d}.png"
            sp.write_text(render_frame_svg(spec, t, width=w, height=h, lipsync=lipsync), encoding="utf-8")
            full_pairs.append((sp, pp))
            full_frames.append(pp)
        if not _render_svgs_with_playwright(full_pairs, w, h, workers=eff_workers):
            fw, fh = max(120, w // 3), max(120, h // 3)
            if eff_workers > 1 and len(full_pairs) > 1:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    list(pool.map(lambda args: _render_fallback_png(spec, args[0], args[1], width=fw, height=fh), [(fi / float(fps), pp) for fi, (_, pp) in enumerate(full_pairs)]))
            else:
                for fi, (_, pp) in enumerate(full_pairs):
                    _render_fallback_png(spec, fi / float(fps), pp, width=fw, height=fh)

    return {
        "renderer": "playwright_svg" if used_playwright else "python_svg_fallback",
        "diagnostic_times": diag_times,
        "diagnostic_stills": [str(p) for p in diag_pngs],
        "contact_sheet": str(sheet_path) if sheet_path else None,
        "full_frame_count": len(full_frames),
        "workers_used": eff_workers,
    }
