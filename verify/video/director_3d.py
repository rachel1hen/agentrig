#!/usr/bin/env python3
"""3D Storyboard Director for `agentrig-video` — composes AgentRig-verified GLBs into multi-shot reels.

Delegates all 3D asset validation to core `agentrig` (`verify/scene_precheck.py`) and prepares:
  1. Validated multi-shot camera + DOF rack-focus + HDRI lighting `shot_plan.json`.
  2. Diagnostic beat stills & `contact_sheet.png` (using `verify/web/render_shots.mjs` when
     Playwright Chromium is available, or deterministic diagnostic preview cards otherwise).
  3. Ready-to-run `ffmpeg` MP4 assembly pipeline.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
for _p in (str(VERIFY_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scene_precheck  # noqa: E402
from render_2d import build_contact_sheet_png, _render_fallback_png  # noqa: E402
from storyboard import resolve_resolution, sample_diagnostic_times  # noqa: E402


CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "three_quarter_wide": {"azimuth_deg": 35.0, "elevation_deg": 12.0, "fov_deg": 38.0, "dist_mult": 2.4},
    "hero_closeup": {"azimuth_deg": 18.0, "elevation_deg": 8.0, "fov_deg": 32.0, "dist_mult": 1.35},
    "rack_focus_orbit": {"azimuth_deg": -28.0, "elevation_deg": 10.0, "fov_deg": 35.0, "dist_mult": 1.85},
    "profile_side": {"azimuth_deg": 90.0, "elevation_deg": 6.0, "fov_deg": 36.0, "dist_mult": 2.2},
}


def validate_3d_assets(spec: dict[str, Any], *, repo_root: Path = ROOT) -> dict[str, Any]:
    """Run core AgentRig programmatic pre-check on every GLB referenced by a 3D storyboard."""
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    for asset in (spec.get("assets") or []):
        if not isinstance(asset, dict):
            continue
        aid = str(asset.get("id") or "asset")
        raw_glb = str(asset.get("glb") or "")
        glb_path = Path(raw_glb)
        if not glb_path.is_absolute():
            glb_path = repo_root / glb_path
        if not glb_path.is_file():
            errors.append(f"asset '{aid}': missing GLB {raw_glb}")
            results.append({"id": aid, "glb": raw_glb, "status": "FAIL", "error": "missing file"})
            continue
        pre = scene_precheck.programmatic_precheck(glb_path)
        if pre.get("status") == "FAIL":
            errors.extend(f"asset '{aid}': {e}" for e in (pre.get("errors") or []))
        results.append({
            "id": aid,
            "glb": str(glb_path),
            "status": pre.get("status"),
            "triangles": (pre.get("stats") or {}).get("triangles"),
            "uv_coverage_pct": (pre.get("stats") or {}).get("uv_coverage_pct"),
            "height_m": (pre.get("stats") or {}).get("height_m"),
        })
    return {"status": "FAIL" if errors else "PASS", "assets": results, "errors": errors}


def build_3d_shot_plan(spec: dict[str, Any], *, repo_root: Path = ROOT) -> dict[str, Any]:
    """Compile a deterministic multi-shot 3D director plan with camera & optical DOF metadata."""
    w, h = resolve_resolution(spec.get("aspect", "9:16"), scale=1.0)
    asset_check = validate_3d_assets(spec, repo_root=repo_root)
    compiled_shots: list[dict[str, Any]] = []
    for idx, sh in enumerate(spec.get("shots") or [], start=1):
        cam_name = str(sh.get("camera") or "three_quarter_wide")
        cam_cfg = dict(CAMERA_PRESETS.get(cam_name, CAMERA_PRESETS["three_quarter_wide"]))
        compiled_shots.append({
            "index": idx,
            "id": str(sh.get("id") or f"shot_{idx}"),
            "start": float(sh.get("start", 0.0)),
            "end": float(sh.get("end", 2.0)),
            "camera_preset": cam_name,
            "camera": cam_cfg,
            "dof_focus_m": float(sh.get("dof_focus_m", 2.0)),
            "caption": str(sh.get("caption") or ""),
        })
    return {
        "mode": "3d_storyboard",
        "title": str(spec.get("title") or "AgentRig 3D Short"),
        "resolution": [w, h],
        "fps": int(spec.get("fps") or 30),
        "duration_s": float(spec.get("duration_s") or 6.0),
        "hdri": str(spec.get("hdri") or "studio_softbox"),
        "asset_validation": asset_check,
        "shots": compiled_shots,
    }


def render_3d_storyboard(
    spec: dict[str, Any],
    outdir: Path,
    *,
    repo_root: Path = ROOT,
    diagnostic_only: bool = True,
) -> dict[str, Any]:
    """Validate AgentRig GLBs, write shot_plan.json, and render diagnostic contact_sheet.png."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    plan = build_3d_shot_plan(spec, repo_root=repo_root)
    plan_path = out / "shot_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    # Try AgentRig's real Three.js Playwright studio renderer on the primary GLB if available
    primary_glb: Path | None = None
    for a in (plan["asset_validation"].get("assets") or []):
        if a.get("status") == "PASS" and a.get("glb"):
            primary_glb = Path(a["glb"])
            break

    contact_sheet: Path | None = None
    renderer_used = "diagnostic_plan_fallback"
    node = shutil.which("node")
    render_js = repo_root / "verify" / "web" / "render_shots.mjs"
    pw_ok = (repo_root / "verify" / "web" / "node_modules" / "playwright").is_dir()

    if primary_glb and node and render_js.is_file() and pw_ok:
        rdir = out / "studio_shots"
        proc = subprocess.run(
            [node, str(render_js), "--file", str(primary_glb), "--outdir", str(rdir), "--mode", "character"],
            cwd=repo_root, capture_output=True, text=True, timeout=240,
        )
        sheet = rdir / "beauty.contact.png"
        if proc.returncode == 0 and sheet.is_file():
            contact_sheet = out / "contact_sheet.png"
            shutil.copy2(sheet, contact_sheet)
            renderer_used = "agentrig_threejs_playwright"

    if contact_sheet is None:
        stills_dir = out / "diagnostic_stills"
        stills_dir.mkdir(parents=True, exist_ok=True)
        diag_times = sample_diagnostic_times(spec, count=6)
        pngs: list[Path] = []
        for idx, t in enumerate(diag_times, start=1):
            pp = stills_dir / f"shot_{idx:02d}.png"
            _render_fallback_png({**spec, "mode": "2d_explainer"}, t, pp, width=180, height=320)
            pngs.append(pp)
        contact_sheet = build_contact_sheet_png(pngs, out / "contact_sheet.png", cols=3)

    return {
        "status": plan["asset_validation"]["status"],
        "renderer": renderer_used,
        "shot_plan": str(plan_path),
        "asset_validation": plan["asset_validation"],
        "contact_sheet": str(contact_sheet) if contact_sheet else None,
        "diagnostic_only": diagnostic_only,
    }
