#!/usr/bin/env python3
"""AgentRig Castle Creation & Backend Evaluation Pipeline (TRELLIS.2 + Hunyuan3D 2.1).

Runs the AgentRig skill's local GPU 3D pipeline on Colab T4 (or workstation/mock env):
  1. Probes compute profile via `verify/improve/local_gen3d.py`.
  2. Invokes `local_gen3d.generate_local_mesh(...)` for `trellis2` and `hunyuan3d`
     against the reference concept image (`docs/agentrig/refs/castle_ref_1.jpg`).
  3. Runs deterministic AgentRig verification (`scene_precheck.py`, `run_pipeline.py`,
     optional headless Chromium renders + `image_metrics.py`) on each candidate.
  4. Selects the best candidate, updates `recipes/castle/v1/` (`castle_source.glb`,
     banner spire placement in `castle.bd`, `stage_comparison.json`), and optionally
     distills Stage-1/Stage-5 knowledge into `skills/state.yml` & `SKILL.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import glb_validate  # noqa: E402
import image_metrics  # noqa: E402
import local_gen3d  # noqa: E402
import run_pipeline  # noqa: E402
import scene_precheck  # noqa: E402
import skill_state  # noqa: E402

CASTLE_PROMPT = (
    "A detailed medieval stone castle with tall central keep, four slate-roofed towers, "
    "arched gatehouse with wooden drawbridge, surrounding water moat, and green grass, "
    "bushes, and trees on the outer bank."
)


def _to_png(src: Path, dst_png: Path) -> Path:
    dst_png.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".png":
        shutil.copy2(src, dst_png)
        return dst_png
    try:
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(src) as im:
            im.convert("RGB").save(dst_png, format="PNG")
        return dst_png
    except Exception:
        shutil.copy2(src, dst_png)
        return dst_png


def _patch_banner_height(bd_path: Path, height_m: float) -> float:
    z = round(min(max(height_m - 0.25, 3.0), 40.0), 2)
    text = bd_path.read_text(encoding="utf-8")
    text = re.sub(
        r'(part_box\([^)]*name="castle_banner"[^)]*at=\()[^)]+\)',
        rf"\g<1>0.0, 0.0, {z})",
        text,
    )
    text = re.sub(
        r'(joint\([^)]*name="banner_joint"[^)]*anchor=\()[^)]+\)',
        rf"\g<1>0.0, 0.0, {z})",
        text,
    )
    bd_path.write_text(text, encoding="utf-8")
    return z


def _score_candidate(ev: dict[str, Any]) -> float:
    if not ev.get("generated"):
        return -1000.0
    score = 0.0
    pre = ev.get("precheck") or {}
    if pre.get("status") == "PASS":
        score += 40.0
    stats = pre.get("stats") or {}
    score += 0.20 * float(stats.get("uv_coverage_pct") or 0.0)
    tris = int(stats.get("triangles") or 0)
    if 5000 <= tris <= 65000:
        score += 15.0
    elif tris > 0:
        score += 5.0
    if int(stats.get("materials") or 0) >= 1:
        score += 5.0
    if int(ev.get("embedded_images") or 0) >= 1:
        score += 10.0
    if (ev.get("pipeline") or {}).get("status") == "PASS":
        score += 20.0
    sim = (ev.get("image_metrics") or {}).get("similarity_score_0_100")
    if isinstance(sim, (int, float)):
        score += 0.15 * float(sim)
    return round(score, 3)


def _evaluate_candidate(
    backend: str,
    glb_path: Path,
    *,
    template_recipe: Path,
    work_root: Path,
    ref_png: Path,
    tri_budget: int = 60000,
    run_renders: bool = False,
) -> dict[str, Any]:
    pre = scene_precheck.programmatic_precheck(glb_path, tri_budget=tri_budget, require_uvs=True)
    khronos = scene_precheck.run_khronos_validator(glb_path)
    gltf_doc, _ = glb_validate.parse_glb(glb_path)
    img_count = len(gltf_doc.get("images") or [])

    ev: dict[str, Any] = {
        "backend": backend,
        "glb": str(glb_path),
        "generated": True,
        "precheck": pre,
        "khronos": khronos,
        "embedded_images": img_count,
    }

    has_engine = bool(run_pipeline.find_engine())
    eval_dir = work_root / f"eval_{backend}"
    r_copy = eval_dir / "recipe"
    if has_engine and template_recipe.is_dir():
        if eval_dir.exists():
            shutil.rmtree(eval_dir, ignore_errors=True)
        shutil.copytree(template_recipe, r_copy)
        shutil.copy2(glb_path, r_copy / "castle_source.glb")
        stats = pre.get("stats") or {}
        if stats.get("height_m"):
            _patch_banner_height(r_copy / "castle.bd", float(stats["height_m"]))

        outdir = eval_dir / "out"
        report_p = eval_dir / "verdict.json"
        cmd = [
            sys.executable,
            str(ROOT / "verify" / "run_pipeline.py"),
            "--manifest", str(r_copy / "manifest.yml"),
            "--outdir", str(outdir),
            "--report", str(report_p),
            "--no-judge",
        ]
        if not run_renders:
            cmd.append("--no-renders")
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
        verdict = json.loads(report_p.read_text(encoding="utf-8")) if report_p.is_file() else {}
        ev["pipeline"] = {
            "rc": proc.returncode,
            "status": verdict.get("status") or ("PASS" if proc.returncode == 0 else "FAIL"),
            "problems": verdict.get("problems") or [],
            "structural_problems": verdict.get("structural_problems") or [],
            "report_path": str(report_p) if report_p.is_file() else "",
        }
        cand_shot = outdir / "renders" / "shots" / "three_quarter.png"
        if not cand_shot.is_file():
            cand_shot = outdir / "renders" / "beauty.contact.png"
        if cand_shot.is_file() and ref_png.is_file():
            try:
                ev["image_metrics"] = image_metrics.compare_images(cand_shot, ref_png)
            except Exception as e:
                ev["image_metrics_error"] = str(e)
    else:
        ev["pipeline"] = {"status": "SKIPPED", "reason": "bonedry native binary not present"}

    ev["rank_score"] = _score_candidate(ev)
    return ev


def run_castle_pipeline(
    *,
    backends: list[str],
    reference_image: Path,
    template_recipe: Path,
    work_dir: Path,
    target_recipe: Path | None = None,
    record_skill: bool = False,
    run_renders: bool = False,
    profile: local_gen3d.ComputeProfile | None = None,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    prof = profile or local_gen3d.detect_local_compute()
    ref_png = _to_png(reference_image, work_dir / "ref_front.png")
    ref_input = reference_image
    try:
        from PIL import Image  # type: ignore[import-not-found]
        from rembg import remove  # type: ignore[import-not-found]

        with Image.open(reference_image) as _im:
            if _im.mode == "RGBA" and _im.getchannel("A").getextrema()[0] < 250:
                ref_rgba = work_dir / "ref_rgba.png"
                _im.save(ref_rgba, format="PNG")
                ref_input = ref_rgba
            else:
                ref_rgba = work_dir / "ref_rgba.png"
                remove(_im.convert("RGB")).save(ref_rgba, format="PNG")
                ref_input = ref_rgba
    except Exception:
        ref_input = reference_image

    design_spec = {}
    ds_path = template_recipe / "design_spec.yml"
    if ds_path.is_file():
        design_spec = yaml.safe_load(ds_path.read_text(encoding="utf-8")) or {}

    evaluations: list[dict[str, Any]] = []
    for backend in backends:
        cand_glb = work_dir / "candidates" / f"castle_{backend}.glb"
        cand_glb.parent.mkdir(parents=True, exist_ok=True)
        print(f"[agentrig:castle] Running backend={backend} on {prof.device} ({prof.gpu_name or 'CPU'})...", flush=True)
        t0 = time.monotonic()
        res = local_gen3d.generate_local_mesh(
            prompt=CASTLE_PROMPT,
            out_glb=cand_glb,
            reference_image=ref_input,
            poly_budget="60000",
            prefer_backend=backend,
            profile=prof,
            strict_backend=True,
        )
        elapsed = round(time.monotonic() - t0, 2)
        log_path = cand_glb.with_suffix(".log")
        if not res.ok or res.fallback_to_procedural or not cand_glb.is_file():
            print(f"[agentrig:castle] {backend} FAILED after {elapsed}s:", flush=True)
            for n in res.notes:
                print(n, flush=True)
            evaluations.append({
                "backend": backend,
                "generated": False,
                "elapsed_s": elapsed,
                "backend_used": res.backend_used,
                "notes": res.notes,
                "log_path": str(log_path) if log_path.is_file() else "",
                "rank_score": -1000.0,
            })
            continue
        print(f"[agentrig:castle] {backend} generated {cand_glb.name} in {elapsed}s", flush=True)
        ev = _evaluate_candidate(
            backend,
            cand_glb,
            template_recipe=template_recipe,
            work_root=work_dir,
            ref_png=ref_png,
            run_renders=run_renders,
        )
        ev["elapsed_s"] = elapsed
        ev["backend_used"] = res.backend_used
        ev["notes"] = res.notes
        evaluations.append(ev)

    evaluations.sort(key=lambda x: float(x.get("rank_score", -1000.0)), reverse=True)
    winner = next((e for e in evaluations if e.get("generated")), None)

    summary: dict[str, Any] = {
        "status": "ok" if winner else "failed",
        "recipe": "castle/v1",
        "reference_image": str(reference_image),
        "compute_profile": prof.to_dict(),
        "candidates": evaluations,
        "winner": winner,
    }

    if winner and target_recipe is not None:
        target_recipe.mkdir(parents=True, exist_ok=True)
        if template_recipe.is_dir() and template_recipe.resolve() != target_recipe.resolve():
            for fn in ("castle.bd", "design_spec.yml", "improve.yml", "manifest.yml", "mesh.py"):
                src_f = template_recipe / fn
                if src_f.is_file():
                    shutil.copy2(src_f, target_recipe / fn)
        win_glb = Path(winner["glb"])
        dest_glb = target_recipe / "castle_source.glb"
        if win_glb.resolve() != dest_glb.resolve():
            shutil.copy2(win_glb, dest_glb)
        stats = (winner.get("precheck") or {}).get("stats") or {}
        if stats.get("height_m") and (target_recipe / "castle.bd").is_file():
            banner_z = _patch_banner_height(target_recipe / "castle.bd", float(stats["height_m"]))
            summary["banner_z"] = banner_z
        comp = {
            "status": "pass" if (winner.get("precheck") or {}).get("status") == "PASS" else "warn",
            "overall_score": winner.get("rank_score"),
            "backend": winner.get("backend"),
            "passed": 1 if (winner.get("precheck") or {}).get("status") == "PASS" else 0,
            "total": 1,
            "candidates": evaluations,
        }
        (target_recipe / "stage_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

        if record_skill and design_spec:
            st_path = ROOT / "skills" / "state.yml"
            st = skill_state.load(st_path)
            skill_state.record_design_spec_knowledge(st, design_spec, comp)
            skill_state.save(st_path, st)
            skill_state.sync_skill_doc(st, repo_root=ROOT)

    (work_dir / "stage_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run AgentRig TRELLIS.2 / Hunyuan3D 2.1 castle pipeline.")
    ap.add_argument("--backends", default="trellis2,hunyuan3d", help="Comma-separated local_gen3d backends")
    ap.add_argument("--reference-image", default=str(ROOT / "docs" / "agentrig" / "refs" / "castle_ref_1.jpg"))
    ap.add_argument("--template-recipe", default=str(ROOT / "recipes" / "castle" / "v1"))
    ap.add_argument("--target-recipe", default=str(ROOT / "recipes" / "castle" / "v1"))
    ap.add_argument("--work-dir", default="/content/agentrig_castle_work")
    ap.add_argument("--record-skill", action="store_true")
    ap.add_argument("--renders", action="store_true", help="Render WebGL views via verify/web/render_shots.mjs")
    args = ap.parse_args(argv)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    summary = run_castle_pipeline(
        backends=backends,
        reference_image=Path(args.reference_image).resolve(),
        template_recipe=Path(args.template_recipe).resolve(),
        work_dir=Path(args.work_dir).resolve(),
        target_recipe=Path(args.target_recipe).resolve() if args.target_recipe else None,
        record_skill=args.record_skill,
        run_renders=args.renders,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
