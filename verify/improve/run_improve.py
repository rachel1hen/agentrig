"""The self-sustaining improve loop.

For one recipe: generate variants, run each through the same strict export and
structural gate the shipped pack passed, judge the survivors, rank them, ask the
decision model what to try next, and publish the best variant's exports with a
ranked report. Nothing is written back to git — the output is an artifact a human
reads and promotes by hand.

Exit codes:
  0  a variant scored strictly better than the shipped pack
  4  nothing beat the shipped pack (report still written)
  2  nothing could be judged (no provider answered the canary)
  1  a hard error, or no engine binary
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import numpy as np  # noqa: E402
except ImportError:  # --list-recipes runs in lightweight CI jobs without numpy
    np = None  # type: ignore[assignment]
import yaml  # noqa: E402

import decide  # noqa: E402
import judge_vision  # noqa: E402
import part_climb  # noqa: E402
import perf_log  # noqa: E402
import providers as prov  # noqa: E402
import rewrite as rw  # noqa: E402
import sweep  # noqa: E402

MIN_PROMOTION_QUALITY = 70.0
MIN_PROMOTION_VISION_RATIO = 0.75

# Running-best comparator margins (quality points). The judge is non-deterministic, so a
# candidate has to clear the current best by a margin before it displaces it, and a
# drop in judge pass count is only tolerated for a clearly larger quality jump.
BEST_QUALITY_MARGIN = 0.5
BEST_PASS_DROP_OVERRIDE = 3.0
# A below-floor variant is saved as a work-in-progress checkpoint when it beats this
# run's base by at least this many quality points (and was confirmed on a re-judge).
CHECKPOINT_MIN_GAIN = 1.0


def beats_running_best(cand_q: float, cand_score: int, best_q: float, best_score: int,
                       *, focus_gain: bool = False) -> bool:
    """Decide whether a candidate replaces the running best inside one improve run.

    Quality is the ranking key (it already weighs the judge pass fraction at 45%), never the
    raw pass count alone: a lucky 1-question swing must not displace a higher-quality
    variant or lower the tracked best. Returns True only for a strict, margin-clearing
    improvement, so the tracked best quality is non-decreasing by construction.
    """
    if cand_q >= best_q + BEST_QUALITY_MARGIN:
        return cand_score >= best_score or cand_q >= best_q + BEST_PASS_DROP_OVERRIDE
    # A verified focus-part gain may take over at equal-or-better quality (never lower).
    return bool(focus_gain and cand_q >= best_q and cand_score >= best_score)


def _rejudge_ratio(provider, manifest: dict, imgs: list, timeout: int) -> float | None:
    """One extra independent judge pass over `imgs`; returns the pass fraction, or None if
    there is nothing to judge or the judge was inconclusive (callers then skip the veto)."""
    if not imgs:
        return None
    try:
        rep = prov.judge_with(provider, manifest, imgs, timeout=timeout)
    except Exception:  # noqa: BLE001 — a flaky confirm pass must never sink the run
        return None
    if rep.get("status") == "INCONCLUSIVE" or not rep.get("checks"):
        return None
    p, t, _ = score_variant(rep)
    return (float(p) / float(t)) if t else None


# Confirmation re-test. The winner is the best of several noisy judge draws, so its selecting
# score is inflated by selection alone. Before a promotion or checkpoint, base and winner are
# both re-scored CONFIRM_RUNS times in the same batch. The repeats are sampled (temperature and
# seed change per repeat): the normal greedy setting returns the same answer every time, which
# would report zero noise. First-pass scores are greedy, so they stay out of both means. The judge's noise is estimated from those repeats, and the gain has to
# exceed a one-sided 5% margin (Student's t, never below BEST_QUALITY_MARGIN).
CONFIRM_RUNS = max(2, int(os.environ.get("AGENTRIG_CONFIRM_RUNS", "3") or 3))
# One-sided 5% critical values of Student's t by degrees of freedom (the noise is estimated
# from a handful of repeats, so the normal 1.645 would let too many equal candidates through).
_T05 = ((1, 6.314), (2, 2.920), (3, 2.353), (4, 2.132), (5, 2.015), (6, 1.943), (7, 1.895),
        (8, 1.860), (9, 1.833), (10, 1.812), (12, 1.782), (15, 1.753), (20, 1.725), (30, 1.697))


def _t05(df: int) -> float:
    """Critical value for df, rounded DOWN to the nearest tabulated df (the stricter side)."""
    best = _T05[0][1]
    for d, v in _T05:
        if d <= df:
            best = v
    return best


def _resolve_reference_image(manifest: dict, rdir_hint: Path | None = None) -> Path | None:
    """The reference photo to score against, or None.

    A photo the scaffolder fetched by itself (`reference_explicit: false`) is only a modelling
    hint: nobody confirmed it shows the wanted subject, so it must not move scores or block a
    promotion. Manifests without the flag predate it and are treated as user-supplied.
    """
    rel = str((manifest or {}).get("reference_image") or "").strip()
    if not rel or manifest.get("reference_explicit") is False:
        return None
    candidates: list[Path] = []
    if rdir_hint is not None:
        candidates.append(Path(rdir_hint) / rel)
    rp = Path(rel)
    candidates.append(rp if rp.is_absolute() else (ROOT / rel))
    for c in candidates:
        if c.is_file():
            return c
    return None



def _pick_front_render(imgs: list[Path]) -> Path | None:
    """Pick the front-facing render PNG if available, otherwise fall back to first render."""
    if not imgs:
        return None
    for p in imgs:
        if p.name.lower() == "front.png":
            return p
    for p in imgs:
        if "front" in p.name.lower():
            return p
    return imgs[0]


def _deterministic_ref_eval(
    manifest: dict,
    recipe_or_out_dir: Path,
    imgs: list[Path],
    ref_img: Path | None,
) -> dict[str, Any]:
    """Run Rust `agentrig-kit critic --ref-image` (or `metrics --foreground`) on the front render."""
    if ref_img is None or not ref_img.is_file() or not imgs:
        return {}
    front_png = _pick_front_render(imgs)
    if front_png is None or not front_png.is_file():
        return {}
    kit_bin = shutil.which("agentrig-kit")
    if not kit_bin:
        cand_kit = ROOT / "kit" / "target" / "release" / ("agentrig-kit.exe" if os.name == "nt" else "agentrig-kit")
        if cand_kit.is_file():
            kit_bin = str(cand_kit)
    if not kit_bin:
        return {}
    ref_thresh = float(manifest.get("ref_fidelity_threshold") or 85.0)
    glb_cand = None
    nf_rel = manifest.get("neural_full_glb")
    for c in (
        recipe_or_out_dir / "out" / f"{str(manifest.get('id') or 'asset').split('/')[0]}.glb",
        recipe_or_out_dir / str(manifest.get("mesh_out") or "build/mesh.glb"),
        recipe_or_out_dir / str(nf_rel or ""),
    ):
        if c and Path(c).is_file():
            glb_cand = Path(c)
            break
    try:
        if glb_cand is not None:
            cmd = [
                kit_bin, "critic",
                "--in", str(glb_cand),
                "--ref-image", str(ref_img),
                "--render", str(front_png),
                "--ref-threshold", f"{ref_thresh:.1f}",
                "--json",
            ]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=30)
            if proc.returncode == 0 and proc.stdout.strip():
                rep = json.loads(proc.stdout)
                rm = rep.get("ref_metrics") if isinstance(rep.get("ref_metrics"), dict) else {}
                return {
                    "ref_fidelity_score": rep.get("ref_fidelity_score") or rm.get("fg_similarity_score_0_100"),
                    "geometry_score": rep.get("geometry_score_0_100"),
                    "fg_head_crop_similarity": rm.get("fg_head_crop_similarity"),
                    "fg_edge_similarity": rm.get("fg_edge_similarity"),
                    "fg_silhouette_iou": rm.get("fg_silhouette_iou"),
                    "aspect_match": rm.get("aspect_match"),
                    "findings": [f for f in (rep.get("findings") or []) if isinstance(f, dict) and str(f.get("code") or "").startswith("ref_")],
                }
        cmd_m = [
            kit_bin, "metrics",
            "--foreground",
            "--a", str(front_png),
            "--b", str(ref_img),
            "--fg-size", "128",
            "--json",
        ]
        proc_m = subprocess.run(cmd_m, cwd=ROOT, capture_output=True, text=True, timeout=30)
        if proc_m.returncode == 0 and proc_m.stdout.strip():
            rm = json.loads(proc_m.stdout)
            return {
                "ref_fidelity_score": rm.get("fg_similarity_score_0_100"),
                "fg_head_crop_similarity": rm.get("fg_head_crop_similarity"),
                "fg_edge_similarity": rm.get("fg_edge_similarity"),
                "fg_silhouette_iou": rm.get("fg_silhouette_iou"),
                "aspect_match": rm.get("aspect_match"),
                "findings": [],
            }
    except Exception:  # noqa: BLE001
        return {}
    return {}


def _ref_quality_adjustment(
    reference_match: float | None,
    same_subject_and_style: bool | None = None,
) -> float:
    if reference_match is None or isinstance(reference_match, bool):
        return 0.0
    ref_frac = max(0.0, min(1.0, float(reference_match) / 100.0))
    adj = (ref_frac - 0.65) * 14.0
    if same_subject_and_style is False:
        adj -= 6.0
    return adj


def _compare_ref_metrics(
    provider,
    manifest: dict,
    imgs: list[Path],
    ref_img: Path,
    *,
    out_sheet: Path | None = None,
    timeout: int = 60,
) -> dict:
    subj = str(manifest.get("kind") or manifest.get("id") or "asset").split("/")[0].replace("_", " ").strip() or "asset"
    return prov.compare_reference_with(
        provider,
        ref_img,
        imgs,
        subj,
        brief=str(manifest.get("brief") or ""),
        out_sheet=out_sheet,
        timeout=timeout,
    )


def _judged_points(
    pass_frac: float,
    craft: float | None,
    craft_weight: float,
    *,
    ref_match: float | None = None,
    same_subject: bool | None = None,
) -> float:
    """The judge-dependent part of quality_score(): the terms that change between repeats."""
    pts = (
        60.0 * pass_frac
        if craft is None
        else 45.0 * pass_frac + craft_weight * max(0.0, min(1.0, float(craft) / 100.0))
    )
    return pts + _ref_quality_adjustment(ref_match, same_subject)


def _rejudge_points(provider, manifest: dict, imgs: list, timeout: int, *,
                    with_craft: bool, craft_weight: float,
                    part_names: list[str] | None = None,
                    with_ref: bool = False, ref_img: Path | None = None,
                    out_sheet: Path | None = None) -> float | None:
    """One fresh judge pass (and critique/reference check, when base had them) -> judged points.
    None when a required call gave no usable result; the caller treats that as NOT confirmed."""
    ratio = _rejudge_ratio(provider, manifest, imgs, timeout)
    if ratio is None:
        return None
    craft = None
    if with_craft:
        try:
            crit = prov.critique_with(provider, manifest, imgs, timeout=timeout, part_names=part_names)
        except Exception:  # noqa: BLE001 - no result is not a pass
            return None
        craft = (crit or {}).get("craftsmanship_score")
        if isinstance(craft, bool) or not isinstance(craft, (int, float)) or craft != craft:
            return None
    ref_match = None
    same_subj = None
    if with_ref and ref_img is not None and ref_img.is_file():
        try:
            rc = _compare_ref_metrics(provider, manifest, imgs, ref_img, out_sheet=out_sheet, timeout=timeout)
        except Exception:  # noqa: BLE001
            return None
        rm = (rc or {}).get("reference_match_score")
        if isinstance(rm, bool) or not isinstance(rm, (int, float)) or rm != rm:
            return None
        ref_match = float(rm)
        same_subj = (rc or {}).get("same_subject_and_style")
    return _judged_points(ratio, craft, craft_weight, ref_match=ref_match, same_subject=same_subj)


def confirm_gain(top_fresh: list[float], base_draws: list[float], fixed_delta: float,
                 *, min_margin: float = BEST_QUALITY_MARGIN) -> dict:
    """Decide whether the winner is better than the base beyond the judge's own noise.

    top_fresh:   judged points of the winner from re-scores made AFTER it was selected.
    base_draws:  judged points of the base from re-scores made in the same batch.
    fixed_delta: winner minus base on the terms that do not change between repeats.
    """
    nt, nb = len(top_fresh), len(base_draws)
    if nt < 2 or nb < 2:
        return {"ok": False, "reason": "too few repeat scores to estimate judge noise"}
    mt, mb = sum(top_fresh) / nt, sum(base_draws) / nb
    ss = sum((x - mt) ** 2 for x in top_fresh) + sum((x - mb) ** 2 for x in base_draws)
    sd = (ss / (nt + nb - 2)) ** 0.5
    margin = max(float(min_margin), _t05(nt + nb - 2) * sd * (1.0 / nt + 1.0 / nb) ** 0.5)
    gain = fixed_delta + mt - mb
    return {"ok": bool(gain >= margin), "gain": round(gain, 3), "margin": round(margin, 3),
            "noise_sd": round(sd, 3), "top_mean": round(mt, 3), "base_mean": round(mb, 3),
            "top_runs": nt, "base_runs": nb}


def confirm_is_hopeless(top_fresh: list[float], base_draws: list[float], fixed_delta: float,
                        planned: int) -> bool:
    """True when the remaining confirmation pair cannot turn this into a confirmed gain.

    Exact for 3 planned pairs. Let X be how far the third difference lies above the mean of the
    first two. With no gain after two, the final gain is at most X/3, while the noise X adds
    raises the margin to at least 0.50 X. Other repeat counts need their own proof.
    """
    if planned != 3 or len(top_fresh) != 2 or len(base_draws) != 2:
        return False
    return fixed_delta + sum(top_fresh) / 2 - sum(base_draws) / 2 <= 0.0


def suspect_questions(variants: list[dict]) -> list[str]:
    """Questions failed by the base and by every judged variant (at least two of them).

    When nothing can pass a question, the question or the judge may be wrong rather than the asset.
    """
    judged = [v for v in variants if v.get("total") and v.get("judge_status") != "INCONCLUSIVE"]
    base = next((v for v in judged if v.get("name") == "base"), None)
    others = [v for v in judged if v.get("name") != "base"]
    if base is None or len(others) < 2:
        return []

    def failed(v: dict) -> list[str]:
        return [str(f["id"]) for f in v.get("failures") or [] if isinstance(f, dict) and f.get("id")]

    return [q for q in dict.fromkeys(failed(base)) if all(q in failed(v) for v in others)]


def resolve_workers(requested: int, model_is_local: bool) -> int:
    """`requested`, or for 0 (auto): 1 for a local model, 3 for a hosted one.

    The local server answers one request at a time, so extra workers only queue behind it.
    """
    if int(requested) > 0:
        return int(requested)
    return 1 if model_is_local else 3


def _regressed_passing_question(base_rec: dict, cand_rec: dict) -> bool:
    """True if candidate broke a previously passing judge question without a net score gain (#47)."""
    if (cand_rec.get("score") or 0) > (base_rec.get("score") or 0):
        return False
    base_fail_ids = {
        str(f.get("id") or f.get("question") or "")
        for f in (base_rec.get("failures") or [])
        if isinstance(f, dict) and (f.get("id") or f.get("question"))
    }
    cand_fail_ids = {
        str(f.get("id") or f.get("question") or "")
        for f in (cand_rec.get("failures") or [])
        if isinstance(f, dict) and (f.get("id") or f.get("question"))
    }
    if cand_fail_ids - base_fail_ids:
        return True
    base_qs = {
        str(q.get("id") or q.get("question") or ""): bool(q.get("passed"))
        for q in (base_rec.get("questions") or [])
        if isinstance(q, dict) and (q.get("id") or q.get("question"))
    }
    cand_qs = {
        str(q.get("id") or q.get("question") or ""): bool(q.get("passed"))
        for q in (cand_rec.get("questions") or [])
        if isinstance(q, dict) and (q.get("id") or q.get("question"))
    }
    for qk, passed in base_qs.items():
        if passed and qk in cand_qs and not cand_qs[qk]:
            return True
    return False
ROOT = Path(__file__).resolve().parent.parent.parent
RECIPES = ROOT / "recipes"


# --------------------------------------------------------------------- plumbing


def recipe_dir(recipe_id: str) -> Path:
    """biped/v2 -> recipes/biped/v2"""
    return RECIPES / recipe_id


def _ver_sort_key(rid: str) -> tuple[str, int, str]:
    kind, _, ver = rid.partition("/")
    num = int(ver[1:]) if ver.startswith("v") and ver[1:].isdigit() else 999
    return (kind, num, ver)


def discover_recipes(
    recipes_root: Path | None = None,
    *,
    latest_only: bool = True,
    gate_mode: bool = False,
) -> list[str]:
    """Auto-discover active recipes under `recipes/<kind>/<ver>/manifest.yml`.

    By default (`latest_only=True`), keeps only the highest version per asset kind
    (e.g. `biped/v4` supersedes `biped/v1..v3`, `quadruped/v2` supersedes `quadruped/v1`)
    so CI gates and improvement loops never waste time re-checking obsolete versions.
    """
    root = Path(recipes_root) if recipes_root is not None else RECIPES
    if not root.is_dir():
        return []
    found: list[str] = []
    for man_path in root.glob("*/*/manifest.yml"):
        rdir = man_path.parent
        try:
            manifest = yaml.safe_load(man_path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            continue
        rid = str(manifest.get("id") or f"{rdir.parent.name}/{rdir.name}")
        if gate_mode:
            if manifest.get("gate") is False:
                continue
            found.append(rid)
            continue
        if manifest.get("improve") is False:
            continue
        has_axes = (rdir / "improve.yml").is_file()
        mesh_rel, _ = sweep.resolve_mesh_source(manifest, rdir)
        has_mesh = bool(mesh_rel) and (rdir / str(mesh_rel)).is_file()
        has_judge = bool(manifest.get("judge_questions"))
        if has_axes or manifest.get("improve") is True or (has_mesh and has_judge):
            found.append(rid)
    ordered = sorted(set(found), key=_ver_sort_key)
    if not latest_only:
        return ordered
    latest_by_kind: dict[str, str] = {}
    for rid in ordered:
        kind = rid.partition("/")[0]
        latest_by_kind[kind] = rid  # ascending by _ver_sort_key -> highest version wins
    return sorted(latest_by_kind.values(), key=_ver_sort_key)


def resolve_recipe_selector(
    raw: str,
    recipes_root: Path | None = None,
    *,
    latest_only: bool = True,
    gate_mode: bool = False,
) -> str:
    """Resolve user-friendly single-recipe inputs (e.g. `quadruped/v2`, `quadruped`, `quadruped_v2_horse`)."""
    item = str(raw or "").strip().strip("/")
    if not item:
        return item
    root = Path(recipes_root) if recipes_root is not None else RECIPES
    # 1. Exact `<kind>/<ver>` recipe directory with manifest.yml
    if "/" in item and (root / item / "manifest.yml").is_file():
        return item
    # 2. Asset kind shorthand (e.g. `biped`, `quadruped`) -> latest discovered version for that kind
    discovered = discover_recipes(root, latest_only=latest_only, gate_mode=gate_mode)
    by_kind = {rid.split("/", 1)[0]: rid for rid in discovered}
    if item in by_kind:
        return by_kind[item]
    # 3. Underscore / asset-filename form (e.g. `quadruped_v2`, `quadruped_v2_horse`, `biped_v4_knight`)
    m = re.match(r"^([a-z0-9_]+?)_(v\d+)(?:_.*)?$", item, flags=re.IGNORECASE)
    if m:
        kind = m.group(1).lower()
        ver = m.group(2).lower()
        exact = f"{kind}/{ver}"
        if (root / exact / "manifest.yml").is_file():
            return exact
        if kind in by_kind:
            return by_kind[kind]
    # 4. Fallback prefix match on known kind
    low = item.lower()
    for kind, rid in by_kind.items():
        if low.startswith(kind + "_") or low.startswith(kind + "/"):
            return rid
    # 5. Brand-new asset name not yet in recipes/ -> normalize to `<slug>/v1` for auto-scaffolding
    import blueprint_scaffold
    slug = blueprint_scaffold.slugify_asset(item)
    if slug in by_kind:
        return by_kind[slug]
    return f"{slug}/v1"


def detect_scaffold_request(
    selectors: list[str],
    recipes_root: Path | None = None,
    *,
    latest_only: bool = True,
    gate_mode: bool = False,
) -> dict[str, str]:
    """Return scaffold metadata if the user requested a brand-new asset not yet in `recipes/`."""
    import blueprint_scaffold

    root = Path(recipes_root) if recipes_root is not None else RECIPES
    for raw in selectors:
        item = str(raw or "").strip()
        if not item or item.lower() == "auto":
            continue
        resolved = resolve_recipe_selector(item, root, latest_only=latest_only, gate_mode=gate_mode)
        if not (root / resolved / "manifest.yml").is_file():
            slug = blueprint_scaffold.slugify_asset(item)
            return {
                "scaffold_recipe": f"{slug}/v1",
                "scaffold_name": item,
                "slug": slug,
                "archetype": blueprint_scaffold.classify_archetype(item),
            }
    return {"scaffold_recipe": "", "scaffold_name": "", "slug": "", "archetype": ""}


@perf_log.timed("logic")
def run_gate(recipe_dir: Path, outdir: Path, report: Path) -> tuple[int, dict, float]:
    """Export + structural gate, no judge. One process per variant, no shared state.

    run_pipeline.py returns 1 *before* writing its report when the engine rejects
    the script, so its stdout is the only place the error still exists. Keeping
    the tail here is the difference between a repair retry that can act and one
    that gets told "exit 1".
    """
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, str(ROOT / "verify" / "run_pipeline.py"),
         "--manifest", str(recipe_dir / "manifest.yml"),
         "--outdir", str(outdir), "--report", str(report), "--no-judge"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    data = {}
    if report.exists():
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {}
    if not data:
        # The engine's complaint, or the traceback, as a one-line detail.
        data = {"status": "FAIL", "problems": [_engine_error(proc)]}
    return proc.returncode, data, time.time() - t0


def _engine_error(proc: subprocess.CompletedProcess) -> str:
    """The most useful line of a failed pipeline run: the engine's, not ours."""
    for stream in (proc.stdout, proc.stderr):
        text = (stream or "").strip()
        if not text:
            continue
        for line in reversed(text.splitlines()):
            line = line.strip().strip('"')
            if line.startswith("{") or line.startswith("["):
                try:
                    payload = json.loads(line)
                    problems = payload.get("problems") if isinstance(payload, dict) else None
                    if problems:
                        return "; ".join(map(str, problems[:2]))[:300]
                except json.JSONDecodeError:
                    pass
            if line and "Traceback" not in line and not line.startswith("File \""):
                return line[:300]
    return f"exit {proc.returncode}"


def variant_exports(outdir: Path) -> list[Path]:
    return sorted(p for p in outdir.iterdir() if p.is_file())


def renders_of(outdir: Path) -> list[Path]:
    if not outdir.is_dir():
        return []
    comp = outdir / "renders" / "composite_inspection.png"
    beauty = outdir / "renders" / "beauty.contact.png"
    shots = sorted((outdir / "renders" / "shots").glob("*.png")) if (outdir / "renders" / "shots").is_dir() else []
    wb = sorted((outdir / "renders" / "workbench").glob("*.png")) if (outdir / "renders" / "workbench").is_dir() else []
    pngs = [p for p in outdir.iterdir() if p.suffix == ".png"]
    raw = sorted(pngs, key=lambda p: ("contact" not in p.name, p.name))
    ordered: list[Path] = []
    if comp.exists():
        ordered.append(comp)
    if beauty.exists():
        ordered.append(beauty)
    if ordered or shots or wb:
        return ordered + shots + wb + raw
    return raw


def score_variant(jrep: dict) -> tuple[int, int, list[dict]]:
    """(passed, total, failures). The canary is trust infrastructure, not score."""
    checks = [c for c in jrep.get("checks", []) if not c.get("canary")]
    failures = [c for c in checks if not c.get("ok")]
    return len(checks) - len(failures), len(checks), failures


def _socket_warnings(verdict: dict) -> list[str]:
    glb = verdict.get("glb") or {}
    return [str(w) for w in (glb.get("socket_warnings") or []) if w]


def _blueprint_audit_defects(recipe_dir: Path | None, manifest: dict | None = None) -> list[dict]:
    """Run universal subject-agnostic structural audit on a recipe's blueprint.yml (if present)."""
    if recipe_dir is None:
        return []
    bp_rel = str((manifest or {}).get("mesh_blueprint") or "").strip()
    bp_path = (recipe_dir / bp_rel) if bp_rel else (recipe_dir / "blueprint.yml")
    if not bp_path.is_file():
        return []
    try:
        import blueprint_scaffold as _bsc
        bp_doc = yaml.safe_load(bp_path.read_text(encoding="utf-8")) or {}
        findings = _bsc.audit_blueprint_structure(bp_doc)
    except Exception:  # noqa: BLE001
        return []
    out: list[dict] = []
    for f in findings:
        out.append({
            "part": str(f.get("part") or "asset"),
            "severity": str(f.get("severity") or "major"),
            "issue": str(f.get("issue") or ""),
            "fix_hint": str(f.get("fix_hint") or ""),
            "code": str(f.get("code") or ""),
            "source": "blueprint_audit",
        })
    return out


def _score_suggestions(verdict: dict, *, preserve_source_mesh: bool = False) -> list[dict]:
    """Extract every deterministic score-affecting suggestion from a gate verdict.

    Every item returned here maps directly to a term in `quality_score()`:
    `kit_critic["findings"]` -> `critic_frac`, `_socket_warnings()` -> `sock_penalty`,
    and GLB vertex/mesh richness gaps -> `rich_frac`. Feeding these into Round 1+
    LLM rewrites and decider triage ensures `improve-loop` acts on every known
    score-raising suggestion instead of ignoring deterministic diagnostics.
    """
    out: list[dict] = []
    kc = verdict.get("kit_critic") if isinstance(verdict.get("kit_critic"), dict) else None
    if kc:
        for f in kc.get("findings") or []:
            if not isinstance(f, dict):
                continue
            issue = str(f.get("issue") or "").strip()
            if not issue:
                continue
            out.append({
                "part": str(f.get("part") or "asset"),
                "severity": str(f.get("severity") or "minor").lower(),
                "code": str(f.get("code") or ""),
                "issue": issue,
                "fix_hint": str(f.get("fix_hint") or "").strip(),
                "source": "kit_critic",
            })
    for w in _socket_warnings(verdict):
        out.append({
            "part": "socket",
            "severity": "major",
            "code": "socket_warning",
            "issue": w,
            "fix_hint": "set positive limb-tail socket at.z (e.g. +0.265 on forearm_R)",
            "source": "socket",
        })
    glb = verdict.get("glb") if isinstance(verdict.get("glb"), dict) else None
    if glb:
        verts = sum(glb.get("prim_vertex_counts") or [0])
        meshes = int(glb.get("meshes") or 0)
        if 0 < verts < 2500:
            out.append({
                "part": "silhouette",
                "severity": "minor",
                "code": "low_vertex_density",
                "issue": f"GLB has {verts} vertices (below 2500 richness target for quality_score)",
                "fix_hint": "increase surface detail or enable subdiv_levels=1..2 and smooth_passes=3..6 for smoother curvature",
                "source": "score_hint",
            })
        if 0 < meshes < 16 and not preserve_source_mesh:
            out.append({
                "part": "silhouette",
                "severity": "minor",
                "code": "low_mesh_layering",
                "issue": f"GLB has {meshes} meshes (below 20-30 multi-part target for quality_score)",
                "fix_hint": "add secondary/tertiary detail sub-parts (trim, rivets, straps, layered plates) with contrasting PBR materials",
                "source": "score_hint",
            })
    pre = verdict.get("precheck") if isinstance(verdict.get("precheck"), dict) else None
    tm = pre.get("trimesh_metrics") if (pre and isinstance(pre.get("trimesh_metrics"), dict)) else None
    if tm and tm.get("available"):
        fi = int(tm.get("floating_island_count") or 0)
        mr = float(tm.get("largest_component_face_ratio") if tm.get("largest_component_face_ratio") is not None else 1.0)
        if fi >= 2 or mr < 0.96:
            out.append({
                "part": "topology",
                "severity": "major" if (fi >= 3 or mr < 0.94) else "minor",
                "code": "disconnected_islands",
                "issue": f"trimesh detected {fi} disconnected floating island(s) ({round((1.0 - mr) * 100.0, 1)}% detached faces)",
                "fix_hint": "Use mode='reconstruct' with keep_largest_component=true and taubin_passes>=1 to prune detached floating fragments.",
                "source": "precheck_topo",
            })
        nm_e = int(tm.get("non_manifold_edges") or 0)
        ue_e = max(1, int(tm.get("total_unique_edges") or 0))
        if nm_e > max(24, int(ue_e * 0.005)):
            out.append({
                "part": "topology",
                "severity": "major" if nm_e > max(80, int(ue_e * 0.015)) else "minor",
                "code": "non_manifold_geometry",
                "issue": f"trimesh detected {nm_e} non-manifold edges ({round(100.0 * nm_e / ue_e, 2)}% of edges)",
                "fix_hint": "Increase taubin_passes (1..3) and enable keep_largest_component=true in reconstruct mode.",
                "source": "precheck_topo",
            })
    return _merge_defects(out)


def _merge_defects(*groups: list[dict]) -> list[dict]:
    """Deduplicate defects across sources while sorting `major` issues first."""
    merged: list[dict] = []
    index_by_key: dict[tuple[str, str], int] = {}
    for group in groups:
        for d in group or []:
            if not isinstance(d, dict):
                continue
            part = str(d.get("part") or "asset")
            issue = str(d.get("issue") or "").strip()
            if not issue:
                continue
            key = (part.lower(), issue.lower())
            if key in index_by_key:
                existing = merged[index_by_key[key]]
                if not existing.get("fix_hint") and d.get("fix_hint"):
                    existing["fix_hint"] = d["fix_hint"]
                if existing.get("severity") != "major" and str(d.get("severity") or "").lower() == "major":
                    existing["severity"] = "major"
                continue
            entry = dict(d)
            entry["part"] = part
            entry["issue"] = issue
            entry["severity"] = str(d.get("severity") or "minor").lower()
            index_by_key[key] = len(merged)
            merged.append(entry)
    merged.sort(key=lambda d: (0 if d.get("severity") == "major" else 1))
    return merged


def _budget_and_uv_efficiency(verdict: dict, tri_budget: int | None = None) -> float | None:
    """Return 0..1 anti-inflation asset-craft efficiency from scene_metrics/precheck.

    Rewards UV coverage and triangle-budget compliance while penalizing raw
    part-count / triangle bloat instead of rewarding unbounded mesh inflation.
    Returns None when neither `scene_metrics` nor `precheck` is present so
    legacy synthetic test dicts retain exact historical behavior.
    """
    pre = verdict.get("precheck") if isinstance(verdict.get("precheck"), dict) else None
    sm = verdict.get("scene_metrics") if isinstance(verdict.get("scene_metrics"), dict) else None
    if sm is None and pre and isinstance(pre.get("stats"), dict):
        sm = pre["stats"]
    if not sm:
        return None

    uv_frac = max(0.0, min(1.0, float(sm.get("uv_coverage_pct") or 0.0) / 100.0))
    tris = int(sm.get("triangles") or 0)
    meshes = int(sm.get("meshes") or 0)
    budget = tri_budget or (pre.get("tri_budget") if pre else None)
    if budget and int(budget) > 0:
        ratio = tris / float(budget)
        if tris <= 0:
            budget_frac = 0.0
        elif 0.15 <= ratio <= 1.0:
            budget_frac = 1.0
        elif ratio < 0.15:
            budget_frac = max(0.25, ratio / 0.15)
        else:
            # Linear penalty above 1.0x budget, hitting 0.0 at 2.5x budget
            budget_frac = max(0.0, 1.0 - (ratio - 1.0) / 1.5)
    else:
        if tris <= 0:
            budget_frac = 0.0
        elif tris <= 60_000:
            budget_frac = min(1.0, 0.4 + 0.6 * min(tris / 2000.0, 1.0))
        else:
            # Penalize unbounded geometry bloat above 60k triangles
            budget_frac = max(0.1, 1.0 - (tris - 60_000) / 140_000.0)

    # Penalize untextured part-count spam (e.g., >100 raw meshes with zero UVs)
    spam_penalty = 0.25 if (meshes > 100 and uv_frac < 0.1) else 0.0
    pre_ok = 1.0 if (not pre or pre.get("status") != "FAIL") else 0.25
    return max(0.0, min(1.0, 0.45 * uv_frac + 0.40 * budget_frac + 0.15 * pre_ok - spam_penalty))


def quality_score(verdict: dict, passed: int | None, total: int | None,
                  ab_wins: int = 0,
                  craftsmanship_score: float | None = None,
                  defects: list[dict] | None = None,
                  silhouette_match: float | None = None,
                  reward_score: float | None = None,
                  tri_budget: int | None = None,
                  reference_match: float | None = None,
                  same_subject_and_style: bool | None = None,
                  det_ref_fidelity: float | None = None,
                  det_head_similarity: float | None = None) -> float:
    """Continuous 0..100 score supporting incremental hill-climbing up to 99-100."""
    j_frac = (passed / total) if (passed is not None and total) else 0.0
    gate_ok = verdict.get("status") == "PASS"
    glb = verdict.get("glb") or {}
    meshes = int(glb.get("meshes") or 0)
    chans = int(glb.get("anim_channel_count") or 0)
    verts = sum(glb.get("prim_vertex_counts") or [0])

    # Prefer anti-inflation UV + triangle-budget efficiency when scene_metrics/precheck exist
    eff_frac = _budget_and_uv_efficiency(verdict, tri_budget=tri_budget)
    if eff_frac is not None:
        rich_frac = eff_frac
    else:
        rich_frac = (
            (1.0 / 3.0) * min(meshes / 30.0, 1.0)
            + (1.0 / 3.0) * min(chans / 200.0, 1.0)
            + (1.0 / 3.0) * min(verts / 2500.0, 1.0)
        )
    kit_critic = verdict.get("kit_critic") if isinstance(verdict.get("kit_critic"), dict) else None
    critic_frac = (
        max(0.0, min(1.0, float(kit_critic["score_0_100"]) / 100.0))
        if (kit_critic and kit_critic.get("score_0_100") is not None)
        else rich_frac
    )
    ab_pts = 5.0 if ab_wins > 0 else 0.0
    sock_penalty = min(10.0, 5.0 * len(_socket_warnings(verdict)))
    pre = verdict.get("precheck") if isinstance(verdict.get("precheck"), dict) else None
    precheck_penalty = 12.0 if (pre and pre.get("status") == "FAIL") else 0.0
    kv = verdict.get("khronos_validator") if isinstance(verdict.get("khronos_validator"), dict) else None
    khronos_penalty = 4.0 if (kv and kv.get("status") == "FAIL") else 0.0
    audit_majors = sum(
        1 for d in (defects or [])
        if isinstance(d, dict) and d.get("source") == "blueprint_audit" and d.get("severity") == "major"
    )
    audit_penalty = min(18.0, 6.0 * audit_majors)
    sil_penalty = 0.0
    if silhouette_match is not None and float(silhouette_match) < 75.0:
        sil_penalty = min(18.0, (75.0 - float(silhouette_match)) * 0.30)
    topo_penalty = 0.0
    tm = pre.get("trimesh_metrics") if (pre and isinstance(pre.get("trimesh_metrics"), dict)) else None
    if tm and tm.get("available"):
        fi = int(tm.get("floating_island_count") or 0)
        mr = float(tm.get("largest_component_face_ratio") if tm.get("largest_component_face_ratio") is not None else 1.0)
        if fi >= 5 or (fi >= 2 and mr < 0.97):
            topo_penalty += min(10.0, 1.2 * fi + max(0.0, (1.0 - mr) * 30.0))
        nm_e = int(tm.get("non_manifold_edges") or 0)
        ue_e = max(1, int(tm.get("total_unique_edges") or 0))
        if nm_e > max(64, int(ue_e * 0.01)):
            topo_penalty += min(4.0, (nm_e / float(ue_e)) * 120.0)
    topo_penalty = min(12.0, topo_penalty)
    total_penalty = sock_penalty + audit_penalty + sil_penalty + precheck_penalty + khronos_penalty + topo_penalty

    if craftsmanship_score is not None:
        craft_frac = max(0.0, min(1.0, float(craftsmanship_score) / 100.0))
        if reward_score is not None:
            rew_frac = max(0.0, min(1.0, float(reward_score) / 100.0))
            craft_frac = 0.80 * craft_frac + 0.20 * rew_frac
        vis_defects = [
            d for d in (defects or [])
            if d.get("source") not in ("kit_critic", "score_hint", "socket", "blueprint_audit", "precheck_topo")
        ]
        major_defects = sum(1 for d in vis_defects if d.get("severity") == "major")
        minor_defects = sum(1 for d in vis_defects if d.get("severity") == "minor")
        defect_penalty = min(10.0, 2.5 * major_defects + 0.5 * minor_defects)
        ref_adj = _ref_quality_adjustment(reference_match, same_subject_and_style)
        raw = (
            45.0 * j_frac
            + (10.0 if gate_ok else 0.0)
            + 10.0 * (0.85 * critic_frac + 0.15 * rich_frac)
            + 30.0 * craft_frac
            + ab_pts
            + ref_adj
            - defect_penalty
            - total_penalty
        )
        if det_ref_fidelity is not None:
            dr = max(0.0, min(100.0, float(det_ref_fidelity)))
            if dr < 85.0 or (det_head_similarity is not None and float(det_head_similarity) < 0.68):
                raw = min(raw, 55.0 + 0.45 * dr)
            else:
                raw = 0.85 * raw + 0.15 * dr
        return round(max(0.0, min(100.0, raw)), 2)

    j_pts = 60.0 * j_frac
    gate_pts = 20.0 if gate_ok else 0.0
    rich_pts = 15.0 * (0.5 * critic_frac + 0.5 * rich_frac if kit_critic else rich_frac)
    rew_adj = ((float(reward_score) - 50.0) * 0.10) if reward_score is not None else 0.0
    ref_adj = _ref_quality_adjustment(reference_match, same_subject_and_style)
    raw2 = j_pts + gate_pts + rich_pts + ab_pts + rew_adj + ref_adj - total_penalty
    if det_ref_fidelity is not None:
        dr = max(0.0, min(100.0, float(det_ref_fidelity)))
        if dr < 85.0 or (det_head_similarity is not None and float(det_head_similarity) < 0.68):
            raw2 = min(raw2, 55.0 + 0.45 * dr)
        else:
            raw2 = 0.85 * raw2 + 0.15 * dr
    return round(max(0.0, min(100.0, raw2)), 2)


def _read_png_rgb(path: Path) -> np.ndarray | None:
    """Decode an 8-bit RGB/RGBA PNG to (H, W, 3) uint8 without Pillow."""
    raw = path.read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack_from(">I4s", raw, pos)
        pos += 8
        cdata = raw[pos:pos + clen]
        pos += clen + 4
        if ctype == b"IHDR" and len(cdata) >= 13:
            w, h, bit_depth, color_type = struct.unpack_from(">IIBB", cdata, 0)
        elif ctype == b"IDAT":
            idat.extend(cdata)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (2, 6) or w <= 0 or h <= 0 or not idat:
        return None
    bpp = 3 if color_type == 2 else 4
    stride = w * bpp
    decompressed = zlib.decompress(bytes(idat))
    if len(decompressed) < h * (stride + 1):
        return None
    rows = np.frombuffer(decompressed, dtype=np.uint8, count=h * (stride + 1)).reshape(h, stride + 1)
    out = np.zeros((h, w * bpp), dtype=np.uint8)
    for y in range(h):
        ftype = int(rows[y, 0])
        scan = rows[y, 1:].astype(np.int16)
        prev = out[y - 1].astype(np.int16) if y > 0 else np.zeros(stride, dtype=np.int16)
        if ftype == 0:
            cur = scan
        elif ftype == 1:
            cur = scan.copy()
            for x in range(bpp, stride):
                cur[x] = (cur[x] + cur[x - bpp]) & 0xFF
        elif ftype == 2:
            cur = (scan + prev) & 0xFF
        elif ftype == 3:
            cur = scan.copy()
            for x in range(stride):
                left = int(cur[x - bpp]) if x >= bpp else 0
                cur[x] = (cur[x] + ((left + int(prev[x])) >> 1)) & 0xFF
        elif ftype == 4:
            cur = scan.copy()
            for x in range(stride):
                a = int(cur[x - bpp]) if x >= bpp else 0
                b = int(prev[x])
                c = int(prev[x - bpp]) if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[x] = (cur[x] + pr) & 0xFF
        else:
            return None
        out[y] = cur.astype(np.uint8)
    return out.reshape(h, w, bpp)[:, :, :3]


def _write_png_rgb(path: Path, arr: np.ndarray) -> None:
    h, w, _ = arr.shape
    raw_rows = np.hstack([np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * 3)])
    comp = zlib.compress(raw_rows.tobytes(), level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b""))


def _stitch_side_by_side(left_png: Path, right_png: Path, dest: Path) -> bool:
    a = _read_png_rgb(left_png)
    b = _read_png_rgb(right_png)
    if a is None or b is None:
        return False
    h = max(a.shape[0], b.shape[0])
    gap = 12
    canvas = np.full((h, a.shape[1] + gap + b.shape[1], 3), 24, dtype=np.uint8)
    canvas[:a.shape[0], :a.shape[1]] = a
    canvas[:b.shape[0], a.shape[1] + gap:] = b
    _write_png_rgb(dest, canvas)
    return True


def _det_ref_confirms_gain(
    top: dict,
    base: dict,
    *,
    no_q_regression: bool = True,
    locked_regressed: bool = False,
) -> bool:
    """True when deterministic foreground reference metrics show a substantial verified gain
    without VLM binary check regression or locked-part regression."""
    if locked_regressed or not no_q_regression:
        return False
    top_rf = top.get("ref_fidelity_score")
    base_rf = base.get("ref_fidelity_score")
    if isinstance(top_rf, bool) or isinstance(base_rf, bool):
        return False
    if not isinstance(top_rf, (int, float)) or not isinstance(base_rf, (int, float)):
        return False
    delta_rf = float(top_rf) - float(base_rf)
    if delta_rf < 5.0:
        return False
    if base.get("same_subject_and_style") is True and top.get("same_subject_and_style") is False:
        return False
    if (top.get("score") or 0) < (base.get("score") or 0):
        return False
    top_iou, base_iou = top.get("ref_silhouette_iou"), base.get("ref_silhouette_iou")
    top_hd, base_hd = top.get("ref_head_score"), base.get("ref_head_score")
    iou_delta = (
        float(top_iou) - float(base_iou)
        if isinstance(top_iou, (int, float)) and not isinstance(top_iou, bool)
        and isinstance(base_iou, (int, float)) and not isinstance(base_iou, bool)
        else None
    )
    head_delta = (
        float(top_hd) - float(base_hd)
        if isinstance(top_hd, (int, float)) and not isinstance(top_hd, bool)
        and isinstance(base_hd, (int, float)) and not isinstance(base_hd, bool)
        else None
    )
    if iou_delta is not None and iou_delta < -0.015:
        return False
    if head_delta is not None and head_delta < -0.02:
        return False
    return bool(
        delta_rf >= 10.0
        or (iou_delta is not None and iou_delta >= 0.03)
        or (head_delta is not None and head_delta >= 0.05)
    )


def _ab_vote(provider: prov.Provider, base_img: Path, cand_img: Path,
             workdir: Path, timeout: int, *, with_ref: bool = False) -> dict:
    """Position-debiased VLM pairwise comparison vote record."""
    model = provider.model or "auto"
    try:
        model = prov.resolve_judge_model(provider)
        key = provider.api_key()
    except Exception:  # noqa: BLE001
        return {"judge": provider.id, "model": model, "prefers_candidate": False,
                "pick_ab": None, "pick_ba": None, "error": "provider unavailable"}

    q = ("This image shows two 3D render contact sheets side by side: LEFT and RIGHT. "
         "Which side looks cleaner, better proportioned, and visually higher quality? "
         "Answer with exactly one word: left or right.")
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{cand_img.parent.parent.name}_{provider.id}")
    pair_ab = workdir / f"_ab_{tag}_base_cand.png"
    pair_ba = workdir / f"_ab_{tag}_cand_base.png"
    if not _stitch_side_by_side(base_img, cand_img, pair_ab):
        return {"judge": provider.id, "model": model, "prefers_candidate": False,
                "pick_ab": None, "pick_ba": None, "error": "stitch failed"}
    if not _stitch_side_by_side(cand_img, base_img, pair_ba):
        return {"judge": provider.id, "model": model, "prefers_candidate": False,
                "pick_ab": None, "pick_ba": None, "error": "stitch failed"}
    try:
        ans_ab = judge_vision.ask_image(
            pair_ab, q, key, model=model, want="left or right",
            timeout=timeout, endpoint=provider.endpoint, extra_body=provider.extra_body,
        ).strip().lower()
        ans_ba = judge_vision.ask_image(
            pair_ba, q, key, model=model, want="left or right",
            timeout=timeout, endpoint=provider.endpoint, extra_body=provider.extra_body,
        ).strip().lower()
    except Exception as e:  # noqa: BLE001
        return {"judge": provider.id, "model": model, "prefers_candidate": False,
                "pick_ab": None, "pick_ba": None, "error": str(e)[:120]}
    def _pick_side(text: str) -> str | None:
        m_start = re.match(r"^\s*(left|right)\b", text)
        if m_start:
            return m_start.group(1)
        has_l = bool(re.search(r"\bleft\b", text))
        has_r = bool(re.search(r"\bright\b", text))
        if has_l and not has_r:
            return "left"
        if has_r and not has_l:
            return "right"
        return None

    pick_ab = _pick_side(ans_ab)
    pick_ba = _pick_side(ans_ba)
    return {"judge": provider.id, "model": model,
            "prefers_candidate": (pick_ab == "right" and pick_ba == "left"),
            "pick_ab": pick_ab, "pick_ba": pick_ba,
            "with_ref": bool(with_ref),
            "raw_ab": ans_ab[:80], "raw_ba": ans_ba[:80]}


def _ab_prefers_candidate(provider: prov.Provider, base_img: Path, cand_img: Path,
                          workdir: Path, timeout: int) -> bool:
    """Position-debiased VLM pairwise comparison: candidate wins only if picked in both orders."""
    return bool(_ab_vote(provider, base_img, cand_img, workdir, timeout).get("prefers_candidate"))


def _second_opinion_on_failures(sec_provider: prov.Provider | None, manifest: dict,
                                imgs: list[Path], failures: list[dict],
                                timeout: int) -> tuple[list[dict], int]:
    """Re-verify 1-2 failed judge questions on the 2nd VLM for dispute visibility."""
    if sec_provider is None or not imgs or not (1 <= len(failures) <= 2):
        return [], 0
    qmap = {q.get("id", q["q"][:40]): q for q in (manifest.get("judge_questions") or [])}
    try:
        model = prov.resolve_judge_model(sec_provider)
        key = sec_provider.api_key()
    except Exception:  # noqa: BLE001
        return [], 0
    notes: list[dict] = []
    calls = 0
    for f in failures:
        q = qmap.get(f.get("id"))
        if not q:
            continue
        calls += 1
        try:
            got = judge_vision.ask_image(
                imgs[0], q["q"], key, model=model, want=q.get("want"),
                timeout=timeout, endpoint=sec_provider.endpoint, extra_body=sec_provider.extra_body,
            )
            ok, reason = judge_vision.answer_matches(got, q.get("want", ""))
            notes.append({"id": f["id"], "ok": ok, "want": q.get("want"),
                          "got": got[:120], "note": reason, "model": model})
        except Exception as e:  # noqa: BLE001
            notes.append({"id": f["id"], "ok": False, "want": q.get("want"),
                          "got": None, "note": str(e)[:120], "model": model})
    return notes, calls


# ---------------------------------------------------------------------- the loop


def _configure_live_io() -> None:
    """Ensure piped CI logs flush line-by-line instead of block-buffering."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:  # noqa: BLE001
                pass


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg, flush=True)


def improve_recipe(recipe_id: str, workdir: Path, *, rounds: int, max_variants: int,
                   verbose: bool = True, judge_timeout: int = 180,
                   providers_path: Path | None = None, workers: int = 0,
                   skill_lessons: str = "") -> dict:
    requested_workers = max(0, int(workers))
    kind, _, version = recipe_id.partition("/")
    rdir = recipe_dir(recipe_id)
    manifest = yaml.safe_load((rdir / "manifest.yml").read_text(encoding="utf-8"))
    _scr_rel = manifest.get("script")
    _bd_p = (rdir / str(_scr_rel)) if _scr_rel else None
    base_text = _bd_p.read_text(encoding="utf-8") if (_bd_p is not None and _bd_p.exists()) else ""

    result: dict = {"recipe": recipe_id, "variants": [], "rounds_run": 0,
                    "judge": {"provider": None, "probes": [], "spend": 0},
                    "winner": None, "promoted": False}

    # Round 0: judge the shipped pack first, both to give the report a reference
    # and because its failures are the only feedback a rewrite can act on.
    _configure_live_io()
    perf_log.RECORDER.stage("base gate")
    _log(verbose, f"[{recipe_id}] gating shipped base pack...")
    base_out = workdir / "variants" / "base"
    rc, verdict, base_secs = run_gate(rdir, base_out, base_out / "verdict.json")
    if rc not in (0, 3):
        result["error"] = f"shipped pack no longer passes the gate: {verdict.get('problems')}"
        result["variants"].append(_base_record("base", rc, verdict))
        return result

    provider = None
    secondary_provider = None
    probes: list[dict] = []
    imgs = renders_of(base_out)
    if imgs:
        perf_log.RECORDER.stage("judge probe")
        _log(verbose, f"[{recipe_id}] base gate passed ({base_secs:.1f}s); probing vision judge...")
        provider, probes = prov.choose_judge(manifest, imgs[0], timeout=judge_timeout,
                                             providers_path=providers_path)
        if provider is not None:
            secondary_provider, sec_probes = prov.choose_secondary_judge(
                manifest, imgs[0], provider, timeout=min(judge_timeout, 45),
                providers_path=providers_path,
            )
            result["judge"]["secondary_probes"] = sec_probes
            if secondary_provider is not None:
                result["judge"]["secondary_provider"] = {
                    "id": secondary_provider.id,
                    "model": secondary_provider.model or "auto",
                    "endpoint": secondary_provider.endpoint,
                }
    result["judge"]["probes"] = probes
    if provider is None and probes:
        summary_bits = [
            f"{p.get('model') or p.get('id')}: {(p.get('error') or p.get('note') or 'failed')[:90]}"
            for p in probes[:8]
        ]
        _log(verbose, f"[{recipe_id}] vision judge probes failed ({len(probes)}): " + " | ".join(summary_bits))
    base_judge = {"status": "not judged", "checks": []}
    perf_log.RECORDER.stage("judge base")
    if provider is not None:
        sec_tag = f" (2nd VLM: {secondary_provider.id})" if secondary_provider else ""
        _log(verbose, f"[{recipe_id}] judging shipped base pack via {provider.id}{sec_tag}...")
        base_judge = prov.judge_with(provider, manifest, imgs)
        if base_judge.get("status") == "INCONCLUSIVE" and secondary_provider is not None:
            _log(verbose, f"[{recipe_id}] primary judge inconclusive on base; retrying via {secondary_provider.id}...")
            alt_judge = prov.judge_with(secondary_provider, manifest, imgs)
            if alt_judge.get("status") != "INCONCLUSIVE":
                base_judge = alt_judge
                provider = secondary_provider
                secondary_provider = None
                result["judge"]["secondary_provider"] = None
        _jclass = "cloud_vlm" if judge_vision.is_remote_endpoint(provider.base_url) else "local_cpu_vlm"
        result["judge"]["judge_class"] = _jclass
        result["judge"]["model"] = provider.model or "auto"
        result["judge"]["provider"] = {"id": provider.id, "model": provider.model or "auto",
                                       "endpoint": provider.endpoint, "judge_class": _jclass}
        result["judge"]["spend"] += len(manifest.get("judge_questions") or [])
    else:
        result["judge"]["note"] = "no provider answered the canary; judging is advisory-only"

    workers = resolve_workers(
        requested_workers, provider is None or not judge_vision.is_remote_endpoint(provider.base_url))
    result["workers"] = workers

    base_inconclusive = base_judge.get("status") == "INCONCLUSIVE"
    passed, total, base_failures = (
        score_variant(base_judge) if (base_judge.get("checks") and not base_inconclusive) else (None, None, [])
    )
    base_sec_opinion, sec_calls = _second_opinion_on_failures(
        secondary_provider, manifest, imgs, base_failures, min(judge_timeout, 45),
    )
    result["judge"]["spend"] += sec_calls
    mesh_rel0, is_blueprint0 = sweep.resolve_mesh_source(manifest, rdir)
    base_mesh_text0 = (
        rdir.joinpath(str(mesh_rel0)).read_text(encoding="utf-8")
        if mesh_rel0 and rdir.joinpath(str(mesh_rel0)).exists() else None
    )
    discovered_parts = part_climb.discover_parts(
        mesh_text=base_mesh_text0, is_blueprint=is_blueprint0,
        pack_text=base_text, verdict=verdict, manifest=manifest,
    )
    part_lock_threshold = float(manifest.get("part_lock_threshold") or part_climb.DEFAULT_LOCK_THRESHOLD)
    prior_ledger = part_climb.load_ledger(rdir / part_climb.LEDGER_FILENAME)

    base_critique = {"defects": [], "aesthetic_score": None, "summary": "", "part_scores": {}}
    if provider is not None and imgs:
        crit_to = (
            max(judge_timeout, 300)
            if not judge_vision.is_remote_endpoint(provider.base_url)
            else min(judge_timeout, 60)
        )
        base_critique = prov.critique_with(
            provider, manifest, imgs, timeout=crit_to,
            part_names=discovered_parts,
        )
        if base_critique.get("image"):
            result["judge"]["spend"] += 1
    _is_preserved_mesh = bool(manifest.get("preserve_source_mesh") or manifest.get("neural_full_glb"))
    base_suggestions = _merge_defects(
        _score_suggestions(verdict, preserve_source_mesh=_is_preserved_mesh),
        _blueprint_audit_defects(rdir, manifest),
    )
    base_defects = _merge_defects(base_suggestions, list(base_critique.get("defects") or []))
    ref_img = _resolve_reference_image(manifest, rdir)
    base_ref_cmp: dict[str, Any] = {}
    if provider is not None and imgs and ref_img is not None:
        ref_to = (
            max(judge_timeout, 300)
            if not judge_vision.is_remote_endpoint(provider.base_url)
            else min(judge_timeout, 60)
        )
        base_ref_cmp = _compare_ref_metrics(
            provider, manifest, imgs, ref_img,
            out_sheet=base_out / "ref_vs_render.png",
            timeout=ref_to,
        )
        if base_ref_cmp.get("reference_match_score") is None and secondary_provider is not None:
            alt_rc = _compare_ref_metrics(
                secondary_provider, manifest, imgs, ref_img,
                out_sheet=base_out / "ref_vs_render.png",
                timeout=min(judge_timeout, 60),
            )
            if alt_rc.get("reference_match_score") is not None:
                base_ref_cmp = alt_rc
        if base_ref_cmp.get("reference_match_score") is not None:
            result["judge"]["spend"] += 1
    base_det_ref = _deterministic_ref_eval(manifest, rdir, imgs, ref_img) if ref_img is not None else {}
    if base_det_ref.get("findings"):
        base_defects = _merge_defects(base_defects, base_det_ref["findings"])
    base_ref_match = base_ref_cmp.get("reference_match_score") if isinstance(base_ref_cmp, dict) else None
    base_ref_same = base_ref_cmp.get("same_subject_and_style") if isinstance(base_ref_cmp, dict) else None
    base_craft = base_critique.get("craftsmanship_score")
    base_sil = base_critique.get("silhouette_match")
    base_ledger = part_climb.update_ledger(
        prior_ledger, discovered_parts, base_critique, verdict,
        lock_threshold=part_lock_threshold,
    )
    result["discovered_parts"] = discovered_parts
    result["part_lock_threshold"] = part_lock_threshold
    result["part_ledger"] = base_ledger
    base_reward_score, base_reward_signals, base_siglip2 = _local_reward_eval(imgs, manifest)
    base = {"name": "base", "origin": "shipped", "changes": [], "status": "judged",
            "score": passed, "total": total, "failures": base_failures,
            "second_opinion": base_sec_opinion,
            "visual_defects": list(base_critique.get("defects") or []),
            "score_suggestions": base_suggestions,
            "aesthetic_score": base_critique.get("aesthetic_score"),
            "craftsmanship_score": base_craft,
            "silhouette_match": base_sil,
            "reference_match_score": base_ref_match,
            "ref_silhouette_match": base_ref_cmp.get("silhouette_match"),
            "ref_color_match": base_ref_cmp.get("color_match"),
            "ref_head_match": base_ref_cmp.get("head_match"),
            "same_subject_and_style": base_ref_same,
            "reference_comparison": base_ref_cmp or None,
            "ref_fidelity_score": base_det_ref.get("ref_fidelity_score"),
            "ref_head_score": base_det_ref.get("fg_head_crop_similarity"),
            "ref_edge_score": base_det_ref.get("fg_edge_similarity"),
            "ref_silhouette_iou": base_det_ref.get("fg_silhouette_iou"),
            "perceived_subject": base_critique.get("perceived_subject") or "",
            "vision_guidance": list(base_critique.get("guidance") or []),
            "part_scores": base_critique.get("part_scores") or {},
            "part_ledger": base_ledger,
            "reward_score": base_reward_score,
            "reward_signals": base_reward_signals,
            "siglip2": base_siglip2,
            "quality_verdict_ctx": _compact_verdict_ctx(verdict),
            "ab_wins": 0,
            "quality_score": quality_score(
                verdict, passed, total,
                craftsmanship_score=base_craft, defects=base_defects,
                silhouette_match=base_sil,
                reward_score=base_reward_score,
                tri_budget=manifest.get("tri_budget"),
                reference_match=base_ref_match,
                same_subject_and_style=base_ref_same,
                det_ref_fidelity=base_det_ref.get("ref_fidelity_score"),
                det_head_similarity=base_det_ref.get("fg_head_crop_similarity"),
            ),
            "judge_status": base_judge.get("status"), "exports": [p.name for p in variant_exports(base_out)],
            "structural": _structural(verdict)}
    result["variants"].append(base)
    if verbose:
        dispute_note = ""
        passed_2nd = [s["id"] for s in base_sec_opinion if s.get("ok")]
        if passed_2nd:
            dispute_note = f" [2nd VLM passed: {','.join(passed_2nd)}]"
        print(f"[{recipe_id}] base score {passed}/{total} "
              f"(quality {base['quality_score']}, judge {base_judge.get('status')}) "
              f"via {provider.id if provider else 'no provider'}{dispute_note}", flush=True)
        if base_defects or base_critique.get("aesthetic_score") is not None:
            aes = base_critique.get("aesthetic_score")
            dtxt = "; ".join(f"{d['part']}: {d['issue']}" for d in base_defects[:3]) or base_critique.get("summary", "clean")
            print(f"[{recipe_id}] visual scan (aesthetic={aes}/10): {dtxt[:160]}", flush=True)
        if base_ref_match is not None:
            print(
                f"[{recipe_id}] reference comparison vs {ref_img.name}: "
                f"match={base_ref_match}/100 sil={base_ref_cmp.get('silhouette_match')} "
                f"col={base_ref_cmp.get('color_match')} same_subject={base_ref_same}",
                flush=True,
            )
        if base_ledger:
            l_names = part_climb.locked_part_names(base_ledger)
            f_parts = part_climb.select_focus_parts(base_ledger, lock_threshold=part_lock_threshold)
            f_txt = ", ".join(f"{p['name']}:{p['score']:.0f}" if p.get('score') is not None else f"{p['name']}:?" for p in f_parts) or "all locked"
            print(f"[{recipe_id}] parts ({len(base_ledger)}): locked={len(l_names)} ({', '.join(l_names[:4]) or 'none'}) | focus=[{f_txt}]", flush=True)

    if provider is None or base_inconclusive or not total:
        result["note"] = ("base judge inconclusive (rate-limit/canary failure) — skipping promotion"
                          if base_inconclusive else "nothing judged — no judge provider answered the canary")
        return result

    improve_yml = rdir / "improve.yml"
    axis_names: list[str] = []
    if improve_yml.exists():
        raw_axes = yaml.safe_load(improve_yml.read_text(encoding="utf-8")).get("axes")
        if isinstance(raw_axes, dict):
            axis_names = [str(k) for k in raw_axes.keys()]
        elif isinstance(raw_axes, list):
            axis_names = [str(a.get("id") or a.get("name")) for a in raw_axes if isinstance(a, dict) and (a.get("id") or a.get("name"))]
    tried: set[str] = {"base"}
    best_score = passed or 0
    best_quality = float(base.get("quality_score") or 0.0)
    best_name = "base"
    active_ledger = base_ledger
    round_notes: list[str] = list(base.get("vision_guidance") or [])
    if isinstance(base_ref_cmp, dict) and base_ref_cmp.get("mismatches") and (base_ref_match is None or float(base_ref_match) < 85.0):
        for _rm in list(base_ref_cmp.get("mismatches") or [])[:4]:
            _rms = str(_rm).strip()
            if _rms:
                round_notes.append(f"[Reference Comparison mismatch] {_rms[:200]}")
    # Inject Stage-1 design spec & Stage-5 unresolved saved-point gaps so Round 1+ closes every missed checkpoint
    for _g in (manifest.get("stage5_gaps") or []):
        _gs = str(_g).strip()
        if _gs and _gs not in round_notes:
            round_notes.append(_gs)
    _comp_path = rdir / str(manifest.get("stage_comparison") or "stage_comparison.json")
    if _comp_path.is_file():
        try:
            _comp_doc = json.loads(_comp_path.read_text(encoding="utf-8"))
            for _hd in (_comp_doc.get("handoff_directives") or []):
                _hds = str(_hd).strip()
                if _hds and _hds not in round_notes:
                    round_notes.append(_hds)
        except Exception as e:  # noqa: BLE001
            print(f"[{recipe_id}] warning: stage-5 notes unreadable ({type(e).__name__}: {e})", file=sys.stderr)
    _spec_path = rdir / str(manifest.get("design_spec") or "design_spec.yml")
    if _spec_path.is_file():
        try:
            _spec_doc = yaml.safe_load(_spec_path.read_text(encoding="utf-8")) or {}
            _vsum = str((_spec_doc.get("visual_understanding") or {}).get("summary") or "").strip()
            if _vsum:
                round_notes.append(f"[Design Spec target] {_vsum[:220]}")
            _skin_note = str((_spec_doc.get("skin_and_tone") or {}).get("contrast_notes") or "").strip()
            if _skin_note:
                round_notes.append(f"[Skin & Tone target] {_skin_note[:220]}")
        except Exception as e:  # noqa: BLE001
            print(f"[{recipe_id}] warning: design spec unreadable ({type(e).__name__}: {e})", file=sys.stderr)
    for _ad in base_suggestions:
        if _ad.get("source") == "blueprint_audit" and _ad.get("fix_hint"):
            round_notes.append(f"[{_ad['part']}] {_ad['issue']} -> {_ad['fix_hint']}")
    _ref_thresh = float(manifest.get("ref_fidelity_threshold") or 85.0)
    _det_rf = base_det_ref.get("ref_fidelity_score")
    _det_hd = base_det_ref.get("fg_head_crop_similarity")
    _vlm_hd = base_ref_cmp.get("head_match") if isinstance(base_ref_cmp, dict) else None
    mesh_unlocked = bool(
        _is_preserved_mesh
        and ref_img is not None
        and (
            (_det_rf is not None and float(_det_rf) < _ref_thresh)
            or (_det_hd is not None and float(_det_hd) < 0.68)
            or (isinstance(base_ref_match, (int, float)) and float(base_ref_match) < _ref_thresh)
            or (isinstance(_vlm_hd, (int, float)) and float(_vlm_hd) < 75.0)
            or (base_ref_same is False)
            or any(d.get("code") in ("ref_head_mismatch", "ref_edge_blur", "ref_silhouette_mismatch", "disconnected_islands", "non_manifold_geometry") for d in base_defects)
        )
    )
    result["mesh_unlocked"] = mesh_unlocked
    if mesh_unlocked:
        _log(verbose, f"[{recipe_id}] unlocking frozen neural_full.glb for hybrid UV + focal-part refinement (det_ref={_det_rf}, det_head={_det_hd}, vlm_ref={base_ref_match})")
    prior_fps = _prior_version_fingerprints(rdir, manifest)
    state_lock = threading.Lock()
    decider_model = None
    for round_no in range(1, rounds + 1):
        result["rounds_run"] = round_no
        perf_log.RECORDER.stage(f"round {round_no}")
        # Seed both grid sweeps and LLM rewrites from the best scripts found so far
        # so Round 2+ never discards Round 1's winning blueprint.yml or mesh.py edits.
        best_script = _script_for_variant(rdir, workdir, manifest, best_name)
        best_mesh_script = _mesh_script_for_variant(rdir, workdir, manifest, best_name)
        best_defects = _defects_for(result["variants"], best_name) or base_defects
        raw_locked = part_climb.locked_part_names(active_ledger)
        locked_parts, reconciled_parts, reconcile_why = part_climb.reconcile_locked_parts(
            active_ledger, best_defects, round_no=round_no,
        )
        if reconciled_parts:
            _log(verbose, f"[{recipe_id}] temporarily unlocking {reconciled_parts} from {len(raw_locked)} locked ({reconcile_why})")
        focus_parts = part_climb.select_focus_parts(active_ledger, lock_threshold=part_lock_threshold)
        focus_names = [str(p["name"]) for p in focus_parts]
        part_directive = part_climb.format_part_directive(active_ledger, lock_threshold=part_lock_threshold)
        # For multi-version recipes with mesh.py / blueprint.yml, allocate 3 LLM slots
        # (so 2 dedicated slots run surgical mesh.py / blueprint geometry edits per round)
        # while honoring max_variants and backfilling past any prior-version duplicates.
        llm_cap = 3 if (mesh_rel0 and len(prior_fps) >= 2) else 2
        fetch_cap = max_variants + (len(prior_fps) if max_variants > 0 else 0)
        raw_grid = _grid_round(
            rdir, workdir, fetch_cap, tried, grid=(round_no > 1),
            base_text_override=(best_script if best_name != "base" else None),
            mesh_text_override=(best_mesh_script if best_name != "base" else None),
            mesh_unlocked=mesh_unlocked,
            ref_img=ref_img,
        )
        candidates: list[sweep.Variant] = []
        for gv in raw_grid:
            if len(candidates) >= max_variants:
                break
            gfp = _recipe_source_fingerprint(gv.recipe_dir, manifest)
            if gfp in prior_fps:
                _log(verbose, f"[{recipe_id}] skipping {gv.name}: source identical to prior version {prior_fps[gfp]} (anti-oscillation)")
                tried.add(gv.name)
                continue
            candidates.append(gv)
        _log(verbose, f"[{recipe_id}] round {round_no}/{rounds}: {len(candidates)} grid + up to {llm_cap} llm rewrites (best={best_name} {best_score}/{total}, locked={len(locked_parts)}, focus={focus_names or ['all']}, workers={workers})")
        raw_llm = _llm_variants(rdir, workdir, manifest,
                                base_failures if best_name == "base" else _failures_for(result["variants"], best_name),
                                max_new=llm_cap, skip=tried, notes=round_notes,
                                providers_path=providers_path, round_no=round_no,
                                base_text_override=best_script,
                                mesh_text_override=best_mesh_script, defects=best_defects,
                                verbose=verbose, workers=requested_workers, skill_lessons=skill_lessons,
                                part_directive=part_directive, locked_parts=locked_parts)
        for lv in raw_llm:
            lfp = _recipe_source_fingerprint(lv.recipe_dir, manifest)
            if lfp in prior_fps:
                _log(verbose, f"[{recipe_id}] skipping {lv.name}: source identical to prior version {prior_fps[lfp]} (anti-oscillation)")
                tried.add(lv.name)
                continue
            candidates.append(lv)

        if not candidates:
            _log(verbose, f"[{recipe_id}] round {round_no}: no new candidates")
            break

        for v in candidates:
            tried.add(v.name)

        result.setdefault("rounds", []).append({"round": round_no, "variants": [v.name for v in candidates]})
        round_ledger_snap = active_ledger

        def _eval_candidate(item: tuple[int, sweep.Variant]) -> None:
            nonlocal best_score, best_quality, best_name, active_ledger
            idx, v = item
            _log(verbose, f"[{recipe_id}] round {round_no}/{rounds} [{idx}/{len(candidates)}] testing {v.name} ({v.origin})...")
            _run_one(
                v, manifest, provider, workdir, result, verbose, judge_timeout,
                lock=state_lock, part_names=discovered_parts,
                base_ledger=round_ledger_snap, focus_parts=focus_names,
                lock_threshold=part_lock_threshold, ref_img=ref_img,
            )
            # One repair retry: feed the engine's own error back to the model that
            # wrote the rejected variant. The judge is never involved.
            fixed = None
            if v.origin == "llm" and v.status == "rejected":
                with state_lock:
                    cur_best = best_name
                    skip_snap = set(tried)
                    cur_failures = _failures_for(result["variants"], cur_best)
                _log(verbose, f"[{recipe_id}] repairing rejected LLM rewrite {v.name}...")
                fixed = _repair_llm(rdir, workdir, manifest, cur_failures,
                                    v, skip_snap, round_notes, providers_path,
                                    defects=best_defects, skill_lessons=skill_lessons,
                                    part_directive=part_directive, locked_parts=locked_parts,
                                    base_pack_text=best_script, base_mesh_text=best_mesh_script)
                if fixed is not None:
                    with state_lock:
                        if fixed.name in tried:
                            fixed = None
                        else:
                            tried.add(fixed.name)
            if fixed is not None:
                _run_one(
                    fixed, manifest, provider, workdir, result, verbose, judge_timeout,
                    lock=state_lock, part_names=discovered_parts,
                    base_ledger=round_ledger_snap, focus_parts=focus_names,
                    lock_threshold=part_lock_threshold, ref_img=ref_img,
                )
            with state_lock:
                for cand in (v, fixed):
                    if cand is not None and cand.score is not None:
                        cand_rec = next((x for x in reversed(result["variants"]) if x.get("name") == cand.name), None)
                        prog = (cand_rec or {}).get("part_progress") or {}
                        if prog.get("locked_regressed"):
                            _log(verbose, f"[{recipe_id}] {cand.name}: locked part(s) regressed ({prog.get('locked_regressed')}) — holding {best_name}")
                            continue
                        cand_q = float((cand_rec or {}).get("quality_score") or 0.0)
                        focus_gain = (float(prog.get("focus_delta") or 0.0) >= 1.0 or bool(prog.get("improved_parts")))
                        if beats_running_best(cand_q, int(cand.score), best_quality, int(best_score),
                                              focus_gain=focus_gain):
                            best_score, best_quality, best_name = int(cand.score), max(best_quality, cand_q), cand.name
                            if (cand_rec or {}).get("part_ledger"):
                                active_ledger = cand_rec["part_ledger"]

        pool_size = min(workers, len(candidates))
        if pool_size <= 1:
            for idx, v in enumerate(candidates, 1):
                _eval_candidate((idx, v))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=pool_size) as pool:
                list(pool.map(_eval_candidate, enumerate(candidates, 1)))

        _log(verbose, f"[{recipe_id}] round {round_no}: best {best_name} at {best_score}/{total}")

        if round_no == rounds:
            break
        models = prov.text_models("decider", index=round_no, providers_path=providers_path)
        if not models:
            result["decider"] = decide.EMPTY
            continue
        decider_model = models[0]
        _log(verbose, f"[{recipe_id}] running decider triage via {decider_model.model}...")
        triage = decide.triage([_decider_view(v) for v in result["variants"]],
                               decider_model, round_no=round_no, max_rounds=rounds,
                               axes=axis_names)
        result["decider"] = triage
        round_notes = [str(c) for c in (triage.get("changes") or []) if c]
        # Decider triage is strictly advisory (#16/#48): record its guidance without
        # halting rounds early or overriding the numeric leader.
        result.setdefault("triage_notes", []).append({
            "round": round_no,
            "continue": bool(triage.get("continue", True)),
            "keep": list(triage.get("keep") or []),
            "rationale": str(triage.get("rationale") or "")[:200],
        })
        _log(verbose, f"[{recipe_id}] decider (advisory): continue={triage['continue']} "
                      f"{triage['rationale'][:120]}")

    # ---- Per-component comparison & multi-component cherry-pick merge --------
    def _major_defects_pre(rec: dict) -> int:
        return sum(1 for d in (rec.get("visual_defects") or []) if d.get("severity") == "major")

    promoted_components = part_climb.select_promoted_components(
        base_ledger,
        result["variants"],
        base_score=int(base.get("score") or 0),
        base_major_defects=_major_defects_pre(base),
        min_delta=1.0,
        lock_threshold=part_lock_threshold,
    )
    if promoted_components:
        result["promoted_components"] = promoted_components
        winner_variants = sorted({str(info["variant"]) for info in promoted_components.values()})
        if len(winner_variants) >= 2:
            merged_dir = workdir / "variants" / "merged_parts"
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            shutil.copytree(rdir, merged_dir, ignore=shutil.ignore_patterns("out", "__pycache__"))
            applied_all: dict[str, dict] = {}
            # Splice improved components in mesh / blueprint source
            if mesh_rel0 and base_mesh_text0 is not None:
                mesh_kind = "blueprint" if is_blueprint0 else "mesh"
                cand_mesh_texts: dict[str, str] = {}
                for vn in winner_variants:
                    mp = workdir / "variants" / vn / str(mesh_rel0)
                    if mp.is_file():
                        cand_mesh_texts[vn] = mp.read_text(encoding="utf-8")
                merged_mesh, applied_mesh = part_climb.merge_promoted_components(
                    base_mesh_text0, cand_mesh_texts, promoted_components, kind=mesh_kind,
                )
                if applied_mesh and merged_mesh != base_mesh_text0:
                    (merged_dir / str(mesh_rel0)).write_text(merged_mesh, encoding="utf-8")
                    applied_all.update(applied_mesh)


            distinct_applied_variants = {str(info["variant"]) for info in applied_all.values()}
            if len(applied_all) >= 2 and len(distinct_applied_variants) >= 2:
                change_tags = [
                    f"{p}:{info['from_score']:.0f}->{info['to_score']:.0f}({info['variant']})"
                    for p, info in sorted(applied_all.items())
                ]
                merged_v = sweep.Variant(
                    name="merged_parts",
                    recipe_dir=merged_dir,
                    origin="merge",
                    changes=change_tags,
                    mesh_script=str(mesh_rel0) if mesh_rel0 else None,
                )
                _log(
                    verbose,
                    f"[{recipe_id}] merging {len(applied_all)} promoted component(s) from "
                    f"{len(distinct_applied_variants)} candidates into merged_parts: "
                    f"{', '.join(change_tags[:5])}",
                )
                _run_one(
                    merged_v, manifest, provider, workdir, result, verbose, judge_timeout,
                    part_names=discovered_parts, base_ledger=base_ledger,
                    focus_parts=list(applied_all.keys()), lock_threshold=part_lock_threshold,
                )
                result["merged_components"] = applied_all
            else:
                shutil.rmtree(merged_dir, ignore_errors=True)

    # ---- 2nd VLM targeted check on top near-miss + dual-VLM A/B + arbitration ---
    top_pre = sorted(
        (v for v in result["variants"] if v.get("score") is not None and v.get("name") != "base"),
        key=lambda v: (-v["score"], -float(v.get("quality_score") or 0.0)),
    )
    if secondary_provider is not None and top_pre:
        cand0 = top_pre[0]
        if 1 <= len(cand0.get("failures") or []) <= 2:
            c0_imgs = renders_of(workdir / "variants" / cand0["name"] / "out")
            sec_notes, sec_calls = _second_opinion_on_failures(
                secondary_provider, manifest, c0_imgs, cand0["failures"], min(judge_timeout, 45),
            )
            result["judge"]["spend"] += sec_calls
            if sec_notes:
                cand0["second_opinion"] = sec_notes

    base_img = imgs[0] if imgs else None
    if base_img is not None and total and best_score == total:
        tied = [v for v in result["variants"]
                if v.get("name") != "base" and v.get("score") == total and v.get("status") == "judged"]
        tied.sort(key=lambda v: (-float(v.get("quality_score") or 0.0), v.get("origin") != "llm"))
        ab_picks: list[dict] = []
        best_merge = next((v for v in tied if v.get("origin") == "merge"), None)
        if best_merge is not None:
            ab_picks.append(best_merge)
        best_llm = next((v for v in tied if v.get("origin") == "llm"), None)
        if best_llm is not None and best_llm not in ab_picks:
            ab_picks.append(best_llm)
        for v in tied:
            if v not in ab_picks:
                ab_picks.append(v)
            if len(ab_picks) >= 3:
                break
        if decider_model is None:
            d_models = prov.text_models("decider", providers_path=providers_path)
            decider_model = d_models[0] if d_models else None
        for cand in ab_picks:
            c_imgs = renders_of(workdir / "variants" / cand["name"] / "out")
            if not c_imgs:
                continue
            votes = [_ab_vote(provider, base_img, c_imgs[0], workdir, judge_timeout)]
            result["judge"]["spend"] += 2
            if secondary_provider is not None:
                votes.append(_ab_vote(secondary_provider, base_img, c_imgs[0],
                                      workdir, min(judge_timeout, 45)))
                result["judge"]["spend"] += 2
            cand["ab_verdicts"] = votes
            yes_votes = sum(1 for vt in votes if vt.get("prefers_candidate"))
            won = False
            if len(votes) == 1:
                won = yes_votes == 1
            elif yes_votes == len(votes):
                won = True
            elif yes_votes > 0 and decider_model is not None:
                # Split A/B vote: decider arbitration is strictly advisory (#16) and never
                # awards +5.0 quality or flips promotion on a non-unanimous VLM vote.
                arb = decide.arbitrate_promotion(
                    _decider_view(base), _decider_view(cand), votes, decider_model,
                )
                cand["advisory_arbitration"] = arb
                won = False
                _log(verbose, f"[{recipe_id}] A/B split vote on {cand['name']} (HOLD; advisory arbiter="
                              f"{arb.get('decision')}: {arb.get('rationale', '')[:100]})")
            if won:
                cand["ab_wins"] = 1
                cand["quality_score"] = round(float(cand.get("quality_score") or 0.0) + 5.0, 2)
            vote_summary = "; ".join(
                f"{vt['judge']}: ab={vt.get('pick_ab')}/ba={vt.get('pick_ba')}->"
                f"{'CAND' if vt.get('prefers_candidate') else 'base'}"
                for vt in votes
            )
            _log(verbose, f"[{recipe_id}] A/B vs base for {cand['name']}: "
                          f"{'PROMOTE (+5.0 -> ' + str(cand['quality_score']) + ')' if won else 'HOLD'} "
                          f"[{vote_summary}]")

    # ---- rank and pick the winner -------------------------------------------
    def _locked_regressed(rec: dict) -> bool:
        return bool(((rec.get("part_progress") or {}).get("locked_regressed")))

    ranked = sorted(
        (v for v in result["variants"] if v.get("score") is not None),
        key=lambda v: (_locked_regressed(v),
                       -float(v.get("quality_score") or 0.0),
                       -v["score"], -int(v.get("ab_wins") or 0),
                       len(v.get("failures") or []), v["name"] != "base"))
    result["ranking"] = [v["name"] for v in ranked]
    top = ranked[0] if ranked else None
    def _major_defects(rec: dict) -> int:
        return sum(1 for d in (rec.get("visual_defects") or []) if d.get("severity") == "major")

    def _lost_ab_unanimously(rec: dict) -> bool:
        votes = rec.get("ab_verdicts") or []
        if not votes:
            return False
        return all(
            (not vt.get("prefers_candidate"))
            and (vt.get("pick_ab") == "left" and vt.get("pick_ba") == "right")
            for vt in votes
        )

    def _ab_vetoes_candidate(rec: dict, *, det_ref_ok: bool = False) -> bool:
        if not _lost_ab_unanimously(rec):
            return False
        votes = rec.get("ab_verdicts") or []
        # A render-only A/B judge never sees ref_front.png; do not let reference-blind A/B holds
        # veto a candidate with verified deterministic foreground reference gains + comparable craft.
        if det_ref_ok and ref_img is not None and all(not vt.get("with_ref") for vt in votes):
            c_craft = rec.get("craftsmanship_score")
            b_craft = base.get("craftsmanship_score")
            if not (isinstance(c_craft, (int, float)) and isinstance(b_craft, (int, float)) and float(c_craft) < float(b_craft) - 5.0):
                return False
        return True

    base_q = float(base.get("quality_score") or 0.0)
    # Prefer verified `merged_parts` when it cleanly combines strictly more promoted components than `top`
    merged_rec = next(
        (v for v in ranked if v.get("name") == "merged_parts" and v.get("status") == "judged"),
        None,
    )
    if merged_rec is not None and top is not None and top.get("name") != "merged_parts":
        m_prog = merged_rec.get("part_progress") or {}
        t_prog = top.get("part_progress") or {}
        m_imp = len(m_prog.get("improved_parts") or [])
        t_imp = len(t_prog.get("improved_parts") or [])
        m_q = float(merged_rec.get("quality_score") or 0.0)
        t_q = float(top.get("quality_score") or 0.0)
        if (
            not _locked_regressed(merged_rec)
            and (merged_rec.get("score") or 0) >= (top.get("score") or 0)
            and _major_defects(merged_rec) <= _major_defects(base)
            and not _lost_ab_unanimously(merged_rec)
            and m_imp > t_imp
            and m_imp >= 2
            and m_q >= base_q - 0.1
            and m_q >= t_q - 0.5
        ):
            top = merged_rec

    # MIN_PROMOTION_QUALITY and _regressed_passing_question are module-level.
    top_q = float((top or {}).get("quality_score") or 0.0)
    top_total = int((top or {}).get("total") or 0)
    top_pct = (100.0 * float((top or {}).get("score") or 0) / float(top_total)) if top_total > 0 else 0.0
    meets_quality_floor = bool(top_q >= MIN_PROMOTION_QUALITY and (top_total == 0 or top_pct >= (MIN_PROMOTION_VISION_RATIO * 100.0)))
    no_q_regression = bool(top is not None and not _regressed_passing_question(base, top))
    base_craft_v = base.get("craftsmanship_score")
    top_craft_v = (top or {}).get("craftsmanship_score")
    genuine_craft_delta = (
        (isinstance(top_craft_v, (int, float)) and isinstance(base_craft_v, (int, float)) and top_craft_v >= base_craft_v + 1.0)
        or (top_q >= base_q + 2.0)
    )
    top_prog = (top or {}).get("part_progress") or {}
    craft_gain = bool(
        top is not None
        and not _locked_regressed(top)
        and no_q_regression
        and (top.get("score") or 0) >= (base.get("score") or 0)
        and top_q >= base_q + 0.5
        and genuine_craft_delta
        and _major_defects(top) <= _major_defects(base)
        and not _lost_ab_unanimously(top)
    )
    part_gain = bool(
        top is not None
        and not _locked_regressed(top)
        and no_q_regression
        and (top.get("score") or 0) >= (base.get("score") or 0)
        and (
            float(top_prog.get("focus_delta") or 0.0) >= 1.0
            or bool(top_prog.get("improved_parts"))
        )
        and top_q >= base_q - 0.1
        and _major_defects(top) <= _major_defects(base)
        and not _lost_ab_unanimously(top)
    )
    promo_blocked_reason = ""
    suspects = suspect_questions(result["variants"])
    if suspects:
        result["suspect_questions"] = suspects
        _log(verbose, f"[{recipe_id}] warning: the base and every judged variant failed {suspects}; "
                      "check the question and the judge")
    # Checks that need no model come first: a variant they reject is never re-scored.
    if not promo_blocked_reason and top is not None and top["name"] != "base" and isinstance(base_ref_match, (int, float)):
        cand_rm = top.get("reference_match_score")
        if base_ref_same is True and top.get("same_subject_and_style") is False:
            promo_blocked_reason = f"candidate {top['name']} drifted off reference subject/style"
        elif isinstance(cand_rm, (int, float)) and float(cand_rm) < float(base_ref_match) - 10.0:
            promo_blocked_reason = (
                f"candidate {top['name']} regressed reference match "
                f"({cand_rm:.0f} < base {float(base_ref_match):.0f} - 10)"
            )
    if top is not None and top["name"] != "base":
        top_dir = workdir / "variants" / str(top["name"])
        if top_dir.is_dir():
            top_fp = _recipe_source_fingerprint(top_dir, manifest)
            if top_fp in prior_fps:
                promo_blocked_reason = f"candidate {top['name']} matches prior version {prior_fps[top_fp]} (anti-oscillation)"
            else:
                mesh_changed = _candidate_mesh_changed(rdir, top_dir, manifest)
                top["mesh_changed"] = mesh_changed
                vdiff = _compare_candidate_visual_diff(workdir, str(top["name"]))
                if vdiff is not None:
                    top["visual_diff"] = vdiff
                    if (
                        mesh_rel0
                        and not mesh_changed
                        and vdiff["ssim"] >= 0.992
                        and vdiff["mean_delta_e"] < 0.8
                    ):
                        promo_blocked_reason = (
                            f"candidate {top['name']} did not edit {mesh_rel0} and renders nearly identically "
                            f"to base (SSIM={vdiff['ssim']}, dE={vdiff['mean_delta_e']})"
                        )
    perf_log.RECORDER.stage("confirm")
    # The judge is non-deterministic and the winner is the best of several noisy draws, so
    # base and winner are re-scored CONFIRM_RUNS times each and the gain must exceed the noise
    # measured on those repeats (see confirm_gain). A re-score that returns nothing counts as
    # NOT confirmed: no result is never a pass.
    confirm_ok = True
    if (provider is not None and top is not None and top["name"] != "base" and total and passed is not None
            and not promo_blocked_reason):
        confirm_ok = False
        with_craft = isinstance(base_craft_v, (int, float))
        top_first_craft = top_craft_v if isinstance(top_craft_v, (int, float)) else base_craft_v
        with_ref = isinstance(base_ref_match, (int, float)) and ref_img is not None
        top_ref_v = top.get("reference_match_score")
        top_same_v = top.get("same_subject_and_style")
        top_first_ref = float(top_ref_v) if isinstance(top_ref_v, (int, float)) else base_ref_match
        top_first_same = top_same_v if isinstance(top_ref_v, (int, float)) else base_ref_same

        def _cw(rec: dict) -> float:
            return 24.0 if rec.get("reward_score") is not None else 30.0

        top_imgs = renders_of(workdir / "variants" / str(top["name"]) / "out")
        base_imgs = renders_of(base_out)
        top_fresh: list[float] = []
        base_draws: list[float] = []
        base_first = _judged_points(
            float(passed) / float(total),
            base_craft_v if with_craft else None,
            _cw(base),
            ref_match=(base_ref_match if with_ref else None),
            same_subject=(base_ref_same if with_ref else None),
        )
        fixed_delta: float | None = None
        if top.get("total"):
            top_first = _judged_points(
                float(top["score"]) / float(top["total"]),
                top_first_craft if with_craft else None,
                _cw(top),
                ref_match=(top_first_ref if with_ref else None),
                same_subject=(top_first_same if with_ref else None),
            )
            fixed_delta = (top_q - top_first) - (base_q - base_first)
        failed_rescore = False
        for repeat in range(CONFIRM_RUNS):
            with judge_vision.resampled(repeat):
                pt = _rejudge_points(
                    provider, manifest, top_imgs, judge_timeout, with_craft=with_craft,
                    craft_weight=_cw(top), part_names=discovered_parts,
                    with_ref=with_ref, ref_img=ref_img,
                    out_sheet=workdir / "variants" / str(top["name"]) / "out" / "ref_vs_render.png",
                )
                pb = _rejudge_points(
                    provider, manifest, base_imgs, judge_timeout, with_craft=with_craft,
                    craft_weight=_cw(base), part_names=discovered_parts,
                    with_ref=with_ref, ref_img=ref_img,
                    out_sheet=base_out / "ref_vs_render.png",
                )
            result["judge"]["spend"] += 2 * (
                len(manifest.get("judge_questions") or []) + (1 if with_craft else 0) + (1 if with_ref else 0)
            )
            if pt is None or pb is None:
                failed_rescore = True
                break
            top_fresh.append(pt)
            base_draws.append(pb)
            if fixed_delta is not None and confirm_is_hopeless(top_fresh, base_draws, fixed_delta, CONFIRM_RUNS):
                break
        if failed_rescore or fixed_delta is None:
            top["confirm"] = {"ok": False, "reason": "a confirmation re-score returned no result"}
        else:
            top["confirm"] = confirm_gain(top_fresh, base_draws, fixed_delta)
            top["confirm"].update({
                "planned_runs": CONFIRM_RUNS, "stopped_early": len(top_fresh) < CONFIRM_RUNS,
                "fixed_delta": round(fixed_delta, 3),
                "top_scores": [round(x, 3) for x in top_fresh], "base_scores": [round(x, 3) for x in base_draws],
            })
            confirm_ok = bool(top["confirm"]["ok"])
            if (
                not confirm_ok
                and fixed_delta >= 2.0
                and float(top["confirm"].get("gain") or 0.0) >= BEST_QUALITY_MARGIN
                and _det_ref_confirms_gain(
                    top, base,
                    no_q_regression=no_q_regression,
                    locked_regressed=_locked_regressed(top),
                )
            ):
                det_rf_delta = round(float(top["ref_fidelity_score"]) - float(base["ref_fidelity_score"]), 2)
                top["confirm"]["ok"] = True
                top["confirm"]["deterministic_ref_confirmed"] = True
                top["confirm"]["det_ref_delta"] = det_rf_delta
                confirm_ok = True
        _log(verbose, f"[{recipe_id}] confirm re-score {top['name']}: {top['confirm']} "
                      f"-> {'confirmed' if confirm_ok else 'NOT confirmed'}")
    if not confirm_ok:
        c = top.get("confirm") or {}
        promo_blocked_reason = (
            f"candidate {top['name']} not confirmed on re-score "
            + (f"({c['reason']})" if c.get("reason")
               else f"(gain {c.get('gain')} < margin {c.get('margin')}, judge noise sd {c.get('noise_sd')})"))
    det_ref_top_ok = bool(
        top is not None
        and ref_img is not None
        and _det_ref_confirms_gain(
            top, base,
            no_q_regression=no_q_regression,
            locked_regressed=_locked_regressed(top),
        )
    )
    beats_base = bool(
        top and top["name"] != "base" and not _locked_regressed(top)
        and not _ab_vetoes_candidate(top, det_ref_ok=det_ref_top_ok)
        and not promo_blocked_reason
        and meets_quality_floor
        and (base.get("total") or 0) > 0 and (
            (top.get("score") or 0) > (base.get("score") or 0)
            or int(top.get("ab_wins") or 0) > 0
            or craft_gain
            or part_gain
            or (
                isinstance(top.get("ref_fidelity_score"), (int, float))
                and isinstance(base.get("ref_fidelity_score"), (int, float))
                and float(top["ref_fidelity_score"]) >= float(base["ref_fidelity_score"]) + 1.5
                and top_q >= base_q + 0.5
            )
        )
    )
    if beats_base and top is not None:
        result["promoted"] = True
        result["winner"] = top["name"]
        result["part_ledger"] = top.get("part_ledger") or base_ledger
    elif ranked:
        result["winner"] = "base"
        result["part_ledger"] = base_ledger
        result["note"] = promo_blocked_reason or "no variant scored better than the shipped pack"
    result["base_quality"] = base_q
    # Work-in-progress ratchet: a variant that is genuinely better than this run's base but
    # below the 70/75% promotion floor is still real progress. Record it as a checkpoint so
    # the next run resumes from it instead of throwing it away and starting over (the floor
    # keeps gating showcase/README promotion, not progress).
    if (
        not result.get("promoted")
        and top is not None and top["name"] != "base"
        and top.get("status") == "judged"
        and not promo_blocked_reason
        and not _locked_regressed(top)
        and no_q_regression
        and (top.get("score") or 0) >= (base.get("score") or 0)
        and top_q >= base_q + CHECKPOINT_MIN_GAIN
        and _major_defects(top) <= _major_defects(base)
        and not _ab_vetoes_candidate(top, det_ref_ok=det_ref_top_ok)
    ):
        result["checkpoint"] = {
            "variant": top["name"], "quality_score": top_q, "base_quality": base_q,
            "score": top.get("score"), "total": top.get("total"),
            "meets_floor": meets_quality_floor, "confirm": top.get("confirm"),
        }
        _log(verbose, f"[{recipe_id}] checkpoint: {top['name']} quality {top_q} beats base {base_q} "
                      f"(below promotion floor; saved as work-in-progress)")
    perf_log.RECORDER.stage("explain")
    if decider_model is None:
        d_models = prov.text_models("decider", providers_path=providers_path)
        decider_model = d_models[0] if d_models else None
    if decider_model is not None and ranked:
        result["explanation"] = decide.explain([_decider_view(v) for v in ranked], decider_model)
    return result


def _norm_source_text(path: Path | None) -> str:
    if path is None or not path.is_file():
        return ""
    lines = [ln.rstrip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    return "\n".join(lines).strip()


def _recipe_source_fingerprint(rdir: Path, manifest: dict) -> str:
    """Stable SHA-256 over a recipe's geometry & pack sources (ignoring parts_state.json / manifest id)."""
    script_rel = manifest.get("script")
    bd_txt = _norm_source_text(rdir / str(script_rel)) if script_rel else ""
    mesh_rel, _ = sweep.resolve_mesh_source(manifest, rdir)
    mesh_txt = _norm_source_text(rdir / str(mesh_rel)) if mesh_rel else ""
    h = hashlib.sha256()
    h.update(b"BD\0")
    h.update(bd_txt.encode("utf-8"))
    h.update(b"\0MESH\0")
    h.update(mesh_txt.encode("utf-8"))
    nf_rel = manifest.get("neural_full_glb")
    if nf_rel:
        nf_p = rdir / str(nf_rel)
        if nf_p.is_file():
            h.update(b"\0NEURAL_GLB\0")
            h.update(hashlib.sha256(nf_p.read_bytes()).digest())
        rfx = manifest.get("render_fx")
        if rfx:
            h.update(b"\0RFX\0")
            h.update(json.dumps(rfx, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _prior_version_fingerprints(rdir: Path, manifest: dict) -> dict[str, str]:
    """Map source fingerprint -> version name (e.g. 'v6') across all sibling recipes/<kind>/v* dirs."""
    fps: dict[str, str] = {}
    parent = rdir.parent
    if not parent.is_dir():
        return fps
    for sub in sorted(parent.iterdir(), key=lambda d: d.name):
        if not sub.is_dir() or not re.fullmatch(r"v\d+", sub.name):
            continue
        mpath = sub / "manifest.yml"
        if not mpath.is_file():
            continue
        try:
            sub_man = yaml.safe_load(mpath.read_text(encoding="utf-8")) or manifest
        except Exception:  # noqa: BLE001
            sub_man = manifest
        fp = _recipe_source_fingerprint(sub, sub_man)
        fps.setdefault(fp, sub.name)
    fps.setdefault(_recipe_source_fingerprint(rdir, manifest), rdir.name)
    return fps


def _candidate_mesh_changed(base_dir: Path, cand_dir: Path, manifest: dict) -> bool:
    """True if cand_dir actually changed mesh.py / blueprint.yml / neural_full_glb vs base_dir."""
    nf_rel = manifest.get("neural_full_glb")
    if nf_rel:
        b_nf = base_dir / str(nf_rel)
        c_nf = cand_dir / str(nf_rel)
        if b_nf.is_file() and c_nf.is_file():
            if hashlib.sha256(b_nf.read_bytes()).digest() != hashlib.sha256(c_nf.read_bytes()).digest():
                return True
    mesh_rel, _ = sweep.resolve_mesh_source(manifest, base_dir)
    if not mesh_rel:
        return True
    return _norm_source_text(base_dir / str(mesh_rel)) != _norm_source_text(cand_dir / str(mesh_rel))


def _compare_candidate_visual_diff(workdir: Path, cand_name: str) -> dict | None:
    """Compare base vs candidate primary studio renders via deterministic SSIM / CIE Lab deltaE."""
    base_dir = workdir / "variants" / "base"
    base_out = (base_dir / "out") if (base_dir / "out").is_dir() else base_dir
    cand_out = workdir / "variants" / cand_name / "out"
    if not base_out.is_dir() or not cand_out.is_dir():
        return None
    base_imgs = renders_of(base_out)
    cand_imgs = renders_of(cand_out)
    if not base_imgs or not cand_imgs:
        return None
    try:
        from verify import image_metrics  # type: ignore
    except Exception:  # noqa: BLE001
        try:
            import image_metrics  # type: ignore
        except Exception:  # noqa: BLE001
            return None
    try:
        metrics = image_metrics.compare_images(base_imgs[0], cand_imgs[0])
        return {
            # No defaults: a missing field must not read as "identical".
            "ssim": round(float(metrics["ssim"]), 4),
            "mean_delta_e": round(float(metrics["delta_e"]), 3),
            "pct_changed": round(100.0 * float(metrics["diff_pixel_ratio"]), 3),
        }
    except Exception:  # noqa: BLE001
        return None


def _local_reward_eval(imgs: list[Path], manifest: dict) -> tuple[float | None, dict[str, float], dict[str, Any] | None]:
    """Compute fast local CPU reward signals (SigLIP-2 ONNX, plus PickScore if enabled in-process)."""
    if not imgs:
        return None, {}, None
    try:
        import reward_models  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return None, {}, None
    subj = str(manifest.get("kind") or manifest.get("id") or "3D game asset").strip()
    sig_res = reward_models.score_with_siglip2(imgs, subj)
    ps_res = None
    if os.environ.get("AGENTRIG_PICKSCORE_LOCAL", "0") == "1":
        ps_res = reward_models.score_with_pickscore(imgs[0], f"a 3D game asset render of {subj}")
    fused = reward_models.combine_reward_signals(
        siglip2_result=sig_res if sig_res.get("status") == "OK" else None,
        pickscore_result=ps_res if isinstance(ps_res, dict) and ps_res.get("status") == "OK" else None,
    )
    if fused.get("status") != "OK":
        return None, {}, sig_res if sig_res.get("status") == "OK" else None
    return fused.get("score_0_100"), dict(fused.get("signals") or {}), sig_res if sig_res.get("status") == "OK" else None


def _compact_verdict_ctx(verdict: dict) -> dict:
    glb = verdict.get("glb") if isinstance(verdict.get("glb"), dict) else {}
    return {
        "status": verdict.get("status"),
        "glb": {
            "meshes": glb.get("meshes"),
            "anim_channel_count": glb.get("anim_channel_count"),
            "prim_vertex_counts": list(glb.get("prim_vertex_counts") or [])[:64],
        },
        "scene_metrics": verdict.get("scene_metrics") if isinstance(verdict.get("scene_metrics"), dict) else {},
        "precheck": verdict.get("precheck") if isinstance(verdict.get("precheck"), dict) else {},
        "kit_critic": verdict.get("kit_critic") if isinstance(verdict.get("kit_critic"), dict) else None,
        "khronos": verdict.get("khronos") if isinstance(verdict.get("khronos"), dict) else None,
    }


def _structural(verdict: dict) -> dict:
    out: dict = {}
    for key in ("clips_count", "rig_mode", "meshes", "skins", "armatures", "animations"):
        if key in verdict:
            out[key] = verdict[key]
    glb = verdict.get("glb")
    if isinstance(glb, dict):
        for key in ("meshes", "skins", "armatures", "animations", "rig_mode"):
            if key in glb:
                out.setdefault(key, glb[key])
    kit_critic = verdict.get("kit_critic")
    if isinstance(kit_critic, dict):
        out["kit_critic_score"] = kit_critic.get("score_0_100")
        out["kit_critic_findings"] = kit_critic.get("findings") or []
    return out


def _base_record(name: str, rc: int, verdict: dict) -> dict:
    return {"name": name, "origin": "shipped", "status": "rejected", "score": None,
            "detail": f"gate exited {rc}", "failures": [], "judge_status": "not judged"}


def _run_one(variant: sweep.Variant, manifest: dict, provider, workdir: Path,
             result: dict, verbose: bool, judge_timeout: int,
             lock: threading.Lock | None = None,
             part_names: list[str] | None = None,
             base_ledger: dict | None = None,
             focus_parts: list[str] | None = None,
             lock_threshold: float = part_climb.DEFAULT_LOCK_THRESHOLD,
             ref_img: Path | None = None) -> None:
    out = variant.recipe_dir / "out"
    rc, verdict, secs = run_gate(variant.recipe_dir, out, out / "verdict.json")
    if rc != 0:
        variant.status = "rejected"
        variant.detail = (f"gate failed in {secs:.0f}s: "
                          + "; ".join(map(str, (verdict.get("problems") or [f"exit {rc}"])[:2]))
                          [:300])
        if verbose:
            print(f"[{result['recipe']}] {variant.name}: REJECTED — {variant.detail[:120]}", flush=True)
        rec = _record(variant, None, None, {}, _structural(verdict), rc)
        if lock is not None:
            with lock:
                result["variants"].append(rec)
        else:
            result["variants"].append(rec)
        return
    imgs = renders_of(out)
    _m_judge = (dict(manifest, _part_names=part_names) if part_names else manifest)
    jrep = (prov.judge_with(provider, _m_judge, imgs, timeout=judge_timeout) if imgs
            else {"status": "FAIL", "checks": [], "error": "no render to judge"})
    spend_delta = len(manifest.get("judge_questions") or [])
    if jrep.get("status") == "INCONCLUSIVE":
        variant.status, variant.score, variant.judge = "inconclusive", None, jrep
        rec = _record(variant, None, None, [], _structural(verdict), 0, jrep)
        rec["quality_score"] = quality_score(verdict, None, None, tri_budget=manifest.get("tri_budget"))
        passed = total = None
        failures = []
    else:
        passed, total, failures = score_variant(jrep)
        variant.status, variant.score, variant.judge = "judged", passed, jrep
        rec = _record(variant, passed, total, failures, _structural(verdict), 0, jrep)
        base_rec = next((x for x in result.get("variants") or [] if x.get("name") == "base"), None)
        base_has_craft = (base_rec or {}).get("craftsmanship_score") is not None
        base_sc = (base_rec or {}).get("score") or 0
        cand_craft = None
        cand_defects: list[dict] = []
        _cand_preserved = bool(manifest.get("preserve_source_mesh") or manifest.get("neural_full_glb"))
        cand_suggestions = _merge_defects(
            _score_suggestions(verdict, preserve_source_mesh=_cand_preserved),
            _blueprint_audit_defects(variant.recipe_dir, manifest),
        )
        rec["score_suggestions"] = cand_suggestions
        cand_sil = None
        if (base_has_craft or part_names) and imgs and (variant.origin == "llm" or (passed is not None and passed >= base_sc)):
            cached_sp = jrep.get("single_pass_critique") if isinstance(jrep, dict) else None
            if isinstance(cached_sp, dict) and cached_sp.get("craftsmanship_score") is not None and (not part_names or cached_sp.get("part_scores")):
                crit = cached_sp
            else:
                crit_to = (
                    max(judge_timeout, 300)
                    if not judge_vision.is_remote_endpoint(provider.base_url)
                    else min(judge_timeout, 60)
                )
                crit = prov.critique_with(
                    provider, manifest, imgs, timeout=crit_to,
                    part_names=part_names,
                )
                if crit.get("image"):
                    spend_delta += 1
            cand_craft = crit.get("craftsmanship_score")
            cand_sil = crit.get("silhouette_match")
            cand_defects = list(crit.get("defects") or [])
            rec["visual_defects"] = cand_defects
            rec["aesthetic_score"] = crit.get("aesthetic_score")
            rec["craftsmanship_score"] = cand_craft
            rec["silhouette_match"] = cand_sil
            rec["perceived_subject"] = crit.get("perceived_subject") or ""
            rec["vision_guidance"] = list(crit.get("guidance") or [])
            rec["part_scores"] = crit.get("part_scores") or {}
            if part_names or base_ledger:
                cand_ledger = part_climb.update_ledger(
                    base_ledger, part_names or [], crit, verdict,
                    lock_threshold=lock_threshold,
                )
                rec["part_ledger"] = cand_ledger
                rec["part_progress"] = part_climb.evaluate_part_progress(
                    base_ledger, cand_ledger, focus_parts or [],
                )
        # quality_score() has two formulas (with / without a craftsmanship critique). Scores
        # from different formulas are not comparable, so every candidate is scored with the
        # SAME formula as the base: if the base was critiqued, a candidate that skipped its
        # critique inherits the base's craft/defects/silhouette (neutral, never a free win);
        # if the base was not critiqued, no candidate's craft score enters its quality.
        q_craft, q_defects, q_sil = None, _merge_defects(cand_suggestions, cand_defects), cand_sil
        if base_has_craft:
            if isinstance(cand_craft, (int, float)):
                q_craft = float(cand_craft)
            else:
                q_craft = float((base_rec or {}).get("craftsmanship_score"))
                q_defects = _merge_defects(cand_suggestions, list((base_rec or {}).get("visual_defects") or []))
                q_sil = (base_rec or {}).get("silhouette_match")
                rec["craft_imputed"] = True
        base_has_ref = (base_rec or {}).get("reference_match_score") is not None
        cand_ref_img = _resolve_reference_image(manifest, variant.recipe_dir) or ref_img
        cand_ref_cmp: dict[str, Any] = {}
        cand_ref_match = None
        cand_ref_same = None
        if (base_has_ref or cand_ref_img is not None) and cand_ref_img is not None and imgs and (
            base_has_ref or variant.origin == "llm" or (passed is not None and passed >= base_sc)
        ):
            ref_to = (
                max(judge_timeout, 300)
                if not judge_vision.is_remote_endpoint(provider.base_url)
                else min(judge_timeout, 60)
            )
            cand_ref_cmp = _compare_ref_metrics(
                provider, manifest, imgs, cand_ref_img,
                out_sheet=out / "ref_vs_render.png",
                timeout=ref_to,
            )
            cand_ref_match = cand_ref_cmp.get("reference_match_score") if isinstance(cand_ref_cmp, dict) else None
            cand_ref_same = cand_ref_cmp.get("same_subject_and_style") if isinstance(cand_ref_cmp, dict) else None
            if cand_ref_match is not None:
                spend_delta += 1
        cand_det_ref = _deterministic_ref_eval(manifest, variant.recipe_dir, imgs, cand_ref_img) if cand_ref_img is not None else {}
        if cand_det_ref.get("findings"):
            cand_defects = _merge_defects(cand_defects, cand_det_ref["findings"])
            q_defects = _merge_defects(q_defects, cand_det_ref["findings"])
        rec["reference_match_score"] = cand_ref_match
        rec["ref_silhouette_match"] = cand_ref_cmp.get("silhouette_match") if isinstance(cand_ref_cmp, dict) else None
        rec["ref_color_match"] = cand_ref_cmp.get("color_match") if isinstance(cand_ref_cmp, dict) else None
        rec["ref_head_match"] = cand_ref_cmp.get("head_match") if isinstance(cand_ref_cmp, dict) else None
        rec["same_subject_and_style"] = cand_ref_same
        rec["reference_comparison"] = cand_ref_cmp or None
        rec["ref_fidelity_score"] = cand_det_ref.get("ref_fidelity_score")
        rec["ref_head_score"] = cand_det_ref.get("fg_head_crop_similarity")
        rec["ref_edge_score"] = cand_det_ref.get("fg_edge_similarity")
        rec["ref_silhouette_iou"] = cand_det_ref.get("fg_silhouette_iou")
        q_ref = None
        q_ref_same = None
        if base_has_ref:
            if isinstance(cand_ref_match, (int, float)):
                q_ref = float(cand_ref_match)
                q_ref_same = cand_ref_same
            else:
                q_ref = float((base_rec or {}).get("reference_match_score"))
                q_ref_same = (base_rec or {}).get("same_subject_and_style")
                rec["ref_imputed"] = True

        cand_reward_score, cand_reward_signals, cand_siglip2 = _local_reward_eval(imgs, manifest)
        rec["reward_score"] = cand_reward_score
        rec["reward_signals"] = cand_reward_signals
        if cand_siglip2 is not None:
            rec["siglip2"] = cand_siglip2
        rec["quality_verdict_ctx"] = _compact_verdict_ctx(verdict)
        rec["quality_score"] = quality_score(
            verdict, passed, total,
            craftsmanship_score=q_craft,
            defects=q_defects,
            silhouette_match=q_sil,
            reward_score=cand_reward_score,
            tri_budget=manifest.get("tri_budget"),
            reference_match=q_ref,
            same_subject_and_style=q_ref_same,
            det_ref_fidelity=cand_det_ref.get("ref_fidelity_score"),
            det_head_similarity=cand_det_ref.get("fg_head_crop_similarity"),
        )
        rec["judge_id"] = getattr(provider, "id", None)
        rec["judge_model"] = getattr(provider, "model", None) or "auto"
        if rec.get("aesthetic_score") is None:
            fallback_src = cand_craft if isinstance(cand_craft, (int, float)) else rec.get("quality_score")
            if isinstance(fallback_src, (int, float)):
                rec["aesthetic_score"] = max(1, min(10, int(round(float(fallback_src) / 10.0))))
    if lock is not None:
        with lock:
            result["judge"]["spend"] += spend_delta
            result["variants"].append(rec)
    else:
        result["judge"]["spend"] += spend_delta
        result["variants"].append(rec)
    if verbose:
        print(f"[{result['recipe']}] {variant.name}: {passed}/{total} "
              f"(quality {rec['quality_score']}{' [craft=base]' if rec.get('craft_imputed') else ''}, "
              f"judge {jrep.get('status')} via {getattr(provider, 'id', '?')}) — "
              f"{'; '.join(f['id'] for f in failures) or 'clean'}", flush=True)


def _record(variant, passed, total, failures, structural, rc, jrep=None) -> dict:
    detail_s = str(getattr(variant, "detail", "") or "")
    m_resc = re.search(r"(?:rescued_via|formatter):([^)\s]+)", detail_s)
    rescued_by = m_resc.group(1) if m_resc else None
    rec = {"name": variant.name, "origin": variant.origin, "changes": list(variant.changes),
           "status": variant.status, "score": passed, "total": total,
           "ab_wins": 0, "quality_score": 0.0,
           "failures": failures, "judge_status": (jrep or {}).get("status", "not judged"),
           "exports": [p.name for p in variant_exports(variant.recipe_dir / "out")]
           if (variant.recipe_dir / "out").exists() else [],
           "structural": structural, "detail": variant.detail}
    if rescued_by:
        rec["rescued_by"] = rescued_by
    return rec


def _grid_round(rdir: Path, workdir: Path, max_variants: int, tried: set[str],
                grid: bool = False,
                base_text_override: str | None = None,
                mesh_text_override: str | None = None,
                mesh_unlocked: bool = False,
                ref_img: Path | None = None):
    mpath = Path(rdir) / "manifest.yml"
    manifest = yaml.safe_load(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    is_neural_mesh = isinstance(manifest, dict) and bool(
        manifest.get("preserve_source_mesh") or manifest.get("neural_full_glb")
    )
    if is_neural_mesh and mesh_unlocked and ref_img is not None:
        cap = max_variants
        refined = sweep.build_neural_refinement_variants(
            rdir, workdir / "variants", ref_image=ref_img, max_variants=max(1, cap), skip=tried, origin="grid",
        )
        if refined:
            return refined
    single = sweep.build_variants(rdir, workdir / "variants", max_variants=max_variants,
                                  grid=False, skip=tried,
                                  base_text_override=base_text_override,
                                  mesh_text_override=mesh_text_override)
    if single:
        return single
    if grid:
        combo = sweep.build_variants(rdir, workdir / "variants", max_variants=max_variants,
                                     grid=True, skip=tried,
                                     base_text_override=base_text_override,
                                     mesh_text_override=mesh_text_override)
        if combo:
            return combo
    if is_neural_mesh and not sweep.load_axes(rdir):
        cap = min(max_variants, 2 if not grid else max_variants)
        return sweep.build_neural_polish_variants(
            rdir, workdir / "variants", max_variants=max(1, cap), skip=tried, origin="grid",
        )
    return []


def _script_for_variant(rdir: Path, workdir: Path, manifest: dict, name: str) -> str:
    script_name = manifest.get("script")
    if not script_name:
        return ""
    if name != "base":
        vpath = workdir / "variants" / name / str(script_name)
        if vpath.exists():
            return vpath.read_text(encoding="utf-8")
    spath = rdir / str(script_name)
    return spath.read_text(encoding="utf-8") if spath.exists() else ""


def _mesh_script_for_variant(rdir: Path, workdir: Path, manifest: dict, name: str) -> str | None:
    rel, _ = sweep.resolve_mesh_source(manifest, rdir)
    if not rel:
        return None
    if name != "base":
        vpath = workdir / "variants" / name / str(rel)
        if vpath.exists():
            return vpath.read_text(encoding="utf-8")
    mpath = rdir / str(rel)
    return mpath.read_text(encoding="utf-8") if mpath.exists() else None


def _defects_for(variants: list[dict], name: str) -> list[dict]:
    for v in variants:
        if v["name"] == name:
            kit_findings = [
                {**f, "source": f.get("source") or "kit_critic"}
                for f in ((v.get("structural") or {}).get("kit_critic_findings") or [])
                if isinstance(f, dict)
            ]
            suggestions = list(v.get("score_suggestions") or [])
            visual = list(v.get("visual_defects") or [])
            return _merge_defects(kit_findings, suggestions, visual)
    return []



def _propose_neural_polish_llm_variants(
    rdir: Path,
    workdir: Path,
    manifest: dict,
    *,
    failures: list[dict],
    max_new: int,
    skip: set[str],
    notes: list[str],
    providers_path: Path | None = None,
    round_no: int = 1,
    defects: list[dict] | None = None,
    verbose: bool = True,
    skill_lessons: str = "",
) -> list[sweep.Variant]:
    """Generate small-LLM-guided 3D reconstruction, UV/focal-part repair, and PBR look-dev variants for neural_full_glb recipes."""
    if not manifest.get("neural_full_glb"):
        return []
    models = prov.text_models("text", index=max(0, round_no - 1), providers_path=providers_path)
    ref_img = _resolve_reference_image(manifest, rdir)
    has_ref = ref_img is not None and ref_img.is_file()
    specs: list[dict] = []
    if models:
        m = models[0]
        fail_txt = "; ".join(f"{f.get('id')}: {f.get('note') or f.get('got')}" for f in (failures or [])[:6]) or "none"
        def_txt = "; ".join(
            f"[{d.get('severity', 'minor')}] {d.get('part')}: {d.get('issue')} (hint: {d.get('fix_hint', '')[:90]})"
            for d in (defects or [])[:6]
        ) or "none"
        note_txt = "; ".join(str(n)[:140] for n in (notes or [])[:4]) or "none"
        cur_rfx = manifest.get("render_fx") or {}
        cur_recon = manifest.get("reconstruction_params") or {}
        action_guide = (
            "You can choose `mode: 'reconstruct'` to re-sculpt the 3D geometry + UVs from the reference image "
            "(fixing floating islands, jagged sides/back, pinched silhouettes, blurry front features, or non-manifold topology) "
            "OR `mode: 'polish'` to adjust PBR maps & Three.js render_fx without changing geometry.\n"
            "Reconstruction knobs (`mode: 'reconstruct'`):\n"
            "- `keep_largest_component` (bool): set `true` whenever floating islands/detached blobs exist.\n"
            "- `taubin_passes` (0..5): use `1..3` to smooth voxel stair-steps, jagged back surfaces, and non-manifold corners.\n"
            "- `grid_res` (64..120): higher (`96..116`) preserves sharp facial/crest detail.\n"
            "- `depth_exponent` (0.28..0.72), `thickness_scale` (0.75..1.35), `back_dome_ratio` (0.55..1.10): raise `back_dome_ratio`/`thickness_scale` if side profile is flat/pinched or back volume is weak.\n"
            "- `relief_scale` (0.015..0.11): lower (`0.03..0.06`) if back/sides look noisy, raise (`0.06..0.09`) if front face lacks sculpted depth.\n"
            "- `back_delight_mix` (0.25..0.75): raise (`0.48..0.68`) to clean up muddy/ugly back textures.\n"
            "- `uv_front_sharpness` (0.60..0.98), `procedural_focal_parts` (`auto`|`eyes_only`|`head_and_horn`|`off`).\n"
            if has_ref else
            "Use `mode: 'polish'` to tune PBR normal/AO/roughness maps and render_fx.\n"
        )
        prompt = (
            f"You are the autonomous 3D asset improver for `{manifest.get('id')}` (brief: {manifest.get('brief') or manifest.get('id')}).\n"
            f"Current reconstruction_params: {json.dumps(cur_recon)}\n"
            f"Current render_fx: {json.dumps(cur_rfx)}\n"
            f"Judge failures: {fail_txt}\nVisual & topology defects: {def_txt}\nNotes: {note_txt}\n"
            + (f"Skill lessons: {skill_lessons[:300]}\n" if skill_lessons else "")
            + action_guide
            + f"Propose up to {max(1, min(2, int(max_new)))} diverse variants inside strict JSON:\n"
            '{"variants": [{"name": "llm_geom_...", "mode": "reconstruct"|"refine"|"polish", "changes": ["..."], '
            '"params": {"grid_res": 104, "taubin_passes": 2, "depth_exponent": 0.48, "relief_scale": 0.062, '
            '"thickness_scale": 1.12, "back_delight_mix": 0.52, "back_dome_ratio": 0.88, "keep_largest_component": true, '
            '"uv_front_sharpness": 0.92, "procedural_focal_parts": "auto"}, '
            '"polish": {"normal_strength": 3.0, "normal_scale": 1.0, "ao_floor": 0.36, "ao_strength": 0.90, '
            '"roughness_base": 0.80, "roughness_range": 0.16, "roughness_factor": 0.54, "metallic_factor": 0.04, '
            '"contrast_boost": 1.08, "luma_gain": 1.04}, '
            '"render_fx": {"rim_light": true, "contact_shadows": true, "subsurface_scattering": true, "bloom": true}}]}. '
            "Respond ONLY with strict JSON."
        )
        try:
            _log(verbose, f"[{manifest.get('id')}] proposing neural geometry/PBR variants via {m.model}...")
            raw = m.complete(
                [{"role": "user", "content": prompt}],
                max_tokens=1100,
                temperature=0.35,
                timeout=45,
                retries=0,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(raw) if isinstance(raw, str) else {}
            raw_list = parsed.get("variants") if isinstance(parsed, dict) else []
            if isinstance(raw_list, list):
                def _clamp(v: object, lo: float, hi: float, default: float) -> float:
                    try:
                        return max(lo, min(hi, float(v)))  # type: ignore[arg-type]
                    except Exception:
                        return default
                for idx, item in enumerate(raw_list[:max(1, int(max_new))]):
                    if not isinstance(item, dict):
                        continue
                    mode = str(item.get("mode") or ("reconstruct" if isinstance(item.get("params"), dict) and has_ref else "polish")).strip().lower()
                    if mode not in ("reconstruct", "refine", "polish"):
                        mode = "polish"
                    if mode in ("reconstruct", "refine") and not has_ref:
                        mode = "polish"
                    pol = item.get("polish") if isinstance(item.get("polish"), dict) else {}
                    prm = item.get("params") if isinstance(item.get("params"), dict) else {}
                    vname = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(item.get("name") or f"llm_{mode}_r{round_no}_{idx + 1}")).strip("_")
                    if not vname.startswith("llm_"):
                        vname = f"llm_{vname}"
                    rfx_in = item.get("render_fx") if isinstance(item.get("render_fx"), dict) else {}
                    rfx_clean = {str(k): bool(v) for k, v in rfx_in.items() if k in (
                        "cascaded_shadows", "albedo_maps", "roughness_maps", "ao_maps", "rim_light",
                        "bloom", "subsurface_scattering", "contact_shadows", "volumetric_fog",
                        "screen_space_reflection", "motion_blur",
                    )}
                    focal_raw = str(prm.get("procedural_focal_parts") or "auto").strip().lower()
                    if focal_raw not in ("auto", "eyes_only", "head_and_horn", "off"):
                        focal_raw = "auto"
                    uv_sharp = _clamp(prm.get("uv_front_sharpness"), 0.45, 0.98, 0.90)
                    recon_params = {
                        "grid_res": int(round(_clamp(prm.get("grid_res"), 64, 120, 100))),
                        "taubin_passes": int(round(_clamp(prm.get("taubin_passes"), 0, 5, 2))),
                        "depth_exponent": _clamp(prm.get("depth_exponent"), 0.28, 0.72, 0.48),
                        "relief_scale": _clamp(prm.get("relief_scale"), 0.015, 0.11, 0.062),
                        "thickness_scale": _clamp(prm.get("thickness_scale"), 0.75, 1.38, 1.08),
                        "back_delight_mix": _clamp(prm.get("back_delight_mix"), 0.20, 0.75, 0.50),
                        "back_dome_ratio": _clamp(prm.get("back_dome_ratio"), 0.50, 1.15, 0.85),
                        "keep_largest_component": bool(prm.get("keep_largest_component", True)),
                        "uv_front_sharpness": uv_sharp,
                        "procedural_focal_parts": focal_raw,
                    }
                    specs.append({
                        "name": vname,
                        "mode": mode,
                        "uv_front_sharpness": uv_sharp,
                        "procedural_focal_parts": focal_raw,
                        "params": recon_params,
                        "changes": [str(c)[:80] for c in (item.get("changes") or [f"llm_{mode}"])][:4],
                        "polish": {
                            "normal_strength": _clamp(pol.get("normal_strength"), 1.2, 4.5, 3.0),
                            "normal_scale": _clamp(pol.get("normal_scale"), 0.5, 1.4, 1.0),
                            "ao_floor": _clamp(pol.get("ao_floor"), 0.22, 0.70, 0.36),
                            "ao_strength": _clamp(pol.get("ao_strength"), 0.4, 1.0, 0.90),
                            "roughness_base": _clamp(pol.get("roughness_base"), 0.40, 0.95, 0.80),
                            "roughness_range": _clamp(pol.get("roughness_range"), 0.05, 0.30, 0.16),
                            "roughness_factor": _clamp(pol.get("roughness_factor"), 0.18, 0.95, 0.54),
                            "metallic_factor": _clamp(pol.get("metallic_factor"), 0.0, 0.35, 0.04),
                            "contrast_boost": _clamp(pol.get("contrast_boost"), 0.92, 1.22, 1.08),
                            "luma_gain": _clamp(pol.get("luma_gain"), 0.88, 1.18, 1.04),
                        },
                        "render_fx": rfx_clean,
                    })
        except Exception:  # noqa: BLE001
            specs = []
    if not specs:
        return []
    recon_specs = [sp for sp in specs if sp.get("mode") in ("reconstruct", "refine")]
    polish_specs = [sp for sp in specs if sp.get("mode") == "polish"]
    out: list[sweep.Variant] = []
    if recon_specs and has_ref:
        out.extend(
            sweep.build_neural_refinement_variants(
                rdir,
                workdir / "variants",
                ref_image=ref_img,
                max_variants=max_new,
                skip=skip,
                specs=recon_specs,
                origin="llm",
                allow_reconstruct=True,
            )
        )
    rem = max(0, int(max_new) - len(out))
    if polish_specs and rem > 0:
        out.extend(
            sweep.build_neural_polish_variants(
                rdir, workdir / "variants", max_variants=rem, skip=skip, specs=polish_specs, origin="llm",
            )
        )
    return out

def _llm_variants(rdir: Path, workdir: Path, manifest: dict, failures: list[dict],
                  max_new: int, skip: set[str], notes: list[str],
                  providers_path: Path | None = None,
                  round_no: int = 1,
                  base_text_override: str | None = None,
                  mesh_text_override: str | None = None,
                  defects: list[dict] | None = None,
                  verbose: bool = True, workers: int = 1,
                  skill_lessons: str = "",
                  part_directive: str = "",
                  locked_parts: list[str] | None = None) -> list[sweep.Variant]:
    if str(manifest.get("pipeline_mode") or "").strip().lower() == "direct_mesh" and (
        manifest.get("preserve_source_mesh") or manifest.get("neural_full_glb")
    ):
        return _propose_neural_polish_llm_variants(
            rdir, workdir, manifest, failures=failures, max_new=max_new,
            skip=skip, notes=notes, providers_path=providers_path,
            round_no=round_no, defects=defects, verbose=verbose,
            skill_lessons=skill_lessons,
        )
    models = prov.text_models("text", index=max(0, round_no - 1), providers_path=providers_path)
    if not models:
        return []
    _scr_rel = manifest.get("script")
    base_text = base_text_override or (
        rdir.joinpath(str(_scr_rel)).read_text(encoding="utf-8")
        if _scr_rel and rdir.joinpath(str(_scr_rel)).exists() else ""
    )
    mesh_rel, is_blueprint = sweep.resolve_mesh_source(manifest, rdir)
    mesh_text = mesh_text_override or (
        rdir.joinpath(str(mesh_rel)).read_text(encoding="utf-8")
        if mesh_rel and rdir.joinpath(str(mesh_rel)).exists() else None
    )
    out: list[sweep.Variant] = []
    n_tries = max(1, max_new)

    has_rig_or_socket_defect = any(
        isinstance(d, dict) and str(d.get("source") or "").lower() == "socket"
        for d in (defects or [])
    )
    coord_guidance_text = ""
    if is_blueprint and mesh_text and not has_rig_or_socket_defect:
        try:
            import yaml as _yaml
            import coordinate_audit as _coord_audit
            _cur_bp = _yaml.safe_load(mesh_text)
            if isinstance(_cur_bp, dict) and isinstance(_cur_bp.get("parts"), list):
                _ca = _coord_audit.audit_coordinates_with_architect(
                    _cur_bp,
                    name=str(manifest.get("id") or "asset"),
                    archetype=str(manifest.get("rig") or ""),
                    brief=str(manifest.get("brief") or manifest.get("description") or ""),
                    models=models,
                    visual_defects=defects,
                )
                coord_guidance_text = _coord_audit.format_architect_prompt_block(_ca, compact=False)
                _log(
                    verbose,
                    f"[{manifest.get('id')}] coordinate architect ({_ca.get('model')}): "
                    f"score={_ca.get('overall_coordinate_score')}/100"
                    + (f" ({_ca.get('perceived_shape_from_coords')[:110]})" if _ca.get("perceived_shape_from_coords") else ""),
                )
        except Exception:  # noqa: BLE001
            coord_guidance_text = ""

    if not mesh_text or manifest.get("preserve_source_mesh") or manifest.get("neural_full_glb"):
        return []

    def _propose_one(i: int) -> tuple[int, str, str, str | None, str]:
        edit_mesh = True
        kind = "blueprint" if is_blueprint else "mesh.py"
        remote_ms = [m for m in models if getattr(m, "provider", None) and prov.judge_vision.is_remote_endpoint(m.provider.base_url)]
        local_ms = [m for m in models if getattr(m, "provider", None) and not prov.judge_vision.is_remote_endpoint(m.provider.base_url)]
        if local_ms and (not remote_ms or models[0] in local_ms):
            # Already in local-only mode or cloud-timeout circuit breaker promoted local first
            slot_models = local_ms[:1] + remote_ms[:1]
        elif remote_ms and local_ms:
            # Try up to 2 primary cloud models -> smoke-tested fastest free cloud model -> local CPU Qwen3-VL-8B (short & detailed)
            r_start = i % len(remote_ms)
            r_pair = [remote_ms[(r_start + off) % len(remote_ms)] for off in range(min(len(remote_ms), 2))]
            quick_m = prov.smoke_test_quick_model(models, exclude_models={m.model for m in r_pair})
            slot_models = r_pair + ([quick_m] if quick_m is not None else []) + [local_ms[0]]
        else:
            slot_models = [models[(i + off) % len(models)] for off in range(min(len(models), 3))]
        last_mid = slot_models[0].model
        last_why = "no models available"
        for model in slot_models:
            last_mid = model.model
            _log(verbose, f"[{manifest.get('id')}] proposing LLM {kind} rewrite {i + 1}/{n_tries} via {model.model}...")
            if edit_mesh and mesh_text is not None:
                if is_blueprint:
                    script, why = rw.propose_blueprint(
                        mesh_text, base_text, manifest, failures, model,
                        defects=defects, notes=notes, skill_lessons=skill_lessons,
                        part_directive=part_directive,
                        coordinate_guidance=coord_guidance_text,
                        rescue_models=models,
                    )
                else:
                    script, why = rw.propose_mesh(
                        mesh_text, base_text, manifest, failures, model,
                        defects=defects, notes=notes, skill_lessons=skill_lessons,
                        part_directive=part_directive, rescue_models=models,
                    )
                if script is not None:
                    return i, model.model, "mesh", script, why

            last_why = why
            low_why = str(why).lower()
            retriable_decline = any(k in low_why for k in (
                "model unreachable",
                "invalid yaml/json",
                "reply too short",
                "must be an object",
                "empty content",
                "still reasoning",
                "exceed_context",
            ))
            if not retriable_decline:
                break
            _log(verbose, f"[{manifest.get('id')}] {model.model} failed ({why}); rotating to next fallback model...")
        return i, last_mid, "mesh", None, last_why

    text_is_local = not judge_vision.is_remote_endpoint(models[0].provider.base_url) if (
        getattr(models[0], "provider", None)) else True
    pool_size = min(resolve_workers(workers, text_is_local), n_tries)
    if pool_size <= 1:
        proposals = [_propose_one(i) for i in range(n_tries)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_size) as pool:
            proposals = list(pool.map(_propose_one, range(n_tries)))

    for i, model_id, kind, script, why in proposals:
        if script is None:
            print(f"[{manifest.get('id')}] rewrite declined by {model_id}: {why}", flush=True)
            continue
        name = f"llm_r{round_no}_{_short(model_id)}_{i}"
        if name in skip:
            continue
        if kind == "mesh":
            changes = [f"mesh rewrite by {model_id}"]
            if locked_parts and mesh_text:
                enforce_kind = "blueprint" if is_blueprint else "python"
                script, restored = part_climb.enforce_locked_parts(
                    mesh_text, script, locked_parts, kind=enforce_kind,
                )
                if restored:
                    changes.append(f"preserved locked parts: {', '.join(restored)}")
            out += sweep.build_variants(
                rdir, workdir / "variants", max_variants=1, include_axes=False,
                base_text_override=base_text,
                mesh_rewrites=[(name, script, changes)], skip=set())

    return out


def _repair_llm(rdir: Path, workdir: Path, manifest: dict, failures: list[dict],
                rejected: sweep.Variant, skip: set[str],
                notes: list[str], providers_path: Path | None = None,
                defects: list[dict] | None = None,
                skill_lessons: str = "",
                part_directive: str = "",
                locked_parts: list[str] | None = None,
                base_pack_text: str | None = None,
                base_mesh_text: str | None = None) -> sweep.Variant | None:
    """Re-prompt the model with the engine's error about the script it just wrote."""
    models = prov.text_models("text", providers_path=providers_path)
    if not models:
        return None
    name = f"{rejected.name}_fix"
    if name in skip:
        return None
    mesh_rel, is_blueprint = sweep.resolve_mesh_source(manifest, rdir)
    if not (rejected.mesh_script or mesh_rel):
        return None
    offending_mesh = sweep.read_variant_mesh_script(rejected, manifest)
    pack_text = sweep.read_variant_script(rejected, manifest)
    proposer = rw.propose_blueprint if is_blueprint else rw.propose_mesh
    for i in range(len(models)):
        model = models[i % len(models)]
        code, why = proposer(
            offending_mesh, pack_text, manifest, failures, model,
            defects=defects, notes=notes, repair_error=rejected.detail,
            skill_lessons=skill_lessons, part_directive=part_directive,
            rescue_models=models,
        )
        if code is None:
            continue
        changes = [f"mesh repair of {rejected.name} by {model.model}"]
        if locked_parts and base_mesh_text:
            enforce_kind = "blueprint" if is_blueprint else "python"
            code, restored = part_climb.enforce_locked_parts(
                base_mesh_text, code, locked_parts, kind=enforce_kind,
            )
            if restored:
                changes.append(f"preserved locked parts: {', '.join(restored)}")
        written = sweep.build_variants(
            rdir, workdir / "variants", max_variants=1, include_axes=False,
            base_text_override=pack_text,
            mesh_rewrites=[(name, code, changes)],
            skip=set())
        if written:
            return written[0]
    return None


def _short(model: str) -> str:
    return model.split("/")[-1][:24].replace("/", "_")


def _failures_for(variants: list[dict], name: str) -> list[dict]:
    for v in variants:
        if v["name"] == name:
            return v.get("failures") or []
    return []


def _decider_view(v: dict) -> dict:
    structural = v.get("structural") or {}
    merged_defects = _merge_defects(
        [
            {**f, "source": f.get("source") or "kit_critic"}
            for f in (structural.get("kit_critic_findings") or [])
            if isinstance(f, dict)
        ],
        list(v.get("score_suggestions") or []),
        list(v.get("visual_defects") or []),
    )
    return {
        "name": v["name"],
        "score": v.get("score"),
        "total": v.get("total"),
        "quality_score": v.get("quality_score"),
        "kit_critic_score": structural.get("kit_critic_score"),
        "ab_wins": v.get("ab_wins", 0),
        "changes": list(v.get("changes") or []),
        "status": v.get("status"),
        "detail": v.get("detail", ""),
        "failures": v.get("failures") or [],
        "second_opinion": v.get("second_opinion") or [],
        "visual_defects": merged_defects,
        "aesthetic_score": v.get("aesthetic_score"),
        "silhouette_match": v.get("silhouette_match"),
        "perceived_subject": v.get("perceived_subject") or "",
        "vision_guidance": list(v.get("vision_guidance") or []),
    }


# ----------------------------------------------------------------------- publish


def publish(result: dict, dest: Path, workdir: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (dest / "report.md").write_text(render_markdown(result), encoding="utf-8")
    sc_dir = dest / "scorecard_renders"
    for vrec in result.get("variants") or []:
        vname = str(vrec.get("name") or "")
        if not vname or str(vrec.get("status") or "") != "judged":
            continue
        vdir = workdir / "variants" / vname
        if not vdir.is_dir() and vname == "base":
            vdir = workdir / "base"
        v_imgs = renders_of(vdir / "out") or renders_of(vdir)
        hero = next(
            (img for img in v_imgs if img.name == "three_quarter.png"),
            next((img for img in v_imgs if "contact" not in img.name and not img.name.startswith("opposite_")), v_imgs[0] if v_imgs else None),
        )
        if hero is not None and Path(hero).is_file():
            sc_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hero, sc_dir / f"{vname}.png")
    winner = result.get("winner") or "base"
    src = workdir / "variants" / winner
    if src.exists():
        best = dest / "best"
        best.mkdir(parents=True, exist_ok=True)
        for p in sorted(src.iterdir()):
            if p.is_file() and p.name != "verdict.json":
                shutil.copy2(p, best / p.name)
            elif p.is_dir() and p.name not in ("out", "renders", "__pycache__", ".pytest_cache"):
                shutil.copytree(
                    p, best / p.name, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                )
        src_out = src / "out"
        if src_out.is_dir():
            for p in sorted(src_out.iterdir()):
                if p.is_file() and p.name != "verdict.json":
                    shutil.copy2(p, best / p.name)
            if (src_out / "renders").is_dir():
                shutil.copytree(src_out / "renders", best / "renders", dirs_exist_ok=True)
        elif (src / "renders").is_dir():
            shutil.copytree(src / "renders", best / "renders", dirs_exist_ok=True)
        (best / "variant.name").write_text(winner + "\n", encoding="utf-8")
        if result.get("part_ledger"):
            part_climb.save_ledger(
                best / part_climb.LEDGER_FILENAME,
                result["part_ledger"],
                lock_threshold=float(result.get("part_lock_threshold") or part_climb.DEFAULT_LOCK_THRESHOLD),
            )
    ckpt = result.get("checkpoint")
    if ckpt:
        # A complete, resumable recipe tree (sources + manifest + part ledger, no build output).
        csrc = workdir / "variants" / str(ckpt.get("variant"))
        if csrc.is_dir():
            cdst = dest / "checkpoint"
            if cdst.exists():
                shutil.rmtree(cdst)
            shutil.copytree(csrc, cdst, ignore=shutil.ignore_patterns(
                "out", "__pycache__", "*.pyc", ".pytest_cache", "verdict.json"))
            crec = next((v for v in (result.get("variants") or []) if v.get("name") == ckpt.get("variant")), {})
            if crec.get("part_ledger"):
                part_climb.save_ledger(
                    cdst / part_climb.LEDGER_FILENAME,
                    crec["part_ledger"],
                    lock_threshold=float(result.get("part_lock_threshold") or part_climb.DEFAULT_LOCK_THRESHOLD),
                )
            (dest / "checkpoint.json").write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
    return dest


def render_markdown(result: dict) -> str:
    lines = [f"# Improve loop — {result['recipe']}", ""]
    j = result.get("judge", {})
    prov_line = (f"judge: `{j['provider']['id']}` ({j['provider']['model']}) "
                 f"— {j.get('spend')} judge questions"
                 if j.get("provider") else "judge: no provider answered the canary (advisory-only)")
    if j.get("secondary_provider"):
        prov_line += f" | 2nd VLM: `{j['secondary_provider']['id']}` ({j['secondary_provider']['model']})"
    lines += [prov_line, ""]
    variants = sorted(
        result["variants"],
        key=lambda v: (
            v.get("score") is None,
            -(v.get("score") or 0),
            -int(v.get("ab_wins") or 0),
            -float(v.get("quality_score") or 0.0),
            len(v.get("failures") or []),
        ),
    )
    lines += ["| variant | origin | score | quality | judge | notes |", "|---|---|---|---|---|---|"]
    for v in variants:
        score = f"{v['score']}/{v['total']}" if v.get("score") is not None else "—"
        qual = f"{v['quality_score']:.1f}" if v.get("quality_score") else "—"
        if v.get("status") == "rejected":
            note = (v.get("detail") or "rejected")[:120]
        else:
            fails = ", ".join(f.get("id", "?") for f in v.get("failures") or []) or "clean"
            verdicts = v.get("ab_verdicts") or []
            if v.get("ab_wins"):
                ab = f" (+A/B {sum(1 for vt in verdicts if vt.get('prefers_candidate'))}/{max(1, len(verdicts))})"
            elif verdicts:
                ab = f" (A/B hold {sum(1 for vt in verdicts if vt.get('prefers_candidate'))}/{len(verdicts)})"
            else:
                ab = ""
            note = f"{fails}{ab}"
        lines.append(f"| {v['name']} | {v['origin']} | {score} | {qual} | "
                     f"{v.get('judge_status', '—')} | {note} |")
    lines.append("")
    if result.get("promoted"):
        lines += [f"**Promote: `{result['winner']}`** — "
                  f"beat the shipped pack on score/A-B ranking.", ""]
    else:
        lines += ["**No change.** Nothing scored better than the shipped pack. "
                  f"{result.get('note', '')}", ""]
    dec = result.get("decider")
    if dec:
        lines += [f"> decider: {dec.get('rationale', '')}", ""]
    if result.get("explanation"):
        lines += [f"> summary: {result['explanation']}", ""]
    base_v = next((v for v in result.get("variants", []) if v.get("name") == "base"), None)
    if base_v and (base_v.get("visual_defects") or base_v.get("aesthetic_score") is not None):
        aes = base_v.get("aesthetic_score")
        defs = "; ".join(f"[{d.get('severity')}] {d.get('part')}: {d.get('issue')}"
                         for d in (base_v.get("visual_defects") or [])[:4]) or "clean"
        lines += [f"> visual scan (aesthetic={aes}/10): {defs}", ""]
    if result.get("suspect_questions"):
        lines += [f"> **Check these questions:** `{'`, `'.join(result['suspect_questions'])}`. The base and every "
                  "judged variant failed them, so the question or the judge may be wrong.", ""]
    ledger = result.get("part_ledger") or {}
    if ledger:
        l_names = part_climb.locked_part_names(ledger)
        f_parts = part_climb.select_focus_parts(
            ledger, lock_threshold=float(result.get("part_lock_threshold") or part_climb.DEFAULT_LOCK_THRESHOLD),
        )
        l_str = ", ".join(f"{n} ({ledger[n]['score']:.0f})" if ledger[n].get('score') is not None else n for n in l_names) or "none"
        f_str = ", ".join(f"{p['name']} ({p['score']:.0f})" if p.get('score') is not None else p['name'] for p in f_parts) or "all locked"
        lines += [f"> part hill-climb: locked=[{l_str}] | focus=[{f_str}]", ""]
    lines += ["Rejected variants carry their engine error in the table above and in "
              "`report.json`; every artifact was produced on a GitHub runner.", ""]
    lines += perf_log.summary_lines(result.get("perf") or {})
    return "\n".join(lines)


def run_castle(workdir: Path, *, providers_path: Path | None = None,
               lessons: str = "", judge_timeout: int = 180,
               verbose: bool = True, target: str = "castle",
               custom_brief: str = "") -> dict:
    """The skill graduation benchmark: author a target asset (castle or generic preset/brief),
    gate it (with repair retry), measure it, and judge it."""
    import castle

    spec = castle.resolve_benchmark(target, custom_brief)
    kind = spec["kind"]
    godot_interior = bool(spec.get("godot_interior", True))

    models = prov.text_models("text", providers_path=providers_path)
    if not models:
        return {"status": "no_model", "target": kind, "score": 0, "lessons": []}

    script = None
    why = "no model produced a script"
    author_model = models[0]
    for m in models:
        script, why = castle.author(m, lessons=lessons, target=target, custom_brief=custom_brief, rescue_models=models)
        if script is not None:
            author_model = m
            break
    if script is None:
        return {"status": "no_script", "target": kind, "why": why, "score": 0, "lessons": []}

    attempt_dir = workdir / kind
    castle.make_recipe(attempt_dir, script, f"{kind}/v1", target=target, custom_brief=custom_brief)
    out = attempt_dir / "out"
    rc, verdict, _ = run_gate(attempt_dir, out, out / "verdict.json")

    if rc not in (0, 3):
        current_script = script
        repair_models = [author_model] + [m for m in models if m is not author_model][:2]
        for attempt_idx, rmodel in enumerate(repair_models, 1):
            err = "; ".join(map(str, verdict.get("problems") or [f"gate exit {rc}"]))

            print(f"[{kind}] gate rejected attempt {attempt_idx - 1} ({err.splitlines()[0][:140]}); "
                  f"repairing via {rmodel.model}...", flush=True)
            repaired, why_r = castle.author(
                rmodel, lessons=lessons, repair_error=err,
                previous_script=current_script,
                target=target, custom_brief=custom_brief,
                rescue_models=models,
            )
            if repaired is None:
                print(f"[{kind}] repair {attempt_idx} declined by {rmodel.model}: {why_r}", flush=True)
                continue
            current_script = repaired
            castle.make_recipe(attempt_dir, repaired, f"{kind}/v1",
                               target=target, custom_brief=custom_brief)
            rc, verdict, _ = run_gate(attempt_dir, out, out / "verdict.json")
            if rc in (0, 3):
                print(f"[{kind}] repair {attempt_idx} via {rmodel.model} passed the gate!", flush=True)
                break

    result: dict = {"status": "judged", "target": kind, "script": True, "gate": verdict,
                    "score": 0, "parts": [], "judge": {}, "godot": {}}
    if rc not in (0, 3):
        result["status"] = "rejected"
        result["score"] = 0
        result["parts"] = []
        if verbose:
            print(f"[{kind}] REJECTED by the gate: {verdict.get('problems')}")
        return _finish_castle(result, verdict, {}, {}, godot_interior=godot_interior)

    glb = next((p for p in out.glob("*.glb") if ".godot.glb" not in p.name
                and ".unity.glb" not in p.name and ".ue.glb" not in p.name), None)
    if godot_interior:
        imgs = (castle.views(glb, out / "webviews") if glb else None) or renders_of(out)
    else:
        imgs = renders_of(out)
    manifest = yaml.safe_load((attempt_dir / "manifest.yml").read_text(encoding="utf-8"))
    provider, probes = (prov.choose_judge(manifest, imgs[0], timeout=judge_timeout,
                                          providers_path=providers_path)
                        if imgs else (None, []))
    jrep = (prov.judge_with(provider, manifest, imgs, timeout=judge_timeout)
            if provider is not None and imgs else
            {"status": "not judged", "checks": [], "reason": "no render or no provider"})
    godot_measure = (castle.measure_godot(glb, workdir / "godot-project")
                     if (glb and godot_interior) else {})
    result["judge"] = jrep
    result["godot"] = godot_measure
    result["views"] = [p.name for p in imgs]
    result["provider"] = {"id": provider.id} if provider else None
    result["probes"] = probes
    return _finish_castle(result, verdict, godot_measure, jrep, godot_interior=godot_interior)


def manifest_glb(out: Path) -> dict:
    """The manifest the gate just used, so the judge asks the castle's questions."""
    import yaml

    manifest = (out.parent / "manifest.yml")
    if manifest.exists():
        return yaml.safe_load(manifest.read_text(encoding="utf-8"))
    return {"judge_questions": [], "judge_canary": None}


def _finish_castle(result: dict, verdict: dict, godot: dict, judge: dict,
                   *, godot_interior: bool = True) -> dict:
    import castle

    parts = (verdict.get("glb") or {}).get("meshes") or 0
    gate_view = {"status": verdict.get("status"), "problems": verdict.get("problems"),
                 "parts": parts, "meshes": parts}
    score, breakdown = castle.score(gate_view, godot, judge, godot_interior=godot_interior)
    result["score"] = score
    result["breakdown"] = breakdown
    result["parts"] = _castle_parts(godot, parts)
    result["lessons"] = castle.lesson(result["gate"], judge, godot, score, godot_interior=godot_interior)
    return result


def _castle_parts(godot: dict, meshes: int) -> list[str]:
    facts = []
    if meshes:
        facts.append(f"{meshes} separate meshes")
    if godot.get("extent_m"):
        facts.append("extent " + "x".join(f"{v:.1f}" for v in godot["extent_m"]) + " m")
    if godot.get("interior_m3"):
        facts.append(f"{godot['interior_m3']:.0f} m3 interior")
    if godot.get("headroom_m"):
        facts.append(f"{godot['headroom_m']:.1f} m headroom")
    return facts


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run the self-improving loop for a recipe.")
    ap.add_argument("--recipe", action="append", default=[],
                    help="recipe id, e.g. biped/v2, or 'auto' to discover all recipes (repeatable)")
    ap.add_argument("--list-recipes", action="store_true",
                    help="print auto-discovered recipe IDs as a JSON array and exit")
    ap.add_argument("--scaffold-info", action="store_true",
                    help="print JSON scaffold metadata if --recipe requests a brand-new asset not yet in recipes/")
    ap.add_argument("--gate", action="store_true",
                    help="discover active latest-per-kind recipes for CI gate/engine oracle lanes")
    ap.add_argument("--all-versions", action="store_true",
                    help="include superseded older recipe versions instead of latest per asset kind")
    ap.add_argument("--workdir", default="improve-run",
                    help="scratch dir for variant recipes (inside it, everything is kept)")
    ap.add_argument("--publish", default="improve-out",
                    help="where the ranked reports and best exports go")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-variants", type=int, default=6)
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel variant workers per round (default: 0 = auto: 1 with a local model, 3 with a hosted one)")
    ap.add_argument("--max-rpm", type=float, default=34.0,
                    help="max remote NVIDIA NIM HTTP requests per 60s (default: 36)")
    ap.add_argument("--judge-timeout", type=int, default=180)
    ap.add_argument("--providers", help="providers.yml override (job-scoped rung lists)")
    ap.add_argument("--lessons", help="lessons text to seed rewrites and the skill benchmark")
    ap.add_argument("--skill-state", help="skills/state.yml path to inject accumulated lessons into rewrites")
    ap.add_argument("--castle", action="store_true",
                    help="also run the graduation skill benchmark (defaults to castle target)")
    ap.add_argument("--benchmark-target", default="castle",
                    help="graduation benchmark target preset or custom asset kind (default: castle)")
    ap.add_argument("--benchmark-brief", default="",
                    help="optional custom natural-language brief for the graduation benchmark")
    ap.add_argument("--castle-out", help="write the graduation benchmark report JSON here")
    ap.add_argument("--split-cloud-local", action="store_true",
                    help="Delegate Cloud reasoning plans to local execution worker (llama.cpp / NeuralSplice :18092)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if args.split_cloud_local:
        os.environ["AGENTRIG_SPLIT_CLOUD_LOCAL"] = "1"

    import signal
    def _on_sigterm(_signum, _frame):
        raise KeyboardInterrupt("received SIGTERM")
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):
        pass
    _configure_live_io()
    judge_vision.configure_rate_limit(args.max_rpm)
    workdir = Path(args.workdir).resolve()
    publish_dir = Path(args.publish).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    providers_path = Path(args.providers) if args.providers else None

    if args.skill_state:
        os.environ["AGENTRIG_SKILL_STATE"] = str(Path(args.skill_state).resolve())
    lessons_text = Path(args.lessons).read_text(encoding="utf-8") if args.lessons and Path(args.lessons).exists() else ""

    selected = list(args.recipe)
    disc_kw = {"latest_only": not args.all_versions, "gate_mode": args.gate}
    if (not selected and not args.castle) or selected == ["auto"]:
        selected = discover_recipes(**disc_kw)
    else:
        expanded: list[str] = []
        for item in selected:
            if item == "auto":
                expanded += discover_recipes(**disc_kw)
            else:
                expanded.append(resolve_recipe_selector(item, **disc_kw))
        selected = list(dict.fromkeys(expanded))
    if args.scaffold_info:
        print(json.dumps(detect_scaffold_request(list(args.recipe), **disc_kw)))
        return 0
    if args.list_recipes:
        print(json.dumps(selected))
        return 0

    has_error = False
    has_blind = False
    any_promoted = False
    for rid in selected:
        perf_log.RECORDER.reset()
        try:
            result = improve_recipe(rid, workdir / rid.replace("/", "_"),
                                    rounds=args.rounds, max_variants=args.max_variants,
                                    verbose=not args.quiet, judge_timeout=args.judge_timeout,
                                    providers_path=providers_path, workers=args.workers,
                                    skill_lessons=lessons_text)
        except Exception as e:  # noqa: BLE001 — one recipe's failure must not sink the run
            result = {"recipe": rid, "error": f"{type(e).__name__}: {e}",
                      "variants": [], "winner": None, "promoted": False,
                      "judge": {"provider": None, "probes": [], "spend": 0}}
            print(f"[{rid}] FAILED: {result['error']}")
        result["perf"] = perf_log.RECORDER.summary()
        publish(result, publish_dir / rid.replace("/", "_"), workdir / rid.replace("/", "_"))
        if not args.quiet:
            print(f"[{rid}] published (winner={result.get('winner')}, "
                  f"promoted={result.get('promoted')})")
        if result.get("error"):
            has_error = True
        elif result.get("judge", {}).get("provider") is None:
            has_blind = True
        elif result.get("promoted"):
            any_promoted = True

    # Strict exit-code precedence: hard error (1) > blind judge (2) > promoted (0) > no change (4).
    if has_error:
        overall = 1
    elif has_blind:
        overall = 2
    elif selected and not any_promoted:
        overall = 4
    else:
        overall = 0

    if args.castle:
        lessons = (Path(args.lessons).read_text(encoding="utf-8")
                   if args.lessons and Path(args.lessons).exists() else "")
        btarget = (args.benchmark_target or "castle").strip() or "castle"
        bbrief = (args.benchmark_brief or "").strip()
        cdir = publish_dir / (btarget if btarget == "castle" else f"benchmark_{btarget}")
        cdir.mkdir(parents=True, exist_ok=True)
        castle_result = run_castle(workdir, providers_path=providers_path, lessons=lessons,
                                   judge_timeout=args.judge_timeout, verbose=not args.quiet,
                                   target=btarget, custom_brief=bbrief)
        (cdir / "report.json").write_text(json.dumps(castle_result, indent=2), encoding="utf-8")
        if args.castle_out:
            Path(args.castle_out).write_text(json.dumps(castle_result, indent=2),
                                             encoding="utf-8")
        if not args.quiet:
            print(f"[{castle_result.get('target', btarget)}] score {castle_result.get('score')}/100 — "
                  f"{'; '.join(castle_result.get('parts') or [])}")
    return overall


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))