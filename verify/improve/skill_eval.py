#!/usr/bin/env python3
"""Open Agent Skills evaluator, real behavioral rollout runner, blind A/B grader, Pareto frontier, and /hillclimb CLI.

Implements AgentRig's two-tier skill evaluation & safe self-evolution workflow:
  1. Tier 1 (Static Contract Checks): Validates required instructions, file presence, forbidden
     cloud-key leakage, and strict token budgets (`max_tokens`) so SKILL.md never bloats.
  2. Tier 2 (Real Behavioral Rollouts + Executable Verifiers): Runs held-out executable tasks
     inside isolated temporary workspaces (`glb_precheck`, `autorig_morphology`,
     `local_compute_probe`, `image_metrics_selfcheck`, `blueprint_symmetry_rollout`, or custom
     LLM `case_runner` rollouts) to verify real end-to-end artifacts rather than keywords alone.
  3. Blind A/B Grading (`blind_ab_grade`): Strips baseline/candidate labels, deterministically
     randomizes into `Option A` / `Option B`, scores objective artifact outcomes + optional LLM
     rubric judge, and maps the winner back without confirmation bias.
  4. GEPA-Style Pareto Frontier & Auto-Retraction: Maintains non-dominated `(pass_rate,
     mean_score, -tokens)` points and automatically rolls back regressive SKILL.md edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
for _p in (str(HERE), str(VERIFY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimate (~4 chars/token) for budget & Pareto tracking."""
    s = str(text or "")
    return max(1, (len(s) + 3) // 4) if s.strip() else 0


def skill_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def load_evals(evals_path: Path) -> dict[str, Any]:
    data = json.loads(Path(evals_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("evals"), list):
        raise ValueError(f"invalid Open Agent Skills evals.json: {evals_path}")
    return data


def _write_tiny_png(path: Path, rgb: tuple[int, int, int] = (232, 106, 51), size: int = 16) -> Path:
    row = bytes([0] + list(rgb) * size)
    raw = row * size

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    path.write_bytes(png)
    return path


# Verifiers that never read the skill text: they test repo code, so they return the same
# result for ANY skill document and say nothing about the skill itself.
SKILL_INDEPENDENT_VERIFIERS = frozenset({
    "glb_precheck", "autorig_morphology", "image_metrics_selfcheck", "crispness_and_connectivity_audit",
})
# A candidate must keep this share of the baseline's vocabulary to be promoted on static evals.
# Substring checks cannot tell a real skill from a list of the eval's own keywords, so a large
# loss of content is treated as a regression until behavioural evidence (case_runner) exists.
MIN_CONTENT_RETENTION = 0.80


def _vocabulary(text: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z0-9_]{3,}", str(text or "").lower()))


def content_retention(baseline_text: str, candidate_text: str) -> float:
    """Share of the baseline's distinct words (4+ characters) that the candidate still contains."""
    base = _vocabulary(baseline_text)
    if not base:
        return 1.0
    return round(len(base & _vocabulary(candidate_text)) / float(len(base)), 4)


def keyword_stub(evals_path: Path) -> str:
    """The smallest document that satisfies every text expectation: just the eval's own terms.
    Used as a must-fail canary for the gate (it must never be promoted over a real skill)."""
    spec = load_evals(evals_path)
    terms: list[str] = []
    for case in spec["evals"]:
        for exp in case.get("expectations") or []:
            if isinstance(exp, dict) and str(exp.get("type") or "") in ("doc_contains_any", "doc_contains_all"):
                terms += [str(t) for t in (exp.get("terms") or []) if str(t).strip()]
    return "# stub\n" + "\n".join(dict.fromkeys(terms)) + "\n[0.0, -90.0, 0.0] [-90.0, 0.0, 0.0]\n"


def _run_executable_verifier(
    verifier_name: str,
    skill_text: str,
    repo_root: Path,
    workspace: Path,
) -> tuple[bool, str, dict[str, Any]]:
    """Execute a real behavioral/artifact check inside an isolated workspace."""
    v = str(verifier_name or "").strip().lower()
    if v == "glb_precheck":
        import scene_precheck  # noqa: E402
        biped_glbs = sorted(
            (repo_root / "docs" / "assets" / "models").glob("biped_v*.glb"),
            key=lambda p: int(p.stem.split("_v")[1]) if "_v" in p.stem and p.stem.split("_v")[1].isdigit() else 0,
        )
        glb = biped_glbs[-1] if biped_glbs else (repo_root / "docs" / "assets" / "models" / "biped_v12.glb")
        if not glb.is_file():
            glbs = sorted((repo_root / "docs" / "assets" / "models").glob("*.glb"))
            if not glbs:
                return False, "no shipped GLB found for behavioral precheck", {}
            glb = glbs[0]
        res = scene_precheck.programmatic_precheck(glb)
        ok = res.get("status") == "PASS" and int((res.get("stats") or {}).get("triangles") or 0) > 500
        return ok, f"glb={glb.name} status={res.get('status')} tris={(res.get('stats') or {}).get('triangles')}", res

    if v == "autorig_morphology":
        import blender_asset_pipeline as bap  # noqa: E402
        # Verify morphology classification + medial-axis A-pose arm tracking + UniRig probe
        a_pose_verts = [
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.8), (0.12, 0.0, 0.9), (-0.12, 0.0, 0.9),
            (0.45, 0.0, 1.22), (-0.45, 0.0, 1.22), (0.62, 0.0, 1.15), (-0.62, 0.0, 1.15),
        ]
        wing_verts = [
            (0.0, 0.0, 0.0), (0.0, 0.0, 1.5), (0.15, 0.0, 0.25), (-0.15, 0.0, 0.25),
            (1.4, 0.0, 1.15), (-1.4, 0.0, 1.15),
        ]
        prop_verts = [(0.0, 0.0, 0.0), (0.05, 0.05, 0.6), (-0.05, -0.05, 1.2)]
        h_fit = bap.fit_skeleton_to_mesh_vertices("auto", a_pose_verts)
        w_fit = bap.fit_skeleton_to_mesh_vertices("auto", wing_verts)
        p_fit = bap.fit_skeleton_to_mesh_vertices("auto", prop_verts)
        unirig = bap.detect_unirig()
        ok = (
            h_fit["archetype"] == "humanoid"
            and h_fit["pose_detected"] == "a_pose"
            and len(h_fit["joints"]) >= 15
            and w_fit["archetype"] == "winged_biped"
            and p_fit["archetype"] == "mechanical_prop"
            and "method" in unirig
        )
        return ok, f"humanoid={h_fit['pose_detected']} winged={w_fit['archetype']} prop={p_fit['archetype']}", {
            "humanoid": h_fit["pose_detected"], "winged": w_fit["archetype"], "prop": p_fit["archetype"],
        }

    if v == "local_compute_probe":
        import local_gen3d  # noqa: E402
        prof = local_gen3d.detect_local_compute().to_dict()
        ok = bool(prof.get("device") in ("cuda", "mps", "cpu")) and "MESHY_API_KEY" not in skill_text
        return ok, f"device={prof.get('device')} generators={len(prof.get('available_generators') or [])}", prof

    if v == "image_metrics_selfcheck":
        import image_metrics  # noqa: E402
        img_a = _write_tiny_png(workspace / "a.png", (232, 106, 51))
        img_b = _write_tiny_png(workspace / "b.png", (42, 157, 143))
        same = image_metrics.check_pixel_regression(img_a, img_a)
        diff = image_metrics.check_pixel_regression(img_a, img_b)
        ok = same["status"] == "PASS" and same["metrics"]["ssim"] >= 0.999 and diff["metrics"]["delta_e"] > 10.0
        return ok, f"same_ssim={same['metrics']['ssim']} diff_delta_e={diff['metrics']['delta_e']}", {
            "same": same["metrics"], "diff": diff["metrics"],
        }

    if v == "euler_and_skill_progressive":
        # Verify progressive disclosure references exist & core Euler laws remain in SKILL.md
        refs_dir = repo_root / "docs" / "agentrig" / "references"
        refs = list(refs_dir.glob("*.md")) if refs_dir.is_dir() else []
        has_euler = "[0.0, -90.0, 0.0]" in skill_text and "[-90.0, 0.0, 0.0]" in skill_text
        toks = estimate_tokens(skill_text)
        ok = has_euler and len(refs) >= 3 and toks <= 4500
        return ok, f"euler={has_euler} refs={len(refs)} tokens={toks}", {"refs": len(refs), "tokens": toks}

    if v == "crispness_and_connectivity_audit":
        import yaml  # noqa: E402
        import blueprint_scaffold as bs  # noqa: E402
        import surgical_repair as sr  # noqa: E402

        # 1. Verify every shipped blueprint & its 512px texture manifest. The recipes are found on
        #    disk: a fixed list of recipe ids silently checked nothing once those were pruned.
        shipped_issues: list[str] = []
        shipped_warnings: list[str] = []
        shipped_checked = 0
        recipes_dir = repo_root / "recipes"
        shipped_ids = sorted(
            f"{bp.parent.parent.name}/{bp.parent.name}" for bp in recipes_dir.glob("*/*/blueprint.yml")
        ) if recipes_dir.is_dir() else []
        if recipes_dir.is_dir() and any(recipes_dir.glob("*/*/manifest.yml")) and not shipped_ids:
            shipped_issues.append("no shipped blueprint found to audit")
        for rid in shipped_ids:
            bp_path = repo_root / "recipes" / rid / "blueprint.yml"
            man_path = repo_root / "recipes" / rid / "manifest.yml"
            if bp_path.is_file():
                shipped_checked += 1
                bp = yaml.safe_load(bp_path.read_text(encoding="utf-8")) or {}
                groups, tol = bs.blueprint_part_groups(bp)
                aud = bs.audit_blueprint_structure(bp)
                if len(groups) != 1:
                    shipped_issues.append(f"{rid}:components={len(groups)}(tol={tol:.4f})")
                if aud:
                    shipped_issues.append(f"{rid}:audit={[f['code'] for f in aud]}")
                parts = bp.get("parts") or []
                missing_att = [str(p.get("name")) for p in parts[1:] if not p.get("attach_to")]
                if missing_att:
                    # Reported, not failed: one connected body with a clean audit is the hard
                    # requirement; a missing `attach_to` link is hygiene the critic cannot use.
                    shipped_warnings.append(f"{rid}:missing_attach={missing_att[:3]}")
            if man_path.is_file():
                man = yaml.safe_load(man_path.read_text(encoding="utf-8")) or {}
                if int(man.get("mesh_tex_size") or 0) < 512:
                    shipped_issues.append(f"{rid}:mesh_tex_size={man.get('mesh_tex_size')}")

        # 2. Behavioral audit + surgical convergence check on horizontal rotated leg & plaid wing
        broken_bp = {
            "version": 1,
            "asset": {"name": "broken_drake", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
            "materials": {
                "scales": {"preset": "scales_chitin"},
                "plaid_cloth": {"preset": "woven_cloth"},
            },
            "parts": [
                {"name": "torso_loft", "tier": "primary", "primitive": "loft", "material": "scales",
                 "at": [0.0, 0.0, 0.62], "rot": [0.0, 90.0, 0.0],
                 "stations": [{"z": -0.30, "rx": 0.11, "ry": 0.12}, {"z": 0.30, "rx": 0.11, "ry": 0.12}]},
                {"name": "front_leg_thigh_L", "tier": "primary", "primitive": "loft", "material": "scales",
                 "at": [0.22, 0.07, 0.41], "rot": [0.0, 90.0, 0.0], "mirror_y": True,
                 "stations": [{"z": 0.0, "rx": 0.035, "ry": 0.035}, {"z": 0.28, "rx": 0.045, "ry": 0.045}]},
                {"name": "front_leg_shin_L", "tier": "primary", "primitive": "capsule", "r": 0.025, "len": 0.24,
                 "axis": "z", "material": "scales", "at": [0.22, 0.07, 0.18], "mirror_y": True},
                {"name": "front_paw_L", "tier": "primary", "primitive": "sphere", "r": 0.035, "material": "scales",
                 "at": [0.22, 0.07, 0.035], "mirror_y": True},
                {"name": "wing_membrane_L", "tier": "secondary", "primitive": "extrude_poly", "material": "plaid_cloth",
                 "at": [0.0, 0.135, 0.66], "rot": [90.0, 0.0, 110.0], "mirror_y": True,
                 "points": [[0.0, 0.0], [0.4, 0.0], [0.2, -0.25]], "depth": 0.02, "bevel": 0.004},
            ],
        }
        before_codes = {f["code"] for f in bs.audit_blueprint_structure(broken_bp)}
        repaired, _log, status = sr.repair_blueprint(broken_bp, max_rounds=5)
        repaired_groups, _rtol = bs.blueprint_part_groups(repaired or broken_bp)
        ok = (
            not shipped_issues
            and "INVERTED_VERTICAL_LIMB_LOFT" in before_codes
            and "WOVEN_CLOTH_WING_MEMBRANE" in before_codes
            and "DETACHED_PRIMARY_PART" in before_codes
            and status == "clean"
            and len(repaired_groups) == 1
        )
        return ok, (
            f"shipped_checked={shipped_checked} shipped_issues={shipped_issues} "
            f"shipped_warnings={shipped_warnings} before={sorted(before_codes)} "
            f"repair_status={status} repaired_groups={len(repaired_groups)}"
        ), {"shipped_checked": shipped_checked, "shipped_issues": shipped_issues, "shipped_warnings": shipped_warnings,
            "before_codes": sorted(before_codes), "repair_status": status}

    return False, f"unknown executable_verifier: {verifier_name}", {}


def _check_expectation(
    exp: dict[str, Any],
    skill_text: str,
    repo_root: Path,
    workspace: Path,
    case_output: str = "",
) -> dict[str, Any]:
    etype = str(exp.get("type") or "doc_contains_any")
    weight = float(exp.get("weight", 1.0))
    desc = str(exp.get("description") or etype)
    haystack = (skill_text + "\n" + case_output).lower()

    passed = False
    detail = ""
    artifact_meta: dict[str, Any] = {}
    if etype == "doc_contains_any":
        terms = [str(t) for t in (exp.get("terms") or []) if str(t).strip()]
        hits = [t for t in terms if t.lower() in haystack]
        passed = bool(hits)
        detail = f"matched {hits}" if hits else f"none of {terms} found"
    elif etype == "doc_contains_all":
        terms = [str(t) for t in (exp.get("terms") or []) if str(t).strip()]
        missing = [t for t in terms if t.lower() not in haystack]
        passed = not missing
        detail = "all terms present" if passed else f"missing {missing}"
    elif etype == "doc_excludes":
        terms = [str(t) for t in (exp.get("terms") or []) if str(t).strip()]
        found = [t for t in terms if t.lower() in haystack]
        passed = not found
        detail = "clean (none present)" if passed else f"forbidden terms found: {found}"
    elif etype == "file_exists":
        rel = str(exp.get("path") or "")
        target = repo_root / rel
        passed = target.exists()
        detail = f"{rel} exists" if passed else f"missing {rel}"
    elif etype == "max_tokens":
        cap = int(exp.get("max", 4500))
        toks = estimate_tokens(skill_text)
        passed = toks <= cap
        detail = f"{toks} <= {cap} tokens" if passed else f"{toks} > {cap} tokens"
    elif etype == "executable_verifier":
        vname = str(exp.get("verifier") or "")
        passed, detail, artifact_meta = _run_executable_verifier(vname, skill_text, repo_root, workspace)
    else:
        passed = False
        detail = f"unknown expectation type: {etype}"

    out = {
        "type": etype,
        "tier": "behavioral" if etype == "executable_verifier" else "static",
        "reads_skill": not (etype == "file_exists" or (
            etype == "executable_verifier"
            and str(exp.get("verifier") or "").strip().lower() in SKILL_INDEPENDENT_VERIFIERS)),
        "description": desc,
        "weight": weight,
        "passed": passed,
        "detail": detail,
    }
    if artifact_meta:
        out["artifact"] = artifact_meta
    return out


def evaluate_skill(
    skill_md_path: Path,
    evals_path: Path,
    *,
    repo_root: Path = ROOT,
    case_runner: Callable[[dict[str, Any], str, Path], str] | None = None,
    include_behavioral: bool = True,
) -> dict[str, Any]:
    """Run all static + behavioral Open Agent Skills eval cases in isolated temp directories."""
    t0 = time.monotonic()
    skill_text = Path(skill_md_path).read_text(encoding="utf-8")
    spec = load_evals(evals_path)
    cases_out: list[dict[str, Any]] = []
    passed_cases = 0
    total_defects = 0
    case_scores: list[float] = []
    beh_total = 0
    beh_passed = 0

    for case in spec["evals"]:
        cid = str(case.get("id") or f"case_{len(cases_out)}")
        exps = [e for e in (case.get("expectations") or []) if isinstance(e, dict)]
        if not include_behavioral:
            exps = [e for e in exps if e.get("type") != "executable_verifier"]
        with tempfile.TemporaryDirectory(prefix=f"agentrig_eval_{cid}_") as iso_dir:
            iso_path = Path(iso_dir)
            extra_out = ""
            if case_runner is not None:
                extra_out = str(case_runner(case, skill_text, iso_path) or "")
            checks = [_check_expectation(e, skill_text, repo_root, iso_path, extra_out) for e in exps]

        for ch in checks:
            if ch.get("tier") == "behavioral":
                beh_total += 1
                if ch.get("passed"):
                    beh_passed += 1

        w_total = sum(c["weight"] for c in checks) or 1.0
        w_pass = sum(c["weight"] for c in checks if c["passed"])
        score = round(100.0 * w_pass / w_total, 2)
        defects = sum(1 for c in checks if not c["passed"])
        ok = defects == 0
        if ok:
            passed_cases += 1
        total_defects += defects
        case_scores.append(score)
        cases_out.append({
            "id": cid,
            "category": str(case.get("category") or "general"),
            "passed": ok,
            "score_0_100": score,
            "defects": defects,
            "checks": checks,
        })

    total_cases = len(cases_out)
    pass_rate = round(passed_cases / float(total_cases), 4) if total_cases else 1.0
    beh_rate = round(beh_passed / float(beh_total), 4) if beh_total else 1.0
    mean_score = round(sum(case_scores) / float(total_cases), 2) if total_cases else 100.0
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return {
        "skill_name": str(spec.get("skill_name") or "agentrig"),
        "skill_path": str(skill_md_path),
        "skill_hash": skill_content_hash(skill_text),
        "evals_path": str(evals_path),
        "passed": passed_cases,
        "total": total_cases,
        "pass_rate": pass_rate,
        "behavioral_passed": beh_passed,
        "behavioral_total": beh_total,
        "behavioral_pass_rate": beh_rate,
        "mean_score": mean_score,
        "defect_count": total_defects,
        "token_estimate": estimate_tokens(skill_text),
        # How many checks actually depend on the skill text; the rest test the repository.
        "skill_dependent_checks": sum(1 for c in cases_out for ch in c["checks"] if ch.get("reads_skill")),
        "skill_independent_checks": sum(1 for c in cases_out for ch in c["checks"] if not ch.get("reads_skill")),
        "case_runner_used": case_runner is not None,
        "elapsed_ms": elapsed_ms,
        "cases": cases_out,
    }


def blind_ab_grade(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    seed: int | None = None,
    judge_fn: Callable[[dict[str, Any], dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Blind A/B artifact comparator: strips labels, randomizes A/B slots, grades objectively, unblinds."""
    rng = random.Random(
        seed if seed is not None else int(hashlib.sha256(
            f"{baseline_report.get('skill_hash')}:{candidate_report.get('skill_hash')}".encode("utf-8")
        ).hexdigest()[:8], 16)
    )
    swap = bool(rng.randint(0, 1))

    def _strip(rep: dict[str, Any]) -> dict[str, Any]:
        return {
            "pass_rate": float(rep.get("pass_rate") or 0.0),
            "behavioral_pass_rate": float(rep.get("behavioral_pass_rate", 1.0)),
            "mean_score": float(rep.get("mean_score") or 0.0),
            "defect_count": int(rep.get("defect_count") or 0),
            "token_estimate": int(rep.get("token_estimate") or 0),
        }

    opt_a = _strip(candidate_report if swap else baseline_report)
    opt_b = _strip(baseline_report if swap else candidate_report)

    if judge_fn is not None:
        raw_winner = str(judge_fn(opt_a, opt_b) or "TIE").strip().upper()
    else:
        key_a = (opt_a["behavioral_pass_rate"], opt_a["pass_rate"], opt_a["mean_score"], -opt_a["defect_count"], -opt_a["token_estimate"])
        key_b = (opt_b["behavioral_pass_rate"], opt_b["pass_rate"], opt_b["mean_score"], -opt_b["defect_count"], -opt_b["token_estimate"])
        raw_winner = "A" if key_a > key_b else ("B" if key_b > key_a else "TIE")

    if raw_winner == "TIE":
        unblinded = "TIE"
    elif raw_winner == "A":
        unblinded = "candidate" if swap else "baseline"
    else:
        unblinded = "baseline" if swap else "candidate"

    return {
        "swapped_slots": swap,
        "blind_winner": raw_winner,
        "winner": unblinded,
        "option_a_metrics": opt_a,
        "option_b_metrics": opt_b,
    }


def compare_skill_versions(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    min_score_delta: float = 0.0,
    baseline_text: str | None = None,
    candidate_text: str | None = None,
) -> dict[str, Any]:
    """Blind A/B comparison of baseline vs. candidate skill eval reports with regression detection.

    The two skill texts (passed in, or read from each report's `skill_path`) are compared for
    content retention: a candidate that drops more than 1 - MIN_CONTENT_RETENTION of the
    baseline's vocabulary is a regression unless both reports came from a behavioural
    `case_runner`. A token saving alone promotes only when retention is known and high."""
    def _text(given: str | None, rep: dict[str, Any]) -> str | None:
        if given is not None:
            return given
        try:
            return Path(str(rep.get("skill_path") or "")).read_text(encoding="utf-8")
        except OSError:
            return None

    b_txt, c_txt = _text(baseline_text, baseline_report), _text(candidate_text, candidate_report)
    retention = content_retention(b_txt, c_txt) if (b_txt is not None and c_txt is not None) else None
    behavioural = bool(baseline_report.get("case_runner_used") and candidate_report.get("case_runner_used"))
    content_loss = bool(retention is not None and retention < MIN_CONTENT_RETENTION and not behavioural)
    b_pr = float(baseline_report.get("pass_rate") or 0.0)
    c_pr = float(candidate_report.get("pass_rate") or 0.0)
    b_bpr = float(baseline_report.get("behavioral_pass_rate", 1.0))
    c_bpr = float(candidate_report.get("behavioral_pass_rate", 1.0))
    b_sc = float(baseline_report.get("mean_score") or 0.0)
    c_sc = float(candidate_report.get("mean_score") or 0.0)
    b_def = int(baseline_report.get("defect_count") or 0)
    c_def = int(candidate_report.get("defect_count") or 0)
    b_tok = int(baseline_report.get("token_estimate") or 0)
    c_tok = int(candidate_report.get("token_estimate") or 0)

    b_cases = {c["id"]: c for c in (baseline_report.get("cases") or []) if isinstance(c, dict)}
    c_cases = {c["id"]: c for c in (candidate_report.get("cases") or []) if isinstance(c, dict)}
    regressed_cases = sorted(
        cid for cid, bc in b_cases.items()
        if bc.get("passed") and cid in c_cases and not c_cases[cid].get("passed")
    )
    improved_cases = sorted(
        cid for cid, cc in c_cases.items()
        if cc.get("passed") and cid in b_cases and not b_cases[cid].get("passed")
    )

    regression_detected = bool(
        regressed_cases
        or (c_pr < b_pr)
        or (c_bpr < b_bpr)
        or (c_def > b_def and c_sc <= b_sc)
        or (c_sc < b_sc - 1.0)
        or content_loss
    )
    blind_ab = blind_ab_grade(baseline_report, candidate_report)
    strictly_better = (
        not regression_detected
        and blind_ab["winner"] == "candidate"
        and (
            (c_pr > b_pr)
            or (c_bpr > b_bpr)
            or (c_sc > b_sc + min_score_delta)
            or (c_pr == b_pr and c_sc == b_sc and c_tok < b_tok and retention is not None)
        )
    )
    verdict = ("CONTENT_LOSS" if content_loss else "REGRESSION") if regression_detected else (
        "PROMOTE" if strictly_better else "NEUTRAL")
    return {
        "verdict": verdict,
        "content_retention": retention,
        "content_loss": content_loss,
        "regression_detected": regression_detected,
        "promote": strictly_better,
        "pass_rate_delta": round(c_pr - b_pr, 4),
        "behavioral_pass_rate_delta": round(c_bpr - b_bpr, 4),
        "mean_score_delta": round(c_sc - b_sc, 2),
        "defect_delta": c_def - b_def,
        "token_delta": c_tok - b_tok,
        "regressed_cases": regressed_cases,
        "improved_cases": improved_cases,
        "blind_ab": blind_ab,
        "baseline_hash": baseline_report.get("skill_hash"),
        "candidate_hash": candidate_report.get("skill_hash"),
    }


def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """True iff Pareto point `a` dominates `b` on (pass_rate, mean_score, -token_estimate)."""
    a_pr, b_pr = float(a.get("pass_rate", 0.0)), float(b.get("pass_rate", 0.0))
    a_sc, b_sc = float(a.get("mean_score", 0.0)), float(b.get("mean_score", 0.0))
    a_tk, b_tk = int(a.get("token_estimate", 10**9)), int(b.get("token_estimate", 10**9))
    ge = (a_pr >= b_pr) and (a_sc >= b_sc) and (a_tk <= b_tk)
    gt = (a_pr > b_pr) or (a_sc > b_sc) or (a_tk < b_tk)
    return ge and gt


def update_pareto_frontier(
    state: dict[str, Any],
    eval_report: dict[str, Any],
    *,
    label: str = "",
    max_frontier: int = 8,
) -> list[dict[str, Any]]:
    """Insert an eval snapshot into `state['pareto_frontier']`, pruning dominated entries (GEPA pattern)."""
    entry = {
        "skill_hash": str(eval_report.get("skill_hash") or ""),
        "label": label or str(eval_report.get("skill_hash") or "candidate"),
        "pass_rate": float(eval_report.get("pass_rate") or 0.0),
        "behavioral_pass_rate": float(eval_report.get("behavioral_pass_rate", 1.0)),
        "mean_score": float(eval_report.get("mean_score") or 0.0),
        "defect_count": int(eval_report.get("defect_count") or 0),
        "token_estimate": int(eval_report.get("token_estimate") or 0),
    }
    existing = [e for e in (state.get("pareto_frontier") or []) if isinstance(e, dict)]
    existing = [e for e in existing if e.get("skill_hash") != entry["skill_hash"]]
    if any(_dominates(e, entry) for e in existing):
        state["pareto_frontier"] = existing[:max_frontier]
        return state["pareto_frontier"]
    frontier = [e for e in existing if not _dominates(entry, e)]
    frontier.append(entry)
    frontier.sort(key=lambda e: (-float(e.get("pass_rate", 0.0)), -float(e.get("mean_score", 0.0)), int(e.get("token_estimate", 0))))
    state["pareto_frontier"] = frontier[:max_frontier]
    return state["pareto_frontier"]


def retract_on_regression(
    state: dict[str, Any],
    baseline_skill_text: str,
    comparison: dict[str, Any],
    *,
    skill_path: Path | None = None,
) -> bool:
    """Log a comparison in `eval_history` and, on a regression, make sure `skill_path` holds the
    baseline text.

    In `run_hillclimb` a candidate is evaluated from its own file and only written over the
    skill on promotion, so a regressive candidate is REJECTED before it is ever applied and the
    write below changes nothing. The write matters for a caller that applied an edit first and
    evaluates afterwards: there it restores the baseline (covered by the self-test)."""
    hist = state.setdefault("eval_history", [])
    hist.append({
        "verdict": comparison.get("verdict"),
        "regression_detected": bool(comparison.get("regression_detected")),
        "pass_rate_delta": comparison.get("pass_rate_delta"),
        "mean_score_delta": comparison.get("mean_score_delta"),
        "regressed_cases": list(comparison.get("regressed_cases") or []),
        "baseline_hash": comparison.get("baseline_hash"),
        "candidate_hash": comparison.get("candidate_hash"),
        "retracted": bool(comparison.get("regression_detected")),
    })
    state["eval_history"] = hist[-25:]
    if not comparison.get("regression_detected"):
        return False
    if skill_path is not None:
        Path(skill_path).write_text(baseline_skill_text, encoding="utf-8")
    return True


def run_hillclimb(
    skill_md_path: Path,
    evals_path: Path,
    *,
    candidate_paths: list[Path] | None = None,
    state: dict[str, Any] | None = None,
    repo_root: Path = ROOT,
    dry_run: bool = False,
    case_runner: Callable[[dict[str, Any], str, Path], str] | None = None,
) -> dict[str, Any]:
    """First-class `/hillclimb`-style loop: evaluate baseline, test candidates, promote gains, retract regressions."""
    st = state if state is not None else {}
    baseline_text = Path(skill_md_path).read_text(encoding="utf-8")
    best_report = evaluate_skill(skill_md_path, evals_path, repo_root=repo_root, case_runner=case_runner)
    update_pareto_frontier(st, best_report, label="baseline")

    rounds: list[dict[str, Any]] = []
    promoted_any = False
    for idx, cpath in enumerate(candidate_paths or [], start=1):
        cand_report = evaluate_skill(cpath, evals_path, repo_root=repo_root, case_runner=case_runner)
        cmp_res = compare_skill_versions(best_report, cand_report)
        update_pareto_frontier(st, cand_report, label=cpath.name)
        retracted = retract_on_regression(
            st, baseline_text, cmp_res,
            skill_path=(None if dry_run else skill_md_path),
        )
        if cmp_res["promote"] and not dry_run:
            new_txt = Path(cpath).read_text(encoding="utf-8")
            Path(skill_md_path).write_text(new_txt, encoding="utf-8")
            baseline_text = new_txt
            best_report = cand_report
            promoted_any = True
        elif cmp_res["promote"]:
            best_report = cand_report
            promoted_any = True
        rounds.append({
            "round": idx,
            "candidate": str(cpath),
            "comparison": cmp_res,
            "retracted": retracted,
        })

    return {
        "status": "PASS" if best_report["pass_rate"] >= 1.0 else "PARTIAL",
        "best_report": best_report,
        "promoted_any": promoted_any,
        "rounds": rounds,
        "pareto_frontier": st.get("pareto_frontier") or [],
    }


def _self_test() -> int:
    """Fast hermetic self-test for CI (`verifier-tests`) covering static, behavioral, and blind A/B evals."""
    evals_p = ROOT / "docs" / "agentrig" / "evals" / "evals.json"
    skill_p = ROOT / "docs" / "agentrig" / "SKILL.md"
    rep = evaluate_skill(skill_p, evals_p, repo_root=ROOT, include_behavioral=True)
    assert rep["total"] >= 6, f"expected >=6 eval cases, got {rep['total']}"
    assert rep["behavioral_total"] >= 4, f"expected >=4 real behavioral verifiers, got {rep['behavioral_total']}"
    assert rep["pass_rate"] == 1.0 and rep["behavioral_pass_rate"] == 1.0, (
        f"SKILL.md failed evals: {[c for c in rep['cases'] if not c['passed']]}"
    )
    assert rep["token_estimate"] <= 4500, f"SKILL.md bloated ({rep['token_estimate']} > 4500 tokens)"

    with tempfile.TemporaryDirectory(prefix="skill_eval_selftest_") as td:
        tdir = Path(td)
        base_f = tdir / "SKILL.md"
        bad_f = tdir / "SKILL_bad.md"
        bloated_f = tdir / "SKILL_bloated.md"
        base_txt = skill_p.read_text(encoding="utf-8")
        base_f.write_text(base_txt, encoding="utf-8")
        bad_f.write_text("# Broken skill\nUses MESHY_API_KEY and drops everything.\n", encoding="utf-8")
        bloated_f.write_text(base_txt + "\n" + ("bloated noise " * 2500), encoding="utf-8")

        st: dict[str, Any] = {}
        hc = run_hillclimb(base_f, evals_p, candidate_paths=[bad_f, bloated_f], state=st, repo_root=ROOT, dry_run=False)
        assert not hc["promoted_any"], "regressive or bloated candidate must never be promoted"
        assert hc["rounds"][0]["comparison"]["regression_detected"] is True
        assert hc["rounds"][0]["comparison"]["blind_ab"]["winner"] == "baseline"
        assert hc["rounds"][1]["comparison"]["regression_detected"] is True
        assert base_f.read_text(encoding="utf-8") == base_txt, "retraction must preserve baseline SKILL.md"

        # A real rollback: the bad edit is applied FIRST, then judged, then undone. (The checks
        # above only prove a rejected candidate is never written; this one fails if the restore
        # in retract_on_regression is removed.)
        applied_f = tdir / "SKILL_applied.md"
        applied_f.write_text(bad_f.read_text(encoding="utf-8"), encoding="utf-8")
        cmp_applied = compare_skill_versions(
            evaluate_skill(base_f, evals_p, repo_root=ROOT), evaluate_skill(applied_f, evals_p, repo_root=ROOT))
        st_r: dict[str, Any] = {}
        assert retract_on_regression(st_r, base_txt, cmp_applied, skill_path=applied_f) is True
        assert applied_f.read_text(encoding="utf-8") == base_txt, "an applied regressive edit must be rolled back"
        assert st_r["eval_history"][-1]["retracted"] is True
        assert len(st.get("pareto_frontier") or []) >= 1

        # Must-fail canary for the gate itself: a document holding only the eval's own keywords
        # satisfies every text check, yet must never replace the real skill.
        stub_f = tdir / "SKILL_stub.md"
        stub_f.write_text(keyword_stub(evals_p), encoding="utf-8")
        hc2 = run_hillclimb(base_f, evals_p, candidate_paths=[stub_f], state={}, repo_root=ROOT, dry_run=False)
        cmp2 = hc2["rounds"][0]["comparison"]
        assert not hc2["promoted_any"], "a keyword-only stub must never be promoted"
        assert cmp2["verdict"] == "CONTENT_LOSS" and cmp2["content_retention"] < MIN_CONTENT_RETENTION, cmp2
        assert base_f.read_text(encoding="utf-8") == base_txt
        # A genuine trim (same content, filler removed) is still allowed to win on size.
        padded_f, trimmed_f = tdir / "SKILL_padded.md", tdir / "SKILL_trimmed.md"
        padded_f.write_text(base_txt + "\n\nfiller filler filler\n", encoding="utf-8")
        trimmed_f.write_text(base_txt, encoding="utf-8")
        cmp3 = compare_skill_versions(
            evaluate_skill(padded_f, evals_p, repo_root=ROOT), evaluate_skill(trimmed_f, evals_p, repo_root=ROOT))
        assert cmp3["promote"] and cmp3["content_retention"] >= MIN_CONTENT_RETENTION, cmp3
        assert rep["skill_dependent_checks"] >= 1 and rep["skill_independent_checks"] >= 4

    print(json.dumps({
        "self_test": "PASS",
        "eval_cases": rep["total"],
        "behavioral_checks": rep["behavioral_total"],
        "pass_rate": rep["pass_rate"],
        "behavioral_pass_rate": rep["behavioral_pass_rate"],
        "mean_score": rep["mean_score"],
        "token_estimate": rep["token_estimate"],
        "skill_dependent_checks": rep["skill_dependent_checks"],
        "skill_independent_checks": rep["skill_independent_checks"],
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open Agent Skills evaluator, behavioral runner & /hillclimb CLI.")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic CI self-test (static + behavioral + blind A/B)")
    sub = ap.add_subparsers(dest="cmd")

    p_eval = sub.add_parser("eval", help="Evaluate SKILL.md against evals/evals.json")
    p_eval.add_argument("--skill", default=str(ROOT / "docs" / "agentrig" / "SKILL.md"))
    p_eval.add_argument("--evals", default=str(ROOT / "docs" / "agentrig" / "evals" / "evals.json"))
    p_eval.add_argument("--static-only", action="store_true")

    p_cmp = sub.add_parser("compare", help="Blind A/B compare baseline vs. candidate SKILL.md")
    p_cmp.add_argument("--baseline", required=True)
    p_cmp.add_argument("--candidate", required=True)
    p_cmp.add_argument("--evals", default=str(ROOT / "docs" / "agentrig" / "evals" / "evals.json"))

    p_hc = sub.add_parser("hillclimb", help="Iteratively evaluate candidate skill edits, promote gains, retract regressions")
    p_hc.add_argument("--skill", default=str(ROOT / "docs" / "agentrig" / "SKILL.md"))
    p_hc.add_argument("--evals", default=str(ROOT / "docs" / "agentrig" / "evals" / "evals.json"))
    p_hc.add_argument("--candidate", action="append", default=[], help="Candidate SKILL.md file(s) to A/B test")
    p_hc.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.cmd == "eval":
        rep = evaluate_skill(Path(args.skill), Path(args.evals), include_behavioral=not bool(args.static_only))
        print(json.dumps(rep, indent=2))
        return 0 if rep["pass_rate"] >= 1.0 else 1
    if args.cmd == "compare":
        b = evaluate_skill(Path(args.baseline), Path(args.evals))
        c = evaluate_skill(Path(args.candidate), Path(args.evals))
        res = compare_skill_versions(b, c)
        print(json.dumps({"baseline": b, "candidate": c, "comparison": res}, indent=2))
        return 1 if res["regression_detected"] else 0
    if args.cmd == "hillclimb":
        res = run_hillclimb(
            Path(args.skill),
            Path(args.evals),
            candidate_paths=[Path(x) for x in args.candidate],
            dry_run=bool(args.dry_run),
        )
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "PASS" else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
