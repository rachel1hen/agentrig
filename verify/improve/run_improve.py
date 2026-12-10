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
import json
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

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import decide  # noqa: E402
import judge_vision  # noqa: E402
import providers as prov  # noqa: E402
import rewrite as rw  # noqa: E402
import sweep  # noqa: E402
ROOT = Path(__file__).resolve().parent.parent.parent
RECIPES = ROOT / "recipes"


# --------------------------------------------------------------------- plumbing


def recipe_dir(recipe_id: str) -> Path:
    """biped/v2 -> recipes/biped/v2"""
    return RECIPES / recipe_id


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
    beauty = outdir / "renders" / "beauty.contact.png"
    shots = sorted((outdir / "renders" / "shots").glob("*.png")) if (outdir / "renders" / "shots").is_dir() else []
    pngs = [p for p in outdir.iterdir() if p.suffix == ".png"]
    raw = sorted(pngs, key=lambda p: ("contact" not in p.name, p.name))
    if beauty.exists():
        return [beauty] + shots + raw
    return raw


def score_variant(jrep: dict) -> tuple[int, int, list[dict]]:
    """(passed, total, failures). The canary is trust infrastructure, not score."""
    checks = [c for c in jrep.get("checks", []) if not c.get("canary")]
    failures = [c for c in checks if not c.get("ok")]
    return len(checks) - len(failures), len(checks), failures


def quality_score(verdict: dict, passed: int | None, total: int | None,
                  ab_wins: int = 0) -> float:
    """Continuous 0..100 score breaking ties when packs score 7/7 on binary checks."""
    j_frac = (passed / total) if (passed is not None and total) else 0.0
    j_pts = 60.0 * j_frac
    gate_pts = 20.0 if verdict.get("status") == "PASS" else 0.0
    glb = verdict.get("glb") or {}
    meshes = int(glb.get("meshes") or 0)
    chans = int(glb.get("anim_channel_count") or 0)
    verts = sum(glb.get("prim_vertex_counts") or [0])
    rich_pts = (
        5.0 * min(meshes / 30.0, 1.0)
        + 5.0 * min(chans / 200.0, 1.0)
        + 5.0 * min(verts / 2500.0, 1.0)
    )
    ab_pts = 5.0 if ab_wins > 0 else 0.0
    return round(j_pts + gate_pts + rich_pts + ab_pts, 2)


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


def _ab_prefers_candidate(provider: prov.Provider, base_img: Path, cand_img: Path,
                          workdir: Path, timeout: int) -> bool:
    """Position-debiased VLM pairwise comparison: candidate wins only if picked in both orders."""
    try:
        model = prov.resolve_judge_model(provider)
        key = provider.api_key()
    except Exception:  # noqa: BLE001
        return False

    q = ("This image shows two 3D render contact sheets side by side: LEFT and RIGHT. "
         "Which side looks cleaner, better proportioned, and visually higher quality? "
         "Answer with exactly one word: left or right.")
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", cand_img.parent.parent.name)
    pair_ab = workdir / f"_ab_{tag}_base_cand.png"
    pair_ba = workdir / f"_ab_{tag}_cand_base.png"
    if not _stitch_side_by_side(base_img, cand_img, pair_ab):
        return False
    if not _stitch_side_by_side(cand_img, base_img, pair_ba):
        return False
    try:
        ans_ab = judge_vision.ask_image(
            pair_ab, q, key, model=model, want="left or right",
            timeout=timeout, endpoint=provider.endpoint, extra_body=provider.extra_body,
        ).strip().lower()
        ans_ba = judge_vision.ask_image(
            pair_ba, q, key, model=model, want="left or right",
            timeout=timeout, endpoint=provider.endpoint, extra_body=provider.extra_body,
        ).strip().lower()
    except Exception:  # noqa: BLE001
        return False
    pick_ab = "right" if re.search(r"\bright\b", ans_ab) and not re.search(r"\bleft\b", ans_ab) else (
        "left" if re.search(r"\bleft\b", ans_ab) and not re.search(r"\bright\b", ans_ab) else None
    )
    pick_ba = "left" if re.search(r"\bleft\b", ans_ba) and not re.search(r"\bright\b", ans_ba) else (
        "right" if re.search(r"\bright\b", ans_ba) and not re.search(r"\bleft\b", ans_ba) else None
    )
    return pick_ab == "right" and pick_ba == "left"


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
                   providers_path: Path | None = None, workers: int = 3) -> dict:
    workers = max(1, int(workers))
    kind, _, version = recipe_id.partition("/")
    rdir = recipe_dir(recipe_id)
    manifest = yaml.safe_load((rdir / "manifest.yml").read_text(encoding="utf-8"))
    base_text = rdir.joinpath(manifest.get("script", f"{version}.bd")).read_text(encoding="utf-8")

    result: dict = {"recipe": recipe_id, "variants": [], "rounds_run": 0,
                    "judge": {"provider": None, "probes": [], "spend": 0},
                    "winner": None, "promoted": False}

    # Round 0: judge the shipped pack first, both to give the report a reference
    # and because its failures are the only feedback a rewrite can act on.
    _configure_live_io()
    _log(verbose, f"[{recipe_id}] gating shipped base pack...")
    base_out = workdir / "variants" / "base"
    rc, verdict, base_secs = run_gate(rdir, base_out, base_out / "verdict.json")
    if rc not in (0, 3):
        result["error"] = f"shipped pack no longer passes the gate: {verdict.get('problems')}"
        result["variants"].append(_base_record("base", rc, verdict))
        return result

    provider = None
    probes: list[dict] = []
    imgs = renders_of(base_out)
    if imgs:
        _log(verbose, f"[{recipe_id}] base gate passed ({base_secs:.1f}s); probing vision judge...")
        provider, probes = prov.choose_judge(manifest, imgs[0], timeout=judge_timeout,
                                             providers_path=providers_path)
    result["judge"]["probes"] = probes
    base_judge = {"status": "not judged", "checks": []}
    if provider is not None:
        _log(verbose, f"[{recipe_id}] judging shipped base pack via {provider.id}...")
        base_judge = prov.judge_with(provider, manifest, imgs)
        result["judge"]["provider"] = {"id": provider.id, "model": provider.model or "auto",
                                       "endpoint": provider.endpoint}
        result["judge"]["spend"] += len(manifest.get("judge_questions") or [])
    else:
        result["judge"]["note"] = "no provider answered the canary; judging is advisory-only"

    passed, total, base_failures = (
        score_variant(base_judge) if base_judge.get("checks") else (None, None, [])
    )
    base = {"name": "base", "origin": "shipped", "changes": [], "status": "judged",
            "score": passed, "total": total, "failures": base_failures,
            "ab_wins": 0, "quality_score": quality_score(verdict, passed, total),
            "judge_status": base_judge.get("status"), "exports": [p.name for p in variant_exports(base_out)],
            "structural": _structural(verdict)}
    result["variants"].append(base)
    if verbose:
        print(f"[{recipe_id}] base score {passed}/{total} "
              f"(quality {base['quality_score']}, judge {base_judge.get('status')}) "
              f"via {provider.id if provider else 'no provider'}", flush=True)

    if provider is None:
        result["note"] = "nothing judged — no judge provider answered the canary"
        return result

    tried: set[str] = {"base"}
    best_score = passed or 0
    best_name = "base"
    round_notes: list[str] = []
    state_lock = threading.Lock()
    for round_no in range(1, rounds + 1):
        result["rounds_run"] = round_no
        candidates = _grid_round(rdir, workdir, max_variants, tried, grid=(round_no > 1))

        # Seed LLM rewrites from the best script found so far and the decider's observations.
        best_script = _script_for_variant(rdir, workdir, manifest, best_name)
        _log(verbose, f"[{recipe_id}] round {round_no}/{rounds}: {len(candidates)} grid + up to 2 llm rewrites (best={best_name} {best_score}/{total}, workers={workers})")
        llm = _llm_variants(rdir, workdir, manifest,
                            base_failures if best_name == "base" else _failures_for(result["variants"], best_name),
                            max_new=2, skip=tried, notes=round_notes,
                            providers_path=providers_path, base_text_override=best_script,
                            verbose=verbose, workers=workers)
        candidates += llm

        if not candidates:
            _log(verbose, f"[{recipe_id}] round {round_no}: no new candidates")
            break

        for v in candidates:
            tried.add(v.name)

        def _eval_candidate(item: tuple[int, sweep.Variant]) -> None:
            nonlocal best_score, best_name
            idx, v = item
            _log(verbose, f"[{recipe_id}] round {round_no}/{rounds} [{idx}/{len(candidates)}] testing {v.name} ({v.origin})...")
            _run_one(v, manifest, provider, workdir, result, verbose, judge_timeout, lock=state_lock)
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
                                    v, skip_snap, round_notes, providers_path)
                if fixed is not None:
                    with state_lock:
                        if fixed.name in tried:
                            fixed = None
                        else:
                            tried.add(fixed.name)
            if fixed is not None:
                _run_one(fixed, manifest, provider, workdir, result, verbose, judge_timeout, lock=state_lock)
            with state_lock:
                for cand in (v, fixed):
                    if cand is not None and cand.score is not None and cand.score > best_score:
                        best_score, best_name = cand.score, cand.name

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
        _log(verbose, f"[{recipe_id}] running decider triage via {models[0].model}...")
        triage = decide.triage([_decider_view(v) for v in result["variants"]],
                               models[0], round_no=round_no, max_rounds=rounds)
        result["decider"] = triage
        round_notes = [str(c) for c in (triage.get("changes") or []) if c]
        _log(verbose, f"[{recipe_id}] decider: continue={triage['continue']} "
                      f"{triage['rationale'][:120]}")
        if not triage["continue"]:
            break

    # ---- pairwise A/B tie-breaker when variants tie base at full score ------
    base_img = imgs[0] if imgs else None
    if base_img is not None and total and best_score == total:
        tied = [v for v in result["variants"]
                if v.get("name") != "base" and v.get("score") == total and v.get("status") == "judged"]
        tied.sort(key=lambda v: -float(v.get("quality_score") or 0.0))
        for cand in tied[:2]:
            c_imgs = renders_of(workdir / "variants" / cand["name"] / "out")
            if c_imgs and _ab_prefers_candidate(provider, base_img, c_imgs[0], workdir, judge_timeout):
                cand["ab_wins"] = 1
                cand["quality_score"] = round(float(cand.get("quality_score") or 0.0) + 5.0, 2)
                result["judge"]["spend"] += 2

    # ---- rank and pick the winner -------------------------------------------
    ranked = sorted(
        (v for v in result["variants"] if v.get("score") is not None),
        key=lambda v: (-v["score"], -int(v.get("ab_wins") or 0),
                       -float(v.get("quality_score") or 0.0),
                       len(v.get("failures") or []), v["name"] != "base"))
    result["ranking"] = [v["name"] for v in ranked]
    top = ranked[0] if ranked else None
    beats_base = bool(
        top and top["name"] != "base" and (
            (top.get("score") or 0) > (base.get("score") or 0)
            or int(top.get("ab_wins") or 0) > 0
        )
    )
    if beats_base and top is not None:
        result["promoted"] = True
        result["winner"] = top["name"]
    elif ranked:
        result["winner"] = "base"
        result["note"] = "no variant scored better than the shipped pack"
    return result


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
    return out


def _base_record(name: str, rc: int, verdict: dict) -> dict:
    return {"name": name, "origin": "shipped", "status": "rejected", "score": None,
            "detail": f"gate exited {rc}", "failures": [], "judge_status": "not judged"}


def _run_one(variant: sweep.Variant, manifest: dict, provider, workdir: Path,
             result: dict, verbose: bool, judge_timeout: int,
             lock: threading.Lock | None = None) -> None:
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
    jrep = (prov.judge_with(provider, manifest, imgs, timeout=judge_timeout) if imgs
            else {"status": "FAIL", "checks": [], "error": "no render to judge"})
    spend_delta = len(manifest.get("judge_questions") or [])
    passed, total, failures = score_variant(jrep)
    variant.status, variant.score, variant.judge = "judged", passed, jrep
    rec = _record(variant, passed, total, failures, _structural(verdict), 0, jrep)
    rec["quality_score"] = quality_score(verdict, passed, total)
    if lock is not None:
        with lock:
            result["judge"]["spend"] += spend_delta
            result["variants"].append(rec)
    else:
        result["judge"]["spend"] += spend_delta
        result["variants"].append(rec)
    if verbose:
        print(f"[{result['recipe']}] {variant.name}: {passed}/{total} "
              f"(quality {rec['quality_score']}, judge {jrep.get('status')}) — "
              f"{'; '.join(f['id'] for f in failures) or 'clean'}", flush=True)


def _record(variant, passed, total, failures, structural, rc, jrep=None) -> dict:
    return {"name": variant.name, "origin": variant.origin, "changes": list(variant.changes),
            "status": variant.status, "score": passed, "total": total,
            "ab_wins": 0, "quality_score": 0.0,
            "failures": failures, "judge_status": (jrep or {}).get("status", "not judged"),
            "exports": [p.name for p in variant_exports(variant.recipe_dir / "out")]
            if (variant.recipe_dir / "out").exists() else [],
            "structural": structural, "detail": variant.detail}


def _grid_round(rdir: Path, workdir: Path, max_variants: int, tried: set[str],
                grid: bool = False):
    single = sweep.build_variants(rdir, workdir / "variants", max_variants=max_variants,
                                  grid=False, skip=tried)
    if single or not grid:
        return single
    # Once single-axis values are exhausted, explore pairwise/multi-axis combinations.
    return sweep.build_variants(rdir, workdir / "variants", max_variants=max_variants,
                                grid=True, skip=tried)


def _script_for_variant(rdir: Path, workdir: Path, manifest: dict, name: str) -> str:
    script_name = manifest.get("script", "pack.bd")
    if name != "base":
        vpath = workdir / "variants" / name / script_name
        if vpath.exists():
            return vpath.read_text(encoding="utf-8")
    spath = rdir / script_name
    return spath.read_text(encoding="utf-8") if spath.exists() else ""


def _llm_variants(rdir: Path, workdir: Path, manifest: dict, failures: list[dict],
                  max_new: int, skip: set[str], notes: list[str],
                  providers_path: Path | None = None,
                  base_text_override: str | None = None,
                  verbose: bool = True, workers: int = 1) -> list[sweep.Variant]:
    models = prov.text_models("text", providers_path=providers_path)
    if not models:
        return []
    base_text = base_text_override or rdir.joinpath(manifest.get("script", "pack.bd")).read_text(encoding="utf-8")
    out: list[sweep.Variant] = []
    n_tries = max(1, max_new)

    def _propose_one(i: int) -> tuple[int, str, str | None, str]:
        # A failed model costs one call, not the round: rotate to the next model.
        model = models[i % len(models)]
        _log(verbose, f"[{manifest.get('id')}] proposing LLM rewrite {i + 1}/{n_tries} via {model.model}...")
        script, why = rw.propose(base_text, manifest, failures, model, notes=notes)
        return i, model.model, script, why

    pool_size = min(max(1, int(workers)), n_tries)
    if pool_size <= 1:
        proposals = [_propose_one(i) for i in range(n_tries)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_size) as pool:
            proposals = list(pool.map(_propose_one, range(n_tries)))

    for i, model_id, script, why in proposals:
        if script is None:
            print(f"[{manifest.get('id')}] rewrite declined by {model_id}: {why}", flush=True)
            continue
        name = f"llm_{_short(model_id)}_{i}"
        if name in skip:
            continue
        out += sweep.build_variants(
            rdir, workdir / "variants", max_variants=1, include_axes=False,
            rewrites=[(name, script, [f"rewrite by {model_id}"])], skip=set())
    return out


def _repair_llm(rdir: Path, workdir: Path, manifest: dict, failures: list[dict],
                rejected: sweep.Variant, skip: set[str],
                notes: list[str], providers_path: Path | None = None) -> sweep.Variant | None:
    """Re-prompt the model with the engine's error about the script it just wrote."""
    models = prov.text_models("text", providers_path=providers_path)
    if not models:
        return None
    offending = sweep.read_variant_script(rejected, manifest)
    name = f"{rejected.name}_fix"
    if name in skip:
        return None
    for i in range(len(models)):
        model = models[i % len(models)]
        script, why = rw.propose(offending, manifest, failures, model, notes=notes,
                                 repair_error=rejected.detail)
        if script is None:
            continue
        written = sweep.build_variants(
            rdir, workdir / "variants", max_variants=1, include_axes=False,
            rewrites=[(name, script, [f"repair of {rejected.name} by {model.model}"])],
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
    return {"name": v["name"], "score": v.get("score"), "total": v.get("total"),
            "status": v.get("status"), "detail": v.get("detail", ""),
            "failures": v.get("failures") or []}


# ----------------------------------------------------------------------- publish


def publish(result: dict, dest: Path, workdir: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (dest / "report.md").write_text(render_markdown(result), encoding="utf-8")
    winner = result.get("winner") or "base"
    src = workdir / "variants" / winner
    if src.exists():
        best = dest / "best"
        best.mkdir(parents=True, exist_ok=True)
        for p in sorted(src.iterdir()):
            if p.is_file() and p.name != "verdict.json":
                shutil.copy2(p, best / p.name)
        src_out = src / "out"
        if src_out.is_dir():
            for p in sorted(src_out.iterdir()):
                if p.is_file() and p.name != "verdict.json":
                    shutil.copy2(p, best / p.name)
        (best / "variant.name").write_text(winner + "\n", encoding="utf-8")
    return dest


def render_markdown(result: dict) -> str:
    lines = [f"# Improve loop — {result['recipe']}", ""]
    j = result.get("judge", {})
    prov_line = (f"judge: `{j['provider']['id']}` ({j['provider']['model']}) "
                 f"— {j.get('spend')} judge questions"
                 if j.get("provider") else "judge: no provider answered the canary (advisory-only)")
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
            ab = f" (+A/B)" if v.get("ab_wins") else ""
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
    lines += ["Rejected variants carry their engine error in the table above and in "
              "`report.json`; every artifact was produced on a GitHub runner.", ""]
    return "\n".join(lines)


def run_castle(workdir: Path, *, providers_path: Path | None = None,
               lessons: str = "", judge_timeout: int = 180,
               verbose: bool = True) -> dict:
    """The skill benchmark: author a castle, gate it (with repair retry), measure it, judge it."""
    import castle

    models = prov.text_models("text", providers_path=providers_path)
    if not models:
        return {"status": "no_model", "score": 0, "lessons": []}

    script = None
    why = "no model produced a script"
    author_model = models[0]
    for m in models:
        script, why = castle.author(m, lessons=lessons)
        if script is not None:
            author_model = m
            break
    if script is None:
        return {"status": "no_script", "why": why, "score": 0, "lessons": []}

    attempt_dir = workdir / "castle"
    castle.make_recipe(attempt_dir, script, "castle/v1")
    out = attempt_dir / "out"
    rc, verdict, _ = run_gate(attempt_dir, out, out / "verdict.json")

    if rc not in (0, 3):
        err = "; ".join(map(str, verdict.get("problems") or [f"gate exit {rc}"]))
        repaired, _ = castle.author(author_model, lessons=lessons, repair_error=err)
        if repaired is not None:
            castle.make_recipe(attempt_dir, repaired, "castle/v1")
            rc, verdict, _ = run_gate(attempt_dir, out, out / "verdict.json")

    result: dict = {"status": "judged", "script": True, "gate": verdict,
                    "score": 0, "parts": [], "judge": {}, "godot": {}}
    if rc not in (0, 3):
        result["status"] = "rejected"
        result["score"] = 0
        result["parts"] = []
        if verbose:
            print(f"[castle] REJECTED by the gate: {verdict.get('problems')}")
        return _finish_castle(result, verdict, {}, {})

    glb = next((p for p in out.glob("*.glb") if ".godot.glb" not in p.name
                and ".unity.glb" not in p.name and ".ue.glb" not in p.name), None)
    imgs = (castle.views(glb, out / "webviews") if glb else None) or renders_of(out)
    manifest = yaml.safe_load((attempt_dir / "manifest.yml").read_text(encoding="utf-8"))
    provider, probes = (prov.choose_judge(manifest, imgs[0], timeout=judge_timeout,
                                          providers_path=providers_path)
                        if imgs else (None, []))
    jrep = (prov.judge_with(provider, manifest, imgs, timeout=judge_timeout)
            if provider is not None and imgs else
            {"status": "not judged", "checks": [], "reason": "no render or no provider"})
    godot_measure = castle.measure_godot(glb, workdir / "godot-project") if glb else {}
    result["judge"] = jrep
    result["godot"] = godot_measure
    result["views"] = [p.name for p in imgs]
    result["provider"] = {"id": provider.id} if provider else None
    result["probes"] = probes
    return _finish_castle(result, verdict, godot_measure, jrep)


def manifest_glb(out: Path) -> dict:
    """The manifest the gate just used, so the judge asks the castle's questions."""
    import yaml

    manifest = (out.parent / "manifest.yml")
    if manifest.exists():
        return yaml.safe_load(manifest.read_text(encoding="utf-8"))
    return {"judge_questions": [], "judge_canary": None}


def _finish_castle(result: dict, verdict: dict, godot: dict, judge: dict) -> dict:
    import castle

    parts = (verdict.get("glb") or {}).get("meshes") or 0
    gate_view = {"status": verdict.get("status"), "problems": verdict.get("problems"),
                 "parts": parts, "meshes": parts}
    score, breakdown = castle.score(gate_view, godot, judge)
    result["score"] = score
    result["breakdown"] = breakdown
    result["parts"] = _castle_parts(godot, parts)
    result["lessons"] = castle.lesson(result["gate"], judge, godot, score)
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
                    help="recipe id, e.g. biped/v2 (repeatable)")
    ap.add_argument("--workdir", default="improve-run",
                    help="scratch dir for variant recipes (inside it, everything is kept)")
    ap.add_argument("--publish", default="improve-out",
                    help="where the ranked reports and best exports go")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-variants", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3,
                    help="parallel variant workers per round (default: 3)")
    ap.add_argument("--max-rpm", type=float, default=36.0,
                    help="max remote NVIDIA NIM HTTP requests per 60s (default: 36)")
    ap.add_argument("--judge-timeout", type=int, default=180)
    ap.add_argument("--providers", help="providers.yml override (job-scoped rung lists)")
    ap.add_argument("--lessons", help="lessons text to seed the castle authoring prompt")
    ap.add_argument("--castle", action="store_true",
                    help="also run the castle skill benchmark")
    ap.add_argument("--castle-out", help="write the castle report JSON here")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    _configure_live_io()
    judge_vision.configure_rate_limit(args.max_rpm)
    workdir = Path(args.workdir).resolve()
    publish_dir = Path(args.publish).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    providers_path = Path(args.providers) if args.providers else None

    overall = 0
    for rid in args.recipe:
        try:
            result = improve_recipe(rid, workdir / rid.replace("/", "_"),
                                    rounds=args.rounds, max_variants=args.max_variants,
                                    verbose=not args.quiet, judge_timeout=args.judge_timeout,
                                    providers_path=providers_path, workers=args.workers)
        except Exception as e:  # noqa: BLE001 — one recipe's failure must not sink the run
            result = {"recipe": rid, "error": f"{type(e).__name__}: {e}",
                      "variants": [], "winner": None, "promoted": False,
                      "judge": {"provider": None, "probes": [], "spend": 0}}
            print(f"[{rid}] FAILED: {result['error']}")
        publish(result, publish_dir / rid.replace("/", "_"), workdir / rid.replace("/", "_"))
        if not args.quiet:
            print(f"[{rid}] published (winner={result.get('winner')}, "
                  f"promoted={result.get('promoted')})")
        if result.get("error"):
            overall = max(overall, 1)
        elif result.get("judge", {}).get("provider") is None:
            overall = max(overall, 2)
        elif not result.get("promoted"):
            overall = max(overall, 4)

    if args.castle:
        lessons = Path(args.lessons).read_text(encoding="utf-8") if args.lessons else ""
        cdir = publish_dir / "castle"
        cdir.mkdir(parents=True, exist_ok=True)
        castle_result = run_castle(workdir, providers_path=providers_path, lessons=lessons,
                                   judge_timeout=args.judge_timeout, verbose=not args.quiet)
        (cdir / "report.json").write_text(json.dumps(castle_result, indent=2), encoding="utf-8")
        if args.castle_out:
            Path(args.castle_out).write_text(json.dumps(castle_result, indent=2),
                                             encoding="utf-8")
        if not args.quiet:
            print(f"[castle] score {castle_result.get('score')}/100 — "
                  f"{'; '.join(castle_result.get('parts') or [])}")
    return overall


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))