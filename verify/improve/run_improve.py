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
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml  # noqa: E402

import decide  # noqa: E402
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
    pngs = [p for p in outdir.iterdir() if p.suffix == ".png"]
    return sorted(pngs, key=lambda p: ("contact" not in p.name, p.name))


def score_variant(jrep: dict) -> tuple[int, int, list[dict]]:
    """(passed, total, failures). The canary is trust infrastructure, not score."""
    checks = [c for c in jrep.get("checks", []) if not c.get("canary")]
    failures = [c for c in checks if not c.get("ok")]
    return len(checks) - len(failures), len(checks), failures


# ---------------------------------------------------------------------- the loop


def improve_recipe(recipe_id: str, workdir: Path, *, rounds: int, max_variants: int,
                   verbose: bool = True, judge_timeout: int = 180,
                   providers_path: Path | None = None) -> dict:
    kind, _, version = recipe_id.partition("/")
    rdir = recipe_dir(recipe_id)
    manifest = yaml.safe_load((rdir / "manifest.yml").read_text(encoding="utf-8"))
    base_text = rdir.joinpath(manifest.get("script", f"{version}.bd")).read_text(encoding="utf-8")

    result: dict = {"recipe": recipe_id, "variants": [], "rounds_run": 0,
                    "judge": {"provider": None, "probes": [], "spend": 0},
                    "winner": None, "promoted": False}

    # Round 0: judge the shipped pack first, both to give the report a reference
    # and because its failures are the only feedback a rewrite can act on.
    base_out = workdir / "variants" / "base"
    rc, verdict, _ = run_gate(rdir, base_out, base_out / "verdict.json")
    if rc not in (0, 3):
        result["error"] = f"shipped pack no longer passes the gate: {verdict.get('problems')}"
        result["variants"].append(_base_record("base", rc, verdict))
        return result

    provider = None
    probes: list[dict] = []
    imgs = renders_of(base_out)
    if imgs:
        provider, probes = prov.choose_judge(manifest, imgs[0], timeout=judge_timeout,
                                             providers_path=providers_path)
    result["judge"]["probes"] = probes
    base_judge = {"status": "not judged", "checks": []}
    if provider is not None:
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
            "judge_status": base_judge.get("status"), "exports": [p.name for p in variant_exports(base_out)],
            "structural": _structural(verdict)}
    result["variants"].append(base)
    if verbose:
        print(f"[{recipe_id}] base score {passed}/{total} "
              f"(judge {base_judge.get('status')}) via {provider.id if provider else 'no provider'}")

    if provider is None:
        result["note"] = "nothing judged — no judge provider answered the canary"
        return result

    tried: set[str] = {"base"}
    best_score = passed or 0
    best_name = "base"
    for round_no in range(1, rounds + 1):
        result["rounds_run"] = round_no
        candidates = _grid_round(rdir, workdir, max_variants, tried,
                                 only_first=(round_no == 1))

        # One LLM rewrite per round, seeded with the failures that actually failed.
        llm = _llm_variants(rdir, workdir, manifest, base_failures if round_no == 1 else
                            _failures_for(result["variants"], best_name),
                            max_new=2, skip=tried, notes=[], providers_path=providers_path)
        candidates += llm

        if not candidates:
            if verbose:
                print(f"[{recipe_id}] round {round_no}: no new candidates")
            break

        for v in candidates:
            tried.add(v.name)
            _run_one(v, manifest, provider, workdir, result, verbose, judge_timeout)
            if v.score is not None and v.score > best_score:
                best_score, best_name = v.score, v.name
            # One repair retry: feed the engine's own error back to the model that
            # wrote the rejected variant. The judge is never involved.
            if v.origin == "llm" and v.status == "rejected":
                fixed = _repair_llm(rdir, workdir, manifest,
                                    _failures_for(result["variants"], best_name),
                                    v, tried, notes, providers_path)
                if fixed is not None:
                    tried.add(fixed.name)
                    _run_one(fixed, manifest, provider, workdir, result, verbose, judge_timeout)
                    if fixed.score is not None and fixed.score > best_score:
                        best_score, best_name = fixed.score, fixed.name

        if verbose:
            print(f"[{recipe_id}] round {round_no}: best {best_name} at {best_score}/{total}")

        if round_no == rounds:
            break
        models = prov.text_models("decider", index=round_no, providers_path=providers_path)
        if not models:
            result["decider"] = decide.EMPTY
            continue
        triage = decide.triage([_decider_view(v) for v in result["variants"]],
                               models[0], round_no=round_no, max_rounds=rounds)
        result["decider"] = triage
        if verbose:
            print(f"[{recipe_id}] decider: continue={triage['continue']} "
                  f"{triage['rationale'][:120]}")
        if not triage["continue"]:
            break

    # ---- rank and pick the winner -------------------------------------------
    ranked = sorted(
        (v for v in result["variants"] if v.get("score") is not None),
        key=lambda v: (-v["score"], len(v.get("failures") or []), v["name"] != "base"))
    result["ranking"] = [v["name"] for v in ranked]
    if ranked and ranked[0]["name"] != "base":
        result["promoted"] = True
        result["winner"] = ranked[0]["name"]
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
             result: dict, verbose: bool, judge_timeout: int) -> None:
    out = variant.recipe_dir / "out"
    rc, verdict, secs = run_gate(variant.recipe_dir, out, out / "verdict.json")
    if rc != 0:
        variant.status = "rejected"
        variant.detail = (f"gate failed in {secs:.0f}s: "
                          + "; ".join(map(str, (verdict.get("problems") or [f"exit {rc}"])[:2]))
                          [:300])
        if verbose:
            print(f"[{result['recipe']}] {variant.name}: REJECTED — {variant.detail[:120]}")
        result["variants"].append(_record(variant, None, None, {}, _structural(verdict), rc))
        return
    imgs = renders_of(out)
    jrep = (prov.judge_with(provider, manifest, imgs, timeout=judge_timeout) if imgs
            else {"status": "FAIL", "checks": [], "error": "no render to judge"})
    result["judge"]["spend"] += len(manifest.get("judge_questions") or [])
    passed, total, failures = score_variant(jrep)
    variant.status, variant.score, variant.judge = "judged", passed, jrep
    result["variants"].append(_record(variant, passed, total, failures, _structural(verdict), 0,
                                      jrep))
    if verbose:
        print(f"[{result['recipe']}] {variant.name}: {passed}/{total} "
              f"(judge {jrep.get('status')}) — {'; '.join(f['id'] for f in failures) or 'clean'}")


def _record(variant, passed, total, failures, structural, rc, jrep=None) -> dict:
    return {"name": variant.name, "origin": variant.origin, "changes": list(variant.changes),
            "status": variant.status, "score": passed, "total": total,
            "failures": failures, "judge_status": (jrep or {}).get("status", "not judged"),
            "exports": [p.name for p in variant_exports(variant.recipe_dir / "out")]
            if (variant.recipe_dir / "out").exists() else [],
            "structural": structural, "detail": variant.detail}


def _grid_round(rdir: Path, workdir: Path, max_variants: int, tried: set[str],
                only_first: bool):
    if not only_first:
        return []
    return sweep.build_variants(rdir, workdir / "variants", max_variants=max_variants, skip=tried)


def _llm_variants(rdir: Path, workdir: Path, manifest: dict, failures: list[dict],
                  max_new: int, skip: set[str], notes: list[str],
                  providers_path: Path | None = None) -> list[sweep.Variant]:
    models = prov.text_models("text", providers_path=providers_path)
    if not models:
        return []
    base_text = rdir.joinpath(manifest.get("script", "pack.bd")).read_text(encoding="utf-8")
    out: list[sweep.Variant] = []
    for i in range(max(1, max_new)):
        # A failed model costs one call, not the round: rotate to the next model.
        model = models[i % len(models)]
        script, why = rw.propose(base_text, manifest, failures, model, notes=notes)
        if script is None:
            print(f"[{manifest.get('id')}] rewrite declined by {model.model}: {why}")
            continue
        name = f"llm_{_short(model.model)}_{i}"
        if name in skip:
            continue
        out += sweep.build_variants(
            rdir, workdir / "variants", max_variants=1, include_axes=False,
            rewrites=[(name, script, [f"rewrite by {model.model}"])], skip=set())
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
        (best / "variant.name").write_text(winner + "\n", encoding="utf-8")
    return dest


def render_markdown(result: dict) -> str:
    lines = [f"# Improve loop — {result['recipe']}", ""]
    j = result.get("judge", {})
    prov_line = (f"judge: `{j['provider']['id']}` ({j['provider']['model']}) "
                 f"— {j.get('spend')} judge questions"
                 if j.get("provider") else "judge: no provider answered the canary (advisory-only)")
    lines += [prov_line, ""]
    variants = sorted(result["variants"], key=lambda v: (v.get("score") is None,
                                                        -(v.get("score") or 0),
                                                        len(v.get("failures") or [])))
    lines += ["| variant | origin | score | judge | notes |", "|---|---|---|---|---|"]
    for v in variants:
        score = f"{v['score']}/{v['total']}" if v.get("score") is not None else "—"
        fails = ", ".join(f.get("id", "?") for f in v.get("failures") or []) or "—"
        lines.append(f"| {v['name']} | {v['origin']} | {score} | "
                     f"{v.get('judge_status', '—')} | {fails} |")
    lines.append("")
    if result.get("promoted"):
        lines += [f"**Promote: `{result['winner']}`** — "
                  f"{len([v for v in result['variants'] if v['name'] == result['winner']])} "
                  "variant(s) scored better than the shipped pack.", ""]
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
    """The skill benchmark: author a castle, gate it, measure it, judge it."""
    import castle

    models = prov.text_models("text", providers_path=providers_path)
    if not models:
        return {"status": "no_model", "score": 0, "lessons": []}
    script, why = castle.author(models[0], lessons=lessons)
    if script is None:
        return {"status": "no_script", "why": why, "score": 0, "lessons": []}

    attempt_dir = workdir / "castle"
    castle.make_recipe(attempt_dir, script, "castle/v1")
    out = attempt_dir / "out"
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
    ap.add_argument("--judge-timeout", type=int, default=180)
    ap.add_argument("--providers", help="providers.yml override (job-scoped rung lists)")
    ap.add_argument("--lessons", help="lessons text to seed the castle authoring prompt")
    ap.add_argument("--castle", action="store_true",
                    help="also run the castle skill benchmark")
    ap.add_argument("--castle-out", help="write the castle report JSON here")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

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
                                    providers_path=providers_path)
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