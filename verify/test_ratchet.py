#!/usr/bin/env python3
"""Regression tests for the improve-loop ratchet (hermetic: no API key, no engine binary).

User-visible bug: a run's best quality could DROP between rounds (best 39 -> 34), and an
asset whose best was below the promotion floor was thrown away, so the next run started from
scratch and could never build on its own progress. These tests pin the fixes:

* the running-best comparator ranks by quality with a margin, so the tracked best never drops
  and a lucky one-question judge swing cannot displace a higher-quality variant;
* every candidate's quality uses the SAME formula as the base (no free win from skipping the
  craftsmanship critique);
* a variant that beats its base but is below the floor is saved as a work-in-progress
  checkpoint, `publish()` writes a resumable recipe tree, and `wip_checkpoint.py` decides what
  the `wip/<asset>` branch holds across runs;
* the workflow resumes the scaffold from that branch and can be forced to start over.

Run: python3 verify/test_ratchet.py     Exit 0 = all tests pass.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "improve"))
sys.path.insert(0, str(HERE))

import run_improve as ri  # noqa: E402
import wip_checkpoint as wip  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {name}")
    else:
        print(f"FAIL {name}: {detail}")
        FAILS.append(name)


# --------------------------------------------------------------------------- comparator
def test_running_best_comparator() -> None:
    # The reported bug: more judge passes but LOWER quality must not replace a 39.
    check("lucky pass-count swing with lower quality does not displace the best",
          not ri.beats_running_best(34.0, 5, 39.0, 4))
    check("a genuinely better candidate replaces the best",
          ri.beats_running_best(41.0, 5, 39.0, 4))
    check("within the noise margin is not an improvement",
          not ri.beats_running_best(39.3, 5, 39.0, 4))
    check("a pass-count drop needs a clearly larger quality jump",
          not ri.beats_running_best(40.0, 3, 39.0, 4) and ri.beats_running_best(43.0, 3, 39.0, 4))
    check("verified focus-part gain may take over at equal quality, never lower",
          ri.beats_running_best(39.0, 4, 39.0, 4, focus_gain=True)
          and not ri.beats_running_best(38.9, 4, 39.0, 4, focus_gain=True))
    # Property: following the comparator over any sequence never lowers the tracked best.
    import random
    rng = random.Random(7)
    best_q, best_s = 39.0, 4
    hist = [best_q]
    for _ in range(500):
        q, s = rng.uniform(20, 60), rng.randint(1, 7)
        if ri.beats_running_best(q, s, best_q, best_s, focus_gain=rng.random() < 0.3):
            best_q, best_s = max(best_q, q), s
        hist.append(best_q)
    check("tracked best quality is monotonic non-decreasing over 500 random candidates",
          all(b >= a for a, b in zip(hist, hist[1:])))


# --------------------------------------------------------------------------- quality formula
def test_quality_is_comparable_across_critique_skips() -> None:
    """A candidate that skipped the critique must be scored like the base, not on a different formula."""
    tmp = Path(tempfile.mkdtemp())
    verdict = {"status": "PASS", "glb": {"meshes": 24, "anim_channel_count": 120, "prim_vertex_counts": [2000]}}
    base_defects = [{"severity": "major", "part": "helmet", "issue": "flat", "source": "vlm"},
                    {"severity": "minor", "part": "cape", "issue": "plain", "source": "vlm"}]
    base_q = ri.quality_score(verdict, 3, 7, craftsmanship_score=60.0, defects=base_defects, silhouette_match=70.0)
    base_rec = {"name": "base", "score": 5, "total": 7, "craftsmanship_score": 60.0,
                "visual_defects": base_defects, "silhouette_match": 70.0, "quality_score": base_q}
    result = {"recipe": "t/v1", "variants": [base_rec], "judge": {"spend": 0}}

    class P:  # provider stand-in
        id = "fake"
        model = "fake-model"
        base_url = "http://127.0.0.1:1/v1"

    class V:  # sweep.Variant stand-in: a grid variant that passes FEWER questions than base
        name = "grid_x"
        origin = "grid"
        status = "pending"
        score = None
        judge = None
        detail = ""
        changes: list = []
        recipe_dir = tmp / "grid_x"

    (V.recipe_dir / "out").mkdir(parents=True)

    saved = (ri.run_gate, ri.renders_of, ri.prov.judge_with, ri.score_variant,
             ri._blueprint_audit_defects, ri._score_suggestions, ri.prov.critique_with)
    critiqued = {"n": 0}
    try:
        ri.run_gate = lambda *a, **k: (0, verdict, 1.0)
        ri.renders_of = lambda out: [tmp / "x.png"]
        ri.prov.judge_with = lambda *a, **k: {"status": "PASS", "checks": [{"id": "q"}]}
        ri.score_variant = lambda rep: (3, 7, [])
        ri._blueprint_audit_defects = lambda *a, **k: []
        ri._score_suggestions = lambda *a, **k: []

        def _crit(*a, **k):
            critiqued["n"] += 1
            return {"craftsmanship_score": 95.0, "defects": []}
        ri.prov.critique_with = _crit
        ri._run_one(V, {"judge_questions": [{}] * 7}, P(), tmp, result, False, 60, part_names=["a"])
    finally:
        (ri.run_gate, ri.renders_of, ri.prov.judge_with, ri.score_variant,
         ri._blueprint_audit_defects, ri._score_suggestions, ri.prov.critique_with) = saved

    rec = next(v for v in result["variants"] if v["name"] == "grid_x")
    check("candidate below the base pass count skips the critique", critiqued["n"] == 0)
    check("skipped critique is marked as imputed from the base", rec.get("craft_imputed") is True)
    check("imputed candidate with the same pass count as base scores EXACTLY the base quality",
          abs(rec["quality_score"] - base_q) < 1e-6,
          f"cand={rec['quality_score']} base={base_q}")
    check("judge provider is recorded per variant", rec.get("judge_id") == "fake")


# --------------------------------------------------------------------------- publish + planner
def _make_variant_tree(root: Path) -> None:
    (root / "out").mkdir(parents=True)
    (root / "out" / "witch.glb").write_bytes(b"glb")
    (root / "out" / "verdict.json").write_text("{}")
    (root / "verdict.json").write_text("{}")
    (root / "manifest.yml").write_text("id: witch/v1\npipeline_mode: direct_mesh\nmesh_blueprint: blueprint.yml\n")
    (root / "blueprint.yml").write_text("version: 1\nasset: witch\nparts: []\n")


def test_publish_writes_resumable_checkpoint() -> None:
    tmp = Path(tempfile.mkdtemp())
    workdir, dest = tmp / "work", tmp / "pub"
    _make_variant_tree(workdir / "variants" / "llm_r3_a_0")
    _make_variant_tree(workdir / "variants" / "base")
    ledger = {"hat": {"score": 80.0, "locked": False}}
    result = {
        "recipe": "witch/v1", "winner": "base", "promoted": False, "judge": {}, "ranking": [],
        "variants": [{"name": "llm_r3_a_0", "origin": "llm", "score": 4, "total": 7, "quality_score": 44.0,
                      "judge_status": "PASS", "failures": [], "status": "judged", "part_ledger": ledger}],
        "checkpoint": {"variant": "llm_r3_a_0", "quality_score": 44.0, "base_quality": 39.0},
    }
    ri.publish(result, dest, workdir)
    ck = dest / "checkpoint"
    check("checkpoint tree holds the manifest and sources",
          (ck / "manifest.yml").is_file() and (ck / "blueprint.yml").is_file())
    check("checkpoint tree excludes build output", not (ck / "out").exists() and not (ck / "verdict.json").exists())
    check("checkpoint tree carries the part ledger so locks survive",
          (ck / ri.part_climb.LEDGER_FILENAME).is_file())
    check("checkpoint.json is written", json.loads((dest / "checkpoint.json").read_text())["variant"] == "llm_r3_a_0")
    # No checkpoint -> no checkpoint artefacts.
    dest2 = tmp / "pub2"
    ri.publish({"recipe": "witch/v1", "winner": "base", "promoted": False, "judge": {}, "variants": []},
               dest2, workdir)
    check("no checkpoint key -> nothing written", not (dest2 / "checkpoint").exists())


def test_wip_planner() -> None:
    check("checkpoint beats everything", wip.plan_checkpoint(
        {"checkpoint": {"variant": "v", "quality_score": 44, "base_quality": 39}}, True, {"quality": 50})["save"])
    check("first time without a checkpoint keeps the scaffold",
          wip.plan_checkpoint({"base_quality": 31.0}, False, None) ==
          {"save": True, "source": "scaffolded", "quality": 31.0,
           "reason": "first checkpoint: keep the scaffolded recipe so the scaffold is not lost"})
    check("resumed run with no verified improvement never overwrites the checkpoint",
          not wip.plan_checkpoint({"base_quality": 90.0}, False, {"quality": 40})["save"])
    check("missing report on first run still saves the scaffold",
          wip.plan_checkpoint(None, False, None)["save"])
    check("checkpoint without a tree falls back safely",
          wip.plan_checkpoint({"checkpoint": {"variant": "v"}}, False, {"quality": 1})["save"] is False)


def test_wip_build_tree_and_history() -> None:
    tmp = Path(tempfile.mkdtemp())
    imp = tmp / "improve-out" / "witch_v1"
    _make_variant_tree(imp / "checkpoint")
    (imp / "report.json").write_text(json.dumps(
        {"checkpoint": {"variant": "llm_r2", "quality_score": 44.0, "base_quality": 39.0}, "base_quality": 39.0}))
    stage = tmp / "_scaffolded_stage"
    _make_variant_tree(stage)
    out = tmp / "_wip_tree"
    plan = wip.build_checkpoint("witch/v1", tmp / "improve-out", stage, None, out, run_id="9", run_number="274")
    meta = json.loads((out / "wip.json").read_text())
    check("saves the improved checkpoint tree under recipes/<id>",
          plan["save"] and (out / "recipes" / "witch" / "v1" / "manifest.yml").is_file()
          and not (out / "recipes" / "witch" / "v1" / "out").exists())
    check("wip.json records quality and history", meta["quality"] == 44.0 and len(meta["history"]) == 1)

    # Next run resumed from it and found a further improvement -> history grows, newest quality wins.
    (imp / "report.json").write_text(json.dumps(
        {"checkpoint": {"variant": "llm_r5", "quality_score": 52.0, "base_quality": 44.0}, "base_quality": 44.0}))
    out2 = tmp / "_wip_tree2"
    wip.build_checkpoint("witch/v1", tmp / "improve-out", stage, out / "wip.json", out2, run_id="10", run_number="275")
    meta2 = json.loads((out2 / "wip.json").read_text())
    check("history accumulates across runs", [h["run_number"] for h in meta2["history"]] == ["274", "275"]
          and meta2["quality"] == 52.0)

    # Resumed run that found nothing better must not touch the branch.
    (imp / "report.json").write_text(json.dumps({"base_quality": 52.0}))
    shutil_rm = __import__("shutil").rmtree
    shutil_rm(imp / "checkpoint")
    out3 = tmp / "_wip_tree3"
    plan3 = wip.build_checkpoint("witch/v1", tmp / "improve-out", stage, out2 / "wip.json", out3, run_id="11")
    check("no improvement -> nothing written", (not plan3["save"]) and not out3.exists())


# --------------------------------------------------------------------------- full loop (stubbed gate + judge)
def _run_loop_scenario(judge_calls: dict, craft: dict) -> dict:
    """Run the REAL improve_recipe with a stubbed engine gate and judge.

    judge_calls: variant name -> [pass count on 1st judge call, on 2nd (re-judge) call], out of 7.
    craft:       variant name -> craftsmanship score returned by the critique.
    """
    import shutil

    import yaml
    from sweep import Variant

    tmp = Path(tempfile.mkdtemp())
    recipes = tmp / "recipes"
    rdir = recipes / "witch" / "v1"
    rdir.mkdir(parents=True)
    (rdir / "manifest.yml").write_text(yaml.safe_dump({
        "id": "witch/v1", "pipeline_mode": "direct_mesh", "mesh_blueprint": "blueprint.yml",
        "judge_questions": [{"id": f"q{i}", "question": f"question {i}"} for i in range(7)]}))
    (rdir / "blueprint.yml").write_text("version: 1\nasset: {name: witch}\nparts: []\n")
    workdir = tmp / "work"
    verdict = {"status": "PASS", "glb": {"meshes": 24, "anim_channel_count": 100, "prim_vertex_counts": [2000]}}
    seen: dict[str, int] = {}

    class P:
        id, model, endpoint = "fake", "fake-model", "fake://judge"
        base_url = "http://127.0.0.1:1/v1"

    def name_of(imgs):
        # .../variants/<name>[/out]/r.png  (the base gate writes straight into variants/base)
        for p in Path(imgs[0]).parents:
            if p.parent.name == "variants":
                return p.name
        raise AssertionError(f"render outside variants/: {imgs[0]}")

    def fake_gate(recipe_dir, outdir, report):
        Path(outdir).mkdir(parents=True, exist_ok=True)
        return 0, dict(verdict), 0.1

    def fake_judge(provider, manifest, imgs, timeout=0):
        n = name_of(imgs)
        k = seen[n] = seen.get(n, 0) + 1
        if judge_calls[n][min(k, len(judge_calls[n])) - 1] is None:   # judge gave no result
            return {"status": "INCONCLUSIVE", "checks": []}
        return {"status": "PASS", "checks": [{"id": "q"}], "_p": judge_calls[n][min(k, len(judge_calls[n])) - 1]}

    def fake_crit(provider, manifest, imgs, timeout=0, part_names=None):
        return {"craftsmanship_score": craft[name_of(imgs)], "defects": [], "image": True,
                "aesthetic_score": 4, "guidance": [], "part_scores": {}, "silhouette_match": 80.0}

    def fake_grid(rd, wd, cap, tried, grid=False, base_text_override=None, mesh_text_override=None, mesh_unlocked=False, **_kw):
        out = []
        for nm in ("g1", "g2"):
            if nm in tried:
                continue
            vd = Path(wd) / "variants" / nm
            shutil.copytree(rd, vd, dirs_exist_ok=True)
            (vd / "blueprint.yml").write_text(f"# changed by {nm}\nversion: 1\nasset: {{name: witch}}\nparts: []\n")
            out.append(Variant(name=nm, recipe_dir=vd, origin="grid", changes=[f"{nm}:tweak"]))
        return out

    patches = {
        "RECIPES": recipes, "run_gate": fake_gate, "renders_of": lambda o: [Path(o) / "r.png"],
        "score_variant": lambda rep: (rep["_p"], 7, []), "_grid_round": fake_grid,
        "_llm_variants": lambda *a, **k: [], "_blueprint_audit_defects": lambda *a, **k: [],
        "_score_suggestions": lambda *a, **k: [], "_compare_candidate_visual_diff": lambda *a, **k: None,
    }
    prov_patches = {
        "choose_judge": lambda *a, **k: (P(), []), "choose_secondary_judge": lambda *a, **k: (None, []),
        "judge_with": fake_judge, "critique_with": fake_crit, "text_models": lambda *a, **k: [],
    }
    saved = {k: getattr(ri, k) for k in patches}
    saved_p = {k: getattr(ri.prov, k) for k in prov_patches}
    try:
        for k, v in patches.items():
            setattr(ri, k, v)
        for k, v in prov_patches.items():
            setattr(ri.prov, k, v)
        result = ri.improve_recipe("witch/v1", workdir, rounds=2, max_variants=2, verbose=False)
        ri.publish(result, tmp / "pub", workdir)
        result["_pub"] = tmp / "pub"
        return result
    finally:
        for k, v in saved.items():
            setattr(ri, k, v)
        for k, v in saved_p.items():
            setattr(ri.prov, k, v)


def test_loop_saves_checkpoint_below_floor() -> None:
    # Base 3/7. g1 genuinely better (5/7 both judge passes, higher craft); g2 worse.
    r = _run_loop_scenario({"base": [3, 3], "g1": [5, 5], "g2": [2, 2]},
                           {"base": 40.0, "g1": 46.0, "g2": 30.0})
    ck = r.get("checkpoint")
    check("improved-but-below-floor variant becomes a checkpoint, not a promotion",
          bool(ck) and ck["variant"] == "g1" and not r.get("promoted"), f"checkpoint={ck} promoted={r.get('promoted')}")
    check("checkpoint is strictly better than this run's base",
          bool(ck) and ck["quality_score"] >= ck["base_quality"] + ri.CHECKPOINT_MIN_GAIN, str(ck))
    check("report records the base quality", isinstance(r.get("base_quality"), float))
    check("the checkpoint recipe tree is published and resumable",
          (r["_pub"] / "checkpoint" / "manifest.yml").is_file() and (r["_pub"] / "checkpoint" / "blueprint.yml").read_text().startswith("# changed by g1"))
    g2 = next(v for v in r["variants"] if v["name"] == "g2")
    check("a worse variant that skipped the critique inherits the base craft and cannot win",
          g2.get("craft_imputed") is True and g2["quality_score"] < next(v for v in r["variants"] if v["name"] == "base")["quality_score"])


def test_loop_rejects_lucky_draw() -> None:
    # g1 looks better on its first judge pass (5/7) but collapses on the re-judge (1/7) while the
    # base re-judges higher: the average says it is NOT better, so nothing is promoted or saved.
    r = _run_loop_scenario({"base": [3, 4], "g1": [5, 1], "g2": [2, 2]},
                           {"base": 40.0, "g1": 46.0, "g2": 30.0})
    check("a lucky first draw is not checkpointed", not r.get("checkpoint"), str(r.get("checkpoint")))
    check("a lucky first draw is not promoted", not r.get("promoted"))
    check("the report says why", "not confirmed" in str(r.get("note")), str(r.get("note")))


def test_lock_is_released_by_a_later_low_score() -> None:
    import part_climb as pc

    led = {"trunk": {"score": None, "locked": False}}
    led = pc.update_ledger(led, ["trunk"], {"part_scores": {"trunk": {"score": 99.5, "missing": ""}}}, {})
    check("a part locks at the threshold", led["trunk"]["locked"] is True, str(led["trunk"]))
    led = pc.update_ledger(led, ["trunk"], {"part_scores": {"trunk": {"score": 97.0, "missing": ""}}}, {})
    check("a small wobble below the threshold keeps the lock", led["trunk"]["locked"] is True, str(led["trunk"]))
    led = pc.update_ledger(led, ["trunk"], {"part_scores": {"trunk": {"score": 88.0, "missing": "bark"}}}, {})
    check("a later score clearly below the threshold releases the lock", led["trunk"]["locked"] is False, str(led["trunk"]))


def test_loop_does_not_confirm_without_a_result() -> None:
    # g1 looks better (5/7 vs 3/7) but every confirmation re-score comes back with no result.
    # Before the fix a failed re-judge skipped the veto; no result must never count as a pass.
    r = _run_loop_scenario({"base": [3, 3], "g1": [5, None], "g2": [2, 2]},
                           {"base": 40.0, "g1": 46.0, "g2": 30.0})
    check("a failed confirmation re-score blocks checkpoint and promotion",
          not r.get("checkpoint") and not r.get("promoted"), f"{r.get('checkpoint')} {r.get('promoted')}")
    check("the report says the re-score returned nothing", "no result" in str(r.get("note")), str(r.get("note")))


def test_confirm_gain_statistics() -> None:
    import random

    c = ri.confirm_gain([50.0, 50.0, 50.0], [40.0, 40.0, 40.0, 40.0], 0.0)
    check("a clear, repeatable gain is confirmed", c["ok"] and c["gain"] == 10.0 and c["noise_sd"] == 0.0, str(c))
    c = ri.confirm_gain([41.0, 39.0, 40.0], [40.0, 42.0, 38.0, 40.0], 0.3)
    check("a gain inside the judge noise is not confirmed", not c["ok"] and c["margin"] > c["gain"], str(c))
    check("an identical re-score cannot pass on the floor margin alone",
          not ri.confirm_gain([40.0, 40.0], [40.0, 40.0], 0.0)["ok"])
    check("one repeat is not enough to estimate noise", not ri.confirm_gain([50.0], [40.0, 40.0], 0.0)["ok"])
    # Independent check by simulation: winner truly EQUAL to the base, judge noise sd 5 points.
    # The selecting draw is excluded, so fresh draws are unbiased and at most ~5% should confirm.
    rng = random.Random(11)
    trials = 4000
    hits = sum(ri.confirm_gain([rng.gauss(0, 5) for _ in range(3)], [rng.gauss(0, 5) for _ in range(4)],
                               0.0, min_margin=0.0)["ok"] for _ in range(trials))
    check(f"equal candidates are confirmed about 5% of the time ({hits / trials:.3f})", 0.03 <= hits / trials <= 0.07)
    real = sum(ri.confirm_gain([rng.gauss(15, 5) for _ in range(3)], [rng.gauss(0, 5) for _ in range(4)],
                               0.0, min_margin=0.0)["ok"] for _ in range(trials))
    check(f"a real 3-sd gain is still confirmed most of the time ({real / trials:.3f})", real / trials >= 0.85)




def test_improve_compares_against_reference_image() -> None:
    """Verify improve_recipe compares base and candidates against manifest['reference_image'] and guards regressions."""
    import shutil
    import yaml
    from sweep import Variant

    verdict = {"status": "PASS", "glb": {"meshes": 12, "anim_channel_count": 10, "prim_vertex_counts": [2000]}}
    q_high = ri.quality_score(verdict, 5, 6, craftsmanship_score=80.0, reference_match=88.0, same_subject_and_style=True)
    q_low = ri.quality_score(verdict, 5, 6, craftsmanship_score=80.0, reference_match=30.0, same_subject_and_style=False)
    check("quality_score rewards reference match and penalizes subject drift", q_high > q_low + 10.0)

    tmp = Path(tempfile.mkdtemp())
    recipes = tmp / "recipes"
    rdir = recipes / "medussa_head" / "v1"
    rdir.mkdir(parents=True)
    (rdir / "ref_front.png").write_bytes(b"png")
    (rdir / "manifest.yml").write_text(yaml.safe_dump({
        "id": "medussa_head/v1",
        "pipeline_mode": "direct_mesh",
        "mesh_blueprint": "blueprint.yml",
        "reference_image": "ref_front.png",
        "judge_questions": [{"id": f"q{i}", "question": f"question {i}"} for i in range(6)],
    }), encoding="utf-8")
    (rdir / "blueprint.yml").write_text("version: 1\nasset: {name: medussa_head}\nparts: []\n")
    workdir = tmp / "work"

    class P:
        id, model, endpoint = "fake", "fake-model", "fake://judge"
        base_url = "http://127.0.0.1:1/v1"

    def name_of(imgs):
        for p in Path(imgs[0]).parents:
            if p.parent.name == "variants":
                return p.name
        return "base"

    ref_seen = []
    notes_seen = []

    def fake_cmp(provider, ref_img, imgs, subj, brief="", out_sheet=None, timeout=60):
        nm = name_of(imgs)
        ref_seen.append(nm)
        if nm == "g_drift":
            return {"reference_match_score": 35, "silhouette_match": 40, "color_match": 40,
                    "same_subject_and_style": False, "mismatches": ["added unwanted torso"], "summary": "drifted"}
        return {"reference_match_score": 65, "silhouette_match": 65, "color_match": 60,
                "same_subject_and_style": True, "mismatches": ["proportions diverge slightly"], "summary": "ok"}

    def _fake_grid(rd, wd, cap, tried, grid=False, base_text_override=None, mesh_text_override=None, mesh_unlocked=False, **_kw):
        if "g_drift" in tried:
            return []
        vd = Path(wd) / "variants" / "g_drift"
        shutil.copytree(rd, vd, dirs_exist_ok=True)
        (vd / "blueprint.yml").write_text("# drift\nversion: 1\nasset: {name: medussa_head}\nparts: []\n")
        return [Variant("g_drift", vd, "grid", ["drift=1"])]

    def _fake_llm(*args, **kwargs):
        notes_seen.extend(list(kwargs.get("notes") or []))
        return []

    patches = {
        "RECIPES": recipes,
        "CONFIRM_RUNS": 2,
        "run_gate": lambda _rd, od, _rep: (Path(od).mkdir(parents=True, exist_ok=True), (0, dict(verdict), 0.1))[1],
        "renders_of": lambda od: [Path(od) / "r.png"],
        "score_variant": lambda rep: (rep["_p"], 6, []),
        "_grid_round": _fake_grid,
        "_llm_variants": _fake_llm,
        "_blueprint_audit_defects": lambda *a, **k: [],
        "_score_suggestions": lambda *a, **k: [],
        "_compare_candidate_visual_diff": lambda *a, **k: None,
        "_local_reward_eval": lambda *a, **k: (None, {}, None),
    }
    prov_patches = {
        "choose_judge": lambda *a, **k: (P(), []),
        "choose_secondary_judge": lambda *a, **k: (None, []),
        "judge_with": lambda p, m, imgs, timeout=0: {"status": "PASS", "checks": [{"id": "q"}], "_p": 5},
        "critique_with": lambda p, m, imgs, timeout=0, part_names=None: {
            "craftsmanship_score": 82.0, "defects": [], "image": True,
            "aesthetic_score": 8, "guidance": [], "part_scores": {}, "silhouette_match": 80.0,
        },
        "compare_reference_with": fake_cmp,
        "text_models": lambda *a, **k: [],
    }
    saved = {k: getattr(ri, k) for k in patches}
    saved_p = {k: getattr(ri.prov, k) for k in prov_patches}
    try:
        for k, v in patches.items():
            setattr(ri, k, v)
        for k, v in prov_patches.items():
            setattr(ri.prov, k, v)
        report = ri.improve_recipe("medussa_head/v1", workdir, rounds=1, max_variants=1, verbose=False)
    finally:
        for k, v in saved.items():
            setattr(ri, k, v)
        for k, v in saved_p.items():
            setattr(ri.prov, k, v)

    base_v = next(v for v in report["variants"] if v["name"] == "base")
    drift_v = next(v for v in report["variants"] if v["name"] == "g_drift")
    check("compare_reference_with called for base and candidate", "base" in ref_seen and "g_drift" in ref_seen)
    check("base records reference_match_score=65", base_v.get("reference_match_score") == 65)
    check("reference mismatches feed into round_notes",
          any("Reference Comparison mismatch" in n and "proportions diverge slightly" in n for n in notes_seen))
    check("drifted variant scores lower quality than base and does not win",
          drift_v["quality_score"] < base_v["quality_score"] and report["winner"] == "base")


def test_deterministic_ref_confirms_noisy_reconstruct() -> None:
    """Verified deterministic foreground ref gains promote past noisy VLM draws & blind A/B; flat ref stays blocked."""
    import shutil
    import yaml
    from sweep import Variant

    verdict = {"status": "PASS", "glb": {"meshes": 1, "anim_channel_count": 1, "prim_vertex_counts": [22000]}}

    def run_case(*, improve_det_ref: bool) -> dict:
        tmp = Path(tempfile.mkdtemp())
        recipes = tmp / "recipes"
        rdir = recipes / "medussa_head" / "v1"
        rdir.mkdir(parents=True)
        (rdir / "ref_front.png").write_bytes(b"png")
        (rdir / "manifest.yml").write_text(yaml.safe_dump({
            "id": "medussa_head/v1",
            "pipeline_mode": "direct_mesh",
            "mesh_blueprint": "blueprint.yml",
            "reference_image": "ref_front.png",
            "judge_questions": [{"id": f"q{i}", "q": f"question {i}"} for i in range(7)],
        }), encoding="utf-8")
        (rdir / "blueprint.yml").write_text("version: 1\nasset: {name: medussa_head}\nparts: []\n", encoding="utf-8")
        workdir = tmp / "work"

        class P:
            id, model, endpoint = "fake_local", "qwen3-vl-local", "fake://judge"
            base_url = "http://127.0.0.1:8080/v1"

        def name_of(imgs):
            for p in Path(imgs[0]).parents:
                if p.parent.name == "variants":
                    return p.name
            return "base"

        crit_seq = {"base": [85.0, 70.0, 70.0, 60.0], "reconstruct_hybrid_rust": [90.0, 65.0, 65.0, 40.0]}
        crit_idx = {"base": 0, "reconstruct_hybrid_rust": 0}

        def fake_crit(p, m, imgs, timeout=0, part_names=None):
            nm = name_of(imgs)
            seq = crit_seq.get(nm, [85.0])
            val = seq[min(crit_idx.get(nm, 0), len(seq) - 1)]
            crit_idx[nm] = crit_idx.get(nm, 0) + 1
            return {
                "craftsmanship_score": val, "defects": [], "image": True,
                "aesthetic_score": 8, "guidance": [], "part_scores": {}, "silhouette_match": 95.0,
            }

        def fake_det_ref(manifest, ro_dir, imgs, ref_img):
            nm = name_of(imgs)
            if nm == "reconstruct_hybrid_rust" and improve_det_ref:
                return {
                    "ref_fidelity_score": 46.19,
                    "fg_head_crop_similarity": 0.6069,
                    "fg_edge_similarity": 0.5438,
                    "fg_silhouette_iou": 0.5283,
                    "aspect_match": 0.91,
                    "findings": [],
                }
            return {
                "ref_fidelity_score": 27.72,
                "fg_head_crop_similarity": 0.3618,
                "fg_edge_similarity": 0.4068,
                "fg_silhouette_iou": 0.4257,
                "aspect_match": 0.81,
                "findings": [],
            }

        def fake_grid(rd, wd, cap, tried, grid=False, base_text_override=None, mesh_text_override=None, mesh_unlocked=False, **_kw):
            if "reconstruct_hybrid_rust" in tried:
                return []
            vd = Path(wd) / "variants" / "reconstruct_hybrid_rust"
            shutil.copytree(rd, vd, dirs_exist_ok=True)
            (vd / "blueprint.yml").write_text("# reconstruct_hybrid_rust\nversion: 1\nasset: {name: medussa_head}\nparts: []\n", encoding="utf-8")
            return [Variant("reconstruct_hybrid_rust", vd, "grid", ["grid_res=92"])]

        patches = {
            "RECIPES": recipes,
            "CONFIRM_RUNS": 3,
            "run_gate": lambda _rd, od, _rep: (Path(od).mkdir(parents=True, exist_ok=True), (0, dict(verdict), 0.1))[1],
            "renders_of": lambda od: [Path(od) / "front.png"],
            "score_variant": lambda rep: (7, 7, []),
            "_grid_round": fake_grid,
            "_llm_variants": lambda *a, **k: [],
            "_blueprint_audit_defects": lambda *a, **k: [],
            "_score_suggestions": lambda *a, **k: [],
            "_deterministic_ref_eval": fake_det_ref,
            "_ab_vote": lambda p, bi, ci, wd, to, **kw: {
                "judge": p.id, "model": p.model, "prefers_candidate": False,
                "pick_ab": "left", "pick_ba": "right", "with_ref": False,
            },
            "_compare_candidate_visual_diff": lambda *a, **k: {"ssim": 0.72, "mean_delta_e": 4.9, "pct_changed": 18.0},
            "_local_reward_eval": lambda *a, **k: (None, {}, None),
        }
        prov_patches = {
            "choose_judge": lambda *a, **k: (P(), []),
            "choose_secondary_judge": lambda *a, **k: (None, []),
            "judge_with": lambda p, m, imgs, timeout=0: {"status": "PASS", "checks": [{"id": f"q{i}"} for i in range(7)]},
            "critique_with": fake_crit,
            "compare_reference_with": lambda *a, **k: {
                "reference_match_score": 65, "silhouette_match": 65, "color_match": 60,
                "same_subject_and_style": True, "mismatches": [], "summary": "ok",
            },
            "text_models": lambda *a, **k: [],
        }
        saved = {k: getattr(ri, k) for k in patches}
        saved_p = {k: getattr(ri.prov, k) for k in prov_patches}
        try:
            for k, v in patches.items():
                setattr(ri, k, v)
            for k, v in prov_patches.items():
                setattr(ri.prov, k, v)
            return ri.improve_recipe("medussa_head/v1", workdir, rounds=1, max_variants=1, verbose=False)
        finally:
            for k, v in saved.items():
                setattr(ri, k, v)
            for k, v in saved_p.items():
                setattr(ri.prov, k, v)

    ok_rep = run_case(improve_det_ref=True)
    top_ok = next(v for v in ok_rep["variants"] if v["name"] == "reconstruct_hybrid_rust")
    check("deterministic reference improvement promotes past noisy VLM draws and blind A/B",
          ok_rep.get("promoted") is True and ok_rep.get("winner") == "reconstruct_hybrid_rust"
          and bool((top_ok.get("confirm") or {}).get("deterministic_ref_confirmed")),
          str({"promoted": ok_rep.get("promoted"), "winner": ok_rep.get("winner"), "confirm": top_ok.get("confirm"), "note": ok_rep.get("note")}))

    flat_rep = run_case(improve_det_ref=False)
    check("flat deterministic reference stays rejected under the same noisy VLM draws",
          flat_rep.get("promoted") is False and flat_rep.get("winner") == "base",
          str({"promoted": flat_rep.get("promoted"), "winner": flat_rep.get("winner"), "note": flat_rep.get("note")}))


def test_auto_fetched_reference_does_not_score() -> None:
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "ref_front.png").write_bytes(b"png")
        man = {"reference_image": "ref_front.png"}
        found = [ri._resolve_reference_image({**man, **extra}, Path(td)) is not None
                 for extra in ({}, {"reference_explicit": True}, {"reference_explicit": False})]
    check("only a user-supplied reference photo is scored against", found == [True, True, False])


# --------------------------------------------------------------------------- workflow wiring
def test_workflow_wiring() -> None:
    import yaml
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "agentrig.yml").read_text(encoding="utf-8"))
    on = wf.get("on") or wf.get(True)
    check("dispatch exposes rescaffold", "rescaffold" in on["workflow_dispatch"]["inputs"])
    steps = wf["jobs"]["scaffold-recipe"]["steps"]
    names = [s.get("name", "") for s in steps]
    i_resume = next((i for i, n in enumerate(names) if n.startswith("Resume from work-in-progress")), -1)
    i_scaf = next((i for i, n in enumerate(names) if n.startswith("Auto-scaffold")), -1)
    check("resume step runs before the scaffold step", 0 <= i_resume < i_scaf)
    check("scaffold is skipped when a checkpoint was found",
          "steps.wip.outputs.found != 'true'" in str(steps[i_scaf].get("if", "")))
    check("resume step has id=wip", steps[i_resume].get("id") == "wip")
    pj = wf["jobs"]["improve-promote"]
    check("promotion requires the verifier self-tests to pass",
          "verifier-tests" in pj["needs"] and "needs.verifier-tests.result == 'success'" in pj["if"])
    gate_run = next(s["run"] for s in pj["steps"] if s.get("name", "").startswith("Sync promoted"))
    gate_code = gate_run.split("python3 -c '", 1)[1].split("' \"${REP}\"", 1)[0]
    rcs = {}
    for name, status, score, q in (("pass", "PASS", 7, 82.0), ("fail", "FAIL", 6, 82.0),
                                   ("inconclusive", "INCONCLUSIVE", 7, 82.0), ("low", "PASS", 7, 40.0)):
        with tempfile.TemporaryDirectory() as td:
            rep = Path(td) / "report.json"
            rep.write_text(json.dumps({"winner": "base", "variants": [
                {"name": "base", "score": score, "total": 7, "judge_status": status, "quality_score": q}]}))
            rcs[name] = subprocess.run([sys.executable, "-c", gate_code, str(rep)], capture_output=True).returncode
    check("the gate ships only a judge PASS at >=50 quality",
          rcs["pass"] == 0 and all(rcs[k] != 0 for k in ("fail", "inconclusive", "low")), str(rcs))
    pr_run = next(s["run"] for s in pj["steps"] if s.get("name", "").startswith("Open PR"))
    bot = pr_run.split("cd _bot_promote_wt", 1)[1].split("git push", 1)[0]
    check("the promotion PR commit does not skip CI", "git commit" in bot and 'SKILL.md [skip ci]"' not in bot)
    promote = [s.get("name", "") for s in wf["jobs"]["improve-promote"]["steps"]]
    check("improve-promote saves a checkpoint", any(n.startswith("Save work-in-progress checkpoint") for n in promote))
    cp = next(s for s in wf["jobs"]["improve-promote"]["steps"] if s.get("name", "").startswith("Save work-in-progress"))
    check("checkpoint push is skip-ci and force-updates only wip/<asset>",
          "[skip ci]" in cp["run"] and 'refs/heads/${WIP_BRANCH}' in cp["run"] and 'WIP_BRANCH="wip/' in cp["run"])


def main() -> int:
    test_running_best_comparator()
    test_quality_is_comparable_across_critique_skips()
    test_publish_writes_resumable_checkpoint()
    test_wip_planner()
    test_wip_build_tree_and_history()
    test_loop_saves_checkpoint_below_floor()
    test_loop_rejects_lucky_draw()
    test_loop_does_not_confirm_without_a_result()
    test_lock_is_released_by_a_later_low_score()
    test_confirm_gain_statistics()
    test_improve_compares_against_reference_image()
    test_deterministic_ref_confirms_noisy_reconstruct()
    test_auto_fetched_reference_does_not_score()
    test_workflow_wiring()
    if FAILS:
        print(f"\nFAILURE: {len(FAILS)} failing check(s): {FAILS}")
        return 1
    print("\nAll ratchet tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
