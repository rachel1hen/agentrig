#!/usr/bin/env python3
"""Tests for the low-CPU changes: run measurement, early stop, worker choice, suspect questions.

Hermetic: no API key, model or engine binary. Run: python3 verify/test_low_cpu.py
"""
from __future__ import annotations

import http.server
import json
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "improve"))
sys.path.insert(0, str(HERE))

import judge_vision as jv  # noqa: E402
import measure_baseline as mb  # noqa: E402
import perf_log  # noqa: E402
import run_improve as ri  # noqa: E402
import test_ratchet as tr  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def test_early_stop_never_changes_the_result() -> None:
    rng = random.Random(7)
    stopped = wrong = confirmed = 0
    for _ in range(60000):
        sd = rng.choice((0.01, 1.0, 5.0, 20.0))
        lift = rng.choice((0.0, 0.0, sd, 4 * sd))
        top = [rng.gauss(50 + lift, sd) for _ in range(2)]
        base = [rng.gauss(50, sd) for _ in range(2)]
        delta = rng.choice((0.0, rng.uniform(-5, 5)))
        third = rng.choice((0.0, 1.0, 10.0, 1000.0)) * rng.random()  # try to rescue it with a wild last pair
        final = ri.confirm_gain(top + [rng.gauss(50 + lift, sd) + third], base + [rng.gauss(50, sd) - third], delta)
        confirmed += final["ok"]
        if ri.confirm_is_hopeless(top, base, delta, 3):
            stopped += 1
            wrong += final["ok"]
    check("the early stop fires and real gains are still confirmed", stopped > 5000 and confirmed > 5000,
          f"{stopped} {confirmed}")
    check("no stopped case could have been confirmed by the third pair", wrong == 0, f"{wrong} of {stopped}")
    check("a positive gain after two pairs keeps going", not ri.confirm_is_hopeless([51.0, 50.0], [50.0, 50.0], 0.0, 3))
    check("the fixed part of the gain counts", not ri.confirm_is_hopeless([50.0, 50.0], [50.0, 50.0], 2.0, 3)
          and ri.confirm_is_hopeless([51.0, 51.0], [50.0, 50.0], -2.0, 3))
    check("other repeat counts are never cut short", not ri.confirm_is_hopeless([1.0, 1.0], [9.0, 9.0], 0.0, 5)
          and not ri.confirm_is_hopeless([1.0], [9.0], 0.0, 3))


def test_loop_stops_early_and_reports_it() -> None:
    # g1 wins its first judge pass, then scores no better than the base on both re-scores.
    r = tr._run_loop_scenario({"base": [3, 3], "g1": [5, 3], "g2": [2, 2]}, {"base": 40.0, "g1": 40.0, "g2": 30.0})
    c = next(v for v in r["variants"] if v["name"] == "g1")["confirm"]
    check("the loop skips the third pair when there is no gain",
          c["stopped_early"] and c["top_runs"] == c["base_runs"] == 2 and not c["ok"], str(c))
    check("nothing is promoted or saved after an early stop", not r["promoted"] and not r.get("checkpoint"))
    good = tr._run_loop_scenario({"base": [3, 3], "g1": [5, 5], "g2": [2, 2]}, {"base": 40.0, "g1": 46.0, "g2": 30.0})
    c = next(v for v in good["variants"] if v["name"] == "g1")["confirm"]
    check("a real gain still gets all three pairs", c["ok"] and c["top_runs"] == 3 and not c["stopped_early"], str(c))
    check("a local judge gets one worker by default", r["workers"] == 1, str(r.get("workers")))
    check("the report records which round tried each variant", r["rounds"] == [{"round": 1, "variants": ["g1", "g2"]}],
          str(r.get("rounds")))


def test_rejected_variant_is_not_rescored() -> None:
    # g1 scores higher, but its source equals an older version, which blocks promotion anyway.
    scores = {"base": [3, 3], "g1": [5, 5], "g2": [2, 2]}
    craft = {"base": 40.0, "g1": 46.0, "g2": 30.0}
    asked: list[int] = []
    saved_fp, saved_re = ri._recipe_source_fingerprint, ri._rejudge_points
    prior = {"on": False}

    def fingerprint(rdir, manifest):
        # Seen as new while the round is planned, and as an old version once it has won.
        return "old" if prior["on"] and Path(rdir).name == "g1" else f"new-{Path(rdir).name}"

    def rejudge(*a, **k):
        asked.append(1)
        return saved_re(*a, **k)

    saved_prior, saved_suspects = ri._prior_version_fingerprints, ri.suspect_questions
    try:
        ri._recipe_source_fingerprint, ri._rejudge_points = fingerprint, rejudge
        ri._prior_version_fingerprints = lambda *a: {"old": "v0"}
        ri.suspect_questions = lambda v: (prior.update(on=True), [])[1]  # called after the last round
        r = tr._run_loop_scenario(scores, craft)
    finally:
        ri._recipe_source_fingerprint, ri._rejudge_points = saved_fp, saved_re
        ri._prior_version_fingerprints, ri.suspect_questions = saved_prior, saved_suspects
    check("a variant that a free check rejects is never re-scored", not asked, str(len(asked)))
    check("it is still rejected, with the reason", not r["promoted"] and not r.get("checkpoint")
          and "anti-oscillation" in str(r.get("note")), str(r.get("note")))


def test_colour_difference_is_measured() -> None:
    import numpy as np

    work = Path(tempfile.mkdtemp())
    base = np.full((64, 64, 3), 60, dtype=np.uint8)
    base[16:48, 16:48] = (150, 90, 60)
    recoloured = base.copy()
    recoloured[16:48, 16:48] = (60, 90, 150)
    for name, img in (("base", base), ("same", base), ("recoloured", recoloured)):
        out = work / "variants" / name / "out"
        out.mkdir(parents=True)
        ri._write_png_rgb(out / "r.contact.png", img)
    same = ri._compare_candidate_visual_diff(work, "same")
    changed = ri._compare_candidate_visual_diff(work, "recoloured")
    check("an identical render has no colour difference", same is not None and same["mean_delta_e"] == 0.0, str(same))
    check("a recoloured render is not taken for the same picture",
          changed is not None and changed["mean_delta_e"] > 0.8 and changed["pct_changed"] > 20, str(changed))
    import image_metrics
    saved = image_metrics.compare_images
    try:
        image_metrics.compare_images = lambda *a, **k: {"ssim": 1.0}
        check("a missing field means no comparison, not an identical picture",
              ri._compare_candidate_visual_diff(work, "same") is None)
    finally:
        image_metrics.compare_images = saved


def test_worker_choice() -> None:
    check("auto is 1 for a local model and 3 for a hosted one",
          ri.resolve_workers(0, True) == 1 and ri.resolve_workers(0, False) == 3)
    check("an explicit worker count is respected", ri.resolve_workers(3, True) == 3 and ri.resolve_workers(1, False) == 1)


def _variant(name: str, fails: list[str], status: str = "PASS", total: int | None = 7) -> dict:
    return {"name": name, "origin": "grid", "total": total, "score": 6, "judge_status": status,
            "failures": [{"id": f} for f in fails]}


def test_suspect_questions() -> None:
    vs = [_variant("base", ["flat", "hat"]), _variant("a", ["flat"]), _variant("b", ["flat", "hat"])]
    check("a question nothing passes is reported", ri.suspect_questions(vs) == ["flat"], str(ri.suspect_questions(vs)))
    check("one passing variant clears the question", ri.suspect_questions([*vs, _variant("c", [])]) == [])
    check("a variant with no verdict does not count as evidence",
          ri.suspect_questions([vs[0], vs[1], _variant("x", ["flat"], "INCONCLUSIVE", None)]) == [])
    md = ri.render_markdown({"recipe": "r/v1", "variants": vs, "suspect_questions": ["flat"]})
    check("the report asks a person to check it", "Check these questions:** `flat`" in md)


class _SlowServer(http.server.BaseHTTPRequestHandler):
    """One request at a time, like llama-server with --parallel 1."""
    slot = threading.Lock()

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        with self.slot:
            time.sleep(0.3)
        body = json.dumps({"choices": [{"message": {"content": "yes"}}],
                           "timings": {"prompt_ms": 200.0, "predicted_ms": 100.0}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_a) -> None:
        pass


def test_model_calls_are_measured() -> None:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"
    secret = "PROMPT-TEXT-MUST-NOT-BE-LOGGED"
    payload = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:,"}}, {"type": "text", "text": secret}]}]}
    rec = perf_log.RECORDER
    try:
        rec.reset()
        rec.stage("round 1")
        threads = [threading.Thread(target=jv._curl_json, args=(payload, "KEY-VALUE", 20, url)) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rec.stage("confirm")
        try:
            jv._curl_json(payload, "KEY-VALUE", 5, "http://127.0.0.1:1/v1/chat/completions")
        except jv.JudgeError:
            pass
        s = rec.summary()
    finally:
        srv.shutdown()
    lm = s["local_model"]
    check("each call is counted in its stage", [x["model_calls"] for x in s["stages"]] == [3, 1], str(s["stages"]))
    check("calls that overlap are reported as waiting",
          lm["started_while_busy"] == 2 and lm["waiting_s"] >= 0.8 and abs(lm["server_s"] - 0.9) < 0.01, str(lm))
    check("busy time does not count parallel calls twice", 0.8 <= s["stages"][0]["model_busy_s"] <= 1.8, str(s["stages"]))
    check("a failed call is counted as failed", s["modules"]["reasoning"]["failed"] == 1, str(s["modules"]))
    check("image calls are marked as vision", {c["kind"] for c in s["calls"]} == {"vision"})
    check("prompts and keys are not recorded", secret not in json.dumps(s) and "KEY-VALUE" not in json.dumps(s))
    check("the report shows where the time went", "| round 1 |" in "\n".join(perf_log.summary_lines(s)))


def test_model_server_usage() -> None:
    root = Path(tempfile.mkdtemp())
    (root / "42").mkdir()
    (root / "42" / "comm").write_text("llama-server\n")
    (root / "42" / "stat").write_text("42 (llama server) S " + " ".join(["0"] * 10) + " 500 100 0 0\n")
    (root / "42" / "status").write_text("Name:\tllama-server\nVmHWM:\t 2048 kB\n")
    (root / "7").mkdir()  # a process that has already gone
    u = perf_log._model_server_usage(root)
    check("the model server's CPU and memory are read", bool(u) and u["peak_mb"] == 2.0 and u["cpu_s"] > 0, str(u))
    check("no model server means no figures", perf_log._model_server_usage(root / "7") is None)


def test_replay() -> None:
    confirm = {"gain": 0.0, "top_scores": [60.0, 60.0, 60.0], "base_scores": [60.0, 60.0, 60.0],
               "fixed_delta": 0.0, "planned_runs": 3}
    rep = {"recipe": "r/v1", "winner": "b", "promoted": True,
           "rounds": [{"round": 1, "variants": ["a"]}, {"round": 2, "variants": ["b"]}],
           "variants": [_variant("base", ["q"]), dict(_variant("a", ["q"]), confirm=confirm), _variant("b", ["q"])]}
    out = mb.replay_report(rep)
    check("replay finds a winner that one round would have missed", out["winner_round"] == 2, str(out))
    check("replay applies the stop rule and the question check",
          out["confirm_stops_early"] is True and out["suspect_questions"] == ["q"], str(out))
    old = dict(rep, variants=[_variant("base", []), dict(_variant("a", []), confirm={"gain": 0.0})])
    check("old reports without raw scores are not guessed", mb.replay_report(old)["confirm_stops_early"] is None)


def main() -> int:
    test_early_stop_never_changes_the_result()
    test_loop_stops_early_and_reports_it()
    test_rejected_variant_is_not_rescored()
    test_colour_difference_is_measured()
    test_worker_choice()
    test_suspect_questions()
    test_model_calls_are_measured()
    test_model_server_usage()
    test_replay()
    if FAILS or tr.FAILS:
        print(f"\nFAILURE: {FAILS or tr.FAILS}")
        return 1
    print("\nAll low-CPU tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
