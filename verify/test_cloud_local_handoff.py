#!/usr/bin/env python3
"""Unit tests for Cloud-Reasoner -> Local-Worker handoff & strict local instructions.

Verifies the NeuralSplice-inspired handoff protocol (`cloud_local_handoff.py`)
and its integration with `providers.py` and `decide.py`.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMPROVE_DIR = HERE / "improve"
if str(IMPROVE_DIR) not in sys.path:
    sys.path.insert(0, str(IMPROVE_DIR))

import cloud_local_handoff as handoff  # noqa: E402


class _FakeModel:
    def __init__(self, model: str, fn, *, base_url: str = "https://integrate.api.nvidia.com/v1"):
        self.model = model
        self._fn = fn
        self.calls: list[dict] = []

        class _Prov:
            pass

        p = _Prov()
        p.id = "fake_" + model
        p.base_url = base_url
        self.provider = p

    def complete(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return self._fn(messages, kwargs)


def test_local_worker_system_prompts_and_idempotent_guard() -> None:
    for kind in ("json", "blueprint_json", "python", "text"):
        s = handoff.build_local_worker_system(kind, schema_hint="must include name")
        assert handoff.LOCAL_WORKER_TAG in s
        assert "ZERO <think>" in s
        assert "must include name" in s
    bp_sys = handoff.build_local_worker_system("blueprint_json")
    assert "+X forward" in bp_sys and "+Z up" in bp_sys

    msgs = [
        {"role": "system", "content": "Base role."},
        {"role": "user", "content": "Build wheel"},
    ]
    guarded = handoff.apply_local_worker_instructions(msgs, wants_json=True)
    assert len(guarded) == 2
    assert handoff.LOCAL_WORKER_TAG in guarded[0]["content"]
    assert "raw JSON object" in guarded[0]["content"]
    # Idempotent if applied again
    guarded2 = handoff.apply_local_worker_instructions(guarded, wants_json=True)
    assert guarded2[0]["content"].count(handoff.LOCAL_WORKER_TAG) == 1


def test_score_plan_gate_admits_and_rejects() -> None:
    good = "Step 1: Add part wheel_FL at [1.4, 0.85, 0.34] primitive=lathe. Step 2: Mirror on Y."
    d_ok = handoff.score_plan_for_local_worker(good, output_kind="blueprint_json")
    assert d_ok.target == "local_worker" and d_ok.confidence >= 0.85, d_ok

    assert handoff.score_plan_for_local_worker("hi").target == "planner"
    assert handoff.score_plan_for_local_worker('Step 1:\n```json\n{"a": 1}').target == "planner"
    assert handoff.score_plan_for_local_worker('Step 1:\n```json\n{"a": 1}').target == "planner"
    assert handoff.score_plan_for_local_worker("x " * 8000, max_plan_chars=500).target == "planner"


def test_cloud_plan_to_local_worker_happy_path_and_fallback() -> None:
    def cloud_fn(msgs, kw):
        u = msgs[-1]["content"]
        if "concise concrete implementation plan" in u:
            return "<think>deep spatial math</think>Plan: 1) chassis_base box at [0,0,0.4]; 2) wheel_L lathe mirror_y=true."
        return '{"source": "cloud_direct", "parts": [{"name": "chassis_base"}]}'

    def local_ok_fn(msgs, kw):
        # Must receive strict Local Worker Instructions + Cloud Plan, with thinking=False
        assert handoff.LOCAL_WORKER_TAG in msgs[0]["content"]
        assert "chassis_base" in msgs[-1]["content"]
        assert kw.get("thinking") is False
        return '{"source": "local_worker", "parts": [{"name": "chassis_base"}]}'

    cloud = _FakeModel("deepseek-ai/deepseek-v3.2", cloud_fn)
    worker = _FakeModel("qwen3-vl-local", local_ok_fn, base_url="http://127.0.0.1:8080/v1")

    out, meta = handoff.handoff_reason_then_local(
        planner=cloud,
        local_worker=worker,
        task_prompt="Create supercar blueprint",
        output_kind="blueprint_json",
        schema_hint='{"parts": [...]}',
    )
    assert json.loads(out)["source"] == "local_worker", (out, meta)
    assert meta["target"] == "local_worker" and meta["reason"] == "delegated"
    assert "<think>" not in worker.calls[0]["messages"][-1]["content"]

    # Validation failure on local worker must safely fall back to Cloud Reasoner
    bad_worker = _FakeModel("qwen3-vl-local", lambda _m, _k: "NOT VALID JSON AT ALL", base_url="http://127.0.0.1:8080/v1")
    out_fb, meta_fb = handoff.handoff_reason_then_local(
        planner=cloud,
        local_worker=bad_worker,
        task_prompt="Create supercar blueprint",
        output_kind="blueprint_json",
    )
    assert json.loads(out_fb)["source"] == "cloud_direct", (out_fb, meta_fb)
    assert meta_fb["target"] == "planner" and meta_fb["reason"] == "worker_failed"


def test_external_neuralsplice_style_scorer_gate() -> None:
    observed_bodies: list[dict] = []
    score_reply = {"answers": {"route": {"choice": "local_worker", "confidence": 0.92}}}

    class _Scorer(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            observed_bodies.append(json.loads(self.rfile.read(ln).decode()))
            raw = json.dumps(score_reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Scorer)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1/systemone"
        cloud = _FakeModel(
            "qwen/qwen3-235b",
            lambda m, _k: "Plan: format two short sentences." if "implementation plan" in m[-1]["content"] else "Direct cloud text.",
        )
        worker = _FakeModel("splice", lambda _m, _k: "Local summary sentence one. Sentence two.", base_url="http://127.0.0.1:18092/v1")
        router = handoff.CloudLocalHandoff(threshold=0.85, scorer_url=url)
        out, meta = router.execute(planner=cloud, local_worker=worker, task_prompt="Explain winner", output_kind="text")
        assert meta["target"] == "local_worker" and out.startswith("Local summary")
        assert observed_bodies and "plan" in observed_bodies[0]["state"]

        # Low confidence from scorer must keep on planner without calling worker
        score_reply["answers"]["route"]["confidence"] = 0.40
        worker2 = _FakeModel("splice", lambda _m, _k: (_ for _ in ()).throw(AssertionError("should not call")), base_url="http://127.0.0.1:18092/v1")
        out2, meta2 = router.execute(planner=cloud, local_worker=worker2, task_prompt="Explain winner", output_kind="text")
        assert meta2["target"] == "planner" and meta2["reason"] == "low_confidence" and out2 == "Direct cloud text."
    finally:
        srv.shutdown()
        srv.server_close()


def test_providers_and_decide_integration_when_yaml_available() -> None:
    try:
        import yaml  # noqa: F401
    except ImportError:
        return
    import providers as prov_mod
    import decide

    # Verify prefer_local_worker=True puts local endpoint ahead of cloud formatters
    cloud_p = prov_mod.Provider(id="nim", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="nvidia/nemotron-3.5-lightning-30b-a3b")
    local_p = prov_mod.Provider(id="llamacpp_qwen3vl", kind="openai", base_url="http://127.0.0.1:8080/v1", model="qwen3-vl-local")
    cm = prov_mod.TextModel(cloud_p, "nvidia/nemotron-3.5-lightning-30b-a3b")
    lm = prov_mod.TextModel(local_p, "qwen3-vl-local")

    ordered_cloud_first = prov_mod.pick_formatter_models([lm, cm], prefer_local_worker=False)
    assert ordered_cloud_first[0] is cm
    ordered_local_first = prov_mod.pick_formatter_models([cm, lm], prefer_local_worker=True)
    assert ordered_local_first[0] is lm

    # Verify TextModel.complete injects local guard on local endpoints
    sent_payloads: list[dict] = []
    orig_post = prov_mod.TextModel._post
    try:
        def fake_post(self, payload, timeout):
            sent_payloads.append(payload)
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}
        prov_mod.TextModel._post = fake_post
        out = lm.complete([{"role": "user", "content": "emit json"}], response_format={"type": "json_object"})
        assert '"ok"' in out
        assert sent_payloads and handoff.LOCAL_WORKER_TAG in sent_payloads[0]["messages"][0]["content"]
    finally:
        prov_mod.TextModel._post = orig_post

    # Verify decide.explain uses Cloud->Local handoff when AGENTRIG_SPLIT_CLOUD_LOCAL=1
    prev = os.environ.get("AGENTRIG_SPLIT_CLOUD_LOCAL")
    orig_lwm = prov_mod.local_worker_models
    orig_cloud_post = prov_mod.TextModel._post
    try:
        os.environ["AGENTRIG_SPLIT_CLOUD_LOCAL"] = "1"
        cloud_model = _FakeModel("deepseek-ai/deepseek-v3.2", lambda m, _k: "Plan: v2 won with score 8/8.")
        local_worker = _FakeModel("qwen3-vl-local", lambda m, _k: "v2 won with 8/8 checks.", base_url="http://127.0.0.1:8080/v1")
        prov_mod.local_worker_models = lambda *_a, **_kw: [local_worker]
        summary = decide.explain([{"name": "v2", "score": 8, "total": 8, "quality_score": 88.0, "status": "PASS"}], cloud_model)
        assert summary == "v2 won with 8/8 checks.", summary
        assert local_worker.calls and handoff.LOCAL_WORKER_TAG in local_worker.calls[0]["messages"][0]["content"]
    finally:
        prov_mod.local_worker_models = orig_lwm
        prov_mod.TextModel._post = orig_cloud_post
        if prev is None:
            os.environ.pop("AGENTRIG_SPLIT_CLOUD_LOCAL", None)
        else:
            os.environ["AGENTRIG_SPLIT_CLOUD_LOCAL"] = prev




def test_caveman_compression_preserves_technical_tokens_and_cuts_plan_size() -> None:
    verbose_plan = (
        "In order to build the supercar asset, you should make sure that the chassis_base box "
        "is grounded at [0.0, 0.0, 0.4] and never remove `wheel_FL`. "
        "Please note that you must mirror the wheel along the Y axis using --split-cloud-local "
        "and keep Variant A untouched."
    )
    comp, stats = handoff.caveman_compress_text(verbose_plan, mode="full")
    assert stats["saved_pct"] >= 20.0, stats
    assert "[0.0, 0.0, 0.4]" in comp, comp
    assert "`wheel_FL`" in comp, comp
    assert "--split-cloud-local" in comp, comp
    assert "never" in comp, comp
    assert "Variant A" in comp, comp

    # Also test end-to-end Cloud->Local plan gets Caveman-compressed before worker sees it
    def cloud_fn(msgs, kw):
        if "implementation plan" in msgs[-1]["content"].lower():
            return "In order to construct the statue, please make sure that the plinth is a box at [0.0, 0.0, 0.25] and never tilt the bust."
        return '{"ok": true}'

    seen_worker_msgs = []
    def worker_fn(msgs, kw):
        seen_worker_msgs.append(msgs[-1]["content"])
        return '{"ok": true, "plinth": [0.0, 0.0, 0.25]}'

    cloud = _FakeModel("deepseek-ai/deepseek-v3.2", cloud_fn)
    worker = _FakeModel("qwen3-vl-local", worker_fn, base_url="http://127.0.0.1:8080/v1")
    out, meta = handoff.handoff_reason_then_local(
        planner=cloud,
        local_worker=worker,
        task_prompt="Create statue",
        output_kind="blueprint_json",
    )
    assert meta["target"] == "local_worker"
    assert meta["plan_caveman"]["saved_pct"] >= 15.0, meta
    assert "[0.0, 0.0, 0.25]" in seen_worker_msgs[0]
    assert "never" in seen_worker_msgs[0]


def main() -> int:
    tests = [
        test_local_worker_system_prompts_and_idempotent_guard,
        test_score_plan_gate_admits_and_rejects,
        test_cloud_plan_to_local_worker_happy_path_and_fallback,
        test_external_neuralsplice_style_scorer_gate,
        test_providers_and_decide_integration_when_yaml_available,
        test_caveman_compression_preserves_technical_tokens_and_cuts_plan_size,
    ]
    for fn in tests:
        fn()
    print(f"test_cloud_local_handoff: {len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
