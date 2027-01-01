#!/usr/bin/env python3
"""Focused regression tests for generic Stage-2 scaffold intelligence improvements.

No API key, Blender, or agentrig-kit binary is required.
Run: python verify/test_scaffold_intelligence.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "improve"))

import blueprint_scaffold as bs  # noqa: E402
import judge_vision as jv  # noqa: E402
import providers as prov  # noqa: E402


def test_stage2_prompt_is_archetype_aware_without_fixed_asset_quotas() -> None:
    vehicle_spec = {
        "subject": {"brief": "A compact utility vehicle"},
        "visual_understanding": {"summary": "A compact vehicle with a front module and enclosed cabin."},
        "bounds_target": {"length_x": 4.2, "width_y": 1.8, "height_z": 1.9},
        "skeleton_landmarks": [
            {"part": "main_frame", "role": "primary", "primitive": "beveled_box",
             "extends_along": "+X", "rot_deg": [0, 0, 0], "world_span": "x=-2..2"},
            {"part": "running_gear", "role": "primary", "primitive": "lathe",
             "extends_along": "+Y", "rot_deg": [-90, 0, 0], "world_span": "x=-1.4..1.4"},
        ],
        "anti_patterns": [],
    }
    prompt = bs.build_skeleton_prompt("Delivery van", "prop_creature", vehicle_spec)
    assert "Stage-2 structural profile: VEHICLE" in prompt
    assert "wheel centers inside the overall front/rear bounds" in prompt
    assert "front module distinct from and forward of the cabin/body mass" in prompt
    assert "no fixed part-count quota" in prompt.lower()
    assert "10-16" not in prompt and "16-36" not in prompt
    assert "headlight_L" not in prompt and "wheel_FL" not in prompt
    assert "4-6 contrasting PBR materials" not in prompt
    assert "main_frame" in prompt and "running_gear" in prompt

    quad_spec = {
        "subject": {"brief": ""},
        "visual_understanding": {"summary": "A four-legged animal."},
        "bounds_target": {},
        "skeleton_landmarks": [],
        "anti_patterns": [],
    }
    quad_prompt = bs.build_skeleton_prompt("Canine", "quadruped", quad_spec)
    assert "Stage-2 structural profile: QUADRUPED" in quad_prompt
    assert "four clearly separated support chains" in quad_prompt
    assert "Stage-2 structural profile: VEHICLE" not in quad_prompt

    assert "do not assume every asset has a pelvis" in bs.SKELETON_SYSTEM
    assert "impose a fixed part-count quota" in bs.SKELETON_SYSTEM
    assert "pelvis, spine/ribcage frame" not in bs.SKELETON_SYSTEM
    assert "Each checkpoint MUST test exactly ONE" in bs.PLANNER_SYSTEM
    joint_guide = bs.rig_styles.format_joint_schema_guide()
    assert "root_anchor" in joint_guide and "from_joint" in joint_guide
    assert "pelvis" not in joint_guide and "thigh_L" not in joint_guide
    assert "do not create humanoid joints for rigid structures" in joint_guide
    assert "Do not assume every asset has a torso" in bs.SCAFFOLD_SYSTEM
    assert "universal count target" in bs.SCAFFOLD_SYSTEM


def test_failed_checkpoint_diagnostics_are_view_matched_and_bounded() -> None:
    with tempfile.TemporaryDirectory(prefix="agentrig_diag_") as tmp:
        root = Path(tmp)
        front = root / "front.png"
        side = root / "side_profile.png"
        front.write_bytes(b"front")
        side.write_bytes(b"side")
        original = jv.ask_image
        calls: list[tuple[Path, str]] = []

        def fake_ask_image(image_path, question, api_key, **kwargs):  # noqa: ANN001
            calls.append((image_path, question))
            return (
                '{"diagnostics": ['
                '{"id":"clearance","visible_evidence":"The lower frame nearly touches the ground.",'
                '"likely_cause":"The body/frame mass is too low relative to the support points.",'
                '"suggested_changes":["Raise the primary frame relative to the grounded supports."],'
                '"confidence":"medium"},'
                '{"id":"axle_visibility","visible_evidence":"The axle is obscured by the main mass.",'
                '"likely_cause":"The support assembly is hidden in this view.",'
                '"suggested_changes":["Expose the support connection below the main mass."],'
                '"confidence":"high"},'
                '{"id":"invented","visible_evidence":"hallucination"}'
                ']} '
            )

        jv.ask_image = fake_ask_image
        try:
            report = jv.diagnose_failed_checkpoints(
                [
                    {"id": "clearance", "view": "side_profile", "question": "Is the frame visibly clear of the ground?", "got": "no"},
                    {"id": "axle_visibility", "view": "side_profile", "question": "Are support connections visible?", "got": "no"},
                ],
                [front, side],
                "test-key",
                model="fake-vlm",
            )
        finally:
            jv.ask_image = original

        assert report["status"] == "OK", report
        assert len(calls) == 1, f"expected one bounded call for one unique view, got {len(calls)}"
        assert calls[0][0] == side, f"expected the side-profile image, got {calls[0][0]}"
        ids = {d.get("id") for d in report["diagnostics"]}
        assert ids == {"clearance", "axle_visibility"}, ids
        assert all(d.get("image") == "side_profile.png" for d in report["diagnostics"])
        assert all("exact coordinates" in calls[0][1] for _ in [0])


def test_failed_review_passes_visual_diagnosis_into_repair_error() -> None:
    with tempfile.TemporaryDirectory(prefix="agentrig_review_diag_") as tmp:
        root = Path(tmp)
        render = root / "side_profile.png"
        render.write_bytes(b"render")
        original_audit = bs.audit_blueprint_structure
        original_kit = bs.find_kit_binary
        original_render = bs.render_glb_turnaround
        original_judge = bs.providers.judge_with
        original_diagnose = bs.providers.diagnose_with
        diag_called: list[dict] = []

        bs.audit_blueprint_structure = lambda _bp: []
        bs.find_kit_binary = lambda _root: None
        bs.render_glb_turnaround = lambda *_a, **_k: [render]
        bs.providers.judge_with = lambda *_a, **_k: {
            "status": "FAIL",
            "checks": [{"id": "cp_clearance", "ok": False, "got": "no"}],
        }

        def fake_diagnose(_provider, failed, renders):  # noqa: ANN001
            diag_called.extend(failed)
            assert renders == [render]
            return {
                "status": "OK",
                "diagnostics": [{
                    "id": "cp_clearance",
                    "visible_evidence": "The primary mass nearly touches the ground.",
                    "likely_cause": "The primary mass is too low relative to its supports.",
                    "suggested_changes": ["Raise the mass while keeping intended contacts grounded."],
                    "confidence": "medium",
                }],
            }

        bs.providers.diagnose_with = fake_diagnose
        try:
            ok, message, details, _provider = bs.review_skeleton_end_to_end(
                {"asset": {"name": "generic_asset", "scale": 1.0}, "parts": []},
                root / "candidate",
                {"saved_points": [{
                    "id": "cp_clearance", "category": "skeleton", "view": "side_profile",
                    "q": "Is the main mass visibly clear of the ground?", "want": "yes",
                }]},
                name="Generic asset", archetype="prop_creature", judge_provider=object(),
            )
        finally:
            bs.audit_blueprint_structure = original_audit
            bs.find_kit_binary = original_kit
            bs.render_glb_turnaround = original_render
            bs.providers.judge_with = original_judge
            bs.providers.diagnose_with = original_diagnose

        assert ok is False, "visual diagnostics must not turn a failed gate into a pass"
        assert diag_called and diag_called[0]["view"] == "side_profile", diag_called
        assert details["skeleton_vision_diagnostics"]["status"] == "OK"
        assert "The primary mass nearly touches the ground" in message
        assert "Raise the mass" in message


def test_turnaround_renderer_cannot_reuse_stale_candidate_images() -> None:
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory(prefix="agentrig_render_fresh_") as tmp:
        root = Path(tmp)
        repo = root / "repo"
        web = repo / "verify" / "web"
        web.mkdir(parents=True)
        (web / "render_shots.mjs").write_text("// mocked renderer entrypoint", encoding="utf-8")
        glb = root / "candidate.glb"
        glb.write_bytes(b"glb")
        render_dir = root / "renders"
        shots = render_dir / "shots"
        shots.mkdir(parents=True)
        (shots / "side_profile.png").write_bytes(b"stale-side")
        (shots / "old_extra_view.png").write_bytes(b"stale-extra")
        (render_dir / "beauty.contact.png").write_bytes(b"stale-contact")
        (render_dir / "index.json").write_text('{"old":true}', encoding="utf-8")

        original_which = bs.shutil.which
        original_run = bs.subprocess.run
        observed: dict[str, bool] = {}

        def fake_run(command, **kwargs):  # noqa: ANN001
            observed["stale_shots_removed"] = not (shots / "old_extra_view.png").exists()
            observed["stale_contact_removed"] = not (render_dir / "beauty.contact.png").exists()
            shots.mkdir(parents=True, exist_ok=True)
            (shots / "side_profile.png").write_bytes(b"fresh-side")
            (render_dir / "beauty.contact.png").write_bytes(b"fresh-contact")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")

        bs.shutil.which = lambda _name: "node"
        bs.subprocess.run = fake_run
        try:
            renders = bs.render_glb_turnaround(glb, render_dir, repo_root=repo)
        finally:
            bs.shutil.which = original_which
            bs.subprocess.run = original_run

        assert observed.get("stale_shots_removed") is True, observed
        assert observed.get("stale_contact_removed") is True, observed
        assert {p.name for p in renders} == {"side_profile.png", "beauty.contact.png"}, renders
        assert (shots / "side_profile.png").read_bytes() == b"fresh-side"


def test_diagnostics_never_run_for_empty_or_image_less_input() -> None:
    assert jv.diagnose_failed_checkpoints([], [], "") == {"status": "SKIPPED", "diagnostics": []}
    report = jv.diagnose_failed_checkpoints(
        [{"id": "c1", "view": "front", "question": "Is the front visible?"}], [], ""
    )
    assert report["status"] == "UNAVAILABLE"
    assert report["diagnostics"] == []


def test_synthesize_manifest_direct_mesh_has_no_bonedry_script() -> None:
    man_b = bs.synthesize_manifest("Witch", "witch", "biped", ["idle"], None)
    assert man_b["pipeline_mode"] == "direct_mesh" and man_b["mesh_blueprint"] == "blueprint.yml"
    assert "script" not in man_b, man_b
    man_q = bs.synthesize_manifest("Wolf", "wolf", "quadruped", ["idle"], None)
    assert man_q["pipeline_mode"] == "direct_mesh" and "script" not in man_q


def test_verify_scaffold_dir_surfaces_verdict_problems() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bp = {
            "asset": {"name": "Witch", "archetype": "biped"},
            "parts": [{"name": "torso", "kind": "box", "size": [0.3, 0.3, 0.5], "at": [0, 0, 0.9]}],
            "materials": {"cloth": {"base_color": [0.2, 0.1, 0.3]}},
        }
        orig_kit = bs.find_kit_binary
        orig_run = bs.subprocess.run
        try:
            bs.find_kit_binary = lambda *_a, **_kw: None
            r1 = tmp / "case_pass"
            bs.write_scaffold_files(r1, name="Witch", slug="witch", archetype="biped", blueprint=bp)
            assert not (r1 / "witch_pack.bd").exists()
            def _run_ok(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                rep = Path(cmd[cmd.index("--report") + 1])
                rep.write_text(json.dumps({"status": "PASS", "export": True}), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout='{"status":"PASS"}\n', stderr="")
            bs.subprocess.run = _run_ok
            ok_a, msg_a, det_a = bs.verify_scaffold_dir(r1, verify_gate=True, allow_major_warnings=True)
            assert ok_a and msg_a == "ok", (ok_a, msg_a, det_a)

            r2 = tmp / "case_fail"
            bs.write_scaffold_files(r2, name="Witch", slug="witch", archetype="biped", blueprint=bp)
            def _run_fail(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                rep = Path(cmd[cmd.index("--report") + 1])
                rep.write_text(json.dumps({
                    "status": "FAIL",
                    "problems": ["GLB validation failed: missing mesh geometry"],
                }), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
            bs.subprocess.run = _run_fail
            ok_c, msg_c, _ = bs.verify_scaffold_dir(r2, verify_gate=True, allow_major_warnings=True)
            assert not ok_c
            assert "GLB validation failed: missing mesh geometry" in msg_c, msg_c
        finally:
            bs.find_kit_binary = orig_kit
            bs.subprocess.run = orig_run


def test_final_gate_failure_cleans_unshippable_files_and_skips_promotion() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        repo_root = tmp / "repo"
        out_dir = tmp / "work" / "witch" / "v1"
        spec = {"subject": {"name": "Witch", "archetype": "biped"}, "saved_points": []}
        bp = {
            "asset": {"name": "Witch", "archetype": "biped"},
            "parts": [{"name": "torso", "kind": "box", "size": [0.3, 0.3, 0.5], "at": [0, 0, 0.9]}],
            "materials": {"cloth": {"base_color": [0.2, 0.1, 0.3]}},
        }
        comp_ok = {"status": "pass", "passed": 4, "total": 4, "overall_score": 82.0, "threshold_passed": True}

        orig_once = bs._run_five_stage_once
        orig_verify = bs.verify_scaffold_dir
        try:
            bs._run_five_stage_once = lambda *_a, **_kw: (spec, bp, bp, dict(comp_ok), {}, None)
            bs.verify_scaffold_dir = lambda *_a, **_kw: (False, "run_pipeline gate failed: simulated SKIN_COLLAPSE", {"stage": "gate"})
            caught: RuntimeError | None = None
            try:
                bs._run_five_stage_scaffold(
                    "Witch", "witch", "biped", out_dir,
                    brief="Witch on a broom",
                    ordered_attempts=[], remote_ms=[], skill_lessons="",
                    skill_state_path=None, providers_path=None, repo_root=repo_root,
                    verify_gate=True, max_repairs=1,
                )
            except RuntimeError as exc:
                caught = exc
            assert caught is not None and "final gate failed" in str(caught)
            assert not (out_dir / "manifest.yml").exists()
            assert not (out_dir / "blueprint.yml").exists()
            assert not (out_dir / "witch_pack.bd").exists()
            assert (out_dir / "_failed_diagnostics" / "final_gate_error.json").is_file()
            assert (out_dir / "_failed_diagnostics" / "manifest.yml").is_file()
            assert not (repo_root / "recipes" / "witch" / "v1").exists()
        finally:
            bs._run_five_stage_once = orig_once
            bs.verify_scaffold_dir = orig_verify

        # Verify failed comparison threshold never promotes, and same-dir promotion avoids SameFileError.
        same_dir = repo_root / "recipes" / "witch" / "v1"
        same_dir.mkdir(parents=True, exist_ok=True)
        (same_dir / "manifest.yml").write_text("id: witch/v1\n", encoding="utf-8")
        assert bs._promote_scaffold_output(
            same_dir, name="Witch", slug="witch",
            comp_report={"status": "fail_below_threshold", "threshold_passed": False},
            repo_root=repo_root,
        ) is False
        assert bs._promote_scaffold_output(
            same_dir, name="Witch", slug="witch",
            comp_report=comp_ok,
            repo_root=repo_root,
        ) is True


def test_pick_single_judge_image_prefers_single_angle_over_contact_sheet() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        contact = tmp / "beauty.contact.png"
        front = tmp / "front.png"
        tq = tmp / "three_quarter.png"
        for p in (contact, front, tq):
            p.write_bytes(b"png")
        picked = bs._pick_single_judge_image([contact, front, tq])
        assert picked is not None and picked.name == "three_quarter.png"
        only_contact = bs._pick_single_judge_image([contact])
        assert only_contact is not None and only_contact.name == "beauty.contact.png"


def test_choose_judge_uses_zero_retry_probes_and_remote_cooldown_cutover() -> None:
    import providers as prov

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        img = tmp / "three_quarter.png"
        img.write_bytes(b"png")
        remote_p = prov.Provider(
            id="nim_vl", kind="openai", base_url="https://integrate.api.nvidia.com/v1",
            model="nvidia/busy-vl", api_key_env=None, extra_body={},
        )
        local_p = prov.Provider(
            id="llamacpp_gemma", kind="openai", base_url="http://127.0.0.1:8080/v1",
            model="gemma-local", api_key_env=None, extra_body={},
        )
        manifest = {"judge_canary": {"q": "Plate?", "want": "no"}, "judge_questions": []}
        seen_calls: list[tuple[str, int]] = []
        orig_ask = jv.ask_image
        prov.reset_judge_health()
        try:
            def _fake_ask(_img: Path, _q: str, _key: str, *, model: str = "", retries: int = 3, endpoint: str = "", **_kw: Any) -> str:
                seen_calls.append((model, retries))
                if "integrate.api.nvidia.com" in endpoint:
                    raise jv.JudgeError("curl exited 28: timed out")
                return "no"

            jv.ask_image = _fake_ask
            chosen1, probes1 = prov.choose_judge(manifest, img, providers=[remote_p, local_p], timeout=45)
            assert chosen1 is not None and chosen1.id == "llamacpp_gemma", (chosen1, probes1)
            assert seen_calls == [("nvidia/busy-vl", 0), ("gemma-local", 0)], seen_calls

            seen_calls.clear()
            chosen2, probes2 = prov.choose_judge(manifest, img, providers=[remote_p, local_p], timeout=45)
            assert chosen2 is not None and chosen2.id == "llamacpp_gemma"
            assert probes2[0]["skipped"] is True and "cooldown" in probes2[0]["error"]
            assert seen_calls == [("gemma-local", 0)], seen_calls
        finally:
            jv.ask_image = orig_ask
            prov.reset_judge_health()


def test_ask_image_uses_512px_fast_dim_only_for_short_local_checks() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        img = tmp / "three_quarter.png"
        img.write_bytes(b"png")
        dims_seen: list[tuple[str, int]] = []
        orig_bytes = jv._image_bytes_for_endpoint
        orig_curl = jv._curl_json
        try:
            def _fake_bytes(_path: Path, endpoint: str, max_dim: int = jv.LOCAL_VLM_MAX_DIM) -> bytes:
                dims_seen.append((endpoint, max_dim))
                return b"png"

            jv._image_bytes_for_endpoint = _fake_bytes
            jv._curl_json = lambda *_a, **_kw: {"choices": [{"message": {"content": "yes"}}]}

            jv.ask_image(img, "Canary?", "k", want="yes", endpoint="http://127.0.0.1:8080/v1/chat/completions")
            jv.ask_image(img, "Critique?", "k", want="json", endpoint="http://127.0.0.1:8080/v1/chat/completions")
            jv.ask_image(img, "Remote?", "k", want="yes", endpoint="https://integrate.api.nvidia.com/v1/chat/completions")
            assert dims_seen == [
                ("http://127.0.0.1:8080/v1/chat/completions", 512),
                ("http://127.0.0.1:8080/v1/chat/completions", 768),
                ("https://integrate.api.nvidia.com/v1/chat/completions", 768),
            ], dims_seen
        finally:
            jv._image_bytes_for_endpoint = orig_bytes
            jv._curl_json = orig_curl


def test_compare_final_against_spec_fails_over_when_carried_judge_becomes_inconclusive() -> None:
    import providers as prov

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        out_dir = tmp / "witch" / "v1"
        rdir = out_dir / "stage5_renders"
        rdir.mkdir(parents=True, exist_ok=True)
        shot = rdir / "three_quarter.png"
        shot.write_bytes(b"png")
        remote_judge = prov.Provider(id="nim_vl", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="remote-vl")
        local_judge = prov.Provider(id="llamacpp_gemma", kind="openai", base_url="http://127.0.0.1:8080/v1", model="gemma-local")

        spec = {
            "subject": {"name": "Witch", "archetype": "biped", "brief": "Witch"},
            "saved_points": [{"id": "hat", "category": "silhouette", "view": "three_quarter", "q": "Pointed hat?", "want": "yes"}],
        }
        orig_render = bs.render_glb_turnaround
        orig_pick = bs.pick_scaffold_vision_judge
        orig_jwith = prov.judge_with
        orig_cwith = prov.critique_with
        excluded_seen: list[set[str] | None] = []
        try:
            bs.render_glb_turnaround = lambda *_a, **_kw: [shot]

            def _fake_pick(*_a: Any, exclude_models: set[str] | None = None, **_kw: Any) -> Any:
                excluded_seen.append(exclude_models)
                return local_judge

            def _fake_jwith(provider: Any, manifest: dict[str, Any], _imgs: list[Path]) -> dict[str, Any]:
                if provider.id == "nim_vl":
                    return {"status": "INCONCLUSIVE", "reason": "503 queue full", "checks": []}
                return {"status": "PASS", "checks": [{"id": q["id"], "want": "yes", "got": "yes", "ok": True} for q in manifest["judge_questions"]]}

            bs.pick_scaffold_vision_judge = _fake_pick
            prov.judge_with = _fake_jwith
            prov.critique_with = lambda *_a, **_kw: {"perceived_subject": "Witch", "silhouette_match": 9, "aesthetic_score": 8.0, "guidance": []}

            rep, new_judge = bs.compare_final_against_spec(out_dir, spec, name="Witch", archetype="biped", judge_provider=remote_judge)
            assert rep["status"] == "pass" and rep["passed"] == 1 and rep["total"] == 1, rep
            assert new_judge is local_judge
            assert excluded_seen == [{"remote-vl"}], excluded_seen
        finally:
            bs.render_glb_turnaround = orig_render
            bs.pick_scaffold_vision_judge = orig_pick
            prov.judge_with = orig_jwith
            prov.critique_with = orig_cwith


def test_build_mesh_cover_prompt_includes_soft_tri_budget_and_reasoner_order() -> None:
    import yaml

    spec = {"subject": {"brief": "Witch on broom"}, "visual_understanding": {}, "saved_points": []}
    skel = {"asset": {"name": "Witch", "scale": 1.0}, "parts": [{"name": "torso", "kind": "box", "size": [0.3, 0.3, 0.5], "at": [0, 0, 0.9]}]}
    p_with = bs.build_mesh_cover_prompt("Witch", "biped", spec, skel, tri_budget=8000)
    p_without = bs.build_mesh_cover_prompt("Witch", "biped", spec, skel)
    assert "~8000 tris" in p_with
    assert "~8000 tris" not in p_without

    cfg = yaml.safe_load((ROOT / "verify" / "improve" / "providers.yml").read_text(encoding="utf-8"))
    tpref = cfg["text"]["prefer"]
    dpref = cfg["decider"]["prefer"]
    for big in ("deepseek-ai/deepseek-v3.2", "qwen/qwen3-235b-a22b", "meta/llama-3.3-70b-instruct", "z-ai/glm-5.3-flash", "minimaxai/minimax-m3.1-flash"):
        assert tpref.index(big) < tpref.index("nvidia/nemotron-3.5-lightning-30b-a3b"), tpref
    assert dpref.index("deepseek-ai/deepseek-v3.2") < dpref.index("nvidia/nemotron-3.5-lightning-30b-a3b"), dpref


def test_compose_hybrid_glb_clamps_wide_front_sculpt_to_head_anchor() -> None:
    import numpy as np
    import hybrid_front

    def _box_glb(path: Path, node_name: str, lo: tuple[float, float, float], hi: tuple[float, float, float]) -> None:
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        v = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1],
            [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1],
        ], dtype=np.float32)
        idx = np.array([
            0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
            0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2,
            2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0,
        ], dtype=np.uint32)
        buf = bytearray()
        pos_raw = v.tobytes()
        buf.extend(pos_raw)
        idx_off = len(buf)
        idx_raw = idx.tobytes()
        buf.extend(idx_raw)
        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": node_name, "mesh": 0}],
            "meshes": [{"name": node_name, "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_raw), "target": 34962},
                {"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_raw), "target": 34963},
            ],
            "accessors": [
                {
                    "bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                    "min": [float(x) for x in v.min(axis=0)], "max": [float(x) for x in v.max(axis=0)],
                },
                {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
            ],
            "buffers": [{"byteLength": len(buf)}],
        }
        hybrid_front.write_glb_raw(path, gltf, buf)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        body = tmp / "body.glb"
        wide_front = tmp / "wide_front.glb"
        tall_front = tmp / "tall_front.glb"
        out_wide = tmp / "out_wide.glb"
        out_tall = tmp / "out_tall.glb"

        _box_glb(body, "head", (-0.11, 1.45, -0.11), (0.11, 1.67, 0.11))
        _box_glb(wide_front, "front_focal", (-0.10, 0.0, -0.27), (0.10, 0.22, 0.27))
        _box_glb(tall_front, "front_focal", (-0.10, 0.0, -0.10), (0.10, 0.22, 0.10))

        cmeta = hybrid_front.compose_hybrid_glb(body, wide_front, out_wide)
        assert cmeta["status"] == "composed", cmeta
        ogltf, obin, _ = hybrid_front.load_glb_raw(out_wide)
        fnode = next(n for n in ogltf["nodes"] if n.get("name") == "front_focal")
        fprim = ogltf["meshes"][fnode["mesh"]]["primitives"][0]
        pts = hybrid_front._read_accessor(ogltf, obin, fprim["attributes"]["POSITION"])
        span = pts.max(axis=0) - pts.min(axis=0)
        assert span[0] <= 0.22 * 1.15 + 1e-4, span
        assert span[1] <= 0.22 * 1.05 + 1e-4, span
        assert span[2] <= 0.22 * 1.15 + 1e-4, span
        mid_y = float(0.5 * (pts[:, 1].min() + pts[:, 1].max()))
        assert abs(mid_y - 1.56) <= 0.02, mid_y

        tmeta = hybrid_front.compose_hybrid_glb(body, tall_front, out_tall)
        assert tmeta["status"] == "composed" and tmeta["scale"] >= 1.0, tmeta


def test_capsule_double_rotation_and_arm_above_shoulder_repair() -> None:
    import surgical_repair as sr

    raw_witch = {
        "version": 1,
        "asset": {"name": "witch", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"cloth": {"preset": "woven_cloth"}},
        "parts": [
            {"name": "pelvis", "primitive": "beveled_box", "size": [0.22, 0.34, 0.16], "at": [0.0, 0.0, 0.78], "material": "cloth"},
            {"name": "torso", "primitive": "loft", "at": [0.0, 0.0, 0.86], "rot": [0.0, 0.0, 0.0],
             "stations": [{"z": 0.0, "rx": 0.12, "ry": 0.20}, {"z": 0.42, "rx": 0.13, "ry": 0.21}], "material": "cloth"},
            {"name": "head", "primitive": "sphere", "r": 0.12, "at": [0.0, 0.0, 1.40], "material": "cloth"},
            {"name": "broom_handle", "primitive": "capsule", "r": 0.04, "len": 1.2, "axis": "x",
             "at": [0.0, 0.0, 0.74], "rot": [0.0, 90.0, 0.0], "material": "cloth"},
            {"name": "thigh_L", "primitive": "capsule", "r": 0.06, "len": 0.45, "axis": "x",
             "at": [0.10, 0.16, 0.74], "rot": [0.0, 90.0, 0.0], "mirror_y": True, "material": "cloth"},
            {"name": "shin_L", "primitive": "capsule", "r": 0.055, "len": 0.65, "axis": "z",
             "at": [0.30, 0.16, 0.38], "mirror_y": True, "material": "cloth"},
            {"name": "foot_L", "primitive": "beveled_box", "size": [0.24, 0.14, 0.10],
             "at": [0.34, 0.16, 0.05], "mirror_y": True, "material": "cloth"},
            {"name": "upper_arm_L", "primitive": "capsule", "r": 0.05, "len": 0.45, "axis": "z",
             "at": [0.0, 0.28, 1.24], "rot": [0.0, 0.0, 0.0], "mirror_y": True, "material": "cloth"},
        ],
    }
    norm = bs.normalize_blueprint_dict(raw_witch, name="Witch", archetype="biped")
    broom = next(p for p in norm["parts"] if p["name"] == "broom_handle")
    assert broom["axis"] == "z" and broom["rot"] == [0.0, 90.0, 0.0], broom
    blo, bhi = bs.part_world_boxes(broom, 1.0)[0]
    assert (bhi[0] - blo[0]) > 1.1 and (bhi[2] - blo[2]) < 0.15, (blo, bhi)

    findings = bs.audit_blueprint_structure(norm)
    assert any(f["code"] == "ARM_ABOVE_SHOULDER" and f["part"] == "upper_arm_L" for f in findings), findings
    fixed, _log, status = sr.repair_blueprint(norm, max_rounds=3)
    assert status == "clean" or not any(
        f["code"] == "ARM_ABOVE_SHOULDER" for f in bs.audit_blueprint_structure(fixed)
    ), (status, bs.audit_blueprint_structure(fixed))
    arm = next(p for p in fixed["parts"] if p["name"] == "upper_arm_L")
    alo, ahi = bs.part_world_boxes(arm, 1.0)[0]
    assert ahi[2] <= 1.35, (alo, ahi)

    headless = {**norm, "parts": [p for p in norm["parts"] if p["name"] != "head"]}
    assert any(f["code"] == "MISSING_HEAD" for f in bs.audit_blueprint_structure(headless))


def test_stage1_truncation_and_design_spec_fallback_keeps_pbr_out_of_stage2() -> None:
    # Truncated Stage 1 plan with empty saved_points (like Run #278) must never push
    # `sculpted_silhouette` (PBR/outfit) or standing-on-two-legs into Stage 2 skeleton checks.
    spec = bs.build_design_spec(
        "Witch", "witch", "biped",
        {"skeleton_summary": "Seated witch on broom", "structural_parts": [], "saved_points": []},
        brief="Witch on a broom",
    )
    by_id = {sp["id"]: sp for sp in spec["saved_points"]}
    assert by_id["sculpted_silhouette"]["category"] != "skeleton", by_id["sculpted_silhouette"]
    assert "humanoid_posture" not in by_id, by_id
    skel_sps = [sp for sp in spec["saved_points"] if sp.get("category") == "skeleton"]
    assert skel_sps and "pbr" not in skel_sps[0]["q"].lower(), skel_sps


def test_torso_tilt_repair_and_quadruped_drake_head_exemption() -> None:
    import surgical_repair as sr

    drake = {
        "version": 1,
        "asset": {"name": "broken_drake", "category": "quadruped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"scales": {"preset": "scales_chitin"}, "cloth": {"preset": "woven_cloth"}},
        "parts": [
            {"name": "torso_loft", "primitive": "loft", "material": "scales", "at": [0.0, 0.0, 0.62], "rot": [0.0, 90.0, 0.0],
             "stations": [{"z": -0.30, "rx": 0.11, "ry": 0.12}, {"z": 0.30, "rx": 0.11, "ry": 0.12}]},
            {"name": "front_leg_thigh_L", "primitive": "loft", "material": "scales", "at": [0.22, 0.07, 0.41], "rot": [0.0, 90.0, 0.0], "mirror_y": True,
             "stations": [{"z": 0.0, "rx": 0.035, "ry": 0.035}, {"z": 0.28, "rx": 0.045, "ry": 0.045}]},
            {"name": "front_leg_shin_L", "primitive": "capsule", "r": 0.025, "len": 0.24, "axis": "z", "material": "scales", "at": [0.22, 0.07, 0.18], "mirror_y": True},
            {"name": "front_paw_L", "primitive": "sphere", "r": 0.035, "material": "scales", "at": [0.22, 0.07, 0.035], "mirror_y": True},
            {"name": "wing_membrane_L", "primitive": "extrude_poly", "material": "cloth", "at": [0.0, 0.135, 0.66], "rot": [90.0, 0.0, 110.0], "mirror_y": True,
             "points": [[0.0, 0.0], [0.4, 0.0], [0.2, -0.25]], "depth": 0.02, "bevel": 0.004},
        ],
    }
    assert not any(f["code"] == "MISSING_HEAD" for f in bs.audit_blueprint_structure(drake))
    fixed_drake, _log, d_status = sr.repair_blueprint(drake, max_rounds=5)
    assert d_status == "clean", (d_status, bs.audit_blueprint_structure(fixed_drake))

    tilted_witch = {
        "version": 1,
        "asset": {"name": "witch", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"m": {"preset": "woven_cloth"}},
        "parts": [
            {"name": "pelvis", "primitive": "beveled_box", "size": [0.24, 0.34, 0.18], "at": [0.0, 0.0, 0.78], "material": "m"},
            {"name": "spine_torso", "primitive": "loft", "at": [0.0, 0.0, 0.85], "rot": [30.0, 0.0, 0.0], "material": "m",
             "stations": [{"z": 0.0, "rx": 0.12, "ry": 0.18}, {"z": 0.45, "rx": 0.12, "ry": 0.18}]},
            {"name": "head", "primitive": "sphere", "r": 0.12, "at": [0.0, 0.0, 1.42], "material": "m"},
            {"name": "thigh_L", "primitive": "capsule", "r": 0.06, "len": 0.40, "axis": "z", "at": [0.0, 0.14, 0.56], "mirror_y": True, "material": "m"},
            {"name": "shin_L", "primitive": "capsule", "r": 0.05, "len": 0.42, "axis": "z", "at": [0.0, 0.14, 0.21], "mirror_y": True, "material": "m"},
            {"name": "upper_arm_L", "primitive": "capsule", "r": 0.05, "len": 0.36, "axis": "x", "at": [0.16, 0.24, 1.18], "mirror_y": True, "material": "m"},
        ],
    }
    fixed_w, _wlog, w_status = sr.repair_blueprint(tilted_witch, max_rounds=4)
    assert w_status == "clean", (w_status, bs.audit_blueprint_structure(fixed_w))
    torso = next(p for p in fixed_w["parts"] if p["name"] == "spine_torso")
    arm = next(p for p in fixed_w["parts"] if p["name"] == "upper_arm_L")
    assert torso["rot"][0] == 0.0 and torso["rot"][2] == 0.0, torso["rot"]
    assert abs(arm["at"][1]) <= 0.32, arm["at"]


def test_stage2_structural_fallback_proceeds_to_stage3_when_critic_clean() -> None:
    import providers as prov

    good_skel = {
        "version": 1,
        "asset": {"name": "witch_skeleton", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"bone": {"preset": "bone_horn"}},
        "parts": [
            {"name": "pelvis", "primitive": "beveled_box", "size": [0.22, 0.34, 0.16], "at": [0.0, 0.0, 0.78], "material": "bone"},
            {"name": "torso", "primitive": "loft", "at": [0.0, 0.0, 0.86], "rot": [0.0, 0.0, 0.0], "material": "bone",
             "stations": [{"z": 0.0, "rx": 0.12, "ry": 0.18}, {"z": 0.42, "rx": 0.12, "ry": 0.18}]},
            {"name": "head", "primitive": "sphere", "r": 0.12, "at": [0.0, 0.0, 1.40], "material": "bone"},
            {"name": "thigh_L", "primitive": "capsule", "r": 0.06, "len": 0.38, "axis": "z", "at": [0.0, 0.14, 0.56], "mirror_y": True, "material": "bone"},
            {"name": "shin_L", "primitive": "capsule", "r": 0.05, "len": 0.40, "axis": "z", "at": [0.0, 0.14, 0.22], "mirror_y": True, "material": "bone"},
        ],
    }
    good_mesh = json.loads(json.dumps(good_skel))
    good_mesh["asset"]["name"] = "witch"
    good_mesh["materials"] = {"cloth": {"preset": "woven_cloth"}, "skin": {"preset": "skin_warm"}}
    for p in good_mesh["parts"]:
        p["material"] = "skin" if p["name"] == "head" else "cloth"

    class _StubModel:
        provider = prov.Provider(id="nvidia", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="nemotron")
        model = "nvidia/nemotron-test"
        def complete(self, msgs, **_kw):
            sys_m = msgs[0]["content"]
            if "executing Stage 1" in sys_m:
                return json.dumps({
                    "skeleton_summary": "Witch riding broom",
                    "bounds_m": {"length_x": 1.2, "width_y": 0.9, "height_z": 1.72},
                    "structural_parts": [{"part": "torso", "role": "primary", "extends_along": "+Z", "primitive": "loft", "rot_deg": [0, 0, 0], "world_span": "z=0.86..1.28"}],
                    "saved_points": [
                        {"id": "cp_skel", "category": "skeleton", "view": "front", "q": "Bare skeleton grip check?", "want": "yes"},
                        {"id": "cp_final", "category": "silhouette", "view": "three_quarter", "q": "Does finished Witch read clearly?", "want": "yes"},
                    ],
                })
            if "executing Stage 2" in sys_m or "Surgical 3D Blueprint Repair" in sys_m:
                return json.dumps(good_skel)
            return json.dumps(good_mesh)

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "witch_fb" / "v1"
        fake_png = Path(td) / "shot.png"
        fake_png.write_bytes(bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) + bytes(64))
        fake_j = prov.Provider(id="vl", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="fake-vl")

        o_kit, o_render, o_pick = bs.find_kit_binary, bs.render_glb_turnaround, bs.pick_scaffold_vision_judge
        o_jwith, o_cwith = prov.judge_with, prov.critique_with
        stages_hit: list[str] = []
        try:
            bs.find_kit_binary = lambda *_a, **_kw: None
            bs.render_glb_turnaround = lambda *_a, **_kw: [fake_png]
            bs.pick_scaffold_vision_judge = lambda *_a, **_kw: fake_j
            def _jwith(p, man, imgs, **_kw):
                qs = man.get("judge_questions") or []
                is_s2 = str(man.get("id", "")).endswith("/skeleton")
                stages_hit.append("s2" if is_s2 else "s5")
                return {
                    "status": "FAIL" if is_s2 else "PASS",
                    "checks": [{"id": q["id"], "view": "front", "question": q["q"], "want": "yes", "got": "no" if is_s2 else "yes", "ok": not is_s2} for q in qs],
                }
            prov.judge_with = _jwith
            prov.critique_with = lambda *_a, **_kw: {"perceived_subject": "Witch", "silhouette_match": 8, "aesthetic_score": 8.0, "guidance": []}
            _spec, _sk, bp, _cmp, slog, _jp = bs._run_five_stage_once(
                "Witch", "witch", "biped", out_dir,
                brief="Witch on a broom", ordered_attempts=[_StubModel()], remote_ms=[_StubModel()],
                skill_lessons="", providers_path=None, repo_root=ROOT, verify_gate=False,
                max_repairs=1, min_overall_score=50.0,
            )
            assert bp and "s5" in stages_hit, (stages_hit, slog)
            assert slog["stage2_skeleton"]["attempts"][-1]["status"] == "ok_with_vision_warning", slog["stage2_skeleton"]
        finally:
            bs.find_kit_binary, bs.render_glb_turnaround, bs.pick_scaffold_vision_judge = o_kit, o_render, o_pick
            prov.judge_with, prov.critique_with = o_jwith, o_cwith


def test_ref_image_vlm_screen_rejects_off_topic_candidates() -> None:
    import os
    import struct
    import threading
    import zlib
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import providers as prov
    import ref_image

    def _png_bytes() -> bytes:
        w, h = 300, 300
        row = b"\x00" + (b"\x40\x40\x40" * w)
        idat = zlib.compress(row * h)
        def _chk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + _chk(b"IDAT", idat)
            + _chk(b"IEND", b"")
        )

    img_bytes = _png_bytes()
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return
        def do_GET(self):
            if self.path.startswith("/img"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                self.wfile.write(img_bytes)
            elif self.path.startswith("/openverse"):
                body = json.dumps({"results": [{"url": f"http://127.0.0.1:{self.server.server_address[1]}/img", "width": 300, "height": 300}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/wikimedia"):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"query":{"pages":{}}}')
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    prev_ov, prev_wm, prev_k = os.environ.get("AGENTRIG_OPENVERSE_API"), os.environ.get("AGENTRIG_WIKIMEDIA_API"), os.environ.get("NVIDIA_API_KEY")
    orig_choose, orig_judge = prov.choose_judge, prov.judge_with
    verdict = {"ok": False}
    try:
        os.environ["NVIDIA_API_KEY"] = ""
        os.environ["AGENTRIG_OPENVERSE_API"] = f"http://127.0.0.1:{port}/openverse"
        os.environ["AGENTRIG_WIKIMEDIA_API"] = f"http://127.0.0.1:{port}/wikimedia"
        fake_p = prov.Provider(id="local", kind="openai", base_url="http://127.0.0.1:8080/v1", model="gemma-local")
        prov.choose_judge = lambda *_a, **_kw: (fake_p, [{"id": "local", "ok": True}])
        prov.judge_with = lambda *_a, **_kw: {"status": "FAIL" if not verdict["ok"] else "PASS", "checks": [{"id": "front_ref", "ok": verdict["ok"]}]}

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "ref_front.png"
            r_rej = ref_image.resolve_or_fetch_reference("Witch", "Witch on a broom", out_path=out_p, enable_vlm_screen=True)
            assert r_rej["status"] == "skipped" and r_rej["source"] == "vlm_rejected" and not out_p.exists(), r_rej

            verdict["ok"] = True
            r_ok = ref_image.resolve_or_fetch_reference("Witch", "Witch on a broom", out_path=out_p, enable_vlm_screen=True)
            assert r_ok["status"] == "ok" and out_p.is_file(), r_ok
    finally:
        prov.choose_judge, prov.judge_with = orig_choose, orig_judge
        srv.shutdown()
        srv.server_close()
        for k, v in (("AGENTRIG_OPENVERSE_API", prev_ov), ("AGENTRIG_WIKIMEDIA_API", prev_wm), ("NVIDIA_API_KEY", prev_k)):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v



def test_dry_run_filter_and_permanent_404_skip() -> None:
    import yaml
    import providers as prov
    import which_models as wm

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        img = tmp / "probe.png"
        img.write_bytes(b"png")
        dead_404 = prov.Provider(
            id="nim_404", kind="openai", base_url="https://integrate.api.nvidia.com/v1",
            model="nvidia/cosmos-reason2-8b", api_key_env=None, extra_body={},
        )
        local_p = prov.Provider(
            id="llamacpp_gemma", kind="openai", base_url="http://127.0.0.1:8080/v1",
            model="gemma-local", api_key_env=None, extra_body={},
        )
        manifest = {"judge_canary": {"q": "Plate?", "want": "no"}, "judge_questions": []}
        seen: list[str] = []
        orig_ask = jv.ask_image
        orig_cd = prov.JUDGE_COOLDOWN_S
        prov.reset_judge_health()
        try:
            def _fake_ask(_img: Path, _q: str, _key: str, *, model: str = "", endpoint: str = "", **_kw: Any) -> str:
                seen.append(model)
                if "integrate.api.nvidia.com" in endpoint:
                    raise jv.JudgeError("Function 'abc': Not found for account")
                return "no"

            jv.ask_image = _fake_ask
            c1, p1 = prov.choose_judge(manifest, img, providers=[dead_404, local_p], timeout=30)
            assert c1 is not None and c1.id == "llamacpp_gemma", (c1, p1)
            assert seen == ["nvidia/cosmos-reason2-8b", "gemma-local"], seen

            # Even if cooldown drops to 0.0, permanent 404 is NEVER pinged a second time
            seen.clear()
            prov._JUDGE_BAD_UNTIL.clear()
            c2, p2 = prov.choose_judge(manifest, img, providers=[dead_404, local_p], timeout=30)
            assert c2 is not None and c2.id == "llamacpp_gemma"
            assert p2[0]["skipped"] is True and "404" in p2[0]["error"], p2
            assert seen == ["gemma-local"], f"404 model was re-pinged! seen={seen}"
        finally:
            jv.ask_image = orig_ask
            prov.JUDGE_COOLDOWN_S = orig_cd
            prov.reset_judge_health()

        # smoke_test_quick_model returns verified "ok" quick model without probing unknown/404 slugs
        hub_p = prov.Provider(
            id="nim", kind="openai", base_url="https://integrate.api.nvidia.com/v1",
            model="auto", api_key_env=None,
        )
        m_ok = prov.TextModel(hub_p, "nvidia/nemotron-3.5-lightning-30b-a3b")
        m_unprobed = prov.TextModel(hub_p, "nvidia/nemotron-3.5-bolt-e4b")
        probed_unverified: list[str] = []
        orig_tm_h = prov.TextModel.health
        try:
            prov._HEALTH.clear()
            prov._HEALTH_LATENCY.clear()
            prov._HEALTH[(hub_p.base_url.rstrip("/"), m_ok.model)] = "ok"
            prov._HEALTH_LATENCY[(hub_p.base_url.rstrip("/"), m_ok.model)] = 2.1

            def _spy_h(self, *, timeout=None):
                probed_unverified.append(self.model)
                return "bad"

            prov.TextModel.health = _spy_h
            picked = prov.smoke_test_quick_model([m_ok, m_unprobed])
            assert picked is not None and picked.model == m_ok.model, picked
            assert probed_unverified == [], f"re-probed extra models despite verified ok quick model: {probed_unverified}"
        finally:
            prov.TextModel.health = orig_tm_h
            prov._HEALTH.clear()
            prov._HEALTH_LATENCY.clear()

        # which_models.filter_providers_file strips 404 text + vision models and pins working ones
        in_yml = tmp / "in_prov.yml"
        out_yml = tmp / "out_prov.yml"
        in_yml.write_text(yaml.safe_dump({
            "version": 1,
            "judge": [
                {"id": "nvidia_nemotron_vl", "kind": "openai", "base_url": "https://integrate.api.nvidia.com/v1", "model": "bad/vision-404"},
                {"id": "nvidia_vision_auto", "kind": "openai", "base_url": "https://integrate.api.nvidia.com/v1", "model": "auto_nvidia", "prefer": ["bad/vision-404", "good/vision-ok"], "max_probe": 4},
                {"id": "llamacpp_gemma", "kind": "openai", "base_url": "http://127.0.0.1:8080/v1", "model": "gemma-local"},
            ],
            "text": {
                "prefer": ["bad/text-404", "good/text-ok"],
                "discover": True,
                "rotate": True,
                "local_fallback_url": "http://127.0.0.1:8080/v1",
                "local_fallback_model": "gemma-local",
            },
            "decider": {
                "prefer": ["bad/text-404", "good/text-ok"],
                "discover": True,
                "rotate": False,
            },
        }, sort_keys=False), encoding="utf-8")

        orig_complete = prov.TextModel.complete
        orig_nv = prov.nvidia_models
        orig_probe = prov.probe
        try:
            prov.nvidia_models = lambda _hub: ["bad/vision-404", "good/vision-ok", "bad/text-404", "good/text-ok"]

            def _fake_complete(self, *_a, **_kw):
                if "404" in self.model:
                    raise prov.ProviderError("404 Not found")
                return "ok"

            def _fake_probe(provider, *_a, **_kw):
                if "404" in provider.model:
                    return {"id": provider.id, "ok": False, "model": provider.model, "error": "404 Not found"}
                return {"id": provider.id, "ok": True, "model": provider.model, "got": "no"}

            prov.TextModel.complete = _fake_complete
            prov.probe = _fake_probe
            rep = wm.filter_providers_file(in_yml, out_yml, max_probe=6)
            assert rep["text_ok"] == ["good/text-ok"] and rep["text_404_dropped"] == ["bad/text-404"], rep
            assert rep["vision_ok"] == ["good/vision-ok"] and rep["vision_404_dropped"] == ["bad/vision-404"], rep
            out_doc = yaml.safe_load(out_yml.read_text(encoding="utf-8"))
            assert out_doc["text"]["prefer"] == ["good/text-ok"] and out_doc["text"]["discover"] is False, out_doc["text"]
            assert "bad/text-404" in out_doc["text"]["exclude"], out_doc["text"]
            assert [j["model"] for j in out_doc["judge"]] == ["good/vision-ok", "gemma-local"], out_doc["judge"]
        finally:
            prov.TextModel.complete = orig_complete
            prov.nvidia_models = orig_nv
            prov.probe = orig_probe



def test_parallel_assembly_line_isolates_station_retry_and_welds() -> None:
    import yaml
    import assembly_line as asm
    import providers as prov

    station_calls: dict[str, int] = {}

    class _AsmStubModel:
        id = "nvidia_text_auto"
        model = "nvidia/nemotron-asm-test"

        def __init__(self) -> None:
            self.provider = prov.Provider(
                id="nvidia_text",
                kind="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                model="nvidia/nemotron-asm-test",
            )

        def complete(self, msgs, **_kwargs):
            txt = "\n".join(str(m.get("content") or "") for m in msgs)
            if "Stage-1 Visual Understanding" in txt or "STAGE 1" in txt:
                return json.dumps({
                    "subject": "Witch on a broom",
                    "archetype": "biped",
                    "visual_understanding": {"summary": "Witch with pointed hat, flared skirt, and broomstick."},
                    "bounds_target": {"width_x": 1.35, "depth_y": 0.50, "height_z": 2.05},
                    "skeleton_landmarks": [
                        {"part": "legs", "purpose": "boots and legs"},
                        {"part": "torso", "purpose": "bodice and flared skirt"},
                        {"part": "head", "purpose": "head and witch hat"},
                        {"part": "arms", "purpose": "arms reaching broom"},
                        {"part": "broom", "purpose": "horizontal witch broom"},
                    ],
                    "mesh_covering": [],
                    "skin_and_tone": {"palette": {"hat_felt": [0.28, 0.24, 0.34], "cloak": [0.30, 0.22, 0.36], "skin": [0.76, 0.62, 0.50], "wood": [0.46, 0.30, 0.18]}},
                    "saved_points": [
                        {"id": "cp_hat", "view": "three_quarter", "category": "feature", "q": "Does she wear a tall pointed hat?", "want": "yes"},
                        {"id": "cp_broom", "view": "side_left", "category": "feature", "q": "Does she hold a horizontal broom?", "want": "yes"},
                    ],
                })
            if "Build sub-assembly station" in txt:
                if "(`legs_and_feet`)" in txt:
                    station_calls["legs_and_feet"] = station_calls.get("legs_and_feet", 0) + 1
                    return json.dumps({
                        "materials": {"boot_leather": {"preset": "stitched_leather", "tint": [0.26, 0.22, 0.24], "roughness": 0.55}},
                        "parts": [
                            {"name": "foot_L", "primitive": "beveled_box", "material": "boot_leather", "at": [0.05, 0.12, 0.04], "size": [0.18, 0.09, 0.08], "mirror_y": True},
                            {"name": "shin_L", "primitive": "capsule", "material": "boot_leather", "at": [0.0, 0.12, 0.26], "r": 0.045, "len": 0.34, "axis": "z", "mirror_y": True},
                            {"name": "thigh_L", "primitive": "capsule", "material": "boot_leather", "at": [0.0, 0.12, 0.64], "r": 0.058, "len": 0.34, "axis": "z", "mirror_y": True},
                        ],
                    })
                if "(`torso_and_skirt`)" in txt:
                    station_calls["torso_and_skirt"] = station_calls.get("torso_and_skirt", 0) + 1
                    return json.dumps({
                        "materials": {"cloak": {"preset": "woven_cloth", "tint": [0.30, 0.22, 0.38], "roughness": 0.78}},
                        "parts": [
                            {"name": "skirt", "primitive": "loft", "material": "cloak", "at": [0.0, 0.0, 0.48], "stations": [{"z": 0.0, "rx": 0.28, "ry": 0.32}, {"z": 0.42, "rx": 0.14, "ry": 0.16}]},
                            {"name": "pelvis", "primitive": "beveled_box", "material": "cloak", "at": [0.0, 0.0, 0.88], "size": [0.22, 0.26, 0.14]},
                            {"name": "torso", "primitive": "loft", "material": "cloak", "at": [0.0, 0.0, 0.94], "stations": [{"z": 0.0, "rx": 0.11, "ry": 0.13}, {"z": 0.48, "rx": 0.13, "ry": 0.18}]},
                        ],
                    })
                if "(`head_and_headwear`)" in txt:
                    n = station_calls.get("head_and_headwear", 0) + 1
                    station_calls["head_and_headwear"] = n
                    if n == 1:
                        # Attempt 1 fails isolated station gate (missing required `head` part)
                        return json.dumps({
                            "materials": {"skin": {"preset": "matte_rubber", "tint": [0.76, 0.62, 0.50], "roughness": 0.65}},
                            "parts": [
                                {"name": "neck", "primitive": "capsule", "material": "skin", "at": [0.0, 0.0, 1.48], "r": 0.04, "len": 0.10, "axis": "z"},
                                {"name": "hat_brim", "primitive": "lathe", "material": "skin", "at": [0.0, 0.0, 1.70], "profile": [[0.25, 0.0], [0.25, 0.03], [0.01, 0.03]]},
                            ],
                        })
                    # Attempt 2 succeeds cleanly with Run #286 hat_brim normalized cleanly
                    return json.dumps({
                        "materials": {
                            "skin": {"preset": "matte_rubber", "tint": [0.76, 0.62, 0.50], "roughness": 0.65},
                            "hat_felt": {"preset": "woven_cloth", "tint": [0.28, 0.24, 0.34], "roughness": 0.85},
                        },
                        "parts": [
                            {"name": "neck", "primitive": "capsule", "material": "skin", "at": [0.0, 0.0, 1.48], "r": 0.04, "len": 0.10, "axis": "z"},
                            {"name": "head", "primitive": "loft", "material": "skin", "at": [0.0, 0.0, 1.52], "stations": [{"z": 0.0, "rx": 0.08, "ry": 0.09}, {"z": 0.20, "rx": 0.07, "ry": 0.08}]},
                            {"name": "eye_L", "primitive": "sphere", "material": "skin", "at": [0.08, 0.04, 1.62], "r": 0.015, "mirror_y": True},
                            {"name": "hat_brim", "primitive": "lathe", "material": "hat_felt", "at": [0.0, 0.0, 0.0], "profile": [[0.32, 1.70], [0.32, 1.70], [0.26, 1.73], [0.0, 1.74]]},
                            {"name": "hat_cone", "primitive": "cone", "material": "hat_felt", "at": [0.0, 0.0, 1.73], "r_bottom": 0.12, "r_top": 0.01, "h": 0.36},
                        ],
                    })
                if "(`arms_and_hands`)" in txt:
                    station_calls["arms_and_hands"] = station_calls.get("arms_and_hands", 0) + 1
                    return json.dumps({
                        "materials": {"cloak": {"preset": "woven_cloth", "tint": [0.30, 0.22, 0.38], "roughness": 0.78}},
                        "parts": [
                            {"name": "upper_arm_L", "primitive": "capsule", "material": "cloak", "at": [0.04, 0.20, 1.24], "r": 0.04, "len": 0.24, "axis": "z", "mirror_y": True},
                            {"name": "forearm_L", "primitive": "capsule", "material": "cloak", "at": [0.14, 0.18, 1.04], "rot": [0.0, 35.0, 0.0], "r": 0.032, "len": 0.22, "axis": "z", "mirror_y": True},
                            {"name": "hand_L", "primitive": "beveled_box", "material": "cloak", "at": [0.22, 0.14, 0.94], "size": [0.08, 0.05, 0.06], "mirror_y": True},
                        ],
                    })
                if "(`props_and_accessories`)" in txt:
                    station_calls["props_and_accessories"] = station_calls.get("props_and_accessories", 0) + 1
                    return json.dumps({
                        "materials": {
                            "wood": {"preset": "carved_wood", "tint": [0.46, 0.30, 0.18], "roughness": 0.65},
                            "straw": {"preset": "woven_cloth", "tint": [0.68, 0.56, 0.30], "roughness": 0.90},
                        },
                        "parts": [
                            {"name": "broom_handle", "primitive": "capsule", "material": "wood", "at": [0.05, 0.0, 0.92], "rot": [0.0, 90.0, 0.0], "r": 0.022, "len": 1.30, "axis": "z"},
                            {"name": "broom_bristles", "primitive": "cone", "material": "straw", "at": [-0.72, 0.0, 0.92], "rot": [0.0, -90.0, 0.0], "r_bottom": 0.11, "r_top": 0.03, "h": 0.30},
                        ],
                    })
            if "STAGE 4" in txt or "SKIN" in txt:
                return json.dumps({"materials": {}, "parts": []})
            return "{}"

    # Verify partial_usable guard: core station failure must NOT mark partial_usable=True
    res_core_fail = asm.assemble_stations("Witch", "biped", [
        {"station": {"id": "legs_and_feet"}, "ok": True, "blueprint": {"materials": {}, "parts": [{"name": "foot_L", "primitive": "beveled_box", "at": [0.0, 0.12, 0.04], "size": [0.16, 0.08, 0.08], "mirror_y": True}]}},
        {"station": {"id": "head_and_headwear"}, "ok": False, "blueprint": {"materials": {}, "parts": [{"name": "bad_part", "primitive": "sphere", "at": [0, 0, 1.6], "r": 0.1}]}},
    ])[0]
    assert all(p["name"] != "bad_part" for p in res_core_fail["parts"]), "assemble_stations must drop failed station parts"

    orig_cmp = bs.compare_final_against_spec
    orig_ren = bs.render_glb_turnaround
    orig_pro = bs._promote_scaffold_output
    try:
        bs.render_glb_turnaround = lambda *_a, **_kw: []
        bs._promote_scaffold_output = lambda *_a, **_kw: False
        bs.compare_final_against_spec = lambda *_a, **_kw: ({
            "status": "pass",
            "passed": 2,
            "total": 2,
            "overall_score": 88.0,
            "threshold_passed": True,
            "missed_points": [],
            "guidance": [],
        }, None)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "witch_asm"
            res = bs.scaffold_new_recipe(
                "Witch",
                out_dir=out_dir,
                brief="Witch on a broom",
                models=[_AsmStubModel()],
                repo_root=ROOT,
                verify_gate=False,
                staged_pipeline=True,
                assembly_line=True,
                auto_reference=False,
                hybrid_front=False,
            )
            st_log = res.get("stages") or {}
            assert st_log.get("assembly_line", {}).get("passed_stations") == 5, st_log
            assert st_log.get("stage2_skeleton", {}).get("status") == "assembly_line_approved", st_log
            assert station_calls["head_and_headwear"] == 2, f"expected isolated retry on head only: {station_calls}"
            assert station_calls["legs_and_feet"] == 1, f"expected zero wasted retries on passing legs: {station_calls}"
            assert station_calls["torso_and_skirt"] == 1, station_calls
            assert station_calls["arms_and_hands"] == 1, station_calls
            assert station_calls["props_and_accessories"] == 1, station_calls

            bp_doc = yaml.safe_load((out_dir / "blueprint.yml").read_text(encoding="utf-8"))
            boxes = {p["name"]: bs.part_world_boxes(p)[0] for p in bp_doc["parts"] if bs.part_world_boxes(p)}
            assert "torso" in boxes and "hat_brim" in boxes and "broom_handle" in boxes, sorted(boxes)
            # Socket weld check: pelvis stays anchored right onto thigh top (~0.80), NOT lifted by skirt hem!
            assert abs(boxes["pelvis"][0][2] - (boxes["thigh_L"][1][2] - 0.04)) < 0.12, (
                f"pelvis min_z={boxes['pelvis'][0][2]:.2f} vs thigh top={boxes['thigh_L'][1][2]:.2f}"
            )
            # Head welded onto neck/torso top cleanly
            assert boxes["head"][0][2] < boxes["torso"][1][2] + 0.15, (boxes["head"], boxes["torso"])
            # Arm stays below torso top (not skewed by wide skirt)
            assert boxes["upper_arm_L"][1][2] <= boxes["torso"][1][2] + 0.08, (boxes["upper_arm_L"], boxes["torso"])
    finally:
        bs.compare_final_against_spec = orig_cmp
        bs.render_glb_turnaround = orig_ren
        bs._promote_scaffold_output = orig_pro




def test_ant_model_mistakes_fixed_across_stations_and_stage4_locked() -> None:
    """Stress-test real 30B 'ant model' failures: Run 280/282/286 bugs + toothpick torso + upside-down hat + Stage-4 sabotage."""
    import yaml
    import providers as prov

    calls: dict[str, int] = {}

    class _AntModel:
        id = "nim_30b_ant"
        model = "nvidia/nemotron-3.5-lightning-30b-a3b"

        def __init__(self) -> None:
            self.provider = prov.Provider(
                id="nim",
                kind="openai",
                base_url="https://integrate.api.nvidia.com/v1",
                model="nvidia/nemotron-3.5-lightning-30b-a3b",
            )

        def complete(self, msgs, **_kwargs):
            txt = "\n".join(str(m.get("content") or "") for m in msgs)
            if "Stage-1 Visual Understanding" in txt or "STAGE 1" in txt:
                return json.dumps({
                    "subject": "Witch on a broom",
                    "archetype": "biped",
                    "visual_understanding": {"summary": "Witch with pointed hat and broom."},
                    "bounds_target": {"width_x": 1.35, "depth_y": 0.50, "height_z": 2.05},
                    "skeleton_landmarks": [],
                    "mesh_covering": [],
                    "skin_and_tone": {"palette": {"cloak": [0.28, 0.22, 0.34], "skin": [0.75, 0.60, 0.48]}},
                    "saved_points": [{"id": "cp_witch", "view": "three_quarter", "category": "feature", "q": "Witch?", "want": "yes"}],
                })
            if "Build sub-assembly station" in txt:
                if "(`legs_and_feet`)" in txt:
                    calls["legs"] = calls.get("legs", 0) + 1
                    # Ant mistakes: foot forgot mirror_y + floats; shin & thigh inverted AND collapsed at Y=0 + double-offset loft
                    return json.dumps({
                        "materials": {"boot": {"preset": "stitched_leather", "tint": [0.05, 0.05, 0.05], "roughness": 0.5}},
                        "parts": [
                            {"name": "foot_L", "primitive": "beveled_box", "material": "boot", "at": [0.05, 0.12, 0.14], "size": [0.18, 0.09, 0.08], "mirror_y": False},
                            {"name": "thigh_L", "primitive": "capsule", "material": "boot", "at": [0.0, 0.0, 0.24], "r": 0.06, "len": 0.32, "axis": "z", "mirror_y": True},
                            {"name": "shin_L", "primitive": "loft", "material": "boot", "at": [0.0, 0.0, 0.62], "mirror_y": True, "stations": [{"z": 0.62, "rx": 0.045, "ry": 0.045}, {"z": 0.96, "rx": 0.055, "ry": 0.055}]},
                        ],
                    })
                if "(`torso_and_skirt`)" in txt:
                    n = calls.get("torso", 0) + 1
                    calls["torso"] = n
                    if n == 1:
                        # Attempt 1: Run #286 toothpick stick torso (rx=0.06, ry=0.06) -> MUST reject & retry!
                        return json.dumps({
                            "materials": {"cloak": {"preset": "woven_cloth", "tint": [0.28, 0.22, 0.34], "roughness": 0.8}},
                            "parts": [
                                {"name": "pelvis", "primitive": "beveled_box", "material": "cloak", "at": [0.0, 0.0, 0.88], "size": [0.22, 0.24, 0.12]},
                                {"name": "torso", "primitive": "loft", "material": "cloak", "at": [0.0, 0.0, 0.94], "stations": [{"z": 0.0, "rx": 0.06, "ry": 0.06}, {"z": 0.50, "rx": 0.06, "ry": 0.06}]},
                            ],
                        })
                    # Attempt 2: full chest + skirt + off-center Y pelvis + slight Z gap
                    return json.dumps({
                        "materials": {"cloak": {"preset": "woven_cloth", "tint": [0.06, 0.05, 0.08], "roughness": 0.8}},
                        "parts": [
                            {"name": "skirt", "primitive": "loft", "material": "cloak", "at": [0.0, 0.0, 0.48], "stations": [{"z": 0.0, "rx": 0.26, "ry": 0.30}, {"z": 0.42, "rx": 0.14, "ry": 0.16}]},
                            {"name": "pelvis", "primitive": "beveled_box", "material": "cloak", "at": [0.0, 0.06, 0.80], "size": [0.22, 0.26, 0.14]},
                            {"name": "torso", "primitive": "loft", "material": "cloak", "at": [0.0, 0.0, 0.94], "stations": [{"z": 0.0, "rx": 0.11, "ry": 0.14}, {"z": 0.48, "rx": 0.13, "ry": 0.18}]},
                        ],
                    })
                if "(`head_and_headwear`)" in txt:
                    calls["head"] = calls.get("head", 0) + 1
                    # Ant mistakes ALL at once: cardboard extrude_poly neck, eye at -X hand height, dup lathe hat_brim, upside-down hat_cone
                    return json.dumps({
                        "materials": {
                            "skin": {"preset": "matte_rubber", "tint": [0.76, 0.62, 0.50], "roughness": 0.65},
                            "hat_felt": {"preset": "woven_cloth", "tint": [0.04, 0.04, 0.04], "roughness": 0.85},
                        },
                        "parts": [
                            {"name": "neck", "primitive": "extrude_poly", "material": "skin", "at": [0.0, 0.0, 1.48], "points": [[0.0, -0.05], [0.0, 0.05], [0.10, 0.05], [0.10, -0.05]], "depth": 0.04},
                            {"name": "head", "primitive": "loft", "material": "skin", "at": [0.0, 0.0, 1.58], "stations": [{"z": 0.0, "rx": 0.08, "ry": 0.09}, {"z": 0.20, "rx": 0.07, "ry": 0.08}]},
                            {"name": "eye_L", "primitive": "sphere", "material": "skin", "at": [-0.08, 0.04, 1.25], "r": 0.015, "mirror_y": True},
                            {"name": "hat_brim", "primitive": "lathe", "material": "hat_felt", "at": [0.0, 0.0, 0.0], "profile": [[0.38, 1.80], [0.38, 1.80], [0.30, 1.83], [0.0, 1.84]]},
                            {"name": "hat_cone", "primitive": "cone", "material": "hat_felt", "at": [0.0, 0.0, 1.95], "r_bottom": 0.01, "r_top": 0.13, "h": 0.36},
                        ],
                    })
                if "(`arms_and_hands`)" in txt:
                    calls["arms"] = calls.get("arms", 0) + 1
                    # Ant mistakes: shoulder-centered upper arm, Y=0 collapsed, overhead forearm, hand_left/hand_right clones
                    return json.dumps({
                        "materials": {"cloak": {"preset": "woven_cloth", "tint": [0.30, 0.22, 0.38], "roughness": 0.78}},
                        "parts": [
                            {"name": "upper_arm_L", "primitive": "capsule", "material": "cloak", "at": [0.04, 0.0, 1.38], "r": 0.04, "len": 0.24, "axis": "z", "mirror_y": False},
                            {"name": "forearm_L", "primitive": "capsule", "material": "cloak", "at": [0.14, 0.0, 1.82], "rot": [0.0, 35.0, 0.0], "r": 0.032, "len": 0.22, "axis": "z", "mirror_y": True},
                            {"name": "hand", "primitive": "beveled_box", "material": "cloak", "at": [0.22, 0.14, 1.92], "size": [0.08, 0.05, 0.06], "mirror_y": True},
                            {"name": "hand_left", "primitive": "beveled_box", "material": "cloak", "at": [0.22, 0.14, 1.92], "size": [0.08, 0.05, 0.06], "mirror_y": False},
                            {"name": "hand_right", "primitive": "beveled_box", "material": "cloak", "at": [0.22, -0.14, 1.92], "size": [0.08, 0.05, 0.06], "mirror_y": False},
                        ],
                    })
                if "(`props_and_accessories`)" in txt:
                    calls["props"] = calls.get("props", 0) + 1
                    # Ant mistakes: capsule(axis='y') sideways broom handle + off-center Y + floating bristles
                    return json.dumps({
                        "materials": {"wood": {"preset": "carved_wood", "tint": [0.46, 0.30, 0.18], "roughness": 0.65}},
                        "parts": [
                            {"name": "broom_handle", "primitive": "capsule", "material": "wood", "at": [0.05, 0.18, 0.92], "rot": [0.0, 90.0, 0.0], "r": 0.022, "len": 1.30, "axis": "y"},
                            {"name": "broom_bristles", "primitive": "cone", "material": "wood", "at": [-0.90, 0.0, 0.92], "rot": [0.0, -90.0, 0.0], "r_bottom": 0.11, "r_top": 0.03, "h": 0.30},
                        ],
                    })
            if "STAGE 4" in txt or "SKIN" in txt or "material" in txt.lower():
                # Stage-4 ant tries to overwrite torso into a 4cm toothpick cylinder AND change hat_felt!
                # preserve_geometry=True MUST update hat_felt material while preserving assembled geometry!
                return json.dumps({
                    "materials": {"hat_felt": {"preset": "woven_cloth", "tint": [0.34, 0.24, 0.44], "roughness": 0.80}},
                    "parts": [
                        {"name": "foot_L", "primitive": "beveled_box", "material": "boot", "at": [0.05, 0.12, 0.04], "size": [0.18, 0.09, 0.08], "mirror_y": True},
                        {"name": "thigh_L", "primitive": "capsule", "material": "boot", "at": [0.0, 0.12, 0.64], "r": 0.06, "len": 0.32, "axis": "z", "mirror_y": True},
                        {"name": "shin_L", "primitive": "capsule", "material": "boot", "at": [0.0, 0.12, 0.26], "r": 0.045, "len": 0.34, "axis": "z", "mirror_y": True},
                        {"name": "skirt", "primitive": "beveled_box", "material": "cloak", "at": [0.0, 0.0, 0.68], "size": [0.2, 0.2, 0.2]},
                        {"name": "pelvis", "primitive": "beveled_box", "material": "cloak", "at": [0.0, 0.0, 0.88], "size": [0.22, 0.26, 0.14]},
                        {"name": "torso", "primitive": "loft", "material": "cloak", "at": [0.0, 0.0, 0.94], "stations": [{"z": 0.0, "rx": 0.02, "ry": 0.02}, {"z": 0.48, "rx": 0.02, "ry": 0.02}]},
                        {"name": "neck", "primitive": "capsule", "material": "skin", "at": [0.0, 0.0, 1.48], "r": 0.04, "len": 0.10, "axis": "z"},
                        {"name": "head", "primitive": "sphere", "material": "skin", "at": [0.0, 0.0, 1.62], "r": 0.10},
                        {"name": "eye_L", "primitive": "sphere", "material": "skin", "at": [0.08, 0.04, 1.63], "r": 0.015, "mirror_y": True},
                        {"name": "hat_brim", "primitive": "lathe", "material": "hat_felt", "at": [0.0, 0.0, 1.72], "profile": [[0.3, 0.0], [0.2, 0.03]]},
                        {"name": "hat_cone", "primitive": "cone", "material": "hat_felt", "at": [0.0, 0.0, 1.75], "r_bottom": 0.13, "r_top": 0.01, "h": 0.36},
                        {"name": "upper_arm_L", "primitive": "capsule", "material": "cloak", "at": [0.04, 0.20, 1.24], "r": 0.04, "len": 0.24, "axis": "z", "mirror_y": True},
                        {"name": "forearm_L", "primitive": "capsule", "material": "cloak", "at": [0.14, 0.18, 1.04], "r": 0.03, "len": 0.22, "axis": "z", "mirror_y": True},
                        {"name": "hand", "primitive": "beveled_box", "material": "cloak", "at": [0.22, 0.14, 0.94], "size": [0.08, 0.05, 0.06], "mirror_y": True},
                        {"name": "broom_handle", "primitive": "capsule", "material": "wood", "at": [0.05, 0.0, 0.92], "rot": [0.0, 90.0, 0.0], "r": 0.022, "len": 1.30, "axis": "z"},
                        {"name": "broom_bristles", "primitive": "cone", "material": "wood", "at": [-0.72, 0.0, 0.92], "rot": [0.0, -90.0, 0.0], "r_bottom": 0.11, "r_top": 0.03, "h": 0.30},
                    ],
                })
            return "{}"

    orig_cmp = bs.compare_final_against_spec
    orig_ren = bs.render_glb_turnaround
    orig_pro = bs._promote_scaffold_output
    try:
        bs.render_glb_turnaround = lambda *_a, **_kw: []
        bs._promote_scaffold_output = lambda *_a, **_kw: False
        bs.compare_final_against_spec = lambda *_a, **_kw: ({
            "status": "pass",
            "passed": 1,
            "total": 1,
            "overall_score": 90.0,
            "threshold_passed": True,
            "missed_points": [],
            "guidance": [],
        }, None)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ant_witch"
            res = bs.scaffold_new_recipe(
                "Witch",
                out_dir=out_dir,
                brief="Witch on a broom",
                models=[_AntModel()],
                repo_root=ROOT,
                verify_gate=False,
                staged_pipeline=True,
                assembly_line=True,
                auto_reference=False,
                hybrid_front=False,
            )
            st_log = res.get("stages") or {}
            assert st_log.get("assembly_line", {}).get("passed_stations") == 5, st_log
            assert calls["torso"] == 2, f"expected toothpick torso rejection + retry: {calls}"

            bp_doc = yaml.safe_load((out_dir / "blueprint.yml").read_text(encoding="utf-8"))
            by_name = {p["name"]: p for p in bp_doc["parts"]}
            boxes = {p["name"]: bs.part_world_boxes(p)[0] for p in bp_doc["parts"] if bs.part_world_boxes(p)}

            # Verify ant fixes + Stage-4 geometry lock:
            assert by_name["foot_L"]["mirror_y"] is True, by_name["foot_L"]
            assert 0.5 * (boxes["thigh_L"][0][2] + boxes["thigh_L"][1][2]) > 0.5 * (boxes["shin_L"][0][2] + boxes["shin_L"][1][2]) + 0.05
            assert (boxes["torso"][1][1] - boxes["torso"][0][1]) >= 0.24, f"Stage-4 sabotage flattened torso! {boxes['torso']}"
            assert by_name["neck"]["primitive"] == "capsule", by_name["neck"]
            assert 0.5 * (boxes["eye_L"][0][0] + boxes["eye_L"][1][0]) > 0.02, boxes["eye_L"]
            assert by_name["hat_cone"]["r_bottom"] > by_name["hat_cone"]["r_top"], by_name["hat_cone"]
            assert boxes["forearm_L"][1][2] <= boxes["torso"][1][2] + 0.06, boxes["forearm_L"]
            assert by_name["broom_handle"]["axis"] == "z", by_name["broom_handle"]
            assert max(bp_doc["materials"]["hat_felt"]["tint"]) >= 0.24, bp_doc["materials"]["hat_felt"]
            assert bp_doc["materials"]["hat_felt"]["tint"] == [0.34, 0.24, 0.44], "Stage-4 material update should apply while locking geometry"
            assert not bs.audit_blueprint_structure(bp_doc), bs.audit_blueprint_structure(bp_doc)
    finally:
        bs.compare_final_against_spec = orig_cmp
        bs.render_glb_turnaround = orig_ren
        bs._promote_scaffold_output = orig_pro




def test_all_archetypes_assembly_line_and_ant_repairs() -> None:
    """Verify assembly line generalizes beyond bipeds: quadrupeds (with wings), wheeled vehicles, craft, architecture, and props."""
    import assembly_line as asm

    kit_bin = bs.find_kit_binary(ROOT)

    # 1. Quadruped ("Fire Dragon"): vertical torso rot=[0,0,0], inverted rear leg, front leg at X=0, missing mirror_y, plus wings
    q_stations = asm.plan_assembly_stations("Fire Dragon", "quadruped", "Winged dragon")
    assert [s["id"] for s in q_stations] == ["front_legs", "rear_legs", "torso_and_tail", "head_and_neck", "wings_and_crest"], q_stations
    q_res = []
    q_payloads = {
        "front_legs": {"materials": {"scale": {"preset": "scales_chitin", "tint": [0.45, 0.20, 0.18], "roughness": 0.5}}, "parts": [
            {"name": "paw_FL", "primitive": "beveled_box", "material": "scale", "at": [0.0, 0.0, 0.10], "size": [0.10, 0.08, 0.06], "mirror_y": False},
            {"name": "shin_FL", "primitive": "capsule", "material": "scale", "at": [0.0, 0.11, 0.22], "r": 0.04, "len": 0.22, "axis": "z", "mirror_y": True},
        ]},
        "rear_legs": {"materials": {"scale": {"preset": "scales_chitin", "tint": [0.45, 0.20, 0.18], "roughness": 0.5}}, "parts": [
            {"name": "paw_RL", "primitive": "beveled_box", "material": "scale", "at": [-0.30, 0.11, 0.03], "size": [0.10, 0.08, 0.06], "mirror_y": True},
            {"name": "thigh_RL", "primitive": "capsule", "material": "scale", "at": [-0.30, 0.11, 0.18], "r": 0.055, "len": 0.22, "axis": "z", "mirror_y": True},
            {"name": "shin_RL", "primitive": "capsule", "material": "scale", "at": [-0.30, 0.11, 0.42], "r": 0.04, "len": 0.22, "axis": "z", "mirror_y": True},
        ]},
        "torso_and_tail": {"materials": {"scale": {"preset": "scales_chitin", "tint": [0.45, 0.20, 0.18], "roughness": 0.5}}, "parts": [
            # Ant forgot rot=[0,90,0], so loft stands upright vertically instead of horizontal along X
            {"name": "torso", "primitive": "loft", "material": "scale", "at": [0.0, 0.0, 0.45], "stations": [{"z": 0.0, "rx": 0.14, "ry": 0.14}, {"z": 0.72, "rx": 0.16, "ry": 0.16}]},
            {"name": "tail", "primitive": "capsule", "material": "scale", "at": [-0.52, 0.0, 0.50], "rot": [0.0, -90.0, 0.0], "r": 0.04, "len": 0.35, "axis": "z"},
        ]},
        "head_and_neck": {"materials": {"scale": {"preset": "scales_chitin", "tint": [0.45, 0.20, 0.18], "roughness": 0.5}}, "parts": [
            {"name": "neck", "primitive": "capsule", "material": "scale", "at": [0.45, 0.0, 0.68], "rot": [0.0, 50.0, 0.0], "r": 0.06, "len": 0.24, "axis": "z"},
            {"name": "head", "primitive": "beveled_box", "material": "scale", "at": [0.64, 0.0, 0.80], "size": [0.20, 0.14, 0.14]},
        ]},
        "wings_and_crest": {"materials": {"wing": {"preset": "stitched_leather", "tint": [0.55, 0.24, 0.20], "roughness": 0.6}}, "parts": [
            {"name": "wing_L", "primitive": "beveled_box", "material": "wing", "at": [0.0, 0.26, 0.72], "size": [0.35, 0.40, 0.04], "mirror_y": True},
        ]},
    }
    for st in q_stations:
        ok, msg, nbp, _c = asm._validate_station_blueprint(st, q_payloads[st["id"]], name="Fire Dragon", archetype="quadruped", kit_bin=kit_bin)
        assert ok, f"{st['id']} failed: {msg}"
        q_res.append({"station": st, "ok": True, "blueprint": nbp})
    q_asm, _qlog = asm.assemble_stations("Fire Dragon", "quadruped", q_res)
    q_by = {p["name"]: p for p in q_asm["parts"]}
    assert q_by["paw_FL"]["mirror_y"] is True and q_by["paw_FL"]["at"][0] > 0.08, q_by["paw_FL"]
    assert q_by["torso"]["rot"] == [0.0, 90.0, 0.0], f"quadruped vertical torso must rotate fore-aft: {q_by['torso']}"
    assert bs.part_world_boxes(q_by["thigh_RL"])[0][0][2] > bs.part_world_boxes(q_by["paw_RL"])[0][0][2], "thigh stacked above paw"

    # 2. Wheeled Vehicle ("Rescue Firetruck"): ant uses beveled_box wheels without mirror_y
    v_stations = asm.plan_assembly_stations("Rescue Firetruck", "vehicle", "Red firetruck with ladder")
    assert v_stations[0]["id"] == "wheels_and_axles", v_stations
    w_ok, w_msg, w_bp, _ = asm._validate_station_blueprint(
        v_stations[0],
        {"materials": {"rubber": {"preset": "matte_rubber", "tint": [0.22, 0.22, 0.24], "roughness": 0.7}}, "parts": [
            {"name": "wheel_FL", "primitive": "beveled_box", "material": "rubber", "at": [1.5, 0.0, 0.4], "size": [0.80, 0.28, 0.80], "mirror_y": False},
            {"name": "wheel_RL", "primitive": "beveled_box", "material": "rubber", "at": [-1.5, 0.85, 0.4], "size": [0.80, 0.28, 0.80], "mirror_y": True},
        ]},
        name="Rescue Firetruck",
        archetype="vehicle",
        kit_bin=kit_bin,
    )
    assert w_ok, f"wheels failed: {w_msg}"
    for wp in w_bp["parts"]:
        assert wp["primitive"] == "lathe" and wp["mirror_y"] is True and wp["at"][1] >= 0.45, wp

    # 3. Non-wheeled Craft ("Starlight Spaceship"): must route to hull_and_keel, NOT wheels_and_axles
    s_stations = asm.plan_assembly_stations("Starlight Spaceship", "vehicle", "Sleek sci-fi starship")
    assert [s["id"] for s in s_stations] == ["hull_and_keel", "cockpit_and_superstructure", "wings_and_thrusters"], s_stations

    # 4. Architecture ("Stone Keep") & 5. Generic Prop ("Golden Trophy") station welding
    arch_stations = asm.plan_assembly_stations("Stone Keep", "architecture", "Medieval castle keep")
    assert [s["id"] for s in arch_stations] == ["foundation_and_plinth", "walls_and_gate", "corner_towers", "central_keep"], arch_stations
    arch_bp, _ = asm.assemble_stations("Stone Keep", "architecture", [
        {"station": {"id": "foundation_and_plinth"}, "ok": True, "blueprint": {"materials": {}, "parts": [{"name": "plinth", "primitive": "beveled_box", "at": [0, 0, 0.2], "size": [2.0, 2.0, 0.4]}]}},
        {"station": {"id": "walls_and_gate"}, "ok": True, "blueprint": {"materials": {}, "parts": [{"name": "wall", "primitive": "beveled_box", "at": [0, 0, 2.5], "size": [1.8, 1.8, 1.4]}]}},
    ])
    wall_box = bs.part_world_boxes(next(p for p in arch_bp["parts"] if p["name"] == "wall"))[0]
    assert wall_box[0][2] < 0.42, f"architecture wall remained floating above plinth: {wall_box}"

    prop_stations = asm.plan_assembly_stations("Golden Trophy", "prop_creature", "Ornate victory cup")
    assert [s["id"] for s in prop_stations] == ["base_support", "main_body", "upper_details"], prop_stations
    prop_bp, _ = asm.assemble_stations("Golden Trophy", "prop_creature", [
        {"station": {"id": "base_support"}, "ok": True, "blueprint": {"materials": {}, "parts": [{"name": "plinth_base", "primitive": "beveled_box", "at": [0, 0, 0.15], "size": [0.4, 0.4, 0.3]}]}},
        {"station": {"id": "main_body"}, "ok": True, "blueprint": {"materials": {}, "parts": [{"name": "cup_stem", "primitive": "capsule", "at": [0, 0, 1.5], "r": 0.08, "len": 0.4}]}},
        {"station": {"id": "upper_details"}, "ok": True, "blueprint": {"materials": {}, "parts": [{"name": "crown_rim", "primitive": "torus", "at": [0, 0, 3.0], "major_r": 0.18, "minor_r": 0.03}]}},
    ])
    stem_box = bs.part_world_boxes(next(p for p in prop_bp["parts"] if p["name"] == "cup_stem"))[0]
    rim_box = bs.part_world_boxes(next(p for p in prop_bp["parts"] if p["name"] == "crown_rim"))[0]
    assert stem_box[0][2] < 0.32 and rim_box[0][2] < stem_box[1][2] + 0.05, (stem_box, rim_box)




def test_model_selection_prefers_stronger_models_over_small_ants() -> None:
    """Dry-run & candidate ranking must probe past initial 404s and rank large models ahead of 30B/4B ants."""
    import os
    import tempfile
    import yaml
    import providers as prov
    import which_models as wm

    orig_nv = prov.nvidia_models
    orig_complete = prov.TextModel.complete
    orig_probe = prov.probe
    try:
        # Simulate NIM catalog returning 404 dead models, small 4B/30B models, AND large capable models
        prov.nvidia_models = lambda _p: [
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "meta/llama-3.3-70b-instruct",
            "qwen/qwen3-235b-a22b",
            "deepseek-ai/deepseek-v3.2",
            "qwen/qwen3.5-122b-a10b",
            "google/gemma-3-4b-it",
        ]

        def _fake_complete(self, _msgs, **_kwargs):
            if self.model in ("nvidia/nemotron-3-ultra-550b-a55b", "google/gemma-3-4b-it", "nvidia/nemotron-3.5-bolt-e4b"):
                raise prov.ProviderError("HTTP 404: model not found")
            return "ok"

        def _fake_probe(p, _img, _q, _w, **_kw):
            if "4b" in p.model or "cosmos" in p.model:
                return {"id": p.id, "ok": False, "model": p.model, "error": "404 not found"}
            if p.model == "qwen/qwen3.5-122b-a10b":
                return {"id": p.id, "ok": True, "model": p.model, "got": "no"}
            return {"id": p.id, "ok": False, "model": p.model, "error": "HTTP 503 overloaded"}

        prov.TextModel.complete = _fake_complete
        prov.probe = _fake_probe
        with tempfile.TemporaryDirectory() as td:
            in_yml = Path(td) / "in.yml"
            out_yml = Path(td) / "out.yml"
            base_cfg = yaml.safe_load((Path(__file__).resolve().parent / "improve" / "providers.yml").read_text(encoding="utf-8"))
            in_yml.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
            os.environ.setdefault("NVIDIA_API_KEY", "test-key")
            rep = wm.filter_providers_file(in_yml, out_yml, max_probe=24)
            assert rep["text_ok"], rep
            # Strong large models MUST lead 30B/4B fallbacks in text_ok and pinned prefer
            assert rep["text_ok"][0] in ("deepseek-ai/deepseek-v3.2", "qwen/qwen3-235b-a22b", "meta/llama-3.3-70b-instruct"), rep["text_ok"]
            assert rep["text_ok"][-1] in ("nvidia/nemotron-3.5-lightning-30b-a3b", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"), rep["text_ok"]
            assert rep["vision_ok"] == ["qwen/qwen3.5-122b-a10b"], rep


    finally:
        prov.nvidia_models = orig_nv
        prov.TextModel.complete = orig_complete
        prov.probe = orig_probe


def test_stage5_below_threshold_repairs_only_missed_station() -> None:
    """When Stage 5 scores <50 on assembly-line output, repair only the missed station without monolithic fallback."""
    import tempfile
    import assembly_line as asm
    import providers as prov

    # 1. Verify duplicate part name dedup & narrow witch brim widening inside station repair
    st_head = {"id": "head_and_headwear"}
    dup_bp = {
        "materials": {"felt": {"preset": "felt_cloth", "tint": [0.16, 0.14, 0.20], "roughness": 0.9}},
        "parts": [
            {"name": "head", "primitive": "ellipsoid", "material": "felt", "at": [0.0, 0.0, 1.63], "r": [0.10, 0.09, 0.11]},
            {"name": "hat_brim", "primitive": "lathe", "material": "felt", "at": [0.0, 0.0, 1.72], "profile": [[0.08, 0.0], [0.15, 0.01], [0.08, 0.02]], "segments": 16},
            {"name": "hat_cone", "primitive": "cone", "material": "felt", "at": [0.0, 0.0, 1.90], "r_bottom": 0.13, "r_top": 0.01, "len": 0.36},
            {"name": "hat_cone", "primitive": "cone", "material": "felt", "at": [0.0, 0.0, 1.95], "r_bottom": 0.05, "r_top": 0.01, "len": 0.10},
        ],
    }
    norm_dup = bs.normalize_blueprint_dict(dup_bp, name="Witch", archetype="biped")
    asm._repair_station_ant_mistakes(st_head, norm_dup, name="Witch", archetype="biped")
    pnames = [p["name"] for p in norm_dup["parts"]]
    assert len(pnames) == len(set(pnames)), f"duplicate names not deduplicated: {pnames}"
    brim = next(p for p in norm_dup["parts"] if p["name"] == "hat_brim")
    assert max(pt[0] for pt in brim["profile"]) >= 0.24, f"undersized witch brim not widened: {brim['profile']}"

    # 2. Verify Stage-5 targeted station repair re-runs ONLY head_and_headwear and keeps legs untouched
    station_calls: list[str] = []

    class _HeadRepairModel:
        id = "test_ant_repair"
        model = "qwen/qwen3-235b-a22b"
        def __init__(self) -> None:
            self.provider = prov.Provider(id="nim", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model=self.model)
        def complete(self, msgs, **_kwargs):
            txt = "\n".join(str(m.get("content") or "") for m in msgs)
            if "head_and_headwear" in txt:
                station_calls.append("head_and_headwear")
                return json.dumps({
                    "materials": {"felt": {"preset": "felt_cloth", "tint": [0.16, 0.14, 0.20], "roughness": 0.9}},
                    "parts": [
                        {"name": "neck", "primitive": "capsule", "material": "felt", "at": [0.0, 0.0, 1.47], "r": 0.045, "len": 0.10, "axis": "z"},
                        {"name": "head", "primitive": "ellipsoid", "material": "felt", "at": [0.0, 0.0, 1.63], "r": [0.10, 0.09, 0.11]},
                        {"name": "hat_brim", "primitive": "lathe", "material": "felt", "at": [0.0, 0.0, 1.72], "profile": [[0.09, 0.0], [0.27, 0.01], [0.09, 0.02]], "segments": 18},
                        {"name": "hat_cone", "primitive": "cone", "material": "felt", "at": [0.0, 0.0, 1.92], "r_bottom": 0.14, "r_top": 0.01, "len": 0.40},
                    ],
                })
            raise AssertionError(f"Unexpected station or monolithic call: {txt[:120]}")

    m = _HeadRepairModel()
    station_results = [
        {"station": {"id": "legs_and_feet"}, "ok": True, "blueprint": {"materials": {"leather": {"preset": "stitched_leather", "tint": [0.15, 0.10, 0.08], "roughness": 0.6}}, "parts": [
            {"name": "boot_L", "primitive": "beveled_box", "material": "leather", "at": [0.03, 0.12, 0.06], "size": [0.18, 0.09, 0.12], "mirror_y": True},
            {"name": "thigh_L", "primitive": "capsule", "material": "leather", "at": [0.0, 0.12, 0.42], "r": 0.065, "len": 0.66, "axis": "z", "mirror_y": True},
        ]}},
        {"station": {"id": "torso_and_skirt"}, "ok": True, "blueprint": {"materials": {"cloth": {"preset": "felt_cloth", "tint": [0.18, 0.14, 0.24], "roughness": 0.9}}, "parts": [
            {"name": "skirt", "primitive": "cone", "material": "cloth", "at": [0.0, 0.0, 0.85], "r_bottom": 0.34, "r_top": 0.15, "len": 0.56},
            {"name": "torso", "primitive": "loft", "material": "cloth", "at": [0.0, 0.0, 1.05], "stations": [{"z": 0.0, "rx": 0.14, "ry": 0.11}, {"z": 0.38, "rx": 0.16, "ry": 0.12}]},
        ]}},
        {"station": {"id": "head_and_headwear"}, "ok": True, "blueprint": {"materials": {"felt": {"preset": "felt_cloth", "tint": [0.16, 0.14, 0.20], "roughness": 0.9}}, "parts": [
            {"name": "neck", "primitive": "capsule", "material": "felt", "at": [0.0, 0.0, 1.47], "r": 0.045, "len": 0.10, "axis": "z"},
            {"name": "head", "primitive": "ellipsoid", "material": "felt", "at": [0.0, 0.0, 1.63], "r": [0.10, 0.09, 0.11]},
        ]}},
    ]
    with tempfile.TemporaryDirectory() as td:
        repaired_bp, _next_sr, rep_sids = asm.repair_stations_for_feedback(
            name="Witch", slug="witch", archetype="biped", brief="Witch on a broom",
            design_spec={"skin_and_tone": {"skin": {"tint": [0.78, 0.62, 0.54]}}},
            station_results=station_results,
            missed_points=[{"category": "feature", "question": "Does she wear a tall pointed hat?", "got": "no"}],
            guidance=["Make the pointed hat cone and wide brim larger"],
            miss_summary="missing pointed witch hat",
            skill_lessons="",
            ordered_attempts=[m], active_pool=[m], local_pool=[],
            repo_root=Path(td),
        )
    assert rep_sids == ["head_and_headwear"], rep_sids
    assert station_calls == ["head_and_headwear"], station_calls
    assert repaired_bp is not None and any(p["name"] == "hat_cone" for p in repaired_bp["parts"])
    assert any(p["name"] == "boot_L" for p in repaired_bp["parts"])



def test_run290_primitive_collapse_preset_checkpoint_and_xs_ranking() -> None:
    import assembly_line as asm
    import providers as prov
    import which_models as wm

    assert prov._model_param_billions("poolside/laguna-xs-2.1") < 10.0
    assert prov._model_param_billions("thinkingmachines/inkling-2-mini") < 12.0
    assert prov._model_param_billions("thinkingmachines/inkling-2-small") < 16.0
    assert prov._model_param_billions("qwen/qwen4-35b-a3b") == 35.0
    cands = [
        "poolside/laguna-xs-2.1",
        "thinkingmachines/inkling-2-mini",
        "thinkingmachines/inkling-2-small",
        "qwen/qwen4-35b-a3b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
    ]
    ranked = [s for _i, s in sorted(enumerate(cands), key=lambda p: wm._capability_rank(p[1], p[0]))]
    assert ranked[0] == "qwen/qwen4-35b-a3b", ranked
    assert ranked[1] == "nvidia/nemotron-3.5-lightning-30b-a3b", ranked

    old_models = prov.nvidia_models
    try:
        prov.nvidia_models = lambda _hub: [
            "nvidia/ai-synthetic-video-detector",
            "perplexity-ai/pplx-decider-v1.3",
            "poolside/laguna-xs-2.1",
            "qwen/qwen4-35b-a3b",
        ]
        hub = prov.Provider(id="nim", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="auto")
        got = prov._candidates(hub, {"discover": True})
        assert "nvidia/ai-synthetic-video-detector" not in got, got
        assert "perplexity-ai/pplx-decider-v1.3" not in got, got
        assert got.index("qwen/qwen4-35b-a3b") < got.index("poolside/laguna-xs-2.1"), got
    finally:
        prov.nvidia_models = old_models

    assert bs.resolve_preset_name("secondary_surfaces_head_and_headwear", archetype="biped") == "woven_cloth"
    assert bs.resolve_preset_name("broom_handle", archetype="biped") != "skin_warm"

    raw_bp = {
        "materials": {"cloth": {"preset": "woven_cloth"}},
        "parts": [
            {
                "name": "hat_brim",
                "primitive": "lathe",
                "material": "cloth",
                "at": [0.0, 0.0, 1.72],
                "profile": [{"r": 0.08, "z": 0.0}, {"r": 0.30, "z": 0.015}, {"r": 0.08, "z": 0.03}],
            },
            {
                "name": "shin_L",
                "primitive": "loft",
                "material": "cloth",
                "at": [0.0, 0.12, 0.04],
                "mirror_y": True,
                "stations": [
                    {"z": 0.0, "r_x": 0.055, "r_y": 0.055},
                    {"z": 0.40, "r_x": 0.085, "r_y": 0.080},
                ],
            },
            {
                "name": "head",
                "primitive": "ellipsoid",
                "material": "cloth",
                "at": [0.0, 0.0, 1.63],
                "r": [0.10, 0.09, 0.12],
            },
            {
                "name": "coin_base",
                "primitive": "disc",
                "material": "cloth",
                "at": [0.0, 0.0, 0.02],
                "r": 0.25,
                "h": 0.03,
            },
        ],
    }
    norm = bs.normalize_blueprint_dict(raw_bp, name="Witch", archetype="biped")
    by_n = {p["name"]: p for p in norm["parts"]}
    assert by_n["hat_brim"]["primitive"] == "lathe" and max(pt[0] for pt in by_n["hat_brim"]["profile"]) >= 0.29
    assert by_n["shin_L"]["stations"][1]["rx"] >= 0.08
    assert by_n["head"]["primitive"] == "sphere" and by_n["head"]["r"] == 0.12 and by_n["head"]["scale"][1] < 0.8
    assert by_n["coin_base"]["primitive"] == "cone" and by_n["coin_base"]["r_bottom"] == 0.25 and by_n["coin_base"]["r_top"] == 0.25

    spec = bs.build_design_spec(
        "Witch",
        "witch",
        "biped",
        {
            "skeleton_summary": "Witch riding broom",
            "saved_points": [
                {"id": "cp_1", "category": "silhouette", "view": "three_quarter", "q": "Does the hat brim extend laterally beyond the shoulder line on both sides?", "want": "yes"},
                {"id": "cp_2", "category": "skeleton", "view": "side_profile", "q": "Is the broom handle oriented horizontally along the X axis?", "want": "yes"},
                {"id": "cp_4", "category": "skin_tone", "view": "three_quarter", "q": "Is the robe material darker than the skin tone with max rgb >= 0.24?", "want": "yes"},
                {"id": "cp_6", "category": "skeleton", "view": "side_profile", "q": "Are paired limbs mirrored correctly with mirror_y on left (+Y) side only?", "want": "yes"},
            ],
        },
        brief="Witch on a broom",
    )
    qs_blob = " ".join(sp["q"] for sp in spec["saved_points"]).lower()
    assert "mirror_y" not in qs_blob and "max rgb" not in qs_blob and "+y" not in qs_blob and "x axis" not in qs_blob, spec["saved_points"]
    assert len(spec["saved_points"]) >= 4, spec["saved_points"]

    head_bp = bs.normalize_blueprint_dict(
        {
            "materials": {"secondary_surfaces_head_and_headwear": {"preset": "skin_warm"}},
            "parts": [
                {"name": "neck", "primitive": "capsule", "material": "secondary_surfaces_head_and_headwear", "at": [0.0, 0.0, 1.48], "r": 0.06, "len": 0.18},
                {"name": "head", "primitive": "capsule", "material": "secondary_surfaces_head_and_headwear", "at": [0.0, 0.0, 1.63], "r": 0.06, "len": 0.18},
                {"name": "eye_L", "primitive": "sphere", "material": "eyes", "at": [0.075, 0.04, 1.45], "r": 0.015, "mirror_y": True},
                {"name": "hat_brim", "primitive": "capsule", "material": "secondary_surfaces_head_and_headwear", "at": [0.0, 0.0, 1.75], "r": 0.06, "len": 0.18},
                {"name": "hat_cone", "primitive": "cone", "material": "secondary_surfaces_head_and_headwear", "at": [0.0, 0.0, 1.92], "r_bottom": 0.08, "r_top": 0.01, "h": 0.16},
            ],
        },
        name="Witch",
        archetype="biped",
    )
    asm._repair_station_ant_mistakes({"id": "head_and_headwear"}, head_bp, name="Witch", archetype="biped")
    hparts = {p["name"]: p for p in head_bp["parts"]}
    assert hparts["hat_brim"]["primitive"] == "lathe" and max(pt[0] for pt in hparts["hat_brim"]["profile"]) >= 0.25
    assert hparts["hat_cone"]["h"] >= 0.35 and hparts["hat_cone"]["r_bottom"] >= 0.12
    assert hparts["head"]["r"] >= 0.09
    assert head_bp["materials"][hparts["hat_brim"]["material"]]["preset"] != "skin_warm"

    prop_bp = bs.normalize_blueprint_dict(
        {
            "materials": {"wood": {"preset": "polished_wood"}, "straw": {"preset": "cream_tabard"}},
            "parts": [
                {"name": "broom_handle", "primitive": "capsule", "material": "wood", "at": [0.05, 0.0, 0.75], "rot": [0.0, 90.0, 0.0], "r": 0.06, "len": 0.18},
                {"name": "broom_binding", "primitive": "capsule", "material": "wood", "at": [-0.22, 0.0, 0.75], "rot": [0.0, 90.0, 0.0], "r": 0.06, "len": 0.18},
                {"name": "broom_bristles", "primitive": "loft", "material": "straw", "at": [-0.07, 0.0, 0.75], "rot": [0.0, -90.0, 0.0], "stations": [{"z": 0.0, "rx": 0.06, "ry": 0.06}, {"z": 0.45, "rx": 0.06, "ry": 0.06}]},
            ],
        },
        name="Witch",
        archetype="biped",
    )
    asm._repair_station_ant_mistakes({"id": "props_and_accessories"}, prop_bp, name="Witch", archetype="biped")
    pparts = {p["name"]: p for p in prop_bp["parts"]}
    assert pparts["broom_handle"]["len"] >= 1.25 and pparts["broom_handle"]["r"] <= 0.03
    assert max(st["rx"] for st in pparts["broom_bristles"]["stations"]) >= 0.12

    wheel_bp = bs.normalize_blueprint_dict(
        {
            "materials": {"rubber": {"preset": "matte_rubber"}},
            "parts": [
                {"name": "wheel_FL", "primitive": "capsule", "material": "rubber", "at": [1.2, 0.2, 0.3], "r": 0.06, "len": 0.18, "mirror_y": True},
            ],
        },
        name="School Bus",
        archetype="prop_creature",
    )
    asm._repair_station_ant_mistakes({"id": "wheels_and_axles"}, wheel_bp, name="School Bus", archetype="prop_creature")
    assert wheel_bp["parts"][0]["primitive"] == "lathe" and max(pt[0] for pt in wheel_bp["parts"][0]["profile"]) >= 0.24



def test_run303_cm_scale_explosion_and_cpu_thinking_timeout_fixes() -> None:
    import assembly_line as asm
    import trimesh
    import judge_vision as jv
    import providers as prov
    import scene_precheck as sp

    # 1. assembly_line._validate_station_blueprint rejects Run #303-like cm-scale loft radii (e.g. rx=25.0)
    bad_station = {
        "materials": {"skin": {"preset": "wax_subsurface", "tint": [0.35, 0.58, 0.25]}},
        "parts": [
            {"name": "neck", "primitive": "capsule", "material": "skin", "at": [0.0, 0.0, 1.48], "r": 0.055, "len": 0.12, "axis": "z"},
            {
                "name": "head", "primitive": "loft", "material": "skin", "at": [0.0, 0.0, 1.54],
                "stations": [{"z": 0.0, "rx": 0.09, "ry": 0.09}, {"z": 0.22, "rx": 0.08, "ry": 0.08}],
            },
            {
                "name": "ear_L", "primitive": "loft", "material": "skin", "at": [0.0, 0.10, 1.62], "rot": [-90.0, 0.0, 0.0], "mirror_y": True,
                "stations": [{"z": 0.0, "rx": 0.04, "ry": 0.03}, {"z": 0.28, "rx": 25.0, "ry": 25.0}],
            },
        ],
    }
    ok_bad, msg_bad, _norm_bad, _meta_bad = asm._validate_station_blueprint(
        {"id": "head_and_headwear"}, bad_station, name="Goblin", archetype="biped", kit_bin=None,
    )
    assert not ok_bad and "METERS" in msg_bad, (ok_bad, msg_bad)

    good_station = {
        "materials": {"skin": {"preset": "wax_subsurface", "tint": [0.35, 0.58, 0.25]}},
        "parts": [
            {"name": "neck", "primitive": "capsule", "material": "skin", "at": [0.0, 0.0, 1.48], "r": 0.055, "len": 0.12, "axis": "z"},
            {
                "name": "head", "primitive": "loft", "material": "skin", "at": [0.0, 0.0, 1.54],
                "stations": [{"z": 0.0, "rx": 0.09, "ry": 0.09}, {"z": 0.22, "rx": 0.08, "ry": 0.08}],
            },
            {
                "name": "ear_L", "primitive": "loft", "material": "skin", "at": [0.0, 0.10, 1.62], "rot": [-90.0, 0.0, 0.0], "mirror_y": True,
                "stations": [{"z": 0.0, "rx": 0.04, "ry": 0.03}, {"z": 0.28, "rx": 0.015, "ry": 0.015}],
            },
        ],
    }
    ok_good, msg_good, _norm_good, _meta_good = asm._validate_station_blueprint(
        {"id": "head_and_headwear"}, good_station, name="Goblin", archetype="biped", kit_bin=None,
    )
    assert ok_good, msg_good

    # 2. blueprint_scaffold.audit_blueprint_structure catches EXPLODED_PART_BOUNDS + FLOATING_FOOT_BASE
    exploded_goblin = bs.normalize_blueprint_dict(
        {
            "asset": {"name": "Goblin", "category": "biped", "scale": 1.0},
            "materials": {"skin": {"preset": "wax_subsurface", "tint": [0.35, 0.58, 0.25]}},
            "parts": [
                {"name": "foot_L", "primitive": "beveled_box", "material": "skin", "at": [0.04, 0.12, 4.42], "size": [0.18, 0.09, 0.08], "mirror_y": True},
                {"name": "torso", "primitive": "box", "material": "skin", "at": [0.0, 0.0, 5.4], "size": [0.28, 0.34, 0.50]},
                {"name": "head", "primitive": "sphere", "material": "skin", "at": [0.0, 0.0, 5.9], "r": 0.12},
                {
                    "name": "ear_L", "primitive": "loft", "material": "skin", "at": [0.0, 0.10, 5.9], "rot": [-90.0, 0.0, 0.0], "mirror_y": True,
                    "stations": [{"z": 0.0, "rx": 0.05, "ry": 0.05}, {"z": 0.3, "rx": 25.0, "ry": 25.0}],
                },
            ],
        },
        name="Goblin",
        archetype="biped",
    )
    exp_codes = {f["code"] for f in bs.audit_blueprint_structure(exploded_goblin)}
    assert "EXPLODED_PART_BOUNDS" in exp_codes and "FLOATING_FOOT_BASE" in exp_codes, exp_codes

    # 3. scene_precheck.programmatic_precheck allows arbitrary valid sizes by default (no 40m cap),
    # while explicit max_height=40.0 still enforces caller-requested bounds.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tall_glb = tmp / "tall_50m.glb"
        trimesh.creation.box(extents=(2.0, 2.0, 50.3)).export(tall_glb)
        pre_any = sp.programmatic_precheck(tall_glb)
        assert pre_any["status"] == "PASS", pre_any
        pre_capped = sp.programmatic_precheck(tall_glb, max_height=40.0)
        assert pre_capped["status"] == "FAIL" and any("oversized asset scale" in e for e in pre_capped["errors"]), pre_capped

        # 4. judge_vision: post-</think> JSON extraction, >=600s Thinking stream timeout, immediate INCONCLUSIVE on batch timeout
        parsed = jv._extract_json_obj('<think>draft {"a": 1}</think>\n{"canary": "yes", "answers": {"q1": "yes"}}')
        assert parsed.get("canary") == "yes" and parsed.get("answers", {}).get("q1") == "yes", parsed

        shot = tmp / "three_quarter.png"
        comp = tmp / "composite_inspection.png"
        shot.write_bytes(b"png")
        comp.write_bytes(b"png")
        man = {
            "id": "goblin/v1",
            "judge_canary": {"id": "c", "view": "three_quarter", "q": "Visible?", "want": "yes"},
            "judge_questions": [
                {"id": "q1", "view": "three_quarter", "q": "Green skin?", "want": "yes"},
                {"id": "q2", "view": "front", "q": "Long ears?", "want": "yes"},
            ],
        }
        orig_curl = jv._curl_json
        orig_img_bytes = jv._image_bytes_for_endpoint
        seen_calls: list[tuple[int, int]] = []
        try:
            jv._image_bytes_for_endpoint = lambda _p, _ep, **_k: b"png"

            def _timeout_curl(payload, api_key, timeout, endpoint):
                seen_calls.append((int(timeout), int(payload.get("max_tokens") or 0)))
                raise jv.JudgeError("curl exited 28: Operation timed out after 600000 milliseconds")

            jv._curl_json = _timeout_curl
            jrep = jv.judge_manifest(
                man, [comp, shot], "k", model="Qwen3-VL-8B-Thinking-Q4_K_M",
                endpoint="http://127.0.0.1:8080/v1/chat/completions",
                extra_body={"chat_template_kwargs": {"enable_thinking": True, "thinking": True}},
            )
            assert jrep["status"] == "INCONCLUSIVE", jrep
            assert len(seen_calls) == 1 and seen_calls[0][0] >= 600, seen_calls

            seen_calls.clear()
            crit = jv.critique_visual_defects(
                man, [comp, shot], "k", model="Qwen3-VL-8B-Thinking-Q4_K_M",
                endpoint="http://127.0.0.1:8080/v1/chat/completions",
                extra_body={"chat_template_kwargs": {"enable_thinking": True, "thinking": True}},
            )
            assert crit["craftsmanship_score"] is None
            assert len(seen_calls) == 1 and seen_calls[0] == (600, 2048), seen_calls
            # Rigid standard JSON Schema for Qwen3-VL-4B-Instruct (non-thinking): keyed answers, enum-locked parts, zero placeholders
            seen_calls.clear()
            wire_payloads: list[dict] = []

            def _rigid_ok(payload, api_key, timeout, endpoint):
                wire_payloads.append(payload)
                return {
                    "choices": [{
                        "message": {
                            "content": (
                                '{"canary":"yes","answers":{"q1":"yes","q2":"no"},'
                                '"perceived_subject":"green goblin","silhouette_match":78,'
                                '"craftsmanship_score":76,"aesthetic_score":8,'
                                '"broken_parts":["ear_L","broken_part"]}'
                            )
                        }
                    }]
                }

            jv._curl_json = _rigid_ok
            man_wire = dict(man, _part_names=["head", "ear_L"])
            wrep = jv.judge_manifest(
                man_wire, [comp, shot], "k", model="Qwen3-VL-4B-Instruct-Q4_K_M",
                endpoint="http://127.0.0.1:8080/v1/chat/completions",
                extra_body={"chat_template_kwargs": {"enable_thinking": False, "thinking": False}},
            )
            assert wrep["status"] == "FAIL" and wrep.get("single_pass_batched") is True, wrep
            assert wire_payloads[0]["max_tokens"] <= 140 and wire_payloads[0]["response_format"]["type"] == "json_schema"
            rf_schema = wire_payloads[0]["response_format"]["json_schema"]["schema"]
            assert set(rf_schema["properties"]["answers"]["required"]) == {"q1", "q2"}, rf_schema
            assert rf_schema["properties"]["answers"]["properties"]["q1"]["enum"] == ["yes", "no"], rf_schema
            assert rf_schema["properties"]["broken_parts"]["items"]["enum"] == ["head", "ear_L"], rf_schema
            prompt_txt = wire_payloads[0]["messages"][0]["content"][1]["text"]
            assert '"broken_part"' not in prompt_txt and "broken_part_only" not in prompt_txt and "1|0" not in prompt_txt, prompt_txt
            sc = wrep["single_pass_critique"]
            assert sc["part_scores"]["ear_L"]["score"] == 45 and sc["part_scores"]["head"]["score"] == 88, sc
            assert len(sc["defects"]) == 1 and sc["defects"][0]["part"] == "ear_L", sc
        finally:
            jv._curl_json = orig_curl
            jv._image_bytes_for_endpoint = orig_img_bytes

        # 5. compare_final_against_spec reuses single_pass_critique and filters canary out of total
        out_dir = tmp / "goblin" / "v1"
        rdir = out_dir / "stage5_renders"
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "three_quarter.png").write_bytes(b"png")
        local_j = prov.Provider(id="llamacpp_qwen3vl", kind="openai", base_url="http://127.0.0.1:8080/v1", model="Qwen3-VL-8B-Thinking")
        spec = {
            "subject": {"name": "Goblin", "archetype": "biped", "brief": "Green Goblin with long ears"},
            "saved_points": [{"id": "ears", "category": "silhouette", "view": "three_quarter", "q": "Long ears?", "want": "yes"}],
        }
        orig_render, orig_jwith, orig_cwith = bs.render_glb_turnaround, prov.judge_with, prov.critique_with
        crit_calls = 0
        try:
            bs.render_glb_turnaround = lambda *_a, **_kw: [rdir / "three_quarter.png"]
            prov.judge_with = lambda *_a, **_kw: {
                "status": "PASS",
                "checks": [
                    {"id": "canary_visible", "canary": True, "ok": True, "want": "yes", "got": "yes"},
                    {"id": "ears", "ok": True, "want": "yes", "got": "yes"},
                ],
                "single_pass_critique": {
                    "perceived_subject": "green goblin with long ears",
                    "silhouette_match": 88,
                    "aesthetic_score": 8,
                    "craftsmanship_score": 85,
                    "guidance": ["sharpen ear tips"],
                },
            }

            def _should_not_run(*_a, **_kw):
                nonlocal crit_calls
                crit_calls += 1
                return {}

            prov.critique_with = _should_not_run
            rep, _ = bs.compare_final_against_spec(out_dir, spec, name="Goblin", archetype="biped", judge_provider=local_j)
            assert rep["status"] == "pass" and rep["passed"] == 1 and rep["total"] == 1, rep
            assert crit_calls == 0 and rep["perceived_subject"] == "green goblin with long ears", (crit_calls, rep)
        finally:
            bs.render_glb_turnaround, prov.judge_with, prov.critique_with = orig_render, orig_jwith, orig_cwith



def test_coordinate_architect_audit_and_flagship_ranking() -> None:
    """Flagship 65B+ models lead pattern ranking/probes and Coordinate Architect catches geometry bugs from coords."""
    import coordinate_audit as ca
    import providers as prov
    import rewrite as rw
    import which_models as wm

    # 1. Flagship 65B+ outranks earlier-pattern small models; which_models retains transient 65B+ models
    old_nm = prov.nvidia_models
    try:
        prov.nvidia_models = lambda _h: [
            "stepfun-ai/step-3-small",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "qwen/qwen3-235b-a22b",
            "deepseek-ai/deepseek-v3.2",
        ]
        hub = prov.Provider(id="nim", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="auto")
        ranked = prov._candidates(hub, {"discover": True, "patterns": ["step", "nemotron", "qwen", "deepseek"]})
        assert ranked.index("qwen/qwen3-235b-a22b") < ranked.index("stepfun-ai/step-3-small"), ranked
        assert ranked.index("deepseek-ai/deepseek-v3.2") < ranked.index("nvidia/nemotron-3.5-lightning-30b-a3b"), ranked
    finally:
        prov.nvidia_models = old_nm

    sec: dict = {"prefer": [], "exclude": []}
    wm._apply_text_filter(
        sec,
        ok_m=["nvidia/nemotron-3.5-lightning-30b-a3b", "thinkingmachines/inkling-2-mini"],
        bad_m=["nvidia/nemotron-3-ultra-550b-a55b"],
        unk_m=["deepseek-ai/deepseek-v3.2", "qwen/qwen3-235b-a22b"],
    )
    assert "deepseek-ai/deepseek-v3.2" in sec["prefer"] and "qwen/qwen3-235b-a22b" in sec["prefer"], sec

    # 2. Deterministic math catches oversized eye, inverted skirt, pipe loft, and missing brief feature
    bad_goblin_bp = {
        "asset": {"name": "goblin", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"skin": {"preset": "skin_warm"}},
        "parts": [
            {"name": "head", "primitive": "capsule", "material": "skin", "at": [0.0, 0.0, 1.74], "r": 0.095, "len": 0.14, "axis": "z"},
            {"name": "eye_L_L", "primitive": "sphere", "material": "skin", "at": [0.078, 0.042, 1.70], "r": 0.10, "mirror_y": True},
            {"name": "robe_skirt", "primitive": "loft", "material": "skin", "at": [0.0, 0.0, 0.82],
             "stations": [{"z": 0.0, "rx": 0.14, "ry": 0.10}, {"z": 0.32, "rx": 0.36, "ry": 0.32}]},
            {"name": "upper_arm_L", "primitive": "loft", "material": "skin", "at": [0.0, 0.2, 1.05], "mirror_y": True,
             "stations": [{"z": 0.0, "rx": 0.06, "ry": 0.06}, {"z": 0.16, "rx": 0.06, "ry": 0.06}, {"z": 0.32, "rx": 0.06, "ry": 0.06}]},
        ],
    }
    table, flags = ca.summarize_blueprint_coordinates(bad_goblin_bp, name="Goblin", brief="Green Goblin with long ears")
    codes = {f.get("code") for f in flags}
    assert "EYE_OVERSIZED" in codes, flags
    assert "INVERTED_SKIRT_TAPER" in codes, flags
    assert "UNSCULPTED_PIPE_LOFT" in codes, flags
    assert "MISSING_BRIEF_FEATURE" in codes, flags
    assert "eye_L_L" in table and "robe_skirt" in table

    # 3. select_architect_model picks 235B remote model over 30B/local and audit feeds rewrite prompt
    local_p = prov.Provider(id="loc", kind="openai", base_url="http://127.0.0.1:8080/v1", model="qwen3-vl-local")
    nim_p = prov.Provider(id="nim", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="auto")
    m_small = prov.TextModel(nim_p, "nvidia/nemotron-3.5-lightning-30b-a3b")
    m_local = prov.TextModel(local_p, "qwen3-vl-local")
    m_big = prov.TextModel(nim_p, "qwen/qwen3-235b-a22b")
    seen_models: list[str] = []
    m_small.complete = lambda *_a, **_kw: seen_models.append("30b") or "{}"  # type: ignore[method-assign]
    m_local.complete = lambda *_a, **_kw: seen_models.append("local") or "{}"  # type: ignore[method-assign]
    m_big.complete = lambda *_a, **_kw: (seen_models.append("235b") or json.dumps({  # type: ignore[method-assign]
        "overall_coordinate_score": 32,
        "perceived_shape_from_coords": "lollipop head with giant bulging eyeballs and no ears",
        "spatial_defects": [{
            "part": "eye_L_L",
            "severity": "critical",
            "issue": "eye radius 0.10m exceeds head radius 0.095m",
            "coordinate_fix": "shrink eye_L_L r to 0.018m",
        }],
        "missing_features": ["ear_L / ear_R swept pointed goblin ears"],
        "coaching_directives": ["Add mirrored ear_L capsule/loft angled back-outward from head"],
    }))
    ordered = ca.select_architect_model([m_local, m_small, m_big])
    assert ordered[0] is m_big, [getattr(x, "model", None) for x in ordered]
    audit = ca.audit_coordinates_with_architect(
        bad_goblin_bp, name="Goblin", archetype="biped",
        brief="Green Goblin with long ears", models=[m_local, m_small, m_big],
    )
    assert seen_models == ["235b"], seen_models
    assert audit["model"] == "qwen/qwen3-235b-a22b" and audit["overall_coordinate_score"] == 32, audit
    block = ca.format_architect_prompt_block(audit, compact=False)
    prompt = rw.build_blueprint_prompt("parts: []", "", {"id": "goblin/v1"}, [], coordinate_guidance=block)
    assert "COORDINATE ARCHITECT AUDIT (qwen/qwen3-235b-a22b" in prompt and "shrink eye_L_L r to 0.018m" in prompt


def test_baby_mud_8k_anti_cube_and_seated_assembly() -> None:
    import assembly_line as al
    import blueprint_scaffold as bs
    import coordinate_audit as ca

    name = "Baby Playing With Mud"
    brief = "small baby playing with mud"
    arch = bs.classify_archetype(name, brief)
    assert arch == "biped", arch

    stations = al.plan_assembly_stations(name, arch, brief, {})
    sids = [s["id"] for s in stations]
    assert sids == [
        "mud_and_ground",
        "seated_legs_and_pelvis",
        "baby_torso_and_arms",
        "baby_head_and_face",
    ], sids

    # Under 8k organic budget, assembly_line rejects blocky beveled_box/box on mud or baby anatomy
    box_mud_station = {
        "version": 1,
        "asset": {"name": "baby_playing_with_mud", "category": "biped", "ground_z": 0.0},
        "materials": {"mud": {"preset": "carved_stone", "tint": [0.28, 0.18, 0.12], "roughness": 0.25}},
        "parts": [
            {"name": "mud_mound", "primitive": "beveled_box", "material": "mud", "at": [0.28, 0.0, 0.05], "size": [0.3, 0.3, 0.1]},
            {"name": "mud_puddle", "primitive": "sphere", "material": "mud", "at": [0.28, 0.0, 0.01], "r": 0.2},
        ],
    }
    ok_box, msg_box, _, _ = al._validate_station_blueprint(
        stations[0], box_mud_station, name=name, archetype=arch, kit_bin=None, brief=brief, tri_budget=8000,
    )
    assert not ok_box and "box/cube" in msg_box, (ok_box, msg_box)

    # Coordinate audit flags blocky boxes on organic baby/mud parts and missing mud
    blocky_bp = {
        "asset": {"name": "baby", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {"skin": {"preset": "skin_warm"}},
        "parts": [
            {"name": "torso", "primitive": "beveled_box", "material": "skin", "at": [0.0, 0.0, 0.25], "size": [0.2, 0.2, 0.2]},
            {"name": "head", "primitive": "sphere", "material": "skin", "at": [0.03, 0.0, 0.48], "r": 0.12},
        ],
    }
    _tbl, flags = ca.summarize_blueprint_coordinates(blocky_bp, name=name, brief=brief, tri_budget=8000)
    codes = {f.get("code") for f in flags}
    assert "BLOCKY_BOX_ON_ORGANIC" in codes, flags
    assert "MISSING_BRIEF_FEATURE" in codes, flags

    # Clean seated sculpted baby playing with mud passes structural audit and receives 8k smoothness boost
    clean_seated_bp = {
        "version": 1,
        "asset": {"name": "baby_playing_with_mud", "category": "biped", "ground_z": 0.0, "scale": 1.0},
        "materials": {
            "skin": {"preset": "skin_warm", "tint": [0.92, 0.72, 0.60], "roughness": 0.55},
            "mud": {"preset": "carved_stone", "tint": [0.28, 0.18, 0.11], "roughness": 0.22},
        },
        "parts": [
            {"name": "pelvis", "primitive": "sphere", "material": "skin", "at": [0.0, 0.0, 0.09], "r": 0.11},
            {"name": "thigh_L", "primitive": "loft", "material": "skin", "at": [0.04, 0.09, 0.09], "rot": [0.0, 78.0, 0.0], "mirror_y": True,
             "stations": [{"z": 0.0, "rx": 0.055, "ry": 0.055}, {"z": 0.08, "rx": 0.05, "ry": 0.05}, {"z": 0.16, "rx": 0.042, "ry": 0.042}]},
            {"name": "torso", "primitive": "loft", "material": "skin", "at": [0.0, 0.0, 0.16],
             "stations": [{"z": 0.0, "rx": 0.10, "ry": 0.11}, {"z": 0.12, "rx": 0.115, "ry": 0.125}, {"z": 0.24, "rx": 0.09, "ry": 0.11}]},
            {"name": "upper_arm_L", "primitive": "capsule", "material": "skin", "at": [0.08, 0.13, 0.28], "rot": [0.0, 45.0, 0.0], "r": 0.036, "len": 0.14, "mirror_y": True},
            {"name": "forearm_L", "primitive": "loft", "material": "skin", "at": [0.14, 0.12, 0.22], "rot": [0.0, 65.0, 0.0], "mirror_y": True,
             "stations": [{"z": 0.0, "rx": 0.034, "ry": 0.034}, {"z": 0.07, "rx": 0.03, "ry": 0.03}, {"z": 0.13, "rx": 0.026, "ry": 0.026}]},
            {"name": "head", "primitive": "sphere", "material": "skin", "at": [0.03, 0.0, 0.49], "r": 0.12},
            {"name": "eye_L", "primitive": "sphere", "material": "skin", "at": [0.135, 0.042, 0.50], "r": 0.015, "mirror_y": True},
            {"name": "mud_puddle", "primitive": "loft", "material": "mud", "at": [0.24, 0.0, 0.0],
             "stations": [{"z": 0.0, "rx": 0.30, "ry": 0.34}, {"z": 0.03, "rx": 0.26, "ry": 0.30}]},
        ],
    }
    clean_audit = bs.audit_blueprint_structure(clean_seated_bp)
    assert not any(f.get("code") == "INVERTED_VERTICAL_LIMB_LOFT" for f in clean_audit), clean_audit
    boosted = bs._boost_organic_8k_smoothness(clean_seated_bp, name=name, brief=brief, tri_budget=8000)
    by_n = {p["name"]: p for p in boosted["parts"]}
    assert by_n["head"].get("subdiv_levels") == 1 and by_n["head"].get("smooth_passes") == 2, by_n["head"]
    assert by_n["torso"].get("subdiv_levels") == 1 and by_n["torso"].get("segments") == 24, by_n["torso"]
    assert by_n["mud_puddle"].get("subdiv_levels") == 1, by_n["mud_puddle"]




def test_direct_mesh_export_and_glb_validate_zero_bonedry():
    """direct_mesh pipeline exports GLB + engine targets + contact PNG without invoking BoneDry."""
    import struct
    import tempfile
    import run_pipeline as rp
    import glb_validate as gv

    def _make_watertight_box_glb() -> bytes:
        verts = [
            (-0.9, 0.0, -2.1), (0.9, 0.0, -2.1), (0.9, 1.1, -2.1), (-0.9, 1.1, -2.1),
            (-0.9, 0.0,  2.1), (0.9, 0.0,  2.1), (0.9, 1.1,  2.1), (-0.9, 1.1,  2.1),
        ]
        tris = [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
        ]
        pos_b = b"".join(struct.pack("<3f", *v) for v in verts)
        nrm_b = b"".join(struct.pack("<3f", 0.0, 1.0, 0.0) for _ in verts)
        uv_b = b"".join(struct.pack("<2f", 0.25, 0.25) for _ in verts)
        idx_b = b"".join(struct.pack("<3H", *t) for t in tris)
        bin_chunk = bytearray(pos_b + nrm_b + uv_b + idx_b)
        while len(bin_chunk) % 4 != 0:
            bin_chunk.append(0)
        gltf = {
            "asset": {"version": "2.0", "generator": "direct_mesh_test"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "body", "mesh": 0}],
            "meshes": [{"name": "body", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}],
            "buffers": [{"byteLength": len(bin_chunk)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b), "target": 34962},
                {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(nrm_b), "target": 34962},
                {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b), "byteLength": len(uv_b), "target": 34962},
                {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b) + len(uv_b), "byteLength": len(idx_b), "target": 34963},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3", "min": [-0.9, 0.0, -2.1], "max": [0.9, 1.1, 2.1]},
                {"bufferView": 1, "componentType": 5126, "count": len(verts), "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": len(verts), "type": "VEC2"},
                {"bufferView": 3, "componentType": 5123, "count": len(tris) * 3, "type": "SCALAR"},
            ],
        }
        js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(js) % 4 != 0:
            js += b" "
        total_len = 12 + 8 + len(js) + 8 + len(bin_chunk)
        return (
            struct.pack("<III", 0x46546C67, 2, total_len)
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(bin_chunk), 0x004E4942) + bytes(bin_chunk)
        )

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        build_dir = tmp / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        mesh_p = build_dir / "car_mesh.glb"
        mesh_p.write_bytes(_make_watertight_box_glb())

        manifest_p = tmp / "manifest.yaml"
        manifest_p.write_text(
            "id: direct_car\n"
            "pipeline_mode: direct_mesh\n"
            "neural_full_glb: build/car_mesh.glb\n"
            "clips: [idle]\n"
            "exports:\n"
            "  - build/car.glb\n"
            "  - build/car.godot.glb\n"
            "  - build/car.unity.glb\n"
            "  - build/car.ue.glb\n"
            "  - build/car.godot.tscn\n"
            "  - build/car.ue.usda\n"
            "  - build/car.contact.png\n",
            encoding="utf-8",
        )
        outdir = tmp / "out"
        rep_p = tmp / "report.json"

        orig_find_engine = rp.find_engine
        def _forbid_bonedry():
            raise AssertionError("BoneDry find_engine must not run when pipeline_mode == direct_mesh")
        rp.find_engine = _forbid_bonedry
        try:
            rc = rp.main([
                "--manifest", str(manifest_p),
                "--outdir", str(outdir),
                "--no-judge",
                "--no-renders",
                "--report", str(rep_p),
            ])
        finally:
            rp.find_engine = orig_find_engine

        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        assert rc == 0, f"expected rc=0, got {rc}: {rep}"
        assert rep.get("engine") == "direct_mesh", rep
        assert (rep.get("direct_mesh") or {}).get("direct_mesh") is True, rep
        for ext in ("car.glb", "car.godot.glb", "car.unity.glb", "car.ue.glb", "car.godot.tscn", "car.ue.usda", "car.contact.png"):
            out_f = outdir / ext
            assert out_f.is_file() and out_f.stat().st_size > 0, f"missing {out_f}"
        # Verify exported GLB has animation motion clip and passes glb_validate
        problems, summary = gv.validate(outdir / "car.glb")
        assert not problems, problems
        assert summary.get("animations", 0) >= 1, summary


def test_reasoning_skeleton_and_vision_critic_improve():
    """Largest reasoning model ranks first for skeleton coordinates; vision + critic loop refines blueprint."""
    import tempfile
    import providers

    small_fast = providers.Provider(id="small-fast", kind="nvidia", base_url="http://x", model="nvidia/nemotron-nano-8b", api_key_env="K")
    mid_chat = providers.Provider(id="mid-chat", kind="nvidia", base_url="http://x", model="meta/llama-3.3-70b-instruct", api_key_env="K")
    large_reasoner = providers.Provider(id="big-reasoner", kind="nvidia", base_url="http://x", model="deepseek-ai/deepseek-r1-0528", api_key_env="K")

    ranked = bs._rank_reasoning_models([small_fast, mid_chat, large_reasoner])
    assert ranked[0].model == "deepseek-ai/deepseek-r1-0528", [m.model for m in ranked]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        render_png = tmp / "turnaround.png"
        render_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 64)

        initial_bp = {
            "version": 1,
            "asset": {"name": "lamborghini", "category": "vehicle", "ground_z": 0.0, "scale": 1.0},
            "materials": {"paint": {"preset": "ceramic_gloss", "tint": [0.95, 0.72, 0.06], "roughness": 0.14}},
            "parts": [
                {"name": "body_shell", "primitive": "loft", "material": "paint", "at": [0.0, 0.0, 0.35],
                 "stations": [{"z": 0.0, "rx": 0.9, "ry": 1.8}, {"z": 0.35, "rx": 0.85, "ry": 1.2}]},
            ],
        }
        improved_payload = {
            "version": 1,
            "asset": {"name": "lamborghini", "category": "vehicle", "ground_z": 0.0, "scale": 1.0},
            "materials": {"paint": {"preset": "ceramic_gloss", "tint": [0.95, 0.72, 0.06], "roughness": 0.12}},
            "parts": [
                {"name": "body_shell", "primitive": "loft", "material": "paint", "at": [0.0, 0.0, 0.14], "segments": 32, "subdiv_levels": 2, "smooth_passes": 2,
                 "stations": [{"z": 0.0, "rx": 0.95, "ry": 2.1}, {"z": 0.45, "rx": 0.88, "ry": 1.3}]},
                {"name": "cabin_canopy", "primitive": "loft", "material": "paint", "at": [-0.1, 0.0, 0.58], "segments": 32,
                 "stations": [{"z": 0.0, "rx": 0.72, "ry": 0.95}, {"z": 0.36, "rx": 0.55, "ry": 0.75}]},
                {"name": "wheel_FL", "primitive": "lathe", "material": "paint", "at": [1.35, 0.88, 0.34], "rot": [90.0, 0.0, 0.0], "mirror_y": True,
                 "profile": [[0.34, -0.14], [0.34, 0.14], [0.22, 0.14], [0.22, -0.14]]},
                {"name": "wheel_RL", "primitive": "lathe", "material": "paint", "at": [-1.35, 0.90, 0.35], "rot": [90.0, 0.0, 0.0], "mirror_y": True,
                 "profile": [[0.35, -0.15], [0.35, 0.15], [0.22, 0.15], [0.22, -0.15]]},
                {"name": "rear_spoiler", "primitive": "beveled_box", "material": "paint", "at": [-2.05, 0.0, 0.88], "size": [0.24, 1.80, 0.08]},
            ],
        }

        seen_prompts: list[str] = []
        orig_vision = providers.vision_complete_with_images
        def _fake_vision(prov, sys_p, user_p, imgs, **kwargs):
            seen_prompts.append(user_p)
            assert len(imgs) == 1
            return json.dumps(improved_payload)
        providers.vision_complete_with_images = _fake_vision
        try:
            judge = providers.Provider(id="vlm", kind="nvidia", base_url="http://x", model="qwen/qwen3.5-122b-a10b", api_key_env="K")
            new_bp, status = bs.vision_improve_blueprint_with_critic(
                initial_bp,
                [render_png],
                name="lamborghini",
                archetype="vehicle",
                judge_provider=judge,
                critic_rep={"findings": [{"severity": "major", "code": "CHASSIS_HEIGHT", "part": "body_shell", "message": "too high", "suggestion": "lower to 0.14m"}]},
                audit_findings=[{"severity": "major", "code": "MISSING_WHEELS", "part": "wheel_FL", "issue": "no wheels", "fix_hint": "add 4 wheels"}],
                feedback_text="wheels missing and ride height too tall",
                tri_budget=8000,
            )
        finally:
            providers.vision_complete_with_images = orig_vision

        assert new_bp is not None, status
        assert len(new_bp["parts"]) >= 4, new_bp
        assert "CHASSIS_HEIGHT" in seen_prompts[0] and "MISSING_WHEELS" in seen_prompts[0], seen_prompts[0]


def test_supercar_8k_smoothness_clearcoat_and_clearance():
    """8k supercar boost enforces smooth subdivision, removes harsh crease splits, and keeps clearcoat non-bumpy."""
    import rig_styles as rs
    from meshkit import textures as tx

    style = rs.select_look_dev_style("lamborghini", "vehicle", "sleek 8k ceramic_gloss supercar")
    assert style.get("id") == "brushed_chassis_anodized" or "ceramic_gloss" in json.dumps(style), style

    _gloss_tint, flat_h = tx._pattern_fields("gloss", 64, seed=7)
    # ceramic_gloss / flat height map must have zero orange-peel/clay noise ripples
    assert float(flat_h.max() - flat_h.min()) == 0.0, f"expected flat clearcoat height, got ptp={float(flat_h.max() - flat_h.min())}"

    car_bp = {
        "version": 1,
        "asset": {"name": "lamborghini", "category": "vehicle", "ground_z": 0.0, "scale": 1.0},
        "materials": {"paint": {"preset": "ceramic_gloss", "tint": [0.95, 0.72, 0.05], "roughness": 0.14}},
        "parts": [
            {"name": "body_shell", "primitive": "loft", "material": "paint", "at": [0.0, 0.0, 0.14], "segments": 12, "crease_deg": 25,
             "stations": [{"z": 0.0, "rx": 0.96, "ry": 2.15}, {"z": 0.48, "rx": 0.84, "ry": 1.15}]},
            {"name": "rear_spoiler", "primitive": "beveled_box", "material": "paint", "at": [-2.05, 0.0, 0.92], "size": [0.24, 1.85, 0.08], "crease_deg": 20},
            {"name": "wheel_FL", "primitive": "lathe", "material": "paint", "at": [1.35, 0.88, 0.34], "rot": [90.0, 0.0, 0.0], "mirror_y": True,
             "profile": [[0.34, -0.14], [0.34, 0.14], [0.22, 0.14], [0.22, -0.14]]},
        ],
    }
    boosted = bs._boost_organic_8k_smoothness(car_bp, name="lamborghini", brief="8k sleek clearcoat supercar", tri_budget=8000)
    by_n = {p["name"]: p for p in boosted["parts"]}
    assert by_n["body_shell"].get("segments", 0) >= 32, by_n["body_shell"]
    assert by_n["body_shell"].get("subdiv_levels", 0) >= 2, by_n["body_shell"]
    assert by_n["body_shell"].get("smooth_passes", 0) >= 2, by_n["body_shell"]
    assert "crease_deg" not in by_n["body_shell"], by_n["body_shell"]
    assert by_n["wheel_FL"].get("segments", 0) >= 32, by_n["wheel_FL"]
    assert by_n["rear_spoiler"].get("subdiv_levels", 0) >= 1, by_n["rear_spoiler"]


def test_botanical_tree_branches_leaves_no_boxes_no_cylinders():
    """Botanical tree uses organic branches & individual 3D leaves, flags boxes/blobs, and excludes minecraft/clipart refs."""
    import rig_styles as rs
    import ref_image as ri
    import assembly_line as al
    import copy
    import surgical_repair as sr

    assert bs._is_botanical_tree_subject("oak_tree", "real world oak tree with bark and leaves") is True
    assert bs._is_botanical_tree_subject("christmas_sword", "blade") is False

    style = rs.select_look_dev_style("oak_tree", "prop", "real world oak tree")
    assert style["id"] == "botanical_bark_foliage", style

    assert ri._title_has_extra_subject("minecraft oak tree voxel", ["oak", "tree"]) is True
    assert ri._title_has_extra_subject("clipart tree vector silhouette", ["oak", "tree"]) is True
    assert ri._title_has_extra_subject("spiderman fighting goblin pixel art", ["goblin"]) is True
    assert ri._title_has_extra_subject("real oak tree photograph", ["oak", "tree"]) is False
    queries = ri._build_search_queries("oak_tree", "real world tree")
    assert any("branches leaves" in q or "botanical photograph" in q for q in queries), queries

    stations = al.plan_assembly_stations("oak_tree", "prop", "real world oak tree")
    assert [s["id"] for s in stations] == ["roots_and_trunk", "primary_boughs_and_twigs", "foliage_leaf_sprays"], stations
    bough_bp = {
        "parts": [
            {"name": "bough_left", "primitive": "botanical_branch"},
            {"name": "foliage_stray", "primitive": "beveled_box"},
        ]
    }
    dropped = al._filter_station_foreign_parts(stations[1], bough_bp, archetype="prop")
    assert dropped == ["foliage_stray"] and [p["name"] for p in bough_bp["parts"]] == ["bough_left"], (dropped, bough_bp)

    bad_tree = {
        "version": 1,
        "asset": {"name": "oak_tree", "category": "prop", "ground_z": 0.0, "scale": 1.0},
        "materials": {"wood": {"preset": "polished_wood", "tint": [0.35, 0.24, 0.16]}},
        "parts": [
            {"name": "trunk_box", "primitive": "box", "material": "wood", "at": [0.0, 0.0, 1.2], "size": [0.45, 0.45, 2.4]},
            {"name": "canopy_blob", "primitive": "sphere", "material": "wood", "at": [0.0, 0.0, 3.0], "r": 1.3},
        ],
    }
    audit = bs.audit_blueprint_structure(bad_tree)
    codes = {f["code"] for f in audit}
    assert "TREE_BOX_PRIMITIVE" in codes and "TREE_BLOB_CANOPY" in codes, audit

    # Surgical repair swaps boxy trunk / sphere canopy cleanly
    repaired_tree, _actions, _rstatus = sr.repair_blueprint(bad_tree)
    r_prims = {p["name"]: p["primitive"] for p in repaired_tree["parts"]}
    assert r_prims["trunk_box"] == "botanical_branch", r_prims
    assert r_prims["canopy_blob"] == "leaf_spray", r_prims

    # 8k boost upgrades entire tree to botanical_branch + leaf_spray with bark/foliage PBR and zero bare boxes/spheres
    boosted = bs._boost_organic_8k_smoothness(bad_tree, name="oak_tree", brief="real world oak tree with bark and leaves", tri_budget=8000)
    prims = {p["primitive"] for p in boosted["parts"]}
    assert prims <= {"botanical_branch", "leaf_spray"}, prims
    assert "botanical_branch" in prims and "leaf_spray" in prims, prims
    presets = {m.get("preset") for m in (boosted.get("materials") or {}).values()}
    assert "tree_bark" in presets and "foliage_leaf" in presets, presets
    for p in boosted["parts"]:
        if p["primitive"] == "leaf_spray":
            assert "subdiv_levels" not in p and "smooth_passes" not in p, p



def test_google_images_query_stage1_vlm_read_and_single_view_canary() -> None:
    """Verify Google Images search + brief queries, Stage-1 VLM reading of ref_front.png, and single-view canary fallback."""
    import io
    import os
    import threading
    import judge_vision as jv
    import providers as prov
    import ref_image
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (320, 320), (220, 60, 40)).save(buf, format="PNG")
    img_bytes = buf.getvalue()
    seen_google_qs: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path.startswith("/img_gg"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                self.wfile.write(img_bytes)
            elif self.path.startswith("/google"):
                seen_google_qs.append(self.path)
                payload = {"images": [{"url": f"http://127.0.0.1:{self.server.server_address[1]}/img_gg.png", "title": "Lamborghini Studio", "width": 800, "height": 600}]}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

    qs = ref_image._build_search_queries("Lamborghini", "sleek angular wedge coupe with scissor doors and rear diffuser")
    assert any("wedge" in q or "coupe" in q for q in qs), qs

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    env_keys = ("AGENTRIG_GOOGLE_IMAGES_API", "AGENTRIG_BING_IMAGES_API", "AGENTRIG_WIKIPEDIA_API", "AGENTRIG_OPENVERSE_API", "AGENTRIG_WIKIMEDIA_API", "NVIDIA_API_KEY")
    prev = {k: os.environ.get(k) for k in env_keys}
    orig_ask = jv.ask_image
    try:
        os.environ["NVIDIA_API_KEY"] = ""
        os.environ["AGENTRIG_GOOGLE_IMAGES_API"] = f"http://127.0.0.1:{port}/google"
        os.environ["AGENTRIG_BING_IMAGES_API"] = f"http://127.0.0.1:{port}/empty"
        os.environ["AGENTRIG_WIKIPEDIA_API"] = f"http://127.0.0.1:{port}/empty"
        os.environ["AGENTRIG_OPENVERSE_API"] = f"http://127.0.0.1:{port}/empty"
        os.environ["AGENTRIG_WIKIMEDIA_API"] = f"http://127.0.0.1:{port}/empty"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_ref = td_p / "ref_front.png"
            r_gg = ref_image.resolve_or_fetch_reference("Lamborghini", "angular wedge coupe", out_path=out_ref)
            assert r_gg["status"] == "ok" and r_gg["source"] == "google_images" and out_ref.is_file(), r_gg
            assert seen_google_qs, "Google Images endpoint should be queried"

            # Stage-1 VLM inspection reads ref_front.png directly
            fake_prov = prov.Provider(id="local", kind="openai", base_url="http://127.0.0.1:8080/v1", model="qwen3-vl-local")
            jv.ask_image = lambda _p, *_a, **_kw: "Low angular wedge coupe, ~4.5m long x 2.0m wide x 1.1m tall, bright red gloss paint, black matte wheels."
            reading, _p2 = bs._inspect_reference_image_with_vlm("Lamborghini", "vehicle", out_ref, brief="coupe", judge_provider=fake_prov)
            assert "wedge coupe" in reading and "1.1m" in reading, reading

            # Stage-5 composite canary cross-check: if batched composite says canary=no but three_quarter.png says yes, verdict trusts three_quarter
            comp = td_p / "composite_inspection.png"
            tq = td_p / "three_quarter.png"
            comp.write_bytes(img_bytes)
            tq.write_bytes(img_bytes)

            def _fake_ask(img_p, prompt, *a, **kw):
                if Path(img_p).name == "composite_inspection.png":
                    return json.dumps({"canary": "no", "answers": {"q1": "yes"}, "perceived_subject": "Lamborghini", "silhouette_match": 85, "craftsmanship_score": 82, "aesthetic_score": 8, "broken_parts": []})
                return "yes"

            jv.ask_image = _fake_ask
            jrep = jv.judge_manifest(
                {"id": "lamborghini/v1", "judge_canary": {"id": "c", "view": "three_quarter", "q": "Is 3D model visible?", "want": "yes"}, "judge_questions": [{"id": "q1", "view": "three_quarter", "q": "Low wedge?", "want": "yes"}]},
                [comp, tq], "k", model="qwen3-vl-local", endpoint="http://127.0.0.1:8080/v1",
            )
            assert jrep["status"] == "PASS" and jrep["canary"]["image"] == "three_quarter.png", jrep
    finally:
        jv.ask_image = orig_ask
        srv.shutdown()
        srv.server_close()
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_small_models_strip_thinking_and_emit_strict_json() -> None:
    """Disable <think> on small/JSON models, strip thinking/prose so only clean JSON returns, and exempt corner stations."""
    import inspect
    import assembly_line as asm
    import judge_vision as jv
    import providers as prov

    assert prov._model_param_billions("poolside/laguna-xs-2.1") == 4.0
    assert prov._model_param_billions("thinkingmachines/inkling-2-mini") == 8.0
    assert prov._model_param_billions("thinkingmachines/inkling-2-small") == 12.0
    assert prov._is_small_text_model("thinkingmachines/inkling-2-mini", False)
    assert prov._is_small_text_model("qwen/qwen4-35b-a3b", False)
    assert prov._is_small_text_model("nvidia/nemotron-3.5-lightning-30b-a3b", False)
    assert not prov._is_small_text_model("stepfun-ai/step-5-preview", False)

    seen_payloads: list[dict] = []
    orig_curl = jv._curl_json
    try:
        hub = prov.Provider(id="nim", kind="openai", base_url="https://integrate.api.nvidia.com/v1", model="auto", api_key_env="K")
        os_env_prev = prov.os.environ.get("K")
        prov.os.environ["K"] = "k"
        try:
            # 1. Small model sends thinking=false & strips <think> + prose leaving ONLY clean JSON
            def _mock_small(payload, _key, _to, _ep):
                seen_payloads.append(payload)
                return {"choices": [{"message": {"content": "<think>long reasoning</think>\nHere is JSON:\n{\"asset\":{\"name\":\"car\"},\"parts\":[]} trailing text"}}]}
            jv._curl_json = _mock_small
            m_mini = prov.TextModel(hub, "thinkingmachines/inkling-2-mini")
            out = m_mini.complete([{"role": "user", "content": "json"}], response_format={"type": "json_object"}, stream=False)
            assert seen_payloads[-1]["chat_template_kwargs"] == {"enable_thinking": False, "thinking": False}, seen_payloads[-1]
            assert out == '{"asset":{"name":"car"},"parts":[]}', out

            # 2. Pure unclosed <think> prose without JSON raises cleanly with empty partial_text
            def _mock_unclosed(_payload, _key, _to, _ep):
                return {"choices": [{"message": {"content": "<think>endless monologue with zero json"}}]}
            jv._curl_json = _mock_unclosed
            raised = False
            try:
                m_mini.complete([{"role": "user", "content": "json"}], response_format={"type": "json_object"}, stream=False)
            except prov.ProviderError as pe:
                raised = True
                assert pe.partial_text == "", pe.partial_text
            assert raised

            # 3. Auto-fallback strips chat_template_kwargs if endpoint rejects unknown field
            calls = {"n": 0}
            def _mock_reject_ctk(payload, _key, _to, _ep):
                calls["n"] += 1
                if calls["n"] == 1 and "chat_template_kwargs" in payload:
                    raise jv.JudgeError("HTTP 422: extra_forbidden chat_template_kwargs")
                return {"choices": [{"message": {"content": "{\"ok\":true}"}}]}
            jv._curl_json = _mock_reject_ctk
            out2 = m_mini.complete([{"role": "user", "content": "json"}], response_format={"type": "json_object"}, stream=False)
            assert out2 == '{"ok":true}' and calls["n"] == 2, (out2, calls)
        finally:
            if os_env_prev is None:
                prov.os.environ.pop("K", None)
            else:
                prov.os.environ["K"] = os_env_prev
    finally:
        jv._curl_json = orig_curl

    # 4. Corner vehicle stations (wheels_and_brakes / aero_trim_and_lights) exempt from false intra-station floating_part
    val_src = inspect.getsource(asm._validate_station_blueprint)
    assert "wheels_and_brakes" in val_src and "aero_trim_and_lights" in val_src


def test_supercar_micro_zone_stations_reject_10m_explosions_and_fix_wheels_8k() -> None:
    """Supercars decompose into 6 tight spatial micro-zones, inject Stage-1 landmark spans,
    reject 10m/20m station-radius explosions, fix flat/overlapping wheels, and default to 8k."""
    import assembly_line as asm
    import inspect

    stations = asm.plan_assembly_stations("Lamborghini", "vehicle", "sleek dark green supercar")
    ids = [s["id"] for s in stations]
    assert ids == [
        "wheels_and_brakes",
        "undertray_and_nose",
        "main_body_and_hood",
        "fenders_and_doors",
        "cabin_and_glass",
        "aero_trim_and_lights",
    ], ids

    # 1. Stage-1 landmark bounds flow directly into each worker's micro-zone prompt
    spec = {
        "skeleton_landmarks": [
            {"part": "hood_panel", "primitive": "loft", "rot_deg": [0, 90, 0], "mirror_y": False, "world_span": "x=+0.6..+1.9 y=-0.88..+0.88 z=0.52..0.72"},
            {"part": "wheel_FL", "primitive": "lathe", "rot_deg": [-90, 0, 0], "mirror_y": True, "world_span": "x=+1.2..+1.54 y=+0.70..+1.00 z=0.0..0.68"},
        ],
        "skin_and_tone": {"primary_skin": {"preset": "ceramic_gloss", "rgb": [0.09, 0.22, 0.14]}},
    }
    hood_prompt = asm._build_station_prompt(
        stations[2], name="Lamborghini", archetype="vehicle", brief="dark green supercar",
        design_spec=spec, skin_palette=spec["skin_and_tone"], tri_budget=8000, compact=True,
    )
    assert "hood_panel" in hood_prompt and "x=+0.6..+1.9" in hood_prompt and "0.04..0.95m" in hood_prompt, hood_prompt

    # 2. Reject 10m/20m loft explosion from run 51561478309 (door_side_L ry=10.0) on Attempt 1
    exploded_door_bp = {
        "materials": {"paint": {"preset": "ceramic_gloss", "tint": [0.1, 0.25, 0.15]}},
        "parts": [
            {
                "name": "door_side_L", "primitive": "loft", "material": "paint",
                "at": [0.1, 0.85, 0.35], "mirror_y": True,
                "stations": [{"z": 0.0, "rx": 0.06, "ry": 0.06}, {"z": 0.35, "rx": 0.3, "ry": 10.0}],
            },
            {
                "name": "front_fender_L", "primitive": "loft", "material": "paint",
                "at": [1.3, 0.85, 0.35], "mirror_y": True,
                "stations": [{"z": 0.0, "rx": 0.2, "ry": 0.15}, {"z": 0.4, "rx": 0.3, "ry": 0.2}],
            },
        ],
    }
    ok_exp, msg_exp, _, _ = asm._validate_station_blueprint(
        stations[3], exploded_door_bp, name="Lamborghini", archetype="vehicle", kit_bin=None, tri_budget=8000,
    )
    assert not ok_exp and ("exceeds" in msg_exp or "oversized station radius" in msg_exp), (ok_exp, msg_exp)

    # 3. Auto-upright flat lathe wheels & separate overlapping front/rear wheels at [0.35, 0.6, 0.09]
    flat_wheels_bp = {
        "materials": {"rubber": {"preset": "matte_rubber", "tint": [0.16, 0.17, 0.19]}},
        "parts": [
            {
                "name": "wheel_FL", "primitive": "lathe", "material": "rubber",
                "at": [0.35, 0.60, 0.09], "rot": [0.0, 0.0, 0.0], "mirror_y": True,
                "profile": [[0.22, -0.14], [0.34, -0.14], [0.34, 0.14], [0.22, 0.14]],
            },
            {
                "name": "wheel_RL", "primitive": "lathe", "material": "rubber",
                "at": [0.35, 0.60, 0.09], "rot": [0.0, 0.0, 0.0], "mirror_y": True,
                "profile": [[0.22, -0.14], [0.34, -0.14], [0.34, 0.14], [0.22, 0.14]],
            },
        ],
    }
    ok_w, msg_w, fixed_w, _ = asm._validate_station_blueprint(
        stations[0], flat_wheels_bp, name="Lamborghini", archetype="vehicle", kit_bin=None, tri_budget=8000,
    )
    assert ok_w, f"fixed wheels should pass validation: {msg_w}"
    wfl = next(p for p in fixed_w["parts"] if p["name"] == "wheel_FL")
    wrl = next(p for p in fixed_w["parts"] if p["name"] == "wheel_RL")
    assert wfl["at"][0] >= 1.20 and wrl["at"][0] <= -1.20, (wfl["at"], wrl["at"])
    assert abs(wfl["rot"][0]) >= 60.0 and abs(wrl["rot"][0]) >= 60.0, (wfl["rot"], wrl["rot"])

    # 4. Default tri_budget=8000 unless lowpoly explicitly requested
    scaf_src = inspect.getsource(bs.scaffold_new_recipe)
    assert "8000" in scaf_src and "low" in scaf_src, scaf_src


def test_universal_micro_zone_landmark_routing_across_archetypes() -> None:
    """Verify ANY asset (props, ships, trees, architecture, bipeds) gets Stage-1 Z-band/keyword landmarks & dynamic bounds."""
    import assembly_line as asm

    # 1. Arbitrary unknown prop ("Vintage Brass Microscope") scales generic tiers to Stage-1 bounds_m
    micro_spec = {
        "bounds_m": {"length_x": 0.24, "width_y": 0.20, "height_z": 0.42},
        "skeleton_landmarks": [
            {"part": "horseshoe_foot", "primitive": "loft", "rot_deg": [0, 0, 0], "mirror_y": False, "world_span": "x=-0.1..+0.1 y=-0.08..+0.08 z=0.0..0.06"},
            {"part": "optical_tube", "primitive": "lathe", "rot_deg": [0, 25, 0], "mirror_y": False, "world_span": "x=0.0..+0.08 y=-0.03..+0.03 z=0.22..0.38"},
        ],
        "skin_and_tone": {"primary_skin": {"material": "brass", "preset": "polished_brass"}},
    }
    m_stations = asm.plan_assembly_stations("Vintage Brass Microscope", "prop", "antique brass microscope", micro_spec)
    assert [s["id"] for s in m_stations] == ["base_support", "main_body", "upper_details"], m_stations
    # Compact 0.42m height must scale target_z proportionally instead of hardcoding 1.75m human height
    assert m_stations[0]["target_z"][1] <= 0.15 and m_stations[2]["target_z"][1] <= 0.50, m_stations
    p_base = asm._build_station_prompt(
        m_stations[0], name="Vintage Brass Microscope", archetype="prop",
        brief="antique brass microscope", design_spec=micro_spec,
        skin_palette=micro_spec["skin_and_tone"], tri_budget=8000, compact=True,
    )
    assert "horseshoe_foot" in p_base and "z=0.0..0.06" in p_base, p_base
    assert "Stage-1 overall bounds (X~0.24m, Y~0.20m, Z~0.42m)" in p_base, p_base
    assert "standing adult torso" not in p_base, p_base

    p_top = asm._build_station_prompt(
        m_stations[2], name="Vintage Brass Microscope", archetype="prop",
        brief="antique brass microscope", design_spec=micro_spec,
        skin_palette=micro_spec["skin_and_tone"], tri_budget=8000, compact=True,
    )
    assert "optical_tube" in p_top and "z=0.22..0.38" in p_top, p_top

    # 2. Botanical oak tree worker keeps Stage-1 bark/bough hints without false vehicle/human leakage or 2.8m cap blocking
    tree_spec = {"bounds_m": {"length_x": 3.4, "width_y": 3.4, "height_z": 4.4}}
    t_stations = asm.plan_assembly_stations("Oak Tree", "prop", "mature oak tree with rough bark", tree_spec)
    p_tree = asm._build_station_prompt(
        t_stations[0], name="Oak Tree", archetype="prop",
        brief="mature oak tree", design_spec=tree_spec, skin_palette={}, tri_budget=8000, compact=True,
    )
    assert "botanical tree" in p_tree.lower() and "standing adult torso" not in p_tree.lower(), p_tree



def _write_solid_test_png(path: Path, width: int, height: int, fg_rgb: tuple[int, int, int], box: tuple[float, float, float, float]) -> None:
    import struct
    import zlib

    bg = (232, 234, 238)
    x0, y0, x1, y1 = int(box[0] * width), int(box[1] * height), int(box[2] * width), int(box[3] * height)
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        inside_y = y0 <= y < y1
        for x in range(width):
            r, g, b = fg_rgb if (inside_y and x0 <= x < x1) else bg
            raw.extend((r, g, b))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def test_supercar_rx_ry_swap_and_undertray_grounding_guards() -> None:
    import assembly_line as asm

    st_nose = {
        "id": "undertray_and_nose",
        "title": "Undertray & Front Splitter Nose",
        "target_z": [0.06, 0.36],
        "anchor": [0.0, 0.0, 0.16],
        "parts": ["chassis_undertray", "front_splitter", "front_nose"],
    }
    # 1. Swapped rx/ry on rot=[0, 90, 0] loft produces a 1.72m vertical wall -> must reject
    swapped_bp = {
        "version": 1,
        "asset": {"name": "Lamborghini", "category": "vehicle", "ground_z": 0.0},
        "materials": {"paint": {"preset": "car_paint_red"}, "carbon": {"preset": "matte_carbon"}},
        "parts": [
            {"name": "chassis_undertray", "primitive": "beveled_box", "at": [0.0, 0.0, 0.12], "size": [3.8, 1.8, 0.08], "material": "carbon"},
            {
                "name": "front_nose", "primitive": "loft", "at": [1.5, 0.0, 0.30], "rot": [0.0, 90.0, 0.0],
                "material": "paint", "segments": 16,
                "stations": [
                    {"z": -0.4, "rx": 0.86, "ry": 0.22},
                    {"z": 0.4, "rx": 0.72, "ry": 0.18},
                ],
            },
        ],
    }
    ok_sw, msg_sw, _, _ = asm._validate_station_blueprint(
        st_nose, swapped_bp, name="Lamborghini", archetype="vehicle", kit_bin=None, brief="supercar coupe",
    )
    assert not ok_sw and ("half-height" in msg_sw or "too tall" in msg_sw or "rx=" in msg_sw), (ok_sw, msg_sw)

    # 2. Floating undertray at Z=0.92m -> must reject
    float_bp = {
        "version": 1,
        "asset": {"name": "Lamborghini", "category": "vehicle", "ground_z": 0.0},
        "materials": {"paint": {"preset": "car_paint_red"}, "carbon": {"preset": "matte_carbon"}},
        "parts": [
            {"name": "chassis_undertray", "primitive": "beveled_box", "at": [0.0, 0.0, 0.92], "size": [3.8, 1.8, 0.08], "material": "carbon"},
        ],
    }
    ok_fl, msg_fl, _, _ = asm._validate_station_blueprint(
        st_nose, float_bp, name="Lamborghini", archetype="vehicle", kit_bin=None, brief="supercar coupe",
    )
    assert not ok_fl and "floating" in msg_fl.lower(), (ok_fl, msg_fl)

    # 3. Correct low-slung orientation + grounded undertray passes and assemble_stations keeps undertray low
    good_nose_bp = {
        "version": 1,
        "asset": {"name": "Lamborghini", "category": "vehicle", "ground_z": 0.0},
        "materials": {"paint": {"preset": "car_paint_red"}, "carbon": {"preset": "matte_carbon"}},
        "parts": [
            {"name": "chassis_undertray", "primitive": "beveled_box", "at": [0.0, 0.0, 0.24], "size": [3.8, 1.8, 0.08], "material": "carbon"},
            {
                "name": "front_nose", "primitive": "loft", "at": [1.5, 0.0, 0.28], "rot": [0.0, 90.0, 0.0],
                "material": "paint", "segments": 16,
                "stations": [
                    {"z": -0.4, "rx": 0.22, "ry": 0.86},
                    {"z": 0.4, "rx": 0.16, "ry": 0.72},
                ],
            },
        ],
    }
    ok_ok, msg_ok, norm_nose, _ = asm._validate_station_blueprint(
        st_nose, good_nose_bp, name="Lamborghini", archetype="vehicle", kit_bin=None, brief="supercar coupe",
    )
    assert ok_ok, msg_ok

    wheels_bp = bs.normalize_blueprint_dict({
        "version": 1,
        "asset": {"name": "Lamborghini", "category": "vehicle", "ground_z": 0.0},
        "materials": {"rubber": {"preset": "rubber_tire"}},
        "parts": [
            {"name": "wheel_FL", "primitive": "cylinder", "radius": 0.34, "length": 0.28, "at": [1.3, 0.85, 0.34], "rot": [-90.0, 0.0, 0.0], "mirror_y": True, "material": "rubber"},
            {"name": "wheel_RL", "primitive": "cylinder", "radius": 0.35, "length": 0.32, "at": [-1.3, 0.88, 0.35], "rot": [-90.0, 0.0, 0.0], "mirror_y": True, "material": "rubber"},
        ],
    }, name="Lamborghini", archetype="vehicle", ground_to_floor=True)
    merged, _asm_warns = asm.assemble_stations(
        "Lamborghini",
        "vehicle",
        [
            {"station": {"id": "wheels_and_brakes"}, "ok": True, "blueprint": wheels_bp},
            {"station": {"id": "undertray_and_nose"}, "ok": True, "blueprint": norm_nose},
        ],
    )
    ut_part = next(p for p in merged["parts"] if p["name"] == "chassis_undertray")
    ut_box = bs.part_world_boxes(ut_part, 1.0)[0]
    assert 0.05 <= ut_box[0][2] <= 0.14, ut_box


def test_reference_fidelity_sheet_scoring_and_explicit_url_enforcement() -> None:
    import image_metrics
    import judge_vision
    import providers as prov

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        ref_p = out_dir / "ref_front.png"
        good_render = out_dir / "stage5_renders" / "three_quarter.png"
        bad_render = out_dir / "stage5_renders" / "front.png"
        # Wide green sports car vs tall magenta block
        _write_solid_test_png(ref_p, 128, 96, (30, 185, 65), (0.12, 0.35, 0.88, 0.78))
        _write_solid_test_png(good_render, 128, 128, (35, 180, 68), (0.12, 0.38, 0.88, 0.72))
        _write_solid_test_png(bad_render, 128, 128, (190, 35, 140), (0.35, 0.10, 0.65, 0.90))

        fg_good = image_metrics.compare_foreground_to_reference(good_render, ref_p)
        fg_bad = image_metrics.compare_foreground_to_reference(bad_render, ref_p)
        assert fg_good["fg_similarity_score_0_100"] > fg_bad["fg_similarity_score_0_100"] + 25.0, (fg_good, fg_bad)

        # Build comparison sheet and verify compare_render_to_reference parsing/clamping
        sheet_p = judge_vision.build_reference_comparison_sheet(ref_p, [good_render, bad_render], out_dir / "sheet.png")
        assert sheet_p.is_file() and sheet_p.stat().st_size > 100
        orig_ask_img = judge_vision.ask_image
        try:
            judge_vision.ask_image = lambda *_a, **_kw: json.dumps({
                "reference_match_score": 28,
                "silhouette_match": 32,
                "color_match": 15,
                "same_subject_and_style": False,
                "mismatches": ["Rendered asset color is magenta instead of bright green"],
                "summary": "Mismatch in both proportions and color.",
            })
            vlm_cmp = judge_vision.compare_render_to_reference(
                ref_p, [bad_render, good_render], "Lamborghini", "k",
                model="m", endpoint="http://127.0.0.1:8080/v1/chat/completions", out_sheet=sheet_p,
            )
            assert vlm_cmp["reference_match_score"] == 28 and vlm_cmp["same_subject_and_style"] is False, vlm_cmp
            assert vlm_cmp["mismatches"] == ["Rendered asset color is magenta instead of bright green"], vlm_cmp
        finally:
            judge_vision.ask_image = orig_ask_img

        # compute_stage5_overall_score must cap inflated checkpoints when reference match is low
        capped = bs.compute_stage5_overall_score(
            passed=8, total=8, aesthetic_score=8.0, silhouette_match="yes", critic_score=100.0,
            reference_match=22, same_subject_and_style=False,
        )
        assert capped <= 44.0, f"expected low reference match to cap score, got {capped}"
        faithful = bs.compute_stage5_overall_score(
            passed=8, total=8, aesthetic_score=8.0, silhouette_match="yes", critic_score=100.0,
            reference_match=90, same_subject_and_style=True,
        )
        assert faithful >= 85.0, faithful

        # compare_final_against_spec fails loudly with fail_reference_mismatch on explicit reference mismatch
        dummy_j = prov.Provider(
            id="mock_vl", kind="openai", base_url="http://127.0.0.1:9999/v1", model="mock-vl",
        )
        spec = {
            "subject": {"brief": "Bright green coupe"},
            "saved_points": [{"id": "body", "category": "silhouette", "view": "three_quarter", "q": "Car body visible?", "want": "yes"}],
        }
        orig_render = bs.render_glb_turnaround
        orig_jwith = prov.judge_with
        orig_cwith = prov.critique_with
        orig_rwith = prov.compare_reference_with
        try:
            bs.render_glb_turnaround = lambda *_a, **_kw: [bad_render, good_render]
            prov.judge_with = lambda *_a, **_kw: {
                "status": "PASS",
                "checks": [{"id": "body", "want": "yes", "got": "yes", "ok": True}],
            }
            prov.critique_with = lambda *_a, **_kw: {
                "perceived_subject": "Lamborghini", "silhouette_match": 8, "aesthetic_score": 7.5, "guidance": [],
            }
            prov.compare_reference_with = lambda *_a, **_kw: {
                "reference_match_score": 24,
                "silhouette_match": 20,
                "color_match": 15,
                "same_subject_and_style": False,
                "mismatches": ["Rendered shape is blocky magenta box instead of green wedge supercar"],
                "summary": "Generated render does not match the reference photo.",
                "sheet": str(sheet_p),
            }
            rep, _ = bs.compare_final_against_spec(
                out_dir, spec, name="Lamborghini", archetype="vehicle",
                judge_provider=dummy_j, reference_image=ref_p, explicit_reference=True,
            )
            assert rep["status"] == "fail_reference_mismatch", rep
            assert rep["threshold_passed"] is False, rep
            assert rep["overall_score"] is not None and rep["overall_score"] <= 45.0, rep
            assert any(m.get("id") == "reference_fidelity" for m in rep["missed_points"]), rep
            assert any("reference mismatch" in d.lower() for d in rep["handoff_directives"]), rep
        finally:
            bs.render_glb_turnaround = orig_render
            prov.judge_with = orig_jwith
            prov.critique_with = orig_cwith
            prov.compare_reference_with = orig_rwith

        # Explicit broken reference URL passed to scaffold_new_recipe must raise loudly
        raised = False
        try:
            bs.scaffold_new_recipe(
                "Lamborghini", out_dir / "bad_ref_run",
                reference_image="http://127.0.0.1:1/does_not_exist.png",
                models=[prov.TextModel(provider=dummy_j, model="m")],
            )
        except RuntimeError as exc:
            raised = "reference_image could not be loaded" in str(exc)
        assert raised, "expected RuntimeError when explicit reference_image fails to load"


def test_neural_full_glb_preserved_and_five_stage_fast_path() -> None:
    """Ensure full neural GLBs (`assets/neural_full.glb`) are preserved verbatim, never overwritten by YAML `sculpt`, and fast-pathed to Stage 5."""
    import providers as prov

    with tempfile.TemporaryDirectory(prefix="neural_full_fast_") as td:
        tmp = Path(td)
        bp = {
            "version": 1,
            "asset": {"name": "medussa_head", "ground_z": 0.0, "scale": 1.0},
            "materials": {"stone": {"base_color": [0.7, 0.7, 0.7], "roughness": 0.6, "metallic": 0.0}},
            "parts": [{"name": "body", "kind": "box", "material": "stone", "at": [0.0, 0.0, 0.5], "size": [0.6, 0.6, 1.0]}],
        }

        # Part A: verify_scaffold_dir copies assets/neural_full.glb -> build/<slug>_mesh.glb without invoking sculpt
        r1 = tmp / "case_preserve"
        (r1 / "assets").mkdir(parents=True)
        sentinel = b"glTF_NEURAL_FULL_PRESERVE_MARKER_BYTES"
        (r1 / "assets" / "neural_full.glb").write_bytes(sentinel)
        files = bs.write_scaffold_files(r1, name="Medussa head", slug="medussa_head", archetype="prop_creature", blueprint=bp)
        man = bs.yaml.safe_load(files["manifest"].read_text(encoding="utf-8"))
        assert man.get("neural_full_glb") == "assets/neural_full.glb", man
        assert man.get("preserve_source_mesh") is True, man
        import run_improve as _ri
        assert _ri._llm_variants(r1, r1 / "_w", man, [], 2, set(), []) == []
        assert int(man.get("tri_budget") or 0) >= 16000, man

        orig_kit = bs.find_kit_binary
        orig_run = bs.subprocess.run
        seen_cmds: list[list[str]] = []
        try:
            bs.find_kit_binary = lambda _r=None: Path("/fake/agentrig-kit")

            def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                seen_cmds.append([str(c) for c in cmd])
                if len(cmd) >= 2 and cmd[1] == "sculpt":
                    raise AssertionError("verify_scaffold_dir must NOT run sculpt when neural_full_glb is present")
                if len(cmd) >= 2 and cmd[1] == "critic":
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"score_0_100": 98.0, "findings": []}), stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

            bs.subprocess.run = _fake_run
            ok1, msg1, det1 = bs.verify_scaffold_dir(r1, verify_gate=False, allow_major_warnings=True)
            assert ok1 and msg1 == "ok", (ok1, msg1, det1)
            assert det1.get("neural_full_glb") == "assets/neural_full.glb", det1
            assert (r1 / "build" / "medussa_head_mesh.glb").read_bytes() == sentinel
            assert any(len(c) >= 2 and c[1] == "critic" for c in seen_cmds), seen_cmds
        finally:
            bs.find_kit_binary = orig_kit
            bs.subprocess.run = orig_run

        # Part B: _run_five_stage_once(..., neural_full_mode=True) bypasses Stage 2-4 LLM loops and scores neural GLB directly in Stage 5
        r2 = tmp / "case_stage5"
        (r2 / "assets").mkdir(parents=True)
        (r2 / "assets" / "neural_full.glb").write_bytes(sentinel)
        ref_img = r2 / "ref_front.png"
        ref_img.write_bytes(b"png")

        dummy_p = prov.Provider(id="mock_p", kind="openai", base_url="http://127.0.0.1:9999/v1", model="mock-llm")
        dummy_m = prov.TextModel(provider=dummy_p, model="mock-llm")

        orig_plan = bs.plan_asset_skeleton
        orig_comp = bs.compare_final_against_spec
        orig_invoke = bs._invoke_blueprint_with_rescue
        orig_kit = bs.find_kit_binary
        orig_vlm_read = bs._inspect_reference_image_with_vlm
        invoke_calls = {"n": 0}
        comp_calls = {"n": 0}
        try:
            bs._inspect_reference_image_with_vlm = lambda *_a, **_kw: ("Stone Medusa bust with snake hair.", dummy_p)
            bs.plan_asset_skeleton = lambda *_a, **_kw: {
                "summary": "Medusa bust sculpture with coiled snake hair.",
                "structural_parts": [{"part": "bust", "role": "primary", "primitive": "sphere"}],
                "saved_points": [{"id": "snakes", "category": "silhouette", "view": "front", "q": "Snake hair visible?", "want": "yes"}],
            }

            def _forbidden_invoke(*_a: Any, **_kw: Any) -> Any:
                invoke_calls["n"] += 1
                raise AssertionError("Stage 2/3/4/repair YAML LLM calls must be bypassed under neural_full_mode")

            bs._invoke_blueprint_with_rescue = _forbidden_invoke
            bs.find_kit_binary = lambda _r=None: None

            def _fake_comp(out_d: Path, *_a: Any, **_kw: Any) -> tuple[dict[str, Any], Any]:
                comp_calls["n"] += 1
                assert (out_d / "build" / "medussa_head_mesh.glb").read_bytes() == sentinel
                return {
                    "status": "fail_reference_mismatch",
                    "passed": 1,
                    "total": 1,
                    "overall_score": 22.0,
                    "threshold_passed": False,
                    "missed_points": [{"id": "reference_fidelity", "category": "reference", "question": "Match ref?", "got": "no"}],
                    "handoff_directives": ["fix reference mismatch"],
                    "guidance": [],
                    "renders": [],
                }, dummy_p

            bs.compare_final_against_spec = _fake_comp
            _spec, _skel, _bp, comp, slog, _jp = bs._run_five_stage_once(
                "Medussa head", "medussa_head", "prop_creature", r2,
                brief="Stone Medusa bust",
                ordered_attempts=[dummy_m],
                remote_ms=[dummy_m],
                skill_lessons="",
                providers_path=None,
                repo_root=ROOT,
                verify_gate=False,
                max_repairs=2,
                min_overall_score=50.0,
                judge_provider=dummy_p,
                reference_image=ref_img,
                explicit_reference=True,
                neural_full_mode=True,
            )
            assert invoke_calls["n"] == 0, invoke_calls
            assert comp_calls["n"] == 1, comp_calls
            assert slog.get("stage2_skeleton", {}).get("status") == "bypassed_for_neural_full", slog
            assert slog.get("neural_full_asset", {}).get("status") == "ok", slog
            assert comp.get("repairs_run") == [], comp

            # Part C: _run_five_stage_scaffold runs neural refinement retries (1 + max_generation_retries) when failing threshold
            comp_calls["n"] = 0
            err_caught: bs.ScaffoldQualityError | None = None
            try:
                bs._run_five_stage_scaffold(
                    "Medussa head", "medussa_head", "prop_creature", r2,
                    brief="Stone Medusa bust",
                    ordered_attempts=[dummy_m],
                    remote_ms=[dummy_m],
                    skill_lessons="",
                    skill_state_path=None,
                    providers_path=None,
                    repo_root=ROOT,
                    verify_gate=False,
                    max_repairs=2,
                    min_overall_score=50.0,
                    max_generation_retries=2,
                    reference_image=ref_img,
                    explicit_reference=True,
                    neural_full_mode=True,
                )
            except bs.ScaffoldQualityError as exc:
                err_caught = exc
            assert err_caught is not None, "expected ScaffoldQualityError"
            assert comp_calls["n"] == 3, f"expected 3 neural generation attempts, got {comp_calls['n']}"
            assert len(err_caught.report.get("generations") or []) == 3, err_caught.report
        finally:
            bs.plan_asset_skeleton = orig_plan
            bs.compare_final_against_spec = orig_comp
            bs._invoke_blueprint_with_rescue = orig_invoke
            bs.find_kit_binary = orig_kit
            bs._inspect_reference_image_with_vlm = orig_vlm_read


def test_prepare_neural_full_glb_grounds_and_bakes_pbr_texture() -> None:
    """Validate prepare_neural_full_glb grounds min_y=0, bakes COLOR_0->PNG texture, and emits TANGENT."""
    try:
        import numpy as np
    except Exception:
        return
    import hybrid_front as hf

    pos = np.array([
        [0.0, -0.35, -0.25],
        [0.0, -0.35,  0.25],
        [0.0,  0.45,  0.00],
        [0.3,  0.05,  0.00],
    ], dtype=np.float32)
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9], [0.5, 0.5]], dtype=np.float32)
    col = np.array([
        [0.85, 0.25, 0.20],
        [0.25, 0.75, 0.30],
        [0.30, 0.45, 0.85],
        [0.80, 0.70, 0.20],
    ], dtype=np.float32)
    idx = np.array([0, 1, 2, 0, 1, 3, 1, 2, 3, 2, 0, 3], dtype=np.uint32)

    buf = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def _add(arr: np.ndarray, atype: str, ctype: int, minmax: bool = False) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        off = len(buf)
        buf.extend(raw)
        bv = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc = len(accs)
        obj: dict[str, Any] = {"bufferView": bv, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax:
            obj["min"] = [float(x) for x in arr.min(axis=0)]
            obj["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(obj)
        return acc

    p_i = _add(pos, "VEC3", 5126, minmax=True)
    u_i = _add(uv, "VEC2", 5126)
    c_i = _add(col, "VEC3", 5126)
    idx_i = _add(idx, "SCALAR", 5125)
    raw_gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p_i, "TEXCOORD_0": u_i, "COLOR_0": c_i}, "indices": idx_i}]}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }

    with tempfile.TemporaryDirectory(prefix="prep_neural_") as td:
        tmp = Path(td)
        raw_p = tmp / "raw.glb"
        out_p = tmp / "out.glb"
        hf.write_glb_raw(raw_p, raw_gltf, buf)
        rep = hf.prepare_neural_full_glb(raw_p, out_p)
        assert rep["status"] == "ok", rep
        assert abs(rep["bounds_yup"]["min"][1]) < 1e-3, rep
        assert rep["bounds_yup"]["max"][1] >= 0.65, rep
        assert rep["images"] == 3, rep
        assert rep.get("normal_texture") is True, rep
        assert rep.get("roughness_texture") is True and rep.get("occlusion_texture") is True, rep
        out_gltf, _out_bin, _ = hf.load_glb_raw(out_p)
        attrs = out_gltf["meshes"][0]["primitives"][0]["attributes"]
        assert "POSITION" in attrs and "NORMAL" in attrs and "TEXCOORD_0" in attrs and "TANGENT" in attrs, attrs
        assert "COLOR_0" not in attrs, attrs
        assert len(out_gltf.get("images") or []) == 3, out_gltf.get("images")
        mat0 = out_gltf["materials"][0]
        assert mat0["pbrMetallicRoughness"]["roughnessFactor"] <= 0.6, mat0
        assert mat0.get("normalTexture", {}).get("index") == 1, mat0
        assert mat0["pbrMetallicRoughness"].get("metallicRoughnessTexture", {}).get("index") == 2, mat0
        assert mat0.get("occlusionTexture", {}).get("index") == 2, mat0


def test_reference_sheet_renders_three_panel_strip_with_slate_matte() -> None:
    """Validate build_reference_comparison_sheet builds a 3-panel strip [REF | FRONT | 3/4] and composites RGBA alpha over slate."""
    try:
        from PIL import Image
    except Exception:
        return

    with tempfile.TemporaryDirectory(prefix="ref_sheet_") as td:
        tmp = Path(td)
        ref_p = tmp / "ref.png"
        front_p = tmp / "front.png"
        tq_p = tmp / "three_quarter.png"
        out_p = tmp / "sheet.png"

        # Transparent 400x400 RGBA corner with solid center square (thumbnails to 372x372 at ox=24, oy=38)
        rgba = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
        for y in range(140, 260):
            for x in range(140, 260):
                rgba.putpixel((x, y), (200, 180, 160, 255))
        rgba.save(ref_p)
        Image.new("RGB", (400, 400), (45, 50, 60)).save(front_p)
        Image.new("RGB", (400, 400), (50, 55, 65)).save(tq_p)

        res = jv.build_reference_comparison_sheet(ref_p, [front_p, tq_p], out_p)
        assert res == out_p and out_p.is_file()
        sheet = Image.open(out_p)
        assert sheet.size == (420 * 3, 360 + 300), sheet.size
        # Top row thumbnails 400x400 -> 312x312 at ox=54, oy=38; transparent corner must be matted over slate (38, 42, 50)
        px = sheet.getpixel((60, 44))
        assert px[:3] == (38, 42, 50), px
        center_px = sheet.getpixel((210, 194))
        assert center_px[:3] == (200, 180, 160), center_px
        # Bottom row (y >= 360) must render zoomed-in head/upper close-up crops
        head_crop_px = sheet.getpixel((210, 520))
        assert head_crop_px[:3] == (200, 180, 160), head_crop_px



def test_triposr_orientation_split_hemisphere_uv_and_outward_winding() -> None:
    """Verify source_backend='triposr' rotates Z-up/-X-front -> +Y-up/+X-front, splits front/back UVs, and flips inward winding."""
    try:
        import numpy as np
    except Exception:
        return
    import hybrid_front as hf

    # Raw TripoSR box: front face at x_raw = -0.3 (tall along z_raw in [-0.2..+0.6]), inverted winding
    pos = np.array([
        [-0.3, -0.2, -0.2],  # 0 front bottom-left
        [-0.3,  0.2, -0.2],  # 1 front bottom-right
        [-0.3,  0.2,  0.6],  # 2 front top-right
        [-0.3, -0.2,  0.6],  # 3 front top-left
        [ 0.3, -0.2, -0.2],  # 4 back bottom-left
        [ 0.3,  0.2, -0.2],  # 5 back bottom-right
        [ 0.3,  0.2,  0.6],  # 6 back top-right
        [ 0.3, -0.2,  0.6],  # 7 back top-left
    ], dtype=np.float32)
    # Bright peach on front (-0.3), dark charcoal on back (+0.3)
    col = np.array([[0.95, 0.78, 0.65]] * 4 + [[0.10, 0.10, 0.12]] * 4, dtype=np.float32)
    # Inward-wound box faces (reversed winding so signed volume is negative)
    idx = np.array([
        0, 2, 1, 0, 3, 2,  # front (-X_raw)
        4, 5, 6, 4, 6, 7,  # back (+X_raw)
        0, 1, 5, 0, 5, 4,  # bottom (-Z_raw)
        3, 7, 6, 3, 6, 2,  # top (+Z_raw)
        0, 4, 7, 0, 7, 3,  # left (-Y_raw)
        1, 2, 6, 1, 6, 5,  # right (+Y_raw)
    ], dtype=np.uint32)

    buf = bytearray()
    bvs: list[dict] = []
    accs: list[dict] = []

    def _add(arr, atype, ctype, minmax=False):
        while len(buf) % 4:
            buf.extend(b"\x00")
        raw = np.ascontiguousarray(arr).tobytes()
        off = len(buf)
        buf.extend(raw)
        bv_i = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc = {"bufferView": bv_i, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(acc)
        return len(accs) - 1

    p_i = _add(pos, "VEC3", 5126, minmax=True)
    c_i = _add(col, "VEC3", 5126)
    idx_i = _add(idx, "SCALAR", 5125)
    raw_gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p_i, "COLOR_0": c_i}, "indices": idx_i}]}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }

    with tempfile.TemporaryDirectory(prefix="triposr_fix_") as td:
        tmp = Path(td)
        raw_p = tmp / "raw_tri.glb"
        out_p = tmp / "out_tri.glb"
        hf.write_glb_raw(raw_p, raw_gltf, buf)
        rep = hf.prepare_neural_full_glb(raw_p, out_p, source_backend="triposr")
        assert rep["status"] == "ok", rep
        out_gltf, out_bin, _ = hf.load_glb_raw(out_p)
        prim = out_gltf["meshes"][0]["primitives"][0]
        out_pos = hf._read_accessor(out_gltf, out_bin, prim["attributes"]["POSITION"])
        out_uv = hf._read_accessor(out_gltf, out_bin, prim["attributes"]["TEXCOORD_0"])
        out_idx = hf._read_accessor(out_gltf, out_bin, prim["indices"]).reshape((-1, 3))
        # Upright height (+Y): was z_raw span 0.8 (vs y_raw span 0.4) -> Y span must be 2x Z span
        span = out_pos.max(axis=0) - out_pos.min(axis=0)
        assert span[1] > span[2] * 1.5, f"expected upright Y span > Z span, got {span}"
        # Positive outward signed volume
        v0, v1, v2 = out_pos[out_idx[:, 0]], out_pos[out_idx[:, 1]], out_pos[out_idx[:, 2]]
        sv = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
        assert sv > 0.0, f"expected positive outward volume, got {sv}"
        # Front (+X > 0) and Back (+X < 0) triangles sit in disjoint UV halves (never overlapping)
        tri_cx = (out_pos[out_idx[:, 0], 0] + out_pos[out_idx[:, 1], 0] + out_pos[out_idx[:, 2], 0]) / 3.0
        f_uvs = out_uv[out_idx[tri_cx >= 0.0].reshape(-1)]
        b_uvs = out_uv[out_idx[tri_cx < 0.0].reshape(-1)]
        assert float(f_uvs[:, 0].max()) <= 0.49, f"front UVs leaked past 0.48: {f_uvs[:, 0].max()}"
        assert float(b_uvs[:, 0].min()) >= 0.51, f"back UVs leaked below 0.52: {b_uvs[:, 0].min()}"


def test_triposr_fast_runner_cli_and_chunk_size() -> None:
    """Verify scripts/runners/triposr_fast.py parses CLI flags and picks adaptive CPU chunk size."""
    import importlib.util

    runner_p = Path(__file__).resolve().parents[1] / "scripts" / "runners" / "triposr_fast.py"
    assert runner_p.is_file(), runner_p
    spec = importlib.util.spec_from_file_location("triposr_fast", str(runner_p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.pick_chunk_size("cpu", ram_gib=16.0) == 16384
    assert mod.pick_chunk_size("cpu", ram_gib=4.0) == 8192
    assert mod.pick_chunk_size("cuda:0", ram_gib=32.0) == 8192
    args = mod.build_parser().parse_args([
        "--triposr-dir", "/tmp/tsr",
        "--image", "/tmp/ref.png",
        "--output-dir", "/tmp/out",
        "--device", "cpu",
        "--mc-resolution", "256",
    ])
    assert args.mc_resolution == 256
    assert args.device == "cpu"


def test_assembly_line_swaps_inverted_supercar_rx_ry() -> None:
    """Verify _repair_station_ant_mistakes swaps rx/ry when a supercar loft with rot=[0,90,0] has rx > ry."""
    import assembly_line as al

    station = {"id": "main_body_and_hood", "target_z": [0.14, 0.78]}
    bp = {
        "asset": {"name": "lamborghini", "scale": 1.0},
        "materials": {"paint": {"preset": "ceramic_gloss", "rgb": [0.75, 0.76, 0.78]}},
        "parts": [{
            "name": "hood_panel",
            "primitive": "loft",
            "at": [0.8, 0.0, 0.45],
            "rot": [0.0, 90.0, 0.0],
            "material": "paint",
            "stations": [
                {"z": -0.6, "rx": 0.75, "ry": 0.16},
                {"z":  0.6, "rx": 0.72, "ry": 0.12},
            ],
        }],
    }
    al._repair_station_ant_mistakes(station, bp, name="Lamborghini", archetype="vehicle", brief="low-slung supercar", auto_fix_rx_ry=True)
    st0 = bp["parts"][0]["stations"][0]
    assert st0["rx"] <= 0.38 and st0["ry"] >= 0.70, f"expected rx/ry swap, got {bp['parts'][0]['stations']}"




def test_triposr_native_pos_x_front_preserved_and_smart_uv_overridden() -> None:
    """Verify native TripoSR +X front is preserved (not flipped to -X), Smart-UVs are replaced, and ref alignment works."""
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return
    import hybrid_front as hf

    # Native TripoSR: bright sculpted front at +X_raw (+0.3), dark back at -X_raw (-0.3), plus fragmented UVs [0..1]
    pos = np.array([
        [ 0.3, -0.2, -0.2],  # 0 front (+X_raw)
        [ 0.3,  0.2, -0.2],  # 1
        [ 0.3,  0.2,  0.6],  # 2
        [ 0.3, -0.2,  0.6],  # 3
        [-0.3, -0.2, -0.2],  # 4 back (-X_raw)
        [-0.3,  0.2, -0.2],  # 5
        [-0.3,  0.2,  0.6],  # 6
        [-0.3, -0.2,  0.6],  # 7
    ], dtype=np.float32)
    col = np.array([[0.85, 0.85, 0.85]] * 4 + [[0.10, 0.10, 0.12]] * 4, dtype=np.float32)
    frag_uv = np.array([
        [0.05, 0.05], [0.95, 0.10], [0.90, 0.92], [0.10, 0.88],
        [0.12, 0.15], [0.85, 0.20], [0.80, 0.85], [0.15, 0.82],
    ], dtype=np.float32)
    idx = np.array([
        0, 1, 2, 0, 2, 3,  # +X_raw
        4, 6, 5, 4, 7, 6,  # -X_raw
        0, 4, 5, 0, 5, 1,  # -Z_raw
        3, 2, 6, 3, 6, 7,  # +Z_raw
        0, 3, 7, 0, 7, 4,  # -Y_raw
        1, 5, 6, 1, 6, 2,  # +Y_raw
    ], dtype=np.uint32)

    buf = bytearray()
    bvs: list[dict] = []
    accs: list[dict] = []

    def _add(arr, atype, ctype, minmax=False):
        while len(buf) % 4:
            buf.extend(b"\x00")
        raw = np.ascontiguousarray(arr).tobytes()
        off = len(buf)
        buf.extend(raw)
        bv_i = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        acc = {"bufferView": bv_i, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(acc)
        return len(accs) - 1

    p_i = _add(pos, "VEC3", 5126, minmax=True)
    u_i = _add(frag_uv, "VEC2", 5126)
    c_i = _add(col, "VEC3", 5126)
    idx_i = _add(idx, "SCALAR", 5125)
    raw_gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": p_i, "TEXCOORD_0": u_i, "COLOR_0": c_i}, "indices": idx_i}]}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }

    with tempfile.TemporaryDirectory(prefix="tsr_posx_") as td:
        tmp = Path(td)
        raw_p = tmp / "raw_tri_posx.glb"
        out_p = tmp / "out_tri_posx.glb"
        ref_p = tmp / "ref.png"
        # Reference image: light stone subject centered on white studio background
        im = Image.new("RGB", (96, 96), (245, 245, 245))
        for yy in range(18, 80):
            for xx in range(28, 68):
                im.putpixel((xx, yy), (185, 185, 185))
        im.save(ref_p)
        hf.write_glb_raw(raw_p, raw_gltf, buf)
        rep = hf.prepare_neural_full_glb(raw_p, out_p, source_backend="triposr", ref_image=ref_p)
        assert rep["status"] == "ok", rep
        assert rep["aligned_yaw_deg"] == 0, f"expected +X front preserved without yaw flip, got {rep}"
        out_gltf, out_bin, _ = hf.load_glb_raw(out_p)
        prim = out_gltf["meshes"][0]["primitives"][0]
        out_pos = hf._read_accessor(out_gltf, out_bin, prim["attributes"]["POSITION"])
        out_uv = hf._read_accessor(out_gltf, out_bin, prim["attributes"]["TEXCOORD_0"])
        out_idx = hf._read_accessor(out_gltf, out_bin, prim["indices"]).reshape((-1, 3))
        tri_cx = (out_pos[out_idx[:, 0], 0] + out_pos[out_idx[:, 1], 0] + out_pos[out_idx[:, 2], 0]) / 3.0
        f_uvs = out_uv[out_idx[tri_cx >= 0.0].reshape(-1)]
        b_uvs = out_uv[out_idx[tri_cx < 0.0].reshape(-1)]
        assert float(f_uvs[:, 0].max()) <= 0.49, f"fragmented Smart-UV leaked into front atlas: {f_uvs[:, 0].max()}"
        assert float(b_uvs[:, 0].min()) >= 0.51, f"fragmented Smart-UV leaked into back atlas: {b_uvs[:, 0].min()}"


def test_neural_full_high_budget_and_retry_forwarding() -> None:
    """Verify neural full sculpts preserve high tri budget (85k+) and expose mc_resolution/foreground_ratio on retries."""
    import inspect
    import local_gen3d

    sig = inspect.signature(local_gen3d.generate_local_mesh)
    assert "mc_resolution" in sig.parameters
    assert "foreground_ratio" in sig.parameters
    assert "skip_retopo" in sig.parameters
    bs_src = (Path(__file__).resolve().parent / "improve" / "blueprint_scaffold.py").read_text(encoding="utf-8")
    assert "max(int(tri_budget or 8000), 85000)" in bs_src
    assert "total_generations = 1 if _use_neural_full" not in bs_src
    assert "retry_mc = 304" in bs_src


def test_render_fx_pipeline_presets_and_manifest_schema() -> None:
    """Verify render_fx schema, castle flagship FX, new presets, and ORM texture packing."""
    import shutil
    import subprocess
    import yaml
    fx_castle = bs.synthesize_render_fx("architecture", "Medieval Castle", "moat, banners, foliage")
    expected_true = (
        "cascaded_shadows",
        "albedo_maps",
        "roughness_maps",
        "ao_maps",
        "gpu_instancing",
        "translucent_leaves",
        "particle_petals",
        "cloth_simulation",
        "screen_space_reflection",
        "volumetric_fog",
        "rim_light",
        "motion_blur",
        "bloom",
        "subsurface_scattering",
        "contact_shadows",
        "aerial_perspective",
    )
    for k in expected_true:
        assert fx_castle.get(k) is True, f"castle render_fx missing {k}: {fx_castle}"
    assert fx_castle["profile"] == "castle"

    man = bs.synthesize_manifest("Royal Castle", "royal_castle", "architecture", ["idle"], None)
    assert isinstance(man.get("render_fx"), dict)
    assert man["render_fx"]["cascaded_shadows"] is True
    assert man["render_fx"]["cloth_simulation"] is True

    # New material presets map cleanly
    assert bs.resolve_preset_name("sakura_petal") == "translucent_leaf"
    assert bs.resolve_preset_name("royal_banner") == "cloth_banner"
    assert bs.resolve_preset_name("moat_water") == "moat_water"
    assert bs.resolve_preset_name("stained_glass") == "translucent_crystal"

    # Castle template manifest + verify/materials.yml + JS syntax & exports
    cm_doc = yaml.safe_load((ROOT / "scripts/templates/castle_v1/manifest.yml").read_text(encoding="utf-8"))
    for k in expected_true:
        assert cm_doc["render_fx"].get(k) is True, f"castle template missing {k}"
    mats_doc = yaml.safe_load((ROOT / "verify/materials.yml").read_text(encoding="utf-8"))
    cls_names = {c["name"] for c in mats_doc["styles"]["modern_flat"]["classes"]}
    assert {"translucent_foliage", "water_reflective", "translucent_crystal"}.issubset(cls_names)

    fx_src = (ROOT / "verify/web/fx_pipeline.mjs").read_text(encoding="utf-8")
    for sym in (
        "resolveFxConfig",
        "enhancePbrMaterials",
        "createCascadedShadowRig",
        "createVolumetricAtmosphere",
        "createInstancedFloraAndPetals",
        "createFxPostPipeline",
    ):
        assert f"export function {sym}" in fx_src, sym
    if shutil.which("node"):
        for js_name in ("fx_pipeline.mjs", "harness.mjs", "castle_shots_page.mjs", "shots_page.mjs", "video_stage_page.mjs", "castle_shots.mjs", "render_shots.mjs"):
            res = subprocess.run(["node", "--check", str(ROOT / "verify/web" / js_name)], capture_output=True, text=True)
            assert res.returncode == 0, f"{js_name} syntax check failed: {res.stderr}"


def test_prepare_neural_full_glb_bakes_orm_and_occlusion_maps() -> None:
    """Verify prepare_neural_full_glb emits baseColor, normal, metallicRoughness, and occlusion maps."""
    try:
        import numpy as np
    except Exception:
        return
    import hybrid_front as hf
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        raw_p = td_p / "raw.glb"
        out_p = td_p / "out.glb"
        pos = np.array([[0.0, 0.0, 0.2], [0.2, 0.0, 0.0], [0.0, 0.6, 0.0], [-0.2, 0.0, 0.0]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3], [1, 3, 2], [0, 3, 1]], dtype=np.uint32)
        cols = np.array([[0.8, 0.5, 0.3], [0.4, 0.4, 0.4], [0.9, 0.8, 0.7], [0.3, 0.3, 0.3]], dtype=np.float32)
        buf = bytearray()
        bvs, accs = [], []
        for arr, atype, ctype in ((pos, "VEC3", 5126), (cols, "VEC3", 5126), (tris.reshape(-1), "SCALAR", 5125)):
            raw = arr.tobytes()
            off = len(buf)
            buf.extend(raw)
            bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
            accs.append({"bufferView": len(bvs) - 1, "componentType": ctype, "count": int(arr.shape[0]), "type": atype})
        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
            "accessors": accs,
            "bufferViews": bvs,
            "buffers": [{"byteLength": len(buf)}],
        }
        hf.write_glb_raw(raw_p, gltf, bytes(buf))
        res = hf.prepare_neural_full_glb(raw_p, out_p, bake_size=128)
        assert res["roughness_texture"] is True
        assert res["occlusion_texture"] is True
        out_gltf, _, _ = hf.load_glb_raw(out_p)
        mat = out_gltf["materials"][0]
        pbr = mat["pbrMetallicRoughness"]
        assert pbr["roughnessFactor"] <= 0.6
        assert "baseColorTexture" in pbr
        assert "metallicRoughnessTexture" in pbr
        assert "normalTexture" in mat
        assert "occlusionTexture" in mat



def test_bust_head_judge_questions_and_spec_dedup() -> None:
    """Verify bust/head subjects avoid leg/tail/wing judge questions, skip *_spec duplicates, and clean bracket truncation."""
    import yaml
    custom_noisy = [
        {
            "id": "subject_identity",
            "view": "three_quarter",
            "q": "Looking strictly at the 3D silhouette, is this unmistakably a recognizable Medussa head ([Reference guidance (url): front swatches #787168, #99948b] [STRICT REFERENCE FIDELITY: Match the exact silhouette, proportions, stance, primary color, and distinctive details visible in the reference image.]) rather than a plain block?",
            "want": "yes",
        },
        {
            "id": "side_profile_layout",
            "view": "side_profile",
            "q": "In side profile, does the Medussa head show accurate front-to-back structural proportions (distinct front/head separated from the main body, and any rear/tail extending cleanly backward rather than truncated or folded inside)?",
            "want": "yes",
        },
        {
            "id": "serpent_crown",
            "view": "three_quarter",
            "q": "Does the sculpted head feature coiled serpents framing the brow and temples?",
            "want": "yes",
        },
    ]
    man = bs.synthesize_manifest(
        "Medussa head",
        "medussa_head",
        "prop_creature",
        ["idle"],
        None,
        brief="[Reference guidance (url): front swatches #787168] [STRICT REFERENCE FIDELITY: Match stone Medusa bust] Coiled stone Medusa bust",
        custom_questions=custom_noisy,
        neural_full_glb="assets/neural_full.glb",
        tri_budget=97749,
    )
    qs = man["judge_questions"]
    qids = [q["id"] for q in qs]
    assert not any(qid.endswith("_spec") for qid in qids), qids
    assert "serpent_crown" in qids, qids
    assert len(qids) == len(set(qids)), qids
    joined = "\n".join(q["q"] for q in qs)
    assert "rear/tail" not in joined.lower(), joined
    assert "under-body leg" not in joined.lower(), joined
    assert "limbs, wings" not in joined.lower(), joined
    assert "[Reference guidance" not in joined and "[STRICT REFERENCE" not in joined, joined

    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "manifest.yml"
        legacy = dict(man)
        legacy["judge_questions"] = custom_noisy + [
            {"id": "subject_identity_spec", "view": "three_quarter", "q": "Looking strictly at [STRICT REFERENCE FIDELITY: truncated", "want": "yes"},
            {"id": "ground_and_clearance", "view": "side_profile", "q": "Is the Medussa head grounded cleanly with realistic under-body leg/support clearance?", "want": "yes"},
        ]
        mp.write_text(yaml.safe_dump(legacy, sort_keys=False), encoding="utf-8")
        assert bs.upgrade_resumed_manifest_questions(mp) is True
        upgraded = yaml.safe_load(mp.read_text(encoding="utf-8"))
        uqids = [q["id"] for q in upgraded["judge_questions"]]
        assert not any(qid.endswith("_spec") for qid in uqids), uqids
        assert "under-body leg" not in "\n".join(q["q"] for q in upgraded["judge_questions"]).lower()


def test_neural_polish_variants_and_preserved_mesh_scoring() -> None:
    """Verify neural_full_glb gets PBR polish variants, respects tri_budget in quality_score, and suppresses 1-mesh warnings."""
    try:
        import numpy as np
        import yaml
    except Exception:
        return
    import hybrid_front as hf
    import run_improve as ri
    import sweep

    # 1. Unified 1-mesh high-tri sculpt respects tri_budget & skips <16 meshes defect when preserve_source_mesh=True
    verdict = {
        "status": "PASS",
        "glb": {"meshes": 1, "anim_channel_count": 1, "prim_vertex_counts": [49000]},
        "scene_metrics": {"meshes": 1, "triangles": 97749, "uv_coverage_pct": 88.0},
    }
    sugs_norm = ri._score_suggestions(verdict, preserve_source_mesh=False)
    sugs_pres = ri._score_suggestions(verdict, preserve_source_mesh=True)
    assert any(d.get("code") == "low_mesh_layering" for d in sugs_norm)
    assert not any(d.get("code") == "low_mesh_layering" for d in sugs_pres), sugs_pres

    q_without_budget = ri.quality_score(verdict, 6, 7, craftsmanship_score=85.0)
    q_with_budget = ri.quality_score(verdict, 6, 7, craftsmanship_score=85.0, tri_budget=97749)
    assert q_with_budget > q_without_budget and q_with_budget >= 80.0, (q_without_budget, q_with_budget)

    # 2. polish_neural_glb_surface + build_neural_polish_variants produce clean re-baked GLBs + render_fx updates
    with tempfile.TemporaryDirectory() as td:
        rdir = Path(td) / "medussa_head" / "v1"
        assets = rdir / "assets"
        assets.mkdir(parents=True)
        raw_p = Path(td) / "raw.glb"
        baked_p = assets / "neural_full.glb"
        pos = np.array([[0.0, 0.0, 0.2], [0.2, 0.0, 0.0], [0.0, 0.6, 0.0], [-0.2, 0.0, 0.0]], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3], [1, 3, 2], [0, 3, 1]], dtype=np.uint32)
        cols = np.array([[0.7, 0.65, 0.6], [0.4, 0.38, 0.35], [0.85, 0.8, 0.75], [0.3, 0.28, 0.25]], dtype=np.float32)
        buf = bytearray()
        bvs, accs = [], []
        for arr, atype, ctype in ((pos, "VEC3", 5126), (cols, "VEC3", 5126), (tris.reshape(-1), "SCALAR", 5125)):
            raw = arr.tobytes()
            off = len(buf)
            buf.extend(raw)
            bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
            accs.append({"bufferView": len(bvs) - 1, "componentType": ctype, "count": int(arr.shape[0]), "type": atype})
        hf.write_glb_raw(raw_p, {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
            "accessors": accs, "bufferViews": bvs, "buffers": [{"byteLength": len(buf)}],
        }, bytes(buf))
        hf.prepare_neural_full_glb(raw_p, baked_p, bake_size=64)
        man = bs.synthesize_manifest(
            "Medussa head", "medussa_head", "prop_creature", ["idle"], None,
            neural_full_glb="assets/neural_full.glb", tri_budget=97749,
        )
        (rdir / "manifest.yml").write_text(yaml.safe_dump(man, sort_keys=False), encoding="utf-8")
        (rdir / "improve.yml").write_text("version: 1\naxes: []\n", encoding="utf-8")

        vars_out = sweep.build_neural_polish_variants(rdir, Path(td) / "variants", max_variants=2)
        assert len(vars_out) == 2, vars_out
        v0_glb = vars_out[0].recipe_dir / "assets" / "neural_full.glb"
        v0_gltf, _, _ = hf.load_glb_raw(v0_glb)
        assert len(v0_gltf.get("images") or []) == 3
        assert v0_gltf["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] <= 0.6
        v0_man = yaml.safe_load((vars_out[0].recipe_dir / "manifest.yml").read_text(encoding="utf-8"))
        assert v0_man["render_fx"]["rim_light"] is True
        assert ri._recipe_source_fingerprint(rdir, man) != ri._recipe_source_fingerprint(vars_out[0].recipe_dir, v0_man)


def test_reference_image_strict_scope_no_hardcoding() -> None:
    """Verify ANY reference-image asset builds/judges strictly what is in the image without extra body/limb assumptions or wasted Stage-1 skeleton LLM calls."""
    import yaml
    import judge_vision as jv
    import providers as prov

    # 1. Arbitrary subject name (no hardcoded head/bust keyword) with reference_image_file avoids body/limb/tail/wing questions
    noisy_custom = [
        {"id": "extra_legs", "view": "side_profile", "q": "Does the character stand upright on two legs with articulated arms and torso?", "want": "yes"},
        {"id": "snake_hair", "view": "front", "q": "Does the sculpture preserve the coiled detail visible in the reference image?", "want": "yes"},
    ]
    man = bs.synthesize_manifest(
        "Mythic Relic", "mythic_relic", "prop_creature", ["idle"], None,
        brief="Carved stone carving matching reference image",
        custom_questions=noisy_custom,
        reference_image_file="ref_front.png",
        neural_full_glb="assets/neural_full.glb",
    )
    q_text = "\n".join(q["q"] for q in man["judge_questions"]).lower()
    assert "without inventing unrequested extra body parts" in q_text, q_text
    for bad in ("two legs", "four distinct legs", "rear/tail", "limbs, wings", "torso", "fat belly"):
        assert bad not in q_text, (bad, q_text)
    assert any(q["id"] == "snake_hair" for q in man["judge_questions"]), man["judge_questions"]

    # 2. _run_five_stage_once with neural_full_mode + reference_image skips plan_asset_skeleton() completely
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rdir = tmp / "mythic_relic" / "v1"
        (rdir / "assets").mkdir(parents=True)
        (rdir / "assets" / "neural_full.glb").write_bytes(b"glTF" + b"\x00" * 16)
        ref_img = rdir / "ref_front.png"
        ref_img.write_bytes(b"png")

        dummy_p = prov.Provider(id="mock_p", kind="openai", base_url="http://127.0.0.1:9999/v1", model="mock-llm")
        dummy_m = prov.TextModel(provider=dummy_p, model="mock-llm")

        orig_plan = bs.plan_asset_skeleton
        orig_comp = bs.compare_final_against_spec
        orig_kit = bs.find_kit_binary
        orig_vlm = bs._inspect_reference_image_with_vlm
        plan_calls = {"n": 0}
        try:
            bs._inspect_reference_image_with_vlm = lambda *_a, **_kw: ("Stone head carving only, no torso or body shown.", dummy_p)

            def _forbidden_plan(*_a: Any, **_kw: Any) -> Any:
                plan_calls["n"] += 1
                raise AssertionError("plan_asset_skeleton must be skipped for reference_image + neural_full_mode")

            bs.plan_asset_skeleton = _forbidden_plan
            bs.find_kit_binary = lambda _r=None: None
            bs.compare_final_against_spec = lambda *_a, **_kw: ({
                "status": "pass",
                "passed": 6,
                "total": 6,
                "overall_score": 88.0,
                "threshold_passed": True,
                "missed_points": [],
                "handoff_directives": [],
                "guidance": [],
                "renders": [],
            }, dummy_p)

            spec, _sk, _bp, _cmp, slog, _jp = bs._run_five_stage_once(
                "Mythic Relic", "mythic_relic", "prop_creature", rdir,
                brief="Stone carving",
                ordered_attempts=[dummy_m],
                remote_ms=[dummy_m],
                skill_lessons="",
                providers_path=None,
                repo_root=ROOT,
                verify_gate=False,
                max_repairs=1,
                min_overall_score=50.0,
                judge_provider=dummy_p,
                reference_image=ref_img,
                explicit_reference=True,
                neural_full_mode=True,
            )
            assert plan_calls["n"] == 0, plan_calls
            assert slog["stage1_design_spec"]["mode"] == "reference_direct_bypassed_skeleton_llm", slog
            sp_q = "\n".join(str(x.get("q") or "") for x in (spec.get("saved_points") or [])).lower()
            assert "limbs" not in sp_q and "torso" not in sp_q, sp_q

            # 3. upgrade_resumed_manifest_questions cleans stale leg/torso questions on any recipe with reference_image
            mp = rdir / "manifest.yml"
            mp.write_text(yaml.safe_dump({
                "id": "mythic_relic/v1",
                "reference_image": "ref_front.png",
                "brief": "Stone carving matching reference image",
                "judge_questions": [
                    {"id": "side_profile_layout", "view": "side_profile", "q": "Does the torso connect cleanly to four distinct legs and tail?", "want": "yes"},
                ],
            }, sort_keys=False), encoding="utf-8")
            assert bs.upgrade_resumed_manifest_questions(mp) is True
            upgraded = yaml.safe_load(mp.read_text(encoding="utf-8"))
            up_q = "\n".join(q["q"] for q in upgraded["judge_questions"]).lower()
            assert "torso" not in up_q and "legs" not in up_q and "tail" not in up_q, up_q
        finally:
            bs.plan_asset_skeleton = orig_plan
            bs.compare_final_against_spec = orig_comp
            bs.find_kit_binary = orig_kit
            bs._inspect_reference_image_with_vlm = orig_vlm
    # 2b. strict_reference_scope=False preserves full-body anatomy questions for undescribed auto-fetched refs
    man_auto = bs.synthesize_manifest(
        "Warrior", "warrior", "biped", ["idle"], None,
        brief="Armored warrior",
        reference_image_file="ref_front.png",
        strict_reference_scope=False,
        reference_explicit=False,
    )
    assert man_auto.get("reference_image") == "ref_front.png"
    assert man_auto.get("reference_explicit") is False
    auto_qs = {q.get("id"): q.get("q", "").lower() for q in man_auto.get("judge_questions") or []}
    assert "humanoid_posture" in auto_qs and "torso" in auto_qs["humanoid_posture"], auto_qs

    # 4. judge_vision.critique_visual_defects does not force rear/tail/wings/legs rules on reference_image assets
    captured_prompts: list[str] = []
    orig_ask = jv.ask_image
    try:
        jv.ask_image = lambda _img, prompt, *_a, **_kw: (captured_prompts.append(prompt) or '{"perceived_subject": "stone carving", "silhouette_match": 90, "defects": [], "guidance": [], "aesthetic_score": 8, "craftsmanship_score": 88, "summary": "solid"}')
        with tempfile.TemporaryDirectory() as td2:
            png = Path(td2) / "three_quarter.png"
            png.write_bytes(b"png")
            jv.critique_visual_defects(
                {"id": "mythic_relic/v1", "reference_image": "ref_front.png"},
                [png],
                "key",
                endpoint="https://example.invalid/v1/chat/completions",
            )
            assert captured_prompts, "expected ask_image call"
            assert "rear/tail extends visibly backward" not in captured_prompts[0]
            assert "never mark missing legs, torso" in captured_prompts[0].lower()
    finally:
        jv.ask_image = orig_ask




def test_wizard_triposr_backdrop_cleanup_and_no_sideways_yaw() -> None:
    """Verify studio-backdrop flood fill strips flat white/grey walls and TripoSR never rotates 90/270 deg sideways."""
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return
    import importlib.util
    import hybrid_front as hf

    runner_p = Path(__file__).resolve().parents[1] / "scripts" / "runners" / "triposr_fast.py"
    spec = importlib.util.spec_from_file_location("triposr_fast_test", str(runner_p))
    assert spec is not None and spec.loader is not None
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)

    # Synthetic light-grey/white studio backdrop (232,232,230) with blue wizard cone + white beard inside
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[:, :, :3] = [232, 232, 230]
    rgba[:, :, 3] = 255
    rgba[10:28, 22:42, :3] = [30, 80, 165]   # blue wizard hat
    rgba[28:32, 22:42, :3] = [140, 130, 125] # stitch seam
    rgba[32:50, 24:40, :3] = [245, 244, 242] # white beard enclosed below blue brim / seam
    rgba[50:56, 20:44, :3] = [28, 72, 155]   # blue cloak base
    cleaned = tf._strip_connected_border_backdrop(rgba)
    assert int(cleaned[2, 2, 3]) == 0, "outer light-grey studio backdrop must be cleared"
    assert int(cleaned[18, 32, 3]) == 255, "blue wizard hat must stay opaque"
    assert int(cleaned[40, 32, 3]) == 255, "enclosed white beard must stay opaque"

    # Simulate post-rembg RGBA: rembg cleared the outer 2px border (opaque_frac == 0) AND shadow floor,
    # yet left an interior bright white pocket between wizard & detached star plus alpha=15 studio haze!
    orig_rgb = rgba[:, :, :3].copy()
    orig_rgb[14:22, 46:54] = [245, 200, 40]  # detached yellow floating star
    post_rembg = np.zeros_like(rgba)
    post_rembg[:, :, :3] = orig_rgb
    post_rembg[6:58, 18:56, 3] = 255        # rembg kept box containing interior white pocket
    post_rembg[4:12, 4:14, 3] = 15          # faint rembg matting haze outside wizard
    cleaned_post = tf._strip_connected_border_backdrop(post_rembg, orig_rgb=orig_rgb)
    assert int(cleaned_post[20, 43, 3]) == 0, "interior white pocket between wizard and star must be stripped post-rembg"
    assert int(cleaned_post[8, 8, 3]) == 0, "faint <28 alpha rembg haze must be zeroed"
    assert int(cleaned_post[18, 50, 3]) == 255, "detached yellow floating star must stay opaque"
    assert int(cleaned_post[40, 32, 3]) == 255, "wizard white beard must stay opaque post-rembg"

    # Deep front-to-back TripoSR slab where X depth > Z width: 90/270 deg must still be forbidden for is_triposr_raw=True
    with tempfile.TemporaryDirectory() as td:
        ref_p = Path(td) / "ref.png"
        im = Image.new("RGBA", (64, 64), (235, 235, 235, 255))
        px = np.asarray(im, dtype=np.uint8).copy()
        px[8:56, 20:44, :3] = [35, 85, 165]
        Image.fromarray(px, mode="RGBA").save(ref_p)
        pos = np.array([
            [-0.8, 0.0, -0.2], [0.8, 0.0, -0.2], [0.8, 1.0, -0.2], [-0.8, 1.0, -0.2],
            [-0.8, 0.0,  0.2], [0.8, 0.0,  0.2], [0.8, 1.0,  0.2], [-0.8, 1.0,  0.2],
        ], dtype=np.float32)
        nrm = np.zeros_like(pos)
        cols = np.full((8, 3), 0.7, dtype=np.float32)
        _p2, _n2, deg = hf._auto_align_yup_front_yaw(pos, nrm, cols, ref_image=ref_p, is_triposr_raw=True)
        assert deg in (0, 180), f"TripoSR must never spin 90/270 sideways, got {deg}"

    # Cast table shadow in lower left (y >= 0.60*h) extending to border must be stripped
    # without eating the enclosed white wizard beard.
    shadow_rgba = rgba.copy()
    shadow_rgba[46:54, 0:21, :3] = [212, 212, 210]  # neutral darker table shadow touching x=0
    shadow_post = shadow_rgba.copy()
    shadow_post[:, :, 3] = 0
    shadow_post[8:58, 0:46, 3] = 255
    cleaned_shadow = tf._strip_connected_border_backdrop(shadow_post, orig_rgb=shadow_rgba[:, :, :3])
    assert int(cleaned_shadow[50, 8, 3]) == 0, "lower-frame neutral table cast shadow must be stripped"
    assert int(cleaned_shadow[40, 32, 3]) == 255, "white wizard beard must remain opaque after shadow pass"


def test_backdrop_cleanup_keeps_pale_subjects() -> None:
    """A pale subject the matting model marked solid survives on a pale studio backdrop."""
    try:
        import numpy as np
        from PIL import Image, ImageFilter
    except ImportError:
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "runners"))
    import triposr_fast as tf

    for tone, blur, bottom in ((240, 1, 90), (232, 2, 90), (205, 3, 90), (205, 0, 100)):
        rgb = np.full((100, 100, 3), 245, dtype=np.uint8)
        alpha = np.zeros((100, 100), dtype=np.uint8)
        rgb[15:45, 35:65] = (30, 60, 150)
        rgb[45:bottom, 30:70] = tone
        alpha[15:45, 35:65] = alpha[45:bottom, 30:70] = 255
        if blur:
            rgb = np.asarray(Image.fromarray(rgb).filter(ImageFilter.GaussianBlur(blur)))
        out = tf._strip_connected_border_backdrop(np.dstack([rgb, alpha]), orig_rgb=rgb)
        kept = float((out[50:bottom - 5, 35:65, 3] > 0).mean())
        assert kept > 0.99, f"tone={tone} blur={blur} bottom={bottom}: only {kept:.0%} of the body was kept"


def test_torchmcubes_shim_zyx_order_fix() -> None:
    """Verify setup_triposr.sh and triposr_fast._ensure_torchmcubes_zyx_order fix (x,y,z)->(z,y,x) shims."""
    setup_txt = (Path(__file__).resolve().parents[1] / "verify" / "improve" / "setup_triposr.sh").read_text(encoding="utf-8")
    assert "verts[:, [2, 1, 0]]" in setup_txt, "setup_triposr.sh torchmcubes shim must return (z, y, x) order"
    assert "float(m[0]) < float(m[2])" in setup_txt, "setup_triposr.sh must self-heal cached (x, y, z) shims"

    try:
        import torch
    except Exception:
        return
    import importlib.util
    import types

    runner_p = Path(__file__).resolve().parents[1] / "scripts" / "runners" / "triposr_fast.py"
    spec = importlib.util.spec_from_file_location("triposr_fast_mc_test", str(runner_p))
    assert spec is not None and spec.loader is not None
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)

    fake_mc = types.ModuleType("torchmcubes")
    def _xyz_mc(volume, thresh=0.0):
        idx = torch.nonzero(volume > thresh).float()
        return idx, torch.zeros((0, 3), dtype=torch.int64)
    fake_mc.marching_cubes = _xyz_mc
    orig_mod = sys.modules.get("torchmcubes")
    sys.modules["torchmcubes"] = fake_mc
    try:
        wrapped = tf._ensure_torchmcubes_zyx_order()
        assert wrapped is True, "expected wrapper when torchmcubes returns (x, y, z)"
        vol = torch.zeros((8, 8, 8), dtype=torch.float32)
        vol[5:8, 2:5, 0:3] = 1.0
        verts, _ = fake_mc.marching_cubes(vol, 0.5)
        vm = verts.mean(dim=0)
        assert float(vm[0]) < float(vm[2]), f"expected z<x after wrapper, got {vm.tolist()}"
        wrapped_again = tf._ensure_torchmcubes_zyx_order()
        assert wrapped_again is False, "wrapper must be idempotent once (z, y, x) order is restored"
    finally:
        if orig_mod is not None:
            sys.modules["torchmcubes"] = orig_mod
        else:
            sys.modules.pop("torchmcubes", None)


if __name__ == "__main__":
    tests = [
        test_stage2_prompt_is_archetype_aware_without_fixed_asset_quotas,
        test_failed_checkpoint_diagnostics_are_view_matched_and_bounded,
        test_diagnostics_never_run_for_empty_or_image_less_input,
        test_failed_review_passes_visual_diagnosis_into_repair_error,
        test_turnaround_renderer_cannot_reuse_stale_candidate_images,
        test_synthesize_manifest_direct_mesh_has_no_bonedry_script,
        test_verify_scaffold_dir_surfaces_verdict_problems,
        test_final_gate_failure_cleans_unshippable_files_and_skips_promotion,
        test_pick_single_judge_image_prefers_single_angle_over_contact_sheet,
        test_choose_judge_uses_zero_retry_probes_and_remote_cooldown_cutover,
        test_ask_image_uses_512px_fast_dim_only_for_short_local_checks,
        test_compare_final_against_spec_fails_over_when_carried_judge_becomes_inconclusive,
        test_build_mesh_cover_prompt_includes_soft_tri_budget_and_reasoner_order,
        test_compose_hybrid_glb_clamps_wide_front_sculpt_to_head_anchor,
        test_capsule_double_rotation_and_arm_above_shoulder_repair,
        test_stage1_truncation_and_design_spec_fallback_keeps_pbr_out_of_stage2,
        test_torso_tilt_repair_and_quadruped_drake_head_exemption,
        test_stage2_structural_fallback_proceeds_to_stage3_when_critic_clean,
        test_ref_image_vlm_screen_rejects_off_topic_candidates,
        test_dry_run_filter_and_permanent_404_skip,
        test_parallel_assembly_line_isolates_station_retry_and_welds,
        test_ant_model_mistakes_fixed_across_stations_and_stage4_locked,
        test_all_archetypes_assembly_line_and_ant_repairs,
        test_model_selection_prefers_stronger_models_over_small_ants,
        test_stage5_below_threshold_repairs_only_missed_station,
        test_run290_primitive_collapse_preset_checkpoint_and_xs_ranking,
        test_run303_cm_scale_explosion_and_cpu_thinking_timeout_fixes,
        test_coordinate_architect_audit_and_flagship_ranking,
        test_baby_mud_8k_anti_cube_and_seated_assembly,
        test_direct_mesh_export_and_glb_validate_zero_bonedry,
        test_reasoning_skeleton_and_vision_critic_improve,
        test_supercar_8k_smoothness_clearcoat_and_clearance,
        test_botanical_tree_branches_leaves_no_boxes_no_cylinders,
        test_google_images_query_stage1_vlm_read_and_single_view_canary,
        test_small_models_strip_thinking_and_emit_strict_json,
        test_supercar_micro_zone_stations_reject_10m_explosions_and_fix_wheels_8k,
        test_universal_micro_zone_landmark_routing_across_archetypes,
        test_supercar_rx_ry_swap_and_undertray_grounding_guards,
        test_reference_fidelity_sheet_scoring_and_explicit_url_enforcement,
        test_neural_full_glb_preserved_and_five_stage_fast_path,
        test_prepare_neural_full_glb_grounds_and_bakes_pbr_texture,
        test_reference_sheet_renders_three_panel_strip_with_slate_matte,
        test_triposr_orientation_split_hemisphere_uv_and_outward_winding,
        test_assembly_line_swaps_inverted_supercar_rx_ry,
        test_triposr_fast_runner_cli_and_chunk_size,
        test_triposr_native_pos_x_front_preserved_and_smart_uv_overridden,
        test_neural_full_high_budget_and_retry_forwarding,
        test_render_fx_pipeline_presets_and_manifest_schema,
        test_prepare_neural_full_glb_bakes_orm_and_occlusion_maps,
        test_bust_head_judge_questions_and_spec_dedup,
        test_neural_polish_variants_and_preserved_mesh_scoring,
        test_reference_image_strict_scope_no_hardcoding,
        test_wizard_triposr_backdrop_cleanup_and_no_sideways_yaw,
        test_backdrop_cleanup_keeps_pale_subjects,
        test_torchmcubes_shim_zyx_order_fix,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"OK {len(tests)} scaffold intelligence tests")
