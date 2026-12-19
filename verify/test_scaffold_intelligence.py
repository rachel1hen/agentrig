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


def test_synthesize_pack_bd_uses_higher_res_and_optional_skin_collapse_override() -> None:
    bd_biped, clips_b, sm_b = bs.synthesize_pack_bd("witch", "biped")
    assert 'bind_skin(mesh="asset_body", res=48, mode="cor")' in bd_biped
    assert "  | lint(swept_collision=false)\n" in bd_biped
    assert "skin_collapse=false" not in bd_biped
    assert clips_b == ["idle", "walk", "run"] and sm_b == "BipedSM"

    bd_quad, clips_q, sm_q = bs.synthesize_pack_bd("wolf", "quadruped")
    assert 'bind_skin(mesh="asset_body", res=48, mode="cor")' in bd_quad
    assert clips_q == ["idle", "trot", "gallop"] and sm_q == "QuadrupedSM"

    bd_relaxed, _, _ = bs.synthesize_pack_bd("witch", "biped", disable_skin_collapse=True)
    assert "  | lint(swept_collision=false, skin_collapse=false)\n" in bd_relaxed


def test_verify_scaffold_dir_surfaces_verdict_problems_and_recovers_skin_collapse_only() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bp = {
            "asset": {"name": "Witch", "archetype": "biped"},
            "parts": [{"name": "torso", "kind": "box", "size": [0.3, 0.3, 0.5], "at": [0, 0, 0.9]}],
            "materials": {"cloth": {"base_color": [0.2, 0.1, 0.3]}},
        }
        orig_kit = bs.find_kit_binary
        orig_bd = bs.find_bonedry_binary
        orig_run = bs.subprocess.run
        try:
            bs.find_kit_binary = lambda *_a, **_kw: None
            bs.find_bonedry_binary = lambda *_a, **_kw: tmp / "bonedry"

            # Case A: SKIN_COLLAPSE recovered at res=64 without disabling lint.
            r1 = tmp / "case_a"
            bs.write_scaffold_files(r1, name="Witch", slug="witch", archetype="biped", blueprint=bp)
            calls_a = {"n": 0}

            def _run_a(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                calls_a["n"] += 1
                rep = Path(cmd[cmd.index("--report") + 1])
                if calls_a["n"] == 1:
                    rep.write_text(json.dumps({
                        "status": "FAIL",
                        "export": False,
                        "problems": ["bonedry eval failed: [WARN SKIN_COLLAPSE] broom_bristles has 3.6% collapsed triangles"],
                    }), encoding="utf-8")
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout='{\n  "mesh_source": "witch_mesh.glb",\n  "export": false,\n  "status": "FAIL"\n}\n', stderr="",
                    )
                rep.write_text(json.dumps({"status": "PASS", "export": True}), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout='{"status":"PASS"}\n', stderr="")

            bs.subprocess.run = _run_a
            ok_a, msg_a, det_a = bs.verify_scaffold_dir(r1, verify_gate=True, allow_major_warnings=True)
            assert ok_a and msg_a == "ok", (ok_a, msg_a, det_a)
            assert det_a.get("bind_skin_res_bumped") == 64
            assert "lint_skin_collapse_relaxed" not in det_a
            bd_a = (r1 / "witch_pack.bd").read_text(encoding="utf-8")
            assert 'res=64, mode="cor"' in bd_a and "skin_collapse=false" not in bd_a

            # Case B: SKIN_COLLAPSE persists at res=64 -> falls back to skin_collapse=false.
            r2 = tmp / "case_b"
            bs.write_scaffold_files(r2, name="Witch", slug="witch", archetype="biped", blueprint=bp)
            calls_b = {"n": 0}

            def _run_b(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                calls_b["n"] += 1
                rep = Path(cmd[cmd.index("--report") + 1])
                if calls_b["n"] <= 2:
                    rep.write_text(json.dumps({
                        "status": "FAIL",
                        "problems": ["[WARN SKIN_COLLAPSE] persistent thin bristles collapse"],
                    }), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
                rep.write_text(json.dumps({"status": "PASS"}), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

            bs.subprocess.run = _run_b
            ok_b, _, det_b = bs.verify_scaffold_dir(r2, verify_gate=True, allow_major_warnings=True)
            assert ok_b and det_b.get("bind_skin_res_bumped") == 64
            assert det_b.get("lint_skin_collapse_relaxed") is True
            assert "skin_collapse=false" in (r2 / "witch_pack.bd").read_text(encoding="utf-8")

            # Case C: Non-SKIN_COLLAPSE errors fail loudly with verdict.json problems text intact.
            r3 = tmp / "case_c"
            bs.write_scaffold_files(r3, name="Witch", slug="witch", archetype="biped", blueprint=bp)

            def _run_c(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
                rep = Path(cmd[cmd.index("--report") + 1])
                rep.write_text(json.dumps({
                    "status": "FAIL",
                    "problems": ["GLB validation failed: missing skin weights on witch.unity.glb"],
                }), encoding="utf-8")
                return subprocess.CompletedProcess(
                    cmd, 1, stdout='{\n  "mesh_source": "witch_mesh.glb",\n  "export": false,\n  "status": "FAIL"\n}\n', stderr="",
                )

            bs.subprocess.run = _run_c
            ok_c, msg_c, _ = bs.verify_scaffold_dir(r3, verify_gate=True, allow_major_warnings=True)
            assert not ok_c
            assert "GLB validation failed: missing skin weights on witch.unity.glb" in msg_c, msg_c
            assert "skin_collapse=false" not in (r3 / "witch_pack.bd").read_text(encoding="utf-8")
        finally:
            bs.find_kit_binary = orig_kit
            bs.find_bonedry_binary = orig_bd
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
    assert tpref[0] == "nvidia/nemotron-3-ultra-550b-a55b"
    assert dpref[0] == "nvidia/nemotron-3-ultra-550b-a55b"
    for big in ("stepfun-ai/step-5-preview", "mistralai/mistral-large-4-1t-a52b", "z-ai/glm-5.3-flash", "minimaxai/minimax-m3.1-flash"):
        assert tpref.index(big) < tpref.index("nvidia/nemotron-3.5-lightning-30b-a3b"), tpref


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

if __name__ == "__main__":
    tests = [
        test_stage2_prompt_is_archetype_aware_without_fixed_asset_quotas,
        test_failed_checkpoint_diagnostics_are_view_matched_and_bounded,
        test_diagnostics_never_run_for_empty_or_image_less_input,
        test_failed_review_passes_visual_diagnosis_into_repair_error,
        test_turnaround_renderer_cannot_reuse_stale_candidate_images,
        test_synthesize_pack_bd_uses_higher_res_and_optional_skin_collapse_override,
        test_verify_scaffold_dir_surfaces_verdict_problems_and_recovers_skin_collapse_only,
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
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"OK {len(tests)} scaffold intelligence tests")
