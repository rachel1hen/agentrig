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
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"OK {len(tests)} scaffold intelligence tests")
