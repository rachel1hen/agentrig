#!/usr/bin/env python3
"""Focused regression tests for generic Stage-2 scaffold intelligence improvements.

No API key, Blender, or agentrig-kit binary is required.
Run: python verify/test_scaffold_intelligence.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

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


if __name__ == "__main__":
    tests = [
        test_stage2_prompt_is_archetype_aware_without_fixed_asset_quotas,
        test_failed_checkpoint_diagnostics_are_view_matched_and_bounded,
        test_diagnostics_never_run_for_empty_or_image_less_input,
        test_failed_review_passes_visual_diagnosis_into_repair_error,
        test_turnaround_renderer_cannot_reuse_stale_candidate_images,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"OK {len(tests)} scaffold intelligence tests")
