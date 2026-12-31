#!/usr/bin/env python3
"""Hermetic CPU test suite for the `agentrig-video` sub-skill (zero GPU / zero API keys)."""
from __future__ import annotations

import json
import sys
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
for _p in (str(HERE), str(VERIFY_DIR), str(VERIFY_DIR / "improve")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_synth  # noqa: E402
import engines  # noqa: E402
import image_metrics  # noqa: E402
import run_video  # noqa: E402
import skill_eval  # noqa: E402
import custom_film  # noqa: E402
import deliver_check  # noqa: E402
import storyboard as sb  # noqa: E402
import video_skill_state as vss  # noqa: E402


def _write_minimal_glb(dest: Path, *, anim_name: str = "run") -> Path:
    """Emit a tiny but valid GLB (stdlib only) so cast tests never depend on
    bot-churned `docs/assets/models/*` showcase filenames being present or
    un-pruned. One grounded box (8 verts / 12 tris, y >= 0) + one rotation
    clip, enough to pass `scene_precheck.programmatic_precheck`."""
    import struct

    positions = [
        [-0.5, 0.0, -0.5], [0.5, 0.0, -0.5], [0.5, 0.0, 0.5], [-0.5, 0.0, 0.5],
        [-0.5, 1.7, -0.5], [0.5, 1.7, -0.5], [0.5, 1.7, 0.5], [-0.5, 1.7, 0.5],
    ]
    # Build the 36 indices of the box by hand (two orientation-safe faces per side).
    indices = [
        0, 1, 2, 0, 2, 3,  # bottom (-Y)
        4, 6, 5, 4, 7, 6,  # top (+Y)
        0, 5, 1, 0, 4, 5,  # back (-Z)
        1, 6, 2, 1, 5, 6,  # right (+X)
        2, 7, 3, 2, 6, 7,  # front (+Z)
        3, 4, 0, 3, 7, 4,  # left (-X)
    ]

    def pack_f32(rows: list) -> bytes:
        out = bytearray()
        for row in rows:
            for v in row:
                out += struct.pack("<f", float(v))
        return bytes(out)

    pos_bin = pack_f32(positions)
    idx_u16 = struct.pack("<%dH" % len(indices), *indices)
    times_bin = struct.pack("<2f", 0.0, 0.5)
    quats = [[0.0, 0.0, 0.259, 0.966], [0.0, 0.0, 0.0, 1.0]]  # unit XYZW pair
    quat_bin = pack_f32(quats)

    buf = bytearray()
    views = []
    for blob, target in ((pos_bin, 34962), (idx_u16, 34963), (times_bin, None), (quat_bin, 34962)):
        pad = (-len(blob)) % 4
        offset = len(buf)
        buf += blob + b"\x00" * pad
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob),
                      **({"target": target} if target else {})})
    bin_bytes = bytes(buf)

    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3",
         "min": [-0.5, 0.0, -0.5], "max": [0.5, 1.7, 0.5]},
        {"bufferView": 1, "componentType": 5123, "count": len(indices), "type": "SCALAR",
         "min": [0], "max": [7]},
        {"bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR",
         "min": [0.0], "max": [0.5]},
        {"bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC4",
         "min": [0.0, 0.0, 0.0, 0.966], "max": [0.0, 0.0, 0.259, 1.0]},
    ]
    gltf = {
        "asset": {"version": "2.0", "generator": "agentrig-video-test-fixture"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": Path(dest).stem, "translation": [0.0, 0.0, 0.0], "mesh": 0},
        ],
        "meshes": [{"name": "fx_box", "primitives": [{
            "attributes": {"POSITION": 0}, "indices": 1, "mode": 4,
        }]}],
        "animations": [{"name": anim_name,
                        "samplers": [{"input": 2, "output": 3, "interpolation": "LINEAR"}],
                        "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(bin_bytes)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js_pad = b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + len(js_pad) + 8 + len(bin_bytes)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js) + len(js_pad), 0x4E4F534A))
        fh.write(js)
        fh.write(js_pad)
        fh.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
        fh.write(bin_bytes)
    return dest


def _check_custom_film_sandbox(custom_film, tmp: Path) -> None:
    """A custom script never executes in this process, and is refused when no sandbox works."""
    import os
    import sandbox_exec
    good = ("def render_frame(t, duration, width, height, meta):\n"
            "    return bytes((x * 7 + y * 3) % 256 for y in range(height) for x in range(width * 3))\n")
    spec = {"duration_s": 1.0, "fps": 12, "aspect": "16:9"}

    def render(code: str, name: str) -> dict:
        return custom_film.render_custom_film(spec, tmp / name, custom_code=code, scale=0.1)

    real_backend, real_load = sandbox_exec.backend, custom_film._load_sandboxed_module
    saved_env = os.environ.pop(sandbox_exec.ALLOW_UNSANDBOXED_ENV, None)
    loaded: list[str] = []
    try:
        custom_film._load_sandboxed_module = lambda src: (loaded.append(src), real_load(src))[1]
        sandbox_exec.backend = lambda: None
        rep = render(good, "film_refused")
        assert rep["status"] == "PASS" and rep["used_fallback"], rep
        assert "SandboxUnavailable" in rep["fallback_reason"], rep["fallback_reason"]
        sandbox_exec.backend = real_backend
        if real_backend() is None:
            print("SKIP custom film under the OS sandbox: none works on this machine")
        else:
            rep = render(good, "film_ok")
            assert rep["status"] == "PASS" and not rep["used_fallback"], rep
            rep = render(good.replace("    return", "    raise ValueError('boom')\n    return"), "film_boom")
            assert rep["status"] == "PASS" and rep["used_fallback"] and "boom" in rep["fallback_reason"], rep
            late = good.replace("    return", "    if t > 0.6: raise ValueError('late')\n    return")
            rep = render(late, "film_late")
            assert rep["status"] == "PASS" and rep["used_fallback"] and "late" in rep["fallback_reason"], rep
        assert good not in loaded, "custom film code was executed in the parent process"
    finally:
        custom_film._load_sandboxed_module, sandbox_exec.backend = real_load, real_backend
        if saved_env is not None:
            os.environ[sandbox_exec.ALLOW_UNSANDBOXED_ENV] = saved_env


def main() -> int:
    # 1. Verify Open Agent Skills eval suite for BOTH core `agentrig` AND sub-skill `agentrig-video`
    v_skill = ROOT / "docs" / "agentrig-video" / "SKILL.md"
    v_evals = ROOT / "docs" / "agentrig-video" / "evals" / "evals.json"
    v_claude = ROOT / ".claude" / "skills" / "agentrig-video" / "SKILL.md"
    assert v_skill.is_file() and v_evals.is_file() and v_claude.is_file(), "agentrig-video skill files missing"
    assert v_skill.read_text(encoding="utf-8") == v_claude.read_text(encoding="utf-8"), "Claude sub-skill mirror drifted"

    v_rep = skill_eval.evaluate_skill(v_skill, v_evals, repo_root=ROOT)
    hyg_ok, hyg_errs = vss.check_video_skill_hygiene(ROOT)
    assert hyg_ok and not hyg_errs, f"agentrig-video hygiene failed: {hyg_errs}"
    assert v_rep["total"] >= 8 and v_rep["pass_rate"] == 1.0, f"agentrig-video eval failed: {v_rep}"

    core_rep = skill_eval.evaluate_skill(
        ROOT / "docs" / "agentrig" / "SKILL.md",
        ROOT / "docs" / "agentrig" / "evals" / "evals.json",
        repo_root=ROOT,
    )
    assert core_rep["pass_rate"] == 1.0, f"core agentrig eval regressed: {core_rep}"

    # 2. Verify backend probes return clean structured dicts on CPU
    aud_info = audio_synth.detect_audio_backends()
    eng_info = engines.detect_video_engines()
    assert "kokoro" in aud_info and "edge_tts" in aud_info and "rhubarb" in aud_info, aud_info
    assert "remotion_ready" in eng_info and "manim" in eng_info and "rive_web_ready" in eng_info, eng_info

    with tempfile.TemporaryDirectory(prefix="agentrig_video_test_") as td:
        tmp = Path(td)

        # 3. Verify A/B regression guard retracts a broken sub-skill edit
        base_copy = tmp / "VIDEO_SKILL.md"
        bad_copy = tmp / "VIDEO_SKILL_bad.md"
        base_txt = v_skill.read_text(encoding="utf-8")
        base_copy.write_text(base_txt, encoding="utf-8")
        bad_copy.write_text("# Broken video skill\nRender blindly with RUNWAY_API_KEY.\n", encoding="utf-8")
        st: dict = {}
        hc = skill_eval.run_hillclimb(base_copy, v_evals, candidate_paths=[bad_copy], state=st, repo_root=ROOT)
        assert not hc["promoted_any"] and hc["rounds"][0]["comparison"]["regression_detected"] is True
        assert hc["rounds"][0]["retracted"] is True and base_copy.read_text(encoding="utf-8") == base_txt

        # 4. Verify ALL 7 modes end-to-end on CPU (WAV + Rhubarb/PCM lipsync + SRT + contact_sheet + engine scaffolds)
        all_modes = ("2d_explainer", "2d_tutorial", "2d_scene", "3d_storyboard", "remotion", "manim", "rive", "custom_code")
        for mode in all_modes:
            spec = sb.demo_storyboard(mode)
            ok, errs, _ = sb.validate_storyboard(spec)
            assert ok and not errs, f"{mode} validation failed: {errs}"

            out_dir = tmp / f"out_{mode}"
            rep = run_video.run_video_pipeline(spec, out_dir, diagnostic_only=True, repo_root=ROOT)
            assert rep["status"] == "PASS", f"{mode} pipeline failed: {rep}"
            assert Path(rep["srt_path"]).is_file(), f"{mode} missing captions.srt"

            wav_p = Path(rep["audio"]["wav_path"])
            assert wav_p.is_file() and rep["audio"]["peak"] > 0.05, f"{mode} silent/missing WAV: {rep['audio']}"
            with wave.open(str(wav_p), "rb") as wf:
                assert wf.getnchannels() in (1, 2) and wf.getnframes() > 1000

            lip_p = Path(rep["lipsync"]["json_path"])
            assert lip_p.is_file() and rep["lipsync"]["cue_count"] >= 1, f"{mode} missing lipsync.json"
            lip_data = json.loads(lip_p.read_text(encoding="utf-8"))
            assert "arkit" in lip_data["mouthCues"][0] and "jawOpen" in lip_data["mouthCues"][0]["arkit"]

            sheet_p = Path(rep["render"]["contact_sheet"])
            assert sheet_p.is_file() and sheet_p.stat().st_size > 200, f"{mode} missing contact_sheet.png"
            preg = image_metrics.check_pixel_regression(sheet_p, sheet_p)
            assert preg["status"] == "PASS" and preg["metrics"]["ssim"] >= 0.999, preg

            if mode == "3d_storyboard":
                av = rep["render"]["asset_validation"]
                assert av["status"] == "PASS" and av["assets"][0]["triangles"] > 1000, av
                b_py = Path(rep["render"]["blender_script"])
                b_txt = b_py.read_text(encoding="utf-8")
                assert b_py.is_file() and "dof.use_dof = True" in b_txt and "blender_cost_gate" in b_txt and "SCALE =" in b_txt
                plan_data = json.loads(Path(rep["render"]["shot_plan"]).read_text(encoding="utf-8"))
                assert "camera_end" in plan_data["shots"][0] and "dof_focus_end_m" in plan_data["shots"][0]
            elif mode == "remotion":
                rem_dir = Path(rep["engine_bridge"]["project_dir"])
                assert (rem_dir / "package.json").is_file() and (rem_dir / "src" / "Composition.tsx").is_file()
                assert "remotion-dev/skills" in (rem_dir / "package.json").read_text(encoding="utf-8")
            elif mode == "manim":
                m_py = Path(rep["engine_bridge"]["scene_py"])
                assert m_py.is_file() and "class AgentRigManimScene(Scene):" in m_py.read_text(encoding="utf-8")
            elif mode == "rive":
                r_html = Path(rep["engine_bridge"]["stage_html"])
                assert r_html.is_file() and "__RIVE_STAGE__" in r_html.read_text(encoding="utf-8")
            elif mode == "custom_code":
                sc_py = Path(rep["render"]["script_path"])
                assert sc_py.is_file() and "def render_frame(" in sc_py.read_text(encoding="utf-8")
                assert Path(rep["render"]["proof_frame"]).is_file()

        # 5. Verify invalid storyboard is cleanly rejected
        bad_rep = run_video.run_video_pipeline({"mode": "2d_tutorial", "notes": []}, tmp / "out_bad", diagnostic_only=True)
        assert bad_rep["status"] == "FAIL" and bad_rep["errors"]

        # 6. Verify Prompt-to-Movie CI director (`plan_movie.py`) + `.github/workflows/agentrig-movie.yml`
        import plan_movie
        movie_wf = ROOT / ".github" / "workflows" / "agentrig-movie.yml"
        assert movie_wf.is_file(), "missing .github/workflows/agentrig-movie.yml"
        wf_raw = movie_wf.read_text(encoding="utf-8")
        for tok in ("workflow_dispatch", "plan_movie.py", "llamacpp-vlm-v1-Qwen/Qwen3-VL-4B-Instruct-GGUF", "pickscore-v1-hf-v1", "output.mp4", "custom_code", "workprint", "video_skill_state.py"):
            assert tok in wf_raw, f"agentrig-movie.yml missing {tok}"
        dragon_fx = _write_minimal_glb(tmp / "cast_fx" / "dragon_fx.glb", anim_name="run")
        kind_d, glb_d = plan_movie.resolve_cast_glb(str(dragon_fx), "A crimson fire dragon soars above sunset peaks", repo_root=ROOT)
        assert kind_d == "dragon" and glb_d.endswith(".glb") and Path(glb_d).is_file(), (kind_d, glb_d)
        if "dragon" in plan_movie.discover_available_casts(repo_root=ROOT):
            kind_a, _glb_a = plan_movie.resolve_cast_glb("auto", "A crimson fire dragon soars above sunset peaks", repo_root=ROOT)
            assert kind_a == "dragon", (kind_a, _glb_a)
        assert plan_movie.infer_hdri("auto", "A neon cyber knight at twilight") == "neon_tech_studio"
        movie_out = tmp / "out_plan_movie"
        rc_movie = plan_movie.main([
            "--prompt", "A golden sovereign knight patrols a warm sunset courtyard and welcomes AgentRig.",
            "--mode", "3d_storyboard",
            "--cast", "auto",
            "--aspect", "16:9",
            "--duration", "6",
            "--fps", "24",
            "--scale", "0.5",
            "--provider-mode", "deterministic",
            "--diagnostic-only",
            "--outdir", str(movie_out),
            "--summary-md", str(movie_out / "JOB_SUMMARY.md"),
        ])
        assert rc_movie == 0, f"plan_movie failed with rc={rc_movie}"
        assert (movie_out / "storyboard.json").is_file() and (movie_out / "movie_report.json").is_file()
        assert (movie_out / "contact_sheet.png").is_file() and (movie_out / "JOB_SUMMARY.md").is_file()
        mrep = json.loads((movie_out / "movie_report.json").read_text(encoding="utf-8"))
        assert mrep["storyboard"].get("causal_arc"), "missing Step 1 causal_arc"

        # 7. Verify custom_code AST sandbox rejects unsafe code + falls back cleanly
        bad_ast_ok, bad_ast_errs = custom_film.validate_film_code_ast("import os\ndef render_frame(t,d,w,h,m): return os.system('id')")
        assert not bad_ast_ok and bad_ast_errs, "AST sandbox must block import os"
        _check_custom_film_sandbox(custom_film, tmp)
        custom_movie_out = tmp / "out_custom_movie"
        rc_custom = plan_movie.main([
            "--prompt", "A luminous pendulum strikes a crystal core so rings cascade into light.",
            "--mode", "custom_code",
            "--aspect", "16:9",
            "--duration", "4",
            "--fps", "24",
            "--scale", "0.25",
            "--provider-mode", "deterministic",
            "--diagnostic-only",
            "--outdir", str(custom_movie_out),
            "--summary-md", str(custom_movie_out / "SUMMARY.md"),
        ])
        assert rc_custom == 0 and (custom_movie_out / "film_renderer.py").is_file() and (custom_movie_out / "proof_frame.png").is_file()

        # 8. Verify Step 5 deliver_check EBU R128 parser + honest unheard audio report
        sample_ebur = "Summary:\n  Integrated loudness:\n    I:         -16.4 LUFS\n  Loudness range:\n    LRA:         4.2 LU\n  True peak:\n    Peak:       -1.2 dBFS\n"
        parsed_ebur = deliver_check.parse_ebur128_output(sample_ebur)
        assert parsed_ebur["integrated_lufs"] == -16.4 and parsed_ebur["true_peak_dbtp"] == -1.2, parsed_ebur
        assert "unheard" in deliver_check.UNHEARD_AUDIO_STATEMENT.lower()

        # 9. Verify self-evolving video_skill_state distills lessons and preserves <2500 token budget
        vstate = vss.default_video_state()
        synth_report = {
            "status": "PASS",
            "storyboard": {"mode": "3d_storyboard"},
            "delivery_check": {"status": "WARN", "warnings": ["A/V stream duration drift: 0.45s"]},
            "vlm_review": {"status": "OK", "score": 8.4, "defects": ["Opening shot looks slightly dark in shadow"]},
            "look_name_change_edits": ["hdri: studio_softbox -> warm_cafe_hdri"],
        }
        evo = vss.evolve_from_movie_report(vstate, synth_report)
        assert evo["runs_analyzed"] == 1 and len(evo["added_lessons"]) >= 2, evo
        sync_res = vss.sync_video_skill_doc(vstate, repo_root=ROOT, dry_run=True)
        assert sync_res["status"] == "PASS" and sync_res["hygiene_ok"] and sync_res["token_estimate"] <= 2500, sync_res

        # 10. Verify OpenAI-compatible SSE stream=True parser in plan_movie.py
        sse_sample = [
            "data: " + json.dumps({"choices": [{"delta": {"content": '{"title": "'}}]}),
            "data: " + json.dumps({"choices": [{"delta": {"content": 'Knight"}'}}]}),
            "data: [DONE]",
        ]
        assert plan_movie._parse_sse_stream(sse_sample) == '{"title": "Knight"}'

        # 11. Verify parallel rendering wiring across 3D/Blender/2D/custom/delivery/workflow
        assert "workers" in wf_raw and "--workers" in wf_raw, "agentrig-movie.yml missing --workers input"
        assert mrep.get("timings_s") and "total_s" in mrep["timings_s"], mrep.get("timings_s")
        assert (movie_out / "blender_render_3d.py").is_file()
        bscript = (movie_out / "blender_render_3d.py").read_text(encoding="utf-8")
        for btok in ("FRAME_START", "FRAME_END", "BLENDER_THREADS", "BLENDER_WORKERS"):
            assert btok in bscript, f"blender_render_3d.py missing {btok}"
        r3_js = (ROOT / "verify" / "web" / "render_video_3d.mjs").read_text(encoding="utf-8")
        assert "--workers" in r3_js and "Promise.all" in r3_js, "render_video_3d.mjs missing parallel worker pool"
        par_out = tmp / "out_parallel_2d"
        par_rep = run_video.run_video_pipeline(sb.demo_storyboard("2d_explainer"), par_out, diagnostic_only=True, workers=2)
        assert par_rep["status"] == "PASS" and (par_rep.get("render") or {}).get("workers_used") == 2, par_rep

        # 12. Verify parallel multi-actor + procedural environment scene builder & workflow fan-out
        import scene_builder
        for tok in ("plan-scene:", "prep-actors:", "prep-environment:", "prep-audio:", "extra_cast:", "environment:"):
            assert tok in wf_raw, f"agentrig-movie.yml missing parallel scene job/input {tok}"
        # Fixture-driven multi-actor manifest: hermetic against bot-churned
        # `docs/assets/models/*` showcase filenames (the CI failure was the
        # enemy silently dropped when a referenced showcase GLB was missing).
        hero_fx = _write_minimal_glb(tmp / "cast_fx" / "biped_fx.glb", anim_name="run")
        enemy_fx = _write_minimal_glb(tmp / "cast_fx" / "orc_fx.glb", anim_name="attack")
        forest_manifest = scene_builder.plan_scene_manifest(
            "A knight runs through a sunlit forest grassland and slashes attacking monsters",
            duration_s=10.0,
            hero_cast=str(hero_fx),
            extra_cast=str(enemy_fx),
            repo_root=ROOT,
        )
        assert forest_manifest["environment"] == "forest", forest_manifest
        assert len(forest_manifest["actors"]) >= 2, forest_manifest["actors"]
        assert forest_manifest["actors"][0]["kind"] == "biped"
        assert any(a["role"] == "enemy" for a in forest_manifest["actors"])
        assert len(forest_manifest["impacts"]) >= 1
        # Production auto path: showcase-dependent content is asserted only when
        # the corresponding cast family is actually shipped on disk.
        avail_casts = scene_builder.discover_available_casts(ROOT)
        auto_manifest = scene_builder.plan_scene_manifest(
            "A knight runs through a sunlit forest grassland and slashes attacking monsters",
            duration_s=10.0,
            repo_root=ROOT,
        )
        assert auto_manifest["environment"] == "forest", auto_manifest
        # A knight is a biped when that cast is shipped; otherwise any shipped cast may stand in.
        hero_kinds = {"biped"} if "biped" in avail_casts or not avail_casts else set(avail_casts)
        assert auto_manifest["actors"] and auto_manifest["actors"][0]["kind"] in hero_kinds, auto_manifest["actors"]
        if any(k in avail_casts for k in ("orc", "dragon", "dog")):
            assert any(a["role"] == "enemy" for a in auto_manifest["actors"]), auto_manifest["actors"]
        prep_bundle = scene_builder.run_parallel_scene_prep(forest_manifest, tmp / "scene_prep", repo_root=ROOT)
        assert prep_bundle["status"] == "PASS", prep_bundle
        assert (prep_bundle["environment"]["counts"]["trees"] or 0) > 20
        assert Path(prep_bundle["audio"]["audio_wav"]).is_file()

        forest_out = tmp / "out_forest_movie"
        rc_forest = plan_movie.main([
            "--prompt", "A sovereign knight sprints across a forest trail and slashes attacking monsters.",
            "--mode", "3d_storyboard",
            "--environment", "forest",
            "--cast", str(hero_fx),
            "--extra-cast", str(enemy_fx),
            "--duration", "8",
            "--fps", "24",
            "--scale", "0.5",
            "--provider-mode", "deterministic",
            "--diagnostic-only",
            "--outdir", str(forest_out),
        ])
        assert rc_forest == 0
        shot_plan = json.loads((forest_out / "shot_plan.json").read_text(encoding="utf-8"))
        assert shot_plan["environment_spec"]["biome"] == "forest"
        assert len(shot_plan["actors"]) >= 2 and len(shot_plan["impacts"]) >= 1
        stage_js = (ROOT / "verify" / "web" / "video_stage_page.mjs").read_text(encoding="utf-8")
        assert "buildProceduralEnvironment" in stage_js and "impactVfx" in stage_js

    print(json.dumps({
        "test_video_skill": "PASS",
        "video_eval_cases": v_rep["total"],
        "video_skill_tokens": v_rep["token_estimate"],
        "modes_verified": list(all_modes),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
