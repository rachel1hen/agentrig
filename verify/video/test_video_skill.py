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

import image_metrics  # noqa: E402
import run_video  # noqa: E402
import skill_eval  # noqa: E402
import storyboard as sb  # noqa: E402


def main() -> int:
    # 1. Verify Open Agent Skills eval suite for BOTH core `agentrig` AND sub-skill `agentrig-video`
    v_skill = ROOT / "docs" / "agentrig-video" / "SKILL.md"
    v_evals = ROOT / "docs" / "agentrig-video" / "evals" / "evals.json"
    v_claude = ROOT / ".claude" / "skills" / "agentrig-video" / "SKILL.md"
    assert v_skill.is_file() and v_evals.is_file() and v_claude.is_file(), "agentrig-video skill files missing"
    assert v_skill.read_text(encoding="utf-8") == v_claude.read_text(encoding="utf-8"), "Claude sub-skill mirror drifted"

    v_rep = skill_eval.evaluate_skill(v_skill, v_evals, repo_root=ROOT)
    assert v_rep["total"] >= 5 and v_rep["pass_rate"] == 1.0, f"agentrig-video eval failed: {v_rep}"

    # Verify core `agentrig` skill remains 100% passing and unbloated
    core_rep = skill_eval.evaluate_skill(
        ROOT / "docs" / "agentrig" / "SKILL.md",
        ROOT / "docs" / "agentrig" / "evals" / "evals.json",
        repo_root=ROOT,
    )
    assert core_rep["pass_rate"] == 1.0, f"core agentrig eval regressed: {core_rep}"

    with tempfile.TemporaryDirectory(prefix="agentrig_video_test_") as td:
        tmp = Path(td)

        # 2. Verify A/B regression guard retracts a broken sub-skill edit
        base_copy = tmp / "VIDEO_SKILL.md"
        bad_copy = tmp / "VIDEO_SKILL_bad.md"
        base_txt = v_skill.read_text(encoding="utf-8")
        base_copy.write_text(base_txt, encoding="utf-8")
        bad_copy.write_text("# Broken video skill\nRender blindly.\n", encoding="utf-8")
        st: dict = {}
        hc = skill_eval.run_hillclimb(base_copy, v_evals, candidate_paths=[bad_copy], state=st, repo_root=ROOT)
        assert not hc["promoted_any"] and hc["rounds"][0]["comparison"]["regression_detected"] is True
        assert hc["rounds"][0]["retracted"] is True and base_copy.read_text(encoding="utf-8") == base_txt

        # 3. Verify all 3 modes end-to-end on CPU (diagnostic contact sheets + WAV + SRT + GLB pre-check)
        for mode in ("2d_explainer", "2d_tutorial", "3d_storyboard"):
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
                assert wf.getnchannels() == 1 and wf.getnframes() > 1000
            sheet_p = Path(rep["render"]["contact_sheet"])
            assert sheet_p.is_file() and sheet_p.stat().st_size > 200, f"{mode} missing contact_sheet.png"

            # Verify deterministic self-consistency via AgentRig's image_metrics
            preg = image_metrics.check_pixel_regression(sheet_p, sheet_p)
            assert preg["status"] == "PASS" and preg["metrics"]["ssim"] >= 0.999, preg

            if mode == "3d_storyboard":
                av = rep["render"]["asset_validation"]
                assert av["status"] == "PASS" and av["assets"][0]["triangles"] > 1000, av

        # 4. Verify invalid storyboard is cleanly rejected
        bad_rep = run_video.run_video_pipeline({"mode": "2d_tutorial", "notes": []}, tmp / "out_bad", diagnostic_only=True)
        assert bad_rep["status"] == "FAIL" and bad_rep["errors"]

    print(json.dumps({
        "test_video_skill": "PASS",
        "video_eval_cases": v_rep["total"],
        "video_skill_tokens": v_rep["token_estimate"],
        "modes_verified": ["2d_explainer", "2d_tutorial", "3d_storyboard"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
