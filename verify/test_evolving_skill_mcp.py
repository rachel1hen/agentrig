#!/usr/bin/env python3
"""Offline tests for AgentRig's self-evolving 3D skill memory & MCP workflow."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import blender_mcp_bridge as mcp  # noqa: E402
import local_gen3d  # noqa: E402
import skill_3d_memory as s3d  # noqa: E402
import skill_state as ss  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, name: str, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def test_real_glb_3d_prior_extraction() -> None:
    wiz_glb = ROOT / "recipes" / "wizard" / "v1" / "assets" / "neural_full.glb"
    uni_glb = ROOT / "recipes" / "unicorn" / "v1" / "assets" / "neural_full.glb"
    tree_glb = ROOT / "docs" / "assets" / "models" / "oak_tree_v1.glb"

    state: dict = {"learned_3d_priors": {}}
    wiz = s3d.record_glb_3d_prior(
        state, wiz_glb, name="Wizard", archetype="biped", score=91.5,
        foreground_ratio=0.82, mc_resolution=288,
    )
    check(0.95 <= wiz["bounds_m"]["height_z"] <= 1.15, "wizard GLB height extracted accurately", str(wiz["bounds_m"]))
    check(len(wiz["z_slices"]) == 8, "wizard 8 Z-slices extracted", str(len(wiz["z_slices"])))
    check(wiz["morphology_traits"]["has_tapered_peak"] is True, "wizard pointed hat tapered peak detected", str(wiz["morphology_traits"]))
    check(len(wiz["palette"]["hex_swatches"]) >= 2, "wizard albedo PNG swatches sampled", str(wiz["palette"]))

    uni = s3d.record_glb_3d_prior(state, uni_glb, name="Unicorn", archetype="quadruped", score=89.5)
    check(uni["morphology_traits"]["is_elongated_horizontally"] is True, "unicorn horizontal quadruped elongation detected", str(uni["bounds_m"]))
    check(uni["bounds_m"]["torso_bottom_z"] > 0.25, "unicorn leg-clearance torso_bottom_z inferred", str(uni["bounds_m"]))

    oak = s3d.record_glb_3d_prior(state, tree_glb, name="Oak Tree", archetype="tree", score=91.0)
    check(oak["bounds_m"]["height_z"] > 2.0, "oak_tree world transform height extracted", str(oak["bounds_m"]))
    check(oak["palette"]["metallic"] < 0.2, "oak_tree textured PBR not misread as solid metal", str(oak["palette"]))


def test_text_only_query_and_blueprint_synthesis() -> None:
    state: dict = {"learned_3d_priors": s3d.discover_recipe_priors(ROOT)}
    check("wizard" in state["learned_3d_priors"], "discover_recipe_priors finds wizard", str(list(state["learned_3d_priors"].keys())))

    # 1. Frost Wizard (no reference image -> inherits Wizard proportions & adapts palette)
    q_wiz = s3d.query_learned_3d_priors(state, "Frost Wizard", brief="Icy wizard holding arcane staff")
    check(q_wiz["matched"] and q_wiz["primary"]["slug"] == "wizard", "Frost Wizard matches learned wizard prior", str(q_wiz.get("primary", {}).get("slug")))
    check(q_wiz["adapted_palette"]["theme"] == "frost", "Frost Wizard adapts frost PBR theme", str(q_wiz["adapted_palette"]))
    syn_wiz = s3d.synthesize_blueprint_from_skill_priors("Frost Wizard", "Icy wizard holding arcane staff", prior_match=q_wiz)
    bp_w = syn_wiz["blueprint"]
    part_names_w = {pt["name"] for pt in bp_w["parts"]}
    check(bp_w["asset"]["ground_z"] == 0.0, "synthesized Frost Wizard rests at ground_z=0.0")
    check(len(bp_w["materials"]) >= 3, "synthesized Frost Wizard has >= 3 contrasting materials")
    check("crowned_brim" in part_names_w and "arcane_staff" in part_names_w, "synthesized Frost Wizard includes hat + staff", str(part_names_w))
    for pt in bp_w["parts"][1:]:
        check(pt.get("attach_to") in part_names_w, f"part {pt['name']} has valid attach_to parent")
        check(pt.get("primitive") not in ("box", "beveled_box"), f"organic part {pt['name']} avoids box primitive")

    # 2. Shadow Unicorn (no reference image -> inherits Unicorn quadruped prior)
    q_uni = s3d.query_learned_3d_priors(state, "Shadow Unicorn", brief="Dark crystal quadruped unicorn")
    check(q_uni["matched"] and q_uni["primary"]["slug"] == "unicorn", "Shadow Unicorn matches unicorn prior", str(q_uni.get("primary", {}).get("slug")))
    syn_uni = s3d.synthesize_blueprint_from_skill_priors("Shadow Unicorn", "Dark crystal unicorn", prior_match=q_uni)
    bp_u = syn_uni["blueprint"]
    leg_rots = [pt["rot"] for pt in bp_u["parts"] if "leg" in pt["name"]]
    check(len(leg_rots) >= 2 and all(r == [0.0, 0.0, 0.0] for r in leg_rots), "quadruped legs locked upright [0,0,0]", str(leg_rots))
    check(any(pt["name"] == "spiral_horn" for pt in bp_u["parts"]), "Shadow Unicorn includes spiral_horn")

    # 3. Botanical tree (enforces Law 3 botanical_branch + leaf_spray)
    q_tree = s3d.query_learned_3d_priors(state, "Emerald Willow Tree", brief="Lush willow tree")
    syn_tree = s3d.synthesize_blueprint_from_skill_priors("Emerald Willow Tree", "Lush willow tree", prior_match=q_tree)
    prims_t = {pt["primitive"] for pt in syn_tree["blueprint"]["parts"]}
    check(prims_t == {"botanical_branch", "leaf_spray"}, "tree synthesis uses strictly botanical_branch + leaf_spray", str(prims_t))


def test_mcp_smart_skill_tools_and_confinement() -> None:
    tools_resp = mcp.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
    names = {t["name"] for t in tools_resp["result"]["tools"]}
    check({"query_learned_skill", "distill_asset_to_skill", "scaffold_3d_asset"} <= names, "MCP tools/list exposes new smart skill tools", str(names))

    root = Path(tempfile.mkdtemp(prefix="agentrig_mcp_skill_")).resolve()
    saved_root = os.environ.get("AGENTRIG_MCP_ROOT")
    os.environ["AGENTRIG_MCP_ROOT"] = str(root)
    try:
        # Copy wizard GLB + ref image inside allowed root
        wiz_src = ROOT / "recipes" / "wizard" / "v1" / "assets" / "neural_full.glb"
        ref_src = ROOT / "recipes" / "wizard" / "v1" / "ref_front.png"
        local_glb = root / "wizard_sample.glb"
        local_ref = root / "wizard_ref.png"
        shutil.copy2(wiz_src, local_glb)
        shutil.copy2(ref_src, local_ref)
        state_p = root / "skill_state.json"

        # 1. Path confinement check
        evil = mcp.dispatch_tool("distill_asset_to_skill", {"glb_path": "/etc/passwd", "name": "Evil"})
        check(not evil["ok"] and "outside the allowed roots" in evil["error"], "distill_asset_to_skill enforces path confinement", str(evil))

        # 2. Distill real GLB via MCP JSON-RPC
        d_resp = mcp.handle_jsonrpc_message({
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "distill_asset_to_skill", "arguments": {
                "glb_path": str(local_glb), "name": "Arcane Wizard", "archetype": "biped",
                "score": 92.0, "foreground_ratio": 0.81, "mc_resolution": 304, "state_path": str(state_p),
            }},
        })
        d_payload = json.loads(d_resp["result"]["content"][0]["text"])
        check(d_payload["ok"] and d_payload["result"]["total_priors"] == 1, "MCP distill_asset_to_skill saved learned 3D prior", str(d_payload))

        # 3. Query learned skill via MCP
        q_resp = mcp.handle_jsonrpc_message({
            "jsonrpc": "2.0", "id": 12, "method": "tools/call",
            "params": {"name": "query_learned_skill", "arguments": {
                "prompt": "Frost Wizard", "state_path": str(state_p),
            }},
        })
        q_payload = json.loads(q_resp["result"]["content"][0]["text"])
        check(
            q_payload["ok"]
            and q_payload["result"]["matched"]
            and q_payload["result"]["recommended_neural_profile"]["mc_resolution"] == 304,
            "MCP query_learned_skill returns learned bounds + tuned TripoSR mc_resolution=304",
            str(q_payload),
        )

        # 4. Text-only scaffold_3d_asset via MCP (NO reference image)
        out_txt = root / "frost_wizard_out"
        s_txt = mcp.dispatch_tool("scaffold_3d_asset", {
            "prompt": "Frost Wizard with glowing staff",
            "out_dir": str(out_txt),
            "state_path": str(state_p),
        })
        check(
            s_txt["ok"]
            and s_txt["result"]["mode"] == "learned_skill_synthesis"
            and s_txt["result"]["prior_used"] == "arcane_wizard"
            and (out_txt / "blueprint.yml").is_file()
            and (out_txt / "design_spec.yml").is_file()
            and (out_txt / "manifest.yml").is_file(),
            "MCP scaffold_3d_asset (no image) synthesizes from learned skill prior",
            str(s_txt),
        )

        # 5. Image-guided scaffold_3d_asset via MCP -> tunes generator + auto-distills new GLB
        orig_gen = local_gen3d.generate_local_mesh
        seen_params: dict = {}

        def fake_gen(*, prompt, out_glb, reference_image=None, poly_budget=None, mc_resolution=None, foreground_ratio=None, **kw):
            seen_params["mc_resolution"] = mc_resolution
            seen_params["foreground_ratio"] = foreground_ratio
            Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_glb, out_glb)
            return local_gen3d.Gen3DResult(
                ok=True, backend_used="triposr", device="cpu",
                glb_path=str(out_glb), reference_image_used=str(reference_image or ""),
                fallback_to_procedural=False,
            )

        local_gen3d.generate_local_mesh = fake_gen
        try:
            out_img = root / "ice_mage_out"
            s_img = mcp.dispatch_tool("scaffold_3d_asset", {
                "prompt": "Ice Mage",
                "reference_image": str(local_ref),
                "out_dir": str(out_img),
                "state_path": str(state_p),
            })
        finally:
            local_gen3d.generate_local_mesh = orig_gen
        check(
            s_img["ok"]
            and s_img["result"]["mode"] == "image_guided_and_distilled"
            and seen_params.get("mc_resolution") == 304
            and seen_params.get("foreground_ratio") == 0.81
            and s_img["result"]["learned_priors_count"] >= 2
            and (s_img["result"].get("distilled_prior") or {}).get("slug") == "ice_mage",
            "MCP scaffold_3d_asset (with image) applies skill TripoSR tuning & distills new GLB",
            f"res={s_img}, seen={seen_params}",
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)
        os.environ.pop("AGENTRIG_MCP_ROOT", None)
        if saved_root is not None:
            os.environ["AGENTRIG_MCP_ROOT"] = saved_root




def test_rust_reconstruct_and_spar3d_sf3d_weights() -> None:
    import subprocess
    ar3w = ROOT / "skills" / "ar3w_weights.json"
    check(ar3w.is_file(), "skills/ar3w_weights.json exists")
    pack = json.loads(ar3w.read_text(encoding="utf-8"))
    check(
        isinstance(pack.get("priors"), dict) and "wizard" in pack["priors"],
        "ar3w_weights.json contains wizard distilled weights",
        str(list((pack.get("priors") or {}).keys())),
    )

    # Check spar3d_sf3d_fast.py compiles and parses flags
    runner_p = ROOT / "scripts" / "runners" / "spar3d_sf3d_fast.py"
    check(runner_p.is_file(), "scripts/runners/spar3d_sf3d_fast.py exists")
    compile(runner_p.read_text(encoding="utf-8"), str(runner_p), "exec")

    # Check local_gen3d detects spar3d & sf3d checkouts
    with tempfile.TemporaryDirectory(prefix="agentrig_spar_detect_") as td:
        sp = Path(td) / "spar3d"
        sf = Path(td) / "sf3d"
        sp.mkdir()
        sf.mkdir()
        old_sp = os.environ.get("AGENTRIG_SPAR3D_DIR")
        old_sf = os.environ.get("AGENTRIG_SF3D_DIR")
        os.environ["AGENTRIG_SPAR3D_DIR"] = str(sp)
        os.environ["AGENTRIG_SF3D_DIR"] = str(sf)
        try:
            gens = local_gen3d._detect_local_generators("cpu")
            check("spar3d" in gens and "sf3d" in gens, "local_gen3d detects spar3d & sf3d checkouts", str(gens))
        finally:
            if old_sp is None:
                os.environ.pop("AGENTRIG_SPAR3D_DIR", None)
            else:
                os.environ["AGENTRIG_SPAR3D_DIR"] = old_sp
            if old_sf is None:
                os.environ.pop("AGENTRIG_SF3D_DIR", None)
            else:
                os.environ["AGENTRIG_SF3D_DIR"] = old_sf

    # If compiled Rust agentrig-kit binary is present (CI / local release build), run real CPU reconstruction end-to-end
    kit_bin = local_gen3d._find_agentrig_kit()
    if kit_bin:
        wiz_ref = ROOT / "recipes" / "wizard" / "v1" / "ref_front.png"
        with tempfile.TemporaryDirectory(prefix="agentrig_rust_recon_") as td:
            out_glb = Path(td) / "frost_wizard_cpu.glb"
            proc = subprocess.run(
                [
                    kit_bin,
                    "reconstruct",
                    "--image", str(wiz_ref),
                    "--out", str(out_glb),
                    "--weights", str(ar3w),
                    "--subject", "Frost Wizard",
                    "--res", "56",
                    "--tex-size", "256",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            check(proc.returncode == 0 and out_glb.is_file(), "agentrig-kit reconstruct succeeds on wizard ref_front.png", proc.stderr)
            if proc.returncode == 0:
                sum_js = json.loads(proc.stdout)
                check(
                    sum_js.get("prior_used") == "wizard"
                    and sum_js.get("signed_volume_m3", 0.0) > 0.01
                    and sum_js.get("triangle_count", 0) > 500,
                    "agentrig-kit reconstruct applies wizard 3D weights & positive-volume mesh",
                    str(sum_js),
                )
                crit = subprocess.run(
                    [kit_bin, "critic", "--in", str(out_glb), "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                check(crit.returncode == 0, "agentrig-kit critic runs on reconstructed GLB", crit.stderr)
                if crit.returncode == 0:
                    crep = json.loads(crit.stdout)
                    check(crep.get("major_count") == 0, "reconstructed GLB passes critic with 0 major issues", str(crep.get("findings")))
                # Distill Rust-reconstructed GLB back into state -> confirms closed evolving loop
                st_loop = {}
                new_p = s3d.record_glb_3d_prior(
                    st_loop, out_glb, name="Frost Wizard Rust", archetype="biped", score=89.0, backend="agentrig_kit_reconstruct"
                )
                check(len(new_p.get("z_slices") or []) == 8, "distilled Rust-reconstructed GLB back to 8 Z-slices")
                # Route through local_gen3d API
                out_api = Path(td) / "api_wizard.glb"
                res_api = local_gen3d.generate_local_mesh(
                    prompt="Frost Wizard",
                    out_glb=out_api,
                    reference_image=wiz_ref,
                    prefer_backend="agentrig_kit_reconstruct",
                )
                check(
                    res_api.ok and res_api.backend_used == "agentrig_kit_reconstruct" and out_api.is_file(),
                    "local_gen3d routes image-guided CPU request to agentrig_kit_reconstruct",
                    str(res_api),
                )


def test_skill_docs_mirror_in_sync() -> None:
    doc = (ROOT / "docs" / "agentrig" / "SKILL.md").read_text(encoding="utf-8")
    cl = (ROOT / ".claude" / "skills" / "agentrig" / "SKILL.md").read_text(encoding="utf-8")
    expected = doc.replace("(../../verify/", "(../../../verify/").replace("](NIM_GUIDE.md)", "](../../../docs/agentrig/NIM_GUIDE.md)")
    check(expected == cl, "docs/agentrig/SKILL.md and .claude/skills/agentrig/SKILL.md stay synced")
    check(len(doc) // 4 <= 4500, f"SKILL.md stays within 4500 token budget ({len(doc)//4} est tokens)")




def test_ucb_routing_and_parameter_evolution() -> None:
    ar3w = ROOT / "skills" / "ar3w_weights.json"
    bank = json.loads(ar3w.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="agentrig_ucb_evo_") as td:
        tmp_bank_p = Path(td) / "ar3w_copy.json"
        # Clear routing_policy in copy so we test cold-start -> EMA evolution cleanly
        bank_copy = json.loads(json.dumps(bank))
        bank_copy["routing_policy"] = {}
        if isinstance((bank_copy.get("priors") or {}).get("wizard"), dict):
            bank_copy["priors"]["wizard"]["eval_stats"] = {"critic_score": 0.0, "fg_iou": 0.0, "signed_volume_m3": 0.0, "uses": 0, "wins": 0}
        tmp_bank_p.write_text(json.dumps(bank_copy, indent=2), encoding="utf-8")

        # 1. Cold start on CPU prefers sf3d > agentrig_kit_reconstruct > triposr
        cold = s3d.select_backend_ucb(
            tmp_bank_p,
            archetype="biped",
            device="cpu",
            has_image=True,
            available_backends=["triposr", "agentrig_kit_reconstruct", "sf3d"],
        )
        check(cold["selected_backend"] == "sf3d", "UCB cold-start picks highest CPU prior (sf3d)", str(cold))

        # 2. Evolve agentrig_kit_reconstruct with promoted params and high score, sf3d lower -> router flips!
        bank_mut = json.loads(tmp_bank_p.read_text(encoding="utf-8"))
        promoted_p = {"depth_exponent": 0.52, "relief_scale": 0.068, "thickness_scale": 1.06, "grid_res": 84, "taubin_passes": 3, "back_delight_mix": 0.34}
        ev1 = s3d.record_routing_outcome(
            bank_mut, archetype="biped", device="cpu", backend="agentrig_kit_reconstruct",
            score_0_100=98.2, latency_ms=210.0, prior_slug="wizard", fg_iou=0.88, signed_vol=0.25, params=promoted_p,
        )
        ev2 = s3d.record_routing_outcome(
            bank_mut, archetype="biped", device="cpu", backend="sf3d", score_0_100=68.0, latency_ms=950.0,
        )
        ev3 = s3d.record_routing_outcome(
            bank_mut, archetype="biped", device="cpu", backend="triposr", score_0_100=62.0, latency_ms=1400.0,
        )
        check(ev1["promoted_params"] is True and ev1["prior_updated"] == "wizard", "record_routing_outcome promotes params & updates wizard eval_stats", str(ev1))
        check(bank_mut["priors"]["wizard"]["reconstruction_params"]["grid_res"] == 84, "wizard prior reconstruction_params promoted to grid_res=84")
        tmp_bank_p.write_text(json.dumps(bank_mut, indent=2), encoding="utf-8")

        warm = s3d.select_backend_ucb(
            tmp_bank_p,
            archetype="biped",
            device="cpu",
            has_image=True,
            available_backends=["triposr", "agentrig_kit_reconstruct", "sf3d"],
        )
        check(
            warm["selected_backend"] == "agentrig_kit_reconstruct"
            and warm["recommended_params"]["grid_res"] == 84
            and abs(warm["recommended_params"]["depth_exponent"] - 0.52) < 1e-4,
            "UCB router shifts winner to agentrig_kit_reconstruct & returns promoted params",
            str(warm),
        )

        # 3. Verify Rust `agentrig-kit route`, `reconstruct --evolve`, and `evolve` when binary exists (CI)
        kit_bin = local_gen3d._find_agentrig_kit()
        if kit_bin:
            wiz_ref = ROOT / "recipes" / "wizard" / "v1" / "ref_front.png"
            out_glb = Path(td) / "rust_evolve.glb"
            r_proc = subprocess.run(
                [kit_bin, "route", "--archetype", "biped", "--device", "cpu", "--has-image",
                 "--available", "triposr,sf3d,agentrig_kit_reconstruct", "--weights", str(tmp_bank_p), "--json"],
                capture_output=True, text=True, check=False,
            )
            check(r_proc.returncode == 0, "Rust agentrig-kit route succeeds", r_proc.stderr)
            if r_proc.returncode == 0:
                rj = json.loads(r_proc.stdout)
                check(
                    rj.get("selected_backend") == "agentrig_kit_reconstruct"
                    and rj.get("recommended_params", {}).get("grid_res") == 84,
                    "Rust route matches Python UCB winner & promoted params",
                    str(rj),
                )
            evo_bank_p = Path(td) / "rust_evolve_bank.json"
            evo_bank_p.write_text(json.dumps(bank_copy, indent=2), encoding="utf-8")
            rec_proc = subprocess.run(
                [kit_bin, "reconstruct", "--image", str(wiz_ref), "--out", str(out_glb),
                 "--weights", str(evo_bank_p), "--evolve", str(evo_bank_p),
                 "--subject", "Wizard", "--archetype", "biped", "--res", "52", "--tex-size", "128",
                 "--depth-exp", "0.50", "--relief-scale", "0.06", "--json"],
                capture_output=True, text=True, check=False,
            )
            check(rec_proc.returncode == 0 and out_glb.is_file(), "Rust reconstruct --evolve executes cleanly", rec_proc.stderr)
            if rec_proc.returncode == 0:
                rs = json.loads(rec_proc.stdout)
                check(
                    (rs.get("evolved") or {}).get("count_after") == 1
                    and abs(rs.get("depth_exponent", 0.0) - 0.50) < 1e-4,
                    "Rust reconstruct --evolve updates routing_policy & applies --depth-exp override",
                    str(rs),
                )
            ev_cli = subprocess.run(
                [kit_bin, "evolve", "--weights", str(evo_bank_p), "--archetype", "biped", "--device", "cpu",
                 "--backend", "spar3d", "--score", "99.1", "--latency-ms", "450", "--prior-slug", "wizard", "--json"],
                capture_output=True, text=True, check=False,
            )
            check(ev_cli.returncode == 0, "Rust agentrig-kit evolve executes cleanly", ev_cli.stderr)
            if ev_cli.returncode == 0:
                ejs = json.loads(ev_cli.stdout)
                check(ejs.get("backend") == "spar3d" and ejs.get("promoted_params") is True, "Rust evolve promotes spar3d outcome", str(ejs))


def test_small_model_mcp_hint_evolution() -> None:
    root = Path(tempfile.mkdtemp(prefix="agentrig_8b_mcp_")).resolve()
    saved_root = os.environ.get("AGENTRIG_MCP_ROOT")
    saved_st = os.environ.get("AGENTRIG_MCP_STATE_PATH")
    os.environ["AGENTRIG_MCP_ROOT"] = str(root)
    try:
        st_p = root / "state.json"
        os.environ["AGENTRIG_MCP_STATE_PATH"] = str(st_p)

        # Seed initial state with learned wizard prior
        shutil.copy2(ROOT / "skills" / "ar3w_weights.json", root / "ar3w_weights.json")
        seed = json.loads(json.dumps(mcp.skill_state.DEFAULT))
        seed["learned_3d_priors"] = json.loads((root / "ar3w_weights.json").read_text(encoding="utf-8"))["priors"]
        mcp.skill_state.save(st_p, seed)

        # 1. Alias recovery from <8B model ('subject' -> 'prompt', 'archetype: humanoid' -> 'biped')
        ok_alias = mcp.dispatch_tool("query_learned_skill", {
            "subject": "Frost Wizard",
            "archetype": "humanoid",
            "state_path": str(st_p),
            "telemetry_path": str(st_p),
        })
        check(
            ok_alias.get("ok") and ok_alias["result"].get("matched")
            and "subject->prompt" in (ok_alias["result"].get("normalized_args") or []),
            "<8B alias recovery normalizes subject->prompt & humanoid->biped",
            str(ok_alias),
        )

        # 2. Invalid archetype returns crisp hint and records error signature
        bad_arch = mcp.dispatch_tool("scaffold_3d_asset", {
            "prompt": "Frost Wizard",
            "archetype": "space_station_xyz",
            "state_path": str(st_p),
            "telemetry_path": str(st_p),
        })
        check(
            (not bad_arch.get("ok")) and "hint" in bad_arch and "invalid archetype" in bad_arch.get("error", ""),
            "<8B invalid archetype yields correction hint",
            str(bad_arch),
        )

        # 3. Missing prompt records missing_prompt & learned hint
        bad_prompt = mcp.dispatch_tool("query_learned_skill", {
            "state_path": str(st_p),
            "telemetry_path": str(st_p),
        })
        check(not bad_prompt.get("ok") and "hint" in bad_prompt, "<8B missing prompt yields hint", str(bad_prompt))

        # 4. Verify tools/list surfaces evolved <8B tips dynamically
        listed = mcp.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {}})
        tools_by_name = {t["name"]: t for t in listed["result"]["tools"]}
        q_desc = tools_by_name["query_learned_skill"]["description"]
        s_desc = tools_by_name["scaffold_3d_asset"]["description"]
        check(
            "[<8B tip:" in q_desc and "[<8B tip:" in s_desc and "Valid archetype" in s_desc,
            "MCP tools/list dynamically surfaces auto-tuned <8B tips and examples",
            f"q={q_desc} | s={s_desc}",
        )
    finally:
        if saved_root is None:
            os.environ.pop("AGENTRIG_MCP_ROOT", None)
        else:
            os.environ["AGENTRIG_MCP_ROOT"] = saved_root
        if saved_st is None:
            os.environ.pop("AGENTRIG_MCP_STATE_PATH", None)
        else:
            os.environ["AGENTRIG_MCP_STATE_PATH"] = saved_st
        shutil.rmtree(root, ignore_errors=True)




def test_multi_recipe_pipeline_runner_and_routing_evolution() -> None:
    runner_p = ROOT / "scripts" / "run_all_pipelines_and_evolve.py"
    check(runner_p.is_file(), "scripts/run_all_pipelines_and_evolve.py exists")
    compile(runner_p.read_text(encoding="utf-8"), str(runner_p), "exec")
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_all_pipelines_and_evolve as rape  # noqa: E402

    manifests = rape.discover_active_recipes(ROOT / "recipes")
    found_ids = sorted(f"{m.parent.parent.name}/{m.parent.name}" for m in manifests)
    check(
        {"goblin/v1", "oak_tree/v1", "unicorn/v1", "wizard/v1"} <= set(found_ids),
        "discover_active_recipes discovers all 4 active recipes",
        str(found_ids),
    )

    with tempfile.TemporaryDirectory(prefix="agentrig_evo_dir_") as td:
        tmp_st = Path(td) / "state.yml"
        empty_imp = Path(td) / "empty_improve"
        empty_imp.mkdir(parents=True, exist_ok=True)
        res = ss.evolve_from_improve_dir(
            empty_imp, tmp_st, repo_root=ROOT, sync_doc=False,
        )
        check(res["run"] == 0, "evolve_from_improve_dir handles empty improve dir cleanly", str(res))
        ev_state = ss.load(tmp_st)
        pol = ev_state.get("routing_policy") or {}
        check(
            "biped:cpu" in pol and "quadruped:cpu" in pol and len(pol) >= 3,
            "evolve_from_improve_dir populates routing_policy from verified recipe stage_comparison reports",
            str(list(pol.keys())),
        )
        ar3w_tmp = Path(td) / "ar3w_weights.json"
        check(ar3w_tmp.is_file(), "save() alongside state exports ar3w_weights.json with routing_policy")




def test_ref_image_avif_and_accept_negotiation() -> None:
    import inspect
    import ref_image
    check(ref_image._detect_image_magic(b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00") == "avif", "ref_image detects ISO-BMFF AVIF magic bytes")
    check(ref_image._detect_image_magic(b"\x00\x00\x00\x1cftypheic\x00\x00\x00\x00") == "heic", "ref_image detects ISO-BMFF HEIC magic bytes")
    src = inspect.getsource(ref_image.download_reference_url)
    check(
        '"Accept": "image/png,image/jpeg,image/webp' in src,
        "download_reference_url prefers PNG/JPEG/WebP over unsolicited AVIF CDN negotiation",
    )




def test_hybrid_ref_fidelity_uv_and_unlock_gate() -> None:
    import skill_3d_memory as s3m
    # 1. Parameter normalization for UV sharpness & focal parts
    rp = s3m.normalize_reconstruction_params({"uv_front_sharpness": 1.4, "procedural_focal_parts": "head_and_horn"})
    check(rp["uv_front_sharpness"] == 1.0, "uv_front_sharpness clamped cleanly to 1.0", str(rp))
    check(rp["procedural_focal_parts"] == "head_and_horn", "procedural_focal_parts preserves head_and_horn", str(rp))
    rp_bad = s3m.normalize_reconstruction_params({"procedural_focal_parts": "bogus"})
    check(rp_bad["procedural_focal_parts"] == "auto", "invalid procedural_focal_parts falls back to auto", str(rp_bad))

    # 2. Prior reliability + ref_fidelity ranking
    st_rank = {
        "learned_3d_priors": {
            "weak_goblin": {
                "slug": "weak_goblin", "subject": "Goblin", "archetype": "biped",
                "tags": ["goblin"], "quality_score": 90.0,
                "bounds_m": {"length_x": 0.5, "width_y": 0.5, "height_z": 1.0},
                "z_slices": [{"idx": 0, "z_frac": 0.5, "cx": 0.0, "cy": 0.0, "rx": 0.2, "ry": 0.2, "hex": "#558844"}],
                "eval_stats": {"uses": 5, "wins": 1, "ref_fidelity_score": 45.0},
            },
            "strong_goblin": {
                "slug": "strong_goblin", "subject": "Goblin", "archetype": "biped",
                "tags": ["goblin"], "quality_score": 90.0,
                "bounds_m": {"length_x": 0.5, "width_y": 0.5, "height_z": 1.0},
                "z_slices": [{"idx": 0, "z_frac": 0.5, "cx": 0.0, "cy": 0.0, "rx": 0.2, "ry": 0.2, "hex": "#558844"}],
                "eval_stats": {"uses": 5, "wins": 5, "ref_fidelity_score": 92.0},
            },
        }
    }
    qres = s3m.query_learned_3d_priors(st_rank, "Goblin warrior", archetype="biped")
    check(qres["primary"]["slug"] == "strong_goblin", "query_learned_3d_priors prioritizes higher wins/uses & ref_fidelity_score", str(qres.get("primary", {}).get("slug")))

    # 3. record_routing_outcome persists ref_fidelity_score + ref_head_score
    ev = s3m.record_routing_outcome(
        st_rank, archetype="biped", device="cpu", backend="agentrig_kit_reconstruct",
        score_0_100=91.0, prior_slug="strong_goblin", ref_fidelity_score=88.5, ref_head_score=0.81,
    )
    check(st_rank["learned_3d_priors"]["strong_goblin"]["eval_stats"]["ref_fidelity_score"] == 88.5, "record_routing_outcome records ref_fidelity_score", str(ev))
    check(st_rank["learned_3d_priors"]["strong_goblin"]["eval_stats"]["ref_head_score"] == 0.81, "record_routing_outcome records ref_head_score", str(ev))

    # 4. run_improve quality_score capping & neural_full.glb change detection (when PyYAML available in CI)
    try:
        import yaml  # noqa: F401
        import importlib
        sys.path.insert(0, str(ROOT / "verify" / "improve"))
        ri = importlib.import_module("run_improve")
        has_yaml = True
    except Exception:
        has_yaml = False
    if has_yaml:
        verdict_ok = {"status": "PASS", "glb": {"meshes": 4, "anim_channel_count": 10, "prim_vertex_counts": [3000]}, "kit_critic": {"score_0_100": 100}}
        q_capped = ri.quality_score(verdict_ok, 5, 5, craftsmanship_score=95, silhouette_match=95, det_ref_fidelity=60.0, det_head_similarity=0.52)
        q_good = ri.quality_score(verdict_ok, 5, 5, craftsmanship_score=95, silhouette_match=95, det_ref_fidelity=94.0, det_head_similarity=0.89)
        check(q_capped < 85.0 and q_good > q_capped + 8.0, "deterministic ref fidelity caps bad head/eye scores below clean renders", f"capped={q_capped} good={q_good}")

        with tempfile.TemporaryDirectory(prefix="agentrig_cmc_") as td:
            bdir = Path(td) / "base"
            cdir = Path(td) / "cand"
            (bdir / "assets").mkdir(parents=True)
            (cdir / "assets").mkdir(parents=True)
            (bdir / "blueprint.yml").write_text("version: 1\n", encoding="utf-8")
            (cdir / "blueprint.yml").write_text("version: 1\n", encoding="utf-8")
            (bdir / "assets" / "neural_full.glb").write_bytes(b"glTF_old")
            (cdir / "assets" / "neural_full.glb").write_bytes(b"glTF_new_refined")
            man = {"mesh_blueprint": "blueprint.yml", "neural_full_glb": "assets/neural_full.glb"}
            check(ri._candidate_mesh_changed(bdir, cdir, man), "_candidate_mesh_changed detects neural_full.glb refinements")

    # 5. Full hybrid front UV + procedural eye/horn refinement (runs when numpy+PIL available, e.g., CI)
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
        import hybrid_front as hf
        has_deps = True
    except Exception:
        has_deps = False
    if has_deps:
        with tempfile.TemporaryDirectory(prefix="agentrig_hf_refine_") as td:
            gob_glb = ROOT / "recipes" / "goblin" / "v1" / "assets" / "neural_full.glb"
            gob_ref = ROOT / "recipes" / "goblin" / "v1" / "ref_front.png"
            uni_glb = ROOT / "recipes" / "unicorn" / "v1" / "assets" / "neural_full.glb"
            uni_ref = ROOT / "recipes" / "unicorn" / "v1" / "ref_front.png"
            if gob_glb.is_file() and gob_ref.is_file():
                out_g = Path(td) / "goblin_refined.glb"
                rg = hf.refine_neural_glb_with_reference(
                    gob_glb, out_g, ref_image=gob_ref, uv_front_sharpness=0.88,
                    procedural_focal_parts="eyes_only", subject_hint="Goblin", archetype_hint="biped",
                )
                check(rg["ref_uv_projected"] is True, "goblin front reference projected onto UV atlas", str(rg))
                check(any("eye_" in n for n in rg.get("focal_parts_added") or []), "goblin refined GLB includes procedural eyes", str(rg))
            if uni_glb.is_file() and uni_ref.is_file():
                out_u = Path(td) / "unicorn_refined.glb"
                ru = hf.refine_neural_glb_with_reference(
                    uni_glb, out_u, ref_image=uni_ref, uv_front_sharpness=0.88,
                    procedural_focal_parts="head_and_horn", subject_hint="Unicorn", archetype_hint="quadruped",
                )
                check(ru["ref_uv_projected"] is True, "unicorn front reference projected onto UV atlas", str(ru))
                check("horn_crest" in (ru.get("focal_parts_added") or []), "unicorn refined GLB includes procedural horn_crest", str(ru))
            if has_yaml and gob_glb.is_file() and gob_ref.is_file():
                import sweep as sw
                v_dir = Path(td) / "sweep_out"
                variants = sw.build_neural_refinement_variants(
                    ROOT / "recipes" / "goblin" / "v1",
                    v_dir,
                    ref_image=gob_ref,
                    max_variants=2,
                    allow_reconstruct=False,
                )
                check(len(variants) == 2, "sweep.build_neural_refinement_variants builds 2 refinement variants without TypeError", str([v.name for v in variants]))
                check((variants[0].recipe_dir / "assets" / "neural_full.glb").is_file(), "sweep refinement variant writes refined assets/neural_full.glb")
                grid_vs = ri._grid_round(
                    ROOT / "recipes" / "goblin" / "v1",
                    Path(td) / "grid_wd",
                    max_variants=2,
                    tried={"base"},
                    mesh_unlocked=True,
                    ref_img=gob_ref,
                )
                check(len(grid_vs) == 2 and grid_vs[0].name.startswith("ref_uv_focal"), "_grid_round emits ref_uv_focal variants when mesh_unlocked=True", str([v.name for v in grid_vs]))
                # Verify publish copies subdirectories like assets/neural_full.glb into best/
                wd_pub = Path(td) / "pub_wd"
                v_best = wd_pub / "variants" / "ref_uv_focal_crisp"
                (v_best / "assets").mkdir(parents=True)
                (v_best / "out").mkdir(parents=True)
                (v_best / "manifest.yml").write_text("id: goblin/v1\nneural_full_glb: assets/neural_full.glb\n", encoding="utf-8")
                (v_best / "assets" / "neural_full.glb").write_bytes(b"refined_glb")
                (v_best / "out" / "goblin.glb").write_bytes(b"exported_glb")
                pub_dir = ri.publish(
                    {"recipe": "goblin/v1", "winner": "ref_uv_focal_crisp", "promoted": True, "variants": []},
                    Path(td) / "pub_dest",
                    wd_pub,
                )
                check((pub_dir / "best" / "assets" / "neural_full.glb").read_bytes() == b"refined_glb", "publish copies assets/neural_full.glb into best/")


if __name__ == "__main__":
    test_real_glb_3d_prior_extraction()
    test_text_only_query_and_blueprint_synthesis()
    test_mcp_smart_skill_tools_and_confinement()
    test_rust_reconstruct_and_spar3d_sf3d_weights()
    test_ucb_routing_and_parameter_evolution()
    test_small_model_mcp_hint_evolution()
    test_multi_recipe_pipeline_runner_and_routing_evolution()
    test_ref_image_avif_and_accept_negotiation()
    test_hybrid_ref_fidelity_uv_and_unlock_gate()
    test_skill_docs_mirror_in_sync()
    print(f"\n{'All evolving skill & MCP tests passed.' if not FAILS else f'FAILED: {len(FAILS)} check(s)'}")
    sys.exit(1 if FAILS else 0)
