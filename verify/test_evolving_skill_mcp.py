#!/usr/bin/env python3
"""Offline tests for AgentRig's self-evolving 3D skill memory & MCP workflow."""
from __future__ import annotations

import json
import os
import shutil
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
            and s_img["result"]["learned_priors_count"] == 2,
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


if __name__ == "__main__":
    test_real_glb_3d_prior_extraction()
    test_text_only_query_and_blueprint_synthesis()
    test_mcp_smart_skill_tools_and_confinement()
    test_rust_reconstruct_and_spar3d_sf3d_weights()
    test_skill_docs_mirror_in_sync()
    print(f"\n{'All evolving skill & MCP tests passed.' if not FAILS else f'FAILED: {len(FAILS)} check(s)'}")
    sys.exit(1 if FAILS else 0)
