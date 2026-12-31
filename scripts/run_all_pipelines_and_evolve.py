#!/usr/bin/env python3
"""Run every active recipe pipeline + Rust agentrig-kit reconstruct/critic + MCP telemetry and evolve skills."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import blender_mcp_bridge as mcp  # noqa: E402
import local_gen3d  # noqa: E402
import skill_3d_memory as s3d  # noqa: E402
import skill_state as ss  # noqa: E402


_VER_RE = re.compile(r"^v(\d+)$")


def discover_active_recipes(recipes_root: Path) -> list[Path]:
    """Return latest vN manifest.yml path for every recipe kind."""
    manifests: list[Path] = []
    if not recipes_root.is_dir():
        return manifests
    for kind_dir in sorted(p for p in recipes_root.iterdir() if p.is_dir()):
        best_v = -1
        best_m: Path | None = None
        for ver_dir in kind_dir.iterdir():
            if not ver_dir.is_dir():
                continue
            m = _VER_RE.match(ver_dir.name)
            if not m:
                continue
            vnum = int(m.group(1))
            man = ver_dir / "manifest.yml"
            if man.is_file() and vnum > best_v:
                best_v = vnum
                best_m = man
        if best_m is not None:
            manifests.append(best_m)
    return manifests


def run_all_and_evolve(
    *,
    repo_root: Path = ROOT,
    state_path: Path | None = None,
    apply: bool = False,
    fresh_policy: bool = False,
    export_bundle: Path | None = None,
    rust_res: int = 64,
    rust_tex_size: int = 256,
) -> dict[str, Any]:
    st_path = (state_path or (repo_root / "skills" / "state.yml")).resolve()
    state = ss.load(st_path) if st_path.is_file() else json.loads(json.dumps(ss.DEFAULT))
    if fresh_policy:
        state["routing_policy"] = {}
        state["mcp_tool_telemetry"] = {}

    manifests = discover_active_recipes(repo_root / "recipes")
    if not manifests:
        raise RuntimeError(f"No active recipe manifests found under {repo_root / 'recipes'}")

    kit_bin = local_gen3d._find_agentrig_kit()
    per_recipe: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="agentrig_all_pipe_") as td_str:
        td = Path(td_str)
        pipe_root = td / "pipeline"
        rust_root = td / "rust"
        mcp_box = td / "mcp_box"
        pipe_root.mkdir(parents=True, exist_ok=True)
        rust_root.mkdir(parents=True, exist_ok=True)
        (mcp_box / "skills").mkdir(parents=True, exist_ok=True)
        (mcp_box / "in").mkdir(parents=True, exist_ok=True)
        (mcp_box / "out").mkdir(parents=True, exist_ok=True)

        # Pass 1: Ensure priors + structural pipelines + Stage-5 baseline routing outcomes
        for mpath in manifests:
            rdir = mpath.parent
            slug_name = rdir.parent.name
            rid = f"{slug_name}/{rdir.name}"
            man = s3d.safe_load_yaml(mpath)
            spec_p = rdir / "design_spec.yml"
            comp_p = rdir / "stage_comparison.json"
            dspec = s3d.safe_load_yaml(spec_p) if spec_p.is_file() else {}
            comp_obj = json.loads(comp_p.read_text(encoding="utf-8")) if comp_p.is_file() else None
            subj = dspec.get("subject") if isinstance(dspec.get("subject"), dict) else {}
            subj_name = str(subj.get("name") or slug_name.replace("_", " ").title())
            arch = str(subj.get("archetype") or s3d._infer_archetype(subj_name, str(man.get("brief") or "")) or "prop_creature")
            brief = str(man.get("brief") or subj.get("brief") or "")

            # 1) Full direct_mesh structural & engine-export pipeline gate
            p_out = pipe_root / slug_name
            p_rep = pipe_root / f"{slug_name}_report.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "verify" / "run_pipeline.py"),
                    "--manifest",
                    str(mpath),
                    "--outdir",
                    str(p_out),
                    "--report",
                    str(p_rep),
                    "--no-judge",
                    "--no-renders",
                ],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            rep_data: dict[str, Any] = {}
            if p_rep.is_file():
                try:
                    rep_data = json.loads(p_rep.read_text(encoding="utf-8"))
                except Exception:
                    rep_data = {}
            if proc.returncode != 0 or str(rep_data.get("status") or "").upper() != "PASS":
                raise RuntimeError(
                    f"Pipeline failed for {rid} (rc={proc.returncode}): "
                    f"{rep_data.get('problems') or proc.stderr[-400:]}"
                )

            # 2) Distill / refresh design_spec + 3D GLB prior + Stage-5 verified backend outcome
            if dspec:
                ss.record_design_spec_knowledge(state, dspec, comp_obj)
            ov_s = comp_obj.get("overall_score") if isinstance(comp_obj, dict) else None
            glb_cands = [
                rdir / "assets" / "neural_full.glb",
                repo_root / "docs" / "assets" / "models" / f"{slug_name}_{rdir.name}.glb",
                rdir / str(man.get("mesh_out") or "build/mesh.glb"),
            ]
            glb_p = next((g for g in glb_cands if g.is_file()), None)
            prior_ex = (state.get("learned_3d_priors") or {}).get(slug_name) or {}
            inferred_bk = (
                str((prior_ex.get("neural_profile") or {}).get("backend") or "").strip()
                or ("triposr" if glb_p == (rdir / "assets" / "neural_full.glb") else "local_blender_procedural")
            )
            rec_p: dict[str, Any] = {}
            if glb_p is not None:
                rec_p = ss.record_neural_asset_knowledge(
                    state,
                    glb_path=glb_p,
                    name=subj_name,
                    archetype=arch,
                    brief=brief,
                    score=(float(ov_s) if isinstance(ov_s, (int, float)) else None),
                    design_spec=dspec,
                    comparison_report=comp_obj,
                    neural_meta={
                        "backend": inferred_bk,
                        **((prior_ex.get("neural_profile") or {}) if isinstance(prior_ex.get("neural_profile"), dict) else {}),
                    },
                )
            if isinstance(ov_s, (int, float)):
                fg_iou = (comp_obj.get("fg_reference_metrics") or {}).get("fg_silhouette_iou") if isinstance(comp_obj, dict) else None
                s3d.record_routing_outcome(
                    state,
                    archetype=str(rec_p.get("archetype") or arch),
                    device="cpu",
                    backend=inferred_bk,
                    score_0_100=float(ov_s),
                    prior_slug=str(rec_p.get("slug") or slug_name),
                    fg_iou=(float(fg_iou) if isinstance(fg_iou, (int, float)) else None),
                    params=rec_p.get("reconstruction_params"),
                )

            per_recipe.append(
                {
                    "recipe": rid,
                    "slug": slug_name,
                    "subject": subj_name,
                    "archetype": str(rec_p.get("archetype") or arch),
                    "pipeline_status": rep_data.get("status"),
                    "pipeline_glb": rep_data.get("glb") or {},
                    "stage5_backend": inferred_bk,
                    "stage5_score": ov_s,
                    "ref_front": str(rdir / "ref_front.png") if (rdir / "ref_front.png").is_file() else None,
                }
            )

        # Pass 2: Export temporary ar3w weights pack & run real Rust reconstruct --evolve + critic
        tmp_weights = td / "ar3w_work.json"
        s3d.export_ar3w_weight_pack(state, tmp_weights)

        if kit_bin:
            for item in per_recipe:
                ref_str = item.get("ref_front")
                if not ref_str:
                    continue
                ref_p = Path(ref_str)
                rust_glb = rust_root / f"{item['slug']}.glb"
                t0 = time.monotonic()
                rec_proc = subprocess.run(
                    [
                        kit_bin,
                        "reconstruct",
                        "--image",
                        str(ref_p),
                        "--out",
                        str(rust_glb),
                        "--weights",
                        str(tmp_weights),
                        "--evolve",
                        str(tmp_weights),
                        "--subject",
                        item["subject"],
                        "--archetype",
                        item["archetype"],
                        "--res",
                        str(int(rust_res)),
                        "--tex-size",
                        str(int(rust_tex_size)),
                        "--json",
                    ],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                lat_ms = round((time.monotonic() - t0) * 1000.0, 1)
                if rec_proc.returncode != 0 or not rust_glb.is_file():
                    raise RuntimeError(f"agentrig-kit reconstruct failed for {item['recipe']}: {rec_proc.stderr}")
                rec_js = json.loads(rec_proc.stdout)

                crit_proc = subprocess.run(
                    [kit_bin, "critic", "--in", str(rust_glb), "--json"],
                    cwd=str(repo_root),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if crit_proc.returncode != 0:
                    raise RuntimeError(f"agentrig-kit critic failed for {item['recipe']}: {crit_proc.stderr}")
                crit_js = json.loads(crit_proc.stdout)
                if int(crit_js.get("major_count") or 0) != 0:
                    raise RuntimeError(f"Rust critic found major issues for {item['recipe']}: {crit_js}")

                item["rust_reconstruct"] = {
                    "prior_used": rec_js.get("prior_used"),
                    "vertex_count": rec_js.get("vertex_count"),
                    "triangle_count": rec_js.get("triangle_count"),
                    "signed_volume_m3": rec_js.get("signed_volume_m3"),
                    "critic_score": rec_js.get("critic_score"),
                    "fg_iou": rec_js.get("fg_iou"),
                    "latency_ms": lat_ms,
                    "critic_major_count": crit_js.get("major_count"),
                }

            # Merge Rust-evolved routing_policy + eval_stats + promoted reconstruction_params into state
            rust_bank = json.loads(tmp_weights.read_text(encoding="utf-8"))
            state = ss.merge_states(state, {"routing_policy": rust_bank.get("routing_policy") or {}})
            for slug_k, rpr in (rust_bank.get("priors") or {}).items():
                if slug_k in (state.get("learned_3d_priors") or {}) and isinstance(rpr, dict):
                    dst_p = state["learned_3d_priors"][slug_k]
                    if isinstance(rpr.get("eval_stats"), dict):
                        dst_p["eval_stats"] = dict(rpr["eval_stats"])
                    if isinstance(rpr.get("reconstruction_params"), dict):
                        dst_p["reconstruction_params"] = dict(rpr["reconstruction_params"])

        # Pass 3: Exercise sandboxed MCP tools across all 4 recipes & collect real <8B telemetry
        mcp_state_p = mcp_box / "skills" / "state.yml"
        s3d.export_ar3w_weight_pack(state, mcp_box / "skills" / "ar3w_weights.json")
        # Keep clean YAML/JSON copy in sandbox
        mcp_seed = json.loads(json.dumps({k: v for k, v in state.items() if not str(k).startswith("_")}))
        mcp_state_p.write_text(json.dumps(mcp_seed, indent=2), encoding="utf-8")

        saved_root = os.environ.get("AGENTRIG_MCP_ROOT")
        os.environ["AGENTRIG_MCP_ROOT"] = str(mcp_box)
        try:
            res_det = mcp.dispatch_tool("detect_local_compute", {"telemetry_path": str(mcp_state_p)})
            if not res_det.get("ok"):
                raise RuntimeError(f"MCP detect_local_compute failed: {res_det}")

            for idx, item in enumerate(per_recipe):
                # 1. query_learned_skill (test one <8B alias on first recipe + canonical calls on all)
                q_args: dict[str, Any] = {
                    "prompt": item["subject"],
                    "archetype": item["archetype"],
                    "state_path": str(mcp_state_p),
                    "telemetry_path": str(mcp_state_p),
                }
                if idx == 0:
                    q_alias = mcp.dispatch_tool(
                        "query_learned_skill",
                        {
                            "query": item["subject"],
                            "archetype": "humanoid" if item["archetype"] == "biped" else item["archetype"],
                            "state_path": str(mcp_state_p),
                            "telemetry_path": str(mcp_state_p),
                        },
                    )
                    if not q_alias.get("ok"):
                        raise RuntimeError(f"MCP query_learned_skill alias failed: {q_alias}")
                q_res = mcp.dispatch_tool("query_learned_skill", q_args)
                if not q_res.get("ok"):
                    raise RuntimeError(f"MCP query_learned_skill failed for {item['recipe']}: {q_res}")

                # 2. scaffold_3d_asset (text-only skill-based blueprint synthesis, no ref image)
                sc_res = mcp.dispatch_tool(
                    "scaffold_3d_asset",
                    {
                        "prompt": f"Battle-ready {item['subject']}",
                        "archetype": item["archetype"],
                        "out_dir": str(mcp_box / "out" / item["slug"]),
                        "state_path": str(mcp_state_p),
                        "telemetry_path": str(mcp_state_p),
                        "distill_on_success": False,
                    },
                )
                if not sc_res.get("ok"):
                    raise RuntimeError(f"MCP scaffold_3d_asset failed for {item['recipe']}: {sc_res}")

                # 3. distill_asset_to_skill on Rust-reconstructed GLB if present
                rust_src = rust_root / f"{item['slug']}.glb"
                if rust_src.is_file():
                    sandbox_glb = mcp_box / "in" / f"{item['slug']}.glb"
                    shutil.copy2(rust_src, sandbox_glb)
                    d_res = mcp.dispatch_tool(
                        "distill_asset_to_skill",
                        {
                            "glb_path": str(sandbox_glb),
                            "name": item["subject"],
                            "archetype": item["archetype"],
                            "score": float((item.get("rust_reconstruct") or {}).get("critic_score") or 85.0),
                            "backend": "agentrig_kit_reconstruct",
                            "state_path": str(mcp_state_p),
                            "telemetry_path": str(mcp_state_p),
                        },
                    )
                    if not d_res.get("ok"):
                        raise RuntimeError(f"MCP distill_asset_to_skill failed for {item['recipe']}: {d_res}")

            mcp_after = ss.load(mcp_state_p)
            tel_clean = mcp_after.get("mcp_tool_telemetry") or {}
            dist_ex = ((tel_clean.get("distill_asset_to_skill") or {}).get("best_example"))
            if isinstance(dist_ex, dict) and isinstance(dist_ex.get("glb_path"), str):
                raw_g = dist_ex["glb_path"]
                if "/mcp_box/in/" in raw_g:
                    slug_g = Path(raw_g).stem
                    dist_ex["glb_path"] = f"recipes/{slug_g}/v1/assets/neural_full.glb"
            state = ss.merge_states(state, {"mcp_tool_telemetry": tel_clean})
        finally:
            if saved_root is None:
                os.environ.pop("AGENTRIG_MCP_ROOT", None)
            else:
                os.environ["AGENTRIG_MCP_ROOT"] = saved_root

    doc_changed = False
    if apply:
        state["run"] = int(state.get("run") or 0) + 1
        state["stage"] = "promote"
        ss.save(st_path, state)
        doc_changed = bool(ss.sync_skill_doc(state, repo_root=repo_root))
        # Ensure skill_gate result written onto state.yml too
        ss.save(st_path, state)

    summary = {
        "ok": True,
        "recipes_processed": len(per_recipe),
        "kit_bin": kit_bin,
        "run": state.get("run"),
        "applied": apply,
        "doc_changed": doc_changed,
        "routing_contexts": sorted((state.get("routing_policy") or {}).keys()),
        "mcp_tools_tuned": sorted((state.get("mcp_tool_telemetry") or {}).keys()),
        "priors": sorted((state.get("learned_3d_priors") or {}).keys()),
        "recipes": per_recipe,
        "routing_policy": state.get("routing_policy") or {},
        "mcp_tool_telemetry": state.get("mcp_tool_telemetry") or {},
    }

    if export_bundle is not None:
        eb = Path(export_bundle).resolve()
        eb.mkdir(parents=True, exist_ok=True)
        rel_files = [
            "skills/state.yml",
            "skills/ar3w_weights.json",
            "skills/README.md",
            "docs/agentrig/SKILL.md",
            "docs/agentrig/references/evolved_field_log.md",
            ".claude/skills/agentrig/SKILL.md",
            ".claude/skills/agentrig/references/evolved_field_log.md",
        ]
        for rel in rel_files:
            src = repo_root / rel
            if src.is_file():
                dst = eb / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        (eb / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Run all recipe pipelines + Rust reconstruct/critic + MCP telemetry evolution.")
    ap.add_argument("--repo-root", type=Path, default=ROOT)
    ap.add_argument("--state", type=Path, default=None)
    ap.add_argument("--apply", action="store_true", help="Write evolved state, ar3w_weights.json, README, SKILL.md, and field logs")
    ap.add_argument("--fresh-policy", action="store_true", help="Reset routing_policy & mcp_tool_telemetry before recording this full sweep")
    ap.add_argument("--export-bundle", type=Path, default=None, help="Copy evolved files + summary.json into this directory for CI artifacts")
    ap.add_argument("--res", type=int, default=64, help="Grid resolution for agentrig-kit reconstruct")
    ap.add_argument("--tex-size", type=int, default=256, help="Texture size for agentrig-kit reconstruct")
    args = ap.parse_args(argv)
    rep = run_all_and_evolve(
        repo_root=args.repo_root,
        state_path=args.state,
        apply=args.apply,
        fresh_policy=args.fresh_policy,
        export_bundle=args.export_bundle,
        rust_res=args.res,
        rust_tex_size=args.tex_size,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
