# AgentRig Reference — 5-Stage Studio Asset Creation & Verification

Use this deep reference when authoring or debugging any new 3D asset end-to-end.

## Stage 1 — Vision & Understanding (`design_spec.yml`)
- Deconstruct the prompt into explicit `visual_understanding`: silhouette cues, proportion bounds (`bounds_target`), skeletal hierarchy (`structural_parts`), material & PBR contrast notes (`skin_and_tone`), `anti_patterns`, and `saved_points` (4+ verifiable multi-view yes/no assertions).
- Never jump straight to geometry without locking proportions and ground contact (`ground_z: 0.0`).

## Stage 2 — Skeleton & Structural Blocking (`skeleton_blueprint.yml` + `skeleton_audit.json`)
- Author a clean bare structural armature/chassis first (spine/pelvis/limbs/head for creatures; chassis/mounts/body for mechanical props).
- Run the universal structural audit + Rust `agentrig-kit critic` BEFORE clothing or secondary details:
  - Zero disconnected floating parts.
  - Zero inverted tails, vertical wings, or buried limbs.
  - Midline parts stay at `y = 0` with `mirror_y: false`; paired `_L` parts use `+Y` with `mirror_y: true` (never double-mirror `_L` and `_R`).
- If Stage-2 audit fails, invoke the surgical repair loop (`verify/improve/surgical_repair.py`) automatically rather than hand-patching individual assets.

## Stage 3 — Covering Mesh & Sculpting (`blueprint.yml` -> `mesh.glb` -> `agentrig-kit graft`)
- Layer sculpted armor, clothing, anatomy, fur, or mechanical paneling over the Stage-2 structural skeleton using `loft`, `lathe`, `sweep`, `bevel_box`, `capsule`, `sphere`, and `cone`.
- Enforce silhouette readability from all 4 cardinal views + three-quarter hero angle.

## Stage 4 — Skin, Tone & PBR Material Contrast
- Use at least 3 contrasting PBR material classes (e.g., matte fabric/fur roughness `0.78–0.92`, satin painted wood/skin `0.55–0.72`, metallic steel/brass `metallic >= 0.72, roughness 0.25–0.42`).
- Bake or assign clean UV maps (`TEXCOORD_0`) and procedural micro-detail maps so surfaces never read as flat untextured plastic.

## Stage 5 — Multi-View Visual Verification & Targeted Repair (`stage_comparison.json`)
- Run deterministic gates FIRST: `verify/scene_precheck.py` (GLB structure, bounds, UVs, official Khronos `glTF-Validator`) and `verify/image_metrics.py` (`SSIM`, `PSNR`, `CIE76 Lab ΔE`, silhouette `IoU`).
- Then grade multi-view renders against Stage-1 `saved_points` using `verify/improve/reward_models.py` (NVIDIA NIM Cosmos Reason binary visual-physics rubric + optional local GPU `HPSv2`).
- Fold distilled, theme-agnostic rules back into `skills/state.yml` via `verify/improve/skill_state.py`.
