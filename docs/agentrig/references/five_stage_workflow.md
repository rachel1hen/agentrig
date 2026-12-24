# AgentRig Reference — 5-Stage Studio Asset Creation & Verification

Use this deep reference when authoring or debugging any new 3D asset end-to-end.

## Stage 1 — Reasoning Vision & Understanding (`design_spec.yml`)
- Route Stage 1 to the largest available reasoning model (`_rank_reasoning_models`) so coordinate reasoning and silhouette analysis drive the blueprint from the start.
- Deconstruct the prompt into explicit `visual_understanding`: silhouette cues, real-world proportion bounds (`bounds_target`), skeletal/botanical/chassis hierarchy (`structural_parts`), material & PBR contrast notes (`skin_and_tone`), `anti_patterns`, and `saved_points` (4+ verifiable multi-view yes/no assertions).
- Reference image fetching (`verify/improve/ref_image.py`) excludes voxel/minecraft/clipart/vector/cartoon decoys when building realistic vehicles, creatures, or botanical trees.
- Never jump straight to geometry without locking proportions and ground contact (`ground_z: 0.0`).

## Stage 2 — Micro-Zone Spatial Assembly & Vision+Critic Loop (`skeleton_blueprint.yml` + `skeleton_audit.json`)
- **Universal Landmark-Bounded Micro-Zones (`verify/improve/assembly_line.py`):** Instead of asking smaller models to emit an entire multi-part asset monotonically, `plan_assembly_stations()` splits **every asset type** into focused spatial zones (6 car coachwork/wheel zones, 4 utility vehicle zones, 3 dynamic craft zones, 4–5 biped/seated/quadruped anatomical zones, 3 tree zones, 4 architectural tiers, or 3 Stage-1 `bounds_m`-scaled prop tiers). `_station_landmark_guidance()` routes Stage-1 `skeleton_landmarks` into each worker by keyword hints + Z-band overlap before `assemble_stations()` welds passing parts onto deterministic sockets.
- Author clean structural coordinates first (spine/pelvis/limbs/head for creatures; undertray/wheels/body_shell for vehicles; flared `roots_and_trunk` + `primary_boughs_and_twigs` for trees).
- Run `audit_blueprint_structure` + deterministic `verify/improve/surgical_repair.py` + Rust `agentrig-kit critic` BEFORE detailing:
  - Zero disconnected floating parts (detached upper tree clusters lower onto grounded trunks rather than lifting roots off `Z=0`).
  - Zero inverted tails, vertical wings, ground-scraping truck frames, or off-axis one-sided vehicle body lofts when wheels straddle `X=0`.
  - Midline parts stay at `y = 0` with `mirror_y: false`; paired `_L` parts use `+Y` with `mirror_y: true`.
- Run **`vision_improve_blueprint_with_critic`**: renders turnaround views and invokes a Vision model alongside `agentrig-kit critic` to refine coordinate placement iteratively before Stage 3/4 promotion.

## Stage 3 — Covering Mesh, 8k Smoothing & Export Modes (`pipeline_mode: direct_mesh` vs Skinned Graft)
- Layer high-detail geometry using `loft`, `lathe`, `extrude_poly`, `beveled_box`, `botanical_branch`, `leaf_spray`, `capsule`, `sphere`, `cone`, and `torus`.
- **Default `8k` Smooth Quality (`tri_budget: 8000`):** Every new scaffolded asset defaults to `8000` triangles (`poly_budget: 8k`) unless `lowpoly`/`low-poly` is explicitly requested in the name or brief. `_boost_organic_8k_smoothness` enforces `segments: 24..36`, Loop subdivision (`subdiv_levels: 1..2`), and volume-preserving Taubin smoothing (`smooth_passes: 2..3`) with zero harsh low-angle faceting.
- **Direct-Mesh Mode (`pipeline_mode: direct_mesh`):** For static props, vehicles, architecture, and botanical trees, `run_pipeline.py` exports `mesh.glb` (plus `.godot.glb`, `.unity.glb`, `.ue.glb`, minimal `idle` node clip) straight from `agentrig-kit sculpt` without invoking BoneDry, eliminating BoneDry box/cylinder simplification. Reserve BoneDry + `agentrig-kit graft` for skinned articulated character/creature rigs.

## Stage 4 — Skin, Tone & PBR Material Contrast
- Use at least 3 contrasting PBR material classes with crisp `>= 512px` procedural maps and clean `TEXCOORD_0` UVs:
  - Vehicles: smooth zero-ripple `ceramic_gloss` clearcoat paint (`metallic: 0`, low roughness, flat clearcoat heightfield), `forged_steel` rims/brake hardware, tinted `ceramic_gloss` glazing, `matte_rubber` tires.
  - Botanical Trees: deeply furrowed `tree_bark` + double-sided veined `foliage_leaf` canopies (natural green gradient + leaf venation).
  - Creatures/Characters: `stitched_leather` or `scales_chitin` wing membranes (never plaid `woven_cloth`), matte cloth/fur, satin skin, and metallic hardware (`metallic >= 0.72`).

## Stage 5 — Multi-View Visual Verification & Targeted Repair (`stage_comparison.json`)
- Run deterministic gates FIRST: `verify/scene_precheck.py` (GLB structure, manifold/bounds checks, official Khronos `glTF-Validator`) and `verify/image_metrics.py` (`SSIM`, `PSNR`, `CIE76 Lab ΔE`, silhouette `IoU`).
- Grade multi-view renders against Stage-1 `saved_points` using `verify/improve/reward_models.py` (NVIDIA NIM Cosmos Reason binary visual-physics rubric + optional local GPU `HPSv2`) and station-targeted assembly repairs (`verify/improve/assembly_line.py`).
- Fold distilled, theme-agnostic rules back into `skills/state.yml` via `verify/improve/skill_state.py`.
