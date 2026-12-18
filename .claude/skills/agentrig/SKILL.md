---
name: agentrig
description: 100% local GPU/CPU 3D asset authoring, rigging, PBR/LOD baking, auto-rigging, and multi-metric verification skill (BoneDry + Rust `agentrig-kit` + headless Blender + Open Agent Skills behavioral evals).
---

# AgentRig — 3D Asset Creation, Rigging & Verification Skill

AgentRig builds verified, game-ready `.glb` 3D assets using **100% local GPU/CPU pipelines** (no paid hosted 3D APIs). Keep this core skill focused on 3D authoring & verification; use the composable **`agentrig-video`** sub-skill (`docs/agentrig-video/SKILL.md`) for 2D/3D video production.

> **Progressive Disclosure References** (load only when needed):
> - [5-Stage Studio Asset Creation & Verification](references/five_stage_workflow.md)
> - [Sculpting Primitives, Euler XYZ Laws & Engine Traps](references/sculpting_and_euler_laws.md)
> - [Local GPU/CPU 3D, Blender PBR/LOD/Auto-Rig & Behavioral Evals](references/local_3d_blender_and_evals.md)
> - [NVIDIA NIM Routing Guide](../../../docs/agentrig/NIM_GUIDE.md)

---

## Crisp Assets, Not Blobs (Hard Law)

Assets ship into a game engine. The acceptance bar: **survive a 2m close-up (camera at 1.5m height) in three.js with an environment map.** Evaluate every recipe at that distance before promoting — a smooth mass that only reads from far away fails, whatever its judge score.

1. **No single-primitive torsos.** Never put a hero's torso on one unbroken `lathe`/`sphere` blob. Express the torso as a segmented stack (allowed segment names: `pelvis`, `waist`, `abdomen`, `spine`, `ribcage`, `chest`) — each segment a distinct mesh with its own material (registry: `no_single_primitive_torso_heroes`).
2. **Hero part-count floors:** hero biped >= 55 parts (biped/v3 proved 81), hero quadruped >= 40, cat/dragon/other heroes >= 35. Below the floor it is a blob, not a stylization.
3. **3+ silhouette layers at 25% zoom.** The outline must show a crown/head break, a shoulder/hip break, a hem/waist break. Concrete test: render at 25%, trace the outline, count inflection clusters >= 3; fewer than 3 means add geometry, not paint.
4. **3+ PBR material contrasts per asset:** at minimum one metal, one cloth/leather, one accent/precious, resolved through the `verify/materials.yml` groups `forged_metal`, `cloth_hair`/`leather_wood`, `precious_metal` (+ `modern_flat` base). One material across the whole body is a defect.
5. **Render/texture hard minimums** (registry `texture_bake_minimum_512`, `render_supersample_minimum_1280_aniso8_env`): texture bakes >= 512px; final renders >= 1280px wide with 2x supersampling, anisotropy 8, and `scene.environment` always set. 256px bakes and 960px renders are below spec and cannot pass.
6. **Blob-guard judge question** (add to every manifest; discriminative and answerable per the judging rules — counts and presence claims, never "is this good?"):

   > "Count the distinct surface details (plates, straps, folds, buckles) visible on the torso in view 2. Answer with a number: 4 or more for a real asset, 0-2 for a blob."

---

## Core Architecture (5-Stage Studio Asset Creation & Verification Pipeline)

### Designer-Grade Claude Code Playbook
Follow the 5-stage contract below for any complex brief; see [references/five_stage_workflow.md](references/five_stage_workflow.md) for the full design checklist.

Every new 3D asset follows a strict 5-stage contract before promotion:
1. **Stage 1 — Vision & Understanding (`design_spec.yml`):** Lock silhouette cues, `bounds_target`, `structural_parts`, `skin_and_tone` PBR contrast, `anti_patterns`, and 4+ multi-view `saved_points`.
2. **Stage 2 — Skeleton & Structural Blocking (`skeleton_blueprint.yml`):** Build the bare structural skeleton/chassis first and pass structural audit + `agentrig-kit critic` (zero floating parts, zero inverted tails/wings, `Z = 0` grounding). Repair failures via `verify/improve/surgical_repair.py`.
3. **Stage 3 — Covering Mesh & Sculpting (`blueprint.yml` -> `mesh.glb`):** Layer sculpted anatomy, armor, or mechanical geometry over the Stage-2 skeleton via `agentrig-kit sculpt` and `agentrig-kit graft` onto BoneDry rigs.
4. **Stage 4 — Skin, Tone & PBR Contrast:** Combine >= 3 distinct PBR material classes (matte/satin/metallic), clean `TEXCOORD_0` UVs, and optional headless Blender Cycles PBR texture baking.
5. **Stage 5 — Multi-View Comparison (`stage_comparison.json`):** Gate deterministically with `verify/scene_precheck.py` (Khronos `glTF-Validator`) and `verify/image_metrics.py` (`SSIM`, `PSNR`, `Lab ΔE`, `IoU`), then score with `verify/improve/reward_models.py` (Cosmos Reason + optional local GPU `HPSv2`).

---

## Authoring Paid-Asset Quality 3D Models (Any AI Model)

1. **Law 1 — Silhouette First:** Every hero asset must be unmistakably recognizable from front, side, back, and three-quarter silhouettes before adding micro-detail.
2. **Law 2 — Sculpted Crispness, Never Blobs (`crease_deg: 35–55`):** Use multi-station `loft`, `lathe` (strictly radial solids), `extrude_poly` (flat wings/fin blades/heraldry), `sweep`, and `bevel_box` with organic taper (`subdiv_levels: 1..2`, `smooth_passes: 2..3`) and `crease_deg: 35–55` on hard or faceted edges. Remember `meshkit.cone(..., h, at=(x,y,z))` anchors at vertical **midpoint** (`[z-h/2..z+h/2]`); use `loft` from `z=0.0` for directional trunks, branches, poles, and wing spars anchored at one end.
3. **Law 3 — Strict Grounding (`Z = 0`):** Feet, hooves, wheels, or plinths rest cleanly at `ground_z = 0.0` (`±0.015m`). Do not put `look_at()` on quadruped `idle` clips (keep forehooves planted).
4. **Law 4 — Symmetry & Attachment Connectivity (`attach_to`):** Paired `_L` parts sit at `at[1] > 0` with `mirror_y: true` (never also emit `_R`). Midline (`y = 0`) parts always keep `mirror_y: false`. Every child part must declare `attach_to: <parent>` and overlap its parent by `5–10%` (`gap <= 0.004m`, zero floating sub-components under `agentrig-kit critic`).
5. **Law 5 — Crisp `512px+` PBR Contrast:** Generate high-detail `512px+` PBR maps (`mesh_tex_size: 512`, `tex_size >= 512` — never blurry `<=256px` textures). Pair matte/textured surfaces (`roughness 0.72–0.92`, planar UVs on water/floors to avoid radial stretch) with `stitched_leather` / `scales_chitin` wing membranes (NEVER `woven_cloth` plaid on creature wings) and metallic hardware (`metallic >= 0.72, roughness 0.25–0.42`).
6. **Law 6 — Skeleton-First Structural Blocking & Exact Euler XYZ Direction Laws:** All cylindrical/tapered primitives (`capsule`, `cone`, `cylinder`, `loft`, `lathe`) extend along local `+Z`:
   - Upright (`+Z`): `[0.0, 0.0, 0.0]` | Down (`-Z`): `[0.0, 180.0, 0.0]` | Vertical legs (`thigh`, `shin`, `leg`) **LOCK** at `[0.0, 0.0, 0.0]` (`±15°`, NEVER `[0.0, 90.0, 0.0]`!)
   - Forward (`+X`): `[0.0, 90.0, 0.0]` (up-forward neck: `[0.0, 55.0, 0.0]`) | Backward tail (`-X`): `[0.0, -90.0, 0.0]`
   - Left wing/arm (`+Y`, `_L` + `mirror_y: true`): `[-90.0, 0.0, 0.0]` | Right asymmetric (`-Y`): `[90.0, 0.0, 0.0]`
   - See [references/sculpting_and_euler_laws.md](references/sculpting_and_euler_laws.md) for angled poses, valid BoneDry `.bd` ops, and socket math.

---

## Rust Companion (`agentrig-kit`) & Local GPU/CPU Pipeline

- **Local Compute Routing (`verify/improve/local_gen3d.py`):** Probes CUDA/MPS/CPU, Blender, Khronos `gltf-validator`, and local open-weight 3D generators (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, `TripoSR`, `MeshAnything`); falls back cleanly to local CPU Blender + BoneDry + `agentrig-kit`.
- **Headless Blender PBR/LOD/Auto-Rig (`verify/blender_asset_pipeline.py`) & MCP (`verify/blender_mcp_bridge.py`):**
  - Enforces explicit **triangle budget** decimation (`LOD0`, `LOD1`, `LOD2`), Smart-UV unwrapping, and Cycles PBR baking.
  - **Local Auto-Rigging (`--auto-rig`):** Uses local GPU **UniRig** when installed, or **morphology-aware medial-axis skeleton fitting** (`Mixamo` humanoid, `quadruped`, `winged_biped`, `mechanical_prop`, with T-pose/A-pose detection and guaranteed non-zero skinned/rigid joint weights + BVH/idle animation).
- **Deterministic Pre-Check & Multi-Signal Judging:**
  - `verify/scene_precheck.py` (programmatic GLB checks + official **Khronos `glTF-Validator`**)
  - `verify/image_metrics.py` (`SSIM`, `PSNR`, `CIE76 Lab ΔE`, `IoU`)
  - `verify/improve/reward_models.py` (**Cosmos Reason** binary visual-physics rubric + optional local GPU **HPSv2**) + UV/budget anti-inflation scoring in `verify/improve/run_improve.py`.
- **Behavioral Skill Evals & `/hillclimb` (`verify/improve/skill_eval.py`):**
  - Evaluates `SKILL.md` against `docs/agentrig/evals/evals.json` (static contract + behavioral rollouts + blind A/B grading), updates the Pareto frontier, and auto-retracts regressions.

## Running Verification

```bash
python3 verify/run_pipeline.py --recipe biped/v8 --out out/biped_v8
python3 verify/scene_precheck.py docs/assets/models/biped_v8.glb
python3 verify/improve/skill_eval.py --self-test
python3 verify/improve/skill_eval.py hillclimb --skill docs/agentrig/SKILL.md --evals docs/agentrig/evals/evals.json
```

---

<!-- AGENTRIG_SKILL_EVOLVED:START -->
## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **31** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `architecture` | rigid | 1 | 85.0/100 | 0/10 | `castle/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `biped` | skinned | 8 | 95.0/100 | 0/51 | `biped/v10`, `biped/v11`, `biped/v12` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `creature` | skinned/rigid | — | — | — | — | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 95.0/100 | 0/63 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | skinned | 5 | 95.0/100 | 0/80 | `cat/v1`, `cat/v2`, `cat/v3` | Verified `skinned` rig pipeline with 5 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - Ensure skeleton: Does the side profile show chassis frame bottom at ~0.40-0.55m, body shell bottom at ~0.65m, front wheels centered under hood (~+3.7m) and rear wheels inside rear
  - Ensure skin_tone: Does the render show high-chroma school bus yellow (RGB ~0.95,0.72,0.07) on body/hood/roof, matte black rubber tires/bumpers (RGB ~0.12)
- **Torso, Outerwear & Layering:**
  - (torso_body-type part) Avoid slightly elongated and blocky proportions — taper torso slightly and refine waistline
  - Chassis/body floating with no visible ground clearance (chassis bottom >=0.40m, body bottom >=0.65m)
- **Limbs, Joints & Footwear:**
  - (hind_thigh_L-type part) Proactively include: length and muscle volume; hind legs are stubby and blocky, reducing clearance -> lengthen and refine hind leg segments to lift body
  - (front_paw_L-type part) Proactively include: toe separation and paw pad detail
- **Held Props, Sockets & Attachments:**
  - (helmet_nasal-type part) Proactively include: Defined nasal guard protrusion
  - (hip_scabbard_chape-type part) Proactively include: metal tip geometry; scabbard tip is blunt and lacks a metal chape -> add tapered metal tip geometry
- **Materials, PBR Contrast & Surface Detail:**
  - (horn_main_L-type part) Proactively include: surface texture and base blending
  - High-chroma school bus yellow body (roughness ~0.35) vs matte black rubber tires/bumpers (roughness ~0.85) vs dark charcoal steel grille/chassis/hubs (metallic ~0.7) vs cool
- **Rigging, Grounding & Silhouette Hygiene:**
  - (front_leg_upper_L-type part) Avoid legs appear somewhat stiff and cylindrical — add subtle muscle definition and joint articulation
  - Stage failure for School bus: stage-2 bare skeleton failed review for 'School bus' after 4 attempt(s): stage-2 skeleton vision review failed: side_profile_layout: In side profile
- **General Multi-Part Geometry:**
  - Wheels modeled as beveled_box or wrong rotation (must be lathe rot=[-90,0,0] or capsule axis=y)
  - Previous attempt for School bus scored 35.0/100 and looked like 'A low-poly, blocky school bus' instead of School bus — rebuild core silhouette proportions, posture

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [creature] Failure lesson: Fix missed mesh requirement: Does the front view show a wide horizontal grille with slats at lower tier (Z=0.75..1.35m)
- [creature] Stage-5 silhouette watch-out: Does the front 3/4 view show a clear protruding hood (+3.85..+5.2m) stepping down from an upright windshield at +3.9m
- [creature] Stage-5 skeleton watch-out: Does the side profile show chassis frame bottom at ~0.40-0.55m, body shell bottom at ~0.65m
- [creature] Stage-5 skin_tone watch-out: Does the render show high-chroma school bus yellow (RGB ~0.95,0.72,0.07) on body/hood/roof, matte black rubber tires/bumpers (RGB ~0.12)
- [creature] Failure lesson: Stage failure for School bus: stage-2 bare skeleton failed review for 'School bus' after 4 attempt(s): stage-2 skeleton vision review failed
<!-- AGENTRIG_SKILL_EVOLVED:END -->
