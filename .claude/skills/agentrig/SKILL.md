---
name: agentrig
description: 100% local GPU/CPU 3D asset authoring, rigging, PBR/LOD baking, auto-rigging, and multi-metric verification skill (Direct-Mesh / Rust `agentrig-kit` + BoneDry + headless Blender + Open Agent Skills behavioral evals).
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

1. **No single-primitive torsos.** Never put a hero's torso on one unbroken `lathe`/`sphere` blob. Express character torsos as segmented anatomy (`pelvis`, `waist`, `abdomen`, `spine`, `ribcage`, `chest`), vehicles as sculpted layered coachwork, and trees as organic multi-fork `botanical_branch` + `leaf_spray` crowns.
2. **Rich multi-part density:** hero characters >= 35–55 parts, hero props/vehicles >= 15–30 sculpted parts, and botanical trees >= 14+ bough & leaf-spray clusters. Never ship boxes/cylinders/sphere blobs for real-world organics, cars, or trees.
3. **3+ silhouette layers at 25% zoom** and **>= 3 distinct PBR material contrasts** (`ceramic_gloss` clearcoat, `forged_steel`, `matte_rubber`, `stitched_leather`, `tree_bark`, `foliage_leaf`, `carved_stone`). One flat material across an asset is a defect.
4. **Render/texture minimums:** texture bakes `>= 512px` (`mesh_tex_size: 512`, never blurry `<=256px`); studio renders `>= 1280px` with `scene.environment` set and supersampling.
5. **Blob-guard judge question:** Add discriminative count/presence checks (e.g., `"Count distinct surface details (plates, folds, trim, leaf veins, vents) visible in view 2: 4+ for real geometry, 0-2 for a blob."`).

---

## Core Architecture (5-Stage Pipeline: Direct-Mesh & Skinned Rig)

### Designer-Grade Claude Code Playbook
Follow the 5-stage contract below; see [references/five_stage_workflow.md](references/five_stage_workflow.md) for full details:

1. **Stage 1 — Reasoning Vision & Spec (`design_spec.yml`):** Route to the largest reasoning model (`_rank_reasoning_models`) to lock silhouette cues, real-world `bounds_target`, coordinate proportions, `structural_parts`, `skin_and_tone` PBR contrast, and 4+ multi-view `saved_points`.
2. **Stage 2 — Coordinate Skeleton & Vision-Critic Loop (`skeleton_blueprint.yml`):** Reasoning model authors exact 3D skeleton/chassis/trunk coordinates first (`pipeline_mode: direct_mesh` skips BoneDry completely for sculpted vehicles, props, and botanical assets; BoneDry + `agentrig-kit graft` runs only for skinned animated rigs). Validate with `surgical_repair.py` + `agentrig-kit critic`, then run **`vision_improve_blueprint_with_critic`** so Vision + Critic refine coordinates visually before detailing.
3. **Stage 3 — High-Poly 8k Sculpting (`blueprint.yml` -> `mesh.glb`):** Layer sculpted anatomy, automotive coachwork (`loft`, `lathe`, `extrude_poly`, `bevel_box`), or organic vegetation (`botanical_branch`, `leaf_spray`) with Loop `subdiv_levels: 1..2` + Taubin `smooth_passes: 2..3`. Export smooth high-detail meshes directly via `direct_mesh` or graft onto skinned rigs via `agentrig-kit graft`.
4. **Stage 4 — Smooth Clearcoat, Veined Foliage & PBR Contrast:** Combine `>= 3` PBR classes with `TEXCOORD_0` UVs. Use smooth zero-ripple `ceramic_gloss` clearcoat on vehicles, fluted `tree_bark` + double-sided veined `foliage_leaf` on trees, and `stitched_leather` / `scales_chitin` on creature wings (NEVER `woven_cloth` plaid).
5. **Stage 5 — Multi-View Comparison (`stage_comparison.json`):** Gate with `verify/scene_precheck.py` (Khronos `glTF-Validator`) and `verify/image_metrics.py` (`SSIM`, `PSNR`, `Lab ΔE`, `IoU`), then score with `verify/improve/reward_models.py` (Cosmos Reason + optional local GPU `HPSv2`).

---

## Authoring Paid-Asset Quality 3D Models (8k Smoothness, Botanical & Euler Laws)

1. **Law 1 — Silhouette First:** Every hero asset must read clearly from front (`+X`), side (`+Y`), back (`-X`), and 3/4 turnaround silhouettes.
2. **Law 2 — 8k Smoothness vs Hard Edge Creasing (`crease_deg`):** On smooth 8k curves, vehicles, and organic forms, keep `segments: 24..36`, `subdiv_levels: 1..2`, `smooth_passes: 2..3`, and **omit low `crease_deg`** so curved silhouettes look mirror-smooth without faceting. Reserve `crease_deg: 35–55` strictly for hard armor plates, bevels, and architecture.
3. **Law 3 — Real-World Botanical Trees:** Build trees ONLY with `botanical_branch` (flared roots, fluted spline boughs, recursive forks) and `leaf_spray` (clustered 3D twigs + hundreds of curved veined leaves). Never emit `box`/`beveled_box`/`capsule` trunks or sphere/cone canopies; filter out voxel/minecraft/clipart refs.
4. **Law 4 — Grounding & Symmetry (`attach_to`):** Feet, hooves, tires, or root collars rest at `ground_z = 0.0` (`±0.015m`). Paired `_L` parts sit at `at[1] > 0` with `mirror_y: true` (never also emit `_R`). Midline (`y = 0`) parts keep `mirror_y: false`. Every child declares `attach_to: <parent>` with `5–10%` overlap (`gap <= 0.004m`, zero floating parts under `agentrig-kit critic`).
5. **Law 5 — Crisp `512px+` PBR Textures:** Bake `512px+` PBR maps (`mesh_tex_size: 512`). Pair `ceramic_gloss` clearcoat (vehicles), `tree_bark` + `foliage_leaf`, `stitched_leather` / `scales_chitin` wing membranes, and metallic hardware (`metallic >= 0.72`).
6. **Law 6 — Skeleton-First Structural Blocking & Exact Euler XYZ Direction Laws:** All tubular/tapered primitives extend along local `+Z`:
   - Up (`+Z`): `[0.0, 0.0, 0.0]` | Down (`-Z`): `[0.0, 180.0, 0.0]` | Vertical legs **LOCK** at `[0.0, 0.0, 0.0]` (`±15°`, NEVER `[0.0, 90.0, 0.0]`)
   - Forward (`+X`): `[0.0, 90.0, 0.0]` (up-forward neck: `[0.0, 55.0, 0.0]`) | Backward tail (`-X`): `[0.0, -90.0, 0.0]`
   - Left (`+Y`, `_L` + `mirror_y: true`): `[-90.0, 0.0, 0.0]` | Right asymmetric (`-Y`): `[90.0, 0.0, 0.0]`
   - See [references/sculpting_and_euler_laws.md](references/sculpting_and_euler_laws.md) for primitive params, sockets, and `.bd` ops.

---

## Rust Companion (`agentrig-kit`) & Local GPU/CPU Pipeline

- **Local Compute Routing (`verify/improve/local_gen3d.py`):** Probes CUDA/MPS/CPU, Blender, Khronos `gltf-validator`, and local open-weight 3D generators (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, `TripoSR`, `MeshAnything`); falls back cleanly to local CPU Blender + `agentrig-kit` (+ BoneDry when skinning is required).
- **Headless Blender PBR/LOD/Auto-Rig (`verify/blender_asset_pipeline.py`) & MCP (`verify/blender_mcp_bridge.py`):** Enforces explicit **triangle budget** decimation (`LOD0`, `LOD1`, `LOD2`), Smart-UV unwrapping, Cycles PBR baking, and **local auto-rigging (`--auto-rig`)** via GPU **UniRig** or morphology-aware medial-axis skeleton fitting (`Mixamo` humanoid, `quadruped`, `winged_biped`, `mechanical_prop`).
- **Deterministic Pre-Check, Visual Rewards & `/hillclimb`:** Gate with `verify/scene_precheck.py` (Khronos **glTF-Validator**) and `verify/image_metrics.py`, score with `verify/improve/reward_models.py` (**Cosmos Reason** + **HPSv2**), and keep `SKILL.md` regressions blocked via `verify/improve/skill_eval.py` against `docs/agentrig/evals/evals.json` and `references/`.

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
| `prop_creature` | skinned | 1 | 95.0/100 | 0/63 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | skinned | 5 | 95.0/100 | 0/80 | `cat/v1`, `cat/v2`, `cat/v3` | Verified `skinned` rig pipeline with 5 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (horn_brow_L-type part) Proactively include: better integration with head
  - (neck_loft-type part) Proactively include: smoother transition to head
- **Torso, Outerwear & Layering:**
  - (torso_body-type part) Proactively include: subtle waist taper and feline muscle definition; slightly elongated and blocky torso reduces feline grace -> taper torso slightly
  - (torso_body-type part) Avoid slightly elongated and blocky proportions — taper torso slightly and refine waistline
- **Limbs, Joints & Footwear:**
  - (hind_thigh_L-type part) Proactively include: length and muscle volume; hind legs are stubby and blocky, reducing clearance -> lengthen and refine hind leg segments to lift body
  - (front_paw_L-type part) Proactively include: toe separation and paw pad detail
- **Held Props, Sockets & Attachments:**
  - (helmet_nasal-type part) Proactively include: Defined nasal guard protrusion
  - (hip_scabbard_chape-type part) Proactively include: metal tip geometry; scabbard tip is blunt and lacks a metal chape -> add tapered metal tip geometry
- **Materials, PBR Contrast & Surface Detail:**
  - (eye_emerald_L-type part) Proactively include: subtle iris texture variation
  - (horn_main_L-type part) Proactively include: surface texture and base blending
- **Rigging, Grounding & Silhouette Hygiene:**
  - (castle_main-type part) Proactively include: crisp crenellation geometry and stone wear details; tower crenellations read as soft rounded bumps rather than sharp battlements in
  - (front_leg_upper_L-type part) Avoid legs appear somewhat stiff and cylindrical — add subtle muscle definition and joint articulation
- **General Multi-Part Geometry:**
  - (wing_finger_4_L-type part) Proactively include: segment detail
  - Mesh 'hoof_BR' has 40/160 (25.0%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [cat/v6 head_cranium] missing for 100/100: cheekbone definition and less spherical top; cranium is somewhat rounded and lacks distinct cheekbone structure -> refine zygomatic arch
- [cat/v6 ear_inner_L] missing for 100/100: pink inner ear coloration and depth
- [cat/v6 torso_body] slightly elongated and blocky proportions -> taper torso slightly and refine waistline
- [cat/v6 front_leg_upper_L] legs appear somewhat stiff and cylindrical -> add subtle muscle definition and joint articulation
- [cat/v6 head_cranium] head shape is slightly too rounded -> refine cranium to better match feline anatomy
<!-- AGENTRIG_SKILL_EVOLVED:END -->
