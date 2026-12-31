---
name: agentrig
description: 100% local GPU/CPU 3D asset authoring, rigging, PBR/LOD baking, auto-rigging, and multi-metric verification skill (`direct_mesh` + Rust `agentrig-kit` + headless Blender + Open Agent Skills behavioral evals).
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
2. **Stage 2 — Micro-Zone Spatial Assembly & Vision-Critic Loop (`skeleton_blueprint.yml`):** Decompose **any asset archetype** (characters, quadrupeds, trees, cars/craft, architecture, props) into parallel spatial micro-zones (`verify/improve/assembly_line.py`), injecting Stage-1 `bounds_m` + Z-band/keyword `skeleton_landmarks` into each small worker before socket welding, `surgical_repair.py`, `agentrig-kit critic`, and **`vision_improve_blueprint_with_critic`** (`pipeline_mode: direct_mesh` exports directly via `agentrig-kit` with zero BoneDry).
3. **Stage 3 — Default High-Poly 8k Sculpting (`blueprint.yml` -> `mesh.glb`):** Default every new asset to **8k smooth detail (`tri_budget: 8000`; `lowpoly` only when requested)** using sculpted `loft`, `lathe`, `extrude_poly`, `beveled_box`, `botanical_branch`, and `leaf_spray` with Loop `subdiv_levels: 1..2` + Taubin `smooth_passes: 2..3`, exported directly via `direct_mesh`.
4. **Stage 4 — Smooth Clearcoat, Veined Foliage & PBR Contrast:** Combine `>= 3` PBR classes with `TEXCOORD_0` UVs. Use smooth zero-ripple `ceramic_gloss` clearcoat on vehicles, fluted `tree_bark` + double-sided veined `foliage_leaf` on trees, and `stitched_leather` / `scales_chitin` on creature wings (NEVER `woven_cloth` plaid).
5. **Stage 5 — Multi-View & Reference Comparison (`stage_comparison.json`, `ref_vs_render.png`):** Gate with `verify/scene_precheck.py` (`glTF-Validator`), `verify/image_metrics.py` (foreground match, `SSIM`, `IoU`), 3-panel slate-matted `[REF | FRONT | 3/4]` fidelity (`fail_reference_mismatch` if subject/palette diverge; explicit `--reference-image` URLs must resolve), and `verify/improve/reward_models.py`.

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
   - See [references/sculpting_and_euler_laws.md](references/sculpting_and_euler_laws.md) for blueprint primitive params and socket rules.

---

## Rust Companion (`agentrig-kit`) & Local GPU/CPU Pipeline

- **Local Compute Routing & Neural Mesh Preservation (`verify/improve/local_gen3d.py`, `hybrid_front.py`):** Probes CUDA/MPS/CPU, Blender, `gltf-validator`, and open-weight generators (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, `TripoSR`). Full neural sculpts (`assets/neural_full.glb`) are grounded (`Y=0`), tangent-equipped, PBR texture-baked (`512px`), flagged `preserve_source_mesh: true`, and fast-pathed to Stage 5 + `agentrig-kit critic` (`inverted_volume` & manifold checks) without procedural YAML overwrites.
- **Self-Evolving 3D Skill + MCP (`verify/improve/skill_3d_memory.py`, `verify/blender_mcp_bridge.py`, `.mcp.json`):** Extracts real GLB metric bounds, Z-slice silhouette envelopes, PBR swatches, and winning TripoSR settings into `skills/state.yml` (`distill_asset_to_skill`), and synthesizes grounded procedural 3D assets from learned priors (`query_learned_skill`, `scaffold_3d_asset`) whenever no reference image is provided.
- **Headless Blender PBR/LOD/Auto-Rig (`verify/blender_asset_pipeline.py`) & MCP (`verify/blender_mcp_bridge.py`):** Enforces explicit **triangle budget** decimation (`LOD0`, `LOD1`, `LOD2`), Smart-UV unwrapping, Cycles PBR baking, and **local auto-rigging (`--auto-rig`)** via GPU **UniRig** or morphology-aware medial-axis skeleton fitting (`Mixamo` humanoid, `quadruped`, `winged_biped`, `mechanical_prop`).
- **Deterministic Pre-Check, Visual Rewards & `/hillclimb`:** Gate with `verify/scene_precheck.py` (Khronos **glTF-Validator**) and `verify/image_metrics.py`, score with `verify/improve/reward_models.py` (**Cosmos Reason** + **HPSv2**), and keep `SKILL.md` regressions blocked via `verify/improve/skill_eval.py` against `docs/agentrig/evals/evals.json` and `references/`.

## Running Verification

```bash
python3 verify/run_pipeline.py --recipe oak_tree/v1 --out out/oak_tree_v1
python3 verify/scene_precheck.py docs/assets/models/oak_tree_v1.glb
python3 verify/improve/skill_eval.py --self-test
python3 verify/improve/skill_eval.py hillclimb --skill docs/agentrig/SKILL.md --evals docs/agentrig/evals/evals.json
```

---

<!-- AGENTRIG_SKILL_EVOLVED:START -->
## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **16** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | rigid | 1 | 88.8/100 | 0/1 | `goblin/v1`, `wizard/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `creature` | skinned/rigid | — | 91.0 | — | — | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | rigid | 1 | 82.2/100 | 0/17 | `medussa_head/v1`, `oak_tree/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 1 | 86.3/100 | 0/1 | `unicorn/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:** Seat helmets/hats/hoods cleanly over cranium with an inner rim or brim; zero skull clipping.
- **Torso, Outerwear & Layering:** Give coats, vests, cuirasses, capes, and belts real shell thickness and a clear waist break.
- **Limbs, Joints & Footwear:** Taper limbs organically around joints, keep flat grounded soles at `Z = 0`, and add crisp cuff/boot collars.
- **Held Props, Sockets & Attachments:** Mount handheld gear at positive `+Z_local` limb tail sockets with distinct grip/guard/barrel silhouettes.
- **Materials, PBR Contrast & Surface Detail:** Combine at least 3 contrasting PBR material classes (matte fabric/leather vs. satin/metallic hardware) with beveled creases.

### Learned 3D Morphological Priors (Extracted From Generated GLBs)

| Subject | Archetype | Bounds (X×Y×Z m) | Swatches | Quality | TripoSR Profile |
|---|---|---|---|---|---|
| `Goblin` | `biped` | 0.57×0.62×1.00 | #5c5d49, #444335, #6b6f50 | 91.5/100 | fg=0.85, mc=256 |
| `Wizard` | `biped` | 0.48×0.77×1.02 | #cfced0, #4f6ca1, #4b75b5 | 91.5/100 | fg=0.85, mc=256 |
| `Oak Tree` | `tree` | 4.81×4.49×3.10 | #58442c, #4a3e27, #4f4428 | 91.0/100 | fg=0.85, mc=256 |
| `Unicorn` | `quadruped` | 0.70×1.07×0.94 | #926caa, #895ea4, #b37da6 | 89.5/100 | fg=0.85, mc=256 |

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- vision judge: interior_room expected 'yes', got 'no'
- no walkable doorway connecting exterior to a >=3m interior room
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: parts[0]: missing field `primitive` at line 61 column 3
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: materials: invalid type: sequence, expected a map at line 14 column 1
<!-- AGENTRIG_SKILL_EVOLVED:END -->
