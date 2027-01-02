# AgentRig Skill Auto-Notebook

- **Run:** 27
- **Last stage:** promote
- **Benchmark attempts:** 12 (best score: 81/100)

## Proven Recipe Winners
- `goblin/v1`: `base` (score `7`)
- `medussa_head/v1`: `base` (score `11`)
- `medussa_head/v2`: `pbr_crisp_cavity` (score `7`)
- `oak_tree/v1`: `base` (score `12`)
- `unicorn/v1`: `base` (score `7`)
- `wizard/v1`: `base` (score `7`)

## Proven Sweep Axes
- `reconstruct=agentrig_kit_reconstruct`
- `grid_res=108`
- `taubin_passes=0`
- `uv_front_sharpness=0.94`
- `relief_scale=0.072`
- `normal_strength=3.2`
- `ao_floor=0.35`
- `contrast_boost=1.09`
- `roughness_factor=0.52`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **27** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 1 | 91.5/100 | 0/1 | `goblin/v1`, `wizard/v1` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `creature` | skinned/rigid | — | 91.0 | — | — | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | rigid | 1 | 91.0/100 | 0/17 | `medussa_head/v1`, `medussa_head/v2`, `oak_tree/v1` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | skinned | 1 | 89.5/100 | 0/1 | `unicorn/v1` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Materials, PBR Contrast & Surface Detail:**
  - Avoid part 'bough_right' failed visual check — Refine 'bough_right' proportions, silhouette, or seam attachment
  - Avoid part 'leaf_canopy_2' failed visual check — Refine 'leaf_canopy_2' proportions, silhouette, or seam attachment
- **General Multi-Part Geometry:**
  - Stage failure for Ganesha: user-provided reference_image could not be loaded (url): unsupported or non-image payload
  - (leaf_canopy_10-type part) Proactively include: visibly misaligned/distorted

### Learned 3D Priors (Archive: `references/evolved_field_log.md`)
- **5 distilled GLB(s)** (`Goblin`, `Wizard`, `Oak Tree`, `Unicorn`; best `91.5/100`, TripoSR `fg=0.85, mc=256`) — retrieved automatically by `skill_3d_memory.py` and MCP.

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [medussa_head/v2 neural_sculpt_bounds] missing for 100/100: visibly misaligned/distorted; part 'neural_sculpt_bounds' failed visual check -> Refine 'neural_sculpt_bounds'
- [oak_tree/v1 bough_front] missing for 100/100: visibly misaligned/distorted; part 'bough_front' failed visual check -> Refine 'bough_front' proportions, silhouette
- [oak_tree/v1 leaf_canopy_1] part 'leaf_canopy_1' failed visual check -> Refine 'leaf_canopy_1' proportions, silhouette, or seam attachment
- [creature] Failure lesson: Stage failure for Ganesha: user-provided reference_image could not be loaded (url): unsupported or non-image payload
- [unicorn/v1 neural_sculpt_bounds] part 'neural_sculpt_bounds' failed visual check -> Refine 'neural_sculpt_bounds' proportions, silhouette, or seam attachment

- **<8B MCP & Routing Telemetry:** 4 tool(s) tuned, 3 UCB routing context(s) active (details in `references/evolved_field_log.md`).
