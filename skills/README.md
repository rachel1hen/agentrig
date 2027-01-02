# AgentRig Skill Auto-Notebook

- **Run:** 31
- **Last stage:** castle
- **Benchmark attempts:** 29 (best score: 96/100)

## Proven Recipe Winners
- `goblin/v1`: `base` (score `7`)
- `medussa_head/v1`: `base` (score `11`)
- `oak_tree/v1`: `base` (score `12`)
- `unicorn/v1`: `base` (score `7`)
- `wizard/v1`: `base` (score `6`)

## Proven Sweep Axes
- `reconstruct=agentrig_kit_reconstruct`
- `grid_res=108`
- `taubin_passes=0`
- `uv_front_sharpness=0.94`
- `relief_scale=0.072`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **31** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | rigid | 1 | 88.8/100 | 0/1 | `goblin/v1`, `wizard/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `creature` | skinned/rigid | — | 91.0 | — | — | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 82.2/100 | 0/17 | `medussa_head/v1`, `oak_tree/v1` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 1 | 86.3/100 | 0/1 | `unicorn/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Materials, PBR Contrast & Surface Detail:**
  - Avoid part 'neural_sculpt_bounds' failed visual check — Refine 'neural_sculpt_bounds' proportions, silhouette, or seam attachment
  - Avoid part 'bough_right' failed visual check — Refine 'bough_right' proportions, silhouette, or seam attachment

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [unicorn/v1 neural_sculpt_bounds] missing for 100/100: visibly misaligned/distorted; part 'neural_sculpt_bounds' failed visual check -> Refine 'neural_sculpt_bounds' proportions
- vision judge: not_a_flat_plate expected 'no', got 'yes'
- [oak_tree/v1 bough_front] missing for 100/100: visibly misaligned/distorted; part 'bough_front' failed visual check -> Refine 'bough_front' proportions, silhouette
- [oak_tree/v1 bough_right] part 'bough_right' failed visual check -> Refine 'bough_right' proportions, silhouette, or seam attachment
- vision judge: frames expected '12', got '8'
