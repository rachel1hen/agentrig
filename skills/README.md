# AgentRig Skill Auto-Notebook

- **Run:** 26
- **Last stage:** castle
- **Benchmark attempts:** 22 (best score: 0/100)

## Proven Recipe Winners
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `biped/v7`: `base` (score `6`)
- `cat/v1`: `base` (score `4`)
- `cat/v2`: `base` (score `4`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-nano-omni-30b_1` (score `3`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v2`: `base` (score `6`)
- `quadruped/v3`: `base` (score `6`)
- `quadruped/v4`: `base` (score `6`)
- `witch/v1`: `base` (score `2`)

## Proven Sweep Axes
- `greatsword_scale=0.85`
- `cape_width=0.58`
- `cape_width=0.9`
- `mesh rewrite by nvidia/nemotron-3-ultra-550b-a55b`
- `mesh rewrite by minimaxai/minimax-m3.1-flash`
- `mesh rewrite by nvidia/nemotron-3.5-lightning-30b-a3b`
- `idle_breathe=0.3`
- `idle_breathe=0.4`
- `cape_length=0.94`
- `mesh rewrite by nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **26** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/29 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 86.0/100 | 0/31 | `cat/v1`, `cat/v2`, `dog/v1` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (neck_col-type part) Proactively include: Defined collar separation between helmet and torso
  - (helmet_visor-type part) Avoid visor reads as a flat dark band rather than articulated geometry — add subtle bevel or slit depth to visor
- **Torso, Outerwear & Layering:**
  - (tabard_back-type part) Avoid back tabard lacks cross emblem detail present on front — add faint cross or keep plain for back consistency
  - (cuirass_keel-type part) Avoid keel ridge is soft and under-defined — sharpen center keel edge on chest plate
- **Limbs, Joints & Footwear:**
  - Avoid uniform cylindrical stick legs with no joint definition, muscle mass, or hoof geometry — add distinct thigh/shin segments with joint bends and modeled hooves
  - Asset slightly off ground: min_z=-0.012m vs ground_z=0.000m. -> Adjust foot/base Z by +0.012m
- **Held Props, Sockets & Attachments:**
  - (sword-type part) Avoid blade is a flat white slab with no hilt crossguard detail — add crossguard and slight blade taper
  - Avoid shield boss is a flat white circle without radial depth — bevel boss and add rim thickness
- **Materials, PBR Contrast & Surface Detail:**
  - (torso_mail-type part) Proactively include: chain-link surface detail under plate
  - (helmet_brow_band-type part) Proactively include: metal edge highlight or rivet detail
- **Rigging, Grounding & Silhouette Hygiene:**
  - (thigh_FR-type part) Proactively include: muscle mass and joint definition
  - (knight-type part) Proactively include: tighter joint definition at elbows and knees
- **General Multi-Part Geometry:**
  - Mesh 'front_toe_pad_R' has 80/1280 (6.2%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Mesh 'chest_fluff' has 464/8960 (5.2%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [biped/v7 gorget_ring] missing for 100/100: Clear neck ring geometry separating head and torso.
- [biped/v7 tabard_back] back tabard lacks cross emblem detail present on front -> add faint cross or keep plain for back consistency
- [biped/v7 cuirass_keel] keel ridge is soft and under-defined -> sharpen center keel edge on chest plate
- [biped/v7 sword] blade is a flat white slab with no hilt crossguard detail -> add crossguard and slight blade taper
- engine rejected the script: eval failed rc=1: error: undefined variable 'part_tower1_shaft'
