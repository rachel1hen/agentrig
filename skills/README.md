# AgentRig Skill Auto-Notebook

- **Run:** 18
- **Last stage:** castle
- **Benchmark attempts:** 14 (best score: 0/100)

## Proven Recipe Winners
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `cat/v1`: `base` (score `4`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v2`: `base` (score `6`)
- `quadruped/v3`: `base` (score `6`)

## Proven Sweep Axes
- `greatsword_scale=0.85`
- `cape_width=0.58`
- `cape_width=0.9`
- `mesh rewrite by nvidia/nemotron-3-ultra-550b-a55b`
- `mesh rewrite by minimaxai/minimax-m3.1-flash`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **18** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters.; Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/24 | `dragon/v1`, `dragon/v2` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 86.0/100 | 0/24 | `cat/v1`, `quadruped/v2`, `quadruped/v3` | Verified `rigid` rig pipeline with 5 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters.; Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (helmet_crest-type part) Avoid Crest base attachment looks like a simple cylinder without a defined mount or socket detail. — Model a small crest holder or riveted base plate where the plume meets the helmet
  - (head-type part) Proactively include: facial structure under helmet and chin contour
  - (helmet_crest-type part) Proactively include: crest base integration into skull
  - (helmet_visor-type part) Proactively include: recessed eye slit depth; visor reads as flat slab lacking eye slit depth -> carve recessed eye slit and bevel lower edge
  - (helmet_visor-type part) Avoid visor reads as a flat dark band rather than articulated geometry — add slight bevel or separate visor plate
- **Torso, Outerwear & Layering:**
  - (gorget_ring-type part) Proactively include: overlap contact with neck collar
  - (neck_col-type part) Proactively include: defined collar thickness where neck meets gorget
  - (tabard_back-type part) Proactively include: center back split and drape folds; back hem hangs straight without side split or fold variation -> add center-back split and subtle drape folds
  - (waist_belt-type part) Proactively include: belt thickness and punch holes
  - (tabard_back-type part) Avoid back tabard lacks visible seam or split detail — add center back seam or slight fold
- **Limbs, Joints & Footwear:**
  - Asset slightly off ground: min_z=-0.013m vs ground_z=0.000m. -> Adjust foot/base Z by +0.013m
  - Asset slightly off ground: min_z=-0.012m vs ground_z=0.000m. -> Adjust foot/base Z by +0.012m
  - Asset lowest Z is -0.131m, expected ground_z=0.000m (off by -0.131m). -> Shift the asset/feet up by 0.131m along Z so min_z rests flush on ground_z=0.000m
  - (knight-type part) Proactively include: tighter ankle-to-greave closure and subtle weight shift in idle
  - (torso_mail-type part) Proactively include: mail link micro-detail under arm openings
- **Held Props, Sockets & Attachments:**
  - Mesh 'shield' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Floating/disconnected part 'shield' is 0.742m away from nearest body part 'thigh_L'. -> Translate 'shield' by [+0.000, +0.000, -0.742]m (or bridge it with a connector) to attach to 'thigh_L'
  - (helmet_nasal-type part) Proactively include: rounded nose guard tip
- **Materials, PBR Contrast & Surface Detail:**
  - Proactively include: Mesh 'back_paw_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'back_paw_R' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'head_cranium' has 592 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'whisker_L' has 48 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'whisker_R' has 48 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
- **General Multi-Part Geometry:**
  - Mesh 'whisker_pad_L' has 96/1728 (5.6%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Mesh 'whisker_pad_R' has 96/1728 (5.6%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Floating/disconnected part 'tail_tip' is 0.165m away from nearest body part 'haunch_loft'. -> Translate 'tail_tip' by [+0.165, +0.000, +0.000]m (or bridge it with a connector) to attach to 'haunch_loft'
  - Proactively include: Floating/disconnected part 'tail_spade' is 0.254m away from nearest body part 'torso_loft'. -> Translate 'tail_spade' by [-0.254, +0.000, +0
  - Floating/disconnected part 'tail_spade' is 0.254m away from nearest body part 'torso_loft'. -> Translate 'tail_spade' by [-0.254, +0.000, +0.000]m (or bridge it with a connector) to attach to 'torso_loft'

### Latest Distilled Field Lessons
- engine rejected the script: eval failed rc=1: error: part_cyl() requires r
- [biped/v6] promoted cape_width-0.9 (quality 86.05): cape_width=0.9
- [biped/v6 helmet_visor] missing for 100/100: recessed eye slit depth; visor reads as flat slab lacking eye slit depth -> carve recessed eye slit and bevel lower edge
- [biped/v6 cuirass_keel] missing for 100/100: pronounced center ridge extrusion; center keel is too subtle to read from front/side -> extrude keel ridge and sharpen adjacent bevels
- [biped/v6 tabard_back] missing for 100/100: center back split and drape folds; back hem hangs straight without side split or fold variation -> add center-back split and subtle drape folds
- [biped/v6 helmet_visor] visor reads as a flat dark band rather than articulated geometry -> add slight bevel or separate visor plate
- [biped/v6 tabard_back] back tabard lacks visible seam or split detail -> add center back seam or slight fold
- [biped/v6 cuirass_keel] keel ridge is subtle and could read stronger -> extrude center keel slightly more
- [cat/v1] promoted llm_r2_minimax-m3.1-flash_1 (quality 60.41): mesh rewrite by minimaxai/minimax-m3.1-flash
- [dragon/v2] promoted llm_r1_nemotron-3-ultra-550b-a5_1 (quality 61.22): mesh rewrite by nvidia/nemotron-3-ultra-550b-a55b
