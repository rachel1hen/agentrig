# AgentRig Skill Auto-Notebook

- **Run:** 24
- **Last stage:** packs
- **Benchmark attempts:** 19 (best score: 0/100)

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

> Auto-distilled across **24** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/29 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 86.0/100 | 0/31 | `cat/v1`, `cat/v2`, `dog/v1` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (helmet_crest-type part) Proactively include: crest base attachment detail
  - (helmet_skull-type part) Proactively include: subtle skull crown contour variation
  - (helmet_visor-type part) Proactively include: Sculpted slit or grill geometry.; Visor reads as a flat dark band rather than a sculpted slit or grill. -> Add recessed slit geometry or alpha-masked grill detail to the viso
  - (neck_col-type part) Proactively include: Defined collar separation between helmet and torso
  - (helmet_visor-type part) Avoid visor reads as a flat dark band rather than articulated geometry — add subtle bevel or slit depth to visor
- **Torso, Outerwear & Layering:**
  - (tabard_front-type part) Proactively include: Hem folds and cloth depth.; Tabard hangs as a flat rectangular plane with no fold or hem depth. -> Add bottom hem edge loops and slight vertical fold creases for cloth
  - (torso_mail-type part) Proactively include: Chainmail link detail under the cuirass and at the neck
  - (waist_belt-type part) Proactively include: belt thickness and leather texture
  - (tabard_back-type part) Avoid back tabard lacks cross emblem detail present on front — add faint cross or keep plain for back consistency
  - (cuirass_keel-type part) Avoid keel ridge is soft and under-defined — sharpen center keel edge on chest plate
- **Limbs, Joints & Footwear:**
  - (wing_finger_4_L-type part) Proactively include: distinct wing finger geometry
  - (wing_arm_L-type part) Avoid wings are tiny vertical nubs, not lateral membranes — extend wing arms laterally and add membrane planes
  - (shin_FR-type part) Proactively include: lower leg taper and hoof
  - Avoid uniform cylindrical stick legs with no joint definition, muscle mass, or hoof geometry — add distinct thigh/shin segments with joint bends and modeled hooves
  - Asset slightly off ground: min_z=-0.012m vs ground_z=0.000m. -> Adjust foot/base Z by +0.012m
- **Held Props, Sockets & Attachments:**
  - (eye_L-type part) Proactively include: sculpted eye socket, pupil detail, eyelid
  - (helmet_bevor-type part) Proactively include: Defined chin/neck guard separation
  - (helmet_nasal-type part) Proactively include: Distinct nasal guard protrusion
  - (sword-type part) Avoid blade is a flat white slab with no hilt crossguard detail — add crossguard and slight blade taper
  - Avoid shield boss is a flat white circle without radial depth — bevel boss and add rim thickness
- **Materials, PBR Contrast & Surface Detail:**
  - (cuirass_shell-type part) Proactively include: plate rivet detail
  - (torso_mail-type part) Proactively include: chain-link surface detail under plate
  - Proactively include: Mesh 'front_leg_lower_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'front_leg_lower_R' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - (helmet_brow_band-type part) Proactively include: metal edge highlight or rivet detail
  - Mesh 'eye_ball' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint gaps and secondary armor overlap
  - (knight-type part) Proactively include: tighter joint clearance and secondary silhouette detail
  - (thigh_FR-type part) Proactively include: muscle mass and joint definition
  - (knight-type part) Proactively include: tighter joint definition at elbows and knees
- **General Multi-Part Geometry:**
  - Mesh 'nose_tip' has 112/1920 (5.8%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Mesh 'front_toe_pad_R' has 80/1280 (6.2%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Mesh 'chest_fluff' has 464/8960 (5.2%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Floating/disconnected part 'tail_tip' is 0.223m away from nearest body part 'haunch_loft'. -> Translate 'tail_tip' by [+0.223, +0.000, +0.000]m (or bridge it with a connector) to attach to 'haunch_loft'
  - Floating/disconnected part 'wing_finger_1_loft' is 0.247m away from nearest body part 'wing_membrane_2'. -> Translate 'wing_finger_1_loft' by [+0.247, +0.000, +0.000]m (or bridge it with a connector) to attach to 'wing_membrane_2'

### Latest Distilled Field Lessons
- [quadruped/v4 neck] missing for 100/100: natural curve, taper, and muscle definition; thick segmented column lacking natural curve and taper -> reshape neck into smooth curved cylinder tapering from chest to head
- [quadruped/v4 legs] uniform cylindrical stick legs with no joint definition, muscle mass, or hoof geometry -> add distinct thigh/shin segments with joint bends and modeled hooves
- [quadruped/v4 tail] thin wire-like tail lacking volume or hair mass -> give tail tapered volume with hair-like geometry
- engine rejected the script: eval failed rc=1: error: expected ']'
- [biped/v7 helmet_visor] missing for 100/100: Sculpted slit or grill geometry.; Visor reads as a flat dark band rather than a sculpted slit or grill. -> Add recessed slit geometry or alpha-masked grill detail to the viso
- [biped/v7 tabard_front] missing for 100/100: Hem folds and cloth depth.; Tabard hangs as a flat rectangular plane with no fold or hem depth. -> Add bottom hem edge loops and slight vertical fold creases for cloth
- [biped/v7 gorget_ring] missing for 100/100: Clear neck ring geometry separating head and torso.
- [biped/v7 tabard_back] back tabard lacks cross emblem detail present on front -> add faint cross or keep plain for back consistency
- [biped/v7 cuirass_keel] keel ridge is soft and under-defined -> sharpen center keel edge on chest plate
- [biped/v7 sword] blade is a flat white slab with no hilt crossguard detail -> add crossguard and slight blade taper
