# AgentRig Skill Auto-Notebook

- **Run:** 19
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `cat/v1`: `base` (score `4`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v2`: `llm_r2_nemotron-3.5-lightning-3_1` (score `7`)
- `quadruped/v3`: `base` (score `6`)

## Proven Sweep Axes
- `greatsword_scale=0.85`
- `cape_width=0.58`
- `rewrite by nvidia/nemotron-3.5-lightning-30b-a3b`
- `cape_width=0.9`
- `mesh rewrite by nvidia/nemotron-3-ultra-550b-a55b`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **19** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters.; Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/24 | `dragon/v1`, `dragon/v2` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | skinned | 5 | 94.6/100 | 0/24 | `cat/v1`, `dog/v1`, `quadruped/v2` | Verified `rigid` rig pipeline with 5 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters.; Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (head-type part) Proactively include: Facial feature definition beneath the helmet opening
  - (helmet_crest-type part) Proactively include: Defined mount socket and base plate geometry; Crest base attachment looks like a simple cylinder without a defined mount or socket detail. -> Model a small crest holder or ri
  - (helmet_visor-type part) Proactively include: Clean flush contact with helmet shell and slit depth; Visor edge appears slightly detached from helmet shell in side profile, creating a micro-gap. -> Tighten vertex alignmen
  - (helmet_visor-type part) Avoid Visor edge appears slightly detached from helmet shell in side profile, creating a micro-gap. — Tighten vertex alignment or add a thin connecting flange to seal the seam
  - (helmet_crest-type part) Avoid Crest base attachment looks like a simple cylinder without a defined mount or socket detail. — Model a small crest holder or riveted base plate where the plume meets the helmet
- **Torso, Outerwear & Layering:**
  - (tabard_back-type part) Proactively include: Back hem drape and fold variation
  - (tabard_front-type part) Proactively include: Fabric weave, fold displacement, and hem contact with legs; Tabard hem floats slightly above the leg armor in several views rather than resting on the thigh plates. -> Lower
  - (torso_mail-type part) Proactively include: Chainmail link micro-detail and subsurface occlusion under the cuirass
  - (tabard_front-type part) Avoid Tabard hem floats slightly above the leg armor in several views rather than resting on the thigh plates. — Lower the tabard bottom edge or add a contact fold/deformation at the thigh interf
  - (cuirass_shell-type part) Avoid Shoulder pauldrons clip slightly into the upper arm geometry during arm-raised poses. — Add corrective blendshapes or reduce pauldron inner radius to prevent interpenetration
- **Limbs, Joints & Footwear:**
  - Asset lowest Z is -0.220m, expected ground_z=0.000m (off by -0.220m). -> Shift the asset/feet up by 0.220m along Z so min_z rests flush on ground_z=0.000m
  - Asset slightly off ground: min_z=-0.013m vs ground_z=0.000m. -> Adjust foot/base Z by +0.013m
  - Asset slightly off ground: min_z=-0.012m vs ground_z=0.000m. -> Adjust foot/base Z by +0.012m
  - Asset lowest Z is -0.131m, expected ground_z=0.000m (off by -0.131m). -> Shift the asset/feet up by 0.131m along Z so min_z rests flush on ground_z=0.000m
- **Held Props, Sockets & Attachments:**
  - Mesh 'shield' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Floating/disconnected part 'shield' is 0.742m away from nearest body part 'thigh_L'. -> Translate 'shield' by [+0.000, +0.000, -0.742]m (or bridge it with a connector) to attach to 'thigh_L'
- **Materials, PBR Contrast & Surface Detail:**
  - Proactively include: Mesh 'eye_L_L' has 96 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Proactively include: Mesh 'eye_L_R' has 96 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'nose_pad' has 96 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'eye_L_L' has 96 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'eye_L_R' has 96 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
- **General Multi-Part Geometry:**
  - Floating/disconnected part 'back_paw_R' is 0.067m away from nearest body part 'belly_fluff'. -> Translate 'back_paw_R' by [+0.059, +0.032, +0.000]m (or bridge it with a connector) to attach to 'belly_fluff'
  - Floating/disconnected part 'back_claw_L' is 0.082m away from nearest body part 'belly_fluff'. -> Translate 'back_claw_L' by [+0.064, -0.051, +0.000]m (or bridge it with a connector) to attach to 'belly_fluff'
  - Floating/disconnected part 'back_claw_R' is 0.082m away from nearest body part 'belly_fluff'. -> Translate 'back_claw_R' by [+0.064, +0.051, +0.000]m (or bridge it with a connector) to attach to 'belly_fluff'
  - Floating/disconnected part 'tail_loft' is 0.087m away from nearest body part 'belly_fluff'. -> Translate 'tail_loft' by [+0.087, +0.000, +0.000]m (or bridge it with a connector) to attach to 'belly_fluff'
  - Floating/disconnected part 'tabby_stripe_4' is 0.050m away from nearest body part 'belly_fluff'. -> Translate 'tabby_stripe_4' by [+0.049, +0.000, -0.008]m (or bridge it with a connector) to attach to 'belly_fluff'

### Latest Distilled Field Lessons
- [biped/v5 helmet_visor] missing for 100/100: Clean flush contact with helmet shell and slit depth; Visor edge appears slightly detached from helmet shell in side profile, creating a micro-gap. -> Tighten vertex alignment
- [biped/v5 helmet_visor] Visor edge appears slightly detached from helmet shell in side profile, creating a micro-gap. -> Tighten vertex alignment or add a thin connecting flange to seal the seam.
- [biped/v5 tabard_front] Tabard hem floats slightly above the leg armor in several views rather than resting on the thigh plates. -> Lower the tabard bottom edge or add a contact fold/deformation at the thigh interface.
- [biped/v5 cuirass_shell] Shoulder pauldrons clip slightly into the upper arm geometry during arm-raised poses. -> Add corrective blendshapes or reduce pauldron inner radius to prevent interpenetration.
- [biped/v5 helmet_crest] Crest base attachment looks like a simple cylinder without a defined mount or socket detail. -> Model a small crest holder or riveted base plate where the plume meets the helmet.
- [biped/v6 gorget_ring] missing for 100/100: Thickness variation and neck-contact deformation
- [biped/v6 helmet_crest] missing for 100/100: Defined mount socket and base plate geometry; Crest base attachment looks like a simple cylinder without a defined mount or socket detail. -> Model a small crest holder or riv
- [biped/v6 helmet_visor] missing for 100/100: Clean flush contact with helmet shell and slit depth; Visor edge appears slightly detached from helmet shell in side profile, creating a micro-gap. -> Tighten vertex alignment
- [cat/v1 haunch_loft] missing for 100/100: Floating/disconnected part 'haunch_loft' is 0.050m away from nearest body part 'torso_loft'. -> Translate 'haunch_loft' by [+0.050, +0.000,
- [dragon/v1] promoted llm_r1_nemotron-3-ultra-550b-a5_0 (quality 92.58): mesh rewrite by nvidia/nemotron-3-ultra-550b-a55b
