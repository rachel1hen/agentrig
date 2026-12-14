# AgentRig Skill Auto-Notebook

- **Run:** 24
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `biped/v7`: `base` (score `6`)
- `biped/v8`: `base` (score `6`)
- `biped/v9`: `hair_length-0.4` (score `6`)
- `cat/v1`: `base` (score `4`)
- `cat/v2`: `llm_r1_step-5-preview_0` (score `5`)
- `cat/v3`: `llm_r1_step-5-preview_0` (score `5`)
- `cat/v4`: `base` (score `5`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-ultra-550b-a5_0` (score `3`)
- `dragon/v4`: `base` (score `3`)
- `dragon/v5`: `llm_r2_minimax-m3.1-flash_1` (score `4`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v2`: `llm_r2_nemotron-3.5-lightning-3_1` (score `7`)
- `quadruped/v3`: `base` (score `6`)
- `quadruped/v4`: `base` (score `6`)
- `quadruped/v5`: `mane_length-0.46` (score `6`)
- `quadruped/v6`: `mane_length-0.35` (score `6`)

## Proven Sweep Axes
- `greatsword_scale=0.85`
- `cape_width=0.58`
- `rewrite by nvidia/nemotron-3.5-lightning-30b-a3b`
- `cape_width=0.9`
- `mesh rewrite by nvidia/nemotron-3-ultra-550b-a55b`
- `mesh rewrite by minimaxai/minimax-m3.1-flash`
- `mesh rewrite by nvidia/nemotron-3.5-lightning-30b-a3b`
- `idle_breathe=0.3`
- `greatsword_scale=1.0`
- `mesh rewrite by stepfun-ai/step-5-preview`
- `idle_breathe=0.4`
- `mane_length=0.46`
- `hair_length=0.4`
- `mane_length=0.35`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **24** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/40 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 94.6/100 | 0/54 | `cat/v1`, `cat/v2`, `cat/v3` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (helmet_visor-type part) Proactively include: extruded depth and dark eye cavity; visor reads as a flat slit with no depth or eye recess -> extrude visor plate and add dark eye cavity
  - (helmet_visor-type part) Avoid visor reads as a flat slit with no depth or articulation — extrude visor plate and add hinge detail
  - (helmet_crest-type part) Avoid red crest is a thin spike rather than a volumetric plume — replace with layered feather/plume geometry
  - (horn_brow_L-type part) Proactively include: better integration with head
  - (neck_loft-type part) Proactively include: smoother transition to head
- **Torso, Outerwear & Layering:**
  - (neck_col-type part) Proactively include: defined collar thickness where neck meets cuirass
  - (tabard_back-type part) Proactively include: hem fold, side split, and cloth drape; back tabard hangs as a flat pink rectangle with no hem fold or side split -> add bottom hem edge and slight side split for cloth drape
  - (torso_mail-type part) Proactively include: chainmail link detail under arm openings and at collar
  - (waist_belt-type part) Proactively include: belt thickness and punch holes
  - (tabard_front-type part) Avoid tabard hangs as a flat rectangular plane with no fold or hem weight — add vertical center fold and bottom hem thickness
- **Limbs, Joints & Footwear:**
  - Asset slightly off ground: min_z=-0.012m vs ground_z=0.000m. -> Adjust foot/base Z by +0.012m
  - (claw_front_L-type part) Proactively include: detailed claw geometry; claws are simple and lack detail -> add more defined claw geometry
  - (haunch_loft-type part) Proactively include: more defined leg muscles
  - (tail_spade-type part) Proactively include: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
  - (wing_membrane_L-type part) Proactively include: texture and thickness; membrane appears thin and lacks detailed texture -> add texture and thickness to wing membrane
- **Held Props, Sockets & Attachments:**
  - Mesh 'shield' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Floating/disconnected part 'shield' is 0.742m away from nearest body part 'thigh_L'. -> Translate 'shield' by [+0.000, +0.000, -0.742]m (or bridge it with a connector) to attach to 'thigh_L'
  - (helmet_bevor-type part) Proactively include: Clear chin/neck guard separation
  - (helmet_nasal-type part) Proactively include: Defined nasal guard protrusion
- **Materials, PBR Contrast & Surface Detail:**
  - (helmet_bevor-type part) Proactively include: defined chin plate seam and throat overlap
  - (cuirass_shell-type part) Avoid breastplate is a smooth block lacking defined plate edges or rivet seams — add plate border loops and subtle bevels
  - Mesh 'back_leg_lower_L_R' has 464 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'tail_base' has 444 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'ear_inner_L_R' has 466 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint gaps and secondary armor overlap
  - (wing_arm_L-type part) Proactively include: joint definition
  - (knight-type part) Proactively include: tighter joint weighting at elbows and knees for cleaner deformation
- **General Multi-Part Geometry:**
  - (snout_loft-type part) Proactively include: nostril detail
  - (tail_loft-type part) Proactively include: tapered segments
  - (torso_loft-type part) Proactively include: more defined muscle structure
  - (wing_finger_4_L-type part) Proactively include: segment detail
  - Floating/disconnected part 'front_claw_3_L_R' is 0.241m away from nearest body part 'front_elbow_L_R'. -> Translate 'front_claw_3_L_R' by [-0.021, +0.000, +0.240]m (or bridge it with a connector) to attach to 'front_elbow_L_R'

### Latest Distilled Field Lessons
- [dragon/v5 nostril_L] missing for 100/100: defined nostril openings
- [dragon/v5 tail_spade] missing for 100/100: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
- [dragon/v5 eye_L] missing for 100/100: pupil and reflection
- [biped/v9 helmet_visor] missing for 100/100: extruded depth and dark eye cavity; visor reads as a flat slit with no depth or eye recess -> extrude visor plate and add dark eye cavity
- [biped/v9 tabard_back] missing for 100/100: hem fold, side split, and cloth drape; back tabard hangs as a flat pink rectangle with no hem fold or side split -> add bottom hem edge and slight side split for cloth drape
- [biped/v9 cuirass_keel] missing for 100/100: sharp center ridge and flanking plate seams; center keel is a subtle ridge lacking defined plate separation -> sharpen keel edge and add flanking plate seams
- [biped/v9 helmet_visor] visor reads as a flat slit with no depth or articulation -> extrude visor plate and add hinge detail
- [biped/v9 tabard_front] tabard hangs as a flat rectangular plane with no fold or hem weight -> add vertical center fold and bottom hem thickness
- [biped/v9 cuirass_shell] breastplate is a smooth block lacking defined plate edges or rivet seams -> add plate border loops and subtle bevels
- [biped/v9 helmet_crest] red crest is a thin spike rather than a volumetric plume -> replace with layered feather/plume geometry
