# AgentRig Skill Auto-Notebook

- **Run:** 22
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `biped/v7`: `base` (score `6`)
- `cat/v1`: `base` (score `4`)
- `cat/v2`: `llm_r1_step-5-preview_0` (score `5`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-ultra-550b-a5_0` (score `3`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v2`: `llm_r2_nemotron-3.5-lightning-3_1` (score `7`)
- `quadruped/v3`: `base` (score `6`)
- `quadruped/v4`: `base` (score `6`)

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

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **22** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/29 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 94.6/100 | 0/31 | `cat/v1`, `cat/v2`, `dog/v1` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (helmet_plume-type part) Proactively include: Feather/hair strands and flow direction
  - (helmet_visor-type part) Proactively include: Sculpted slit or grill geometry; Visor reads as a flat dark band rather than a sculpted slit or grill. -> Add recessed slit geometry or alpha-masked grill detail
  - (neck_col-type part) Proactively include: Defined collar separation from helmet
  - (horn_brow_L-type part) Proactively include: better integration with head
  - (neck_loft-type part) Proactively include: smoother transition to head
- **Torso, Outerwear & Layering:**
  - (torso_mail-type part) Proactively include: Chainmail link micro-detail and subsurface occlusion under the cuirass
  - (tabard_front-type part) Avoid Tabard hem floats slightly above the leg armor in several views rather than resting on the thigh plates. — Lower the tabard bottom edge or add a contact fold/deformation at the thigh interf
  - (cuirass_shell-type part) Avoid Shoulder pauldrons clip slightly into the upper arm geometry during arm-raised poses. — Add corrective blendshapes or reduce pauldron inner radius to prevent interpenetration
  - (tabard_back-type part) Proactively include: hem edge and drape folds; back tabard hangs flat without fold or hem detail -> add bottom hem edge and subtle drape folds
  - (cuirass_keel-type part) Proactively include: Stronger central ridge definition; Center keel ridge is too subtle to read as structural armor. -> Strengthen the vertical ridge line on the chest plate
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
  - Proactively include: Mesh 'back_leg_upper_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'back_leg_upper_R' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Floating/disconnected part
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
  - (helmet_brow_band-type part) Proactively include: Rivet or bevel detail
  - (tabard_front-type part) Proactively include: Embroidery relief on cross; Cross emblem is a flat decal with no embroidery or relief. -> Add slight bevel or normal-map detail to the cross
  - Proactively include: Mesh 'front_leg_lower_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'front_leg_lower_R' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint gaps and secondary armor overlap
  - (wing_arm_L-type part) Proactively include: joint definition
- **General Multi-Part Geometry:**
  - (nostril_L-type part) Proactively include: defined nostril openings
  - (snout_loft-type part) Proactively include: nostril detail
  - (tail_loft-type part) Proactively include: tapered segments
  - (torso_loft-type part) Proactively include: more defined muscle structure
  - (wing_finger_4_L-type part) Proactively include: segment detail

### Latest Distilled Field Lessons
- [cat/v2 back_claw] missing for 100/100: Floating/disconnected part 'back_claw_L' is 0.082m away from nearest body part 'belly_fluff'. -> Translate 'back_claw_L' by [+0.064, -0.051,; Floating/disconnected part 'back_claw_
- [cat/v2 back_leg_upper] missing for 100/100: Mesh 'back_leg_upper_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'back_leg_upper_R' has 112 degenerate triangles. -> Check bevel
- [biped/v7 helmet_plume] missing for 100/100: Feather/hair strands and flow direction
- [biped/v7 helmet_crest] missing for 100/100: Volume and swept-back plume shape; Crest/plume is a small red stub with no volume or flow. -> Extrude into a tapered feather or horsehair plume with backward sweep.
- [biped/v7 cuirass_keel] missing for 100/100: Stronger central ridge definition; Center keel ridge is too subtle to read as structural armor. -> Strengthen the vertical ridge line on the chest plate.
- [biped/v7 helmet_visor] Visor reads as a flat dark band rather than a sculpted slit or grill. -> Add recessed slit geometry or alpha-masked grill detail.
- [biped/v7 tabard_front] Cross emblem is a flat decal with no embroidery or relief. -> Add slight bevel or normal-map detail to the cross.
- [dragon/v3 nostril_L] missing for 100/100: defined nostril openings
- [dragon/v3 tail_spade] missing for 100/100: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
- [dragon/v3 eye_L] missing for 100/100: pupil and reflection
