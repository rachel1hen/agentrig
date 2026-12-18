# AgentRig Skill Auto-Notebook

- **Run:** 31
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v10`: `greatsword_scale-0.85` (score `6`)
- `biped/v11`: `cape_length-0.78` (score `7`)
- `biped/v12`: `llm_r1_nemotron-3-ultra-550b-a5_2` (score `6`)
- `biped/v13`: `greatsword_scale-1.0` (score `6`)
- `biped/v14`: `greatsword_scale-0.85` (score `6`)
- `biped/v15`: `idle_breathe-1.35` (score `7`)
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `biped/v7`: `base` (score `6`)
- `biped/v8`: `base` (score `6`)
- `biped/v9`: `hair_length-0.4` (score `6`)
- `castle/v1`: `base` (score `5`)
- `cat/v1`: `base` (score `4`)
- `cat/v2`: `llm_r1_step-5-preview_0` (score `5`)
- `cat/v3`: `llm_r1_step-5-preview_0` (score `5`)
- `cat/v4`: `base` (score `5`)
- `cat/v5`: `llm_r2_nemotron-3-nano-omni-30b_2` (score `5`)
- `cat/v6`: `base` (score `7`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-ultra-550b-a5_0` (score `3`)
- `dragon/v4`: `base` (score `3`)
- `dragon/v5`: `llm_r2_minimax-m3.1-flash_1` (score `4`)
- `dragon/v6`: `base` (score `3`)
- `dragon/v7`: `llm_r2_nemotron-3.5-lightning-3_0` (score `3`)
- `dragon/v8`: `llm_r1_nemotron-3-ultra-550b-a5_1` (score `5`)
- `dragon/v9`: `base` (score `5`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v10`: `base` (score `6`)
- `quadruped/v2`: `llm_r2_nemotron-3.5-lightning-3_1` (score `7`)
- `quadruped/v3`: `base` (score `6`)
- `quadruped/v4`: `base` (score `6`)
- `quadruped/v5`: `mane_length-0.46` (score `6`)
- `quadruped/v6`: `mane_length-0.35` (score `6`)
- `quadruped/v7`: `tuft_length-0.3` (score `6`)
- `quadruped/v8`: `tuft_length-0.22` (score `6`)
- `quadruped/v9`: `base` (score `6`)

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
- `mesh rewrite by mistralai/mistral-large-4-1t-a52b`
- `tuft_length=0.3`
- `cape_length=0.78`
- `mesh rewrite by nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`
- `tuft_length=0.22`
- `idle_breathe=1.35`
- `mesh rewrite by nvidia/nemotron-3.5-bolt-e4b`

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
