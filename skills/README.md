# AgentRig Skill Auto-Notebook

- **Run:** 32
- **Last stage:** packs
- **Benchmark attempts:** 26 (best score: 0/100)

## Proven Recipe Winners
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `biped/v7`: `base` (score `6`)
- `castle/v1`: `base` (score `5`)
- `cat/v1`: `base` (score `4`)
- `cat/v2`: `base` (score `4`)
- `cat/v6`: `base` (score `3`)
- `cat/v7`: `base` (score `7`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-nano-omni-30b_1` (score `3`)
- `dragon/v8`: `base` (score `3`)
- `dragon/v9`: `base` (score `5`)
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

> Auto-distilled across **32** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `architecture` | rigid | 1 | 80.6/100 | 0/10 | `castle/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `prop_creature` | skinned | 1 | 95.0/100 | 0/63 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | skinned | 5 | 95.0/100 | 0/80 | `cat/v1`, `cat/v2`, `cat/v6` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (ear_outer_L-type part) Proactively include: inner ear depth and slight fold
  - (head_cranium-type part) Proactively include: cheekbone definition and less spherical top; cranium is somewhat rounded and lacks distinct cheekbone structure -> refine zygomatic
- **Torso, Outerwear & Layering:**
  - (torso_body-type part) Proactively include: subtle waist taper and feline muscle definition; slightly elongated and blocky torso reduces feline grace -> taper torso slightly
  - (torso_main-type part) Proactively include: smoother, more organic musculature; blocky, low-poly torso lacks organic dragon musculature -> add edge loops and sculpt torso for
- **Limbs, Joints & Footwear:**
  - (hind_thigh_L-type part) Proactively include: length and muscle volume; hind legs are stubby and blocky, reducing clearance -> lengthen and refine hind leg segments to lift body
  - (wing_membrane_L-type part) Proactively include: wing membranes appear flat and lack tension lines -> add structural ribs and subtle membrane deformation for realism
- **Held Props, Sockets & Attachments:**
  - Avoid shield boss is a flat white circle without radial depth — bevel boss and add rim thickness
  - (keep_flagpole-type part) Proactively include: base mount socket and tapered pole geometry; flagpole is a thin stick with no base attachment detail -> add a simple circular mount
- **Materials, PBR Contrast & Surface Detail:**
  - (eye_emerald_L-type part) Proactively include: subtle iris texture variation
  - (horn_main_L-type part) Proactively include: surface texture and base blending
- **Rigging, Grounding & Silhouette Hygiene:**
  - (portcullis_crossbar-type part) Proactively include: slight wear on gate edges
  - (hind_knee_L-type part) Proactively include: clear joint definition
- **General Multi-Part Geometry:**
  - (torso_loft-type part) Proactively include: more defined muscle structure
  - (wing_finger_4_L-type part) Proactively include: segment detail

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [castle/v1 terrain_rock_skirt] rock skirt base is a flat disc with no vertical cliff detail -> extrude rock skirt geometry to create a visible cliff face below the grass
- [castle/v1 keep_flagpole] flagpole is a thin stick with no base attachment detail -> add a simple circular mount or socket where pole meets keep roof
- [cat/v7 front_leg_upper_L] missing for 100/100: shoulder muscle definition and length; upper front legs appear short and cylindrical -> lengthen upper leg segments and add gentle
- [cat/v7 head_cranium] missing for 100/100: cheekbone definition and less spherical top; cranium is somewhat rounded and lacks distinct cheekbone structure -> refine zygomatic arch
- [cat/v7 ear_inner_L] missing for 100/100: pink inner ear coloration and depth
