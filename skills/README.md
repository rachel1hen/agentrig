# AgentRig Skill Auto-Notebook

- **Run:** 30
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v10`: `greatsword_scale-0.85` (score `6`)
- `biped/v11`: `cape_length-0.78` (score `7`)
- `biped/v12`: `llm_r1_nemotron-3-ultra-550b-a5_2` (score `6`)
- `biped/v13`: `greatsword_scale-1.0` (score `6`)
- `biped/v14`: `greatsword_scale-0.85` (score `6`)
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

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **30** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `architecture` | rigid | 1 | 85.0/100 | 0/10 | `castle/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `biped` | skinned | 8 | 94.6/100 | 0/51 | `biped/v10`, `biped/v11`, `biped/v12` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 95.0/100 | 0/63 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | skinned | 5 | 95.0/100 | 0/80 | `cat/v1`, `cat/v2`, `cat/v3` | Verified `skinned` rig pipeline with 5 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (helmet_crest-type part) Proactively include: Tighter base attachment; Crest base attachment looks slightly soft where it meets the helmet crown
  - (helmet_visor-type part) Proactively include: Recessed depth or beveled inset; Visor reads as a flat dark band rather than a recessed slit with depth
- **Torso, Outerwear & Layering:**
  - Law: 3+ silhouette layers must read at 25 percent zoom (crown/head break, shoulder/hip break, hem/waist break) - render at 25 percent, trace the outline
  - (torso_main-type part) Proactively include: smoother, more organic musculature; blocky, low-poly torso lacks organic dragon musculature -> add edge loops and sculpt torso for
- **Limbs, Joints & Footwear:**
  - (wing_membrane_L-type part) Proactively include: wing membranes appear flat and lack tension lines -> add structural ribs and subtle membrane deformation for realism
  - (hind_thigh_L-type part) Proactively include: length and muscle volume; hind legs are stubby and blocky, reducing clearance -> lengthen and refine hind leg segments to lift body
- **Held Props, Sockets & Attachments:**
  - (helmet_bevor-type part) Proactively include: Clear chin/neck guard separation
  - (helmet_nasal-type part) Proactively include: Defined nasal guard protrusion
- **Materials, PBR Contrast & Surface Detail:**
  - Proactively include: bevels, wood texture, and thickness; box appears as a raw block with no wood grain or bevels -> add bevels and wood PBR texture
  - (horn_main_L-type part) Proactively include: surface texture and base blending
- **Rigging, Grounding & Silhouette Hygiene:**
  - (terrain_turf_crown-type part) Proactively include: grass tuft variation and ground contact shadows
  - (hind_knee_L-type part) Proactively include: clear joint definition
- **General Multi-Part Geometry:**
  - (snout_upper-type part) Avoid snout is somewhat blocky and lacks detailed sculpting — add subdivisions and refine snout shape for better definition
  - Mesh 'hoof_BR' has 40/160 (25.0%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [castle/v1 keep_flagpole_orb] orb is a raw sphere with no material contrast -> apply gold PBR material and add emissive glow
- [dragon/v8 torso_main] blocky, low-poly torso lacks organic dragon musculature -> add edge loops and sculpt torso for smoother, more anatomical shape
- [dragon/v8 hind_thigh_L] hind legs are stubby and blocky, reducing clearance -> lengthen and refine hind leg segments to lift body off ground
- [dragon/v8 snout_upper] snout is somewhat blocky and lacks detailed sculpting -> add subdivisions and refine snout shape for better definition
- [dragon/v8 wing_membrane_L] wing membranes appear flat and lack tension lines -> add structural ribs and subtle membrane deformation for realism
