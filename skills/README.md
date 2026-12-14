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
- `dragon/v3`: `base` (score `2`)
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
- `hair_length=0.54`
- `mesh rewrite by stepfun-ai/step-5-preview`
- `idle_breathe=0.5`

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
  - Proactively include: ear cartilage folds; Mesh 'ear_L' has 49 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'ear_R' has 49 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'ear_inner_L' has 28 deg
  - (ear_inner-type part) Proactively include: inner ear depth and shading
  - Proactively include: rounded skull volume; head is blocky and lacks rounded cranium definition -> sculpt smoother rounded skull shape; Mesh 'head_cranium' has 464 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Proactively include: smooth transition between head and torso; Mesh 'neck_loft' has 464 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - (head_cranium-type part) Avoid head is blocky and lacks rounded cranium definition — sculpt smoother rounded skull shape
- **Torso, Outerwear & Layering:**
  - (waist_belt-type part) Proactively include: belt hole and leather thickness
  - (tabard_back-type part) Avoid back tabard lacks visible hem or side split detail — add bottom edge loop or slight rear flare
  - (collar_band-type part) Proactively include: buckle or tag detail
  - Proactively include: smooth organic loft instead of segmented cylinders; torso is overly segmented into cylindrical blocks rather than a smooth organic loft -> merge body segments into a single smooth elongated to; Mesh 'torso_loft' has 592 degenerate triangles
  - (torso_loft-type part) Avoid torso is overly segmented into cylindrical blocks rather than a smooth organic loft — merge body segments into a single smooth elongated torso loft
- **Limbs, Joints & Footwear:**
  - Proactively include: thigh volume and joint definition; legs are short blocky stumps with minimal joint definition -> add thigh/upper leg volume and clearer joint separation; Mesh 'front_leg_upper_L' has 80 degenerate triangles. -> Check bevel or cap rings for
  - Proactively include: defined rear haunch muscle mass and backward tail extension; Mesh 'haunch_loft' has 80 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Proactively include: tail is short and blocky, reads as a nub rather than a distinct appendage -> extend tail backward with tapered segments; Mesh 'tail_loft' has 56 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - (front_leg_upper-type part) Avoid legs are short blocky stumps with minimal joint definition — add thigh/upper leg volume and clearer joint separation
  - Avoid tail is short and blocky, reads as a nub rather than a distinct appendage — extend tail backward with tapered segments
- **Held Props, Sockets & Attachments:**
  - Mesh 'shield' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Floating/disconnected part 'shield' is 0.742m away from nearest body part 'thigh_L'. -> Translate 'shield' by [+0.000, +0.000, -0.742]m (or bridge it with a connector) to attach to 'thigh_L'
  - (helmet_bevor-type part) Proactively include: chin guard separation line
  - (helmet_nasal-type part) Proactively include: slight nose guard protrusion
- **Materials, PBR Contrast & Surface Detail:**
  - Mesh 'ear_inner_R' has 28 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'front_toe_pad_R' has 16 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'tail_tip' has 16 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - Mesh 'belly_fluff' has 48 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint gaps and secondary armor overlap
  - (knight-type part) Proactively include: tighter joint weighting at elbows and knees
- **General Multi-Part Geometry:**
  - (whisker_pad-type part) Proactively include: whisker pad geometry entirely
  - Proactively include: whiskers entirely absent
  - (upper_jaw_loft-type part) Avoid snout is a blunt block rather than a tapered muzzle — taper snout forward into a defined muzzle
  - Proactively include: Floating/disconnected part 'tail_spade' is 0.254m away from nearest body part 'torso_loft'. -> Translate 'tail_spade' by [-0.254, +0.000, +0
  - Floating/disconnected part 'tail_spade' is 0.254m away from nearest body part 'torso_loft'. -> Translate 'tail_spade' by [-0.254, +0.000, +0.000]m (or bridge it with a connector) to attach to 'torso_loft'

### Latest Distilled Field Lessons
- [cat/v2 back_leg_upper] missing for 100/100: Mesh 'back_leg_upper_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'back_leg_upper_R' has 112 degenerate triangles. -> Check bevel
- [biped/v7 helmet_visor] missing for 100/100: extruded depth and eye slit cutout; visor reads as a flat dark band lacking depth and eye slit definition -> extrude visor geometry and add recessed eye slit
- [biped/v7 cuirass_keel] missing for 100/100: pronounced central keel ridge; keel ridge is too subtle and blends into shell -> strengthen keel edge bevel for clearer armor read
- [biped/v7 head] missing for 100/100: facial structure beneath helmet visor
- [biped/v7 helmet_visor] visor reads as a flat dark band rather than articulated geometry -> add subtle bevel or slit depth to visor
- [biped/v7 tabard_back] back tabard lacks visible hem or side split detail -> add bottom edge loop or slight rear flare
- [biped/v7 cuirass_keel] center keel is too shallow to read from side -> extrude keel slightly more for silhouette punch
- [cat/v2 whisker] missing for 100/100: whiskers entirely absent
- [cat/v2 whisker_pad] missing for 100/100: whisker pad geometry entirely
- [cat/v2 front_leg_upper] missing for 100/100: thigh volume and joint definition; legs are short blocky stumps with minimal joint definition -> add thigh/upper leg volume and clearer joint separation; Mesh 'front_leg_uppe
