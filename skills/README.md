# AgentRig Skill Auto-Notebook

- **Run:** 21
- **Last stage:** packs
- **Benchmark attempts:** 16 (best score: 0/100)

## Proven Recipe Winners
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `cat/v1`: `base` (score `4`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v2`: `base` (score `6`)
- `quadruped/v3`: `base` (score `6`)
- `witch/v1`: `base` (score `2`)

## Proven Sweep Axes
- `greatsword_scale=0.85`
- `cape_width=0.58`
- `cape_width=0.9`
- `mesh rewrite by nvidia/nemotron-3-ultra-550b-a55b`
- `mesh rewrite by minimaxai/minimax-m3.1-flash`
- `mesh rewrite by nvidia/nemotron-3.5-lightning-30b-a3b`
- `idle_breathe=0.3`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **21** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters.; Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/24 | `dragon/v1`, `dragon/v2` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 86.0/100 | 0/24 | `cat/v1`, `dog/v1`, `quadruped/v2` | Verified `rigid` rig pipeline with 5 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters.; Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (head-type part) Proactively include: facial definition under helmet
  - (helmet_plume-type part) Proactively include: feathery tuft shape instead of block; plume is a simple red block rather than feathery tuft -> replace block with layered feather cards or tapered cone
  - (helmet_visor-type part) Proactively include: recessed eye slit depth; visor reads as flat slab lacking eye slit depth -> carve recessed slit geometry into visor
  - (helmet_visor-type part) Avoid visor reads as flat slab lacking eye slit depth — carve recessed slit geometry into visor
  - (helmet_plume-type part) Avoid plume is a simple red block rather than feathery tuft — replace block with layered feather cards or tapered cone
- **Torso, Outerwear & Layering:**
  - (tabard_back-type part) Proactively include: center back split and drape folds; back hem hangs straight without side split or fold variation -> add center-back split and subtle drape folds
  - (waist_belt-type part) Proactively include: belt thickness and punch holes
  - (tabard_back-type part) Avoid back tabard lacks visible seam or split detail — add center back seam or slight fold
  - (tabard_back-type part) Proactively include: hem edge and drape folds; back tabard hangs flat without fold or hem detail -> add bottom hem edge and subtle drape folds
  - (tabard_back-type part) Avoid back tabard hangs flat without fold or hem detail — add bottom hem edge and subtle drape folds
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
  - Proactively include: Mesh 'front_leg_lower_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'front_leg_lower_R' has 112 degenerate triangles. -> Check bevel or cap rings for coll
  - Proactively include: Mesh 'back_leg_upper_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'back_leg_upper_R' has 112 degenerate triangles. -> Check bevel or cap rings for collap
  - Proactively include: Mesh 'back_leg_lower_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'back_leg_lower_R' has 112 degenerate triangles. -> Check bevel or cap rings for collap
  - Mesh 'head_cranium' has 592 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint gaps and secondary armor overlap
- **General Multi-Part Geometry:**
  - Mesh 'tail_tip' has 96/1728 (5.6%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Mesh 'chest_fluff' has 464/8960 (5.2%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii
  - Floating/disconnected part 'tail_tip' is 0.223m away from nearest body part 'haunch_loft'. -> Translate 'tail_tip' by [+0.223, +0.000, +0.000]m (or bridge it with a connector) to attach to 'haunch_loft'
  - Proactively include: Floating/disconnected part 'tail_spade' is 0.254m away from nearest body part 'torso_loft'. -> Translate 'tail_spade' by [-0.254, +0.000, +0
  - Floating/disconnected part 'tail_spade' is 0.254m away from nearest body part 'torso_loft'. -> Translate 'tail_spade' by [-0.254, +0.000, +0.000]m (or bridge it with a connector) to attach to 'torso_loft'

### Latest Distilled Field Lessons
- [biped/v6 helmet_plume] missing for 100/100: feathery tuft shape instead of block; plume is a simple red block rather than feathery tuft -> replace block with layered feather cards or tapered cone
- [biped/v6 helmet_visor] missing for 100/100: recessed eye slit depth; visor reads as flat slab lacking eye slit depth -> carve recessed slit geometry into visor
- [biped/v6 cuirass_keel] missing for 100/100: sharper raised ridge; center keel ridge is too soft to read from distance -> sharpen keel edge and increase ridge height
- [biped/v6 helmet_visor] visor reads as flat slab lacking eye slit depth -> carve recessed slit geometry into visor
- [biped/v6 tabard_back] back tabard hangs flat without fold or hem detail -> add bottom hem edge and subtle drape folds
- [biped/v6 cuirass_keel] center keel ridge is too soft to read from distance -> sharpen keel edge and increase ridge height
- [biped/v6 helmet_plume] plume is a simple red block rather than feathery tuft -> replace block with layered feather cards or tapered cone
- [cat/v1] promoted llm_r1_minimax-m3.1-flash_0 (quality 60.41): mesh rewrite by minimaxai/minimax-m3.1-flash
- [dragon/v2] promoted llm_r1_nemotron-3.5-lightning-3_0 (quality 43.23): mesh rewrite by nvidia/nemotron-3.5-lightning-30b-a3b
- [quadruped/v3] promoted idle_breathe-0.3 (quality 86.05): idle_breathe=0.3
