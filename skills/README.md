# AgentRig Skill Auto-Notebook

- **Run:** 30
- **Last stage:** castle
- **Benchmark attempts:** 25 (best score: 0/100)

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
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-nano-omni-30b_1` (score `3`)
- `dragon/v8`: `base` (score `3`)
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

> Auto-distilled across **30** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `architecture` | rigid | 1 | 80.6/100 | 0/7 | `castle/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/40 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | skinned | 5 | 86.0/100 | 0/66 | `cat/v1`, `cat/v2`, `cat/v6` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (horn_brow_L-type part) Proactively include: better integration with head
  - (neck_loft-type part) Proactively include: smoother transition to head
- **Torso, Outerwear & Layering:**
  - (tabard_back-type part) Avoid back tabard lacks cross emblem detail present on front — add faint cross or keep plain for back consistency
  - (cuirass_keel-type part) Avoid keel ridge is soft and under-defined — sharpen center keel edge on chest plate
- **Limbs, Joints & Footwear:**
  - (tail_spade-type part) Proactively include: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
  - (wing_membrane_L-type part) Proactively include: texture and thickness; membrane appears thin and lacks detailed texture -> add texture and thickness to wing membrane
- **Held Props, Sockets & Attachments:**
  - (sword-type part) Avoid blade is a flat white slab with no hilt crossguard detail — add crossguard and slight blade taper
  - Avoid shield boss is a flat white circle without radial depth — bevel boss and add rim thickness
- **Materials, PBR Contrast & Surface Detail:**
  - (torso_mail-type part) Proactively include: chain-link surface detail under plate
  - (helmet_brow_band-type part) Proactively include: metal edge highlight or rivet detail
- **Rigging, Grounding & Silhouette Hygiene:**
  - (base_platform-type part) Avoid circular base reads as a flat disc rather than integrated terrain — blend base edge into surrounding ground plane or add cliff geometry
  - (walls-type part) Avoid crenellations are uniform and repetitive, lacking weathering detail — add varied battlement heights and stone wear decals
- **General Multi-Part Geometry:**
  - (flags-type part) Proactively include: cloth fold geometry and pole attachment detail
  - (trees-type part) Avoid low-poly billboard-style foliage lacks volume and casts flat shadows — replace with volumetric tree meshes or improve LOD density

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [castle/v1 main_keep] tower tops appear slightly soft and lack crisp crenellation detail -> sharpen parapet edges and add distinct battlements
- [castle/v1 base_platform] circular base reads as a flat disc rather than integrated terrain -> blend base edge into surrounding ground plane or add cliff geometry
- [castle/v1 trees] low-poly billboard-style foliage lacks volume and casts flat shadows -> replace with volumetric tree meshes or improve LOD density
- [castle/v1 walls] crenellations are uniform and repetitive, lacking weathering detail -> add varied battlement heights and stone wear decals
- engine rejected the script: eval failed rc=1: error: expected string/ident, got Number(0.0)
