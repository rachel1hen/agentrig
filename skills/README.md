# AgentRig Skill Auto-Notebook

- **Run:** 29
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v10`: `greatsword_scale-0.85` (score `6`)
- `biped/v11`: `cape_length-0.78` (score `7`)
- `biped/v12`: `llm_r1_nemotron-3-ultra-550b-a5_2` (score `6`)
- `biped/v13`: `greatsword_scale-1.0` (score `6`)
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
- `cat/v6`: `base` (score `4`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-ultra-550b-a5_0` (score `3`)
- `dragon/v4`: `base` (score `3`)
- `dragon/v5`: `llm_r2_minimax-m3.1-flash_1` (score `4`)
- `dragon/v6`: `base` (score `3`)
- `dragon/v7`: `llm_r2_nemotron-3.5-lightning-3_0` (score `3`)
- `dragon/v8`: `base` (score `3`)
- `orc/v1`: `base` (score `3`)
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

> Auto-distilled across **29** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `architecture` | rigid | 1 | 85.0/100 | 0/6 | `castle/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `biped` | skinned | 8 | 94.6/100 | 0/31 | `biped/v10`, `biped/v11`, `biped/v12` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/40 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 94.6/100 | 0/66 | `cat/v1`, `cat/v2`, `cat/v3` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (helmet_crest-type part) Proactively include: Tighter base attachment; Crest base attachment looks slightly soft where it meets the helmet crown
  - (helmet_visor-type part) Proactively include: Recessed depth or beveled inset; Visor reads as a flat dark band rather than a recessed slit with depth
- **Torso, Outerwear & Layering:**
  - (tabard_back-type part) Proactively include: hem fold, side split, and cloth drape; back tabard hangs as a flat pink rectangle with no hem fold or side split -> add bottom hem
  - (torso_mail-type part) Proactively include: chainmail link detail under arm openings and at collar
- **Limbs, Joints & Footwear:**
  - (tail_spade-type part) Proactively include: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
  - (wing_membrane_L-type part) Proactively include: texture and thickness; membrane appears thin and lacks detailed texture -> add texture and thickness to wing membrane
- **Held Props, Sockets & Attachments:**
  - (helmet_bevor-type part) Proactively include: Clear chin/neck guard separation
  - (helmet_nasal-type part) Proactively include: Defined nasal guard protrusion
- **Materials, PBR Contrast & Surface Detail:**
  - (torso_mail-type part) Proactively include: Finer chainmail surface detail
  - (walls_gatehouse-type part) Proactively include: deeper gate recess and weathered surface variation; crenellations are uniform and slightly soft
- **Rigging, Grounding & Silhouette Hygiene:**
  - (main_keep-type part) Proactively include: sharper battlements and varied tower heights
  - (walls-type part) Avoid crenellations are uniform and slightly soft, reducing read at distance — sharpen battlement edges and vary tower heights for stronger skyline
- **General Multi-Part Geometry:**
  - (torso_loft-type part) Proactively include: more defined muscle structure
  - (wing_finger_4_L-type part) Proactively include: segment detail

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [biped/v13 helmet_crest] Crest base attachment looks slightly soft where it meets the helmet crown. -> Tighten the junction geometry between crest and helmet.
- [castle/v1 trees] missing for 100/100: trunk geometry and defined canopy structure; low-poly blob foliage lacks branch definition and casts flat appearance -> add trunk geometry
- [castle/v1 base_platform] missing for 100/100: irregular terrain outline and shoreline detail; perfectly circular flat disc reads as generic stand rather than natural terrain ->
- [castle/v1 walls_gatehouse] missing for 100/100: deeper gate recess and weathered surface variation; crenellations are uniform and slightly soft
- [castle/v1 walls] crenellations are uniform and slightly soft, reducing read at distance -> sharpen battlement edges and vary tower heights for stronger skyline
