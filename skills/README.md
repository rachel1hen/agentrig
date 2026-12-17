# AgentRig Skill Auto-Notebook

- **Run:** 28
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v10`: `greatsword_scale-0.85` (score `6`)
- `biped/v11`: `cape_length-0.78` (score `7`)
- `biped/v12`: `llm_r1_nemotron-3-ultra-550b-a5_2` (score `6`)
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
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `llm_r2_nemotron-3-ultra-550b-a5_0` (score `3`)
- `dragon/v4`: `base` (score `3`)
- `dragon/v5`: `llm_r2_minimax-m3.1-flash_1` (score `4`)
- `dragon/v6`: `base` (score `3`)
- `dragon/v7`: `llm_r2_nemotron-3.5-lightning-3_0` (score `3`)
- `orc/v1`: `base` (score `3`)
- `quadruped/v2`: `llm_r2_nemotron-3.5-lightning-3_1` (score `7`)
- `quadruped/v3`: `base` (score `6`)
- `quadruped/v4`: `base` (score `6`)
- `quadruped/v5`: `mane_length-0.46` (score `6`)
- `quadruped/v6`: `mane_length-0.35` (score `6`)
- `quadruped/v7`: `tuft_length-0.3` (score `6`)
- `quadruped/v8`: `tuft_length-0.22` (score `6`)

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

> Auto-distilled across **28** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `architecture` | rigid | 1 | 80.6/100 | 0/7 | `castle/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v10`, `biped/v11`, `biped/v12` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/40 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 94.6/100 | 0/66 | `cat/v1`, `cat/v2`, `cat/v3` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (helmet_brow_band-type part) Proactively include: beveled edge and slight overhang over visor
  - (horn_brow_L-type part) Proactively include: better integration with head
- **Torso, Outerwear & Layering:**
  - (neck_col-type part) Proactively include: defined collar thickness where neck meets cuirass
  - (tabard_back-type part) Proactively include: hem fold, side split, and cloth drape; back tabard hangs as a flat pink rectangle with no hem fold or side split -> add bottom hem
- **Limbs, Joints & Footwear:**
  - (tail_spade-type part) Proactively include: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
  - (wing_membrane_L-type part) Proactively include: texture and thickness; membrane appears thin and lacks detailed texture -> add texture and thickness to wing membrane
- **Held Props, Sockets & Attachments:**
  - (helmet_bevor-type part) Proactively include: Clear chin/neck guard separation
  - (helmet_nasal-type part) Proactively include: Defined nasal guard protrusion
- **Materials, PBR Contrast & Surface Detail:**
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
  - (helmet_bevor-type part) Proactively include: defined chin plate seam and throat overlap
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint weighting at elbows and knees for cleaner deformation
  - (main_keep-type part) Proactively include: crisp crenellations and tower detailing; tower tops appear slightly soft and lack crisp crenellation detail -> sharpen parapet edges and
- **General Multi-Part Geometry:**
  - Proactively include: trunk/branch structure and less billowy foliage; foliage is low-poly billowy blobs with no branch structure -> replace with structured low-poly trees or add
  - (flags-type part) Proactively include: cloth fold geometry and pole attachment detail

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- [biped/v11 waist_belt] The belt is a thin, flat band with no buckle detail or texture, appearing as a simple line. -> Add a textured belt with a visible buckle and slight
- [castle/v1 trees] missing for 100/100: trunk/branch structure and less billowy foliage; foliage is low-poly billowy blobs with no branch structure -> replace with structured
- [castle/v1 base_platform] missing for 100/100: irregular terrain silhouette instead of flat disc; circular base edge is too uniform and reads as a flat disc rather than terrain ->
- [castle/v1 flags] missing for 100/100: cloth fold geometry and pole attachment detail
- [castle/v1 main_keep] tower tops appear slightly soft and lack crisp crenellation detail -> sharpen parapet edges and add distinct battlements
