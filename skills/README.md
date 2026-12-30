# AgentRig Skill Auto-Notebook

- **Run:** 16
- **Last stage:** promote
- **Benchmark attempts:** 12 (best score: 81/100)

## Proven Recipe Winners
- `goblin/v1`: `base` (score `7`)
- `medussa_head/v1`: `base` (score `11`)
- `oak_tree/v1`: `base` (score `12`)
- `wizard/v1`: `base` (score `7`)

## Proven Sweep Axes
- `normal_strength=3.6`
- `ao_floor=0.30`
- `roughness_factor=0.68`
- `contrast_boost=1.12`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **16** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | rigid | 1 | 101.3/100 | 0/1 | `goblin/v1`, `wizard/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `creature` | skinned/rigid | — | 91.0 | — | — | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | rigid | 1 | 82.2/100 | 0/17 | `medussa_head/v1`, `oak_tree/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:** Seat helmets/hats/hoods cleanly over cranium with an inner rim or brim; zero skull clipping.
- **Torso, Outerwear & Layering:** Give coats, vests, cuirasses, capes, and belts real shell thickness and a clear waist break.
- **Limbs, Joints & Footwear:** Taper limbs organically around joints, keep flat grounded soles at `Z = 0`, and add crisp cuff/boot collars.
- **Held Props, Sockets & Attachments:** Mount handheld gear at positive `+Z_local` limb tail sockets with distinct grip/guard/barrel silhouettes.
- **Materials, PBR Contrast & Surface Detail:** Combine at least 3 contrasting PBR material classes (matte fabric/leather vs. satin/metallic hardware) with beveled creases.

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- vision judge: detail expected 'yes', got 'no'
- vision judge: interior_room expected 'yes', got 'no'
- no walkable doorway connecting exterior to a >=3m interior room
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: parts[0]: missing field `primitive` at line 61 column 3
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: materials: invalid type: sequence, expected a map at line 14 column 1
