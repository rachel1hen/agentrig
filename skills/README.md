# AgentRig Skill Auto-Notebook

- **Run:** 8
- **Last stage:** castle
- **Benchmark attempts:** 7 (best score: 0/100)

## Proven Recipe Winners
- `oak_tree/v1`: `base` (score `12`)

## Proven Sweep Axes
- (none yet)

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **8** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `creature` | skinned/rigid | — | 91.0 | — | — | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | rigid | 1 | 63.0/100 | 0/17 | `oak_tree/v1` | Verified `rigid` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:** Seat helmets/hats/hoods cleanly over cranium with an inner rim or brim; zero skull clipping.
- **Torso, Outerwear & Layering:** Give coats, vests, cuirasses, capes, and belts real shell thickness and a clear waist break.
- **Limbs, Joints & Footwear:** Taper limbs organically around joints, keep flat grounded soles at `Z = 0`, and add crisp cuff/boot collars.
- **Held Props, Sockets & Attachments:** Mount handheld gear at positive `+Z_local` limb tail sockets with distinct grip/guard/barrel silhouettes.
- **Materials, PBR Contrast & Surface Detail:** Combine at least 3 contrasting PBR material classes (matte fabric/leather vs. satin/metallic hardware) with beveled creases.

### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)
- engine rejected the script: eval failed rc=1: error: pack_clips(): 3D clip 'idle' not found
- godot measurement produced nothing — check the glb exports
- engine rejected the script: eval failed rc=1: error: expected 3-tuple (x,y,z), got Str("stone")
- engine rejected the script: eval failed rc=1: error: part_box() requires name
- engine rejected the script: eval failed rc=3: error: failed to read '/__w/agentrig/agentrig/improve-run/castle/castle_mesh.glb': No such file or directory (os error 2)
