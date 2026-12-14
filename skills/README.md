# AgentRig Skill Auto-Notebook

- **Run:** 23
- **Last stage:** packs
- **Benchmark attempts:** 18 (best score: 0/100)

## Proven Recipe Winners
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `biped/v5`: `cape_width-0.9` (score `7`)
- `biped/v6`: `base` (score `7`)
- `biped/v7`: `base` (score `6`)
- `cat/v1`: `base` (score `4`)
- `cat/v2`: `base` (score `4`)
- `dog/v1`: `base` (score `6`)
- `dragon/v1`: `llm_r1_nemotron-3-ultra-550b-a5_0` (score `5`)
- `dragon/v2`: `base` (score `5`)
- `dragon/v3`: `base` (score `2`)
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

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **23** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/29 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 86.0/100 | 0/31 | `cat/v1`, `cat/v2`, `dog/v1` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (head_loft-type part) Avoid head reads as bird beak, not dragon snout — reshape snout into blunt dragon muzzle
  - (ear_R-type part) Proactively include: proper ear shape and positioning
  - Proactively include: sculpted equine features, muzzle, nostrils, and jawline; oversized rectangular block head with no sculpted muzzle or equine features -> replace block head with sculpted equine head including define
  - Proactively include: natural curve, taper, and muscle definition; thick segmented column lacking natural curve and taper -> reshape neck into smooth curved cylinder tapering from chest to head
  - (tail_1-type part) Proactively include: volume and hair mass; thin wire-like tail lacking volume or hair mass -> give tail tapered volume with hair-like geometry
- **Torso, Outerwear & Layering:**
  - (torso_loft-type part) Avoid overly round, egg-like body lacking dragon mass — flatten belly and add chest volume
  - Proactively include: ribcage volume and pectoral definition; flat rectangular chest lacking ribcage volume -> add rounded ribcage volume to chest
  - Proactively include: hip structure and rounded volume; blocky pelvis lacking hip structure -> sculpt pelvic bone structure with hip definition
  - Avoid flat rectangular chest lacking ribcage volume — add rounded ribcage volume to chest
  - Avoid blocky pelvis lacking hip structure — sculpt pelvic bone structure with hip definition
- **Limbs, Joints & Footwear:**
  - Proactively include: entire tail spade geometry; Floating/disconnected part 'tail_spade' is 0.254m away from nearest body part 'torso_loft'. -> Translate 'tail_spade' by [-0.254, +0.000, +0
  - (wing_finger_4_L-type part) Proactively include: distinct wing finger geometry
  - (wing_arm_L-type part) Avoid wings are tiny vertical nubs, not lateral membranes — extend wing arms laterally and add membrane planes
  - (shin_FR-type part) Proactively include: lower leg taper and hoof
  - Avoid uniform cylindrical stick legs with no joint definition, muscle mass, or hoof geometry — add distinct thigh/shin segments with joint bends and modeled hooves
- **Held Props, Sockets & Attachments:**
  - Mesh 'shield' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Floating/disconnected part 'shield' is 0.742m away from nearest body part 'thigh_L'. -> Translate 'shield' by [+0.000, +0.000, -0.742]m (or bridge it with a connector) to attach to 'thigh_L'
  - (helmet_nasal-type part) Proactively include: rounded nose guard tip
  - (helmet_bevor-type part) Proactively include: chin guard definition
  - (eye_L-type part) Proactively include: sculpted eye socket, pupil detail, eyelid
- **Materials, PBR Contrast & Surface Detail:**
  - Proactively include: Mesh 'back_leg_upper_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'back_leg_upper_R' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Floating/disconnected part
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
  - (cuirass_shell-type part) Proactively include: plate rivet detail
  - (torso_mail-type part) Proactively include: chain-link surface detail under plate
  - Proactively include: Mesh 'front_leg_lower_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'front_leg_lower_R' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint gaps and secondary armor overlap
  - (knight-type part) Proactively include: tighter joint clearance and secondary silhouette detail
  - (thigh_FR-type part) Proactively include: muscle mass and joint definition
- **General Multi-Part Geometry:**
  - (snout_loft-type part) Proactively include: blunt dragon muzzle volume, jaw separation
  - (wing_membrane_L-type part) Proactively include: flat membrane planes between fingers
  - Proactively include: entire sculpted muzzle geometry with nostrils and mouth
  - (spine-type part) Proactively include: natural curvature and vertebral definition
  - (tail_2-type part) Proactively include: tapered end and natural curve

### Latest Distilled Field Lessons
- [dragon/v3 wing_arm_L] missing for 100/100: lateral wing arm bones, proper shoulder attachment; wings are tiny vertical nubs, not lateral membranes -> extend wing arms laterally and add membrane planes
- [dragon/v3 torso_loft] overly round, egg-like body lacking dragon mass -> flatten belly and add chest volume
- [dragon/v3 tail_loft] tail tapers too thin and lacks spade -> widen tail base and add tail spade geometry
- [dragon/v3 head_loft] head reads as bird beak, not dragon snout -> reshape snout into blunt dragon muzzle
- [dragon/v3 claw_front_L] feet are stubby yellow blocks, barely clearing ground -> model distinct toes and raise belly clearance
- [quadruped/v4 head] missing for 100/100: sculpted equine features, muzzle, nostrils, and jawline; oversized rectangular block head with no sculpted muzzle or equine features -> replace block head with sculpted equine hea
- [quadruped/v4 muzzle] missing for 100/100: entire sculpted muzzle geometry with nostrils and mouth
- [quadruped/v4 neck] missing for 100/100: natural curve, taper, and muscle definition; thick segmented column lacking natural curve and taper -> reshape neck into smooth curved cylinder tapering from chest to head
- [quadruped/v4 legs] uniform cylindrical stick legs with no joint definition, muscle mass, or hoof geometry -> add distinct thigh/shin segments with joint bends and modeled hooves
- [quadruped/v4 tail] thin wire-like tail lacking volume or hair mass -> give tail tapered volume with hair-like geometry
