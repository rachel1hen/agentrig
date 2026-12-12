# AgentRig Skill Auto-Notebook

- **Run:** 8
- **Last stage:** promote
- **Benchmark attempts:** 0 (best score: 0/100)

## Proven Recipe Winners
- `Cat`: `base` (score `None`)
- `biped/v2`: `base` (score `None`)
- `biped/v4`: `greatsword_scale-0.85` (score `7`)
- `quadruped/v2`: `llm_r2_nemotron-3.5-lightning-3_1` (score `7`)
- `quadruped/v3`: `base` (score `6`)

## Proven Sweep Axes
- `greatsword_scale=0.85`
- `cape_width=0.58`
- `rewrite by nvidia/nemotron-3.5-lightning-30b-a3b`

## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **8** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `quadruped` | rigid | 5 | 94.6/100 | 0/24 | `quadruped/v2`, `quadruped/v3` | Verified `rigid` rig pipeline with 5 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (head-type part) Proactively include: Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Mesh 'head' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
- **Torso, Outerwear & Layering:**
  - Avoid SOCKET_shield_L on forearm_L has negative limb-axis offset y=-0.220m (extends backward toward torso instead of positive wrist/tail; use positive socket at.z) — set positive limb-tail socket at.z (e.g. +0.265 on for
  - Avoid PROP_greatsword on forearm_R has negative limb-axis offset y=-0.220m (extends backward toward torso instead of positive wrist/tail; use positive socket at.z) — set positive limb-tail socket at.z (e.g. +0.265 on for
  - Avoid PROP_shield on forearm_L has negative limb-axis offset y=-0.220m (extends backward toward torso instead of positive wrist/tail; use positive socket at.z) — set positive limb-tail socket at.z (e.g. +0.265 on forearm
  - Mesh 'chest' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Mesh 'belt' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
- **Limbs, Joints & Footwear:**
  - Asset lowest Z is -0.220m, expected ground_z=0.000m (off by -0.220m). -> Shift the asset/feet up by 0.220m along Z so min_z rests flush on ground_z=0.000m
  - Asset slightly off ground: min_z=-0.013m vs ground_z=0.000m. -> Adjust foot/base Z by +0.013m
  - Asset slightly off ground: min_z=-0.012m vs ground_z=0.000m. -> Adjust foot/base Z by +0.012m
- **Held Props, Sockets & Attachments:**
  - Mesh 'shield' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Floating/disconnected part 'shield' is 0.742m away from nearest body part 'thigh_L'. -> Translate 'shield' by [+0.000, +0.000, -0.742]m (or bridge it with a connector) to attach to 'thigh_L'
- **Materials, PBR Contrast & Surface Detail:**
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
- **General Multi-Part Geometry:**
  - Mesh 'cloth_hair' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Mesh 'greatsword' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Mesh 'stirrup_R' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Mesh 'breastplate_strap' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Mesh 'crupper' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script

### Latest Distilled Field Lessons
- [biped/v2 socket] PROP_greatsword on forearm_R has negative limb-axis offset y=-0.220m (extends backward toward torso instead of positive wrist/tail; use positive socket at.z) -> set positive limb-tail socket at.z (e.g. 
- [biped/v2 socket] PROP_shield on forearm_L has negative limb-axis offset y=-0.220m (extends backward toward torso instead of positive wrist/tail; use positive socket at.z) -> set positive limb-tail socket at.z (e.g. +0.2
- [biped/v4 greatsword] missing for 100/100: Run agentrig-kit graft or generate UVs in blueprint/mesh script.
- [biped/v4 cloth_cape] missing for 100/100: Run agentrig-kit graft or generate UVs in blueprint/mesh script.
- [quadruped/v2 pelvis] missing for 100/100: Run agentrig-kit graft or generate UVs in blueprint/mesh script.
- [quadruped/v2 spine] missing for 100/100: Run agentrig-kit graft or generate UVs in blueprint/mesh script.
- [quadruped/v2 chest] missing for 100/100: Run agentrig-kit graft or generate UVs in blueprint/mesh script.
- [biped/v4] promoted greatsword_scale-0.85 (quality 94.62): greatsword_scale=0.85
- [biped/v4] promoted cape_width-0.58 (quality 94.62): cape_width=0.58
- [quadruped/v2] promoted llm_r2_nemotron-3.5-lightning-3_1 (quality 94.62): rewrite by nvidia/nemotron-3.5-lightning-30b-a3b
