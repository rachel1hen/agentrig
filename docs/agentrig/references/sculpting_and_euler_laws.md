# AgentRig Reference — Sculpting Primitives, Euler XYZ Direction Laws & Engine Traps

## Local Axis & Euler XYZ Orientation Table
Every cylindrical/tapered primitive (`capsule`, `cylinder`, `cone`, `lathe`, `loft`) is built along its **local `+Z` axis**. Rotate explicitly in `[rx, ry, rz]` degrees:

| Desired World Direction | `rot` (deg, XYZ) | Typical Part |
|---|---|---|
| Straight UP (`+Z`) | `[0.0, 0.0, 0.0]` | Torso, upright legs, shins, pillars, columns, bottles |
| Forward (`+X`) | `[0.0, 90.0, 0.0]` | Quadruped spine, snout, rifle barrel |
| Backward (`-X`) | `[0.0, -90.0, 0.0]` | Tail extending backward, swept plume |
| Left (`+Y`) | `[-90.0, 0.0, 0.0]` | Left outstretched arm or left wing spar (`_L` with `mirror_y: true`) |
| Right (`-Y`) | `[90.0, 0.0, 0.0]` | Right-only asymmetric prop |
| Angled Left-Up (45 deg) | `[-45.0, 0.0, 0.0]` | Raised wing spar or raised arm |
| Angled Back-Down | `[0.0, -125.0, 0.0]` | Drooping quadruped tail |

- **Vertical Limb Orientation Lock:** Upright legs, thighs, shins, calves, ankles, pillars, and columns (`loft`, `cylinder`, `cone`, `capsule`) MUST stay vertical with **`rot: [0.0, 0.0, 0.0]`** (small pitch `±15 deg` max). **NEVER** apply `rot: [0, 90, 0]` to an upright leg—that lays the segment sideways along `+X` as a floating horizontal oval.

## Zero Floating Parts, Craft & Game-Engine Crispness Laws
1. **Strict Parent Attachment & Overlap:** Every non-root part MUST declare `attach_to: <parent>` and interpenetrate/overlap its parent by `5–10%` of radius (`gap <= 0.004m`, target `-0.008m` seating depth). Never leave floating spheres, detached ovals, or gapped feet/paws.
2. **20+ Layered Sub-Parts & Zero Raw Box Blobs:** Build hero assets with `20+` layered parts (trim rings, bevels, buckles, rivets, talons, brow ridges, recessed eye sockets, connected wing spars/membranes, battlements/merlons). Use `loft`, `lathe`, `sweep`, and `bevel_box`; never glue flat sticker boxes or raw blocks.
3. **Crisp Silhouette Edge Creasing:** Apply `crease_deg: 35–55` on armor plates, architecture, trim rings, and mechanical edges. Use `subdiv_levels: 1` **ONLY** on organic curves (flesh, limbs, snouts), never globally over hard-surface forms.
4. **Integrated Terrain Bases (`Z = 0`):** Grounded assets rest cleanly at `ground_z = 0.0` (`±0.015m`); plinths and architecture sit on integrated `Z = 0` terrain foundations (never floating flat platters).
5. **Wing & PBR Texture Rules:** Bake `512px–1024px` PBR maps (`mesh_tex_size: 512` -> `--tex-size 512`, or `size=1024`; NEVER ship `<= 256px`). Dragon/bat wing membranes MUST use `stitched_leather` or `scales_chitin` (NEVER plaid `woven_cloth`).
6. **Symmetry Hygiene & Sockets:** Paired left parts sit at `at[1] > 0` with `_L` + `mirror_y: true` (never also emit `_R`). Midline (`y = 0`) parts keep `mirror_y: false`. Attach held props to positive `+Z_local` limb tail sockets.

## Rust Companion (`agentrig-kit`) & BoneDry `.bd` Engine Traps
- `agentrig-kit sculpt <blueprint.yml> --tex-size 512 --out mesh.glb` — deterministic `512px+` PBR sculpted GLB.
- `agentrig-kit critic <blueprint.yml>` — fast geometric & `attach_to` connectivity audit (catches `> 0.015m` gaps, symmetry, ground clearance).
- `agentrig-kit graft --rig rig.glb --mesh mesh.glb --out final.glb` — transfers BoneDry rig/clips onto high-detail sculpted meshes.
- **BoneDry `.bd` DSL Operator Contract:** Valid `.bd` 3D part ops are ONLY `part_box`, `part_cyl`, `part_capsule`, `part_gear`, `part_biped`. **NEVER** invent `part_cylinder`, `part_beveled_box`, `part_irregular_platform`, or `part_cone`.
  - In `.bd` scripts, `part_cyl("name", r=R, h=H, axis=z, at=(x,y,z), rot=(rx,ry,rz), color=(r,g,b))` REQUIRES `r=` and `h=` (no `r1`/`r2`/`r_bottom`/`r_top`; reserve `r_bottom`/`r_top` for `meshkit` / `agentrig-kit` blueprint `cone`).
  - **Omit `state_machine()` completely on single-clip packs**; on multi-clip packs, transitions MUST reference only clips declared in `pack_clips([...])`.
- See `NIM_GUIDE.md` for NVIDIA NIM routing & CPU `llama.cpp` fallback (`verify/improve/providers.yml`). Never emit `window.alert`, `subprocess` in mesh scripts, or commented-out `// skeleton()`, and keep `crates/` untouched.
