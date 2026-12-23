# AgentRig Reference — Sculpting Primitives, Euler XYZ Direction Laws & Engine Traps

## Local Axis & Euler XYZ Orientation Table
Every cylindrical/tapered primitive (`capsule`, `cylinder`, `cone`, `lathe`, `loft`) is built along its **local `+Z` axis**. Rotate explicitly in `[rx, ry, rz]` degrees:

| Desired World Direction | `rot` (deg, XYZ) | Typical Part |
|---|---|---|
| Straight UP (`+Z`) | `[0.0, 0.0, 0.0]` | Torso, upright legs, shins, pillars, columns, bottles |
| Forward (`+X`) | `[0.0, 90.0, 0.0]` | Quadruped spine, snout, horizontal vehicle `body_shell` loft |
| Backward (`-X`) | `[0.0, -90.0, 0.0]` | Tail extending backward, swept plume |
| Left (`+Y`) | `[-90.0, 0.0, 0.0]` | Left outstretched arm, left wing spar, lateral wheel lathe (`mirror_y: true`) |
| Right (`-Y`) | `[90.0, 0.0, 0.0]` | Right-only asymmetric prop |
| Angled Left-Up (45 deg) | `[-45.0, 0.0, 0.0]` | Raised wing spar or raised arm |
| Angled Back-Down | `[0.0, -125.0, 0.0]` | Drooping quadruped tail |

- **Vertical Limb Orientation Lock:** Upright legs, thighs, shins, calves, ankles, pillars, and columns (`loft`, `cylinder`, `cone`, `capsule`) MUST stay vertical with **`rot: [0.0, 0.0, 0.0]`** (small pitch `±15 deg` max). **NEVER** apply `rot: [0, 90, 0]` to an upright leg—that lays the segment sideways along `+X` as a floating horizontal oval.
- **Horizontal Vehicle Lofts Along `+X`:** When building a car `body_shell_loft` with `rot: [0, 90, 0]` and local `stations.z` in `[0..L]`, anchor `at[0] = -0.5 * L` so the chassis spans `[-L/2 .. +L/2]` symmetrically around the wheelbase at `X = 0`.

## Organic Botanical & 8k Sculpting Primitives (`agentrig-kit`)
- **`botanical_branch`:** Spline branch tree with flared root buttress flutes (`flute_count`, `flute_amp`), tapered `[x, y, z, r]` control points anchored flush at root `z = ground_z`, recursive organic forks (`fork_depth: 1..3`, `fork_count: 2..4`), Loop subdivision (`subdiv_levels: 1..2`), and Taubin smoothing (`smooth_passes: 2`). Use with `material: tree_bark`.
- **`leaf_spray`:** Natural multi-twig botanical foliage cluster (`leaf_style: oak | maple | pine | palm | willow`, `leaf_count: 150..220`, `spread: [sx, sy, sz]`, `leaf_len`, `leaf_width`, `twig_branches: 4..6`) generating curved 3D veined leaves (`foliage_leaf`, `doubleSided: true`). Never use raw `box`, `capsule`, or `sphere` blobs for trees!

## Zero Floating Parts, Smoothness & Game-Engine Laws
1. **Strict Parent Attachment & Overlap:** Every non-root part MUST declare `attach_to: <parent>` and interpenetrate/overlap its parent by `5–10%` of radius (`gap <= 0.004m`, target `-0.008m` seating depth). Never leave floating spheres, detached ovals, or gapped feet/paws/boughs.
2. **Smooth 8k Curves vs Hard-Edge `crease_deg`:**
   - **Smooth Vehicles, Organics, Creatures, Trees (`>=4k–8k`):** Use multi-station `loft` / `lathe` / `botanical_branch` with high `segments: 24..36`, `subdiv_levels: 1..2`, `smooth_passes: 2..3`, and **omit low `crease_deg`** so curved fenders, coachwork, muscles, and trunks stay mirror-smooth with zero sharp faceting.
   - **Hard-Surface Plates & Architecture:** Apply `crease_deg: 35–55` ONLY on armor plates, stone battlements, trim rings, and mechanical bevels where crisp corners are intentional.
3. **Integrated Terrain Bases & Grounding (`Z = 0`):** Grounded feet, wheels, plinths, and tree root collars rest cleanly at `ground_z = 0.0` (`±0.015m`). Sports cars/supercars preserve realistic low aero sill/undertray clearance (`>= 0.055m`) without false truck-chassis warnings.
4. **PBR Texture Rules (`>= 512px`):**
   - `ceramic_gloss`: flat zero-ripple heightmap clearcoat (`metallic: 0`, smooth paint gloss for supercars & porcelain).
   - `tree_bark` + `foliage_leaf`: furrowed wood grain + veined double-sided leaf albedo/normal maps.
   - Creature wing membranes MUST use `stitched_leather` or `scales_chitin` (NEVER plaid `woven_cloth`).
5. **Symmetry Hygiene & Sockets:** Paired left parts sit at `at[1] > 0` with `_L` + `mirror_y: true` (never also emit `_R`). Midline (`y = 0`) parts keep `mirror_y: false`. Attach held props to positive `+Z_local` limb tail sockets.

## Rust Companion (`agentrig-kit`), Direct-Mesh & BoneDry `.bd` Traps
- `agentrig-kit sculpt <blueprint.yml> --tex-size 512 --out mesh.glb` — deterministic `512px+` PBR sculpted GLB (compiled statically via `x86_64-unknown-linux-musl` in CI so zero host GLIBC drift).
- `agentrig-kit critic <blueprint.yml>` — fast geometric & `attach_to` connectivity audit.
- **`pipeline_mode: direct_mesh`:** Exports `agentrig-kit` sculpted GLB directly (bypassing BoneDry completely) for static assets, supercars, props, architecture, and botanical trees.
- **`agentrig-kit graft --rig rig.glb --mesh mesh.glb --out final.glb`:** Only when skinned BoneDry animation clips are explicitly requested.
- **BoneDry `.bd` DSL Operator Contract (skinned `.bd` rigs only):** Valid `.bd` 3D part ops are ONLY `part_box`, `part_cyl`, `part_capsule`, `part_gear`, `part_biped`. **NEVER** invent `part_cylinder`, `part_beveled_box`, `part_irregular_platform`, or `part_cone`. Omit `state_machine()` completely on single-clip packs; multi-clip transitions reference only clips in `pack_clips([...])`.
- See `NIM_GUIDE.md` for NVIDIA NIM routing & CPU `llama.cpp` fallback (`verify/improve/providers.yml`). Keep `crates/` untouched.
