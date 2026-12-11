# `verify/meshkit` & Blender Asset Bridge Reference

`verify/meshkit` lets any AI model build high-detail curved, beveled, UV-mapped,
and PBR-textured 3D game assets in pure Python + NumPy using BoneDry's canonical
coordinate contract, without changing `crates/` or requiring local Blender.

---

## Coordinate & Axis Contract

- **BoneDry Z-up meters:** `+X` forward, `+Y` left, `-Y` right, `+Z` up, floor at `Z = 0`.
- `write_glb()` converts cleanly to glTF RH Y-up `(x, z, -y)` (determinant `+1`, outward CCW winding preserved).
- Every `MeshPart` must carry a **unique name** so `verify/glb_graft.py` can match each skinned or rigid mesh back to the `bonedry` export and restore `TEXCOORD_0`, native `TANGENT`, and embedded PNG PBR textures across `.glb`, `.godot.glb`, `.unity.glb`, and `.ue.glb`.

---

## Geometry Primitives (`from meshkit import ...`)

| Function | Purpose | Key Options |
|---|---|---|
| `box_beveled(name, size, material=...)` | Chamfered/rounded armor plates, buckles, pommels, stone trim | `bevel`, `segs`, `at`, `rot`, `crease_deg=48` |
| `lathe(name, profile_rz, material=...)` | Revolved helmets, crowns, fauld skirts, spires, horns, hooves | `segs`, `oval=(rx,ry)`, `axis='z'|'x'|'y'`, `crease_deg` |
| `loft(name, stations, material=...)` | Multi-station organic/armored limbs, cuirass, horsehair plumes, draped silhouettes | `pos`, `rx`/`ry`, `front_bulge`, `yaw_deg`, `segs` |
| `extrude_poly(name, poly_xy, depth, material=...)` | Beveled 2D contours: shields, crests, tabards, crossguards, arches | `bevel`, `arch_bend_x`, `at`, `rot` |
| `cone(name, r_bottom, r_top, h, material=...)` | Tapered rerebraces, spires, lance tips | `segs`, `axis` |
| `sphere(name, r, material=...)` | Sculpted cranium, pauldrons/couter caps, rivets, pommels | `scale=(sx,sy,sz)`, `rings`, `segs` |
| `torus(name, major_r, minor_r, material=...)` | Gorgets, collar rings, belt buckles | `major_segs`, `minor_segs` |
| `subdivide_loop(part, levels=1, crease_deg=45)` | Crease-aware Loop triangle subdivision (Hoppe/DeRose crease & corner rules; `4×` tris/level) | Also available via `subdiv_levels=1..2` kwarg on any primitive |
| `taubin_smooth(part, passes=2, crease_deg=45)` | Volume-preserving, crease-preserving Taubin smoothing (`λ=0.2863, μ=-0.3008`, `<0.1%` volume drift) | Also available via `smooth_passes=1..8` kwarg on any primitive |
| `mirror_y(part, name)` / `asm.add_both(part_l)` | Exact Left (`+Y`) -> Right (`-Y`) symmetry mirror preserving outward winding | Suffix `_L` -> `_R` |

---

## Procedural PBR Textures (`bake_material`)

```python
mat = bake_material(
    "forged_steel",          # or blackened_steel | gilded_gold | chainmail |
                             # stitched_leather | woven_cloth | cream_tabard |
                             # polished_wood | carved_stone | skin_warm
    name="steel_plate",
    tint=(0.56, 0.62, 0.70),
    double_sided=False,
    size=256,
)
```

Each material embeds three deterministic RGBA PNG maps directly inside the `.glb`:
1. `baseColorTexture` (albedo with micro-pattern modulation)
2. `metallicRoughnessTexture` (glTF standard: Green channel = roughness, Blue = metallic)
3. `normalTexture` (Sobel tangent-space normal map from heightfield)

---

## Canonical Biped Joint Landmarks (`BIPED_BONES`)

All armor/anatomy parts bound with `skeleton() + bind_skin()` **must** follow these rest centers so locomotion loops close cleanly (`LOOP_SEAM_ROT`):

- `pelvis`: `(0.0, 0.0, 0.88) -> (0.0, 0.0, 1.06)` (`tag="pelvis"`)
- `spine`: `(0.0, 0.0, 1.06) -> (0.0, 0.0, 1.28)` (`tag="spine"`)
- `chest`: `(0.0, 0.0, 1.28) -> (0.0, 0.0, 1.48)` (`tag="chest"`)
- `head`: `(0.0, 0.0, 1.48) -> (0.0, 0.0, 1.68)` (`tag="head"`)
- `thigh_L/R`: `(0.0, ±0.11, 0.88) -> (0.0, ±0.11, 0.46)` (`tag="leg_L/R"`)
- `shin_L/R`: `(0.0, ±0.11, 0.46) -> (0.0, ±0.11, 0.05)` (`tag="leg_L/R"`)
- `foot_L/R`: `(0.0, ±0.11, 0.05) -> (0.11, ±0.11, 0.04)` (`tag="foot_L/R"`)
- `upper_arm_L/R`: `(0.0, ±0.21, 1.38) -> (0.0, ±0.36, 1.13)` (`tag="arm_L/R"`)
- `forearm_L/R`: `(0.0, ±0.36, 1.13) -> (0.0, ±0.48, 0.90)` (`tag="arm_L/R"`)

---

## Optional Blender `bpy` Mode

Set `mesh_runner: blender` in `manifest.yml` to run a Blender Python script via
`$BONEDRY_BLENDER -b --factory-startup --python <mesh_script> -- --out <mesh.glb>`:

- Export in standard glTF RH Y-up meters (keep one material per named mesh object,
  avoid multi-primitive meshes so `glb_graft.py` matches 1:1).
- Apply all object transforms before glTF export or ensure world origins align with the
  canonical skeleton pose.
