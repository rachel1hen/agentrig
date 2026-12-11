---
name: agentrig
description: >-
  Universal, model-size-agnostic (1B, 8B, 70B, 1T) skill for authoring,
  sculpting, rigging, animating, validating, and self-improving production 3D
  and 2D game assets on top of BoneDry. Works for any asset category:
  humanoids, creatures, quadrupeds, mechs, vehicles, animated props, and
  enterable environments.
---

# AgentRig — Universal Game & Animation Asset Skill (BoneDry)

This skill is designed so **any AI model (1B, 8B, or 1T)** produces a clean,
engine-ready, visually outstanding asset on the first or second pass by
following one strict pipeline and a compact set of non-negotiable invariants.

---

## Core Architecture (4-Stage Pipeline)

Do **NOT** stop at raw primitive blockouts or wireframe sheets when building
production 3D game assets:

```text
1. SCULPT + PBR TEXTURE (Python `verify/meshkit` OR Blender `bpy`)
     -> outputs multi-part `build/<asset>_mesh.glb` with beveled/lathed/lofted
        silhouettes, crease normals, `TEXCOORD_0` UVs, and baked PBR maps
        (albedo, metallicRoughness, normal) in Z-up meters.
2. RIG + SKIN + CLOTH + ANIMATE (`bonedry eval --strict --deny-warnings`)
     -> `body = load("build/<asset>_mesh.glb")` (or procedural `assembly()`)
     -> Skinned: `skeleton()` + tagged `bone()` + `bind_skin(mesh="body", res=32, mode="cor")`
     -> Rigid/Articulated: `rig_from_parts(root=...)` + `joint(...)`
     -> Props/FX: `socket(...)`, `equip(...)`, `cloth_cape(...)`, `cloth_hair(...)`
     -> Clips + `pack_clips([...])` + optional `state_machine(...)` + `lint(swept_collision=false)`
3. GRAFT UVs + TANGENTS + PBR MATERIALS (`verify/glb_graft.py` + `verify/glb_materials.py`)
     -> matches each mesh by unique name and restores UVs, tangents, and PBR
        textures across `.glb`, `.godot.glb`, `.unity.glb`, and `.ue.glb`.
4. VALIDATE + 3D STUDIO RENDER (`verify/glb_validate.py` + `verify/web/render_shots.mjs`)
     -> verifies finite geometry, normalized skin weights, valid sockets, real
        animation motion, and captures bone-free PBR turnaround views.
```

---

## Universal Quick-Start Contract (1B / 8B / 1T Safe)

Every BoneDry `.bd` script MUST obey these **8 hard syntax & spatial laws**:

1. **Pipe syntax only:** chain operators with `|` (never `.op()`).
2. **Leading zeros on all floats:** write `0.5`, `-0.25` (NEVER `.5` or `-.5`).
3. **Lowercase booleans & `//` comments:** `true` / `false`, `// comment` (NEVER `True`/`False` or `#`).
4. **Coordinate system:** right-handed **Z-up meters**, **`+X` forward**, **`+Y` left**, **`-Y` right**, **`Z = 0` ground**.
5. **Positive limb sockets:** `bone(head, tail)` aligns `+Z_local` along `tail - head`. Mount limb props at **`at=(0.0, 0.0, +len)`** — NEVER negative `at.z`.
6. **Every clip needs motion:** `pack_clips()` drops static clips with no motion operator. Even static buildings/props need one subtle motion op (e.g., `wind_sway` or `idle_breathe(amp=0.1)`).
7. **State machine rule:** omit `state_machine()` on 1-clip assets (`transitions=[]` emits an undeclared `SMTrans_0` in Godot).
8. **Strict lint is mandatory:** always validate under `--strict --deny-warnings`.

### Minimal Golden Templates (Copy & Adapt)

**A. Skinned Character / Humanoid / Creature**
```bd
body = load("build/asset_mesh.glb")
rig = skeleton()
  | bone("pelvis", head=(0.0, 0.0, 0.94), tail=(0.0, 0.0, 1.08), tag="pelvis")
  | bone("spine", parent="pelvis", head=(0.0, 0.0, 1.08), tail=(0.0, 0.0, 1.28), tag="spine")
  | bone("chest", parent="spine", head=(0.0, 0.0, 1.28), tail=(0.0, 0.0, 1.48), tag="chest")
  | bone("head", parent="chest", head=(0.0, 0.0, 1.56), tail=(0.0, 0.0, 1.78), tag="head")
  | bind_skin(mesh="body", res=32, mode="cor")
idle = rig | animate(name="idle", duration=2.0, fps=30, loop=true) | idle_breathe(amp=0.8)
pack = pack_clips([idle]) | lint(swept_collision=false)
```

**B. Rigid Articulated Asset (Quadruped / Mech / Vehicle / Turret)**
```bd
body = load("build/asset_mesh.glb")
rig = body
  | rig_from_parts(root="chassis", name="asset", density=850.0)
  | joint("j_head", parent="chassis", child="turret", type="hinge", axis=(0, 0, 1), range=(-45, 45))
idle = rig | animate(name="idle", duration=2.0, fps=30, loop=true) | idle_breathe(amp=0.35)
pack = pack_clips([idle]) | lint(swept_collision=false)
```

---

## Authoring Paid-Asset Quality 3D Models (Any AI Model)

Read `recipes/registry.yml` and [MESHKIT.md](MESHKIT.md) before writing geometry:

1. **Always sculpt curved/beveled/organic shapes with `mesh_script`:**
   - Declare `mesh_script: mesh.py` and `mesh_out: build/<name>_mesh.glb` in `manifest.yml`.
   - Use [`verify/meshkit`](../../verify/meshkit/__init__.py) (zero-Blender pure Python +
     NumPy, works on every runner) OR set `mesh_runner: blender` to run a Blender `bpy`
     script cleanly on CI.
   - Never leave raw sharp 90° cubes: use `box_beveled`, `lathe`, `loft` (multi-station
     taper & silhouette contour), `extrude_poly` (beveled emblems/fins/shields/plates),
     `sphere`, `cone`, `torus`, and `mirror_y`.
   - Split hard-surface creases (`crease_deg=42..55`) while keeping organic forms smooth
     (`crease_deg=None`).
2. **Always attach baked PBR textures (`bake_material`) — no flat plastic blocks:**
   - Pair contrasting materials (e.g., brushed/forged metal + matte leather/rubber/cloth +
     accent trim/emissive-style highlight) using procedural presets (`forged_steel`,
     `blackened_steel`, `gilded_gold`, `chainmail`, `stitched_leather`, `woven_cloth`,
     `cream_tabard`, `polished_wood`, `carved_stone`, `skin_warm`) so every part carries
     albedo, metallic/roughness, and Sobel normal maps.
3. **Anchor every rigged part to canonical joint coordinates:**
   - Ground contact rests cleanly at **`Z = 0`**; subject faces **`+X`** with **`+Y` left / `-Y` right**.
   - Keep `ROOT` auto-discovery in `mesh.py` so variant copies resolve `verify/meshkit`:
     `next(p for p in (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents) if (p / "verify" / "meshkit").exists())`.
   - Give every sculpted part a unique, descriptive `mesh["name"]` (e.g., `torso_plate`,
     `wing_spar_L`, `chassis_hull`) so `glb_graft.py` and `glb_materials.py` match cleanly.
4. **Always build 3 Silhouette Detail Layers (Primary -> Secondary -> Tertiary):**
   - **Primary (reads from afar):** unmistakable silhouette massing, tapered limbs/body,
     main hull/torso/wings/head/wheels/towers.
   - **Secondary (reads at gameplay distance):** layered plates, joints, belts, collars,
     fins, vents, saddle/packs, cloth capes/banners, mechanical pistons, roof tiers.
   - **Tertiary (reads in close-up):** bevel rims, rivets, ridges, crests, emissive trims,
     buckles, panel seams, arrow slits, and distinct material roughness contrast.
5. **Follow strict socket & facing conventions (never eyeball):**
   - **Limb/appendage sockets (`+Z_local`):** mount held props/tools/weapons at positive
     `at=(0.0, 0.0, +bone_len)` along the parent bone axis.
   - **Outward-facing extruded parts:** `meshkit.extrude_poly` extrudes `+Z_local` forward;
     under `rot=(90, 0, rz)`, `+Z_local` points along `(+sin(rz), -cos(rz), 0)`.
   - **Self-check multi-angle renders:** inspect `three_quarter.png`,
     `opposite_three_quarter.png`, `pose_action.png`, and `beauty.contact.png` for zero
     floating parts, outward-facing plates, grounded contact (`Z = 0`), and strong contrast.

---

## Rust Companion (`agentrig-kit`) — Blueprint-First Workflow (1B / 8B / 1T)

For maximum geometric craftsmanship and minute surface detail across **all** model sizes (1B, 8B, 70B, 1T), prefer authoring a compact declarative **YAML or JSON blueprint** (`blueprint.yml` / `blueprint.json`) sculpted by the standalone Rust binary `agentrig-kit` (`kit/agentrig-kit/`, completely isolated from upstream BoneDry crates):

```
blueprint.yml  ──▶  agentrig-kit sculpt  ──▶  build/mesh.glb  (fluted lofts, beveled plates, crease normals, UVs, tangents, 256px PBR PNGs)
                                                   │
pack.bd        ──▶  bonedry export       ──▶  <asset>.glb + .godot/.unity/.ue + .usda
                                                   │
               ──▶  agentrig-kit graft   ──▶  restores UVs, native-space TANGENTs & embedded PBR maps on every exported GLB
               ──▶  agentrig-kit critic  ──▶  <10 ms geometric/grounding/floating-part/rigging JSON findings[]
```

- **Why YAML/JSON blueprints beat raw vertex arrays or fragile Python:** A 1B/8B model stays within a small, deterministic schema (~600 tokens via `agentrig-kit schema --compact`) while Rust generates thousands of watertight triangles, micro-fluting (`flute_count` + `flute_amp`), beveled chamfers, `crease_deg` hard/smooth splits, symmetric `mirror_y` reflection, Mikktspace tangents, and 256×256 procedural PBR maps (albedo + cavity AO + edge wear, metallicRoughness, tangent-space normal maps) across 14 presets (`forged_steel`, `brushed_titanium`, `blackened_steel`, `gilded_gold`, `chainmail`, `stitched_leather`, `matte_rubber`, `woven_cloth`, `cream_tabard`, `polished_wood`, `carved_stone`, `ceramic_gloss`, `skin_warm`, `emissive_accent`).
- **Auto-detection:** Set `mesh_blueprint: blueprint.yml` in `manifest.yml` (or simply drop `blueprint.yml` / `blueprint.json` in the recipe directory with no `mesh_script`). `verify/run_pipeline.py` and `verify/improve/` auto-detect blueprints alongside existing `mesh.py` recipes.
- **Instant geometric feedback:** Run `agentrig-kit critic --in out/<asset>.glb --blueprint blueprint.yml --json` to catch floating parts (`attach_to` + connected-component gap scan), off-ground `min_z`, degenerate faces, NaN vertices, and bad skin weights in milliseconds.
- **Build locally (isolated from BoneDry):**
  ```bash
  cargo build --manifest-path kit/Cargo.toml --release
  kit/target/release/agentrig-kit schema --compact
  ```

## Recipe Contract & Files

```text
recipes/<kind>/v<next>/
  mesh.py          # builds build/<name>_mesh.glb (via verify/meshkit or bpy)
  <kind>_pack.bd   # load("build/<name>_mesh.glb") | skeleton()/rig_from_parts() | pack_clips()
  manifest.yml     # exports, expect (rig_mode, clips_count, animations_min), judge_canary + judge_questions
  improve.yml      # optional promotion-resilient sweep axes (pattern regexes, not hardcoded literals)
```

Recipes with `improve.yml`, `improve: true`, or (`mesh_script` + `judge_questions`) are
automatically discovered by the self-improvement loop regardless of asset kind.

---

## Running Verification

```bash
# 1. Generate mesh, run BoneDry strict export, graft UVs/textures, validate, render 3D views
python3 verify/run_pipeline.py --manifest recipes/<kind>/v1/manifest.yml \
  --outdir out/<kind>_v1 --report out/<kind>_v1.verdict.json --no-judge

# 2. Standalone bone-free 3D PBR turnaround renders (three.js + Chromium)
node verify/web/render_shots.mjs --file out/<kind>_v1/<kind>.glb --outdir out/<kind>_v1/renders

# 3. Hermetic test suites (no API key required)
python3 verify/test_glb_validate.py
python3 verify/test_improve.py
```

Exit codes for `run_pipeline.py`: `0` pass, `1` fail, `2` judge inconclusive, `3` skipped.

---

## NVIDIA NIM & Critical Engine Traps

See [NIM_GUIDE.md](NIM_GUIDE.md) for provider configuration (`providers.yml`, canary selection,
vision fallback, capacity retries, and `which_models.py`). Critical traps from `recipes/registry.yml`:

- `--strict --deny-warnings` is mandatory (`FLOOR_PENETRATION`, `FOOT_SLIDE`, `LDLJ_JERK_SPIKE`).
- `--out` and `load("...")` resolve relative to the **`.bd` script's directory**; always pass absolute `--out` paths.
- `walk_cycle` / `run_cycle` require `skeleton() + bone(..., tag=) + bind_skin(mesh=...)`; `quadruped_gait` looks up exact link names (`pelvis`, `spine`, `chest`, `neck`, `head`, `thigh_FL..shin_BR`).
- Single-clip rigs must **omit `state_machine()`**.
- **Unity import** requires an activated seat (batchmode exits `198`); Blender 4/5, Godot 4.4, and three.js are the automated import oracles.
