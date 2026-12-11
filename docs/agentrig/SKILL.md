---
name: agentrig
description: >-
  Build verified, textured, game-ready 3D assets, characters, creatures, props,
  and animations on top of BoneDry (sculpted multi-part .glb or Blender bpy
  geometry -> BoneDry rigging, IK, cloth & collision lint -> UV/PBR texture
  graft -> Godot/Unity/UE5/glTF/USD export + 3D studio beauty renders). Use when
  asked to generate 3D game models, character packs, rigs, or animation exports.
---

# AgentRig — 3D Game Asset Production Skill

AgentRig sits **on top of** upstream `wrong-nebula/bonedry` (`crates/` and `addons/` are
never edited). BoneDry supplies headless skeletal binding, IK/locomotion, XPBD cloth,
deterministic lint, and multi-engine export. AgentRig supplies the **3D modeling,
procedural PBR texturing, UV/texture grafting, bone-free studio rendering, multi-engine
import verification, and NVIDIA NIM improve loop** that turn raw `.bd` primitives into
game-ready 3D assets.

---

## Core Architecture (Read First)

Do **NOT** settle for naive `part_box` / `part_cyl` blockouts or 2D wireframe
`*.contact.png` sheets when producing real 3D game assets:

```text
1. SCULPT + TEXTURE (Python `verify/meshkit` OR Blender 4.5.5 `bpy`)
     -> outputs multi-part `build/<asset>_mesh.glb` with beveled/lathed/lofted
        3D silhouettes, crease normals, `TEXCOORD_0` UVs, and embedded PNG PBR
        maps (albedo, metallicRoughness, normal) aligned to Z-up meters.
2. RIG + SKIN + CLOTH + ANIMATE (`bonedry eval --strict --deny-warnings`)
     -> `hero_body = load("build/<asset>_mesh.glb")`
     -> tagged `skeleton()` + `bone()` + `bind_skin(mesh="hero_body", res=32, mode="cor")`
     -> `socket()` / `equip()` + `cloth_cape()` / `cloth_hair()` + clips + `state_machine()`
     -> exports `.glb`, `.godot.glb`, `.godot.tscn`, `.unity.glb`, `.ue.glb`, `.usda`, `.ue.usda`
3. GRAFT UVs + TANGENTS + PBR TEXTURES (`verify/glb_graft.py` + `verify/glb_materials.py`)
     -> automatically matches each mesh part by name and restores `TEXCOORD_0`,
        hand-computed native `TANGENT` vectors, and PBR textures across `.glb`,
        `.godot.glb`, `.unity.glb`, and `.ue.glb`.
4. VALIDATE + 3D BEAUTY RENDER (`verify/glb_validate.py` + `verify/web/render_shots.mjs`)
     -> checks finite attributes, weights summing to 1, `JOINTS_0` bounds, anims
     -> captures 8 bone-free WebGL PBR studio views (`beauty.contact.png` + `shots/*.png`)
        with PMREM reflections, soft contact shadows, and animated clip poses.
```

> Heavy builds, Blender/Godot/three.js imports, and LLM loops run in GitHub Actions
> (`.github/workflows/agentrig.yml`). Keep laptop checks fast (`test_glb_validate.py`,
> `test_improve.py`, single-recipe checks).

---

## Authoring Paid-Asset Quality 3D Models (Any AI Model)

Read `recipes/registry.yml` and [MESHKIT.md](MESHKIT.md) before writing geometry:

1. **Always sculpt curved/beveled/organic shapes with `mesh_script`:**
   - Declare `mesh_script: mesh.py` and `mesh_out: build/<name>_mesh.glb` in `manifest.yml`.
   - Use [`verify/meshkit`](../../verify/meshkit/__init__.py) (zero-Blender pure Python +
     NumPy, works on every runner) OR set `mesh_runner: blender` to run a Blender `bpy`
     script inside `$BONEDRY_BLENDER` cleanly on CI.
   - Never leave raw sharp 90° cubes: use `box_beveled`, `lathe`, `loft` (multi-station
     taper + muscular/pectoral bulge), `extrude_poly` (beveled emblems/crests/shields),
     `sphere`, `cone`, `torus`, and `mirror_y`.
   - Split sharp armor creases (`crease_deg=42..55`) while keeping organic limbs/domes
     smooth (`crease_deg=None`).
2. **Always attach baked PBR textures (`bake_material`) — no plastic toy colors:**
   - Use procedural presets (`forged_steel`, `blackened_steel`, `gilded_gold`,
     `chainmail`, `stitched_leather`, `woven_cloth`, `cream_tabard`, `polished_wood`,
     `carved_stone`, `skin_warm`) so every part carries albedo, metallic/roughness,
     and Sobel height-derived tangent normal maps.
3. **Anchor every rigged limb to BoneDry canonical coordinates:**
   - Characters stand on **`Z = 0`**, facing **`+X`**, with **`+Y` left / `-Y` right**.
   - Place limb joints & part centers directly on `BIPED_BONES` or `QUADRUPED_BONES`
     (see [MESHKIT.md](MESHKIT.md)) so `walk_cycle`, `run_cycle`, `quadruped_gait`,
     and `swing_attack` pass `--strict --deny-warnings` without `LOOP_SEAM_ROT` or
     `FLOOR_PENETRATION`.
4. **Add silhouette layers (Primary -> Secondary -> Tertiary):**
   - **Primary:** anatomical torso taper (`loft`), helmet bowl + bevor, pauldrons, shield, weapon.
   - **Secondary:** overlapped waist faulds, belt, gorget collar ring, layered pauldron lames, tabard front/back panels, horsehair plume.
   - **Tertiary:** helmet brow band, nasal strip, cuirass center keel ridge, chest cross emblem, couter & poleyn knee cops, shield rim & boss.
   - Combine sculpted body armor in `hero_body` (`bind_skin`) with live XPBD cloth (`cloth_cape`, `cloth_hair`) and `socket()` / `equip()` props.
5. **Follow strict socket & facing conventions (never eyeball):**
   - **Limb sockets (`+Z_local`):** BoneDry aligns each `bone(head, tail)` `+Z_local` from `head -> tail`. Always mount hand weapons/tools at **`at=(0, 0, +bone_len)`** (e.g. `at=(0.0, 0.0, 0.265)` on `forearm_R`) so the grip sits inside the gauntlet — never negative `at.z`, which places props inside the elbow/chest.
   - **Shield & outward-facing plate normals:** `meshkit.extrude_poly` extrudes `+Z_local` forward; `rot=(90, 0, rz)` orients `+Z_local` along `(+sin(rz), -cos(rz), 0)`. Mount left-arm shields at `rz ~ 130°..150°` (`+X, +Y` outward-forward) with the boss in front and `gauntlet_L` + grip bar behind.
   - **Self-check multi-angle renders:** Visually inspect `three_quarter.png`, `opposite_three_quarter.png`, `pose_action.png`, and `beauty.contact.png` to verify zero floating weapons, outward-facing shields, grounded feet/hooves (`Z = 0`), and readable silhouettes before finishing.

---

## Recipe Contract & Files

```text
recipes/<kind>/v<next>/
  mesh.py          # builds build/<name>_mesh.glb (via verify/meshkit or bpy)
  <kind>_pack.bd   # load("build/<name>_mesh.glb") | skeleton() | bind_skin() | pack_clips()
  manifest.yml     # exports, expect (rig_mode, clips_count, animations_min), judge_canary + judge_questions
  improve.yml      # optional sweep axes
```

Check [biped/v4](../../recipes/biped/v4/manifest.yml) for the reference textured Sovereign Knight implementation.

---

## Running Verification

```bash
# 1. Generate mesh, run BoneDry strict export, graft UVs/textures, validate, render 3D views
python verify/run_pipeline.py --manifest recipes/biped/v4/manifest.yml \
  --outdir out/biped_v4 --report out/biped_v4.verdict.json --no-judge

# 2. Standalone bone-free 3D PBR turnaround renders (three.js + Chromium)
node verify/web/render_shots.mjs --file out/biped_v4/biped.glb --outdir out/biped_v4/renders

# 3. Hermetic test suites (no API key required)
python verify/test_glb_validate.py
python verify/test_improve.py
```

Exit codes for `run_pipeline.py`: `0` pass, `1` fail, `2` judge inconclusive, `3` skipped (missing engine or judge key).

---

## NVIDIA NIM & Critical Traps

See [NIM_GUIDE.md](NIM_GUIDE.md) for the complete NIM configuration reference (`providers.yml`, canary selection, vision fallback, capacity retries, and `which_models.py`). Critical engine traps from `recipes/registry.yml`:

- `--strict --deny-warnings` is mandatory (`FLOOR_PENETRATION`, `FOOT_SLIDE`, `LDLJ_JERK_SPIKE`).
- `--out` resolves relative to the **`.bd` script's directory**; always pass absolute paths.
- `load("...")` in `.bd` resolves relative to the `.bd` script's directory (and preserve exact unique `mesh["name"]` per sculpted part for `glb_graft.py`).
- `walk_cycle` / `run_cycle` require `skeleton() + bone(..., tag=) + bind_skin(mesh=...)` (tags have no name fallback); `quadruped_gait` looks up exact link names (`pelvis`, `spine`, `chest`, `neck`, `head`, `thigh_FL..shin_BR`).
- Single-clip rigs (e.g. static castles) must **omit `state_machine()`** — zero-transition `state_machine` emits undeclared `SMTrans_0` in `.godot.tscn`.
- **Unity import** remains blocked without an activated seat (batchmode exits `198`); Blender 4/5, Godot 4.4, and three.js are the automated import oracles.
