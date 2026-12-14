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

## Core Architecture (5-Stage Studio Asset Creation & Verification Pipeline)

Every new asset — regardless of complexity or subject (Orc, Dragon, Cat, Mech, Vehicle, Castle, Prop) — MUST follow this disciplined **5-Stage Creation Workflow** before export and delivery:

1. **Stage 1 — Visual Understanding & Saved Design Spec (`design_spec.yml`)**:
   - Before writing a single 3D coordinate, study and record what makes the subject unmistakably recognizable across three-quarter, side-profile, and front views.
   - Persist `design_spec.yml` inside the recipe directory with:
     - **Visual understanding**: silhouette outline, posture, spine orientation (upright biped vs. horizontal quadruped/creature vs. architectural), and iconic landmarks.
     - **Target proportions & clearance**: `length_x`, `width_y`, `height_z`, and `torso_bottom_z` ground clearance in meters.
     - **Skeleton landmark map**: ordered primary structural blocks with parent anchors, `extends_along` (`+X`/`-X`/`+Y`/`+Z`/`-Z`), verified Euler `rot_deg`, and `mirror_y` symmetry.
     - **Skin, tone & PBR material palette**: primary skin/hide/hull base tone (RGB + material preset), secondary armor/cloth/trim contrast tones, roughness/metallic contrast targets, and focal accents.
     - **Saved visual checkpoints (`saved_points`)**: 5–8 falsifiable yes/no visual checks tagged by camera view and category (`silhouette`, `skeleton`, `mesh`, `skin_tone`), plus explicit subject-specific `anti_patterns`.
   - Distill reusable archetype proportions and anti-patterns into `skills/state.yml` and this `SKILL.md` so every future asset starts smarter.
2. **Stage 2 — Bare Skeleton Build & End-to-End Review Gate (`skeleton_blueprint.yml`)**:
   - **Connected Joint-Graph Authoring (inspired by MIT `cpp-3d-styles` `athlete.hpp`):** Prefer defining a hierarchical `joints` map (`at`, `parent`+`offset`, or 2-bone IK `ik_from`/`ik_to`/`bend`/`len_a`/`len_b`) and connecting limbs with `from_joint -> to_joint` + tapered `rings`, smooth Bezier `wire` curves, and `anchor_joint` props. `verify/improve/rig_styles.py` compiles this deterministically into exact local-zero `agentrig-kit` `loft` geometry with guaranteed joint overlap, eliminating floating limbs and upside-down legs by construction.
   - Inspect pure form in neutral clay/plaster before painting materials, and verify rigid bone lengths across poses with `audit_bone_length_drift` (ported from `check_bones.cpp`).
   - Build a clean neutral-toned **bare skeleton** first (pelvis, spine/ribcage frame, neck/skull block, articulated limbs, tail/wing spars, ground contact pads) matching every Stage 1 landmark and axis.
   - Run the **full 4-check skeleton review gate** BEFORE adding any mesh volume or skin:
     1. `agentrig-kit sculpt` + exact auto-reground to `Z = 0.0`.
     2. Structural audit (zero detached primary parts, exact Euler directions, proper ground clearance, orientation-aware torso ratios).
     3. `agentrig-kit critic` (zero critical/major geometry errors).
     4. Turnaround render (`verify/web/render_shots.mjs`) + vision judge review verifying the bare skeleton silhouette and proportions match Stage 1 landmarks.
   - Repair and re-review until the skeleton passes end-to-end; lock `skeleton_blueprint.yml` as the authoritative anchor before moving to Stage 3.
3. **Stage 3 — Mesh Covering Pass (Locked to Approved Skeleton)**:
   - Wrap sculpted organic anatomy or armored hard-surface volumes (`loft` with tapered stations, beveled plates, sculpted head/jaws, thin `extrude_poly` membranes/fins/weapons, secondary joint pads and props) directly over the approved skeleton coordinates.
   - Validate **Skeleton Anchor Lock** (bounding envelope, stance height, ground clearance, and directional axes stay faithful to Stage 2) + structural audit + `agentrig-kit critic`.
4. **Stage 4 — Skin, Tone & PBR Material Polish Pass**:
   - Dedicated finish pass tuning primary skin/hide/surface base tones, tonal contrast between skin/underbelly/armor/cloth/trims, roughness/metallic differentiation, subtle wear, and focal emissive/eye accents per Stage 1's palette plan.
   - Protected by a **Geometry Preservation Guard** so surface/color polish never drops parts, shifts joints, or breaks critic checks.
5. **Stage 5 — Final Render Comparison vs. Saved Points & Continuous Learning (`stage_comparison.json`)**:
   - Render full turnaround views (`beauty.contact.png` + individual camera views) and compare the finished asset checkpoint-by-checkpoint against every Stage 1 `saved_point`, open-ended `perceived_subject`, and skin/tone fidelity.
   - If any saved point misses, execute targeted auto-repair (routing silhouette/geometry misses to Stage 3 mesh repair and color/material misses to Stage 4 skin/tone polish), re-render, and re-compare.
   - Save `stage_comparison.json`, embed all Stage 1 `saved_points` + unresolved gap directives into `manifest.yml` for the downstream improve loop, and distill new lessons into `skills/state.yml` + `SKILL.md`.

### Downstream Rigging, Export & Multi-Engine Verification
- **BoneDry `.bd` DSL** (`bonedry build --strict --deny-warnings`) rigs, skins, animates (`idle`/`walk`/`action`), and exports `.glb` + Godot `.tscn` + Unity `.meta`/`.anim` + `manifest.json`.
- **`verify/glb_graft.py`** grafts procedural PBR textures, normals, and UVs onto the skinned `.glb`, followed by `verify/glb_validate.py` and multi-engine import checks (Blender 4/5, Godot 4, three.js, Unity).

## Designer-Grade Claude Code Playbook (Exceeding Any Complex Brief)

When a designer or developer invokes this skill in **Claude Code** for **any** complex 3D concept (a cowboy, cyberpunk samurai, sci-fi mech, dragon, steampunk vehicle, gothic cathedral, or hero prop), follow this 4-step workflow to deliver beyond expectations on pass #1:

1. **Separate the Skeleton Layer from the Outer Shell (Reuse Proven Archetypes):**
   - Check the **Proven Skeleton & Rig Archetypes** table in the auto-evolved section below first.
   - If the requested asset shares a skeleton family with a proven archetype (e.g., a **cowboy**, **samurai**, or **astronaut** shares the `biped` skeleton; a **wolf**, **lion**, or **mech-hound** shares `quadruped`), **reuse the verified skeleton hierarchy, ground-Z heights, positive `+Z_local` limb sockets, and animation clip contract**, and author **only the new modular outer mesh, outfit, and props**.
2. **Design Modular, Independently Lockable Parts:**
   - Give every silhouette feature its own unique named part (`hat_brim`, `duster_coat`, `belt_holster`, `revolver_R`, `spur_boot_L`, etc.) in `blueprint.yml` (`agentrig-kit`) or `mesh.py` (`verify/meshkit`).
   - Naming every part cleanly enables automatic PBR grafting, geometric critic diagnostics, and part-by-part hill-climbing (`verify/improve/part_climb.py`).
3. **Exceed the Brief Automatically (Zero Flat Primitives):**
   - Always build **all 3 silhouette detail layers** (Primary massing -> Secondary layered gear/trim/seams -> Tertiary rivets/buckles/hatbands/fluting/chamfers/bevels).
   - Pair at least **3 contrasting PBR material classes** (e.g., matte cloth/leather + brushed/forged metal hardware + warm wood/gold/emissive accents) so roughness and specular highlights read unmistakably in 3D studio lighting.
   - Always deliver **lively multi-clip animation** (`idle`, `walk`, `run`/action) plus **bone-free 8-view studio turnaround renders** (`beauty.contact.png`, `three_quarter.png`, `opposite_three_quarter.png`, `pose_action.png`).
4. **Run the Part-by-Part Self-Critique & Locking Loop Before Hand-Off:**
   - Run `python3 verify/run_pipeline.py --manifest recipes/<kind>/v1/manifest.yml --outdir out/<kind> --no-judge` and `agentrig-kit critic --in out/<kind>/<kind>.glb --json`.
   - Inspect the rendered PNGs (`beauty.contact.png`, `three_quarter.png`, `opposite_three_quarter.png`), check every part against the **Cross-Asset Part-Craft Mastery Checklist** below, mentally score each part `0-100`, **lock any part already at 98-100/100** (do not disturb its geometry), and refine the lowest-scoring unlocked parts until zero major defects remain and every part reads like a paid production asset.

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

### C. Golden `blueprint.yml` Sculpting Laws (1B–1T Safe, Rust `agentrig-kit`)
- **Strict raw JSON output (zero extra symbols):** When generating or editing blueprints via an LLM, emit **ONLY one raw JSON object** (`{"version":1,"asset":{...},"materials":{...},"parts":[...]}`) with double quotes, no markdown fences, no comments, and no prose before `{` or after `}` — `agentrig-kit` parses JSON natively and CI normalizes it into canonical `blueprint.yml`.

When authoring any new 3D asset via `mesh_blueprint: blueprint.yml`:
1. **`loft` local-Z & local-zero law (CRITICAL):** `loft` sweeps its `stations` along **local `Z`**, and `world_pos = at + rot * [ox, oy, z]`. Every `loft` part's `stations[].z` MUST be **LOCAL coordinates starting at `0.0`** up to segment length `L` — NEVER put world X/Z offsets in BOTH `at` AND `stations[].z` (double-offsetting launches `chest_fluff`, muzzles, or limbs floating in front of the face!). For vertical legs, necks, or towers ALWAYS keep upright `rot: [0, 0, 0]` (or slight pitch `±15°`, NEVER `rot: [0, 180, 0]` which flips legs upside-down and crushes them onto the floor!); for **horizontal torsos, bodies, or snouts running along `+X`**, set **`rot: [0.0, 90.0, 0.0]`** (and **`[0.0, -90.0, 0.0]`** for `-X` tails) with **BOTH `rx > 0` and `ry > 0`** on every station.
   - **Quadruped leg clearance & midline symmetry:** Standing quadrupeds (dog, wolf, cat, horse, deer) MUST lift the torso belly cleanly off the floor (`belly_min_z >= 35%` of shoulder height — clear daylight under the belly, never mouse-like stubby wheel legs!) with stacked upright legs (`paw` resting on `Z=0.0` -> `lower_leg` -> `upper_leg` -> shoulder/hip) and all unpaired midline parts (`torso`, `chest_fluff`, `neck`, `head`, `muzzle`, `nose`, `tail`) strictly at `at[1] = 0.0`.
2. **Overlap & grounding law:** Every child part (neck, head, haunches, limbs, ears, tail, roofs, towers) MUST physically overlap its parent volume by at least `0.02 m` (zero floating gaps), and the lowest feet/paws/foundation MUST rest at **`Z = 0.0`**.
3. **Organic smoothing vs hard creases:** Set `subdiv_levels: 1` and `smooth_passes: 2..4` (omit `crease_deg`) on organic creatures/limbs; set `crease_deg: 45` on armor/architecture/vehicles.

```yaml
version: 1
asset: { name: tabby_cat, category: quadruped, ground_z: 0.0 }
materials:
  coat:  { preset: fur_coat, tint: [0.82, 0.48, 0.22], roughness: 0.85 }
  belly: { preset: fur_coat, tint: [0.94, 0.88, 0.78], roughness: 0.88 }
  eyes:  { preset: ceramic_gloss, tint: [0.18, 0.80, 0.34], roughness: 0.08 }
  brass: { preset: gilded_gold, metallic: 0.92, roughness: 0.22 }
parts:
  - name: torso
    material: coat
    primitive: loft
    at: [0.0, 0.0, 0.22]
    rot: [0.0, 90.0, 0.0]     # local +Z -> world +X (horizontal spine!)
    subdiv_levels: 1
    smooth_passes: 3
    stations:
      - { z: -0.18, rx: 0.075, ry: 0.068 }
      - { z:  0.00, rx: 0.095, ry: 0.082 }
      - { z:  0.17, rx: 0.082, ry: 0.074 }
  - name: leg_front
    material: coat
    primitive: capsule
    at: [0.12, 0.055, 0.11]   # overlaps torso top, paw reaches Z = 0.0
    mirror_y: true
    r: 0.026
    len: 0.168
```

---

## Authoring Paid-Asset Quality 3D Models (Any AI Model)

Read `recipes/registry.yml` and [MESHKIT.md](MESHKIT.md) before writing geometry:

1. **Always sculpt curved/beveled/organic shapes with `mesh_script`:**
   - Declare `mesh_script: mesh.py` and `mesh_out: build/<name>_mesh.glb` in `manifest.yml`.
   - Use [`verify/meshkit`](../../../verify/meshkit/__init__.py) (zero-Blender pure Python +
     NumPy, works on every runner) OR set `mesh_runner: blender` to run a Blender `bpy`
     script cleanly on CI.
   - Never leave raw sharp 90° cubes: use `box_beveled`, `lathe`, `loft` (multi-station
     taper & silhouette contour), `extrude_poly` (beveled emblems/fins/shields/plates),
     `sphere`, `cone`, `torus`, and `mirror_y`.
   - Split hard-surface creases (`crease_deg=42..55`) while keeping organic forms smooth
     (`crease_deg=None`), and enable **Sculta-grade surface smoothing** via
     `subdiv_levels=1..2` (crease-aware Loop subdivision preserving sharp edges `>= crease_deg`)
     + `smooth_passes=2..4` (volume-preserving Taubin smoothing `λ=0.2863, μ=-0.3008`) on hero
     curved armor, helmets, organic limbs, saddles, hulls, and cloth drapes so zero low-poly
     faceting or UV-seam shading creases appear in studio close-ups.
2. **Always attach baked PBR textures (`bake_material`) — no flat plastic blocks:**
   - Pair contrasting materials (e.g., brushed/forged metal + matte leather/rubber/cloth +
     accent trim/emissive-style highlight) using Rust `agentrig-kit`'s 20 built-in PBR presets (`forged_steel`, `brushed_titanium`,
      `blackened_steel`, `gilded_gold`, `chainmail`, `stitched_leather`, `matte_rubber`,
      `woven_cloth`, `cream_tabard`, `polished_wood`, `carved_stone`, `ceramic_gloss`,
      `skin_warm`, `emissive_accent`, `fur_coat`, `scales_chitin`, `foliage_leaf`,
      `bone_horn`, `brick_masonry`, `roof_slate`) so every part carries baked albedo,
      metallic/roughness, and Sobel normal maps. For any brand-new asset, prefer declarative
      `blueprint.yml` (`mesh_blueprint: blueprint.yml`, sculpted by Rust `agentrig-kit sculpt`)
      over hand-writing raw BoneDry `.bd` geometry so any 1B–1T LLM produces clean, beveled,
      UV-mapped PBR meshes on pass #1.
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

6. **Skeleton-First Structural Blocking (Mandatory Before Any Trim/Details):**
   - For **every** complex asset (creatures, winged beasts, multi-legged walkers, vehicles, mechs, ships, architecture), build an unmistakable, well-proportioned **primary structural skeleton** BEFORE adding spikes, scales, or ornaments. A clean readable skeleton always beats an over-decorated egg/blob.
   - **Ground Clearance & Leg Ratio (Anti-Chicken / Anti-Blob Law):** On any legged creature, mech, or walker, raise the torso cleanly above the ground (`torso_bottom_z >= 0.25 * total_height`) so articulated upper + lower legs visibly span from `Z = 0.0` up into hip/shoulder sockets. NEVER bury legs >70% inside a low, oversized belly, and NEVER wrap an articulated creature's body in a sphere/oval wider than its length (`width_y <= 0.85 * torso_length_x`).
   - **Exact Euler XYZ Direction Table (`R = Rz * Ry * Rx`) for Local `+Z` (`loft`, `cone`, `capsule(axis="z")`, `lathe`):**
     - **UP (`+Z`):** `rot: [0.0, 0.0, 0.0]` (vertical legs sweeping upward from `at.z`, towers, spines)
     - **DOWN (`-Z`):** `rot: [0.0, 180.0, 0.0]` (hanging legs/stalactites sweeping downward from a hip/ceiling)
     - **FORWARD (`+X`):** `rot: [0.0, 90.0, 0.0]` (horizontal torso, forward prow, snout/jaw, barrel; angled up-forward neck: `[0.0, 50.0..70.0, 0.0]`)
     - **BACKWARD (`-X`):** `rot: [0.0, -90.0, 0.0]` (tails, exhausts, rear rudders, trailing capes — **NEVER `[0, 90, 0]` on a tail**, which sweeps the tail FORWARD inside the torso!)
     - **OUTWARD LEFT (`+Y`):** `rot: [-90.0, 0.0, 0.0]` (wings, lateral arms, fins, propellers, outriggers; swept back: `[-90.0, 0.0, -20.0]` — **NEVER Z-only yaw `[0, 0, angle]`**, which leaves a loft pointing straight UP vertically!)
     - **OUTWARD RIGHT (`-Y`):** generated automatically by setting `mirror_y: true` on the left (`+Y`) part!
   - **Primitive-to-Form Law (Match Primitive to Geometry):**
     - `loft` (with BOTH `rx > 0` AND `ry > 0` on every station): tapered torsos, necks, articulated upper/lower jaws, muscular thighs/shins, curved tails, tapered spars/booms.
     - `extrude_poly` or thin `beveled_box`: **all flat/planar surfaces** — wing membranes/webs, dorsal fins, blades, sails, shields, armor plates, solar panels. **NEVER use `lathe` for a wing, membrane, fin, or blade** (`lathe` revolves 360° into a vertical cup/vase!).
     - `lathe`: strictly radially symmetric turned parts (towers, domes, thruster nozzles, wheels, goblets, helmets).
     - `cone`: strictly horns, claws, fangs, spikes, spire roofs — **NEVER use a bright yellow/tan cone as a creature's snout unless sculpting a bird beak** (sculpt reptilian/mammalian snouts from upper + lower tapered `loft` or `beveled_box` jaws).
   - **Zero Double-Mirroring & Seamless Attachment:**
     - Author ONLY the left (`+Y`, `at[1] > 0`) side with `mirror_y: true` — **NEVER** author both `foo_L` and `foo_R` with `mirror_y: true`.
     - Every attached module (neck↔torso, head↔neck, limbs↔torso, wings↔shoulders, tail↔pelvis) MUST physically overlap its parent by `>= 0.02 m` (zero detached floating gaps).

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

See [NIM_GUIDE.md](../../../docs/agentrig/NIM_GUIDE.md) for provider configuration (`providers.yml`, canary selection,
vision fallback, capacity retries, and `which_models.py`). Critical traps from `recipes/registry.yml`:

- `--strict --deny-warnings` is mandatory (`FLOOR_PENETRATION`, `FOOT_SLIDE`, `LDLJ_JERK_SPIKE`).
- `--out` and `load("...")` resolve relative to the **`.bd` script's directory**; always pass absolute `--out` paths.
- `walk_cycle` / `run_cycle` require `skeleton() + bone(..., tag=) + bind_skin(mesh=...)`; `quadruped_gait` looks up exact link names (`pelvis`, `spine`, `chest`, `neck`, `head`, `thigh_FL..shin_BR`).
- Single-clip rigs must **omit `state_machine()`**.
- **Unity import** requires an activated seat (batchmode exits `198`); Blender 4/5, Godot 4.4, and three.js are the automated import oracles.

---

## Local GPU/CPU 3D Pipeline, Blender PBR/LOD/Auto-Rig & Evals

AgentRig runs 100% locally on your GPU (CUDA/MPS) or CPU without paid hosted 3D APIs:
- **Local GPU/CPU 3D generation (`verify/improve/local_gen3d.py`):** Auto-detects local CUDA/MPS/CPU compute (`--probe`). Uses locally installed open-weight 3D models (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, `TripoSR`, plus local `MeshAnything` retopology) on GPU and falls back cleanly to local headless Blender + BoneDry on CPU. Supports `--reference-image` for both GPU image-to-3D and CPU Stage-5 reference comparison.
- **Headless Blender PBR baking, LOD0-LOD2, triangle budgets & MCP bridge (`verify/blender_asset_pipeline.py`, `verify/blender_mcp_bridge.py`):** Runs alongside BoneDry to UV-unwrap meshes, bake Cycles PBR maps (GPU/CPU), decimate LOD0/LOD1/LOD2 within a target triangle budget, and expose a local sandboxed MCP JSON-RPC 2.0 Blender bridge.
- **Local auto-rigging:** Fits Mixamo humanoid or BoneDry-compatible quadruped armatures to arbitrary unrigged local meshes, binds skin weights locally, and attaches BVH or procedural idle clips while preserving `skinned`/`rigid` joint invariants.
- **Deterministic pre-check, Khronos validation & multi-signal rewards (`verify/scene_precheck.py`, `verify/image_metrics.py`, `verify/improve/reward_models.py`):** Runs zero-LLM-cost geometry/bounds/UV/triangle-budget pre-checks, official Khronos `glTF-Validator`, deterministic SSIM/PSNR/CIE Lab Delta-E/silhouette IoU pixel regression metrics, NVIDIA NIM **Cosmos Reason** binary visual-physics rubrics, and optional local GPU `HPSv2` preference rewards.
- **Open Agent Skills evals & `/hillclimb` (`docs/agentrig/evals/evals.json`, `verify/improve/skill_eval.py`):** Evaluates `SKILL.md` in isolated workspaces, runs baseline-vs-candidate A/B regression detection with automatic retraction on regression, tracks a Pareto frontier in `skills/state.yml`, and exposes `python3 verify/improve/skill_eval.py hillclimb`.

<!-- AGENTRIG_SKILL_EVOLVED:START -->
## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)

> Auto-distilled across **23** self-improvement run(s). When building **any new concept** (e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching **Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.

### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)

| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |
|---|---|---|---|---|---|---|
| `biped` | skinned | 8 | 94.6/100 | 0/24 | `biped/v2`, `biped/v4`, `biped/v5` | Verified `skinned` rig pipeline with 8 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `cat` | skinned/rigid | — | — | — | `Cat` | Z=0 grounded, +X forward, positive +Z limb sockets |
| `prop_creature` | skinned | 1 | 92.6/100 | 0/29 | `dragon/v1`, `dragon/v2`, `dragon/v3` | Verified `skinned` rig pipeline with 1 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |
| `quadruped` | rigid | 5 | 94.6/100 | 0/33 | `cat/v1`, `cat/v2`, `cat/v3` | Verified `skinned` rig pipeline with 3 clips; keep skeleton/sockets intact and swap only modular outer parts for new characters. |

### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)
- **Head, Headwear & Crown:**
  - (neck_col-type part) Proactively include: Defined collar separation from helmet
  - (horn_brow_L-type part) Proactively include: better integration with head
  - (neck_loft-type part) Proactively include: smoother transition to head
  - (head-type part) Proactively include: Facial feature definition beneath helmet
  - (helmet_visor-type part) Proactively include: Recessed slit depth and beveled edges; Visor reads as a flat dark band rather than a recessed slit with depth. -> Add beveled inset geometry or normal depth to the visor slit
- **Torso, Outerwear & Layering:**
  - (tabard_back-type part) Proactively include: hem edge and drape folds; back tabard hangs flat without fold or hem detail -> add bottom hem edge and subtle drape folds
  - (cuirass_keel-type part) Proactively include: Stronger central ridge definition; Center keel ridge is too subtle to read as structural armor. -> Strengthen the vertical ridge line on the chest plate
  - (gorget_ring-type part) Proactively include: Clear separation from neck collar
  - (neck_col-type part) Proactively include: Defined collar separation from torso
  - (tabard_front-type part) Proactively include: Cloth fold variation or wind asymmetry; Tabard hem hangs straight without fold variation or wind-driven asymmetry. -> Add simple vertex-weighted fold deformation or a slight side s
- **Limbs, Joints & Footwear:**
  - (claw_front_L-type part) Proactively include: detailed claw geometry; claws are simple and lack detail -> add more defined claw geometry
  - (haunch_loft-type part) Proactively include: more defined leg muscles
  - (tail_spade-type part) Proactively include: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
  - (wing_membrane_L-type part) Proactively include: texture and thickness; membrane appears thin and lacks detailed texture -> add texture and thickness to wing membrane
  - (torso_mail-type part) Proactively include: Chainmail link detail at neck and arm openings
- **Held Props, Sockets & Attachments:**
  - Mesh 'shield' lacks TEXCOORD_0 UVs. -> Run agentrig-kit graft or generate UVs in blueprint/mesh script
  - Floating/disconnected part 'shield' is 0.742m away from nearest body part 'thigh_L'. -> Translate 'shield' by [+0.000, +0.000, -0.742]m (or bridge it with a connector) to attach to 'thigh_L'
  - (helmet_bevor-type part) Proactively include: Clear chin/neck guard separation
  - (helmet_nasal-type part) Proactively include: Defined nasal guard protrusion
- **Materials, PBR Contrast & Surface Detail:**
  - GLB has no embedded PBR textures (albedo/metallicRoughness/normal). -> Sculpt via agentrig-kit or graft baked PBR maps from mesh.glb
  - (helmet_brow_band-type part) Proactively include: Rivet or bevel detail
  - (tabard_front-type part) Proactively include: Embroidery relief on cross; Cross emblem is a flat decal with no embroidery or relief. -> Add slight bevel or normal-map detail to the cross
  - Proactively include: Mesh 'front_leg_lower_L' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices.; Mesh 'front_leg_lower_R' has 112 degenerate triangles. -> Check bevel or cap rings for collapsed vertices
  - (cuirass_shell-type part) Proactively include: Plate lames or beveled surface detail; Breastplate is a smooth oval lacking articulated lames or surface detail. -> Add horizontal lames or beveled edge loops for plate definition
- **Rigging, Grounding & Silhouette Hygiene:**
  - (knight-type part) Proactively include: tighter joint gaps and secondary armor overlap
  - (wing_arm_L-type part) Proactively include: joint definition
- **General Multi-Part Geometry:**
  - Proactively include: Mesh 'front_paw_L' has 112/1920 (5.8%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or zero radii.; Mesh 'front_paw_R' has 112/1920 (5.8%) zero-area triangles. -> Avoid duplicate loft/lathe rings at the same Z or z
  - Proactively include: Floating/disconnected part 'haunch_loft' is 0.050m away from nearest body part 'torso_loft'. -> Translate 'haunch_loft' by [+0.050, +0.000,
  - (horn_main_L-type part) Proactively include: sharper tip and base detail
  - (nostril_L-type part) Proactively include: defined nostril openings
  - Floating/disconnected part 'front_claw_3_L_R' is 0.305m away from nearest body part 'front_elbow_L_R'. -> Translate 'front_claw_3_L_R' by [+0.000, +0.000, +0.305]m (or bridge it with a connector) to attach to 'front_elbow_L_R'

### Latest Distilled Field Lessons
- [biped/v7 helmet_crest] missing for 100/100: Volume and swept-back plume shape; Crest/plume is a small red stub with no volume or flow. -> Extrude into a tapered feather or horsehair plume with backward sweep.
- [biped/v7 cuirass_keel] missing for 100/100: Stronger central ridge definition; Center keel ridge is too subtle to read as structural armor. -> Strengthen the vertical ridge line on the chest plate.
- [biped/v7 helmet_visor] Visor reads as a flat dark band rather than a sculpted slit or grill. -> Add recessed slit geometry or alpha-masked grill detail.
- [biped/v7 tabard_front] Cross emblem is a flat decal with no embroidery or relief. -> Add slight bevel or normal-map detail to the cross.
- [dragon/v4 nostril_L] missing for 100/100: defined nostril openings
- [dragon/v4 tail_spade] missing for 100/100: distinct spade shape; tail tip is not clearly defined as a spade -> sculpt a distinct spade shape at tail end
- [dragon/v4 eye_L] missing for 100/100: pupil and reflection
- [biped/v8 helmet_visor] missing for 100/100: Recessed slit depth and beveled edges; Visor reads as a flat dark band rather than a recessed slit with depth. -> Add beveled inset geometry or normal depth to the visor slit.
- [biped/v8 cuirass_shell] missing for 100/100: Plate lames or beveled surface detail; Breastplate is a smooth oval lacking articulated lames or surface detail. -> Add horizontal lames or beveled edge loops for plate defin
- [biped/v8 tabard_front] missing for 100/100: Cloth fold variation or wind asymmetry; Tabard hem hangs straight without fold variation or wind-driven asymmetry. -> Add simple vertex-weighted fold deformation or a slight s
<!-- AGENTRIG_SKILL_EVOLVED:END -->
