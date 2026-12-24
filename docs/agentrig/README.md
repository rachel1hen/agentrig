# AgentRig

This is a fork of [`wrong-nebula/bonedry`](https://github.com/wrong-nebula/bonedry).
Nothing in the engine is changed. What this adds is the part that makes it
usable: a CI build lane, a verification harness, a recipe library, and an
agent-facing interface.

## The problem it solves

BoneDry is a headless rigging, kinematics and animation engine built for AI
agents — a drop-in replacement for the 953 MB Blender + Rigify + Maya + Spine
stack. But it ships no binaries: no GitHub releases, and `bonedry-3d` is not
published to npm, so the `npm/package.json` is declared and never shipped. To
use it at all you must compile a 16-crate Rust workspace, and upstream only
tests macOS arm64 — there is no Windows CI.

Meanwhile its own CI never exercises the exporters that matter most. It builds
`.png` renders and compares native against WASM on those, and its external
oracle's glTF import check hardcodes a macOS Blender path, so it silently
reports `SKIPPED` on every other platform.

So the engine exists and works, and it is not usable. That gap is this repo.

## What is here

| Piece | What it does |
|---|---|
| `.github/workflows/agentrig.yml` | Builds the CLI on windows-msvc, linux-gnu and linux-musl, plus WASM/npm, builds the verification container, and runs all gates and loops |
| `.github/Dockerfile` | Verification image bundling Python 3 + numpy/pyyaml, Node 22, Blender 4.5.5, Godot 4.4, Playwright Chromium OS libs, and C++ toolchain |
| `verify/glb_validate.py` | Structural gate, numpy-only, always available. Proved in both directions by `verify/test_glb_validate.py` |
| `verify/meshkit/` + `verify/glb_graft.py` | Pure-Python + NumPy 3D sculptor (`lathe`, `loft`, `box_beveled`, `extrude_poly`) & PBR texture bakery + post-export UV/tangent/texture grafter across `.glb`/`.godot.glb`/`.unity.glb`/`.ue.glb` |
| `verify/materials.yml` + `verify/glb_materials.py` | Post-export name-keyed PBR treatment (preserving steel/gold metals & grafted textures while flattening cloth/skin/leather) |
| `verify/blender_import_check.py` | Imports exports in Blender and proves they animate — armature count, action count, and how many bone samples move between frames |
| `verify/run_local_import.py` | Drives that oracle; discovers Blender on mac/linux/windows |
| `verify/web/` | Headless three.js + Playwright GLTFLoader import oracle, bone-free 3D studio turnaround renderer (`render_shots.mjs`), and 12-view castle camera capture (`castle_shots.mjs`) |
| `verify/godot/castle_measure.gd` | Headless Godot interior volume, headroom, room span, and doorway passability oracle |
| `verify/judge_vision.py` | Constrained vision judge over renders with view routing and a canary that detects a rubber-stamping model |
| `verify/run_pipeline.py` | The whole gate for one recipe: strict eval → export → material treatment → structural → Blender → judge |
| `verify/improve/` | Micro-zone Stage-1 landmark assembly (`assembly_line.py`), Stage-4.5 coordinate audit (`coordinate_audit.py`), 8k auto-scaffold (`blueprint_scaffold.py`), variant sweep, LLM rewrite & `skill/auto` evolution |
| `recipes/` | The clip-pack library (active versions listed in `recipes/registry.yml`), each with `.bd`, `manifest.yml`, and optional `improve.yml` / `blueprint.yml` |
| `recipes/registry.yml` | What this repo can produce, plus the engine constraints that cost a failed run to learn |
| `docs/agentrig/SKILL.md` | Agent skill for using all of it |

## Running it

```bash
# Run a recipe through every gate (uses CI/downloaded binary or WASM fallback)
python verify/run_pipeline.py --manifest recipes/biped/v2/manifest.yml --outdir out/biped_v2
```

Exit codes: `0` pass, `1` fail, `2` judge inconclusive, `3` skipped.

## Current state

Six packs pass every gate (structural, Blender, Godot 4, and three.js):

| Recipe | Type | Export shape | Notes |
|---|---|---|---|
| `biped/v1` | skinned humanoid, 5 clips | 1 armature, 1 skin | Minimal reference rig (`28/32` Blender bone samples move) |
| `quadruped/v1` | rigid wolf, 5 clips | 15 parented meshes | Animated prop only (no armature/skin; `30/30` samples move) |
| `biped/v2` | armored knight, 5 clips | 1 armature, 22 skinned meshes + cloth/weapons | `skeleton()` + tagged `bone()` + `bind_skin()`, greatsword, shield, cloth cape & hair (`24/28` Blender, `192/280` three.js) |
| `quadruped/v2` | saddled horse, 5 clips | 22 parented meshes + cloth mane/tuft | Authored against `quadruped_gait` exact link names (`40/44` Blender, `300/440` three.js) |
| `biped/v3` | knight in plate, 5 clips | 1 armature, 77 skinned meshes | 81 pure-`.bd` parts pushing the engine primitive vocabulary |
| `biped/v4` | Sovereign Knight, 5 clips | 1 armature, sculpted + PBR textured meshes | Built via `verify/meshkit` (`mesh_script`) with baked PBR textures grafted across GLB variants (`glb_graft.py`) |

The difference between skinned and rigid rows is the most important contract here:
`biped_rig` / `skeleton()+bind_skin` bind real skins (`JOINTS_0`/`WEIGHTS_0`),
whereas `quadruped_rig` / `rig_from_parts` emit rigid parented mesh hierarchies
with animation on node transforms. `recipes/registry.yml` records every constraint.

## What is deliberately not claimed

- **Unity import is blocked.** Unity 6 batchmode exits 198 with "No valid Unity
  Editor license found" and the entitlement server returns 404 for the account.
  Activating a license needs a human and a Unity ID sign-in. Until then Blender
  is the local import oracle of record, and Unity is a one-command start for
  the owner.
- **The vision judge is advisory, not authoritative.** One provisioned model,
  no fallback, and it answered "no" to *do different frames show different
  poses?* for a rig whose motion Blender independently confirmed 28/32 — then
  described the same sheet correctly as "changing timestamps (F0 through F7)
  and the subtle variations in the character's arm positions" when asked to
  describe it. A blocking gate that is wrong sometimes is a gate that gets
  ignored, so it reports advisory failures and records every mismatch.
- **No engine changes.** Every fix this repo makes is in the layer around it,
  with two upstream-facing exceptions: Blender discovery and the native binary
  lookup in `bench/verify_external.py`, both of which are upstream bugs that
  make its oracle silently skip work.

## Contributing

See `CONTRIBUTING.md` upstream; nothing here changes the engine, so patching
the build or adding a recipe needs no Rust changes. Adding a recipe is
documented in `docs/agentrig/SKILL.md`.