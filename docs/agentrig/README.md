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
| `.github/workflows/agentrig.yml` | Builds the CLI on windows-msvc, linux-gnu and linux-musl, plus the wasm/npm package, and uploads every artifact |
| `verify/glb_validate.py` | Structural gate, numpy-only, always available. Proved in both directions by `verify/test_glb_validate.py` |
| `verify/blender_import_check.py` | Imports exports in Blender and proves they animate — armature count, action count, and how many bone samples move between frames |
| `verify/run_local_import.py` | Drives that oracle; discovers Blender on mac/linux/windows |
| `verify/judge_vision.py` | Constrained vision judge over the contact-sheet render, with a canary that detects a rubber-stamping model |
| `verify/run_pipeline.py` | The whole gate for one recipe: strict eval → export → structural → Blender → judge |
| `recipes/` | The clip-pack library, one directory per character, each with a `.bd` script and a `manifest.yml` declaring expected facts |
| `recipes/registry.yml` | What this repo can produce, plus the engine constraints that cost a failed run to learn |
| `docs/agentrig/SKILL.md` | Agent skill for using all of it |

## Running it

```bash
# Build (or download the Windows artifact CI produces)
cargo build --release

# Run a recipe through every gate
python verify/run_pipeline.py --manifest recipes/biped/v1/manifest.yml --outdir out/biped
```

Exit codes: `0` pass, `1` fail, `2` judge inconclusive, `3` skipped.

## Current state

Two packs pass the whole gate, including a Blender import:

| Recipe | Type | Blender import | Judge |
|---|---|---|---|
| `biped/v1` | skinned humanoid, 5 clips | 1 armature, 1 skin, 28/32 bone samples moving | 6/6 |
| `quadruped/v1` | rigid quadruped, 5 clips | 0 armatures, 5 actions, 30/30 samples moving | 6/6 |

The difference between those two rows is the most important finding here. The
engine's two rig generators produce different exports: `biped_rig` binds skin,
`quadruped_rig` does not. Both are valid glTF, but only the biped can drive
bone-based gameplay code or be retargeted in-engine. The quadruped is a good
animated prop and nothing more. `recipes/registry.yml` states this per recipe.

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