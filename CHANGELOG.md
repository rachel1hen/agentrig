# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Automated `skill: run`,
`castle run`, `packs run` and recipe-promotion commits are omitted.

## [Unreleased]

### Review and code-quality fixes (2026-12-30)

#### Fixed
- Background removal erased pale subjects ([triposr_fast.py](scripts/runners/triposr_fast.py)).
- The video self-test assumed a biped cast, which broke CI after the wizard promotion.
- The sandbox probe failed when Python was installed under the home directory.
- A custom film script failing late crashed the render.
- A render that failed while piping left a partial MP4.
- Judge and scoring errors that were silently ignored are now logged.
- Background removal was very slow on large photos on low-end CPUs.
- CI skipped the engine import jobs when only `verify/web/` changed (the filter named a missing folder).

#### Changed
- Scaffolded recipes ship only on judge PASS, quality of at least 50 and passing `verifier-tests`.
- Promotion PR commits no longer carry `[skip ci]`.
- Confirmation re-scores are sampled, so judge noise is measurable.
- Auto-fetched reference images (`reference_explicit: false`) no longer affect scores.
- Reference-photo differences no longer become shared skill rules.
- Reworded the "flat plate" judge question.

#### Security
- Custom film scripts run in the OS sandbox through [film_worker.py](verify/video/film_worker.py),
  never in the parent process.
- Added safety notes on the Rust `unsafe` code under [os/](os/).

#### Added
- Regression tests for the changes above.
- [Design docs](docs/design/README.md) and this changelog.

### Low-CPU improve loop (2026-12-30)

#### Added
- Time, memory and model-call log per stage in `report.json` ([perf_log.py](verify/perf_log.py)).
- [measure_baseline.py](verify/improve/measure_baseline.py): measures a machine and replays old reports.
- Warning when the base and every judged variant fail the same question.
- [Low-CPU design](docs/design/modular-low-cpu-design.md).

#### Fixed
- The "nearly identical to base" check always saw a colour difference of 0, so it could reject a variant that
  had changed in colour.

#### Changed
- Checks that need no model run before confirmation re-scoring, so a rejected variant is not re-scored.
- Confirmation stops after two of three pairs when the third cannot change the result.
- `--workers` defaults to one with a local judge and three with a hosted one. CI uses this default;
  the repository variable `AGENTRIG_WORKERS` overrides it.

### Earlier, since v0.1.0

Versions were aligned to 0.2.0 on 2026-12-11, but no `v0.2.0` tag exists.

#### Engine: BoneDry removed, Rust kit added
- Added `agentrig-kit` (sculpt, PBR bake, UV graft, critic) and the blueprint pipeline (2026-12-11).
- Added crease-aware subdivision and Taubin smoothing (2026-12-11).
- Added the `direct_mesh` path without BoneDry, with a reasoning and vision critic loop (2026-12-22).
- Removed the BoneDry fork; added Rust `polish`, the fast TripoSR runner and normal relief (2026-12-29).
- Added CodeGraph, the Caveman compressor and PNG metrics to the kit (2026-12-29).

#### Asset creation
- Added auto-scaffolding of new assets (2026-12-12) and the five-stage pipeline with a below-50
  stop (2026-12-13).
- Added surgical Stage-2 repair and the local GPU/CPU 3D pipeline with Blender PBR, LOD and auto-rig
  (2026-12-14).
- Added reference image fetching and the TripoSR front shell (2026-12-16).
- Added TRELLIS.2 and Hunyuan3D 2.1 Colab T4 runners (2026-12-17).
- Added parallel assembly-line scaffolding (2026-12-20); micro-zones for all archetypes and an 8k
  triangle default (2026-12-24).
- Added the `neural_full_glb` path and reference fidelity checks (2026-12-25).
- Fixed many geometry, rig, vehicle and audit defects (2026-12-13 to 2026-12-30).
- Fixed TripoSR backdrop, shadow, orientation and axis-order problems (2026-12-30).

#### Verification, judging and improvement
- Added the recipe gate, canary-checked vision judge, and Blender, Unity and three.js import checks
  (2026-12-09).
- Added the self-improving loop, judge provider chain and castle benchmark (2026-12-09).
- Added defect critique, a second judge and decision arbiter, and auto-promotion (2026-12-10).
- Added 0-100 hill-climbing, part locking and skill evolution (2026-12-11).
- Added WIP checkpoints so the best result does not drop (2026-12-19).
- Fixed judge validity, promotion noise, sandboxing and the skill gate (2026-12-29).

#### Models and providers
- Added rate limiting for NVIDIA NIM (2026-12-11), streaming and JSON rescue (2026-12-12 to
  2026-12-13).
- Changed local models from Gemma to Qwen3-VL (2026-12-20 to 2026-12-21).
- Added the cloud-to-local handoff (2026-12-29).

#### Video
- Added the `agentrig-video` sub-skill (2026-12-14) and the AgentRig Movie workflow (2026-12-15).
- Added parallel rendering and scene preparation (2026-12-16).

#### AgentOS
- Added the bare-metal Rust unikernel (2026-12-11).

#### Recipes, CI and docs
- Added knight, horse and other packs and README showcases (2026-12-09 to 2026-12-17).
- Added the verification container image (2026-12-10).
- Reset legacy assets to a clean `oak_tree/v1` (2026-12-23).
- Fixed CI and self-test failures (throughout; latest 2026-12-30).

#### Earlier BoneDry work, since removed
- RL bridge, self-collision, 2D physics and cloth, animation and VFX tooling, benchmarks and
  ergonomics (2026-12-05 to 2026-12-07).

## [0.1.0] - 2026-12-05

- Initial release: BoneDry headless rigging, kinematics and animation engine.
