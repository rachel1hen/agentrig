# AgentRig — agent-driven, verified game-ready rigs and clip packs

**Date:** 2026-12-08
**Status:** Proposed
**Repo:** `github.com/rachel1hen/agentrig` (public fork of `wrong-nebula/bonedry`)
**Deliverable of record:** game-ready rigs + clip packs that drop into Godot / Unity / UE5, with proof they actually import.

---

## 1. Context

The owner asked whether we could build "a small Blender for AI agents," after reading about
Forma/Sculta. The target output was narrowed, in order, to: **character & animation**, then
**game-ready rig + clip packs**. The operating constraint the owner set is:

> Build and check everything that CI/CD can do; do locally only what CI/CD cannot.

This spec is the design that follows from that.

### 1.1 What was actually verified (not assumed)

| Claim | Result | How verified |
|---|---|---|
| Sculta (Forma) is real and runnable here | **Yes** | `npx -y sculta-3d@latest` → `sculta 0.4.6`; built a flange in 240 ms, watertight (WT=ok, 330 V / 676 F), exported `.glb` 20 KB + `.svg` 77 KB + `.png` 22 KB |
| Sculta covers animation/characters | **No** | Its own roadmap lists "rigging, skinning, shape keys, animation retargeting, map baking" as out of core scope. It is GPL-3.0 (copyleft) |
| BoneDry exists and is the right engine | **Yes** | `wrong-nebula/bonedry`: 16 crates, MIT OR Apache-2.0, GVB + Le & Hodgins CoR skinning, DQS, walk/run cycles, `swing_attack` / `hit_react` / `dodge_roll`, cloth/hair, lip-sync to glTF morph targets, exports to glTF / Godot / Unity / UE5 / Spine / USDA |
| BoneDry is installable as-is | **No** | No GitHub releases; `bonedry-3d` is **not** on npm (404). The `npm/package.json` is declared but never shipped. The npm path is only produced by `cargo build --target wasm32-unknown-unknown` + copy into `npm/wasm/` |
| Its own CI already builds + validates this | **Yes, largely** | `.github/workflows/ci.yml`: workspace tests, native + PufferLib cdylib + WASM cdylib build, `npm test`, binary-size budgets, `bench/verify_external.py` oracle across all 25 examples, native↔WASM `--strict --deny-warnings` parity |
| A vision judge works on the NVIDIA free tier | **Yes** | `nvidia/nemotron-3.5-super-vl-120b-a12b` read a 4-view studio render and answered `a: rectangle b: 5 c: yes` — outline, hole count, and relative size all correct — and read the view labels "F, R, T, ISO" off the image |
| Other listed vision models are usable | **No** | `google/gemma-3-12b-it`, `google/gemma-3-4b-it`, `nvidia/cosmos-reason2-8b` are listed on the tier but return `404 Function not found for account`. Listing ≠ provisioning |
| A local vision judge is viable here | **No** | No GPU, 8 logical cores, Ollama not running. A local VL model crawls and drains battery |
| Game-ready imports can be proven locally | **Yes** | Blender 5.3.0 installed and headless-verified; three Unity 6 editors under `C:\Program Files\Unity\Hub\Editor`; `C:\Users\shahm\Project Phoenix` is a live URP Unity project at 6000.4.0f1 |
| This machine can build Rust | **No** | `cargo`/`rustc` absent. 31 GB free disk. Rust builds must go to CI |

The decisive conclusion: **the rigging/animation engine for agents already exists under a
permissive license. It is not built, not distributed, and not verified for the engines we care
about. That is the gap, and that gap is our project.**

## 2. Decision: fork, do not build

We write no geometry, rigging, physics, or exporter code.

- **Fork** `wrong-nebula/bonedry` as `rachel1hen/agentrig` (public). Done.
- MIT OR Apache-2.0 permits redistribution and modification. We keep `LICENSE-MIT` and all
  copyright notices intact.
- A fork (rather than a fresh repo) gives us `upstream` sync — this project moves fast, with
  community PRs merging daily — and lets us contribute build fixes back.
- We patch only what blocks us: chiefly Windows build breakage (upstream tests macOS arm64
  only) and a CI-fast release profile.

**Why not build our own:** the article's own numbers describe an engine requiring a B-rep
kernel, a modeling language, exporters and a renderer. BoneDry is 16 crates covering the
rigging/physics half of that, already benchmarked against Blender 5.3, under MIT. Writing it
would be months; the useful work is everything *around* it.

**Why not Sculta:** GPL-3.0 copyleft, and it is a polyhedral CAD kernel with no rigging,
skinning, or animation at all — wrong domain for the stated deliverable.

## 3. Architecture

```
                    ┌──────────────────────────── CI (cloud) ────────────────────────────┐
recipes/*.bd ─────▶ │ build matrix (win/linux/musl/wasm)                                │
                    │   └─ inherited: cargo test, native+wasm build, npm test,          │
                    │      size budgets, 25-example external oracle                     │
                    │   └─ added: windows job, artifact upload, our recipe checks       │
                    │                                                                  │
                    │ export per recipe: glb / godot.tscn / unity / ue / spine / usda   │
                    │   └─ numpy GLB structural validator  (no API, always available)   │
                    │   └─ 8-frame contact-sheet renders (built-in, zero GPU)           │
                    │   └─ VISION JUDGE: constrained questions over the renders         │
                    │   └─ verdict vs recipe's declared expected facts → GATE           │
                    └──────────────────────────────┬───────────────────────────────────┘
                                                   │ artifacts + verdict records
                    ┌──────────────────────────────▼───────────────────────────────────┐
                    │ LOCAL (this machine — what CI cannot do)                          │
                    │   Unity 6 -batchmode import test: instantiate rig, sample every  │
                    │   clip, assert bone transforms move, zero import errors           │
                    │   Blender 5.3 headless glTF import (second opinion)               │
                    │   Human judging of contact sheets (owner overrules)               │
                    │   Interactive recipe authoring with the agent                     │
                    └──────────────────────────────────────────────────────────────────┘
```

### 3.1 Design principles

- **The engine is upstream's; the pipeline is ours.** Every line we own is either build,
  recipe, export-config, validation, or agent-facing glue.
- **Deterministic verification, then opinion.** A numpy structural gate is cheap, offline, and
  never wrong. The vision judge is an additional quality gate, never the only gate.
- **Every failure mode gets a named owner.** If it can be CI, it is CI. If only a Unity editor
  can prove it, it is local. If only the owner can decide it (defect vs intended), it is the
  owner's.
- **Each stage is independently valuable and testable.** No stage depends on a later one.

## 4. The verification harness

### 4.1 CI — structural (offline, no API)

Pure-numpy GLB validator, written by us, no trimesh dependency:

- GLB magic/version/length, chunk layout and alignment
- JSON chunk parses; `scenes`/`nodes`/`skins`/`animations` present as the recipe declares
- skin joint indices in range; bone weights per vertex sum to 1 ± 1e-3
- all quaternion components finite, and quaternions unit-length ± 1e-3
- animation input accessor times strictly increasing
- `nodes[].mesh`/`skin` references resolve; no orphan nodes

`trimesh` + `scipy` are pip-installed in CI for the stronger geometric oracle, matching how
upstream benchmarks, but the numpy validator is the always-on gate.

### 4.2 CI — vision judge (NVIDIA free tier)

Transport is **curl**, not Node `http`/`fetch` — measured twice on the owner's other project,
`node:http` hangs against `integrate.api.nvidia.com` while curl answers in 0.1–0.4 s.

- Model: `nvidia/nemotron-3.5-super-vl-120b-a12b`
- **Must** pass `chat_template_kwargs: {"thinking": false}`. By default the model is a
  reasoner: `content` is `null` and the whole answer lands in `reasoning_content`, silently
  consuming `max_tokens`. With thinking disabled, a 3-part answer costs 13 tokens.
- Key: read from `C:\Users\shahm\crewai-nim-demo\.env` (`NVIDIA_API_KEY`, 70 chars). In CI it
  is a repository secret, never committed.
- Questions are **constrained and verifiable**: counts, relative size, facing, contact,
  colour, presence. Open-ended "is this good?" is forbidden — it is unreproducible.
- Verdicts are compared against the recipe's **declared expected facts**, so pass/fail is
  deterministic and auditable — the same shape as the owner's film word gate.
- Text verdict/reasoning lane available: `nvidia/nemotron-3.5-lightning-30b-a3b`.

**Known limitation:** one vision model, no fallback. If it is unavailable the judge lane is
down, which is exactly why §4.1 is the non-negotiable gate.

### 4.3 Local — the real game-ready test

Unity `-batchmode -quit -executeMethod` script, run in a **scratch project** (never
`Project Phoenix`, which is live):

1. import the exported rig + clip pack from CI artifacts
2. instantiate the prefab
3. sample every clip across its timeline at 10 Hz
4. assert: zero import errors in the log; bone transforms actually change between samples;
   no NaN; the skinned mesh bounds are finite and non-degenerate
5. emit a JSON result consumed by the same report

This is the only test that proves "drop-in ready" rather than "a file exists". Unity licensing
is why it cannot run in CI. Godot is not installed locally; it is tested headless in CI
(downloadable binary). UE5 cannot be verified locally — no install — so UE is structural-check
only in v1 and flagged as such in every report.

## 5. Recipe library and clip packs

Recipes are `.bd` pipe scripts plus a **manifest** declaring expected facts, so verification is
mechanical:

```yaml
name: locomotion/v1
rig: biped_rig("hero", res=28, stiffness=0.55, cor=true, mode="cor")
clips: [idle, walk, run, crouch_walk]
export: [glb, godot, unity, ue, spine, usda]
expect:
  bones_min: 22
  foot_slide_max: 0.02      # metres at ground contact
  cloth_present: true       # if the recipe pins a cape
  judge_questions:
    - {q: "In the walk cycle, are both feet alternately leaving the ground?", want: yes}
    - {q: "Is any limb visibly inside-out or inverted?", want: no}
```

Starter packs:

- **locomotion** — idle, walk, run, crouch_walk
- **combat** — slash (1H / 2H), kick, hit_react, dodge_roll, kneel
- **social** — wave, bow

Scope note: **"aura"/energy effects are out of scope for v1.** BoneDry is a rigging, cloth and
physics engine, not a VFX/particle system. Adding it would be a new subsystem, not a recipe.

## 6. Agent-facing layer

- `bonedry-mcp` (4 tools: `eval`, `inspect`, `tx`, `export`) wired into the agent config.
- Our own `SKILL.md` so any agent here knows the pipe language plus our recipe registry.
- End state: an agent asked for "a knight with a cape and a 2H sword, clips idle/walk/slash/
  block" produces verified, exported, import-tested output with no human touching an editor.

## 7. Stages

| Stage | Goal | Done when | Risk |
|---|---|---|---|
| **S0** | Make it build and package | CI matrix green; Windows + Linux + musl native binaries and the wasm/npm artifact downloadable; upstream `ci.yml` still passes on our fork | Highest — no Windows CI upstream, `opt-level=z` + LTO + `codegen-units=1` is slow on 4-core runners |
| **S1** | Prove game-ready | One biped rig exports to glb/Godot/Unity; numpy validator green; **Unity batchmode import test green locally** | Medium — what "drop-in" means per engine is unverified until this runs |
| **S2** | Clip pack library | Recipes + exports + both judges green for locomotion, combat, social packs | Medium — recipe fidelity, not engine, becomes the limit |
| **S3** | Agent wiring | MCP + skill + registry; an agent request produces a verified clip pack end to end | Low — depends only on S0/S2 artifacts |

S0 is planned in detail now. S1–S3 remain sketches until S0 is green.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Fork fails to build on Windows (upstream tests macOS arm64 only) | Patch locally in our fork; contribute the fix upstream. Windows job is isolated in the matrix so Linux/WASM work regardless |
| Slow CI builds delay iteration | Add a second release profile (`lto=off`, `codegen-units=16`) for iteration; keep upstream's size-tuned profile for published artifacts |
| Single vision model, no fallback | numpy structural gate is always-on and offline; the judge is additive and its outage degrades quality, never correctness |
| Judge flags intended behaviour | Recipe declares expected facts; the judge is *advisory* and the owner overrules; both are recorded |
| `opt-level=z` + `panic=abort` makes panics opaque | Keep debug symbols in the artifact; a `-O0`/debug build is produced per CI run for diagnosis |
| Disk pressure (31 GB free) | Builds never run locally. Only artifacts + a scratch Unity project live on this laptop |
| UE5 unverifiable locally | Explicitly marked structural-only in v1 reports |
| Upstream moves fast and diverges | `upstream` remote configured; periodic sync is part of S0 maintenance, not a surprise |

## 9. Owner decisions still open

1. Windows matrix: `msvc` vs `gnu` toolchain — recommend **msvc** (matches Unity tooling and
   Blender's expectations on Windows).
2. Whether UE5 verification is worth installing an editor for (large download) or stays
   structural-only in v1.
3. Whether to attempt contributing build fixes back upstream immediately or after S0.