# Self-sustaining CI improve loop — implementation record

> **For agentic workers:** this plan was written after its tasks ran, and it is
> kept as the record. Design:
> `docs/superpowers/specs/2026-12-09-self-sustaining-ci-design.md`. Owner's
> instruction that shaped it: *"I want my CICD pipeline to be self sustained
> code improve prepare judge and improve and give out the final best output"*,
> with the follow-ups "add a fallback llm lamacpp + vison based ollama models
> fallbCK only for judge", "what if we add a decision based model too nemotron in
> nvidia", and the cron: *"a corn job in github action which run after every
> 6hr its job is to improve our skill the more the better as i want to test this
> skill after it has improved a lot that if it can create a castel the more
> detailed the better from inside and outside as i will be moving my camera
> inside too"*.

**Goal:** one CI job per recipe that runs
`code → generate variants → strict eval → render → judge → rank → publish`, plus
a 6-hourly cron that folds each run's findings into the repo's authoring skill
and grades that skill on a castle benchmark.

**Architecture:** the loop never re-implements the gate. It calls
`verify/run_pipeline.py --no-judge` exactly as `recipe-gate` does, and judges
through `verify/judge_vision.py`, so every variant faces the checks the shipped
packs passed. Providers are OpenAI-compatible rungs selected per run by the
manifest's canary; the text side rotates models and retries instead.

**Tech Stack:** upstream engine CLI (no engine changes), numpy-only verifier,
Blender/Godot/three.js oracles, NVIDIA NIM + llama.cpp + Ollama, GitHub Actions.

## File structure

| File | Responsibility |
|---|---|
| `verify/improve/providers.py` | Provider chain: NVIDIA NIM → llama.cpp → Ollama, chosen per run by the canary; text/decider model lists with discovery and rotation |
| `verify/improve/providers.yml` | The declared rungs and pinned text/decider preferences |
| `verify/improve/sweep.py` | Declared axes in `recipes/<kind>/vN/improve.yml` → variant recipe directories |
| `verify/improve/rewrite.py` | NVIDIA text-model rewrites, seeded with `registry.yml`'s constraints |
| `verify/improve/decide.py` | Nemotron reasoner: triage between rounds, explain the winner; advisory only |
| `verify/improve/castle.py` | The benchmark: author, gate, Godot measure, three.js views, score, lessons |
| `verify/improve/run_improve.py` | The loop and the ranked report |
| `verify/improve/run_skill_cycle.py` | One 6-hourly cycle: packs + castle + state merge |
| `verify/improve/skill_state.py` | `skills/state.yml`: run counter, resume stage, lessons, castle history |
| `verify/improve/setup_llamacpp.sh` | Builds llama.cpp by latest release and fetches Qwen2-VL-2B by API, not by URL |
| `verify/improve/start_llamacpp.sh` | Starts (or attaches to) `llama-server` on 127.0.0.1:8080 |
| `verify/improve/persist_skill.sh` | Loads/commits the skill branch `skill/auto` |
| `verify/godot/castle_measure.gd` | Headless geometry oracle: extent, interior volume, headroom, largest room |
| `verify/web/harness.mjs` | three.js vendoring + server, extracted from the import oracle |
| `verify/web/castle_shots_page.mjs` | Loads an export, moves a camera through it, returns labelled views |
| `verify/web/castle_shots.mjs` | Node driver for the above, writing PNGs plus a contact sheet |
| `verify/test_improve.py` | Five hermetic checks against a fake OpenAI judge; no API key |
| `recipes/*/v2/improve.yml` | Declared sweep axes for each v2 pack |

## What the run does

1. Judge the shipped pack first — it is the report's reference, and its failures
   are the only feedback a rewrite can act on.
2. Try the declared axes (one at a time) plus one LLM rewrite with one repair
   retry that feeds the engine's own error back.
3. Anything failing `--strict --deny-warnings` or the structural gate is
   rejected before a judge is asked.
4. Judge survivors, rank by questions passed, ask Nemotron whether to continue.
5. Publish the winning variant's exports plus `report.json`/`report.md`.

## The three ways a variant can be graded

| Oracle | Sees | Why |
|---|---|---|
| engine `--strict --deny-warnings` + structural gate | everything | mechanical, offline, always on |
| vision judge (provider chain, canary-probed) | the exterior render | constrained questions only |
| Godot `castle_measure.gd` | the imported mesh itself | interior volume, headroom, room span — what a contact sheet cannot show |

Headless Godot has no rendering backend, so the flythrough the judge sees is
captured by the three.js lane the import oracle already runs (headless Chromium,
SwiftShader WebGL), `verify/web/castle_shots.mjs`.

## Executed evidence

- `python verify/test_improve.py` — **5/5**: sweep expansion (both recipes'
  axes match their shipped packs), dead provider skipped, no-provider advisory,
  end-to-end loop (6 variants, ranked report, best/ published), castle stage
  (script written, gated, views captured, score recomputed to match).
- `node verify/web/run_web_import.mjs --file out/biped/biped.glb --rig skinned`
  still passes after extracting `harness.mjs` (1 skinned mesh, 16 bones, 5 clips,
  222/320 samples moved) — the refactor did not disturb a green lane.
- `node verify/web/castle_shots.mjs --file out/biped/biped.glb` produces 12
  labelled views plus a contact sheet; the knight is visible in every tile.
- `.github/workflows/agentrig.yml` parses; 10 jobs; `improve-loop` on PR/dispatch,
  `skill-loop` on `23 */6 * * *` + dispatch, each in its own concurrency group so
  neither cancels the merge gate.

## Verified engine limits this work rests on

- The engine spec's part vocabulary is `part_box`, `part_cyl`, `part_capsule`,
  `part_gear` — **no cone**, so a castle spire is a stack of shrinking cylinders.
- There is **no camera operator** in the core spec, so "moving my camera inside"
  is the viewer's camera: the castle exports to glb/unity/ue/usda and the owner
  flies through it in three.js, Unity or Godot.
- Judge provider selection is the canary: a provider that answers the plate
  question wrong is skipped, never trusted. No provider ⇒ INCONCLUSIVE and the
  loop continues advisory-only, exactly as the recipe gate does today.

## Deferred

- A Unity import lane (still blocked on a licensed seat), and the rider
  character.
- Covering `castle_measure.gd` by a Godot run in CI happens when the first real
  castle attempt reaches the `skill-loop` job; until then it fails closed (empty
  measurement ⇒ no interior score, recorded as a lesson).