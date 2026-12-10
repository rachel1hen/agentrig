# AgentRig — operating notes

This repo is the usable layer around `wrong-nebula/bonedry` (MIT OR Apache-2.0).
The fork is the base; this repo is the part worth keeping. Nothing under
`crates/` has ever been changed, and no commit should change it.

---

## Standing rules

1. **All processing runs on CI.** The laptop only runs what CI legally or
   practically cannot. Every recipe is exported, judged, imported and ranked on
   a GitHub runner. If a local run feels necessary, it is a bug in CI's coverage.
2. **No engine changes.** Constraints in the engine are recorded in
   `recipes/registry.yml`, never worked around by editing upstream code.
3. **Branch → PR → merge on green.** Never push to `main` directly. A bot may
   commit to `main` only for documentation assets, never for recipe promotions.
4. **`gh` resolves `upstream` by default.** Every command needs
   `--repo rachel1hen/agentrig`, or it silently operates on `wrong-nebula/bonedry`.
5. **The laptop is a battery.** Nothing long-running survives the session, and a
   background job left armed is a bug.
6. **Never push while CI is running on the same branch.** `concurrency` has
   `cancel-in-progress: true`, so the new push cancels the running job and its
   artifacts vanish mid-upload. Every downstream job then fails with
   `Unable to download artifact(s): Artifact download failed after 5 retries`
   — a self-inflicted flake, not a code failure. Wait for the run, then push.

## Layout

```
crates/                 upstream, untouched
recipes/
  registry.yml          read this before authoring anything; constraints each cost a failed run
  <kind>/v1/            reference packs from the engine's own rigs
  <kind>/v2/            authored packs, plus improve.yml (declared sweep axes)
  <kind>/v3/            pending
verify/
  run_pipeline.py       one recipe in, one verdict out; export → material
                        treatment → structural gate → import oracle → judge
  glb_validate.py       numpy-only structural gate
  glb_materials.py      our material treatment, applied after export
  judge_vision.py       NVIDIA vision judge; curl transport, body to a file
  improve/              the self-sustaining loop
  test_improve.py       hermetic suite, no API key
  godot/                headless Godot geometry oracle
  web/                  three.js vendoring, harness, view capture
.github/
  workflows/agentrig.yml
  Dockerfile            the verification image
.github/workflows/agentrig.yml — jobs
  native (windows/linux/musl), wasm, verifier-tests, recipe-gate,
  external-oracle, blender-import, godot-import, three-js-import,
  docker-publish, improve-loop, skill-loop (6-hourly cron)
```

## Commands that matter

```bash
# Engine (never compiled locally). Windows artifact at ./target/release/bonedry.exe
./target/release/bonedry.exe eval --strict --deny-warnings <script.bd> --out <ABS>
./target/release/bonedry.exe spec --core

# One recipe through the whole gate
python verify/run_pipeline.py --manifest recipes/biped/v2/manifest.yml \
    --outdir out/biped_v2 --report out/biped_v2.verdict.json [--no-judge]

# Oracles
python verify/run_local_import.py --glb <f> --json <out>          # Blender, needs numpy
node verify/web/run_web_import.mjs --file <f> --rig skinned       # three.js
node verify/web/castle_shots.mjs --file <f> --outdir <dir>       # labelled views

# The loop
python verify/improve/run_improve.py --recipe biped/v2 --recipe quadruped/v2 \
    --providers verify/improve/providers.yml --workdir ... --publish ...
python verify/improve/run_skill_cycle.py --state skills/state.yml   # what the cron runs
python verify/improve/which_models.py --role text                  # probe real models
python verify/test_improve.py                                       # no API key needed
```

## The two things this repo adds that upstream cannot

**1. The material treatment.** The DSL exposes `color=(r,g,b)` on parts and
nothing else — no roughness, no metallic. Every authored part therefore exports
as `default_alloy` at `metallicFactor 0.35`, so a curated palette reads as
coloured plastic and three.js draws metal with no environment map as flat grey.
`verify/glb_materials.py` rewrites materials after export (modern_flat: metallic
0, roughness 0.92, slight desaturation) and `run_pipeline.py` applies it between
export and the structural gate. **Any render of these packs must set
`scene.environment`** or metals come out grey — the grey was the capture, not the
export (`biped/v2` carries 26 distinct materials; `biped/v1` carries one clay).

**2. The improve loop.** Variants are generated from declared axes in
`<recipe>/improve.yml` plus NVIDIA text-model rewrites, gated by strict eval and
the structural gate before any judge call, then judged by a vision model chosen
per run from a provider chain — NVIDIA NIM → llama.cpp + Qwen2-VL-2B built on the
runner → Ollama vision. **The canary picks the provider:** each is asked the
plate question and the first correct answer wins; a provider that fails is
skipped, and if none answer the judge is INCONCLUSIVE and the loop continues
advisory-only. A fallback model can therefore never turn CI red.

The 6-hourly cron folds each run's findings into branch `skill/auto`
(`skills/state.yml`: run counter, lessons, castle history, resume stage). The
bot never merges it. Committing per stage is what makes a killed run resumable.

## Judging rules

- Judge questions must be **discriminative and answerable** — counts and clear
  presence claims. Not "is this good?", not subtle yes/no spatial relations.
- Every manifest carries a **canary** whose expected answer is false for the real
  subject. A judge that agrees with everything fails it and reads INCONCLUSIVE.
- **The judge is non-deterministic.** The same horse render scored 4/7, 5/7 and
  7/7 across runs, with `saddle` and `ground_contact` the unstable questions.
  Never read one run's score as fact.
- The rewrite path is validated by the engine, not the judge — a bad model
  response self-corrects cheaply. That is why text models rotate and retry
  instead of having a provider chain.

## Model selection

Preference is expressed as **patterns**, never exact slugs: this tier lists
models it does not provision, and one wrong id costs a round. `NOT_TEXT` in
`verify/improve/providers.py` excludes embedders, rerankers, safety guards and
calibration probes by name. A 503 `Overloaded` is capacity, not a wrong model,
so it is retried in-process before rotation spends a different model.

## Windows traps (the laptop)

- `/tmp` is `C:\tmp` to Windows Python; `node`/`python` do not see bash's `/tmp`.
  Use `C:/Users/shahm/AppData/Local/Temp/...` or write inside the repo.
- The engine resolves a relative `--out` against the **script's** directory.
  Always pass absolute paths.
- Git will warn "LF will be replaced by CRLF" on every add. Benign.
- Python 3.10 locally; `trimesh`/`scipy` pip-install but crash against numpy 1.x.
  That is why the validator is numpy-only.
- **No Rust toolchain locally.** Everything Rust builds in CI.

## Known and accepted

- Unity import lane is written but blocked: no licensed seat, batchmode exits
  198. `verify/unity/ci_run.sh` needs iteration on real credentials.
- The knight is 24 primitives: a mannequin with a helmet box, a cape rectangle
  and a gold bar. Real detail is authoring work (60–90 parts), not machinery.
- `biped/v3` is accepted and not started, waiting on the owner's word.
- We are 20 commits ahead of, and 4 behind, upstream. The pull is conflict-free
  (nothing under `crates/` differs from the merge-base) but touches `glb_export.rs`
  and `dsl_spec.rs`, which our exports depend on. It is a gated pull: merge, run
  the full CI, keep only if green.