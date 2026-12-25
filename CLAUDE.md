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
  biped/v3/             81-part pure-.bd plate knight (committed e71564b)
  biped/v4/             Sovereign Knight: sculpted via verify/meshkit + PBR texture graft
verify/
  run_pipeline.py       one recipe in, one verdict out; supports `pipeline_mode: direct_mesh`
                        (direct `agentrig-kit sculpt` -> GLB without BoneDry) or skinned
                        `rig.bd -> export -> agentrig-kit graft -> material treatment -> structural gate -> beauty shots -> judge`
  meshkit/              pure-Python+NumPy 3D sculptor (lathe, loft, box_beveled, extrude_poly) + PBR textures
  glb_graft.py          restores TEXCOORD_0, TANGENT, and PBR PNG textures across exported GLBs
  glb_validate.py       numpy-only structural gate (vectorized + JOINTS_0/anim/TEXCOORD_0 checks)
  materials.yml         name/mesh-keyed PBR rules (metal, gold, leather, cloth, flat)
  glb_materials.py      our material treatment, applied after export
  judge_vision.py       NVIDIA vision judge; curl transport, 503/429 backoff, view routing
  improve/              the self-sustaining loop
  test_improve.py       hermetic suite, no API key
  godot/                headless Godot geometry oracle (castle_measure.gd)
  web/                  three.js vendoring, harness, castle_shots.mjs, bone-free studio render_shots.mjs

.github/workflows/agentrig.yml — jobs
  native (windows/linux/musl), wasm, verifier-tests, recipe-gate,
  external-oracle, docker-publish, blender-import, godot-import,
  three-js-import, improve-loop, skill-loop (dispatch/push; cron paused)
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
python verify/improve/run_skill_cycle.py --state skills/state.yml   # what skill-loop runs
python verify/improve/which_models.py --role text                  # probe real models
python verify/test_glb_validate.py                                 # structural gate tests
python verify/test_improve.py                                      # no API key needed
```

## The two things this repo adds that upstream cannot

**1. The material treatment.** The DSL exposes `color=(r,g,b)` on parts and
nothing else — no roughness, no metallic. Every authored part therefore exports
as `default_alloy` at `metallicFactor 0.35`, so skin/cloth read as brushed
metal and three.js draws metal with no environment map as flat grey.
`verify/glb_materials.py` reads `verify/materials.yml` and rewrites materials
after export using both material name and owning mesh name (`precious_metal`
gold/crest at metallic 0.90, `forged_metal` helmet/steel/greatsword/shield at
0.85, `leather_wood` jerkin/saddle at 0.0 / roughness 0.76, `cloth_hair` at 0.0 /
roughness 0.94, and `modern_flat` base at metallic 0.0 / roughness 0.92).
`run_pipeline.py` applies it between export and the structural gate (honouring
optional `material_style:` in `manifest.yml`). **Any render of these packs must
set `scene.environment`** or metals come out grey (`biped/v2` carries 26
distinct materials; `biped/v1` carries one clay).

**2. The improve loop.** Variants are generated from declared axes in
`<recipe>/improve.yml` plus NVIDIA text-model rewrites, gated by strict eval and
the structural gate (with `--report` always written even under `--no-judge`),
then judged by a vision model chosen per run from a provider chain — NVIDIA
NIM → llama.cpp + Qwen2-VL-2B built on the runner → Ollama vision. **The canary
picks the provider:** each is asked the plate question and the first correct
answer wins; a provider that fails is skipped, and if none answer the judge is
INCONCLUSIVE and the loop continues advisory-only. When variants tie `base` at
full question score (e.g. `7/7`), `run_improve.py` ranks by a continuous
`quality_score` and runs a position-debiased side-by-side A/B VLM tie-breaker.
Round `N` decider `triage["changes"]` feed into Round `N+1` rewrites/repairs,
and `run_castle()` retries rejected scripts once with `repair_error`.

The `skill-loop` job (triggered on `workflow_dispatch` / push; scheduled cron paused)
runs on the verification container, caches `.llamacpp` (in local/hybrid mode) and
Playwright Chromium, folds each run's findings into branch `skill/auto` and opens a PR
to `main` (`skills/state.yml` + `skills/README.md`: run counter incremented
once per cycle, lessons, castle history, per-stage `--checkpoint` commits via
`persist_skill.sh`). The bot never merges `skill/auto`.

## Cross-model handoff log (updated 2026-12-16)

Keep this section updated whenever you change CI, `verify/`, or recipes so any
session/model picking up `dev/agentrig-skill-loop` or `main` knows the live state:

- **`agentrig.yml` & `Dockerfile`:** `blender-import`, `godot-import`,
  `three-js-import`, `improve-loop`, and `skill-loop` run in
  `ghcr.io/rachel1hen/agentrig-ci` (Playwright aligned to `1.65.2`), with
  Rust/Playwright/llama.cpp caches. `skill-loop` now has `needs: [native, wasm,
  docker-publish]` and `permissions: contents: write, packages: read`.
  `godot-import` exports each recipe into its own isolated project root with
  both `<kind>.godot.glb` and `<kind>.godot.tscn` (absolute `--out` paths).
- **Pipeline & Validators:** `run_pipeline.py` writes `--report` on all exit
  paths (fixing `castle` getting 0/20 gate + 0/10 detail under `--no-judge`),
  checks `clips_count` against the exported GLB's actual animation count/names,
  validates `.godot.glb`/`.unity.glb`/`.ue.glb` too, and validates `.tscn`
  `SubResource`/`ExtResource`/companion files. `glb_validate.py` is vectorized
  and verifies `JOINTS_0` bounds, `inverseBindMatrices`, and sampler output counts.
- **Castle oracles:** `castle_measure.gd` uses OBB occupancy + `PackedByteArray`
  directional enclosure sweeps so doorways do not flood-fill leak into exterior
  air; `castle_shots_page.mjs` places interior cameras relative to `bbox.min.y`
  with `THREE.Raycaster` clearance; `judge_vision.py` supports `view:` routing.
- **Improve & skill loop:** Fixed `NameError: notes` in `_repair_llm`,
  `persist_skill.sh` first-time branch creation + same-file `cp` guard, and
  `publish()` copying `out/*` into `best/`. `test_improve.py` closes server
  sockets cleanly and mocks `time.sleep` in capacity-retry tests.
- **Surgical Stage-2 repair loop:** `verify/improve/surgical_repair.py` applies the
  exact numeric fix that the deterministic audit (`audit_blueprint_structure`)
  already computed to the flagged part and re-audits, instead of regenerating the
  blueprint. It runs in the 5-Stage path (`_run_five_stage_once`) *before* the LLM
  surgical repair, and in the legacy path (`scaffold_new_recipe`) after
  `verify_scaffold_dir`. Repairs are local (only the flagged part or part group
  moves), a round that does not reduce the weighted finding count - or that
  introduces a new defect code - is rolled back, and findings that need authoring
  judgement (e.g. `LATHE_PLANAR_PART`) are reported as `unresolved` so the caller
  escalates to the LLM with the parts preserved. Covered by
  `verify/test_surgical_repair.py` (hermetic, no API key) in the `verifier-tests`
  job.
- **Stage-2 audit and critic now agree on "detached":** the auditor used a pairwise
  "distance to the nearest part" test with a flat 0.06m threshold, while
  `agentrig-kit critic` welds parts into bodies by their world AABB distance
  (`(bbox_diag * 0.015).max(0.025).min(0.06)`) and rejects every part outside the
  largest body. A leg chain that is internally consistent but floats behind the torso
  therefore passed the audit and was rejected by the critic one step later - the
  repair loop could "fix" the audit and still ship a disconnected asset.
  `blueprint_weld_tolerance` / `blueprint_part_groups` / `blueprint_detached_groups`
  in `verify/improve/blueprint_scaffold.py` mirror the critic, `audit_blueprint_structure`
  reports `DETACHED_PRIMARY_PART` per detached *group*, `snap_slightly_floating_parts`
  welds whole groups into the main body (instead of pulling parts onto their own
  neighbour, which used to drag an upper leg down onto its own shin), and
  `surgical_repair._op_detached` moves the whole group with the gap closed to just
  inside the weld tolerance - a hard 0.02m overlap would lift a grounded paw off the
  floor. A repair round may never increase the number of connected bodies.
- **An audit fix has to satisfy the auditor's *check*, not its hint:** the hint for
  `MIDLINE_PART_OFF_CENTER` says "set `at[1] = 0.0`", but the check measures the world
  AABB centre - a part rolled by `rot: [0, -90, 15]` keeps an off-centre AABB no matter
  what `at[1]` says. `_op_midline` therefore un-rolls the part first, re-measures, and
  only then translates it. The repair order inside one round is fixed
  (`_FINDING_PRIORITY`): the stance (`MISPLACED_PAW`) is corrected before anything is
  welded into the body, because a paw that floats at mid-leg is a stance problem and
  welding it first only moves it further from the floor.
- **The audit's torso set is one function, and a garment never empties it:**
  `blueprint_torso_indexes()` in `verify/improve/blueprint_scaffold.py` is the single
  source of truth for "which parts are the torso"; the audit and `surgical_repair.py`
  both call it, so a repair can never compute its target from a different torso than
  the audit measures. `_OUTERWEAR_NAME_RE` lists **garments only** and must never
  contain a body part name. PR #31 put `ribcage` and `chest` in that list, which
  removed the torso from the measurement set and silently disabled
  `ARM_COLLAPSED_INWARD`, `LEG_COLLAPSED_INWARD` and `BURIED_LEGS` for every
  blueprint whose torso part is named `ribcage`/`chest`/`torso_ribcage` - and it
  contradicted the audit's own comment about measuring the torso stack "across
  pelvis/waist/abdomen/spine/ribcage/chest". A segmented ribcage/chest is now
  handled by `_SEGMENTED_TORSO_NAME_RE`, which exempts it from
  `BLOATED_BLOB_TORSO` only (PR #31's actual intent) while still counting as
  torso mass. If the only torso-named part is a garment, the garment parts are
  used as a fallback: a worse measurement beats no measurement.
- **3D Sculpt + PBR Texture Graft + Beauty Renders:** Added `verify/meshkit/`
  (pure-Python/NumPy beveled/lathed/lofted meshes + procedural albedo/MR/normal
  PNG textures), `verify/glb_graft.py` (restores `TEXCOORD_0`, native-space
  `TANGENT`, and PBR textures onto BoneDry-exported `.glb`/`.godot.glb`/
  `.unity.glb`/`.ue.glb` cleanly without touching `crates/`), `render_shots.mjs`
  (bone-free 3D three.js studio turnaround renders), and showcase `biped/v4`
  (`mesh_script` support in `run_pipeline.py` & CI `godot-import`).
- **NIM Hardening:** `judge_vision.py` retries 503/429 limits; `providers.yml` &
  `providers.ci.yml` add `auto_nvidia` vision fallback before `llamacpp`, fix
  `chat_template_kwargs` bleed onto non-Nemotron models, raise `max_tokens`
  (4096 text / 1600 decider), and filter `reward`/`parse`/`ocr`/`neva`/`pixtral`.
  Docs updated in `docs/agentrig/{SKILL.md,MESHKIT.md,NIM_GUIDE.md}`.
- **CI stability fixes:** `verify/godot/{check_log.py,verify_import.gd}`
  pairs Godot `--headless` `ERROR:`/`at:` diagnostics to suppress only known
  dummy-renderer/progress-dialog noise while verifying scene load + instance
  creation; `recipe-gate` downloads named native/WASM artifacts (avoiding
  `.dockerbuild` artifact failures); `improve-loop` README render step sets
  `shell: bash`.
- **Improve-loop ratchet (2026-12-19, run #274 postmortem):** three bugs made the loop
  look like it was regressing and made progress below the floor unrecoverable.
  (1) `run_improve.py` picked the in-run winner by judge *pass count* with quality only as a
  tiebreak, and overwrote `best_quality` with the winner's quality even when lower - so "best 39"
  could become 34. It now ranks by `quality_score` via `beats_running_best()` (margin 0.5,
  a pass-count drop needs a +3.0 jump, tracked best never decreases); the final ranking is
  quality-first too. (2) `quality_score()` has two formulas (with/without a craftsmanship
  critique) and the critique only runs for LLM rewrites or candidates passing >= base, so
  scores were not comparable. A candidate that skips the critique now inherits the base's
  craft/defects/silhouette (`craft_imputed`), i.e. it is scored with the base's formula and
  can never win for free. (3) The winner is the max of several noisy judge draws, so it is
  re-judged once together with the base and must not regress on the AVERAGE pass fraction
  (`_rejudge_ratio`, reported as `confirm`); otherwise `promo_blocked_reason` says
  "not confirmed on re-judge". Each variant line now logs the judge id used.
  **Work-in-progress ratchet:** the 70/75% floor (and the >=50 scaffold gate) used to discard
  everything below it, so a new asset's best (e.g. 39) was dropped and the next dispatch
  re-scaffolded from scratch. `improve_recipe` now writes `result["checkpoint"]` when a
  confirmed variant beats this run's base by >= `CHECKPOINT_MIN_GAIN` (1.0) but is below the
  floor; `publish()` writes `<publish>/<id>/checkpoint/` (resumable recipe tree + part ledger)
  and `checkpoint.json`. `improve-promote` runs `verify/improve/wip_checkpoint.py` and
  force-pushes the tree to branch `wip/<kind>-<ver>` (`[skip ci]`; contains `recipes/<id>/` +
  `wip.json`). The `scaffold-recipe` job resumes from that branch (skips scaffolding; the
  run's base IS the previous best) unless the dispatch input `rescaffold` is true. Progress
  is only ever measured against the base of the SAME run - quality numbers are never compared
  across runs (non-deterministic judge, judge provider may change). When a recipe finally
  clears the gate, the PR commits the improved checkpoint variant, not the raw scaffold.
  The floor still gates showcase/README promotion. Limitation: resume covers the scaffold
  flow only; recipes already in `recipes/` that sit below the floor are not yet resumed.
  Covered by `verify/test_ratchet.py` (hermetic, in `verifier-tests`).
- **Work stays on CI:** Do not run `cargo build` or long improve/castle loops
  locally; push to `dev/agentrig-skill-loop` (only when no CI run is active on
  the branch) and verify via GitHub Actions.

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

- Unity & Unreal live editor GUI imports are NOT run on GitHub Ubuntu runners
  (no licensed Unity CI seat or UE5 Linux editor install). `recipe-gate` enforces
  strict structural export-contract checks on `.unity.glb`, `.ue.glb`, and `.ue.usda`
  (`check_unity_glb` + UsdSkel `check_usda`), while live engine runtime imports run
  in Blender, Godot 4, and Three.js. `verify/unity/ci_run.sh` requires licensed Unity credentials.
- The knight is 24 primitives: a mannequin with a helmet box, a cape rectangle
  and a gold bar. Real detail is authoring work (60–90 parts), not machinery.
- `biped/v3` script (`recipes/biped/v3/biped_pack.bd`) was authored alongside
  this work (~80 plate-knight parts); do not overwrite it — add its
  `manifest.yml` / `improve.yml` / `registry.yml` entry only after running
  through CI.
- `state_machine(..., transitions=[])` emits an undeclared `SubResource("SMTrans_0")`
  in `.godot.tscn` (upstream `bonedry-godot` bug); single-clip scripts (such as
  castles) must omit `state_machine()` to pass `check_godot_tscn`.
- We are ahead of `wrong-nebula/bonedry` (re-verified 2026-12-10: local
  `origin/main` is 12 ahead / 4 behind `upstream/main`; the 4 upstream commits
  are a skinning-quality series: independent GLB skin-metrics oracle, a gated
  `refine_skin` op, a PIS refiner port whose Phase-0 sweep honestly failed, and
  a tx-reset fix). The merge is conflict-free (`git merge-tree --write-tree`
  clean) and only additive for our exports — `glb_export.rs` adds a
  `bonedry_parent` entry under `extras` per link node, `dsl_spec.rs` registers
  `refine_skin`. It is a gated pull: merge, run the full CI, keep only if green.
- **CI state as of 2026-12-10 (run 48520941144, all green):** the recipe-gate
  artifact fetch was fixed by named downloads + `merge-multiple`; Godot
  untextured-tangent handling landed in 0f57bb6. `biped/v3` judged PASS 7/7
  (nemotron-3.5-super-vl). The README now carries a CI-rendered showcase
  (`docs/assets/*.png` + `docs/assets/models/*.glb`) — refresh these only when
  a newer run's renders are meaningfully better, never per-run.
## Recent upgrades (2026-12-10 / 2026-12-11)

### Phase A — Pipeline, self-improvement loop, and universal 1B–1T skill hardening (`46bb757`)
- **Multi-round carry-over:** `verify/improve/sweep.py` and `verify/improve/run_improve.py` carry forward both `base_text_override` (`.bd`) and `mesh_text_override` (`mesh.py` / blueprint) across rounds, tracking `is_mesh_rewrite` separately so `.bd` rewrites never mislabel `variant.mesh_script`.
- **Promotion-resilient `improve.yml`:** Added regex-safe axis anchors and underscore recipe ID handling; `publish()` copies `renders/` alongside promoted scripts; fixed exit-code precedence (`1 > 2 > 0 > 4`).
- **Universal 1B/8B/1T skill & graduation:** `docs/agentrig/SKILL.md` carries minimal golden templates + strict engine rules; `verify/improve/rewrite.py` includes `parse_python()` (`from ` prefix safe) and generalized graduation benchmark (`verify/improve/castle.py` keeps the exact `"Write the castle script now."` prompt for `target == "castle"` to preserve `FakeJudge` compatibility).
- **CI scheduling & manual controls:** `.github/workflows/agentrig.yml` runs on push/PR and manual `workflow_dispatch` (cron schedule paused to avoid races on `skills/state.yml`); bot promotions and skill evolution open PRs to `main` instead of pushing directly, and `dry_run` skips all git writes.

### Phase B — Isolated Rust companion workspace (`kit/agentrig-kit`)
- **Zero BoneDry modifications:** `kit/` is a completely standalone Cargo workspace (`kit/Cargo.toml` + `kit/agentrig-kit/`). Upstream `crates/bonedry-*`, root `Cargo.toml`, and root `Cargo.lock` are untouched so upstream merges and `ci.yml` binary size budgets remain clean.
- **Four CLI subcommands (`kit/target/release/agentrig-kit`, ~1.2 MB stripped release binary):**
  - `sculpt --in <blueprint.yml|json> --out <mesh.glb> [--tex-size 256] [--json]` — parses and strictly validates compact YAML/JSON blueprints (`version: 1`, `asset`, `materials`, `parts`), builds 8 watertight procedural primitives (`beveled_box`, `loft` with `flute_count`/`flute_amp`/`squareness`, `lathe` with `flute_count`/`flute_amp`, `extrude_poly`, `capsule`, `sphere`, `cone`, `torus`), handles `mirror_y` winding-safe reflection, `crease_deg` normal splitting, Mikktspace tangents, BoneDry Z-up -> glTF Y-up conversion, and pure-Rust 256×256 procedural PBR PNG baking (albedo + cavity AO + edge wear, metallicRoughness, tangent-space normal maps) across 14 presets.
  - `graft --source <mesh.glb> --target <variant.glb>... [--json]` — matches BoneDry-exported meshes by `name` + vertex count, re-injects `TEXCOORD_0`, freshly computed native-space `TANGENT`, and deduplicated embedded PBR PNG textures while preserving trailing binary chunks.
  - `critic --in <asset.glb> [--blueprint <bp.yml>] [--ground-z 0.0] [--json]` — `<10 ms` deterministic geometric & rigging critic checking finite attributes, normal unit length, degenerate triangles, `JOINTS_0`/`WEIGHTS_0` skinning bounds, ground contact (`min_z` vs `ground_z`), `attach_to` & connected-component floating-part AABB gaps, and rig symmetry; emits structured `findings[]` (`severity`, `part`, `code`, `issue`, `fix_hint`) and `score_0_100`.
  - `schema [--compact | --json-schema]` — emits a ~600-token compact cheat-sheet for 1B–1T LLM prompts or a full JSON Schema.
- **Auto-detection & seamless fallback:**
  - `verify/run_pipeline.py` auto-detects `mesh_blueprint` or `blueprint.yml`/`blueprint.yaml`/`blueprint.json` alongside existing `mesh.py` recipes, prefers `agentrig-kit graft` (falling back to Python `glb_graft.py` when the binary is absent), and attaches `report["kit_critic"]`.
  - `verify/improve/` (`sweep.py`, `rewrite.py`, `run_improve.py`, `sync_readme_assets.py`) auto-discovers blueprint recipes, routes LLM mesh rewrites/repairs through `propose_blueprint()` using `agentrig-kit schema --compact` + merged `kit_critic` findings, and promotes winning blueprints back to `recipes/<id>/`.
- **CI integration:** `.github/workflows/agentrig.yml` includes a cached `agentrig-kit` job (`cargo test --release && cargo build --release` + Python `test_improve.py`) and stages `agentrig-kit` into `recipe-gate`, `blender-import`, `godot-import`, `three-js-import`, `improve-loop`, and `skill-loop`.
- **Local/MSRV note:** `kit/agentrig-kit/Cargo.toml` caps `indexmap`/`serde`/`serde_json` to edition-2021-compatible versions so `kit/` compiles cleanly on both Rust 1.75+ and latest Rust `stable`.
- **Upstream sync & Node 24 Actions (2026-12-11):** Merged `wrong-nebula/bonedry` `be28c17c` (`v0.2.0` version alignment, `bonedry --version`, `macos-latest` + Linux ARM64 release runners) and upgraded GitHub Actions workflows from deprecated Node 20 actions (`checkout@v4`, `setup-node@v4`, `setup-python@v5`, `upload-artifact@v4`, `download-artifact@v4`, `cache@v4`, `docker/*`) to Node 24 major versions (`checkout@v6`, `setup-node@v6`, `setup-python@v6`, `upload-artifact@v6`, `download-artifact@v7`, `cache@v5`, `docker/login-action@v4`, `docker/setup-buildx-action@v4`, `docker/build-push-action@v7`) while keeping runtime Node on Node 22 LTS.

- **Run #56 fixes, continuous 0–100 hill-climbing, parallel local GGUF matrix & AgentRig README (2026-12-11):**
  - **Continuous 0–100 craftsmanship hill-climbing:** `verify/judge_vision.py` (`critique_visual_defects`) now scores `craftsmanship_score` (0–100); `verify/improve/run_improve.py` wires `craftsmanship_score`, `kit_critic` score, and defect penalties into `quality_score()`, critiques promising candidates, always includes the top LLM rewrite in A/B selection, tracks `best_quality` across rounds, and promotes incremental craftsmanship gains (`>= +0.5` with `score >= base`, no new major defects, and not unanimously beaten in A/B) so every run can climb steadily toward 98–99/100.
  - **Provider reliability & full rewrites:** `verify/improve/providers.py` excludes non-chat NIM models (`gliner`, `pii`, `extract`, `ner`, `bge`, `e5`, `deplot`, `kosmos`, `paddleocr`), marks hard 404/timeout/extraction failures `"bad"` immediately, rotates **only among verified healthy models**, supports local multimodal GGUF endpoints (`127.0.0.1`) for text/decider roles, and supports `local_fallback_url` in hybrid mode. `verify/improve/rewrite.py` raises `max_tokens` to `8192` so `.bd`/`mesh.py` rewrites stop truncating.
  - **Parallel per-recipe CI matrix & local Qwen3-VL GGUF:** `verify/improve/setup_llamacpp.sh` / `start_llamacpp.sh` / `providers.yml` default to `Qwen/Qwen3-VL-4B-Instruct-GGUF` (`Q4_K_M` + `mmproj-Q8_0`, ~2.75 GB, `--alias qwen3-vl -c 8192 --parallel 1`, selectable `8B` via `local_vlm_repo`). `.github/workflows/agentrig.yml` splits `improve-loop` into `discover-recipes` (`run_improve.py --list-recipes`) → parallel `improve-loop` matrix (1 dedicated 4-vCPU / 16 GB RAM VM per recipe, `provider_mode`: `hybrid` | `local_gguf` | `cloud`) → single fan-in `improve-promote` job, with `skill-loop` depending on `improve-promote` and sharing the `.llamacpp` cache.
  - **AgentRig-focused `README.md`:** Rewritten to document AgentRig exclusively, keeping BoneDry to a single line with a link to `https://github.com/wrong-nebula/bonedry` while preserving the `<!-- AGENTRIG_SHOWCASE:START -->` / `<!-- AGENTRIG_SHOWCASE:END -->` block for `sync_readme_assets.py`.

- **Run #59 CI fixes & AgentOS bare-metal Rust unikernel (`os/`) (2026-12-11):**
  - **Run #59 fixes:**
    - `verify/improve/run_improve.py`: made top-level `numpy` import optional so `discover-recipes` (`--list-recipes`) succeeds on lightweight Python runners without `numpy`.
    - `verify/judge_vision.py` & `verify/improve/providers.py`: added `"temporarily unavailable"`, `"content safety"`, `"service unavailable"`, `"502"`, and `"504"` to `_is_capacity()` so transient NVIDIA NIM content-safety outages retry politely.
    - `verify/run_pipeline.py`: `judge_gate: advisory` now keeps structural passes green (`rc=0`, `judge_advisory_inconclusive: true`) instead of failing the build on transient cloud judge `INCONCLUSIVE` outages (`strict` still blocks with `rc=2`).
  - **Isolated bare-metal Rust OS (`os/`):** Standalone Cargo workspace (`os/agentos-ai` + `os/agentos-kernel`, zero external crates, zero edits to upstream BoneDry or `kit/`). Compiles on stable Rust (`x86_64-unknown-none`) to a ~104 KB PVH ELF64 kernel (`XEN_ELFNOTE_PHYS32_ENTRY`) booting directly via QEMU `-kernel` in ~10 ms with 16 GiB 2 MiB huge-page identity mapping, IDT exception handlers, PIT-calibrated RDTSC timer, hardware `CR0`/`CR4`/`XCR0` AVX2+FMA activation, contiguous >98%-RAM Tensor Arena, bare-metal PCI VirtIO-Blk DMA driver, and zero-copy `no_std` GGUF v3 + `Q4_0`/`Q8_0`/`F32` transformer engine (`os/scripts/pack_and_run.py`).
  - **CI & runner reclamation:** Added `agentos-kernel` job (builds, tests, boots AgentOS under QEMU/KVM on `/dev/kvm` with TCG fallback, uploads bootable ELF + JSON telemetry), `agentos_mode`/`agentos_ram` workflow inputs, `os/scripts/debloat_runner.sh` (~30–35 GB disk reclamation on `ubuntu-latest`), and post-build `llama.cpp` source-tree cleanup in `setup_llamacpp.sh`.
- **Generic part-by-part hill-climbing & automatic part locking (2026-12-11):**
  - `verify/improve/part_climb.py`: Zero-hardcoding dynamic part discovery (`discover_parts`) from YAML/JSON blueprints (`parts[].name`), Python `mesh.py` AST builders (`build_*`/`make_*`/`add_*`/`sculpt_*` + named part calls), BoneDry `.bd` part/equip calls, GLB `mesh_names`, and Rust `kit_critic` findings.
  - Single-call per-part vision scoring (`verify/judge_vision.py` `critique_visual_defects(..., part_names=...)` + `providers.py`) fuses VLM per-part `score` (0–100) + `missing` guidance with deterministic `kit_critic` defects into a persisted `parts_state.json` ledger (`update_ledger`, `load_ledger`, `save_ledger`).
  - Parts reaching `>= 98/100` (configurable via `manifest.part_lock_threshold`) with zero major defects are **automatically locked**; `rewrite.py` injects the locked/focus directive into `.bd`, `mesh.py`, and blueprint prompts, and `enforce_locked_parts()` mechanically restores any locked part mutated or deleted by an LLM rewrite (YAML/JSON exact dict restore, Python AST function restore, `.bd` line restore).
  - `run_improve.py` blocks promotion if any locked part regresses, allows incremental focus-part promotion (`focus_delta >= 3.0`, no new major defects, not unanimously beaten in A/B), persists `best/parts_state.json` on publish, and `sync_readme_assets.py` commits `parts_state.json` alongside promoted recipe files so locks survive across CI runs.
- **Self-evolving cross-asset Claude Code skill (`docs/agentrig/SKILL.md` + `.claude/skills/agentrig/SKILL.md`) (2026-12-11):**
  - `verify/improve/skill_state.py`: Upgraded `skills/state.yml` (v2, backward-compatible with v1) with structured `skeleton_archetypes` (separating proven skeleton/socket/clip rigs by family like `biped`/`quadruped` from outer meshes) and theme-agnostic `part_craft_rules` (grouped by universal structural zone: `head_and_crown`, `torso_and_outerwear`, `limbs_and_footwear`, `held_props_and_attachments`, `materials_and_surface`, `rig_and_grounding`) distilled from `part_ledger` missing/locked milestones, `visual_defects`, `kit_critic_findings`, and `socket_warnings`.
  - `sync_skill_doc()` automatically updates the `<!-- AGENTRIG_SKILL_EVOLVED:START/END -->` block in `docs/agentrig/SKILL.md` and mirrors it to `.claude/skills/agentrig/SKILL.md` for zero-setup Claude Code `/agentrig` discovery, alongside a new **Designer-Grade Claude Code Playbook** (reuse proven skeleton archetype -> modular lockable parts -> 3 silhouette layers + 3 PBR contrasts + turnaround renders -> part-by-part self-critique & locking loop).
  - Wired into `improve-promote` (evolves and commits `docs/agentrig/SKILL.md`, `.claude/skills/agentrig/SKILL.md`, and `skills/` directly on `main` via `skill_state.py --evolve-from improve-out --sync-skill-doc`), `run_skill_cycle.py` + `persist_skill.sh` (on `skill/auto`), `rewrite.py` (`skill_craft_context` injects matching `rig_family` archetype + cross-asset checklists), and `castle.py` (`skill_pack` always preserves the evolved block).
- **Docker CI speedups & Run #63/#64 fixes (2026-12-11):**
  - **Run #63 fix (`verify/improve/setup_llamacpp.sh`):** Fixed `KeyError: 'filename'` when resolving GGUF weights from Hugging Face `/api/models/<repo>` by reading `f.get("rfilename") or f.get("filename") or ""` (works for both `Qwen3-VL-4B` and `8B`), and reuse pre-baked `/opt/llamacpp/llama-server` when present (falling back to source build outside Docker).
  - **Run #64 fix (`verify/judge_vision.py`, `verify/improve/providers.py`, `verify/improve/providers.yml`, `.github/workflows/agentrig.yml`):** Handled NVIDIA NIM's RFC-7807 rate-limit JSON (`{"status": 429, "title": "Too Many Requests"}`) in both `ask_image()` and `TextModel.complete()` retry loops, lowered canary `probe()` retries to `1` for fast VLM failover, widened `nvidia_vision_auto` `max_probe` from `4` to `8` (adding `gemma` and excluding OCR/embed models), and staggered parallel `improve-loop` matrix VMs by 6s each in cloud/hybrid mode to avoid simultaneous RPM bursts.
  - **Docker runtime optimizations (`.dockerignore`, `.github/Dockerfile`, `.github/workflows/agentrig.yml`):** Added `.dockerignore` (~20 KB BuildKit context), pre-baked portable static AVX2+FMA+F16C `/opt/llamacpp/llama-server` (~15 MB) plus `/opt/verify-web/node_modules` and `/opt/pw-browsers` Playwright Chromium directly into `ghcr.io/rachel1hen/agentrig-ci` (keeping GGUF weights in `actions/cache`), replaced 4 slow `npm ci` + Chromium cache/install blocks with an instant symlink + safe fallback, and removed duplicate ~50s `test_improve.py` runs from `improve-loop` and `skill-loop` (already gated by `agentrig-kit`).
  - **Dynamic `meshkit` part discovery (`verify/improve/part_climb.py`):** Extended `_PY_NAME_RE` to recognize `meshkit` primitive constructors (`box_beveled`, `lathe`, `loft`, `extrude_poly`, `sphere`, `cone`, `torus`, `capsule`, `cylinder`, `tube`), increasing `biped/v4` auto-discovered parts from 4 to 24.
- **Strict `<40 req/min` NVIDIA NIM global rate pacing (2026-12-11):** `verify/judge_vision.py` clamps remote RPM to `HARD_NVIDIA_MAX_RPM = 38.0` and adds smooth inter-request spacing (`(60 / rpm) * 0.85`) on top of the 60s sliding window to prevent burst 429s; `.github/workflows/agentrig.yml` divides a 36 RPM global NVIDIA budget across `strategy.job-total` parallel `improve-loop` VMs (e.g., 12 RPM × 3 VMs = 36 RPM < 40), runs `which_models.py --probe 3` only on `job-index == 0`, and sets `skill-loop` to 34 RPM.

### Sculta-Inspired Surface Smoothing & README Comparisons
- `kit/agentrig-kit` (`src/blueprint.rs`, `src/geom.rs`) and `verify/meshkit/geom.py` both support **crease-aware Loop subdivision** (`subdiv_levels: 0..2`, Hoppe/DeRose sharp-edge & corner pinning) and **volume-preserving, crease-preserving Taubin smoothing** (`smooth_passes: 0..8`, `λ = 0.2863`, `μ = -0.3008`) with UV-seam canonical vertex welding and area-weighted seam-welded smooth normals.
- `README.md` includes a Sculta-style Stock Blender (`bpy`) vs AgentRig hero comparison table and a measured Subsystem Benchmarks section (keeping `<!-- AGENTRIG_SHOWCASE:START/END -->` intact and never fabricating numbers).

### Parallel Latest-Per-Kind CI Gates
- `verify/improve/run_improve.py` (`discover_recipes(..., latest_only=True, gate_mode=...)`) defaults to **latest version per asset kind** (currently `["biped/v4", "quadruped/v2"]`), automatically skipping superseded `v1`/`v2`/`v3` recipes unless `--all-versions` or an explicit `--recipe <kind>/<ver>` is passed.
- `.github/workflows/agentrig.yml` runs `discover-recipes` on every event and fans out `recipe-gate` in parallel (`1 VM per active recipe` with aggregate `<40 req/min` NVIDIA NIM pacing) while restricting `blender-import`, `godot-import`, and `three-js-import` to active latest-per-kind recipes.

### Direct-Mesh Mode, 8k Smoothness, Reasoning+Vision-Critic Loop & Botanical Trees (2026-12)
- **`pipeline_mode: direct_mesh` (Skipping BoneDry for Pure Sculpted Assets):**
  - `verify/run_pipeline.py`, `verify/improve/sweep.py`, and `verify/improve/run_improve.py` support `pipeline_mode: direct_mesh` alongside skinned `.bd` grafting. When `direct_mesh` is active (auto-selected for sculpted vehicles, props, architecture, and botanical trees), `agentrig-kit sculpt` generates high-poly GLBs (`<kind>.glb`, `.godot.glb`, `.unity.glb`, `.ue.glb`, minimal `idle` node clip) directly without BoneDry primitive simplification or grafting.
- **8k Organic & Supercar Smoothness (`_boost_organic_8k_smoothness`, `ceramic_gloss` clearcoat):**
  - High-detail budgets (`>=4k–8k` tris) upgrade `loft`/`lathe`/`sphere`/`capsule`/`torus` to high density (`segments >= 24..32`, Loop `subdiv_levels: 1..2`, Taubin `smooth_passes: 2..3`) and **strip low `crease_deg` (`< 110°`)** on curved hulls, vehicles, and organic limbs so surfaces are mirror-smooth without sharp faceted ridges (reserving `crease_deg: 35–55` strictly for hard armor plates/architecture).
  - `kit/agentrig-kit/src/tex.rs` & `verify/meshkit/tex.py`: `ceramic_gloss` (`flat` pattern) generates a zero-ripple heightmap (`max - min == 0`) with smooth clearcoat sheen for supercars (`roughness ~0.14`) and glass glazing.
- **Reasoning-First Skeleton + Vision-Critic Coordinate Improvement Loop:**
  - `verify/improve/blueprint_scaffold.py` routes Stage 1 (`design_spec.yml`) and Stage 2 (`skeleton_blueprint.yml`) coordinate authoring through `_rank_reasoning_models` (preferring largest flagship reasoning models).
  - `vision_improve_blueprint_with_critic()` renders turnaround shots and pairs a Vision model with `agentrig-kit critic` + `audit_blueprint_structure` to refine blueprint coordinates visually before Stage 3/4 promotion.
- **Procedural Botanical Trees (`botanical_branch` + `leaf_spray`, zero boxes/cylinders/blobs):**
  - `kit/agentrig-kit/src/geom.rs`, `verify/meshkit/geom.py`, `verify/improve/blueprint_scaffold.py`, and `verify/improve/assembly_line.py`: Botanical trees use flared fluted `botanical_branch` splines (root collar flush at `ground_z`, recursive organic forks) and dense curved 3D `leaf_spray` clusters (`twig_branches` + veined `doubleSided` `foliage_leaf` PBR + `tree_bark` PBR). Audits flag raw boxes/blobs (`TREE_BOX_PRIMITIVE`, `TREE_BLOB_CANOPY`); `ref_image.py` filters out `minecraft`/`voxel`/`clipart`/`pixel art` decoys.
  - `assembly_line.py` adds botanical foreign-token filters (`roots_and_trunk`, `primary_boughs_and_twigs`, `foliage_leaf_sprays`); `surgical_repair._op_detached` pulls floating upper tree clusters down onto grounded trunks (`Z=0` preserved).
- **Static `agentrig-kit` musl build & Supercar Vehicle Repair Fixes:**
  - `.github/workflows/agentrig.yml` compiles `agentrig-kit` statically (`musl-tools` + `--target x86_64-unknown-linux-musl`) so container jobs never hit host `GLIBC_2.43` mismatches.
  - `blueprint_scaffold.py` & `surgical_repair.py` exempt sports/supercars from truck-chassis `hidden_chassis` false positives and auto-center one-sided horizontal `+X` body lofts when symmetric wheels straddle `X=0`.

### Universal Micro-Zone Landmark Assembly & Default 8k Smooth Quality (2026-12)
- **Focused Spatial Micro-Zones for Every Archetype (`verify/improve/assembly_line.py`):**
  - Small models (`30B`/`35B`/mini) lose spatial context on full-asset monolithic JSONs. `plan_assembly_stations()` splits **every asset type** (sports cars into 6 zones, utility vehicles into 4, ships/aircraft/craft into 3 dynamically scaled zones, bipeds/seated characters into 4–5, quadrupeds into 4–5, botanical trees into 3, architecture into 4, and arbitrary props/machines into 3 Stage-1 `bounds_m`-scaled Z-bands) so each worker generates 2–5 high-craft parts before `assemble_stations()` welds them onto deterministic sockets.
  - `_station_landmark_guidance()` routes Stage-1 `skeleton_landmarks` (`world_span`, `rot_deg`, `mirror_y`) into every worker's prompt using both `_STATION_LANDMARK_HINTS` and Z-band interval overlap (`_SPAN_Z_RANGE_RE`), while `_build_station_prompt()` injects exact Stage-1 `bounds_m` and archetype-specific meter scale laws (vehicles, trees, architecture, bipeds/quadrupeds, and general objects).
  - `_validate_station_blueprint()` and `_repair_station_ant_mistakes()` catch meter/cm explosions (`>1.45m` loft radii, `>5.8m` vehicle bounds), auto-upright flat lathe wheels (`rot: [-90, 0, 0]`), enforce symmetric `+Y` `mirror_y: true`, separate overlapping front/rear wheels, and filter foreign sibling parts across craft/architecture/vehicles/trees/characters.
- **Default `8k` Smooth Detail (`blueprint_scaffold.py`, `.github/workflows/agentrig.yml`):**
  - `scaffold_new_recipe()` and `agentrig.yml` default `tri_budget` / `poly_budget` to **`8000` (`"8k"`)** unless `lowpoly` / `low-poly` is explicitly requested in the recipe name/brief/workflow input.
  - `verify/improve/coordinate_audit.py` exempts armored/structural `pelvis` (`beveled_box`) from `"major"` `BLOCKY_BOX_ON_ORGANIC` false positives while enforcing sculpted multi-station `loft`/`sdf_blend`/`sphere`/`capsule` on organic anatomy (`head`, `torso`, `limbs`, `mud`, `diaper`) under 8k budgets.


### Full Neural Asset Preservation, Reference Fidelity Gate & Winding Guards (2026-12)
- **Full Neural GLB Preparation & Preservation (`hybrid_front.py`, `blueprint_scaffold.py`, `run_improve.py`):**
  - `prepare_neural_full_glb()` centers `X/Z`, grounds `min_y=0.0`, keeps `+X` front, computes normals + `TANGENT`, and bakes `COLOR_0` via 24-pass UV dilation to `512px` `baseColorTexture` PNG (while keeping native Hunyuan3D/TRELLIS.2 PBR textures intact).
  - `verify_scaffold_dir()` preserves `manifest["neural_full_glb"]` verbatim without running `agentrig-kit sculpt` over it, and `synthesize_manifest()` sets `preserve_source_mesh: true` + `tri_budget >= 16000` so `_run_five_stage_once(..., neural_full_mode=True)` fast-paths to Stage 5 and `run_improve.py::_llm_variants` skips no-op YAML/`.bd` edits under `direct_mesh`.
- **Stage-5 Reference-Image Fidelity Gate (`judge_vision.py`, `image_metrics.py`, `blueprint_scaffold.py`):**
  - Explicit user `reference_image` URLs fail loudly on download/screen error; Stage 5 builds a dark-slate-matted 3-panel `[REFERENCE IMAGE | GENERATED 3D FRONT | GENERATED 3D 3/4]` strip (`ref_vs_render.png`) and caps/fails runs (`fail_reference_mismatch`) when `compare_render_to_reference()` or foreground metrics diverge.
- **Concave Winding & Vehicle Guards (`kit/agentrig-kit`, `assembly_line.py`):**
  - Concave `lathe`/`loft` meshes normalize outward winding and `agentrig-kit critic` blocks `inverted_volume`; `assembly_line.py` rejects/repairs vehicle `rx`/`ry` wheel orientation swaps and floating undertrays.
