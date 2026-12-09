# Detailed v2 asset packs — implementation record

> **For agentic workers:** this plan was written after its tasks ran. The
> probes (verify/probes/, run against the local engine artifact on 2026-12-09)
> settled every open question before authoring began, so what follows is the
> executed path with evidence, kept as the record for anyone extending these
> packs. Design: `docs/superpowers/specs/2026-12-09-detailed-assets-design.md`.

**Goal:** two detailed v2 recipe packs — an armored knight (biped/v2) and a
horse with saddle and mane (quadruped/v2) — flowing through every existing
CI oracle unchanged.

**Architecture:** the engine ships no armor operators and its `quadruped_rig`
is a fixed wolf template, so both packs are authored in the `.bd` language.
The knight is an assembly of body parts + armor re-rigged with
`skeleton()`+`bone(..., tag=)` and `bind_skin()` (skinned export, proven
generators). The horse is an assembly re-rigged with `rig_from_parts()` using
the gait generator's exact link names (rigid export, same shape as v1).

**Tech Stack:** upstream engine CLI (no engine changes), numpy-only verifier,
Blender 5.3 + Playwright/three.js import oracles, GitHub Actions.

## File structure

| File | Responsibility |
|---|---|
| `verify/probes/*.bd` | Ten probe scripts recording engine capability boundaries; every one is a passing or deliberately-rejected experiment |
| `recipes/biped/v2/biped_pack.bd` | The knight: body + armor assembly, tagged skeleton, bind_skin, engine greatsword/shield, cape, hair, 5 clips, HumanoidSM |
| `recipes/biped/v2/manifest.yml` | Expectations (skinned, 5 clips), exports, discriminative judge questions + plate canary |
| `recipes/quadruped/v2/quadruped_pack.bd` | The horse: gait-named links, saddle links, cloth mane/tail, 5 clips, QuadrupedSM |
| `recipes/quadruped/v2/manifest.yml` | Expectations (rigid, 5 clips), exports, judge questions + canary |
| `recipes/registry.yml` | Both packs listed; nine new engine constraints recorded |
| `.github/workflows/agentrig.yml` | Version-keyed output paths in recipe-gate, blender-import, godot-import, three-js-import |
| `verify/unity/ci_run.sh` | Same version-keyed path fix (lane still blocked on a Unity seat) |

## Executed tasks and evidence

1. **Probes settled the design surface** (all against `target/release/bonedry.exe`):
   - `equip(<custom part>)` — REJECTED both as binding and string ("unknown 3D
     preset"); the spec's `<custom_part>` form is unimplemented.
   - `part_*` on a rig — REJECTED ("requires an assembly input").
   - Cross-rig `joint()` — REJECTED ("unknown child").
   - `load()` of a skinned GLB — returns one mesh; skeleton lost.
   - `walk_cycle`/`run_cycle` on a `rig_from_parts` rig — eval clean but the
     clips are FROZEN: the generators discover legs by `links_with_tag(...)`
     with no name fallback (locomotion.rs:99-109), and untagged links produce
     static poses that pass lint because nothing can slide.
   - `skeleton()` + `bone(..., tag=)` + `bind_skin(mesh=<assembly_var>)` —
     PASS: all five clips move, export skinned, three.js 192/280 samples.
   - `socket`+`equip`+`cloth_cape`+`cloth_hair` on an authored rig — PASS.
   - Authored quadruped with gait-named links + `quadruped_gait` — PASS lint
     and three.js (153/204 samples).
2. **Knight pack** (`recipes/biped/v2/`): eval exit 0 under
   `--strict --deny-warnings`; pipeline gate PASS (skinned, 26 meshes, 5
   clips); Blender 1 armature / 5 actions / 24-of-28 bone samples moving;
   three.js 192/280.
3. **Horse pack** (`recipes/quadruped/v2/`): eval exit 0; pipeline gate PASS
   (rigid, 22 meshes, 5 clips); Blender 5 actions / 40-of-44 samples; three.js
   300/440.
4. **CI path collision fix**: v1 and v2 share `manifest.yml` basenames and
   version-less outdirs, so recipe-gate, blender-import, godot-import and
   three-js-import now key outputs on `kind_version`; the sed expressions were
   verified locally against all four manifests.
5. **Ship**: commit on `dev/agentrig-v2-packs`, push, PR, merge when all jobs
   green (`gh --repo rachel1hen/agentrig` — bare gh resolves upstream).

## Deferred (follow-on, not in this plan)

- The self-sustaining CI loop the owner asked for after this work: a variant
  sweep (code → prepare → judge → best) inside recipe-gate. Design separately.
- Rider character, skinned horse via bind_skin, Unity lane (still licence-
  blocked), any engine change (standing rule).