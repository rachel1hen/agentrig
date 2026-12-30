# AgentRig — operating notes

Standalone multi-stage AI + pure-Rust (`agentrig-kit`) 3D/2D asset generation,
rigging, refinement, and multi-engine verification pipeline (`direct_mesh` + local neural 3D).

---

## Fast AI Context Bootstrap (Read First — Zero Wasted Tokens)

1. Read `README.md` + `docs/AGENT_MAP.md` before exploring source files.
2. Query symbols/importers in `<20 ms` via Rust CodeGraph instead of broad grep:
   - `kit/target/release/agentrig-kit graph query <symbol_or_path> --json` (or inspect `docs/CODEGRAPH.json`)
   - Refresh index after structural edits: `kit/target/release/agentrig-kit graph index --root .`
3. Compress AI-to-AI prompts/plans via Caveman (`agentrig-kit caveman --mode full` or `AGENTRIG_CAVEMAN_MODE=full`).

---

## Standing rules

1. **All processing runs on CI.** Every recipe is exported through `direct_mesh` / local neural 3D,
   verified in Blender 4.5, Godot 4.4, and three.js, judged, and ranked on GitHub Actions runners.
2. **Never push twice rapidly on `main`.** `push` concurrency has `cancel-in-progress: true`, while
   `workflow_dispatch` uses `github.run_id` so scheduled dispatch runs are isolated. Still avoid
   overlapping pushes while `push` CI is running.
3. **Branch -> PR -> merge on green.** Automated skill/recipe promotions open a PR into `main`.

## Layout

- `docs/AGENT_MAP.md` + `docs/CODEGRAPH.json`: Caveman repo map & multi-language symbol/dependency graph (`111` files indexed).
- `kit/agentrig-kit/`: Pure-Rust procedural sculptor, PBR texture baker, UV/tangent grafter, mesh polisher, `<10 ms` critic, CodeGraph indexer (`graph`), Caveman compressor (`caveman`), and PNG SSIM/ΔE/IoU comparator (`metrics`).
- `os/`: Bare-metal Rust `no_std` AI unikernel (`agentos-ai` + `agentos-kernel`).
- `verify/run_pipeline.py`: Export + multi-engine verification pipeline -> `.glb`, `.godot.glb`, `.godot.tscn`, `.unity.glb`, `.ue.glb`, `.usda`, `.contact.png`.
- `verify/improve/`: 5-stage scaffold, local TripoSR/GPU 3D (`local_gen3d.py`, `hybrid_front.py`), Cloud->Local handoff + Caveman (`cloud_local_handoff.py`), VLM critic & evolutionary improve loop (`run_improve.py`).
- `recipes/`: Verified shipped assets (`oak_tree/v1/`, etc.).
- `docs/agentrig/` & `.claude/skills/agentrig/`: Cross-agent AgentRig skill definitions and showcase gallery.
- `verify/web/fx_pipeline.mjs`: Shared Three.js next-gen PBR & FX suite (cascaded shadows, albedo/roughness/AO maps, GPU instancing, translucent leaves SSS, particle petals, cloth simulation, SSR, volumetric fog/god-rays, rim light, motion blur, bloom) driven by `manifest.yml` `render_fx`.

## Review fixes (2026-12-29, not yet run on CI)

- **Promotion:** `run_improve.py` re-scores base and winner `AGENTRIG_CONFIRM_RUNS` (default 3) times each; repeats are sampled (temperature 0.4, new seed each) so judge noise is measurable; the gain must clear a one-sided 5% Student-t margin. No result = not confirmed. A scaffolded recipe ships only on judge PASS, >=50 quality and green `verifier-tests`. Auto-fetched references (`reference_explicit: false`) never affect scores.
- **Judge:** hedged answers are not verdicts; `judge_canary_pass` (must be yes) joins `judge_canary` (must be no); an unanswered question makes the pass INCONCLUSIVE. `oak_tree/v1` has 7 new questions: re-judge its 12/12 row. `verify/judge_agreement.py` = kappa against human labels (none exist yet).
- **Skill gate:** `sync_skill_doc` A/B-evaluates before writing; losing >20% of the vocabulary = `CONTENT_LOSS`.
- **Untrusted code:** MCP code and `mesh_script` run under `verify/sandbox_exec.py`. Custom film scripts (`verify/video/custom_film.py`) run there too, via `film_worker.py`. Without a working sandbox all of these are refused unless `AGENTRIG_ALLOW_UNSANDBOXED_CODE=1`.
- **Providers:** keys go to `curl` over stdin; OpenAI/Groq/Mistral/OpenRouter need `AGENTRIG_ALLOW_ALT_PROVIDERS=1`.
- **Locks:** threshold 99; a later score more than 5 below it releases the part.
