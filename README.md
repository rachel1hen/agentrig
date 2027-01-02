# AgentRig

**Local-first 3D asset generation, reference-faithful verification, and continuous visual self-improvement.**

AgentRig turns a text prompt or reference image into verified, engine-ready `.glb` assets and scenes (`.godot.tscn`, `.godot.glb`, `.unity.glb`, `.ue.glb`, `.ue.usda`, `.usda`) using **100% local GPU/CPU tooling** — no paid hosted 3D APIs required.

---

## How AgentRig Generates & Verifies 3D Assets

Depending on your hardware and input, AgentRig routes through pure-Rust AR3W reconstruction, open-weight neural backends, or 5-stage procedural sculpting, and validates every export in headless Blender, Godot 4, Three.js, and Khronos `glTF-Validator`:

1. **Pure-Rust AR3W Reconstructor & Contextual UCB1 Routing (`agentrig-kit reconstruct`, `route`, `evolve`):**
   Pure-Rust [`kit/agentrig-kit`](kit/agentrig-kit/) reconstructs watertight, grounded PBR `.glb` meshes directly from a single reference image on CPU (~220–290 ms at `res=64`) using distilled 8-slice Z-envelope & palette priors stored in [`skills/ar3w_weights.json`](skills/ar3w_weights.json). A **UCB1 + EMA contextual router** (`agentrig-kit route` & `skill_3d_memory.py`) scores and promotes backends (`agentrig_kit_reconstruct`, `spar3d`, `sf3d`, `triposr`, `local_blender_procedural`) and reconstruction hyperparameters per `archetype:device` context.
2. **Hybrid Neural + Procedural Reference Refinement (`TripoSR`, `SPAR3D`, `SF3D`, `Hunyuan3D 2.1`, `TRELLIS.2` + `hybrid_front.py`):**
   When an open-weight 3D backend or Rust `reconstruct` generates a mesh, `verify/improve/local_gen3d.py` + `hybrid_front.py` align it to `+Y` up / `+X` front, run Rust `agentrig-kit polish` (seam vertex welding, outward smooth normals, Taubin denoising, Mikktspace tangents), project sharp front reference details onto mesh UVs (`uv_front_sharpness`), attach crisp procedural focal parts (`eye_L`, `eye_R`, `horn_crest`), and bake PBR albedo/normal/ORM textures (`neural_full_glb`).
3. **Zero-Image Skill Synthesis & `<8B` MCP Server (`verify/blender_mcp_bridge.py`):**
   When no reference image is provided, `query_learned_skill` and `scaffold_3d_asset` query [`skills/state.yml`](skills/state.yml) / [`skills/ar3w_weights.json`](skills/ar3w_weights.json) to synthesize anatomically grounded blueprints & Rust GLBs from learned 3D priors (`goblin`, `oak_tree`, `unicorn`, `wizard`), while `mcp_tool_telemetry` auto-normalizes `<8B` model argument aliases and tunes tool hints.
4. **5-Stage Micro-Zone Procedural Sculpting & Multi-Engine Gate (`pipeline_mode: direct_mesh`):**
   For vehicles, hard-surface props, botanical trees, or multi-part concepts, `verify/improve/blueprint_scaffold.py` + `assembly_line.py` decompose assets into bounded spatial micro-zones compiled by Rust `agentrig-kit sculpt`, verified via `agentrig-kit critic`, Khronos `glTF-Validator`, headless Blender/Godot/Three.js, SSIM/IoU metrics, and Stage-5 `[REFERENCE | FRONT | 3/4]` vision judging.
5. **Continuous Evolution Across All Recipes (`scripts/run_all_pipelines_and_evolve.py` & `improve-loop`):**
   `scripts/run_all_pipelines_and_evolve.py --apply` runs all active recipes (`goblin/v1`, `medussa_head/v1`, `oak_tree/v1`, `unicorn/v1`, `wizard/v1`), auto-rigs character/creature/bust exports into movable skinned `.glb`s (`humanoid`, `quadruped`, `mechanical_prop`), executes Rust `reconstruct --evolve` + `critic` and MCP telemetry, and updates `skills/ar3w_weights.json`, `skills/state.yml`, [`docs/agentrig/SKILL.md`](docs/agentrig/SKILL.md), and [`docs/agentrig/references/evolved_field_log.md`](docs/agentrig/references/evolved_field_log.md) (A/B-gated against [`docs/agentrig/evals/evals.json`](docs/agentrig/evals/evals.json)).

---

## Quick Start

### 1. Build `agentrig-kit` (Pure-Rust Sculptor, Reconstructor, Router & Critic)

```bash
cargo test --manifest-path kit/Cargo.toml --release
cargo build --manifest-path kit/Cargo.toml --release
kit/target/release/agentrig-kit schema --compact
```

### 2. Reconstruct 3D `.glb` on CPU & Route/Evolve `ar3w_weights.json`

```bash
# Pick best backend via contextual UCB1 + EMA scorecard
kit/target/release/agentrig-kit route --archetype biped --device cpu --has-image --weights skills/ar3w_weights.json --json

# Reconstruct grounded PBR mesh from reference image + evolve routing & prior stats
kit/target/release/agentrig-kit reconstruct   --image recipes/wizard/v1/ref_front.png   --out out/wizard_cpu.glb   --weights skills/ar3w_weights.json   --evolve skills/ar3w_weights.json   --subject Wizard --archetype biped --res 64 --json
```

### 3. Run All Recipe Pipelines & Evolve Skills / Weights

```bash
# Verify every active recipe pipeline + Rust reconstruct/critic + <8B MCP telemetry
python3 scripts/run_all_pipelines_and_evolve.py --apply --fresh-policy

# Or run a single recipe multi-engine export
python3 verify/run_pipeline.py   --manifest recipes/oak_tree/v1/manifest.yml   --outdir out/oak_tree_v1   --report out/oak_tree_v1.verdict.json
```

### 4. Generate a New Asset From Prompt or Reference Image

```bash
python3 verify/improve/local_gen3d.py --probe
python3 verify/improve/blueprint_scaffold.py   --name "Medusa Head"   --brief "Classical bronze bust with coiled snakes"   --reference-image https://example.com/medusa.png   --out recipes/medusa_head/v1
```

### 5. Run Full Matrix on GitHub Actions (`workflow_dispatch`)

Push commits touching only `docs/`, `skills/`, or `scripts/` run fast self-tests and skip heavy downstream jobs; to run the **full matrix** (`recipe-gate`, `Blender 4/5 import`, `Godot 4 import`, `three.js import`, `improve-loop`, `improve-promote`, `skill-loop`), open **Actions -> AgentRig -> Run workflow**:
- `recipe`: `auto` *(all active recipes)*, `oak_tree/v1`, or a brand-new asset name (e.g., `Ganesha`, `Medusa Head`)
- `reference_image`: optional HTTPS URL or repo-relative path (`none` to disable)
- `provider_mode`: `hybrid` *(NIM cloud + local `Qwen/Qwen3-VL-4B-Instruct-GGUF`)*, `local_gguf`, or `cloud`
- `rounds` / `max_variants`: hill-climb rounds & variants per round

---

## AI Context & Zero-Token-Waste Codebase Map

> **For fresh AI sessions (or after context compaction):** Read this section + [`docs/AGENT_MAP.md`](docs/AGENT_MAP.md) first. You do **not** need to scan dozens of files to understand AgentRig.

### 1. CodeGraph (`agentrig-kit graph`) & Pre-Indexed Repo Map
Inspired by [CodeGraph](https://github.com/colbymchenry/codegraph), AgentRig builds its symbol + dependency graph directly inside pure-Rust `agentrig-kit` (`kit/agentrig-kit/src/codegraph.rs`, zero extra dependencies):
- [`docs/AGENT_MAP.md`](docs/AGENT_MAP.md) — **Caveman-dense architectural map**: language mix, pipeline arrows, native Rust commands, top 18 hotspot files with exact `path:line` anchors, and subsystem file index.
- [`docs/CODEGRAPH.json`](docs/CODEGRAPH.json) — Machine-readable symbol definitions, imports, and resolved cross-file edges across all **128 source files** (**93,201 LOC**, `.rs`, `.py`, `.mjs`, `.js`, `.ts`, `.gd`, `.cs`, `.sh`).
```bash
# Instant symbol / caller / file lookup (<20 ms)
kit/target/release/agentrig-kit graph query handoff_reason_then_local --json
# Refresh CODEGRAPH.json + AGENT_MAP.md + check Rust-vs-Python LOC ratio
kit/target/release/agentrig-kit graph index --root .
```

### 2. Caveman AI-to-AI Compression (`agentrig-kit caveman` + `cloud_local_handoff.py`)
Adapted from [Caveman](https://github.com/JuliusBrussee/caveman), **Caveman Mode** removes articles/filler while preserving **code blocks, inline symbols, coordinates (`[x, y, z]`), paths, CLI flags, numbers, URLs, and negations (`never`, `not`, `no`, `only`)** verbatim:
- **Cloud -> Local Handoff:** When `AGENTRIG_SPLIT_CLOUD_LOCAL=1` (`--split-cloud-local`), the Cloud Reasoner writes a terse implementation plan -> `caveman_compress_text()` compresses it (`AGENTRIG_CAVEMAN_MODE=full|ultra|lite|off`) before sending to the compact `4096`-ctx Local 4B Worker -> local worker compiles strict JSON/Python/text (`thinking=False`) -> deterministic validator checks + Cloud fallback if invalid.
```bash
kit/target/release/agentrig-kit caveman --mode full --in plan.md --json
```

### 3. End-to-End Execution Map (Every Stage -> Exact File)

| Stage / Job | Key Entrypoints | Inputs -> Outputs |
|---|---|---|
| **0. Preflight / Env** | `verify/improve/local_gen3d.py --probe`, `kit/agentrig-kit/src/codegraph.rs` | Detects GPU/MPS/CPU 3D backends, Blender, `gltf-validator`; `graph`/`caveman`/`metrics` CLI |
| **1. Hybrid 3D Front-End** | `verify/improve/local_gen3d.py`, `hybrid_front.py`, `scripts/runners/triposr_fast.py` | Reference image -> `reconstruct`/neural mesh (`+Y` up / `+X` front) -> Rust `polish` + front UV projection + focal `eye`/`horn` parts -> PBR GLB |
| **2. Direct-Mesh Scaffold** | `verify/improve/blueprint_scaffold.py`, `assembly_line.py`, `surgical_repair.py`, `rig_styles.py` | Text/ref -> `design_spec.yml` -> micro-zone `blueprint.yml` -> `agentrig-kit sculpt` + `critic` -> `.glb` |
| **3. Cloud/Local LLM Layer** | `verify/improve/providers.py`, `providers.yml`, `cloud_local_handoff.py` | Hybrid NIM Cloud Reasoner + Caveman plan compression -> local `llama-server` `:8080/v1` / NeuralSplice `:18092/v1` |
| **4. Multi-Engine Verify Gate** | `verify/run_pipeline.py`, `glb_validate.py`, `scene_precheck.py`, `image_metrics.py`, `judge_vision.py` | `.glb` -> Khronos `glTF-Validator` + `critic --ref-image` + Rust `metrics --foreground` (Sobel + head-crop) + Blender/Godot 4/Three.js + 6-panel `ref_vs_render.png` |
| **5. Hill-Climb & Skill Eval** | `verify/improve/run_improve.py`, `sweep.py`, `decide.py`, `reward_models.py`, `skill_eval.py` | Multi-round mutations (`>=99` part lock, conditional unlock of frozen `neural_full.glb` on ref-fidelity fail) + `improve-promote` PR + `docs/agentrig/evals/evals.json` |
| **6. CI Workflows** | `.github/workflows/ci.yml`, `.github/workflows/agentrig.yml` | `CI` (`cargo test` kit + os, Python compileall); `AgentRig` (`agentrig-kit`, `agentos-kernel`, `verifier-tests`, matrix `improve-loop` -> PR) |

### 4. Pure-Rust Expansion (`kit/agentrig-kit`) vs. External Compilers (`anomalyco/blood`)
AgentRig began ~60% Rust and grew Python verification tooling to ~79% of LOC while growing native Rust back to **16.4% (14,915 LOC across 22 files)**. To claw hot paths back into native static Rust **without** taking a brittle dependency on an experimental compiler like [Blood](https://github.com/anomalyco/blood) (pre-alpha toolchain/ABI instability would break automated CI runners), AgentRig adopts Blood's core systems discipline directly inside **`kit/agentrig-kit`**:
- Unified 11-command static binary (`reconstruct`, `route`, `evolve`, `sculpt`, `polish`, `graft`, `critic`, `schema`, `graph`, `caveman`, `metrics`) built with zero extra Crate dependencies (`flate2`, `serde`, `serde_json`, `serde_yaml`, `indexmap`).
- Deterministic PNG pixel/SSIM/Lab ΔE/Silhouette IoU comparison (`imgmetrics.rs`), AST/symbol graph indexing (`codegraph.rs`), and AI-to-AI Caveman compression (`caveman.rs`) now execute natively in Rust with transparent Python fallbacks.

## CI-Generated Showcase

Every image and `.glb` below was generated, verified, and rendered in headless Chromium ([`verify/web/render_shots.mjs`](verify/web/render_shots.mjs)) by CI — never exported by hand.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/goblin_v1.png" alt="goblin/v1" width="95%" /><br/>
      <b><code>goblin/v1</code></b> (`biped`, `91.5/100`) · <a href="docs/assets/models/goblin_v1.glb">GLB</a> · <a href="docs/assets/goblin_v1_turnaround.png">Turnaround</a>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/wizard_v1.png" alt="wizard/v1" width="95%" /><br/>
      <b><code>wizard/v1</code></b> (`biped`, `91.5/100`) · <a href="docs/assets/models/wizard_v1.glb">GLB</a> · <a href="docs/assets/wizard_v1_turnaround.png">Turnaround</a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/oak_tree_v1.png" alt="oak_tree/v1" width="95%" /><br/>
      <b><code>oak_tree/v1</code></b> (`prop_creature`, `91.0/100`) · <a href="docs/assets/models/oak_tree_v1.glb">GLB</a> · <a href="docs/assets/oak_tree_v1_turnaround.png">Turnaround</a>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/unicorn_v1.png" alt="unicorn/v1" width="95%" /><br/>
      <b><code>unicorn/v1</code></b> (`quadruped`, `89.5/100`) · <a href="docs/assets/models/unicorn_v1.glb">GLB</a> · <a href="docs/assets/unicorn_v1_turnaround.png">Turnaround</a>
    </td>
  </tr>
</table>

<!-- AGENTRIG_SHOWCASE:START -->
| Pack | Active Best | Origin | Vision Judge | Quality Score | Aesthetic |
|---|---|---|---|---|---|
| `goblin/v1` | `base` | shipped (`base`) | 7/7 | 70.7 | 7/10 |
| `medussa_head/v2 -> medussa_head/v3` | `pbr_crisp_cavity` | **promoted** | 7/7 | 76.3 | 8/10 |
| `oak_tree/v1` | `base` | shipped (`base`) | 7/7 | 37.9 | 4/10 |
| `unicorn/v1` | `base` | shipped (`base`) | 7/7 | 67.8 | 7/10 |
| `wizard/v1` | `base` | shipped (`base`) | 7/7 | 62.0 | 7/10 |
<!-- AGENTRIG_SHOWCASE:END -->

### Evolved AR3W Routing & Weight Pack (`skills/ar3w_weights.json`)

| Context (`arch:device`) | Backend | Runs | EMA Score | Best Score | Latency (ms) |
|---|---|---|---|---|---|
| `biped:cpu` | `agentrig_kit_reconstruct` | 2 | 100.00 | 100.0 | 252.4 |
| `biped:cpu` | `triposr` | 2 | 91.50 | 91.5 | — |
| `prop_creature:cpu` | `agentrig_kit_reconstruct` | 1 | 100.00 | 100.0 | 290.8 |
| `prop_creature:cpu` | `triposr` | 1 | 91.00 | 91.0 | — |
| `quadruped:cpu` | `agentrig_kit_reconstruct` | 1 | 100.00 | 100.0 | 287.1 |
| `quadruped:cpu` | `triposr` | 1 | 89.50 | 89.5 | — |

Exported `.glb` models live in [`docs/assets/models/`](docs/assets/models/) and refresh automatically whenever `improve-promote` promotes a stronger variant; full routing & `<8B` MCP telemetry is archived in [`docs/agentrig/references/evolved_field_log.md`](docs/agentrig/references/evolved_field_log.md).

---

## Architecture

### 1. Isolated Rust Companion (`kit/agentrig-kit`)

[`kit/`](kit/) is a standalone pure-Rust workspace (~1.5 MB release binary, zero Python or Blender dependencies) giving 1B–1T models deterministic sculpting and instant geometry diagnostics:

| Subcommand | Purpose |
|---|---|
| `agentrig-kit reconstruct` | Pure-Rust CPU single-image -> single-shell grounded PBR `.glb` sculptor guided by `skills/ar3w_weights.json` (asymmetric front-relief + smooth `--back-dome-ratio`, cylindrical back UVs, `--keep-largest` island pruning, `--evolve` hyperparameter promotion). |
| `agentrig-kit route` | Contextual UCB1 + EMA backend selector (`--archetype`, `--device`, `--has-image`, `--available`) reading `skills/ar3w_weights.json`. |
| `agentrig-kit evolve` | Records verified quality, latency, `fg_iou`, signed volume, and promoted reconstruction parameters directly into `skills/ar3w_weights.json`. |
| `agentrig-kit sculpt` | Compiles YAML/JSON blueprints (**11 primitives**: `beveled_box`, `loft`, `lathe`, `extrude_poly`, `capsule`, `sphere`, `cone`, `torus`, `sdf_blend`, `botanical_branch`, `leaf_spray`; `repeat` arrays + `mirror_y`, `crease_deg`, Hoppe/DeRose crease-aware Loop `subdiv_levels`, corner-pinned Taubin `smooth_passes`, Mikktspace tangents, **25 procedural PBR presets**) into `.glb`. |
| `agentrig-kit polish` | Welds duplicate marching-cubes/neural seam vertices, recomputes area-weighted outward smooth normals, applies crease-aware Taubin denoising, and builds Mikktspace tangents (`glb_polish` library entrypoint). |
| `agentrig-kit graft` | Position-verified, permutation-safe UV/tangent/PBR transfer matched by normalized mesh name + centroid/extents and spatial hash. |
| `agentrig-kit critic` | Runs in tens of milliseconds to audit finite attributes, unit normals, degenerate triangles, `disconnected_islands`, `non_manifold_geometry`, skinning weights, `Z=0` grounding, floating `attach_to` gaps, symmetry, and optional `--ref-image` / `--render` visual fidelity (`findings[]` + `score_0_100`). |
| `agentrig-kit schema` | Outputs a compact token-light cheat sheet (`--compact`) for LLM prompts or a full JSON Schema (`--json-schema`). |
| `agentrig-kit graph` | Static multi-language CodeGraph (`index`, `query <symbol> --json`, `stats`) writing `docs/CODEGRAPH.json` + Caveman `docs/AGENT_MAP.md` so AI sessions orient in `<20 ms` without repo-wide grep loops. |
| `agentrig-kit caveman` | Deterministic AI-to-AI prompt/plan compressor (`--mode lite\|full\|ultra`) shrinking prose ~25–50% while preserving fenced code blocks, paths, coordinates, CLI flags, URLs, and negations verbatim. |
| `agentrig-kit metrics` | Pure-Rust 8-bit PNG decoder (`flate2`) computing exact SSIM, PSNR, CIE76 Lab ΔE, foreground silhouette IoU, Sobel edge gradient similarity, upper head-crop similarity, `detail_gate`, and pixel-diff ratios (`verify/image_metrics.py` native fast-path). |

### 2. Multi-Engine Verification & Reference Fidelity Gate

Every recipe in [`recipes/`](recipes/) declares its manifest, structural bounds, and visual checks (including a **canary question** whose expected answer is `no`, catching rubber-stamping vision models as `INCONCLUSIVE`):

- **Zero-LLM Pre-Check & Spec Gate:** `verify/scene_precheck.py` (bounds, grounding, UV coverage, trimesh floating-island & non-manifold edge audit, triangle budgets), official **Khronos `glTF-Validator`**, `verify/glb_validate.py`, and `agentrig-kit critic`
- **Engine Import & Pixel Metrics:** Headless **Blender 4/5** (`verify/run_local_import.py`), **Godot 4** (`verify/godot/`), and **Three.js** (`verify/web/run_web_import.mjs`) plus SSIM / PSNR / CIE Lab ΔE / silhouette IoU regression checks (`verify/image_metrics.py`)
- **8-View Turntable & Multi-Angle Reference Sheet (`ref_vs_render.png`):** 8-angle studio turntable (`verify/web/render_shots.mjs`) graded by canary-verified vision judges (`verify/judge_vision.py`), an 8-panel LANCZOS foreground-zoomed comparison strip (`[REFERENCE | FRONT | 3/4 | SIDE]` + `[REF HEAD | 3D HEAD | UPPER | BACK]` scoring `head_match`, `silhouette_match`, `color_match`, side cohesion, and back completion), deterministic `critic --ref-image` / `metrics --foreground` gating, and optional NVIDIA NIM **Cosmos Reason** / local GPU **HPSv2** rewards (`verify/improve/reward_models.py`)

### 3. Continuous Self-Improvement & Skill Evals

`improve-loop` fans out **one dedicated VM per recipe in parallel**, scores every candidate on a 0–100 rubric (with deterministic reference-fidelity & head-crop caps when `--reference-image` is active so smeared faces/eyes or malformed heads cannot pass >=85), conditionally unlocks frozen `neural_full.glb` packs on reference-fidelity or topology failure (`disconnected_islands`, `non_manifold_geometry`), empowers the small LLM (`Qwen/Qwen3-VL-4B-Instruct`) to propose `mode: "reconstruct" | "refine" | "polish"` geometry/UV/PBR/FX repairs (`grid_res`, `taubin_passes`, `back_dome_ratio`, `keep_largest_component`, `uv_front_sharpness`), locks perfected parts (`>=99/100`), and merges promotions via PR. Skill edits are gated against [`docs/agentrig/evals/evals.json`](docs/agentrig/evals/evals.json) via `verify/improve/skill_eval.py`.

### 4. Local GPU/CPU 3D, Blender PBR/LOD/Auto-Rig & MCP Bridge

- **Open-Weight Neural & Hybrid Routing (`verify/improve/local_gen3d.py`, `hybrid_front.py`, `scripts/runners/triposr_fast.py`):** Auto-detects CUDA, Apple Silicon MPS, CPU cores, Blender, and installed 3D generators (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, CPU/CUDA-tuned `TripoSR` + `MeshAnything` retopology, followed by pure-Rust `agentrig-kit polish` and Sobel `normalTexture` baking).
- **Cloud-Reasoner -> Local-Worker Split (`verify/improve/cloud_local_handoff.py`, `providers.py`):** Implements [NeuralSplice](https://github.com/joshuaswarren/neuralsplice)-style stateless planner/worker handoff (`--split-cloud-local` / `AGENTRIG_SPLIT_CLOUD_LOCAL=1`) so cloud models focus on architectural reasoning and concise step plans while local LLMs (`llama-server` `:8080/v1`, Ollama `:11434/v1`, or NeuralSplice `:18092/v1` via `AGENTRIG_NEURALSPLICE_URL`) execute strict zero-CoT instructions.
- **Wired Export Auto-Rig Pipeline, PBR Bake & LOD0–LOD2 (`verify/run_pipeline.py --auto-rig` + `verify/blender_asset_pipeline.py`):** Automatically rigs exported `.glb`s (`humanoid` Mixamo 20-bone rigs for characters like goblin/wizard, `quadruped` 15-bone rigs for creatures like unicorn, `winged_biped`, and `mechanical_prop` rigs for busts like medussa_head) via headless Blender `ARMATURE_AUTO` (`+X` forward-aligned skeletal fit + weighted `JOINTS_0`/`WEIGHTS_0` + multi-bone clips) with a dependency-free glTF 2.0 segment-LBS fallback when Blender is absent, alongside Smart-UV unwrap, Cycles PBR baking, and LOD0–LOD2 decimation.
- **OS-Sandboxed Blender MCP Bridge (`verify/blender_mcp_bridge.py`):** MCP JSON-RPC 2.0 stdio server exposing `detect_local_compute`, `get_scene_info`, `process_asset_pbr_lod`, `auto_rig_mesh`, and `execute_blender_code`, which runs in an OS sandbox (`verify/sandbox_exec.py`: no network, no API keys, confined writes) and is refused when none is available unless `AGENTRIG_ALLOW_UNSANDBOXED_CODE=1`. Path arguments must sit inside `AGENTRIG_MCP_ROOT` (default: the start directory).

> **GPU vs. CPU Output Expectations:** Learned skill constraints (`Z=0` grounding, proportions, rig structure, PBR contrast, UV coverage, triangle budgets) apply identically on GPU and CPU. A **GPU** can run heavier open-weight neural generators (`Hunyuan3D 2.1`, `TRELLIS.2`) directly, while **CPU** runners use `scripts/runners/triposr_fast.py` (`mc-resolution 256`, adaptive chunk size, intra-op thread pinning) + pure-Rust `agentrig-kit polish` + Sobel `normalTexture` micro-relief baking for crisp single-image sculptures, or pure-Rust `agentrig-kit` + headless Blender `direct_mesh` sculpting.

### 5. AgentOS (`os/`) — Experimental Bare-Metal Rust AI Unikernel

[`os/`](os/) is an isolated pure-Rust `no_std` x86_64 unikernel (`~104 KB` ELF64 binary, zero Linux kernel or libc) booted under QEMU/KVM in CI: PVH 32→64-bit Long Mode boot, >98% contiguous 64B-aligned Tensor Arena (`2011 MiB` on a `2G` VM), CRC32-verified VirtIO-Blk streaming, and an AVX2+FMA `Q4_0`/`Q8_0`/`F32` GGUF inference engine (`agentos-ai`).

---


### 6. Next-Gen PBR Maps & Three.js Rendering FX (`fx_pipeline.mjs`)

Every new asset manifest (`render_fx`) and the `castle` benchmark showcase consume a modular SwiftShader-safe WebGL/PBR rendering suite across `verify/web/fx_pipeline.mjs`, `verify/web/castle_shots_page.mjs`, `verify/web/shots_page.mjs`, and `verify/web/video_stage_page.mjs`:
- **PBR Texture Maps (`kit/agentrig-kit/src/pbr.rs`, `glb.rs`, `hybrid_front.py`)**: Baked **Albedo maps** (`baseColorTexture`), **Roughness + Metallic maps** (`metallicRoughnessTexture`), **Ambient Occlusion / cavity maps** (`occlusionTexture`), and Sobel **Normal maps** (`25` canonical presets including `translucent_leaf`, `cloth_banner`, `moat_water`, and `translucent_crystal`).
- **Real-Time Lighting & Shadows**: 3-tier **Cascaded Shadow Maps**, dedicated Fresnel **Rim Light**, **Contact Shadows**, **Volumetric Fog** (`FogExp2`) with additive **God-Ray light shafts**, and **Aerial Perspective**.
- **Foliage, Particles & Surface FX**: **GPU Instancing** (`THREE.InstancedMesh`) for ground foliage & **Particle Petals**, backlit **Translucent Leaves** (subsurface scattering + leaf sway), real-time vertex **Cloth Simulation** (`sheen` + traveling wind wave on banners/capes/flags), depth-aware **Screen-Space Reflection (SSR)** on water/metals, shutter-velocity **Motion Blur**, and soft **HDR Bloom**.

## Benchmarks & Subsystem Comparison

Crease-aware subdivision, volume-preserving Taubin smoothing (`λ=0.2863, μ=-0.3008`), and the comparison table below draw inspiration from [Sculta](https://github.com/wrong-nebula/sculta). Figures reflect measured AgentRig binaries, recipes, and CI pipelines.

| Metric / Capability | Stock Headless Blender (`bpy`) | **AgentRig** | Advantage |
|---|---|---|---|
| **Core Authoring & Structural Gate** | ~953 MB headless install | **`~1.5 MB`** pure-Rust `agentrig-kit` (`direct_mesh` `.glb`, `.godot.glb`, `.unity.glb`, `.ue.glb`, `.godot.tscn`, `.ue.usda` — zero GPU or Blender required to sculpt/critique) | **~650× smaller authoring core** (parity oracles still use Blender) |
| **Deterministic Geometry & Rig Critic** | Custom `bpy` script + cold boot (not benchmarked here) | **`~30 ms`** on the 23 MB oak tree, median of 30 runs on an Apple M1 ([`bench/results/kit_perf.json`](bench/results/kit_perf.json); `agentrig-kit critic`: normals, skin weights, `Z=0`, sockets, symmetry) | **No Blender start-up needed** |
| **Sculpting Kernel & Smoothing** | Manual modifier stack (`Subsurf` + `Smooth` + `WeightedNormal`) | **11 primitives incl. `sdf_blend`, `botanical_branch`, `leaf_spray`**, `repeat` arrays, **Hoppe/DeRose crease-aware Loop subdiv & corner-pinned Taubin smoothing** (`λ=0.2863, μ=-0.3008`) + **25 baked PBR presets** | **Crisp creases; bounding-box drift tested within 5%** |
| **LLM Authoring & Spatial Decomposition** | Monolithic prompts over unbounded `bpy` | **`~600 tokens`** (`agentrig-kit schema --compact`) + **Stage-1 micro-zone assembly** (`assembly_line.py`) + default **`8k` smooth detail** (`lowpoly` opt-in) | **Fits small context windows** (accuracy by model size not benchmarked) |
| **Local GPU/CPU 3D & Auto-Rig** | Manual scripting or paid cloud APIs | **100% local GPU/CPU** (`local_gen3d.py` + `triposr_fast.py` `mc=256` + `agentrig-kit polish` + Sobel normal bake + `blender_asset_pipeline.py`) | **Zero hosted 3D APIs** |
| **Downstream Parity Oracles** | Single-engine manual export | **Automated headless Blender + Godot 4 + Three.js + Khronos `glTF-Validator`** + 8-view turntable + `ref_vs_render.png` | **Multi-engine parity tested in CI** |
| **Iterative Self-Improvement & Skill Evals** | One-shot manual edits | **Part-by-part `0–100` hill-climbing** (locks `>=99/100`), **Open Agent Skills `evals/evals.json`**, A/B retraction, Pareto frontier | **Skill edits are A/B-gated before they are written** |

### Subsystem & Bare-Metal (`os/`) Measurements

| Subsystem | Measured Result | Details |
|---|---|---|
| **`agentrig-kit` Release Binary (`kit/`)** | **`~1.5 MB`** (1,456,704 bytes, macOS arm64; Linux build not recorded) | Pure Rust (`edition 2021`), zero GPU/Python deps; 11 primitives + Loop subdiv + Taubin smooth + 25 PBR presets |
| **`agentrig-kit critic` Pre-Flight** | **`~30 ms`** on the 23 MB oak tree `.glb` | Deterministic checks for finite attributes, unit normals, degenerate tris, skinning, `Z=0` contact, sockets, and symmetry |
| **Shipped Baseline (`oak_tree/v1`)** | **12/12 vision judge** on the earlier question set (re-judge pending) | Direct-mesh `botanical_branch` + `leaf_spray` oak tree (`recipes/oak_tree/v1/`, `docs/assets/oak_tree_v1.png`) |
| **Parallel Per-Recipe CI Matrix** | **1 VM / recipe** | 4 vCPU / 16 GB RAM per recipe, Docker image + `llama-server` (`Qwen/Qwen3-VL-4B-Instruct-GGUF`) + Playwright + Godot 4, `<40 req/min` cloud pacing |
| **`AgentOS` (`os/` Unikernel)** | **`~104 KB`** ELF64 (**`~10 ms`** KVM boot) | Bare-metal `no_std` x86_64 kernel vs ~100+ MB / ~5–20 s Linux CI VM; **`>98%`** contiguous tensor arena (`2,011 MiB` on `2G` VM) |

---

## Extra Commands

```bash
# Run multi-round local self-improvement on oak_tree/v1
bash verify/improve/setup_llamacpp.sh .llamacpp
bash verify/improve/start_llamacpp.sh .llamacpp
python3 verify/improve/run_improve.py \
  --recipe oak_tree/v1 --providers verify/improve/providers.yml \
  --rounds 2 --max-variants 8 --workdir improve-run --publish improve-out

# Headless Blender Smart-UV, Cycles PBR bake, LOD0-LOD2 & auto-rig
python3 verify/blender_asset_pipeline.py \
  --in out/raw.glb --out out/hero_game_ready.glb \
  --tri-budget 12000 --bake-pbr --lods --auto-rig humanoid
python3 verify/blender_mcp_bridge.py

# Open Agent Skills evals & /hillclimb
python3 verify/improve/skill_eval.py --self-test
python3 verify/improve/skill_eval.py eval --skill docs/agentrig/SKILL.md --evals docs/agentrig/evals/evals.json

# Build & boot AgentOS unikernel locally (QEMU/KVM)
rustup target add x86_64-unknown-none
cargo test --manifest-path os/Cargo.toml -p agentos-ai
cargo build --manifest-path os/Cargo.toml -p agentos-kernel --target x86_64-unknown-none --release
python3 os/scripts/pack_and_run.py \
  --kernel os/target/x86_64-unknown-none/release/agentos-kernel \
  --mode selftest --ram 2G --cpus 4
```

---

## Repository Map

| Path | Role |
|---|---|
| `kit/agentrig-kit/` | Pure-Rust sculptor, PBR grafter, critic, and schema generator |
| `os/` | Pure-Rust `no_std` bare-metal **AgentOS** x86_64 unikernel, GGUF engine, QEMU/KVM runner & disk debloater |
| `recipes/` | Active verified asset recipes (`goblin/v1`, `oak_tree/v1`, `unicorn/v1`, `wizard/v1` + `registry.yml`) |
| `verify/` | Pipeline orchestrator (`run_pipeline.py`), `glb_validate.py`, `scene_precheck.py`, `image_metrics.py`, `blender_asset_pipeline.py`, `blender_mcp_bridge.py`, `judge_vision.py`, and test suites |
| `verify/improve/` | Neural/hybrid routing (`local_gen3d.py`, `hybrid_front.py`), Cloud->Local handoff (`cloud_local_handoff.py`), micro-zone assembly (`assembly_line.py`), surgical repair (`surgical_repair.py`), coordinate audit (`coordinate_audit.py`), rewards (`reward_models.py`), skill evals (`skill_eval.py`), and scaffolder (`blueprint_scaffold.py`, `run_improve.py`) |
| `scripts/` & `scripts/runners/` | Multi-recipe pipeline evolution (`run_all_pipelines_and_evolve.py`) + local 3D runners (`triposr_fast.py`, `spar3d_sf3d_fast.py`, `hunyuan3d21_runner.py`, `trellis2_runner.py`) |
| `skills/` | Evolved skill memory (`state.yml`), AR3W weights + UCB routing policy (`ar3w_weights.json`), and auto-notebook (`README.md`) |
| `docs/agentrig/` | Core authoring skill (`SKILL.md`, mirrored to `.claude/skills/agentrig/SKILL.md`), progressive references, and `evals/evals.json` |
| `docs/agentrig-video/` & `verify/video/` | Composable `agentrig-video` sub-skill for 2D/3D video production |
| `docs/assets/` | CI-rendered showcase PNGs and exported `.glb` models |
| `.github/workflows/agentrig.yml` | Build, multi-engine verification, parallel `improve-loop`, PR-based `improve-promote`, and `skill-loop` |
| `CLAUDE.md` | Engineering handoff and architectural invariants |

## License

Dual-licensed under **MIT** or **Apache-2.0**.
