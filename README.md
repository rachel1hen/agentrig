# AgentRig

**Autonomous 3D asset sculpting, multi-engine verification, and continuous visual self-improvement for AI models (1B–1T).**

> Built around the standalone pure-Rust [`agentrig-kit`](kit/agentrig-kit/) sculptor/critic (`direct_mesh` pipeline) and 100% local open-weight GPU/CPU tooling. Crease-aware subdivision, volume-preserving Taubin smoothing (`λ=0.2863, μ=-0.3008`), and the comparison layout below take inspiration from [Sculta](https://github.com/wrong-nebula/sculta).

| Metric / Capability | Stock Headless Blender (`bpy`) | **AgentRig** | Improvement / Advantage |
|---|---|---|---|
| **Core Authoring & Structural Gate** | ~953 MB headless install | **`~1.2 MB`** pure-Rust `agentrig-kit` (`direct_mesh` `.glb`, `.godot.glb`, `.unity.glb`, `.ue.glb`, `.godot.tscn`, `.ue.usda` — zero GPU, zero Blender required to sculpt/critique) | **~790× smaller authoring core** |
| **Deterministic Geometry & Rig Critic** | Custom `bpy` script + cold boot (~1.3–17 s) | **`<10 ms`** (`agentrig-kit critic`: normals, skin weights, `Z=0`, sockets, symmetry) | **>100× faster pre-flight** |
| **Sculpting Kernel & Smoothing** | Manual modifier stack (`Subsurf` + `Smooth` + `WeightedNormal`) | **9 primitives incl. `sdf_blend` (smooth union + CSG subtract)**, parametric `repeat` arrays, **Hoppe/DeRose crease-aware Loop subdiv & corner-pinned Taubin smoothing** (`λ=0.2863, μ=-0.3008`) + baked PBR | **Zero-table SDF + crisp creases, `<0.1%` drift** |
| **LLM Authoring Schema & Spatial Decomposition** | Monolithic prompts over unbounded `bpy` | **`~600 tokens`** (`agentrig-kit schema --compact`) + **Stage-1 landmark micro-zone assembly** (`assembly_line.py`) across all asset archetypes + default **`8k` smooth detail** (`lowpoly` opt-in) | **Safe & accurate for 1B–1T models** |
| **Downstream Parity Oracles *(Optional CI Layer)*** | Single-engine manual export | **Automated headless Blender + Godot 4.4 + Three.js + Khronos `glTF-Validator`** + 8-view turntable | **Real-engine import parity tested in CI** |
| **Iterative Self-Improvement** | One-shot generation; manual edits | **Part-by-part `0–100` hill-climbing**, boundary-aware locks `>=98/100` + periodic global proportion reconciliation (`parts_state.json`), `>=70` / `>=75%` promotion floor | **Prevents local-optimum lock-in & low-margin promotions** |
| **Cloud & Local VLM Execution** | External API only | **1-VM-per-recipe parallel CI**, `<40 req/min` pacing, + pre-baked **`Qwen3-VL-4B/8B` GGUF** fallback | **Zero-key local CPU & 429-safe cloud** |
| **Local GPU/CPU 3D, PBR/LOD & Auto-Rig** | Manual scripting or paid cloud 3D APIs | **100% local GPU/CPU** (`local_gen3d.py`: TRELLIS.2/Hunyuan3D/Step1X/TripoSR + `blender_asset_pipeline.py` UV/PBR/LOD0–LOD2/Mixamo & quadruped auto-rig + MCP bridge) | **Zero hosted 3D APIs; GPU + CPU native** |
| **Spec, Pixel & Reward Verification** | Visual eyeballing only | **Programmatic pre-check + Khronos `glTF-Validator` + SSIM/PSNR/ΔE/IoU** + Cosmos Reason & local GPU HPSv2 rewards | **Deterministic gates + anti-inflation scoring** |
| **Skill Self-Evolution & Evals** | Unverified prompt edits | **Open Agent Skills `evals/evals.json`**, A/B regression detection + automatic retraction, Pareto frontier, & `/hillclimb` CLI | **Zero silent skill regressions** |

---

## What AgentRig Does

AgentRig turns procedural 3D character and prop authoring into a closed, automated engineering loop:

1. **Author, Generate & Bake Locally (GPU or CPU)** — Auto-detects local CUDA/MPS/CPU compute (`verify/improve/local_gen3d.py`) to run locally installed open-weight 3D generators (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, `TripoSR` + `MeshAnything` retopology) on GPU or fall back cleanly to **[`kit/agentrig-kit`](kit/agentrig-kit/)** + headless Blender via `pipeline_mode: direct_mesh` on CPU, with headless Blender PBR baking, LOD0–LOD2 triangle budgets, Mixamo/quadruped/winged auto-rigging (`verify/blender_asset_pipeline.py`), and a sandboxed local MCP bridge (`verify/blender_mcp_bridge.py`).
2. **Decompose Into Spatial Micro-Zones, Converge & Verify** — Stage 1 (`design_spec.yml`) locks overall `bounds_m` and `skeleton_landmarks`; **`verify/improve/assembly_line.py`** splits **any asset archetype** (characters, quadrupeds, botanical trees, cars/trucks/craft, architecture, and props) into bounded micro-zones with Z-band/keyword landmarks and default **`8k`** smooth geometry (`lowpoly` opt-in), welding verified stations onto sockets alongside **`verify/improve/surgical_repair.py`**. Every export then passes deterministic pre-checks (`verify/scene_precheck.py`), official **Khronos `glTF-Validator`**, `verify/glb_validate.py`, `<10 ms` `agentrig-kit critic`, headless **Blender 4/5**, **Godot 4**, and **Three.js** import + SSIM/PSNR/ΔE/IoU pixel regression checks (`verify/image_metrics.py`), plus multi-signal vision & reward judging.
3. **Hill-Climb Continuously (Part-by-Part) With Anti-Inflation Scoring** — `improve-loop` fans out **one dedicated VM per recipe in parallel**, dynamically discovers every part, scores UV coverage + triangle-budget compliance (preventing raw part-count bloat), **automatically locks perfected parts (>= 98/100)** with mechanical AST/YAML revert protection **plus boundary-aware global proportion reconciliation** (unlocking socket-adjacent hubs when contact/scale defects fire), enforces a **`>=70.0` quality / `>=75%` vision** promotion floor, and opens PRs with verified promotions (`recipes/` + live showcase below).
4. **Evaluate & Auto-Evolve the Open Agent Skill** — Pairs [`docs/agentrig/SKILL.md`](docs/agentrig/SKILL.md) (mirrored to [`.claude/skills/agentrig/SKILL.md`](.claude/skills/agentrig/SKILL.md)) with an Open Agent Skills benchmark ([`docs/agentrig/evals/evals.json`](docs/agentrig/evals/evals.json)) and `verify/improve/skill_eval.py` for isolated eval runs, baseline-vs-candidate A/B regression detection with automatic retraction, Pareto frontier tracking, and a `/hillclimb` CLI.

---

## CI-Generated Showcase

Every image and animated `.glb` below was generated, verified, and rendered in headless Chromium ([`verify/web/render_shots.mjs`](verify/web/render_shots.mjs)) by CI — never exported by hand.

<p align="center">
  <img src="docs/assets/oak_tree_v1.png" alt="oak_tree/v1 Mature Oak Tree — botanical bark trunk, boughs & layered leaf_spray foliage" width="48%" />
</p>

<p align="center">
  <img src="docs/assets/oak_tree_v1_turnaround.png" alt="oak_tree/v1 eight-view studio turnaround" width="90%" />
</p>

<!-- AGENTRIG_SHOWCASE:START -->
| Pack | Active Best | Origin | Vision Judge | Quality Score | Aesthetic |
|---|---|---|---|---|---|
| `oak_tree/v1` | `base` | shipped (`base`) | 12/12 | 63.0 | 6/10 |
<!-- AGENTRIG_SHOWCASE:END -->

Committed skinned `.glb` exports (5 clips + embedded PBR materials) live in [`docs/assets/models/`](docs/assets/models/) and are updated automatically whenever `improve-promote` promotes a stronger variant.

---

## Architecture

### 1. Isolated Rust Companion (`kit/agentrig-kit`)

[`kit/`](kit/) is a standalone Rust workspace (~1.2 MB release binary, zero changes to upstream crates) that gives both small (1B–8B) and frontier (70B–1T) models deterministic mesh sculpting and geometry feedback:

| Subcommand | Purpose |
|---|---|
| `agentrig-kit sculpt` | Compiles YAML/JSON blueprints (9 primitives: `beveled_box`, `loft`, `lathe`, `extrude_poly`, `capsule`, `sphere`, `cone`, `torus`, **`sdf_blend` smooth-union & CSG subtraction**, **`repeat` parametric arrays** + `mirror_y`, `crease_deg`, **Hoppe/DeRose crease-aware Loop `subdiv_levels`**, **corner-pinned Taubin `smooth_passes`**, seam-welded normals, Mikktspace tangents, 14 procedural PBR presets) into `.glb`. |
| `agentrig-kit graft` | **Position-verified & permutation-safe** UV/tangent/PBR transfer: matches meshes by normalized name + centroid/extents, recovers UVs across reordered vertex buffers or seam splits via spatial hash, and rejects geometric mismatches rather than corrupting UVs. |
| `agentrig-kit critic` | Runs in `<10 ms` to audit finite attributes, unit normals, degenerate triangles, skinning weights, ground contact, floating `attach_to` gaps, and rig symmetry; emits structured `findings[]` and `score_0_100`. |
| `agentrig-kit schema` | Outputs a compact ~600-token cheat sheet (`--compact`) for LLM prompts or a full JSON Schema (`--json-schema`). |

### 2. Multi-Engine Verification Gate

Every versioned recipe in [`recipes/`](recipes/) (dynamically discovered by CI — keeping a rolling 3-version buffer starting from `oak_tree/v1`) declares its own manifest, checks, and visual judge questions (including a **canary question** whose expected answer is `no`, catching rubber-stamping vision models as `INCONCLUSIVE`):

- **Zero-LLM Pre-Check & Spec Gate:** `verify/scene_precheck.py` (bounds, grounding, UV coverage, triangle budgets, before/after scene diffs), official **Khronos `glTF-Validator`**, `verify/glb_validate.py`, and `<10 ms` `agentrig-kit critic`
- **Engine Import & Pixel Regression Oracles:** Headless **Blender 4/5** (`verify/run_local_import.py`), **Godot 4** (`verify/godot/`), and **Three.js** (`verify/web/run_web_import.mjs`) plus deterministic SSIM / PSNR / CIE Lab ΔE / silhouette IoU regression checks (`verify/image_metrics.py`)
- **Multi-Signal Studio Render + Reward Critique:** 8-angle studio turntable (`verify/web/render_shots.mjs`) graded by a canary-verified vision judge (`verify/judge_vision.py`) alongside NVIDIA NIM **Cosmos Reason** binary visual-physics rubrics and optional local GPU **HPSv2** rewards (`verify/improve/reward_models.py`)

### 3. Continuous Hill-Climbing Self-Improvement (`improve-loop`)

To keep improving past `7/7` binary checks toward `98–99/100` craftsmanship, AgentRig scores every candidate on a continuous 0–100 rubric:

- **45 pts** — Canary-verified vision judge questions
- **10 pts** — Structural + multi-engine gate pass
- **10 pts** — Deterministic `agentrig-kit critic` geometry/rigging score & anti-inflation UV coverage + triangle-budget efficiency (penalizing raw part-count bloat instead of rewarding unbounded mesh spam)
- **30 pts** — Continuous multi-view VLM `craftsmanship_score` blended with optional Cosmos Reason / local GPU HPSv2 reward signals
- **5 pts** — Position-debiased pairwise A/B visual comparison (always includes the top LLM rewrite)
- **Penalties** — Automatic deductions for floating/detached sockets, programmatic pre-check or Khronos `glTF-Validator` failures, blueprint audit findings, and major visual defects
- **Surgical Stage-2 Scaffold Convergence (`verify/improve/surgical_repair.py`)** — When scaffolding new assets, failed Stage-2 skeleton audits apply targeted surgical parameter/station repairs so geometry converges reliably instead of discarding work and regenerating from scratch

Any candidate that maintains `score >= base`, adds no major defects, is not beaten in A/B, and improves the continuous quality score by `>= +0.5` is promoted immediately — so each run climbs step-by-step instead of plateauing.

### 4. Parallel Per-Recipe CI & Local Hugging Face GGUF Runners

[`.github/workflows/agentrig.yml`](.github/workflows/agentrig.yml) fans out every discovered recipe onto its own dedicated GitHub Actions VM (4 vCPUs, 16 GB RAM per recipe) and merges results in a single `improve-promote` job.

Three `provider_mode` options are supported via `workflow_dispatch`:

| Mode | Judge & Rewrite Backend | Best For |
|---|---|---|
| `hybrid` *(default)* | NVIDIA NIM cloud models (strictly health-probed, non-chat endpoints filtered) + local cached **`Qwen3-VL` GGUF** fallback on `127.0.0.1:8080` | Fast scheduled & manual runs with zero cloud-outage failures |
| `local_gguf` | 100% local `llama.cpp` server per VM running **`google/gemma-4-E4B-it-qat-q4_0-gguf`** | Zero API keys, zero cloud rate limits, deterministic local CPU execution |
| `cloud` | NVIDIA NIM only (no local `llama.cpp` build/weights) | Lightweight cloud-only runs |

### 5. AgentOS (`os/`) — Experimental Bare-Metal Rust AI Unikernel

[`os/`](os/) is an isolated from-scratch pure-Rust `no_std` x86_64 unikernel (`~104 KB` ELF64 binary, `~224 KiB` resident footprint, zero Linux kernel or libc) built specifically for AI compute and booted under hardware-accelerated QEMU/KVM directly inside free GitHub-hosted runners:

- **Direct Hardware Bring-Up:** PVH 32→64-bit Long Mode boot in ~10 ms, 16 GiB 2 MiB huge-page identity map, IDT exception diagnostics, PIT-calibrated RDTSC timer, and hardware `CR0`/`CR4`/`XCR0` **AVX2+FMA / SSE2** activation.
- **Zero-Syscall Tensor Arena & VirtIO-Blk DMA:** Claims >98% of VM RAM as a single contiguous 64-byte-aligned Tensor Arena (`2011 MiB` on a `2G` VM) and streams raw CRC32-verified `AGENTOS1` GGUF volumes directly via a bare-metal PCI VirtIO-Blk driver.
- **In-Kernel Pure-Rust GGUF v3 Engine (`agentos-ai`):** Zero-copy GGUF parser + `Q4_0`/`Q8_0`/`F32` AVX2+FMA matmul + Llama/Qwen transformer forward pass (`RMSNorm`, `RoPE`, GQA attention, SwiGLU) with structured JSON-lines telemetry over `COM1`.
- **Host Runner Reclamation (`os/scripts/debloat_runner.sh`):** Reclaims ~30–35 GB of unused preinstalled SDKs on free `ubuntu-latest` runners for larger local GGUF models.

### 6. Local-First GPU/CPU 3D Pipeline, Blender PBR/LOD/Auto-Rig & MCP Bridge

AgentRig keeps 3D asset generation, baking, decimation, and rigging **100% local on your GPU or CPU** (no paid hosted 3D API keys):

- **Local Compute Probe & Open-Weight 3D Generators (`verify/improve/local_gen3d.py`, `verify/improve/hybrid_front.py`):** Auto-detects CUDA, Apple Silicon MPS, CPU cores, Blender, Khronos `glTF-Validator`, and locally installed open-weight 3D models (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, `TripoSR`) plus local `MeshAnything` retopology; falls back cleanly to local `agentrig-kit` + headless Blender (`direct_mesh`) on CPU. When a neural backend generates a full organic sculpture (`assets/neural_full.glb`), `prepare_neural_full_glb()` centers `X/Z`, grounds `Y=0`, computes smooth normals + tangents, and bakes vertex colors via 24-pass UV dilation into a `512px` PBR PNG—then preserves it verbatim (`preserve_source_mesh: true`) through `agentrig-kit critic` and Stage-5 verification without overwriting it with primitive YAML.
- **Strict Reference-Image Fidelity (`ref_vs_render.png`):** Explicit `--reference-image` URLs fail loudly if unfetchable (zero silent fallback). Stage 5 composites transparent RGBA references onto dark slate alongside front and 3/4 renders (`[REFERENCE | FRONT | 3/4]`) and rejects mismatched silhouettes or colors (`fail_reference_mismatch`).
- **Headless Blender PBR Bake, LOD0–LOD2 & Local Auto-Rigging (`verify/blender_asset_pipeline.py`):** Runs with `agentrig-kit` and `direct_mesh` exports to Smart-UV unwrap meshes, bake Cycles PBR maps (GPU/CPU), decimate LOD0/LOD1/LOD2 within target triangle budgets, and auto-rig arbitrary unrigged meshes to Mixamo-compatible humanoid, quadruped, winged-biped, or mechanical armatures (via local UniRig or medial-axis skeleton fitting with skin-weight binding and BVH / idle animation support).
- **Sandboxed Local MCP Server (`verify/blender_mcp_bridge.py`):** Standards-aligned MCP JSON-RPC 2.0 stdio server exposing `detect_local_compute`, `get_scene_info`, `process_asset_pbr_lod`, `auto_rig_mesh`, and AST-sandboxed `execute_blender_code`.

> **GPU vs. CPU Output Expectations:** All learned skill rules (proportions, `Z=0` grounding, joint/rig structure, PBR contrast, UV coverage, and triangle budgets) transfer 100% between GPU and CPU. However, **GPU** runs open-weight neural 3D generators (e.g., Hunyuan3D 2.1, TRELLIS.2, InstantMesh) for high-detail sculpted meshes, whereas **CPU-only** machines fall back to clean sculpted/procedural `agentrig-kit` + Blender `direct_mesh` geometry. The only way a CPU-only user gets near-GPU sculpted detail is by **remixing/re-rigging a local library of high-detail base meshes pre-generated on a GPU**, or accepting much slower CPU-offloaded inference.

### 7. Open Agent Skills Evals, Pareto Frontier & `/hillclimb` CLI

[`docs/agentrig/evals/evals.json`](docs/agentrig/evals/evals.json) (mirrored to `.claude/skills/agentrig/evals/evals.json`) and [`verify/improve/skill_eval.py`](verify/improve/skill_eval.py) upgrade skill evolution from append-only lessons to a measured benchmark loop:

- **Isolated Case Evaluation:** Executes every skill eval case in an isolated workspace tracking pass rate, mean score (0–100), defect count, latency, and token estimate.
- **A/B Regression Guard & Auto-Retraction:** Compares baseline vs. candidate `SKILL.md` edits and automatically retracts regressive changes while maintaining a non-dominated GEPA-style Pareto frontier in `skills/state.yml`.
- **Clean CI Job Boundaries:** `agentrig-kit` runs only Rust tests/builds/uploads, while `verifier-tests` runs `test_glb_validate.py`, `check_log.py --self-test`, `skill_eval.py --self-test`, `local_gen3d.py --probe`, `test_improve.py`, and `test_surgical_repair.py`.

---

## Benchmarks & Subsystem Comparison

All figures below are measured directly from AgentRig's Rust binaries, Python `meshkit` runs, and GitHub Actions CI pipelines (no synthetic or extrapolated scores).

### 1. Sculpting, Verification & CI Pipeline

| Subsystem | Measured Result | Details |
|---|---|---|
| **`agentrig-kit` Release Binary (`kit/`)** | **`~1.2 MB`** native ELF64 | Pure Rust (`edition 2021`), zero GPU/Python deps; 8 primitives + Loop subdiv + Taubin smooth + 14 PBR presets |
| **`agentrig-kit critic` Pre-Flight Audit** | **`<10 ms`** per `.glb` | Deterministic check of finite attributes, unit normals, degenerate tris, skin weight sum, `Z=0` contact, floating `attach_to` gaps, and rig symmetry |
| **`verify/meshkit` Sculpt (`biped/v4`, 48 parts)** | **`~1.8 s`** CPU (`2.1 MB` `.glb`) | Pure Python + NumPy with crease-aware Loop subdivision (`4×` tris/level), Taubin smoothing (`<0.05%` bbox drift), seam-welded normals, and 27 embedded PNG PBR maps |
| **Multi-Engine Verification Gate** | **3 engines + 8 views** | Automated headless **Blender 4.5**, **Godot 4.4**, **Three.js**, and 8-angle studio turntable graded by a canary-guarded VLM judge |
| **Part-by-Part Hill-Climbing (`improve-loop`)** | **`0–100` per-part + auto-lock `>=98`** | Dynamic part discovery across `blueprint.yml` and `mesh.py`, single-call missing-detail diagnosis, mechanical AST/YAML revert guard on locked parts |
| **Parallel Per-Recipe CI Matrix** | **1 dedicated VM / recipe** | 4 vCPU / 16 GB RAM per recipe, pre-baked Docker image (`llama-server` AVX2+FMA + Playwright Chromium + Godot 4.4), strict `<40 req/min` global NVIDIA NIM pacing |

### 2. Bare-Metal AI Compute (`os/` AgentOS vs Standard Linux VM)

| Metric | Standard Linux CI VM | **AgentOS (`os/` Unikernel)** | Advantage |
|---|---|---|---|
| **Kernel Footprint** | ~100+ MB kernel + userspace | **`~104 KB`** ELF64 (**`~224 KiB`** RAM) | **~1,000× smaller** |
| **QEMU / KVM Cold Boot** | ~5–20 s OS init | **`~10 ms`** PVH 32→64-bit Long Mode | **>500× faster boot** |
| **Usable Tensor Arena RAM** | ~75–85% after OS + buffers | **`>98%`** (`2,011 MiB` contiguous on `2G` VM) | **Zero-syscall 64B-aligned arena** |
| **In-Kernel Inference Engine** | External userspace runtime | **Pure-Rust `no_std` GGUF v3** (`Q4_0`/`Q8_0`/`F32`, AVX2+FMA) + PCI VirtIO-Blk DMA | **Zero libc / zero OS jitter** |

---

## Quick Start

### Build `agentrig-kit`

```bash
cargo test --manifest-path kit/Cargo.toml --release
cargo build --manifest-path kit/Cargo.toml --release
kit/target/release/agentrig-kit schema --compact
```

### Run the Verification Pipeline on a Recipe

```bash
python3 verify/run_pipeline.py   --manifest recipes/oak_tree/v1/manifest.yml   --outdir out/oak_tree_v1   --report out/oak_tree_v1.verdict.json
```

### Run the Self-Improvement Loop Locally

```bash
# Optional: spin up local Qwen3-VL-4B GGUF via llama.cpp
bash verify/improve/setup_llamacpp.sh .llamacpp
bash verify/improve/start_llamacpp.sh .llamacpp

# Run multi-round hill-climbing on one recipe (or --recipe auto for all)
python3 verify/improve/run_improve.py   --recipe oak_tree/v1   --providers verify/improve/providers.yml   --rounds 2 --max-variants 8   --workdir improve-run --publish improve-out
```

### Build & Boot AgentOS Locally (QEMU / KVM)

```bash
rustup target add x86_64-unknown-none
cargo test --manifest-path os/Cargo.toml -p agentos-ai
cargo build --manifest-path os/Cargo.toml -p agentos-kernel --target x86_64-unknown-none --release
python3 os/scripts/pack_and_run.py \
  --kernel os/target/x86_64-unknown-none/release/agentos-kernel \
  --mode selftest --ram 2G --cpus 4
```

### Probe Local GPU/CPU 3D Capabilities & Run Blender PBR / LOD / Auto-Rig

```bash
# Inspect local CUDA/MPS/CPU compute, Blender, Khronos validator & local open-weight 3D models
python3 verify/improve/local_gen3d.py --probe

# Headless Blender Smart-UV, Cycles PBR bake, LOD0-LOD2 decimation & local humanoid auto-rig
python3 verify/blender_asset_pipeline.py \
  --in out/raw.glb --out out/hero_game_ready.glb \
  --tri-budget 12000 --bake-pbr --lods --auto-rig humanoid

# Start the sandboxed local Blender MCP JSON-RPC 2.0 bridge (stdio)
python3 verify/blender_mcp_bridge.py
```

### Run Open Agent Skills Evals & `/hillclimb`

```bash
python3 verify/improve/skill_eval.py --self-test
python3 verify/improve/skill_eval.py eval --skill docs/agentrig/SKILL.md --evals docs/agentrig/evals/evals.json
python3 verify/improve/skill_eval.py hillclimb --skill docs/agentrig/SKILL.md --evals docs/agentrig/evals/evals.json --dry-run
```

### Trigger Manually on GitHub Actions

Open **Actions → AgentRig → Run workflow** and choose:
- `recipe`: `auto` (fans out all discovered recipes in parallel), an existing recipe like `oak_tree/v1`, or any brand-new asset name (e.g., `Lamborghini`)
- `provider_mode`: `hybrid`, `local_gguf`, or `cloud`
- `local_vlm_repo`: `Qwen/Qwen3-VL-4B-Instruct-GGUF` (fastest on CPU) or `Qwen/Qwen3-VL-8B-Instruct-GGUF`
- `rounds` / `max_variants` / `dry_run`

---

## Repository Map (AgentRig)

| Path | Role |
|---|---|
| `kit/agentrig-kit/` | Isolated pure-Rust sculptor, PBR grafter, `<10 ms` critic, and schema generator |
| `os/` | Isolated pure-Rust `no_std` bare-metal **AgentOS** x86_64 AI unikernel, GGUF engine, QEMU/KVM runner & disk debloater |
| `recipes/` | Versioned asset recipes (`blueprint.yml`, `design_spec.yml`, `skeleton_blueprint.yml`, `manifest.yml`, `improve.yml`, `stage_comparison.json`) and `registry.yml` |
| `verify/` | Pipeline orchestrator (`run_pipeline.py`), `glb_validate.py`, `scene_precheck.py` (pre-check + Khronos `glTF-Validator`), `image_metrics.py` (SSIM/PSNR/ΔE/IoU), `blender_asset_pipeline.py` (PBR/LOD/auto-rig), `blender_mcp_bridge.py`, `judge_vision.py`, `test_improve.py`, `test_surgical_repair.py` |
| `verify/improve/` | Micro-zone landmark assembly (`assembly_line.py`), Stage-4.5 coordinate audit (`coordinate_audit.py`), local GPU/CPU 3D routing (`local_gen3d.py`), surgical Stage-2 repair (`surgical_repair.py`), rewards (`reward_models.py`), Open Agent Skills eval & `/hillclimb` (`skill_eval.py`), and sweep/scaffold engine (`run_improve.py`, `blueprint_scaffold.py`, `providers.py`, `rewrite.py`) |
| `docs/agentrig/` | Distilled authoring skill (`SKILL.md`, mirrored to `.claude/skills/agentrig/SKILL.md`) and Open Agent Skills benchmark suite (`evals/evals.json`) |
| `docs/agentrig-video/` & `verify/video/` | Modular **`agentrig-video`** sub-skill (`SKILL.md` + `evals/evals.json`) for CPU-first 2D editorial explainers, beat-synced tutorials, and 3D storyboard MP4 reels built on AgentRig |
| `docs/assets/` | CI-rendered showcase PNGs and promoted animated `.glb` models |
| `.github/workflows/agentrig.yml` | Build, multi-engine verification, parallel per-recipe `improve-loop`, PR-based `improve-promote`, and `skill-loop` |
| `CLAUDE.md` | Engineering handoff and architectural invariants for contributors and coding agents |

---

## License

Dual-licensed under **MIT** or **Apache-2.0**.
