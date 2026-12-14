# AgentRig

**Autonomous 3D asset sculpting, multi-engine verification, and continuous visual self-improvement for AI models (1B–1T).**

> Built on top of the untouched [BoneDry](https://github.com/wrong-nebula/bonedry) rigging engine — if you want to read more about BoneDry, go there; this README discusses only **AgentRig**. Crease-aware subdivision, volume-preserving Taubin smoothing (`λ=0.2863, μ=-0.3008`), and the comparison layout below take inspiration from [Sculta](https://github.com/wrong-nebula/sculta).

| Metric / Capability | Stock Headless Blender (`bpy`) | **AgentRig** | Improvement / Advantage |
|---|---|---|---|
| **Sculptor & Critic Footprint** | ~953 MB headless install | **`~1.2 MB`** pure-Rust `agentrig-kit` binary (zero GPU) | **~790× smaller** |
| **Deterministic Geometry & Rig Critic** | Custom `bpy` script + cold boot (~1.3–17 s) | **`<10 ms`** (`agentrig-kit critic`: normals, skin weights, `Z=0`, sockets, symmetry) | **>100× faster pre-flight** |
| **Surface Smoothness & Shading** | Manual modifier stack (`Subsurf` + `Smooth` + `WeightedNormal`) | **Built-in crease-aware Loop `subdiv_levels` + Taubin `smooth_passes`** (`λ=0.2863, μ=-0.3008`) + seam-welded normals & baked PBR maps | **1-line smoothing, `<0.1%` volume drift** |
| **LLM Authoring Schema Budget** | Unbounded `bpy` Python API | **`~600 tokens`** (`agentrig-kit schema --compact`) + auto-evolving `SKILL.md` | **Safe for 1B–1T models** |
| **Multi-Engine Import Oracles** | Single-engine manual export | **Automated headless Blender + Godot 4.4 + Three.js** + 8-view turntable | **3-engine parity on every run** |
| **Iterative Self-Improvement** | One-shot generation; manual edits | **Part-by-part `0–100` hill-climbing**, auto-lock `>=98/100` (`parts_state.json`), & cross-asset skill evolution | **Locked parts never regress** |
| **Cloud & Local VLM Execution** | External API only | **1-VM-per-recipe parallel CI**, `<40 req/min` pacing, + pre-baked **`Qwen3-VL-4B/8B` GGUF** fallback | **Zero-key local CPU & 429-safe cloud** |

---

## What AgentRig Does

AgentRig turns procedural 3D character and prop authoring into a closed, automated engineering loop:

1. **Author & Sculpt** — Compact declarative blueprints (`blueprint.yml` / `blueprint.json`) or procedural mesh scripts compiled by the isolated pure-Rust companion **[`kit/agentrig-kit`](kit/agentrig-kit/)** (`sculpt`, `graft`, `critic`, `schema`) with watertight primitives, Mikktspace tangents, and procedural PBR textures baked directly into `.glb`.
2. **Verify Across Real Engines** — Every export passes a deterministic structural validator (`verify/glb_validate.py`), a sub-10 ms Rust geometry & rigging critic (`agentrig-kit critic`), headless **Blender 4/5**, **Godot 4**, and **Three.js** import harnesses, plus a canary-guarded multi-view Vision-Language Judge.
3. **Hill-Climb Continuously (Part-by-Part) Toward 99/100** — On every scheduled or manual CI run, `improve-loop` fans out **one dedicated GitHub Actions VM per recipe in parallel**, dynamically discovers every part of any asset, scores each part 0–100 to pinpoint what is missing, **automatically locks perfected parts (>= 98/100)** with mechanical AST/YAML/BD revert protection, and promotes verified improvements (plus `parts_state.json`) back to `recipes/` and the live showcase below.
4. **Auto-Evolve the Claude Code Skill** — Every CI cycle distills proven skeleton archetypes (`biped`, `quadruped`, etc.) and theme-agnostic part-craft checklists directly into [`docs/agentrig/SKILL.md`](docs/agentrig/SKILL.md) and [`.claude/skills/agentrig/SKILL.md`](.claude/skills/agentrig/SKILL.md) on `main` (plus `skill/auto`), so running `/agentrig` in Claude Code on any new concept (e.g., a cowboy, samurai, or mech) immediately inherits everything learned from prior runs.

---

## CI-Generated Showcase

Every image and animated `.glb` below was generated, verified, and rendered in headless Chromium ([`verify/web/render_shots.mjs`](verify/web/render_shots.mjs)) by CI — never exported by hand.

<p align="center">
  <img src="docs/assets/biped_v4_knight.png" alt="biped/v4 Sovereign Knight — sculpted, PBR-grafted, rendered on CI" width="45%" />
  <img src="docs/assets/biped_v2_knight.png" alt="biped/v2 Armored Knight — judged PASS, 7/7" width="45%" />
</p>

<p align="center">
  <img src="docs/assets/biped_v4_turnaround.png" alt="biped/v4 eight-view studio turnaround" width="90%" />
</p>

<p align="center">
  <img src="docs/assets/quadruped_v2_horse.png" alt="quadruped/v2 Horse — standing target for the improve loop" width="45%" />
</p>

<!-- AGENTRIG_SHOWCASE:START -->
| Pack | Active Best | Origin | Vision Judge | Quality Score | Aesthetic |
|---|---|---|---|---|---|
| `biped/v5` | `base` | shipped (`base`) | n/a | n/a | n/a |
| `biped/v6 -> biped/v7` | `cape_width-0.58` | **promoted** | 6/7 | 86.0 | n/a |
| `cat/v1 -> cat/v2` | `llm_r1_minimax-m3.1-flash_0` | **promoted** | 4/7 | 60.4 | n/a |
| `dragon/v1` | `base` | shipped (`base`) | n/a | n/a | n/a |
| `dragon/v2 -> dragon/v3` | `llm_r1_nemotron-3.5-lightning-3_0` | **promoted** | 2/5 | 43.2 | n/a |
| `quadruped/v2` | `base` | shipped (`base`) | n/a | n/a | n/a |
| `quadruped/v3 -> quadruped/v4` | `idle_breathe-0.3` | **promoted** | 6/7 | 86.0 | n/a |
<!-- AGENTRIG_SHOWCASE:END -->

Committed skinned `.glb` exports (5 clips + embedded PBR materials) live in [`docs/assets/models/`](docs/assets/models/) and are updated automatically whenever `improve-promote` promotes a stronger variant.

---

## Architecture

### 1. Isolated Rust Companion (`kit/agentrig-kit`)

[`kit/`](kit/) is a standalone Rust workspace (~1.2 MB release binary, zero changes to upstream crates) that gives both small (1B–8B) and frontier (70B–1T) models deterministic mesh sculpting and geometry feedback:

| Subcommand | Purpose |
|---|---|
| `agentrig-kit sculpt` | Compiles YAML/JSON blueprints (8 watertight primitives: `beveled_box`, `loft`, `lathe`, `extrude_poly`, `capsule`, `sphere`, `cone`, `torus` + `mirror_y`, `crease_deg`, **crease-aware Loop `subdiv_levels`**, **volume-preserving Taubin `smooth_passes`**, seam-welded normals, Mikktspace tangents, 14 procedural PBR presets) into `.glb`. |
| `agentrig-kit graft` | Matches rigged meshes by name + vertex count and re-injects `TEXCOORD_0`, native-space `TANGENT`, and deduplicated embedded PBR textures into engine exports. |
| `agentrig-kit critic` | Runs in `<10 ms` to audit finite attributes, unit normals, degenerate triangles, skinning weights, ground contact, floating `attach_to` gaps, and rig symmetry; emits structured `findings[]` and `score_0_100`. |
| `agentrig-kit schema` | Outputs a compact ~600-token cheat sheet (`--compact`) for LLM prompts or a full JSON Schema (`--json-schema`). |

### 2. Multi-Engine Verification Gate

Every recipe in [`recipes/`](recipes/) (`biped/v1–v4`, `quadruped/v1–v2`) declares its own manifest, checks, and visual judge questions (including a **canary question** whose expected answer is `no`, catching rubber-stamping vision models as `INCONCLUSIVE`):

- **Structural Gate:** `verify/glb_validate.py` + `agentrig-kit critic`
- **Engine Import Oracles:** Headless **Blender 4/5** (`verify/run_local_import.py`), **Godot 4** (`verify/godot/`), and **Three.js** (`verify/web/run_web_import.mjs`)
- **Studio Render + VLM Critique:** 8-angle studio turntable (`verify/web/render_shots.mjs`) graded by a canary-verified vision judge (`verify/judge_vision.py`) emitting binary pass/fail + continuous `0–100` `craftsmanship_score` and actionable `defects[]`

### 3. Continuous Hill-Climbing Self-Improvement (`improve-loop`)

To keep improving past `7/7` binary checks toward `98–99/100` craftsmanship, AgentRig scores every candidate on a continuous 0–100 rubric:

- **45 pts** — Canary-verified vision judge questions
- **10 pts** — Structural + multi-engine gate pass
- **10 pts** — Deterministic `agentrig-kit critic` geometry/rigging score & mesh richness
- **30 pts** — Continuous multi-view VLM `craftsmanship_score` (proportion, silhouette, armor/anatomy detail, shading, surface quality)
- **5 pts** — Position-debiased pairwise A/B visual comparison (always includes the top LLM rewrite)
- **Penalties** — Automatic deductions for floating/detached sockets and major visual defects

Any candidate that maintains `score >= base`, adds no major defects, is not beaten in A/B, and improves the continuous quality score by `>= +0.5` is promoted immediately — so each run climbs step-by-step instead of plateauing.

### 4. Parallel Per-Recipe CI & Local Hugging Face GGUF Runners

[`.github/workflows/agentrig.yml`](.github/workflows/agentrig.yml) fans out every discovered recipe onto its own dedicated GitHub Actions VM (4 vCPUs, 16 GB RAM per recipe) and merges results in a single `improve-promote` job.

Three `provider_mode` options are supported via `workflow_dispatch`:

| Mode | Judge & Rewrite Backend | Best For |
|---|---|---|
| `hybrid` *(default)* | NVIDIA NIM cloud models (strictly health-probed, non-chat endpoints filtered) + local cached **`Qwen3-VL` GGUF** fallback on `127.0.0.1:8080` | Fast scheduled & manual runs with zero cloud-outage failures |
| `local_gguf` | 100% local `llama.cpp` server per VM running **`Qwen/Qwen3-VL-4B-Instruct-GGUF`** (~2.75 GB) or **`Qwen/Qwen3-VL-8B-Instruct-GGUF`** (~5.38 GB) | Zero API keys, zero cloud rate limits, deterministic local CPU execution |
| `cloud` | NVIDIA NIM only (no local `llama.cpp` build/weights) | Lightweight cloud-only runs |

### 5. AgentOS (`os/`) — Experimental Bare-Metal Rust AI Unikernel

[`os/`](os/) is an isolated from-scratch pure-Rust `no_std` x86_64 unikernel (`~104 KB` ELF64 binary, `~224 KiB` resident footprint, zero Linux kernel or libc) built specifically for AI compute and booted under hardware-accelerated QEMU/KVM directly inside free GitHub-hosted runners:

- **Direct Hardware Bring-Up:** PVH 32→64-bit Long Mode boot in ~10 ms, 16 GiB 2 MiB huge-page identity map, IDT exception diagnostics, PIT-calibrated RDTSC timer, and hardware `CR0`/`CR4`/`XCR0` **AVX2+FMA / SSE2** activation.
- **Zero-Syscall Tensor Arena & VirtIO-Blk DMA:** Claims >98% of VM RAM as a single contiguous 64-byte-aligned Tensor Arena (`2011 MiB` on a `2G` VM) and streams raw CRC32-verified `AGENTOS1` GGUF volumes directly via a bare-metal PCI VirtIO-Blk driver.
- **In-Kernel Pure-Rust GGUF v3 Engine (`agentos-ai`):** Zero-copy GGUF parser + `Q4_0`/`Q8_0`/`F32` AVX2+FMA matmul + Llama/Qwen transformer forward pass (`RMSNorm`, `RoPE`, GQA attention, SwiGLU) with structured JSON-lines telemetry over `COM1`.
- **Host Runner Reclamation (`os/scripts/debloat_runner.sh`):** Reclaims ~30–35 GB of unused preinstalled SDKs on free `ubuntu-latest` runners for larger local GGUF models.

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
| **Part-by-Part Hill-Climbing (`improve-loop`)** | **`0–100` per-part + auto-lock `>=98`** | Dynamic part discovery across `.yml`/`.py`/`.bd`, single-call missing-detail diagnosis, mechanical AST/YAML/BD revert guard on locked parts |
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
python3 verify/run_pipeline.py   --manifest recipes/biped/v4/manifest.yml   --outdir out/biped_v4   --report out/biped_v4.verdict.json
```

### Run the Self-Improvement Loop Locally

```bash
# Optional: spin up local Qwen3-VL-4B GGUF via llama.cpp
bash verify/improve/setup_llamacpp.sh .llamacpp
bash verify/improve/start_llamacpp.sh .llamacpp

# Run multi-round hill-climbing on one recipe (or --recipe auto for all)
python3 verify/improve/run_improve.py   --recipe biped/v4   --providers verify/improve/providers.yml   --rounds 2 --max-variants 8   --workdir improve-run --publish improve-out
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

### Trigger Manually on GitHub Actions

Open **Actions → AgentRig → Run workflow** and choose:
- `recipe`: `auto` (fans out all discovered recipes in parallel) or a specific pack like `biped/v4`
- `provider_mode`: `hybrid`, `local_gguf`, or `cloud`
- `local_vlm_repo`: `Qwen/Qwen3-VL-4B-Instruct-GGUF` (fastest on CPU) or `Qwen/Qwen3-VL-8B-Instruct-GGUF`
- `rounds` / `max_variants` / `dry_run`

---

## Repository Map (AgentRig)

| Path | Role |
|---|---|
| `kit/agentrig-kit/` | Isolated pure-Rust sculptor, PBR grafter, `<10 ms` critic, and schema generator |
| `os/` | Isolated pure-Rust `no_std` bare-metal **AgentOS** x86_64 AI unikernel, GGUF engine, QEMU/KVM runner & disk debloater |
| `recipes/` | Versioned character/creature packs (`manifest.yml`, `pack.bd`, `mesh.py` / `blueprint.yml`, `improve.yml`) and `registry.yml` |
| `verify/` | Pipeline orchestrator (`run_pipeline.py`), `glb_validate.py`, `judge_vision.py`, Blender/Godot/Three.js import & studio render harnesses |
| `verify/improve/` | Parallel sweep & LLM rewrite engine (`run_improve.py`, `providers.py`, `rewrite.py`, `sweep.py`, `sync_readme_assets.py`, `setup_llamacpp.sh`) |
| `docs/agentrig/SKILL.md` | Distilled universal authoring guide (1B–1T models) updated by `skill-loop` |
| `docs/assets/` | CI-rendered showcase PNGs and promoted animated `.glb` models |
| `.github/workflows/agentrig.yml` | Build, multi-engine verification, parallel per-recipe `improve-loop`, PR-based `improve-promote`, and `skill-loop` |
| `CLAUDE.md` | Engineering handoff and architectural invariants for contributors and coding agents |

---

## License

Dual-licensed under **MIT** or **Apache-2.0**.
