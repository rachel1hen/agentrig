# System design

## Purpose

AgentRig turns a text prompt or reference image into a `.glb` asset plus engine-specific exports
(Godot, Unity, Unreal, USD), checks them with mechanical gates and a vision model, and improves
them over repeated runs. A sub-skill renders short movies from the shipped assets.

## Target hardware

The project is meant to run on low-end Intel i3/i5 laptops: CPU only, no GPU required.

- The Rust kit and the structural gate need no GPU, Blender or model.
- GPU generators (TRELLIS.2, Hunyuan3D 2.1, Step1X-3D, InstantMesh) are optional extras. On CPU,
  [`local_gen3d.py`](../../verify/improve/local_gen3d.py) only considers TripoSR (when given a
  reference image) or an HTTP endpoint named by `AGENTRIG_GEN3D_ENDPOINT`.
- TripoSR is opt-in setup ([`setup_triposr.sh`](../../verify/improve/setup_triposr.sh)): it installs
  CPU PyTorch into `.triposr/` and skips the install below 4200 MB of free disk.
- Procedural scaffolding and judging need a language or vision model: hosted (NVIDIA NIM) or a local
  llama.cpp server. A local VLM is the heaviest part to run on this hardware.
- CI runs on GitHub-hosted runners, which are not the target hardware.

## Components

```mermaid
flowchart TD
    IN["Prompt or reference image"]
    SCAF["Scaffold<br/>blueprint_scaffold.py"]
    NEU["Neural 3D front end<br/>local_gen3d.py, hybrid_front.py"]
    PROV["Providers<br/>providers.py"]
    KIT["agentrig-kit (Rust)"]
    GATE["Gate<br/>run_pipeline.py"]
    JUDGE["Vision judge<br/>judge_vision.py"]
    IMP["Improve loop<br/>run_improve.py"]
    SKILL["Skill state<br/>skill_state.py"]
    SBX["sandbox_exec.py"]
    VID["Video sub-skill<br/>verify/video"]

    IN --> SCAF
    IN --> NEU
    NEU --> SCAF
    PROV --> SCAF
    SCAF --> KIT
    NEU --> KIT
    SCAF --> GATE
    GATE --> KIT
    GATE --> JUDGE
    GATE -. "mesh_script only" .-> SBX
    IMP --> GATE
    IMP --> JUDGE
    PROV --> IMP
    IMP --> SKILL
    SKILL --> SCAF
    GATE --> VID
    VID -. "custom film scripts" .-> SBX
```

| Component | Path | Responsibility |
|---|---|---|
| Rust kit | [`kit/agentrig-kit/`](../../kit/agentrig-kit/) | Subcommands `sculpt`, `polish`, `graft`, `critic`, `schema`, `graph`, `caveman`, `metrics` |
| Scaffold | [`verify/improve/blueprint_scaffold.py`](../../verify/improve/blueprint_scaffold.py), [`assembly_line.py`](../../verify/improve/assembly_line.py), [`surgical_repair.py`](../../verify/improve/surgical_repair.py) | Five-stage creation of a new recipe; per-zone assembly; deterministic repairs |
| Neural 3D front end | [`verify/improve/local_gen3d.py`](../../verify/improve/local_gen3d.py), [`hybrid_front.py`](../../verify/improve/hybrid_front.py), [`scripts/runners/triposr_fast.py`](../../scripts/runners/triposr_fast.py) | Probe the machine, run a local generator, orient, polish and texture the mesh |
| Gate | [`verify/run_pipeline.py`](../../verify/run_pipeline.py) | Build the mesh, export, validate structure and manifest expectations, render, judge |
| Vision judge | [`verify/judge_vision.py`](../../verify/judge_vision.py) | Constrained yes/no questions about renders, guarded by canaries |
| Improve loop | [`verify/improve/run_improve.py`](../../verify/improve/run_improve.py) | Generate variants, score, confirm, publish ranked reports |
| Skill state | [`verify/improve/skill_state.py`](../../verify/improve/skill_state.py), [`skill_eval.py`](../../verify/improve/skill_eval.py) | Distil lessons, gate edits to the skill document |
| Providers | [`verify/improve/providers.py`](../../verify/improve/providers.py), [`providers.yml`](../../verify/improve/providers.yml) | OpenAI-compatible judge and text models, probing and fallback |
| Sandbox | [`verify/sandbox_exec.py`](../../verify/sandbox_exec.py) | OS sandbox for model-written code |
| Video sub-skill | [`verify/video/`](../../verify/video/) | Storyboards, audio, 2D/3D/custom rendering, delivery checks |
| Bare-metal OS | [`os/`](../../os/) | `agentos-ai` (`no_std` GGUF and transformer code) and `agentos-kernel` (x86_64, booted in QEMU). Separate from the asset pipeline |

## Data files

| File | Written by | Contents |
|---|---|---|
| `recipes/<kind>/<ver>/manifest.yml` | Scaffold or hand | Mesh source, exports, expectations, judge questions, canaries |
| `blueprint.yml` | Scaffold | Parts and materials that `agentrig-kit sculpt` compiles |
| `design_spec.yml` | Scaffold, stage 1 | Subject understanding, bounds, checkpoints to verify |
| `skeleton_blueprint.yml` | Scaffold, stage 2 | Structure before detail |
| `stage_comparison.json` | Scaffold, stage 5 | Result against the saved checkpoints and reference |
| `improve-out/<kind>_<ver>/report.json` | Improve loop | Variants, scores, winner, confirmation, checkpoint |
| [`skills/state.yml`](../../skills/state.yml) | Skill state | Accumulated lessons and part rules |

Example recipes: [`oak_tree/v1`](../../recipes/oak_tree/v1/), [`wizard/v1`](../../recipes/wizard/v1/).

## Trust boundaries

Code written by a model, or received over MCP, is treated as untrusted.

| Code | Entry point | Runs |
|---|---|---|
| Recipe `mesh_script` | `run_pipeline.py` | Child process via `sandbox_exec.py` |
| Blender MCP code | [`verify/blender_mcp_bridge.py`](../../verify/blender_mcp_bridge.py) | Child process via `sandbox_exec.py` |
| Custom film script | [`verify/video/custom_film.py`](../../verify/video/custom_film.py) | Child process [`film_worker.py`](../../verify/video/film_worker.py) via `sandbox_exec.py` |
| Built-in film template | `custom_film.py` | In the parent process; generated by the repository |

The sandbox is `sandbox-exec` on macOS and `bwrap` on Linux. It denies network access, passes only
an allow-list of environment variables, limits writes to the work directory and listed outputs,
hides the home directory except for listed paths, and applies a timeout. An AST filter runs first,
but only as a cheap rejection.

With no working sandbox, the code is refused. `AGENTRIG_ALLOW_UNSANDBOXED_CODE=1` runs it with
only a scrubbed environment. For a film, refusal means the built-in film is rendered and the report
sets `used_fallback`.

API keys: `curl` calls receive the authorization header on stdin, so keys do not appear in the
process list. Some other calls set the header in Python in-process. OpenAI, Groq, Mistral and
OpenRouter are used only with `AGENTRIG_ALLOW_ALT_PROVIDERS=1`.

## Judging and promotion

Judging:

- Every mechanical check runs before the judge.
- `judge_canary` must be answered "no" and `judge_canary_pass` "yes"; otherwise the result is
  INCONCLUSIVE.
- The manifest's `judge_gate` defaults to `advisory`: a judge failure or INCONCLUSIVE is recorded but
  does not fail the gate. `strict` makes it blocking.
- A reference image the scaffolder fetched itself (`reference_explicit: false`) does not affect
  improve-loop scores.

Improve loop: a winner is promoted only if all of these hold.

- Quality score at least 70 and judge pass ratio at least 75%.
- Base and winner are re-scored `AGENTRIG_CONFIRM_RUNS` times each (default 3, minimum 2) with
  sampling on, and the gain exceeds a one-sided 5% Student-t margin (at least 0.5). A missing
  re-score means not confirmed.
- No locked part regresses (lock threshold 99), the pairwise comparison is not lost unanimously, the
  reference match does not regress, and the candidate does not repeat a prior version.

A variant below the floor that still beats the base by at least 1 point, with no question
regression, is saved as a checkpoint.

New scaffolded recipes: the scaffold stops below `--min-score` (default 50). CI commits one only when
the judge status is PASS, the pass ratio and quality are at least 50, and `verifier-tests` passed.

Skill document: `sync_skill_doc` compares old and new text before writing and rejects regressions,
including losing too much of the existing vocabulary (`CONTENT_LOSS`).

## Known limits

- The vision judge is non-deterministic. Its agreement with human labels has not been measured
  ([`judge_agreement.py`](../../verify/judge_agreement.py) exists; there are no labels).
- Without a judge, the scaffold's stage 5 is advisory and does not enforce the minimum score.
- Unity and Unreal exports get structural checks only; no editor import is run by `run_pipeline.py`.
- `run_pipeline.py` itself tries only a Blender import (when judging). Godot and three.js imports are
  separate CI jobs.
- The sandbox does not hide files outside the home directory from reads.
- The CI image ([`.github/Dockerfile`](../../.github/Dockerfile)) does not install `bwrap`, so jobs in
  that container refuse `mesh_script` and custom film code.
- There is no native Windows sandbox backend.

## Measured on constrained CPU

Measured 2026-12-30. **No real i3/i5 was used.** The local figures come from an Apple Silicon Mac
restricted to its efficiency cores, with 2 CPUs visible to Python and no GPU. Treat them as an
indication and repeat them on the real laptop.

| Step | Time | Peak memory |
|---|---|---|
| `run_pipeline.py`, `oak_tree/v1`, no judge or renders | 19 s | 602 MB |
| `run_pipeline.py`, `wizard/v1`, no judge or renders | 8 s | 299 MB |
| Background removal, 1024 x 1373 photo | 1.1 s | not measured |
| Background removal, 3000 x 4023 photo | 8.6 s | not measured |
| Built-in film, 48 frames at 960 x 540, without H.264 encoding | 8 s | not measured |
| The same script as a sandboxed custom film | 12 s | not measured |

The model-based steps were not run locally. On GitHub's x86-64 runners, CPU only (run #400):

| Step | Time |
|---|---|
| TripoSR, 4 threads: load, encode, mesh | 21 s + 20 s + 37 s |
| Scaffold job, `wizard/v1` | 13 min |
| Recipe gate job, `wizard/v1` | 11 min |
| Improve loop job, 2 rounds (local 4B vision model on 2 threads) | 36 min |

Expect a low-end laptop to be slower. For everyday use there, run the gate with
`--no-judge --no-renders` and leave judging and the improve loop to CI.
