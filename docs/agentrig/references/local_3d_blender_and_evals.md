# AgentRig Reference — Local GPU/CPU 3D Pipeline, Blender PBR/LOD/Auto-Rig & Behavioral Evals

## 1. 100% Local GPU/CPU 3D Compute Routing (`verify/improve/local_gen3d.py`)
- AgentRig stays **100% local** for 3D generation — no hosted Meshy/Tripo APIs.
- Auto-detects CUDA / Apple MPS / CPU, Blender, Khronos `gltf-validator`, `hpsv2`, and local open-weight 3D generators:
  - **Local GPU (Colab T4 16 GB or workstation):** `TRELLIS.2`, `Hunyuan3D 2.1 / Mini`, `Step1X-3D`, `InstantMesh`, `TripoSR`, `MeshAnything`.
  - **Local CPU Fallback:** `agentrig-kit` procedural sculpting + headless Blender via `direct_mesh` (runs identically in GitHub CI with `--tex-size 512` / `mesh_tex_size: 512`).
- Pass `--reference-image` into `blueprint_scaffold.py` to seed local image-to-3D generation when GPU models are installed.

## 2. Headless Blender PBR/LOD/Auto-Rig & MCP Bridge
- **`verify/blender_asset_pipeline.py`:**
  - Smart-UV unwrap (`TEXCOORD_0`), crisp `512px–1024px` Cycles PBR texture baking (`--bake-pbr`, never `<= 256px`), preserved hard-surface crease sharpness (`crease_deg: 35–55`), and decimated `LOD0` / `LOD1` / `LOD2` exports within explicit triangle budgets (`--tri-budget 12000 --lods`).
  - **Auto-Rigging (`--auto-rig auto|humanoid|quadruped|winged_biped|mechanical_prop`):**
    - Prefers local **UniRig** (SIGGRAPH 2025 template-free neural auto-rigging) when installed on GPU/Colab (`detect_unirig()`, `run_unirig_autorig()`).
    - Falls back to **Topology & Morphology-Aware Medial-Axis Skeleton Fitting** (`detect_morphology_archetype()`, `fit_skeleton_to_mesh_vertices()`) — classifying `humanoid`, `quadruped`, `winged_biped`, and `mechanical_prop`, computing vertical slice centroids, detecting T-pose vs. A-pose vs. relaxed arms, binding skin weights with zero unweighted vertices, and importing `.bvh` or idle motion clips.
- **`verify/blender_mcp_bridge.py`:** Local MCP JSON-RPC 2.0 stdio bridge for Blender automation; submitted code runs in an OS sandbox (`verify/sandbox_exec.py`), path arguments are confined to `AGENTRIG_MCP_ROOT`.

## 3. Deterministic Pre-Check, Khronos Validator & Pixel Metrics
- **`verify/scene_precheck.py`:** Pure-Python GLB header parser + `programmatic_precheck()` + `diff_scenes()` + official Khronos `glTF-Validator` (`gltf-validator`) gating before any VLM call.
- **`verify/image_metrics.py`:** Pure-Python + NumPy `SSIM`, `PSNR`, `CIE76 Lab ΔE`, silhouette `IoU`, and `check_pixel_regression()`.
- **`verify/improve/reward_models.py`:** Multi-signal fusion combining NVIDIA NIM **Cosmos Reason** binary visual-physics rubric, optional local GPU **`HPSv2`**, and deterministic image metrics, paired with UV/triangle-budget anti-inflation scoring in `run_improve.py::quality_score()`.

## 4. Real Behavioral Skill Evals, Blind A/B Grading & `/hillclimb` (`verify/improve/skill_eval.py`)
- Evaluates `SKILL.md` against `docs/agentrig/evals/evals.json` using TWO tiers:
  1. **Static Contract Checks:** Required laws (vertical limb `rot: [0.0, 0.0, 0.0]`, `attach_to` connectivity `<= 0.004m`, `512px–1024px` PBR floor, `crease_deg` / silhouette crispness), file existence, forbidden cloud keys, and strict token budget (`max_tokens: 4500`).
  2. **Behavioral Rollouts + Blind A/B Grading (`--mode behavioral`):** Runs held-out executable tasks in isolated temp workspaces for baseline vs. candidate `SKILL.md`, blinds candidate identities (`Response A` / `Response B`), executes real blueprint/GLB/pipeline verifiers (including vertical-limb orientation and floating-gap repairs), computes win-rate & defect deltas, updates the GEPA-style **Pareto frontier** (`skills/state.yml`), and automatically **retracts regressions**.
- Modular video workflows live in the separate **`agentrig-video`** sub-skill (`docs/agentrig-video/SKILL.md`, `requires: [agentrig]`).
