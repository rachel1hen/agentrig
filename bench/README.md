# BoneDry Benchmark Suite

Reproducible, externally graded benchmarks measuring **BoneDry** (`Native` 1.0 MB & `WASM` 860 KB) against **Blender 5.3.0 (`bpy`)** and **Python (`trimesh + scipy + numpy`)** across:

1. **Deterministic System Performance, Memory, Footprint & Physical Accuracy** ([`run_perf.py`](run_perf.py) → [`results/perf_summary.json`](results/perf_summary.json))
2. **Blind Multi-Model LLM Ablation** (3 model tiers × 4 canonical rigging/kinematics tasks × 2 conditions = **24 isolated blind trials**, up to 3 turns each, independently re-executed and graded by [`grade_ablation.py`](grade_ablation.py) → [`results/llm_ablation.json`](results/llm_ablation.json))

![BoneDry Benchmarks](../assets/readme_benchmarks.png)

---

## Independent External Oracle (`bench/oracle.py`)

Every single artifact produced by BoneDry, Python, and Blender is graded symmetrically by [`oracle.py`](oracle.py) — a pure-Python verifier using only `numpy`, `scipy`, and `trimesh` (**zero BoneDry code imported**):

| Task | Description | Oracle Pass Criteria |
|---|---|---|
| **T1** | Closed-Loop 5-12-13 4-Bar Crank-Rocker | Static ground (`< 1 mm`), crank sweep `≥ 340°`, rocker oscillation `≥ 15°`, pin B & pin C closure `< 2 mm` on every frame, seamless loop |
| **T2** | Live Forma CAD 2:1 Gearbox + Exact URDF ([`forma_gearbox.glb`](fixtures/forma_gearbox.glb)) | Static base, drive sweep `≥ 345°`, counter-rotating gear ratio `-2.0` (`≤ 4°` error on all frames), pinion shaft drift `< 2 mm`, output arm rigid lock `< 2 mm`, URDF steel mass (`7850 kg/m³`) within `2%` of `trimesh` across all 4 parts |
| **T3** | 3-DOF Articulated Robot Arm IK | Static base, wrist `+X` tip visits all 3 3D waypoints within `2.5 cm`, elbow-wrist joint gap `< 5 mm`, seamless loop |
| **T4** | Collision-Free Swept Arm Actuation | Static post at `(0.20, 0.16, 0.14)`, arm sweep `≥ 45°`, **zero** collisions across all frames + 4× SLERP substeps via exact 3D Convex Hull Separating Axis Theorem (SAT) |
| **T5** | 16-Joint Skinned Biped Walk Cycle | Valid glTF 2.0 skin (`≥ 10` joints), finite `inverseBindMatrices`, normalized `WEIGHTS_0` (`∑w = 1`), joint motion `≥ 5 cm`, seamless loop |

**Skinning quality (`SKINQ`, metrics only, no pass/fail).** `python3 bench/oracle.py SKINQ initial.glb [final.glb]` recomputes, from the exported weights alone, the metrics of [`skin_metrics.rs`](../crates/bonedry-bind/src/skin_metrics.rs). Both follow the evaluation code of PIS (Yin, Lei & Liu, NeurIPS 2026):

- **Fragility:** per-vertex edge-stretch variance `+ 0.5 ×` normal `(1 − cos)` variance over random poses (default 16 poses, `±0.5 rad` per non-root joint, LBS).
- **Surface distortion:** ARAP membrane energy, Jacobian σ-ratio and `|log area change|` from each face's 3×2 tangent deformation gradient.
- **Motion preservation (with `final.glb`):** global, high-motion, blend and part amplitude ratios, direction cosine and NRMTE of the second weighting against the first (default 64 poses).

Poses come from a SplitMix64 stream shared with Rust, and bone parents come from each node's `extras.bonedry_parent`. The Rust test `skin_metrics_oracle` asserts that both sides agree within float32 tolerance.

> **Fairness Note on Quaternion Antipodal Flips:** Headless Blender 5.3.0's glTF 2.0 exporter re-canonicalizes quaternions to `w ≥ 0`, injecting antipodal flips at `±180°` crossings even when fed hemisphere-continuous inputs. Because glTF 2.0 allows antipodal quaternions under shortest-path SLERP, `oracle.py` reports `quat_flips` transparently without penalizing Blender's pass/fail score.

---

## 1. Deterministic Head-to-Head (`T2` Forma 2:1 Gearbox + URDF)

Measured cold-start from process spawn to exit on **macOS arm64** (Apple Silicon, Darwin 24.6.0, Python 3.13.1, Blender 5.3.0). Peak RSS is exact `maximum resident set size` from `/usr/bin/time -l`. BoneDry runs with **full `--strict` lint + Rotational CA swept CCD enabled**; all 4 engines pass [`oracle.py`](oracle.py) `T2`:

| Engine | Binary / Install | Cold-Start (median) | Peak Memory RSS | Script Tokens (`o200k_base`) | Quat Flips | Speedup vs Engine |
|---|---:|---:|---:|---:|---:|---:|
| **BoneDry Native (`--strict` + CCD)** | **1.03 MB** | **20.8 ms** | **3.4 MB** | **230** | **0** | **1.0×** |
| **BoneDry WASM (`node`)** | **865 KB** | **58.8 ms** | 56.8 MB | **230** | **0** | 2.8× slower |
| Python (`trimesh + scipy`) | ~180 MB | 535.8 ms | 95.8 MB | 1,552 | 0 | **25.8× slower** |
| Blender 5.3.0 headless (`bpy`) | 952.7 MB | 824.4 ms | 235.9 MB | 964 | 5 | **39.6× slower** |

### Full BoneDry Native Suite (`--strict` + External Oracle)

| Task | Cold-Start (median) | Peak RSS | Measured Oracle Accuracy |
|---|---:|---:|---|
| **T1** Closed-Loop 4-Bar (`examples/four_bar.bd`) | 12.5 ms | 2.5 MB | `17 µm` pin C closure, `359.88°` sweep, `48.58°` rocker amp |
| **T2** Forma CAD 2:1 Gearbox + URDF (+ swept CCD) | 14.5 ms | 3.4 MB | `0.0°` gear ratio error, `1 µm` shaft drift, `0.0` mass rel err |
| **T3** 3-DOF SDLS IK Robot Arm | 6.7 ms | 2.6 MB | `[1.7, 8.6, 9.8] mm` waypoint errors, `0.0 m` loop seam |
| **T4** Rotational CA Swept CCD Arm | 7.9 ms | 2.4 MB | `60.0°` sweep, `0` collisions, `0.11 m` min clearance |
| **T5** 16-Joint Geodesic Voxel Biped Walk | 41.0 ms | 5.1 MB | `16` joints, normalized weights, `0.0 m` loop seam |

### Exact Polyhedral Inertia vs `trimesh` (Blow & Binstock 2004)

Across all 4 real beveled CAD parts in [`bench/fixtures/forma_gearbox.glb`](fixtures/forma_gearbox.glb) (`ρ = 7850 kg/m³`):

| Part | BoneDry Mass (kg) | `trimesh` Mass (kg) | Mass Rel. Error | Principal Inertia Rel. Error |
|---|---:|---:|---:|---:|
| `base` | 9.148519 | 9.148519 | `1.0e-8` | `6.0e-8` |
| `drive_gear` | 1.812904 | 1.812904 | `8.0e-8` | `6.0e-7` |
| `pinion_gear` | 0.401549 | 0.401549 | `1.14e-6` | `9.96e-6` |
| `output_arm` | 0.330574 | 0.330574 | `1.26e-6` | `4.09e-5` |

### Agent Context & Token Budgets (`o200k_base`)

| Artifact | Tokens (`o200k_base`) |
|---|---:|
| `bonedry mcp` `tools/list` JSON schema | **283** |
| `bonedry spec --gbnf` constrained decoding grammar | **337** |
| Full `bonedry spec` DSL reference | **1,118** |

---

## 2. Blind Multi-Model LLM Ablation (24 Isolated Trials)

Each model tier (`flash_lite`, `flash`, `pro`) solved `T1`–`T4` in complete isolation (forbidden from inspecting any repository source, examples, or tests) under two conditions:
- **Condition A (`Python / Blender`):** System `python3` (`numpy`, `scipy`, `trimesh`) or headless Blender 5.3.0 (`bpy`), up to 3 attempts with exact `oracle.py` failure feedback between turns.
- **Condition B (`BoneDry-Pipe`):** Given **only** the verbatim `bonedry spec` output (zero pretraining exposure, zero examples), evaluated under `bonedry eval --strict`, up to 3 attempts.

Every saved script (`turn_1..turn_3`) was independently re-executed in a clean temp directory, graded by [`oracle.py`](oracle.py), timed, and token-counted with `tiktoken` (`o200k_base`).

### Summary by Model Tier

| Model Tier | Condition | Pass@1 | Pass@3 | Mean Turn-1 Tokens | Mean Cumulative Tokens | Mean Lines | Median Exec |
|---|---|---:|---:|---:|---:|---:|---:|
| **`flash_lite`** | Python / bpy | 0.0% (0/4) | **0.0% (0/4)** | 1,598 | 4,829 | 119.0 | 758.0 ms |
| **`flash_lite`** | **BoneDry-Pipe** | **50.0% (2/4)** | **75.0% (3/4)** | **453** | **838** | **15.8** | **9.8 ms** |
| **`flash`** | Python / bpy | 75.0% (3/4) | 100.0% (4/4) | 3,684 | 4,515 | 320.5 | 541.1 ms |
| **`flash`** | **BoneDry-Pipe** | **75.0% (3/4)** | **100.0% (4/4)** | **391** | **512** | **16.2** | **9.4 ms** |
| **`pro`** | Python / bpy | 25.0% (1/4) | 100.0% (4/4) | 3,567 | 7,032 | 352.5 | 637.2 ms |
| **`pro`** | **BoneDry-Pipe** | **100.0% (4/4)** | **100.0% (4/4)** | **473** | **473** | **17.8** | **9.2 ms** |
| **OVERALL (n=12)** | Python / bpy | 33.3% (4/12) | 66.7% (8/12) | 2,949 | 5,458 | 264.0 | 697.2 ms |
| **OVERALL (n=12)** | **BoneDry-Pipe** | **75.0% (9/12)** | **91.7% (11/12)** | **439 (6.7× fewer)** | **608 (9.0× fewer)** | **16.6 (15.9× less)** | **9.2 ms (75.5× faster)** |

### Key Takeaways & Ergonomics Impact

1. **+41.7 pp Blind `Pass@1` Lift (`33.3% → 75.0%`) and `100%` `Pass@1` on `pro`:** Even with **zero pretraining exposure** to `BoneDry-Pipe` and full `--strict` lint enabled, `pro` solved all 4 tasks on Turn 1 (`4/4`, `473` mean tokens vs `7,032` in Python/Blender — **14.9× fewer tokens**).
2. **+75 pp Small-Model Lift (`0% → 75%` `Pass@3`, `0% → 50%` `Pass@1` on `flash_lite`):** Raw Python/Blender requires `119–540` lines of manual glTF binary packing, off-origin pivot math, 3-DOF IK, and collision checks (`0/4` on `flash_lite`). Under BoneDry-Pipe's `16`-line DSL, `flash_lite` solved `T2` and `T3` on Turn 1 and `T4` on Turn 2 (`3/4`).
3. **Driven by Ablation Diagnostics:** Initial v1 ablation (`25.0%` Pass@1, `83.3%` Pass@3) exposed 5 real engine/UX issues — missing `gear_couple` tooth contact exclusion, `Fixed`-child grandparent shaft contact, `loop_connect` lacking world-pin `at=(x,y,z)` shorthand, `actuate` defaulting `0→360` loops to ping-pong, and `LDLJ` dividing by `< 1 mm` XPBD jitter on spinning gears. Fixing those lifted blind `Pass@1` from `25% → 75%` (`+50 pp`), `Pass@3` from `83.3% → 91.7%`, and cut cumulative tokens from `1,027 → 608`. An exact anisotropic rotational broadphase bound (`|Δr · e_k| ≤ 2 r_max sin(θ/2) √(1 − u_k²)`) simultaneously sped up `T2` with full swept CCD enabled from `693 ms → 20.8 ms` (**33.3× faster**).

---

## 3. ISO 9283 Cube Test & Manipulability Map (`ik_robot_arm.bd`)

Two robotics yardsticks applied to [`examples/ik_robot_arm.bd`](../examples/ik_robot_arm.bd) (3-DOF yaw–pitch–wrist arm). The experiment is [`crates/bonedry-cli/tests/iso9283_manipulability.rs`](../crates/bonedry-cli/tests/iso9283_manipulability.rs); the outside check is [`verify_iso9283.py`](verify_iso9283.py) → [`results/iso9283_manipulability.json`](results/iso9283_manipulability.json).

* **[ISO 9283](https://www.iso.org/standard/22244.html) pose test, position part only.** IK targets are position-only, so AP_a/b/c and RP_a/b/c don't apply. The cube is the largest axis-aligned one in the workspace; ties go to the best-conditioned one. It ends up 134 mm on a side, centred at (0.30, 0, 0.305) m. Five poses sit on the C1–C2–C7–C8 diagonal plane (P2–P5 inset 10 % of the diagonal from the corners). Each of 30 cycles runs P1 → P5 → P4 → P3 → P2, with `solve_sdls_ik` (default 60 iterations, 1e-5 m tolerance) warm-started from the previous pose. AP_P and RP_l are measured at the FK of the returned joints.
* **[Yoshikawa manipulability](https://doi.org/10.1177/027836498500400201)** `w = σ₁σ₂σ₃` of the tip's position Jacobian (`bonedry_solve::position_manipulability`, existing Jacobi SVD), over 11,364 reachable targets on a 25 mm grid. Every target is solved twice: from a fixed ready pose (yaw 0°, pitch −30°, wrist 60°), and from the exact solution moved 0.25 rad in a seeded random joint direction (the *local* control).
* **Outside check:** `bonedry eval --format urdf` and `--format mjcf` are loaded into **Pinocchio 4.1** and **MuJoCo 4.1**, each on both files. FK, tip Jacobians and `w` are recomputed at 640 configurations: 150 ISO poses, the map, 200 random, and 5 singular. It **fails** if FK differs by more than `1e-9 m` or if IK failures don't rise toward singularities.

| ISO pose | AP_P | RP_l | IK failures | w |
|---|---:|---:|---:|---:|
| P1 (centre) | 1.79 µm | 1.06 µm | 0 / 30 | 9.9e-3 |
| P2 | 1.5 nm | 1e-16 m | 0 / 30 | 7.4e-3 |
| P3 | 0.37 µm | 3e-16 m | 0 / 30 | 7.4e-3 |
| P4 | 2.02 µm | 7e-15 m | 0 / 30 | 8.4e-3 |
| P5 | 0.33 µm | 1.3e-10 m | 0 / 30 | 8.4e-3 |

AP_P is bounded by the SDLS stopping tolerance (1e-5 m). RP_l measures only warm-start hysteresis: the solver is deterministic, so there is no servo noise to measure.

| Engine / file | Max link Δ | Max tip Δ | Max Jacobian Δ | `w` rel. Δ |
|---|---:|---:|---:|---:|
| Pinocchio / URDF | 2.8e-16 m | 3.3e-16 m | 3.3e-16 | 2.1e-12 |
| MuJoCo / MJCF (no calibration) | 2.6e-16 m | 3.3e-16 m | 3.3e-16 | 1.9e-12 |
| Pinocchio / MJCF | 2.8e-16 m | 3.4e-16 m | 3.3e-16 | 2.1e-12 |
| MuJoCo / URDF | 2.8e-16 m | 3.0e-16 m | 4.4e-16 | 1.2e-12 |

**Singularities.** From the ready pose, the IK failure rate falls from **13.6 %** in the lowest-`w` decile to **1.1 %** in the highest (Spearman ρ(w, failed) = −0.16). The trend holds >10° from every joint limit. The local control separates the two effects. From a nearby start SDLS converges on **100 %** of targets, singular ones included, but needs more iterations as `w` falls (5.1 vs 4.0; ρ(w, iterations) = −0.37; 6.5 iterations near the stretched-wrist singularity). Singularities therefore slow SDLS rather than defeat it. Most ready-pose failures are long ~180° yaw moves (the cyan patches at −x), and those overlap the low-`w` region around the yaw axis.

![ISO 9283 cube and manipulability map](results/iso9283_manipulability.png)

```bash
uv run --no-project --python 3.12 --with pin --with mujoco --with numpy --with matplotlib \
    python -I bench/verify_iso9283.py
```

---

## Reproducing Locally

```bash
# 1. Build release binary
cargo build --release -p bonedry-cli

# 2. Run deterministic head-to-head perf, inertia & token suite
python3 bench/run_perf.py

# 3. Re-render the 2400px retina benchmark chart from bench/results/*.json
python3 bench/render_benchmark_chart.py
```
