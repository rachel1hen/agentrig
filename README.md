# BoneDry (`bonedry-3d`)

**A 1.5 MB native / 1.95 MB WASM (693 KB gzipped) pure-Rust headless 3D + 2D rigging, kinematics, cloth & procedural animation engine built for AI agents, game engines, and robotics — CLI, WebAssembly, and 4-tool MCP server.**

<p align="center">
  <img src="assets/readme_hero.png" alt="BoneDry — Pure-Rust Headless 3D & 2D Rigging, Kinematics, Cloth & Animation Engine" width="100%" />
</p>

BoneDry replaces the ~1–2 GB **Blender + Rigify + Maya + Spine + PyBullet + custom URDF/glTF glue** stack with a single zero-GPU Rust/WASM binary—trading fragile GUI armatures, candy-wrapper LBS collapse, silent URDF closed-loop drops, and missed mid-frame collisions for a compact declarative pipe language (`BoneDry-Pipe`), an **MJCF-superset 3D + 2D constraint graph** (closed-loop linkages, gears, pistons, tendons, exact Blow & Binstock inertia), Geodesic Voxel + Le & Hodgins CoR skinning, 3D & 2D XPBD cloth and hair, socketed weapons + two-hand IK + synced duels, exact Rotational Conservative Advancement swept CCD, transactional O(1) CoW snapshots, and a built-in zero-GPU **8-frame contact-sheet & RL telemetry PNG renderer**.

---

## AgentRig — what this fork adds

Upstream ships the engine but no binaries and no gate. This fork is the usable
layer around it, and it changes nothing in `crates/`:

- **Builds that exist.** `windows-msvc`, `linux-gnu`, `linux-musl`, and a WASM/npm
  package, all built and uploaded as artifacts by CI ([`.github/workflows/agentrig.yml`](.github/workflows/agentrig.yml)).
- **A gate, not a claim.** Every recipe is exported, structurally validated
  (numpy-only), judged by a constrained vision model against questions declared
  in its own manifest — with a canary question whose expected answer is false
  for the real subject, so a rubber-stamping judge reads as INCONCLUSIVE rather
  than as a pass — and then imported in Blender 4/5, Godot 4 and three.js.
- **Six recipe packs.** `biped/v1` (skinned reference rig), `quadruped/v1`
  (rigid), `biped/v2` (an armored knight: tagged skeleton + `bind_skin`, engine
  greatsword and shield, cloth cape and hair), `biped/v3` (an 81-part plate
  knight authored part by part on the same 14-bone rig), `biped/v4` (the
  Sovereign Knight: geometry sculpted by [`verify/meshkit/`](verify/meshkit/) with the
  PBR texture graft) and `quadruped/v2` (a horse with saddle, blanket, mane and
  tail). v1–v3 pass every gate with clean judge scores; v4 and the horse still
  carry known failures the improve loop is working on.
- **A record of what the engine actually does.** [`recipes/registry.yml`](recipes/registry.yml)
  lists constraints that were each learned by a failed run — `equip()` is
  presets-only, `part_*` needs an assembly, the motion generators find links by
  tag and never by name, and clipping ends in `pack_clips()` reporting
  `3D clip '...' not found`.
- **A loop that keeps working.** `improve-loop` sweeps variants of a pack
  through the same gate, judges the survivors, and publishes the best one's
  exports plus a ranked report. Its judge is a provider chain chosen per run by
  the canary: NVIDIA NIM → llama.cpp + Qwen2-VL-2B built on the runner →
  Ollama vision, so a cloud outage costs a slower report, not no report. A
  2-hourly cron folds each run's findings into its skill on branch `skill/auto`
  and grades that skill on a castle benchmark — exterior silhouette judged from
  a labelled 12-view flythrough, interior volume and headroom measured in
  headless Godot from the imported mesh.

## Cross-Engine Goal Planner

Start with a procedural rig or an existing model and request a clip or animation preview. Other goals can consume the result, or run independently in the same request. The goal planner works backward from the requested outputs, selects producers, and reuses shared prerequisites. Rigid assembly is one available recipe. [Goal planner guide](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md)

Available engines include [Forma](https://github.com/wrong-nebula/forma) for geometry and CAD export, [Hullyeah](https://github.com/wrong-nebula/hullyeah) for mesh conditioning and collision hulls, BoneDry for rigging and animation, [Jolteon](https://github.com/wrong-nebula/jolteon) for lighting and rendering, and [RootCause](https://github.com/wrong-nebula/forma/blob/main/examples/goal-planner/README.md#rootcause-environments) for optional world generation.

---

## Benchmarks & Blind Multi-Model LLM Ablation (`macOS arm64`)

Every metric below is reproduced end-to-end and verified by an independent external Python oracle ([`bench/oracle.py`](bench/oracle.py), zero BoneDry code) against **Blender 5.3.0 (`bpy`)** and **Python (`trimesh + scipy`)** — full methodology, per-trial JSON logs, and reproduction scripts live in **[`bench/README.md`](bench/README.md)**.

<p align="center">
  <img src="assets/readme_benchmarks.png" alt="BoneDry Head-to-Head Engine Performance & 24-Trial Blind Multi-Model LLM Ablation" width="100%" />
</p>

### Deterministic Head-to-Head (`T2` Forma CAD 2:1 Gearbox + Exact URDF)

| Engine | Binary / Install | Cold-Start (median) | Peak RSS (`/usr/bin/time -l`) | Script Tokens (`o200k_base`) | Quat Flips | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| **BoneDry Native (`--strict` + CCD)** | **1.03 MB** | **20.8 ms** | **3.4 MB** | **230** | **0** | **1.0×** |
| **BoneDry WASM (`node`)** | **865 KB** | **58.8 ms** | 56.8 MB | **230** | **0** | 2.8× slower |
| Python (`trimesh + scipy`) | ~180 MB | 535.8 ms | 95.8 MB | 1,552 | 0 | **25.8× slower** |
| Blender 5.3.0 headless (`bpy`) | 952.7 MB | 824.4 ms | 235.9 MB | 964 | 5 | **39.6× slower** |

### Blind Multi-Model LLM Ablation (3 Model Tiers × 4 Tasks × 2 Conditions = 24 Trials)

Models had **zero pretraining exposure** to `BoneDry-Pipe` (given only `bonedry spec` and evaluated under `--strict`) vs full Python / Blender `bpy` access, up to 3 turns each:

| Model Tier | Python / bpy (`Pass@1` / `Pass@3`) | **BoneDry-Pipe (`Pass@1` / `Pass@3`)** | Mean Cum. Tokens (`Py` → `BoneDry`) | Mean Lines (`Py` → `BoneDry`) | Median Exec (`Py` → `BoneDry`) |
|---|---:|---:|---:|---:|---:|
| **`flash_lite`** | 0.0% / 0.0% | **50.0% / 75.0%** | 4,829 → **838** | 119 → **15.8** | 758 ms → **9.8 ms** |
| **`flash`** | 75.0% / 100.0% | **75.0% / 100.0%** | 4,515 → **512** | 321 → **16.2** | 541 ms → **9.4 ms** |
| **`pro`** | 25.0% / 100.0% | **100.0% / 100.0%** | 7,032 → **473** | 353 → **17.8** | 637 ms → **9.2 ms** |
| **OVERALL (n=12)** | 33.3% / 66.7% | **75.0% / 91.7%** | 5,458 → **608 (9.0× fewer)** | 264 → **16.6 (15.9× less)** | 697 ms → **9.2 ms (75.5× faster)** |

*Exact Blow & Binstock inertia matches `trimesh` to `≤ 1.26e-6` mass / `≤ 4.09e-5` principal tensor error across all 4 beveled CAD parts. Current full 3D+2D+gamedev+cloth build: `1.50 MB` native / `1.95 MB` WASM (`693 KB` gzipped); progressive default `bonedry spec` is `981` `o200k_base` tokens (`--2d` / `--gamedev` / `--robotics` / `--full` on demand), and operator-exact `bonedry spec --gbnf` enumerates all `134` valid operators (`1,168` tokens). All **22/22** examples pass `--strict --deny-warnings` (0 errors, 0 warnings) and independent external verification ([`bench/verify_external.py`](bench/verify_external.py), including **11/11** headless Blender 5.3.0 `.glb` imports).*

---

## Capabilities

### Mechanical & Robotics Kinematics

- **Blow & Binstock** exact watertight polyhedral mass, center of mass, full 3×3 symmetric inertia tensor, and 3×3 Jacobi principal-axis diagonalization.
- **Müller (2020) rigid-body XPBD** positional & angular constraint projections supporting `fixed`, `hinge` (limits + motor), `slider`, `ball` (swing/twist cone), hydraulic telescoping `piston`, `gear_couple`, spatial `tendon`, and **closed-loop 4-bar linkages** (`< 1.6e-5 m` residual).
- **Analytic 2-Bone IK**, **Buss & Kim SDLS Jacobian IK** with exact SVD orthogonal null-space posture stacking (`P₁ = I - Σ vᵢvᵢᵀ`) and active-set box-limit clamping, and **FABRIK** multi-branch IK with swing-cone limits.

<p align="center">
  <img src="assets/readme_kinematics.png" alt="BoneDry Mechanical & Robotics Solvers: Closed-Loop 4-Bar XPBD, SDLS 3-DOF Robot Arm, and Hydraulic Piston Boom" width="100%" />
</p>

### Organic Skinning, 15-Link Quadrupeds & Botanical Foliage

- **Geodesic Voxel Binding (GVB)** + **Le & Hodgins (2016) optimal Centers of Rotation (CoR)**, Dual-Quaternion Skinning (DQS), and automatic **Swing–Twist bone baking** (`bake_twist_bones`) to eliminate candy-wrapper collapse.
- **Holden** exact closed-form critically damped springs on $\mathbb{R}^3$ & $\mathbb{SO}(3)$ (timestep-independent semigroup property verified across 500 fuzz tests), **Bollo quintic inertialization** (0 overshoot across 200 fuzz tests), **Overgrowth** C² surveyor-wheel stride-synced biped walk cycles (`0.00 m/s` foot slide), **15-link articulated 3D quadrupeds** (`quadruped_rig` + `quadruped_gait("trot"|"gallop")` with 4-leg 2-bone IK), **Rain World** strict one-way secondary chains, and **RootCause** cantilever harmonic wind sway.

<p align="center">
  <img src="assets/readme_organic.png" alt="BoneDry Organic Skinning & Procedural Motion: GVB + CoR Biped Walk, 15-Link Quadruped Rotary Gallop, and RootCause Oak Wind Sway" width="100%" />
</p>

### 3D & 2D XPBD Clothing & Hair Physics

- Müller/Macklin XPBD garment and hair simulation (`cloth_cape`, `cloth_skirt`, `cloth_panel`, `cloth_hair`, `cloth_sim`) with structural stretch, cross-hinge bending, 2D triangle area preservation, aerodynamic drag/lift + wind gusts + locomotion slipstream, body-capsule & floor collisions with Coulomb friction, and seamless periodic loop warm-up.
- Double-sided Z-buffered 3D & 2D software rendering, plus animated exports to **glTF 2.0 morph targets** (`.glb`), **OpenUSD `points.timeSamples`** (`.usda`), **Spine 4.2 `deform` timelines** (`.spine.json`), **Godot 4 `Polygon2D` tracks** (`.godot2d.tscn`), and **SMIL `.anim.svg`**.

<p align="center">
  <img src="assets/readme_cloth_physics.png" alt="BoneDry 3D & 2D XPBD Clothing and Hair Physics: Billowing Capes, Area-Preserving 2D Cloaks, and Ponytail Hair" width="100%" />
</p>

### Gamedev Combat: Weapons, Two-Hand IK, Hitboxes & Masked Layering

- **Sockets & Weapon Equipping:** Mount procedural 3D/2D weapons (`equip("sword"|"greatsword"|"axe"|"staff"|"shield"|"rifle")`) or **any custom loaded `.glb` / `.svg` mesh** onto `socket(...)` anchors (`SOCKET_*` in UE5/glTF, `Marker2D` in Godot, socket bones in Spine) with automatic blade-derived golden smear ribbons and active `hitbox`/`hurtbox`/`iframe` volumes (`Area2D` + `monitoring` tracks in Godot, `extras.bonedry` in glTF, native `events` in Spine).
- **IK, Layering & Multi-Clip Packs:** Lock off-hand grips (`two_hand_grip`), head/spine aim (`look_at`), and stance feet (`foot_lock` + C² `polish_motion`), blend upper-body actions onto lower-body locomotion via masked `additive_layer(...)`, bundle full sets with `pack_clips([slash, idle, walk, run])`, extract/zero `root_motion`, author `swap_slot(...)` timelines, and export declarative `state_machine(...)` graphs into drop-in **Godot 4 3D `.godot.tscn` (`AnimationTree`)**, Unity, and UE5 rigs.
- **Full Traversal & Retargeting:** `idle_breathe`, `run_cycle`, `swing_attack` (4-beat anticipation/strike/hitstop/recovery), `hit_react`, `jump_arc`, `dodge_roll` (+ i-frames), `crouch_walk`, 4/8-way `strafe_pack`, `mirror_clip`, and external `.glb` clip import/retargeting (`load_anim`, `retarget` 3D→3D and 3D→2D).

<p align="center">
  <img src="assets/readme_gamedev_combat.png" alt="BoneDry 3D & 2D Gamedev Combat: Greatsword Two-Hand IK, Masked Run+Slash Layering, Active Hitboxes, and Multi-Clip Packs" width="100%" />
</p>

### Multi-Character Synced Duels, Ragdoll Collapse & Facial Animation

- Compose multi-character scenes with `pair_scene(..., sync_hitbox=true)` so Character B's velocity-matched XPBD `ragdoll_death(...)` collapse triggers automatically at Character A's exact active weapon hitbox timestamp — in both 3D and 2D (including mirrored facing-left rigs).
- Author procedural facial animation with `blink_cycle(...)` and `lip_sync("For honor!", ...)` exporting to glTF 2.0 facial morph targets (3D) and viseme slot swaps (2D), alongside `cloth_hair` XPBD ponytails.

<p align="center">
  <img src="assets/readme_synced_duels.png" alt="BoneDry 3D & 2D Multi-Character Synced Duels with Velocity-Matched Ragdoll Collapse and Facial Visemes" width="100%" />
</p>

### First-Class 2D Physics, SVG Vector Skinning, IK & World Props

- Polymorphic `BoneDry-Pipe` 2D pipelines (`assembly_2d()`, `load_svg()`, `biped_2d()`, `quadruped_2d()`, `ragdoll_2d()`, `car_2d()`, `plant_2d()`) in canonical right-handed **Y-up** meters (or `units("px", ppu=100)`), reusing `joint`, `loop_connect`, `gear_couple`, `animate`, `actuate`, `ik_track`, `walk_cycle`, `secondary_chain`, `simulate`, `smooth`, `avoid_collisions`, and `lint`.
- **2D XPBD Physics & Collision:** Revolute (`max_torque` clamping), prismatic, weld, distance, wheel suspension, gear couplers, SAT/GJK/EPA + ghost-vertex-clamped `EdgeChain` contacts, closed-loop 2D linkages (`< 1e-4 m` residual), and interactive world props & XPBD ropes (`rope_3d`, `rope_2d`, `prop_chest`, `prop_chest_2d`, `prop_door`, `prop_sign`).
- **2D IK, SVG Skinning & Exporters:** Analytic 2-bone IK (softness + stretch), FABRIK, multi-effector 2D SDLS Jacobian IK, 2D path IK, biharmonic/heat-diffusion weighted 2D mesh skinning (`bind_skin` with CoR / Dual-Complex / LBS), full SVG Bezier path import (`M/L/H/V/C/S/Q/T/A/Z` + `<g>` inheritance), and zero-GPU exports to **Spine 4.2 (`.spine.json`)**, **Godot 4 2D (`.godot2d.tscn`)**, **Unity 2D (`.unity2d.json`)**, **SMIL `.anim.svg`**, transparent `.spritesheet.png` + `.atlas.json`, `.bd2d.json`, and 2D↔3D `extrude_3d` / `project_2d` bridges.

<p align="center">
  <img src="assets/readme_2d_physics_svg.png" alt="BoneDry First-Class 2D Engine: SVG Vector Skinning, Closed-Loop 4-Bar Linkages, Vehicle Suspension, and 2D XPBD Ragdoll Physics" width="100%" />
</p>

### Progressive `BoneDry-Pipe`, Swept CCD & External Judge

- **Progressive 981-Token Spec + 134-Op Exact GBNF:** Agents load only the default core spec (`981` `o200k_base` tokens) and pull topic addenda (`--2d`, `--gamedev`, `--robotics`, `--full`) on demand, or lock decoding with operator-exact `bonedry spec --gbnf`.
- **`animsmith`-Grade 0-Token-When-Clean Lint & Swept CCD:** Deterministic track hygiene (`QUAT_FLIP`, `LOOP_CLOSURE`, curvature-calibrated `LOOP_SEAM_VEL` / `LOOP_SEAM_ROT`, Savitzky–Golay `LDLJ_JERK_SPIKE`), joint-limit checks, travel-cancelled `FOOT_SLIDE`, `SKIN_COLLAPSE`, and exact **Rotational Conservative Advancement** swept inter-part collision detection (accelerated by Hullyeah `UCX_*` convex hulls).
- **External Format Verification (`bench/verify_external.py`):** Validates exported `.glb` (via headless Blender 5.3.0), `.usda`, `.mjcf`, `.urdf`, `.spine.json`, `.godot2d.tscn`, `.unity2d.json`, and `.anim.svg` artifacts independently.

<p align="center">
  <img src="assets/readme_lint_and_code.png" alt="BoneDry-Pipe Declarative DSL and Rotational Conservative Advancement Swept CCD & External Judge" width="100%" />
</p>

### PufferLib Native Rust C-ABI RL & Bollo `policy_blend`

- **Specialized Bipedal Push-Recovery (`bonedry_puffer_vec_*`):** Steps 128 parallel 3D foot-scrambling envs at **3.90M raw env steps/sec** (**83.4k PPO SPS** on CPU); trained `61 KB` `.bdpol.json` policy (`0.0% → 89.1%` survival via [`rl/train_puffer_balance.py`](rl/train_puffer_balance.py)).
- **Generic Arbitrary-Rig 3D & 2D C-ABI (`bonedry_puffer_rig_*` / `.puffer2d.py`):** Compiles **any** 3D or 2D BoneDry or Forma-imported articulated rig (auto-extracting DOFs, limits, end-effector tip, and `UCX_*` obstacles) into a vectorized pure-Rust RL env at **1.10M raw SPS (3D Forma 4-DOF arm)** (`0.0% → 81.2%` reach, `53.1 → 4.8 cm` tip error, `51 KB` policy via [`rl/train_puffer_rig.py`](rl/train_puffer_rig.py)) and **2.51M raw SPS (2D 3-DOF arm)** (`4.7% → 82.8%` reach, `48 KB` policy via [`rl/train_puffer_2d.py`](rl/train_puffer_2d.py)).
- **Procedural ↔ RL Blending (`policy_blend`):** Extracts exact outgoing joint state `(q, dq)` from any procedural clip and splices into a live `.bdpol.json` MLP policy (with optional smooth `return_home=true`) via **Bollo non-overshooting quintic inertialization** — zero Python at rollout, zero pose pop, and `--strict` swept-CCD verified in Native & WASM.

<p align="center">
  <img src="assets/readme_rl_stack.png" alt="BoneDry PufferLib Native Rust C-ABI RL Training and Zero-Pop Bollo Quintic Policy Blending across 3D Biped, 3D Forma Arm, and 2D Arm" width="100%" />
</p>

<details>
<summary><b>Inspect full-resolution 12-frame + trajectory RL telemetry sheets (3D Biped, 3D Forma Arm, 2D Arm)</b></summary>

<p align="center">
  <img src="assets/puffer_balance.telemetry.png" alt="BoneDry + PufferLib Foot-Scrambling Push-Recovery Balance: 12 Key Frames + 4 Top-Down CoM & Footprint Trajectories" width="100%" />
</p>

<p align="center">
  <img src="assets/forma_arm_rl.telemetry.png" alt="Forma 4-DOF Robot Arm Generic RL Policy Blend: Procedural Warm-up -> Bollo Quintic Blend -> Collision-Free PPO Reach" width="100%" />
</p>

<p align="center">
  <img src="assets/readme_2d_arm_rl.telemetry.png" alt="BoneDry 2D PufferLib RL Policy Rollout & 1600x1120 Telemetry Sheet (2.51M raw C-ABI SPS)" width="100%" />
</p>

</details>

```bash
# Train a 51 KB generic-rig PPO policy on a Forma-authored 4-DOF arm, then blend & render natively:
cargo build --release -p bonedry-cli -p bonedry-puffer
./target/release/bonedry eval --out examples/forma_planner/arm.puffer.py examples/forma_planner/arm_rl.bd
python3 rl/train_puffer_rig.py --env-py examples/forma_planner/arm.puffer.py --out examples/policies/forma_arm_reach_ppo.bdpol.json
./target/release/bonedry eval --strict --out arm.telemetry.png --out arm_rl.glb examples/forma_planner/arm_rl.bd
```

---

## Quickstart

### Option 1 — Zero-Install via npm (`1.95 MB` / `693 KB` Gzipped WASM)

```bash
npx -y bonedry-3d eval --strict --deny-warnings \
  --out four_bar_8f.png --out four_bar.glb --out four_bar.mjcf --out four_bar.urdf \
  examples/four_bar.bd
```

### Option 2 — Build Native Rust Binary (`1.5 MB`) + Live Hot-Reload

```bash
git clone https://github.com/wrong-nebula/bonedry.git
cd bonedry
cargo build --release -p bonedry-cli

./target/release/bonedry eval --strict --deny-warnings \
  --out four_bar_8f.png --out four_bar.glb --out four_bar.mjcf --out four_bar.urdf --out four_bar.usda \
  examples/four_bar.bd

# Live hot-reload watcher for rapid iterative authoring:
./target/release/bonedry watch --out preview.png --out hero.glb examples/gamedev_3d_duel_pair.bd
```

<p align="center">
  <img src="assets/readme_contact_sheet.png" alt="Built-In Zero-GPU Pure-Rust 8-Frame Contact Sheet of Live Forma CAD to BoneDry 2:1 Gearbox" width="100%" />
</p>

---

## Forma ↔ Hullyeah ↔ BoneDry Interoperability

BoneDry is built as a first-class sibling to [**Forma**](https://github.com/wrong-nebula/forma) (CAD/CSG) and [**Hullyeah**](https://github.com/wrong-nebula/hullyeah) (mesh conditioning, PBR ORM baking, `UCX_*` convex hulls & LODs). All three share canonical **meters, right-handed Z-up**, magic-byte `.glb` stdin/stdout streaming (`--in -`, `--out -`), `-e <code>`, `--json`, and aligned exit codes (`0` ok, `1` parse/eval error, `2` `--strict` lint failure, `3` I/O error).

```bash
# Single zero-temp-file Unix pipe: Forma CAD -> Hullyeah UCX/PBR -> BoneDry Rig/XPBD/Export
forma eval -e '...' --scene --out - \
  | hullyeah --in - --out - --preset game \
  | bonedry eval --strict --deny-warnings --in - -e '
      rig = load() | rig_from_parts(root="base", name="gearbox", density=7850)
        | joint("j_drive", parent="base", child="drive_gear", type="hinge", anchor=(-0.030,0,0.048), axis=(0,0,1))
        | joint("j_pinion", parent="base", child="pinion_gear", type="hinge", anchor=(0.060,0,0.048), axis=(0,0,1))
        | joint("j_arm", parent="pinion_gear", child="output_arm", type="fixed")
        | gear_couple("mesh_2to1", master="j_drive", slave="j_pinion", ratio=-2.0)
      clip = rig | animate(name="spin", duration=2.0, fps=30, loop=true)
        | actuate("j_drive", from=0, to=360, continuous=true)
    ' --out - --format glb > gearbox_rigged.glb
```

| Interop Contract | Automatic Behavior in BoneDry |
|---|---|
| **`Forma` Multi-Part `.glb`** | Preserves every named CAD part (`base`, `drive_gear`, `pinion_gear`, `output_arm`), bakes non-unit scales, computes exact Blow & Binstock inertia, and animates in canonical Z-up meters. |
| **`Hullyeah` `UCX_<part>_<idx>` Hulls** | Classified automatically into `Link::collision_hulls` (transformed into the owning link's local frame; never turned into bogus links), used directly by **Rotational CA swept CCD**, and preserved across `.glb`/`.ue.glb` (`UCX_*` child nodes), `.mjcf` (`contype="0"` visual + convex mesh geoms), `.urdf` (`<collision name="UCX_...">`), and `.usda` (`PhysicsMeshCollisionAPI` + `convexHull`). |
| **`Hullyeah` `<part>_LOD1/2` Meshes** | Classified automatically into `Link::lod_meshes` in the owning link's local frame (reported in `bonedry inspect`). |
| **`RootCause` Botanical Foliage** | Native `tree_rig(...)` + periodic multi-harmonic cantilever `wind_sway(...)` aligned with biomechanical tree export contracts. |
| **Forma Goal Planner (`achieve`)** | First-class `bonedry mcp` stdio JSON-RPC 2.0 compatibility (`initialize`, `ping`, `tools/list`, `tx`, `eval(strict=true, out=[...])`, `export(path=...)`) with ready-to-run [`examples/forma_planner/goal_planner_request.json`](examples/forma_planner/goal_planner_request.json). |

---

## For AI Agents

BoneDry is designed for drop-in agent use via **MCP**, **CLI**, **Agent Skills**, **GBNF constrained decoding**, or the **zero-backend browser WASM playground**:

- **LLM Agent Skill:** [`SKILL.md`](SKILL.md)
- **Progressive language reference (`981` tokens default):** `bonedry spec [--core | --2d | --gamedev | --robotics | --full]`
- **Operator-exact constrained-decoding grammar (134 operators):** `bonedry spec --gbnf`
- **Benchmarks & External Oracles:** [`bench/README.md`](bench/README.md) · [`bench/verify_external.py`](bench/verify_external.py)
- **Zero-Backend Browser Playground & Live 3D Orbit Player:** [`web/index.html`](web/index.html) (loads `npm/wasm/bonedry.wasm` directly with drag-and-drop Forma/Hullyeah `.glb` VFS mounting)

### MCP Server Setup (`bonedry mcp` / `npx -y -p bonedry-3d bonedry-mcp`)

Add BoneDry's 4-tool stdio JSON-RPC 2.0 MCP server (`eval`, `inspect`, `tx`, `export` — fused 1-turn `eval(out=[...])`, O(1) CoW `tx` checkpoints/undo/rollback, automatic `load("*.glb")` virtual-FS mounting across Native & WASM) to Claude Code, Cursor, Codex, or Antigravity:

```json
{
  "mcpServers": {
    "bonedry": {
      "command": "npx",
      "args": ["-y", "-p", "bonedry-3d", "bonedry-mcp"]
    }
  }
}
```

Or invoke directly from any shell-capable agent:
```bash
bonedry spec                                                                    # 981-token core reference (--2d|--gamedev|--robotics|--full)
bonedry spec --gbnf                                                             # Operator-exact GBNF grammar (134 valid operators)
bonedry addons                                                                  # List enabled core & addon exporters
bonedry eval --strict --deny-warnings --out strip.png --out out.glb script.bd   # Fused rig + motion + 0-warning lint + export
bonedry inspect --in forma.glb -e 'load() | rig_from_parts()'                   # Exact Blow & Binstock inertia + UCX/LOD report
```

---

## npm Package (`bonedry-3d`)

Install or run BoneDry's zero-dependency WebAssembly engine directly from npm on macOS, Linux, Windows, or in JavaScript/TypeScript:

```bash
npm install bonedry-3d
npx -y bonedry-3d eval --strict --deny-warnings --out walk_8f.png --out walk.glb examples/biped_walk.bd
npx -y -p bonedry-3d bonedry-mcp
```

```js
import { evalPipe } from "bonedry-3d";

const { result, artifacts } = await evalPipe(
  `rig = biped_rig("hero", res=32, mode="cor")
   clip = rig | animate(name="walk", duration=1.0, fps=30, loop=true) | walk_cycle()`,
  { strict: true, out: ["walk_8f.png", "walk.glb", "walk.usda"] }
);
```

---

## Core + Addons Architecture & Verification

<p align="center">
  <img src="assets/readme_pipeline.png" alt="Pure-Rust 3D + 2D Agent & Gamedev Stack: Forma to Hullyeah to BoneDry to 16 Engine Formats" width="100%" />
</p>

| Layer | Crate | Role |
|---|---|---|
| **Core** | [`crates/bonedry-core`](crates/bonedry-core) | `f64` math + thin SVD, watertight `TriMesh`, MJCF-superset 3D `RigGraph` + 2D `d2` IR, `SkinnedMesh` & cloth descriptors, O(1) CoW `TxStore`, `BoneDry-Pipe` DSL + 134-op GBNF, addon traits |
| **Core** | [`crates/bonedry-bind`](crates/bonedry-bind) | `bind_rigid` + Blow & Binstock exact polyhedral inertia & Jacobi diagonalization; Geodesic Voxel Binding (GVB), Le & Hodgins CoR / DQS / LBS, 2D biharmonic skinning, Swing–Twist baking |
| **Core** | [`crates/bonedry-solve`](crates/bonedry-solve) | 3D & 2D Müller (2020) XPBD (4-bar loops, pistons, gears, vehicles, ragdolls, ropes, cloth/hair), Analytic 2-Bone IK, Buss & Kim SDLS + exact SVD null-space stacking, FABRIK |
| **Core** | [`crates/bonedry-motion`](crates/bonedry-motion) | `explode`, `turntable`, `actuate`, `ik_track`, Holden exact $\mathbb{R}^3$/$\mathbb{SO}(3)$ springs, Bollo quintic inertialization, Overgrowth stride-wheel walk, quadruped gallop, combat/traversal library, `rootcause` wind sway |
| **Core** | [`crates/bonedry-lint`](crates/bonedry-lint) | 0-token-when-clean `animsmith` hygiene, Savitzky–Golay `LDLJ`, curvature-calibrated loop seams, BVH + Rotational Conservative Advancement swept CCD (`UCX_*`-accelerated), `FOOT_SLIDE` & `SKIN_COLLAPSE` |
| **Core** | [`crates/bonedry-render`](crates/bonedry-render) | Zero-GPU CPU Z-buffered 2×2-SSAA 3D & 2D 8-frame contact-sheet PNG renderer, weapon smears, hitbox overlays, `.spritesheet.png` + `.atlas.json`, SMIL `.anim.svg`, and 12-frame RL `.telemetry.png` sheets |
| **Core** | [`crates/bonedry-export`](crates/bonedry-export) | glTF 2.0 `.glb` importer (`forma`/`hullyeah` `UCX_*` + `LOD*`, `load_anim` retargeting) & exporter (`skins`, morph targets, `UCX_*`, `extras.bonedry`) + `AddonRegistry` |
| **Core** | [`crates/bonedry-cli`](crates/bonedry-cli) / [`crates/bonedry-wasm`](crates/bonedry-wasm) | Modular 3D/2D + gamedev execution engines, progressive `bonedry spec`, `watch` hot-reload, stdio MCP & zero-glue WASM `cdylib` (`npm/` `bonedry-3d` package) |
| **Addon** | [`addons/bonedry-robotics`](addons/bonedry-robotics) | MuJoCo `.mjcf`/`.xml` (`UCX_*` convex geoms), ROS 2 `.urdf` + `*.export_loss_report.json`, robotics inertia lint |
| **Addon** | [`addons/bonedry-puffer`](addons/bonedry-puffer) | PufferLib native Rust C-ABI `cdylib` vectorized 3D & 2D RL envs (`1.1–3.9M` SPS) + `.puffer.py` / `.puffer2d.py` & pure-Rust `.bdpol.json` MLP rollout bridge |
| **Addon** | [`addons/bonedry-usd`](addons/bonedry-usd) | OpenUSD `.usda` (`UsdPhysics` + `mjcPhysics` for Isaac Lab / Newton + `UsdSkel` + `points.timeSamples` cloth + `convexHull` UCX) |
| **Addon** | [`addons/bonedry-ue`](addons/bonedry-ue) | Unreal Engine 5 `.ue.glb` & `.ue.usda` (cm `UsdSkel`, `SOCKET_*`), auto swing–twist baking, Mannequin retarget map |
| **Addon** | [`addons/bonedry-godot`](addons/bonedry-godot) | Godot 4 3D `.godot.glb` + `.bonemap.tres` + `.godot.tscn` (`AnimationTree`), and 2D `.godot2d.tscn` (`Skeleton2D`, `Polygon2D`, `Area2D` hitboxes, `Marker2D` sockets) |
| **Addon** | [`addons/bonedry-unity`](addons/bonedry-unity) | Unity 3D `.unity.glb` + `.unity_avatar.json`, and 2D `.unity2d.json` |
| **Addon** | [`addons/bonedry-spine`](addons/bonedry-spine) | Spine 4.2 `.spine.json` (bones, slots, weighted meshes, cloth `deform`, IK targets, native `events`, draw-order timelines) |

Build a minimal core-only binary (excluding all engine/robotics addons) with `cargo build --release -p bonedry-cli --no-default-features`.

---

## Documentation, Examples (22/22 Zero-Warning) & Sibling Ecosystem

- **3D Mechanical, Organic, Cloth & RL Examples:** [`examples/four_bar.bd`](examples/four_bar.bd) · [`examples/ik_robot_arm.bd`](examples/ik_robot_arm.bd) · [`examples/biped_walk.bd`](examples/biped_walk.bd) · [`examples/3d_biped_cloth_cape.bd`](examples/3d_biped_cloth_cape.bd) · [`examples/rootcause_oak_wind.bd`](examples/rootcause_oak_wind.bd) · [`examples/puffer_balance.bd`](examples/puffer_balance.bd) · [`examples/forma_planner/arm_rl.bd`](examples/forma_planner/arm_rl.bd)
- **3D Gamedev Combat, Quadruped & Duels:** [`examples/gamedev_3d_combat_hero.bd`](examples/gamedev_3d_combat_hero.bd) · [`examples/gamedev_3d_knight_equipped.bd`](examples/gamedev_3d_knight_equipped.bd) · [`examples/gamedev_3d_clean_knight.bd`](examples/gamedev_3d_clean_knight.bd) · [`examples/gamedev_3d_quadruped_gallop.bd`](examples/gamedev_3d_quadruped_gallop.bd) · [`examples/gamedev_3d_duel_pair.bd`](examples/gamedev_3d_duel_pair.bd)
- **2D Physics, SVG, Combat, Ropes & RL Examples:** [`examples/2d_biped_walk.bd`](examples/2d_biped_walk.bd) · [`examples/2d_svg_character.bd`](examples/2d_svg_character.bd) · [`examples/2d_four_bar.bd`](examples/2d_four_bar.bd) · [`examples/2d_ik_arm.bd`](examples/2d_ik_arm.bd) · [`examples/2d_car_suspension.bd`](examples/2d_car_suspension.bd) · [`examples/2d_ragdoll_physics.bd`](examples/2d_ragdoll_physics.bd) · [`examples/2d_arm_rl.bd`](examples/2d_arm_rl.bd) · [`examples/gamedev_2d_character_pack.bd`](examples/gamedev_2d_character_pack.bd) · [`examples/gamedev_2d_knight_equipped.bd`](examples/gamedev_2d_knight_equipped.bd) · [`examples/gamedev_2d_duel_pair.bd`](examples/gamedev_2d_duel_pair.bd) · [`examples/gamedev_2d_rope_bridge.bd`](examples/gamedev_2d_rope_bridge.bd)
- **Architecture, DSL Spec & Addon Contracts:** [`docs/architecture.md`](docs/architecture.md)
- **Landscape, Pipelines, Formats & Architecture Research:** [`docs/research/headless_rigging_kinematics_deep_research.md`](docs/research/headless_rigging_kinematics_deep_research.md)
- **Implementation-Grade Algorithmic Deep Dive:** [`docs/research/kinematics_rigging_algorithms_deep_dive.md`](docs/research/kinematics_rigging_algorithms_deep_dive.md)

### Sibling Ecosystem (`wrong-nebula`)

- [**Forma**](https://github.com/wrong-nebula/forma) — `~1.7 MB` pure-Rust watertight polyhedral CAD/CSG engine (source `.glb` assemblies)
- [**Hullyeah**](https://github.com/wrong-nebula/hullyeah) — `~913 KB` pure-Rust mesh conditioner, PBR ORM baker, QEM LOD & `UCX_*` convex decomposition engine
- **HypBR** — physically calibrated procedural PBR materials
- **RootCause** — headless procedural nature engine (shared biomechanical `tree_rig` & `wind_sway` contracts)

---

## What the layer produces

Every image and model below was generated on CI, not by hand: the `improve-loop`
job exports the packs, applies the material treatment, captures eight labelled
studio views per model in headless Chromium
([`verify/web/render_shots.mjs`](verify/web/render_shots.mjs)) and uploads them as a
run artifact. The verdicts behind them ship in the same run
(`agentrig-verdicts`): `biped/v1`, `biped/v2` and `biped/v3` pass the structural
gate and the vision judge with zero question failures; `biped/v4` and
`quadruped/v2` still carry known gaps (the horse reads dark from most angles)
that the loop is expected to chew on.

<p align="center">
  <img src="docs/assets/biped_v4_knight.png" alt="biped/v4 Sovereign Knight — sculpted by verify/meshkit, PBR-grafted, rendered on CI" width="45%" />
  <img src="docs/assets/biped_v2_knight.png" alt="biped/v2 armored knight — judged PASS, 7/7 questions" width="45%" />
</p>

<p align="center">
  <img src="docs/assets/biped_v4_turnaround.png" alt="biped/v4 eight-view turnaround" width="90%" />
</p>

<p align="center">
  <img src="docs/assets/quadruped_v2_horse.png" alt="quadruped/v2 horse — weakest of the six packs, a standing target for the improve loop" width="45%" />
</p>

<!-- AGENTRIG_SHOWCASE:START -->
| Pack | Active Best | Origin | Vision Judge | Quality Score | Aesthetic |
|---|---|---|---|---|---|
| `biped/v2` | `greatsword_scale-1.25` | **promoted** | 7/7 | 85.0 | n/a |
| `biped/v4` | `base` | shipped (`base`) | 7/7 | 95.0 | 6/10 |
| `quadruped/v2` | `base` | shipped (`base`) | 6/7 | 86.4 | 4/10 |
<!-- AGENTRIG_SHOWCASE:END -->

The skinned, animated models themselves ship with the run too
(`agentrig-pack-assets`), and the current best of each is committed under
[`docs/assets/models/`](docs/assets/models/) — skinned GLBs with 5 clips and
PBR materials, every per-engine variant validated by the gate. Open one in any
glTF viewer (or with our own harness,
`node verify/web/run_web_import.mjs --file ... --rig skinned`) and turn it
around; these are the 3D artifacts the 2D pipeline images only hint at.

## License

Dual-licensed under **MIT** or **Apache-2.0**.
