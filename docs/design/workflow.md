# Workflow

Run commands from the repository root. See [system-design.md](system-design.md) for the components.

## a. Local happy path

```mermaid
flowchart LR
    B["Build agentrig-kit"] --> R["run_pipeline.py on a recipe"]
    R --> O["Exports and verdict JSON"]
    R --> C{"Exit code"}
```

Needs Rust and Python with `numpy`, `pyyaml`, `pillow`, `trimesh`. No GPU or API key.

```bash
cargo build --manifest-path kit/Cargo.toml --release

python3 verify/run_pipeline.py \
  --manifest recipes/oak_tree/v1/manifest.yml \
  --outdir out/oak_tree_v1 \
  --report out/oak_tree_v1.verdict.json \
  --no-judge --no-renders
```

Outputs: the files listed under `exports` in the manifest, written flat into `--outdir`, and the
JSON verdict (also printed). The compiled mesh goes to the recipe's ignored `build/` folder.

| Exit | Meaning |
|---|---|
| 0 | PASS |
| 1 | FAIL: a structural check or a strict judge check failed |
| 2 | INCONCLUSIVE: strict judge gate and the judge could not be trusted |
| 3 | SKIPPED: structure passed but no judge key (only without `--no-judge`) |

Drop `--no-judge` to add the vision judge (needs `NVIDIA_API_KEY`) and a Blender import. Drop
`--no-renders` for turnaround renders (needs Blender or the `verify/web` Node packages and Chromium).

## b. Creating a new asset

```mermaid
flowchart TD
    S1["1. Understand: design_spec.yml"] --> Q{"Neural mesh available?"}
    Q -- "yes: reference image and backend" --> N["assets/neural_full.glb"]
    Q -- "no" --> S2["2. Skeleton: skeleton_blueprint.yml"]
    S2 --> S3["3. Cover mesh: blueprint.yml"]
    S3 --> S4["4. Skin, tone, materials"]
    S4 --> S5["5. Verify: stage_comparison.json"]
    N --> S5
    S5 --> G{"Score at least 50?"}
    G -- "yes" --> OK["Recipe in recipes/"]
    G -- "no, generations left" --> S1
    G -- "no" --> STOP["Exit 2, lessons saved"]
```

Stage details: [five_stage_workflow.md](../agentrig/references/five_stage_workflow.md).

Procedural path (needs a text model: hosted or local llama.cpp):

```bash
python3 verify/improve/blueprint_scaffold.py \
  --name "Medusa Head" \
  --brief "Classical bronze bust with coiled snakes" \
  --no-hybrid-front \
  --out recipes/medusa_head/v1
```

Neural path on CPU (TripoSR, with your own reference image):

```bash
bash verify/improve/setup_triposr.sh
python3 verify/improve/local_gen3d.py --probe
python3 verify/improve/blueprint_scaffold.py \
  --name "Medusa Head" \
  --reference-image path/to/reference.png \
  --hybrid-front --front-sculpt-mode full_asset \
  --out recipes/medusa_head/v1
```

To generate only a mesh: `python3 verify/improve/local_gen3d.py --reference-image path/to/reference.png --backend triposr --out out/mesh.glb`.

Scaffold exit codes: 0 done, 2 below the quality floor, 1 other failure. Without
`--reference-image` a reference is fetched from the internet or NIM; `--no-auto-reference` disables it.

## c. Improve loop

```mermaid
flowchart TD
    B["Score base recipe"] --> V["Generate and score variants"]
    V --> V2{"More rounds?"}
    V2 -- "yes" --> V
    V2 -- "no" --> W["Best variant"]
    W --> CF["Re-score base and winner, sampled, 3 times each"]
    CF --> M{"Gain above noise margin and floor met?"}
    M -- "yes" --> P["Promoted"]
    M -- "no" --> K{"Confirmed and better than base?"}
    K -- "yes" --> CK["Checkpoint"]
    K -- "no" --> BASE["Keep base"]
```

```bash
python3 verify/improve/run_improve.py \
  --recipe oak_tree/v1 --rounds 1 --max-variants 2 --workers 1 \
  --skill-state skills/state.yml \
  --workdir improve-run --publish improve-out
```

`--workers` defaults to 0: one worker with a local judge, three with a hosted one. The report shows where
the time went and lists questions that nothing passed. To measure a machine or replay old reports:

```bash
python3 verify/improve/measure_baseline.py gate --recipe oak_tree/v1 --repeats 2
python3 verify/improve/measure_baseline.py replay improve-out
```

Needs a judge. Set `AGENTRIG_CONFIRM_RUNS` to change the repeat count. The run writes
`improve-out/oak_tree_v1/report.json` and does not edit `recipes/`; CI does that with
`sync_readme_assets.py`. Exit codes: 0 something promoted, 4 nothing beat base, 2 no usable judge,
1 error. Rules: [Judging and promotion](system-design.md#judging-and-promotion).

## d. CI job graph

Source: [agentrig.yml](../../.github/workflows/agentrig.yml). Triggers: push to `main`, pull request,
manual dispatch.

```mermaid
flowchart LR
    CH["changes"]
    K["agentrig-kit"]
    D["discover-recipes"]
    DP["docker-publish"]
    OS["agentos-kernel"]
    VT["verifier-tests"]
    EO["external-oracle"]
    WQ["warm-qwen-cache"]
    SR["scaffold-recipe"]
    RG["recipe-gate"]
    EN["blender-import, godot-import, three-js-import"]
    IL["improve-loop"]
    IP["improve-promote"]
    SL["skill-loop"]

    CH --> OS
    CH --> DP
    CH --> WQ
    CH --> EO
    CH --> RG
    CH --> EN
    K --> VT
    K --> EO
    K --> SR
    K --> RG
    K --> EN
    K --> IL
    K --> IP
    K --> SL
    D --> SR
    D --> RG
    D --> EN
    D --> IL
    D --> IP
    D --> SL
    DP --> WQ
    DP --> SR
    DP --> RG
    DP --> EN
    DP --> IL
    DP --> SL
    WQ --> SR
    WQ --> IL
    WQ --> SL
    SR --> RG
    SR --> EN
    SR --> IL
    SR --> IP
    SR --> SL
    RG --> IL
    VT --> IP
    IL --> IP
    IP --> SL
```

- Push runs skip path-gated jobs when nothing relevant changed.
- `improve-loop` runs on same-repository pull requests and manual dispatch, one runner per recipe.
- `skill-loop` runs on manual dispatch only.

Promotion gate and checkpoint path in `improve-promote`:

```mermaid
flowchart TD
    VT{"verifier-tests passed?"} -- "no" --> X["Job skipped"]
    VT -- "yes" --> Q{"Scaffolded asset: judge PASS and at least 50?"}
    Q -- "yes, or nothing scaffolded" --> RG["Re-gate changed manifests"]
    RG --> PR["PR into main, or push to the PR branch"]
    Q -- "no" --> WIP["Push wip branch"]
    WIP --> L["Commit lessons, then fail the job"]
    WIP -. "next dispatch resumes" .-> SC["scaffold-recipe"]
```

The checkpoint branch is `wip/<kind>-<ver>`. It holds the confirmed checkpoint variant, or the raw
scaffold the first time. Set the `rescaffold` input to ignore it. With `dry_run`, nothing is pushed.

Other workflows: [ci.yml](../../.github/workflows/ci.yml) (Rust tests and Python compile check),
[release.yml](../../.github/workflows/release.yml) (kit binaries on `v*` tags).

## e. Skill evolution loop

```mermaid
flowchart TD
    L["Load skills/state.yml from skill/auto"] --> P["Merge improve-loop reports"]
    P --> B["Graduation benchmark (optional)"]
    B --> S["Update state"]
    S --> G{"Skill document edit passes A/B gate?"}
    G -- "yes" --> W["Write SKILL.md"]
    G -- "no" --> R["Keep previous text"]
    W --> C["Commit to skill/auto, open PR"]
    R --> C
```

```bash
python3 verify/improve/run_skill_cycle.py \
  --state skills/state.yml --lessons lessons.txt \
  --reuse-packs improve-out --reuse-only \
  --skip-benchmark --dry-run

python3 verify/improve/skill_eval.py eval \
  --skill docs/agentrig/SKILL.md --evals docs/agentrig/evals/evals.json
```

`--dry-run` stops git commits and skill-document sync; the state file is still written. To fold
reports into the state directly:
`python3 verify/improve/skill_state.py --evolve-from improve-out --state skills/state.yml --sync-skill-doc`.

## f. Movie workflow

```mermaid
flowchart LR
    PL["plan-scene"] --> A["prep-actors"]
    PL --> E["prep-environment"]
    PL --> AU["prep-audio"]
    A --> G["generate-movie"]
    E --> G
    AU --> G
    PL --> G
    G --> EV["Evolve video skill, PR from skill/video-auto"]
```

CI: **Actions, AgentRig Movie, Run workflow**
([agentrig-movie.yml](../../.github/workflows/agentrig-movie.yml)).

Local, without an LLM:

```bash
# Quick check: CPU demo, still frames only
python3 verify/video/run_video.py --demo 2d_explainer --diagnostic-only --outdir out/agentrig_video

# Full pipeline from a prompt
python3 verify/video/plan_movie.py \
  --prompt "A golden knight crosses a forest and salutes." \
  --mode 3d_storyboard --duration 8 --scale 0.5 --workers 2 \
  --provider-mode deterministic --outdir out/movie
```

A full MP4 needs `ffmpeg`; browser rendering needs the `verify/web` Node packages and Chromium.
`run_video.py` exits 0 on PASS, else 1. `plan_movie.py` also exits 1 if a full render produced no
`output.mp4`.
