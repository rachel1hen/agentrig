# AgentRig Documentation & Verification Layer

This folder holds the open AgentRig authoring skill (`SKILL.md`), reference guides (`references/`), and Open Agent Skills behavioral evals (`evals/evals.json`).

## How AgentRig Works (`direct_mesh` + `agentrig-kit`)

- **No BoneDry runtime dependency:** All new assets run with `pipeline_mode: direct_mesh` (`verify/run_pipeline.py`), compiling YAML/JSON blueprints directly through the standalone Rust binary [`kit/agentrig-kit`](../../kit/agentrig-kit/) (`sculpt`, `critic`, `schema`) and exporting `.glb`, `.godot.glb`, `.unity.glb`, `.ue.glb`, `.godot.tscn`, `.ue.usda`, and `.contact.png` without invoking BoneDry.
- **Universal Micro-Zone Assembly & Default 8k Smooth Detail:** [`verify/improve/assembly_line.py`](../../verify/improve/assembly_line.py) decomposes any asset archetype (characters, quadrupeds, botanical trees, vehicles, craft, architecture, or generic props) into Stage-1 landmark-bounded spatial zones, welding verified stations onto sockets at default `8000` triangles (`poly_budget: 8k`, `lowpoly` opt-in).
- **Local GPU/CPU Tooling:** [`verify/improve/local_gen3d.py`](../../verify/improve/local_gen3d.py) detects local GPU generators (`TRELLIS.2`, `Hunyuan3D 2.1`, `Step1X-3D`, `InstantMesh`, `TripoSR`, `MeshAnything`) or falls back cleanly to `agentrig-kit` + headless Blender (`verify/blender_asset_pipeline.py`).

## Key Paths

| Path | Role |
|---|---|
| `docs/agentrig/SKILL.md` | Distilled agent skill (mirrored to `.claude/skills/agentrig/SKILL.md`) |
| `docs/agentrig/references/` | Deep-dive references for the 5-stage workflow, sculpting/Euler laws, and local 3D + evals |
| `docs/agentrig/evals/evals.json` | Isolated behavioral skill benchmarks & `/hillclimb` guard |
| `recipes/` | Versioned asset packs (rolling 3-version buffer starting from `oak_tree/v1`) and `registry.yml` |

## Running Verification

```bash
python3 verify/run_pipeline.py --manifest recipes/oak_tree/v1/manifest.yml --outdir out/oak_tree_v1
python3 verify/improve/skill_eval.py --self-test
```

Exit codes for `run_pipeline.py`: `0` pass, `1` fail, `2` judge inconclusive, `3` skipped.
