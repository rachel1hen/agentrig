# AgentRig Evolved Field Log (Full Archive)

- Run: `17`

## Learned 3D Morphological Priors (Extracted From Generated GLBs)

| Subject | Archetype | Bounds (X×Y×Z m) | Swatches | Rough / Metal | Quality | TripoSR Profile |
|---|---|---|---|---|---|---|
| `Goblin` | `biped` | 0.57×0.62×1.00 | #5c5d49, #444335, #6b6f50 | 0.58 / 0.03 | 91.5/100 | fg=0.85, mc=256 |
| `Wizard` | `biped` | 0.48×0.77×1.02 | #cfced0, #4f6ca1, #4b75b5 | 0.58 / 0.03 | 91.5/100 | fg=0.85, mc=256 |
| `Oak Tree` | `prop_creature` | 4.81×4.49×3.10 | #58442c, #4a3e27, #4f4428 | 0.72 / 0.04 | 91.0/100 | fg=0.85, mc=256 |
| `Unicorn` | `quadruped` | 0.70×1.07×0.94 | #926caa, #895ea4, #b37da6 | 0.58 / 0.03 | 89.5/100 | fg=0.85, mc=256 |

## Evolved Backend Routing Scorecard (UCB1 + EMA)

| Context (`arch:device`) | Backend | Runs | EMA Score | Best Score | Latency (ms) |
|---|---|---|---|---|---|
| `biped:cpu` | `agentrig_kit_reconstruct` | 2 | 100.00 | 100.0 | 252.4 |
| `biped:cpu` | `triposr` | 2 | 91.50 | 91.5 | 0.0 |
| `prop_creature:cpu` | `agentrig_kit_reconstruct` | 1 | 100.00 | 100.0 | 290.8 |
| `prop_creature:cpu` | `triposr` | 1 | 91.00 | 91.0 | 0.0 |
| `quadruped:cpu` | `agentrig_kit_reconstruct` | 1 | 100.00 | 100.0 | 287.1 |
| `quadruped:cpu` | `triposr` | 1 | 89.50 | 89.5 | 0.0 |

## <8B MCP Tool Telemetry & Auto-Tuned Hints

| Tool | Calls / OK | Latest Learned Hint | Canonical Example |
|---|---|---|---|
| `detect_local_compute` | 1 / 1 | — | `{}` |
| `distill_asset_to_skill` | 4 / 4 | — | `{"archetype": "biped", "glb_path": "recipes/wizard/v1/assets/neural_full.glb", "n` |
| `query_learned_skill` | 5 / 5 | Prefer canonical arg names (query->prompt); aliases auto-normalized. | `{"archetype": "biped", "prompt": "Wizard"}` |
| `scaffold_3d_asset` | 4 / 4 | — | `{"archetype": "biped", "prompt": "Battle-ready Wizard"}` |

## All Distilled Lessons
- engine rejected the script: eval failed rc=1: error: pack_clips(): 3D clip 'idle' not found
- godot measurement produced nothing — check the glb exports
- engine rejected the script: eval failed rc=1: error: expected 3-tuple (x,y,z), got Str("stone")
- engine rejected the script: eval failed rc=1: error: part_box() requires name
- engine rejected the script: eval failed rc=3: error: failed to read '/__w/agentrig/agentrig/improve-run/castle/castle_mesh.glb': No such file or directory (os error 2)
- engine rejected the script: eval failed rc=1: error: animate() requires a rig input
- vision judge: castle_silhouette expected 'yes', got 'no'
- vision judge: spires expected 'yes', got 'no'
- vision judge: detail expected 'yes', got 'no'
- vision judge: interior_room expected 'yes', got 'no'
- no walkable doorway connecting exterior to a >=3m interior room
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: parts[0]: missing field `primitive` at line 61 column 3
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: materials: invalid type: sequence, expected a map at line 14 column 1
- [unicorn/v1 neural_sculpt_bounds] missing for 100/100: visibly misaligned/distorted; part 'neural_sculpt_bounds' failed visual check -> Refine 'neural_sculpt_bounds' proportions, silhouette, or seam attachment
