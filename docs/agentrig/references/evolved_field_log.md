# AgentRig Evolved Field Log (Full Archive)

- Run: `16`

## Learned 3D Morphological Priors (Extracted From Generated GLBs)

| Subject | Archetype | Bounds (X×Y×Z m) | Swatches | Rough / Metal | Quality | TripoSR Profile |
|---|---|---|---|---|---|---|
| `Goblin` | `biped` | 0.57×0.62×1.00 | #5c5d49, #444335, #6b6f50 | 0.58 / 0.03 | 91.5/100 | fg=0.85, mc=256 |
| `Wizard` | `biped` | 0.48×0.77×1.02 | #cfced0, #4f6ca1, #4b75b5 | 0.58 / 0.03 | 91.5/100 | fg=0.85, mc=256 |
| `Oak Tree` | `tree` | 4.81×4.49×3.10 | #58442c, #4a3e27, #4f4428 | 0.72 / 0.04 | 91.0/100 | fg=0.85, mc=256 |
| `Unicorn` | `quadruped` | 0.70×1.07×0.94 | #926caa, #895ea4, #b37da6 | 0.58 / 0.03 | 89.5/100 | fg=0.85, mc=256 |

## All Distilled Lessons
- engine rejected the script: eval failed rc=1: error: pack_clips(): 3D clip 'idle' not found
- godot measurement produced nothing — check the glb exports
- engine rejected the script: eval failed rc=1: error: expected 3-tuple (x,y,z), got Str("stone")
- engine rejected the script: eval failed rc=1: error: part_box() requires name
- engine rejected the script: eval failed rc=3: error: failed to read mesh.glb: No such file or directory
- engine rejected the script: eval failed rc=1: error: animate() requires a rig input
- vision judge: castle_silhouette expected 'yes', got 'no'
- vision judge: spires expected 'yes', got 'no'
- vision judge: detail expected 'yes', got 'no'
- vision judge: interior_room expected 'yes', got 'no'
- no walkable doorway connecting exterior to a >=3m interior room
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: parts[0]: missing field `primitive` at line 61 column 3
- engine rejected the script: agentrig-kit sculpt failed rc=1: agentrig-kit error: invalid YAML blueprint: materials: invalid type: sequence, expected a map at line 14 column 1
- [unicorn/v1 neural_sculpt_bounds] missing for 100/100: visibly misaligned/distorted; part 'neural_sculpt_bounds' failed visual check -> Refine 'neural_sculpt_bounds' proportions
