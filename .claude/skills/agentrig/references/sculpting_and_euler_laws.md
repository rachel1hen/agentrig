# AgentRig Reference — Sculpting Primitives, Euler XYZ Direction Laws & Engine Traps

## Local Axis & Euler XYZ Orientation Table
Every cylindrical/tapered primitive (`capsule`, `cylinder`, `cone`, `lathe`, `loft`) is built along its **local `+Z` axis**. Rotate explicitly in `[rx, ry, rz]` degrees:

| Desired World Direction | `rot` (deg, XYZ) | Typical Part |
|---|---|---|
| Straight UP (`+Z`) | `[0.0, 0.0, 0.0]` | Torso, upright legs, pillars, bottles |
| Forward (`+X`) | `[0.0, 90.0, 0.0]` | Quadruped spine, snout, rifle barrel |
| Backward (`-X`) | `[0.0, -90.0, 0.0]` | Tail extending backward, swept plume |
| Left (`+Y`) | `[-90.0, 0.0, 0.0]` | Left outstretched arm or left wing spar (`_L` with `mirror_y: true`) |
| Right (`-Y`) | `[90.0, 0.0, 0.0]` | Right-only asymmetric prop |
| Angled Left-Up (45 deg) | `[-45.0, 0.0, 0.0]` | Raised wing spar or raised arm |
| Angled Back-Down | `[0.0, -125.0, 0.0]` | Drooping quadruped tail |

## Primitive Craft Rules
1. **No Raw Box Blobs:** Use `loft` (multi-station elliptical cross-sections) for torsos, snouts, and limbs; `bevel_box` for chamfered armor/furniture; `lathe` for helmets, goblets, wheels, and shields; `sweep` for curved horns, tails, and straps.
2. **Symmetry Hygiene:** Place paired left parts at `at[1] > 0` with `name` ending `_L` and `mirror_y: true`. Never emit both `_L` (mirrored) and `_R` (explicit). Never set `mirror_y: true` on midline (`y = 0`) parts.
3. **Ground Contact (`Z = 0`):** Bottom-most foot/hoof/wheel/base vertices must sit cleanly at `ground_z = 0.0` (tolerance `±0.015m`).
4. **Socket Clearance:** Attach held props to positive `+Z_local` limb tail sockets so wrists/hands wrap the grip instead of floating.

## Rust Companion (`agentrig-kit`) Commands
- `agentrig-kit sculpt <blueprint.yml> --out mesh.glb` — deterministic PBR sculpted GLB.
- `agentrig-kit critic <blueprint.yml>` — fast geometric & connectivity audit (floating parts, symmetry, ground clearance, degenerate triangles).
- `agentrig-kit graft --rig rig.glb --mesh mesh.glb --out final.glb` — transfers BoneDry rig/clips onto high-detail sculpted meshes.

## NVIDIA NIM & Critical Engine Traps
- See `NIM_GUIDE.md` for NVIDIA NIM model routing, rate-limit backoff, and local CPU llama.cpp fallback (`verify/improve/providers.yml`).
- Never emit raw `window.alert`, `subprocess` in mesh scripts, or commented-out BoneDry operators (`// skeleton()`) to spoof verification.
- Keep `crates/` untouched; all tooling lives under `verify/`, `docs/`, and `skills/`.
