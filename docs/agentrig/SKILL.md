---
name: agentrig
description: >-
  Produce verified, game-ready rigs and clip packs from BoneDry-Pipe scripts.
  Use when asked to create a character rig, animation clips, or an export for
  Godot/Unity/UE, or to check whether an existing export actually works.
---

# AgentRig

Agent-driven rig and clip-pack production on top of upstream's BoneDry engine.
Everything buildable and checkable runs in CI; the laptop only runs what CI
cannot (Blender import here, Unity import when a license exists).

## Reaching the engine

Prefer the compiled binary. If it is missing, build it or download the artifact:

```bash
gh run download <run-id> --repo rachel1hen/agentrig \
  -n agentrig-native-x86_64-pc-windows-msvc -D artifacts/win
mkdir -p target/release && cp artifacts/win/bonedry.exe target/release/
target/release/bonedry.exe spec --core      # language reference, ~485 tokens
target/release/bonedry.exe addons           # what exporters are compiled in
```

As an MCP server (verified working: 4 tools, `eval`/`inspect`/`tx`/`export`):

```json
{"mcpServers": {"agentrig": {"command": "target/release/bonedry.exe", "args": ["mcp"]}}}
```

A no-native fallback exists: `node npm/bin/bonedry.mjs` against the wasm artifact.

## What already exists — read this before authoring anything

`recipes/registry.yml` lists every recipe and the verified engine constraints.
The short version:

| Recipe | Type | Status |
|---|---|---|
| `biped/v1` | skinned humanoid, 5 clips | passing (1 armature, 1 skin) |
| `quadruped/v1` | rigid quadruped, 5 clips | passing (0 armatures — prop only) |

## Running a recipe through the whole gate

```bash
python verify/run_pipeline.py --manifest recipes/biped/v1/manifest.yml \
  --outdir out/biped --report out/biped.verdict.json
```

Exit codes: `0` pass, `1` fail, `2` judge inconclusive, `3` skipped (no engine
or no key). The chain is: strict eval → export every format → numpy structural
gate → **Blender import** → vision judge.

Verify the verifiers themselves:

```bash
python verify/test_glb_validate.py          # structural gate, good + 4 corruptions
python verify/judge_vision.py --manifest recipes/biped/v1/manifest.yml \
  --image out/biped/biped.contact.png --ask "Is this a human figure?"
```

## Adding a recipe

1. Copy `recipes/<kind>/v<next>/`, rename the `.bd` and `manifest.yml`.
2. Write the script; iterate with `target/release/bonedry.exe eval --strict
   --deny-warnings -e '<one clip>'` until strict lint is clean **per clip**.
   Lint failures are per-clip, so isolate the offending clip before editing.
3. Fill in `expect`, `exports`, and judge questions in the manifest.
4. Run the pipeline; every structural check and judge question must pass.

## Engine facts that will bite you

- `--strict` is not optional. `FLOOR_PENETRATION` kills the run; `FOOT_SLIDE`
  and `LDLJ_JERK_SPIKE` become fatal under `--deny-warnings`.
- `idle_breathe(amp=)` above 0.4 sinks a quadruped's front feet through the
  floor. 1.0 and 0.6 both fail.
- `hit_react` and `jump_arc` are biped operators. On `quadruped_rig` they fold
  the legs through the ground at every strength, and `jump_arc` slides the feet
  at 3.1 m/s.
- `--out` paths are resolved against the **script's** directory, not the CWD.
  Always pass absolute paths.
- `quadruped_rig` exports a rigid node hierarchy (15 meshes, no skin, no
  armature). `biped_rig` exports a real skinned rig. Choose based on what the
  consumer needs, and do not assume one fits both.
- Export extensions the addons advertise include `.glb`, `.godot.tscn`,
  `.godot.glb`, `.unity.glb`, `.ue.glb`, `.ue.usda`, `.usda`, `.png`, plus
  sidecars `.bonemap.tres` and `.ue_retarget_map.json`.
- The vision judge is advisory, not authoritative. It reports `INCONCLUSIVE`
  when its canary trips, and it has produced false negatives on motion that
  Blender confirmed. Never let it be the only gate.

## Known blocked: Unity import

Unity 6 batchmode exits 198 with "No valid Unity Editor license found" and the
entitlement server returns 404 for this account. So Unity import is a
one-command start for the owner, not something an agent can run. Blender is the
local import oracle of record.