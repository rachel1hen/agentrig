# Detailed v2 asset packs — design

Date: 2026-12-09
Owner decisions: new v2 packs alongside v1 (no v1 edits); authored assets where the
engine ships none (helmet, jacket, horse, saddle); all processing in CI; exports
must keep working in Unity, three.js, Godot, Unreal.

## Problem

The engine's built-in characters are primitives: `biped_rig("hero")` exports a
bare humanoid, `quadruped_rig("wolf")` a bare wolf. The owner wants packs that
look like game characters — a knight (helmet, jacket, sword, plus shield/cape/
hair from the engine's gamedev kit) and a horse (authored body, mane, tail,
saddle, ears) — while keeping this repo's layer thin: no engine code changes,
everything built and gated in CI.

Engine scope, measured 2026-12-09:

- `equip(...)` catalog: sword, greatsword, axe, staff, shield, rifle, custom part.
- Cloth: `cloth_cape`, `cloth_skirt`, `cloth_panel`, `cloth_hair` (materials
  include `mane`), `groom_curves`. No helmet, jacket, or armor operators.
- `quadruped_rig("wolf")` takes only a name: fixed wolf topology, 15 links.
- `quadruped_gait` looks links up **by exact name** (`pelvis`, `spine`, `chest`,
  `neck`, `head`, `tail_1`, `tail_2`, `thigh_FL`…`shin_BR`), not by tag, and
  hardcodes a stance reach of 0.22 m (trot) / 0.26 m (gallop).
- No operator parents one rig to another — a rider cannot mount the horse.

## Approach (approved)

Two new recipe packs, both authored inside the `.bd` language, both reusing the
engine's proven clip generators and every existing oracle.

### `recipes/biped/v2/` — knight

- Base rig: `biped_rig("hero", res=32, ...)` — the proven skinned rig (1 armature,
  1 skin, 16 bones). Same five clips as v1 (idle, walk, run, slash, hit_react) and
  the same HumanoidSM state machine, so pack comparisons stay apples-to-apples.
- Authored armor as `part_*` geometry mounted on bone sockets:
  - helmet — `part_cyl` dome + `part_poly` crest, on a `head` socket;
  - leather jerkin — torso `part_capsule` shell, on a `chest` socket;
  - pauldrons — two shelled capsules, on shoulder sockets.
- Engine kit: `equip("greatsword")` on a `forearm_R` socket, `equip("shield")` on
  the off-hand socket, `cloth_cape` cloak, `cloth_hair`.
- Trade-off accepted: armor shells ride the bones rigidly instead of bend-
  deforming. Correct for plate and leather at game distance, and it keeps the
  rig's real skinning.

### `recipes/quadruped/v2/` — horse

- Authored rigid assembly via `rig_from_parts` + `part_*` geometry: horse
  proportions (longer neck, longer legs, deeper chest, barrelled torso), hooves
  (`part_cyl`) instead of paws, `part_poly` ears.
- Links carry the **exact names the gait generator looks up** (`pelvis`, `spine`,
  `chest`, `neck`, `head`, `tail_1`, `tail_2`, `thigh_FL`…`shin_BR`) with a
  wolf-like parent topology (front legs off the chest, rear off the pelvis).
  Leg segment lengths stay within the generator's stance reach.
- Cloth `mane` on the neck, cloth tail + tuft; authored saddle (`part_box` +
  panels) on a spine socket.
- Clips: idle, trot, gallop, trot_alert, gallop_alert (with `look_at`), same
  state machine shape as v1, so gaits come from the shared generator.
- Trade-off accepted: export stays rigid (15+ parented meshes) exactly like the
  proven `quadruped/v1`, so every existing oracle already covers this
  representation.

### Manifests, registry, gates

- New manifests mirror v1's `expect` (clips_count, rig_mode: skinned / rigid) and
  export list.
- Judge questions are rewritten for the new renders: counts or clear presence
  claims only (the one provisioned model fails motion yes/no questions — see
  memory), plus canaries whose expected answer is false for the real subject.
- `recipes/registry.yml` gets both packs listed after v1 with notes.
- No CI changes: jobs discover manifests with
  `find recipes -mindepth 3 -maxdepth 3 -name manifest.yml`, so the v2 packs flow
  through the recipe gate and all four oracles automatically.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| `equip(<custom_part>)` reference syntax unknown | Step 1 is a probe script: author a part, socket it, equip it, eval. Confirm before authoring either pack |
| Cloth ops on a rigid quadruped unproven | Same probe covers mane/tail attachment to rigid links |
| Gait stance reach is hardcoded | Keep leg segments near the wolf's; verify via contact sheet + bone-sample gates, not vibes |
| New renders break judge questions | Questions are counts/presence; each pack carries a false-expected canary |
| Two more packs double per-recipe oracle minutes | Accepted: CI is free for public repos; the alternative (editing v1) loses the minimal reference packs |

## Out of scope

Rider character (follow-on: parented rider links inside the horse graph).
Skinned horse via `bind_skin` (follow-on experiment). Unity CI lane (blocked on
a licence). Any engine code change (standing rule).

## Rollout

1. Probe script against the local engine artifact: custom part authoring,
   socket + equip, cloth on a rigid quadruped, horse link names + a quick gait
   eval. Findings recorded in `recipes/registry.yml` constraints.
2. Author `biped/v2` pack + manifest, eval locally (engine binary only, no
   build), fix until structural gate passes.
3. Author `quadruped/v2` pack + manifest, same loop.
4. Registry entries; README/docs touch-ups.
5. Commit on `dev/agentrig-v2-packs`, PR, merge when all jobs are green.