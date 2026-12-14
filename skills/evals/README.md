# Skill evals

`evals.json` is the fixed test set for the AgentRig skill. It measures whether a
skill edit helps, and it blocks an edit that makes the skill worse.

## How a case works

Each case is an authoring prompt plus the facts the skill must put in the prompt
context of an authoring run:

- `must_include`: every term must appear (case-insensitive).
- `must_include_any`: at least one of these terms must appear.
- `must_exclude`: no term may appear.
- `known_gap: true`: the case is expected to fail today. It is the work to do,
  not a broken test.

The scorer renders the same context `rewrite.py` and `castle.py` build
(`skill_state.format_prompt_knowledge` + `lessons_text`), so a case fails only
when the skill really stops telling the authoring model that fact.

The scorer also passes the case prompt to `format_prompt_knowledge` as `query`.
Authoring runs do the same with the manifest id, brief and judge questions, so
the craft rules shown are the ones that match the asset and not just the newest
rules in the torso zone.

## Run it

```bash
python verify/improve/skill_eval.py --state skills/state.yml
```

Compare two skill versions and keep the candidate only if it does not regress:

```bash
python verify/improve/skill_eval.py --baseline skills/state.yml \
    --candidate /tmp/state.candidate.yml --hillclimb
```

`--hillclimb` writes the accepted state back to `--state`. The command exits `1`
when the candidate regresses.

## What a rejection does

1. The exact cases that regressed are listed.
2. The baseline lessons/rules that supplied the lost facts are restored, then the
   set is scored again. This is retraction: the new knowledge stays, the lost
   knowledge comes back.
3. If the set still regresses, the cross-asset knowledge (`lessons`,
   `part_craft_rules`, `skeleton_archetypes`) rolls back to the baseline.

Verdicts: `keep`, `keep_repaired`, `rolled_back`.

## Where it runs

- `run_skill_cycle.py` gates every pack and benchmark stage. Use
  `--no-eval-gate` to skip it.
- `skill_state.py --evolve-from ...` gates the `improve-promote` path before it
  saves `skills/state.yml`.
- `verify/test_skill_eval.py` tests the harness itself, with no API key.

`results.json` holds the latest run, including the Pareto frontier over
(pass rate, context size) candidates.
