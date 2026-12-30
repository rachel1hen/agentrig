# Modular design for low-end CPUs

Status: **steps 1 and 2 built, not yet run on CI; the rest is a proposal.** 2026-12-30, revised the same day after a [two-sided debate](#debate-outcome). Builds on [system-design.md](system-design.md).

## Summary in 15 lines

1. **Constraint:** everything must run on an Intel i3 or low-end i5, CPU only, with no GPU.
2. **Test machine:** GitHub's free runner (4 vCPU, 16 GB RAM) stands in for it; a real laptop may be slower.
3. **Idea:** three modules: Knowledge first, then Critical logic, then Reasoning (the AI model) last.
4. **Why:** in the run we measured, most of the time went to the local vision model.
5. **Limit:** a CPU cannot give more than 100%. The gain comes from skipping work, not from splitting it.
6. **Benefit, speed:** hopeless re-scores stop early, with no change to any promotion result.
7. **Benefit, memory:** only one large AI model is loaded at a time, and none when it is not needed.
8. **Benefit, reliability:** fixed rules give the same answer every time; a model may not.
9. **Benefit, learning:** a lesson is kept only if it proves useful, so bad notes do not spread.
10. **Benefit, scale:** free GitHub runners can test variants in parallel. This saves waiting, not CPU work.
11. **Disk:** 200-400 GB is far more than needed. It adds room, not speed, because the CPU is the limit.
12. **Expected gain, built now:** 1.1x to 1.3x on the measured run, with the same result (estimate).
13. **With one round instead of two:** 1.4x to 1.8x, but it can miss a better variant (estimate).
14. **Long-term goal:** 4x more correct assets per CPU-hour. Nothing measured so far supports it.
15. **Decision:** make the small changes first. Build the router only if it removes 30% more model calls.

## Problem

Time in the `wizard/v1` improve loop, GitHub Actions run #400 (x86-64, CPU only, local 4B vision model
on 2 threads):

| Part | Time | Result |
|---|---|---|
| Start-up, structural check of the base, and about 1.5 min choosing and probing the judge | 4.0 min | Mostly needed |
| Judge the base | 2.5 min | Needed |
| Round 1, four variants | 12.0 min | Three tied, one INCONCLUSIVE |
| Round 2, two variants | 6.9 min | Same score again |
| Confirmation, three pairs of re-scores | 8.7 min | Gain 0.0, not promoted |
| **Total** | **34 min** | Base kept |

Every judged variant, and the base, failed the same question. Text proposals came from cloud models in
seconds; running those locally as well would add to the total. This is one run of one recipe, so the
baseline has to be widened in step 1. A real i3 or i5 has not been measured.

## Goals and non-goals

Goals: fewer model calls per correct asset; a core path that needs no model or network; no weaker
promotion rules.

Non-goals: training or fine-tuning a model on the laptop; splitting one model across machines; running
several models at once; replacing the current scripts in one step.

## Budget for the target machine

| | GitHub free runner, public repository | Target laptop |
|---|---|---|
| CPU | 4 vCPU; `llama-server` chose 2 threads | i3 or low-end i5, assumed 2 physical cores |
| RAM | 16 GB | Plan for 8 GB |
| Disk | 14 GB guaranteed; 85 GB was free in run #400 | 200-400 GB |

Runner figures: [GitHub docs](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).
The runner is a server VM that does not slow down from heat, so it is a stand-in for CPU class, not a
measurement of a laptop. A private repository gets 2 vCPU and 8 GB.

Disk use is small: the vision model download is 2.7 GB. Cap stored answers and renders at 20 GB and delete
the oldest first.

**The rules below are targets to check in step 1, not measurements.**

| Resource | Rule |
|---|---|
| AI models in memory | At most one. Stop the server when Reasoning is idle |
| Model threads | Physical cores only, as [`start_llamacpp.sh`](../../verify/improve/start_llamacpp.sh) already does |
| Heavy work in parallel | One at a time: do not render while the model runs |
| Improve-loop workers | 1. Today 3 workers queue for a server that handles one request at a time |
| Total memory | Below 6 GB, leaving room for the operating system |
| Core path without a model | Below 1 GB (602 MB measured for `oak_tree/v1`) |

## Design

```mermaid
flowchart TD
    T["Task: propose, judge or decide"] --> R["Router"]
    R --> K{"Knowledge: exact answer stored?"}
    K -- "yes" --> A["Answer, with its source"]
    K -- "no" --> L{"Logic: can a rule decide?"}
    L -- "yes" --> A
    L -- "no" --> B{"Call budget left?"}
    B -- "yes" --> M["Reasoning: one model call"]
    B -- "no" --> N["INCONCLUSIVE: never a pass"]
    M --> V["Logic validates the reply"]
    V -- "valid" --> A
    V -- "invalid" --> B
    A --> S["Record the result and its cost"]
```

| Module | Owns | Built from | New work |
|---|---|---|---|
| **Knowledge** | Lessons, recipes, stored judge answers | [`skill_state.py`](../../verify/improve/skill_state.py), [`skills/state.yml`](../../skills/state.yml), [`recipes/`](../../recipes/) | Answer store; relevance ranking; lesson value |
| **Critical logic** | Geometry, gates, scores, promotion, stop rules | [`agentrig-kit`](../../kit/agentrig-kit/), [`run_pipeline.py`](../../verify/run_pipeline.py), scoring in [`run_improve.py`](../../verify/improve/run_improve.py) | Router; early-stop rules |
| **Reasoning** | Proposals, visual judgement | [`providers.py`](../../verify/improve/providers.py), [`judge_vision.py`](../../verify/judge_vision.py), [`cloud_local_handoff.py`](../../verify/improve/cloud_local_handoff.py) | Call budget; load on demand |

The modules are Python packages in one process, not services. Separate services would each use memory
and add failure cases, with no speed gain on two cores. Only the model server and sandboxed code stay
separate, as today.

### Knowledge

**Answer store.** Reuse a judge answer only when everything that could change it is identical. The key
is a SHA-256 of: image bytes, full prompt, model file, llama.cpp version, sampling settings and judge code
version.

- Only complete, valid answers are stored. INCONCLUSIVE is not.
- Confirmation re-scores never read the store: a copied answer is not a new measurement.
- It would have saved nothing on run #400. On CI it also has to be kept between runners.
- It helps when the same image is judged again, such as an unchanged base in a later run. It does not
  help new variants, whose images differ. If renders are not byte-identical between runs, the hit rate
  will be near zero, so step 1 measures that first.

**Relevant lessons.** `lessons_text()` filters by asset type and then takes the latest 40. Replace that
with the 5 best matches by shared words and part names. No embedding model is needed at this size.

**Lesson value.** For each lesson, record how often it was used and whether the result improved. Test
new lessons with and without the lesson on the same task. Remove those that show no benefit after a set
number of trials. Differences from one reference photo stay with that recipe.

### Critical logic: stop rules

| Rule | Stop when | Effect on run #400 |
|---|---|---|
| Free checks first (**built**) | A check that needs no model already rejects the winner | Skips all re-scoring (8.7 min) if the rule still applies; see below |
| Hopeless confirmation (**built**) | With 3 pairs planned, the gain after 2 is zero or negative | Skips the last pair (about 2.9 min) if the winner is re-scored |
| Tied round | **Every** variant got a verdict, all are within the quality margin, and all fail the same questions | **None:** one variant was INCONCLUSIVE, so round 2 still runs |
| Suspect question (**built**) | The base and every variant fail the same question | No time saved; warns a person that the question may be wrong |

**Free checks first.** In run #400 an existing rule rejected the winner as nearly identical to the base, but
only after the re-scoring. It now runs before. That rule also had a bug: it read the colour difference under
the wrong name and always saw 0. This is fixed, and the `wizard` winner is borderline under the corrected
rule (colour difference about 0.8, limit 0.8), so it may now be re-scored. Both cases are in the table below.

**The confirmation rule cannot change a result.** Let X be how far the third pair's difference lies above
the average difference of the first two. If the gain after two pairs is at most 0, the final gain is at most
X/3. The spread that X creates raises the required margin to at least 0.50X, which is larger. This holds for
`confirm_gain()` with exactly 3 pairs; other repeat counts need their own check.

The tied-round rule can miss a winner, because round 2 uses the decider's feedback from round 1. It stays
off until past runs have been replayed. `--rounds 1` gives the larger saving with the same risk.

Stop rules can only reject. A promotion still needs all confirmation pairs, a judge PASS where the gate
requires it, and every structural check.

### Estimated time for run #400

| Setup | Keep round 2 | `--rounds 1` |
|---|---|---|
| Today | 34 min | 27 min |
| Step 2, winner rejected by a free check | 25 min (1.3x) | 19 min (1.8x) |
| Step 2, winner re-scored | 31 min (1.1x) | 24 min (1.4x) |
| Variants on separate GitHub runners as well | not estimated | not estimated |

These are sums from one log, not measurements, and leave out the effect of using one worker, which is
unknown: it removes queueing, but export and judging no longer overlap. Separate runners use more total CPU
time, so they do not improve assets per CPU-hour.

### Reasoning

- One request at a time, with a fixed call budget per task.
- Replies are limited to a schema and checked by Logic before use.
- With the budget spent or no model available, the result is INCONCLUSIVE, never a pass.
- Cloud use stays optional. Model-written code still runs only in the sandbox.

### Distribution

Send whole variants to other machines: each builds, renders and judges one, then returns
`report.json` and the images. The main machine checks the files again and makes the decision.

- Scores from different machines have not been shown to be comparable. Judge both halves of each
  confirmation pair on the same runner, pin one container image, and test agreement first.
- All variants must use the same model file and settings.
- A worker needs no API keys. Its files are untrusted input.
- CI already runs one job per recipe. One job per variant is new work.

## Baseline (step 1)

Reports of four earlier CI runs, replayed with `measure_baseline.py replay`. All used the local 4B judge.

| Run | Recipe | Job time | Variants tried | Result |
|---|---|---|---|---|
| 52494189333 | `medussa_head/v1` | 19 min | 0 | Base kept |
| 52516901296 | `medussa_head/v1` | 17 min | 0 | Base kept |
| 52576899332 | `oak_tree/v1` | 39 min | 3, all worse | Base kept |
| 52737282940 (#400) | `wizard/v1` | 35 min | 6, one without a verdict | Base kept |

- **No run promoted anything**, so assets per CPU-hour is zero and the stop rules cannot yet be tested for
  missed winners. The next priority is variants that are really different, not only faster runs.
- `not_a_mechanical_part` failed for the base in two recipes and for every judged `wizard` variant, which
  points to the question or the judge. It has been reworded.
- Two exports of the same recipe on one Mac: `wizard/v1` files and renders are byte-identical;
  `oak_tree/v1` files differ, and its renders differ by up to 20 of 255 in a few pixels. An answer store
  keyed on image bytes would miss for `oak_tree`.

- **The judge did not separate the `wizard` variants.** All five judged variants got the same craft (95),
  looks (8), outline (100) and reference (85) scores, although one differs clearly in colour (5.7) from the
  base. A faster judge would not fix that.

New runs write a `perf` section to `report.json` with time, model calls, waiting and memory per stage.

## Measuring success

Main measure: **correct assets per CPU-hour**, where correct means promoted under today's rules.
Also record per module: wall time, CPU time, peak memory, model calls, store hit rate, early stops and
missed winners. Repeat final measurements on a real i3 or i5.

## Build order

| Step | Work | Continue only if |
|---|---|---|
| 1. Measure (**built**) | Log time, memory, queue time and calls; test whether renders are byte-identical | We have a baseline for at least 3 recipes |
| 2. Small changes (**built**) | Free checks first, confirmation rule, one worker for a local judge, suspect-question warning | Same winners as before |
| 3. Better knowledge | Relevance ranking and lesson value | Results improve against the latest-40 method |
| 4. Distribute | One GitHub job per variant | Scores agree across runners and total time falls |
| 5. Router and answer store | One entry point: Knowledge, Logic, Reasoning | See below |

**Build step 5 only if** logs from at least 3 recipes show it would remove at least 30% of the model calls
left after step 2, with the same winners.

Each step is a separate pull request behind a setting, so it can be turned off.

## Risks

| Risk | Response |
|---|---|
| Stopping early misses a better variant | Replay past runs; keep a setting for full runs |
| A stored answer is wrong or out of date | Strict key; answers can be deleted; confirmation never uses the store |
| Bad lessons spread | Test before keeping; remove those without benefit |
| The 4B model is too slow or too large for the laptop | Core path works without it; leave judging to CI |
| The router adds complexity for little gain | Built last, and only if it passes its own test |

## Alternatives considered

- **Three models, one per module:** more memory, and they compete for the same cores.
- **One model split across laptops:** network delay on every step is likely to cancel the gain.
- **A smaller vision model only:** faster, but more judge mistakes. Worth testing once human labels exist.
- **Everything in the cloud:** fast, but breaks the offline and low-cost goals.

## Debate outcome

Two Sonnet subagents argued for and against this design from the same facts, then answered each other.
The maintainer's assistant (Opus) checked the main claims against the code and log.

| Question | Outcome |
|---|---|
| Does the router save time? | No measured saving; both sides agree. Moved to last |
| Are the three modules useful? | Yes, as clear ownership of code. Not as a speed feature |
| Was the first estimate of 1.4x right? | Only with one round. The tied-round rule would not have fired |
| Is stopping confirmation early safe? | Yes, proven for 3 pairs |
| Does a 200-400 GB disk add speed? | No. It gives room for models and stored results |
| Do free GitHub runners help? | Yes for waiting time, once scores are shown to agree across machines |

## Open questions

1. Which real i3 or i5 laptop can confirm the runner figures, and does it have 8 or 16 GB of RAM?
2. Is an overnight run acceptable, or must a result arrive within a set time?
3. Who labels a small set of images, so judge accuracy can be measured?
