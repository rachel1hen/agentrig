# Self-sustaining CI improve loop — design

> Companion to the 2026-12-09 v2-pack work (PR #3, merged). The packs were proved
> by probes and hand-authoring; this is the loop that keeps proving and improving
> them without a human in the middle and without burning the owner's CPU.

**Goal:** one CI job per recipe that runs
`code → generate variants → strict eval → render → judge → rank → publish best`,
so every push proposes improvements and hands back the best one plus a ranked
report — with nothing written back to git.

**Owner's terms (2026-12-09):** all processing on CI, never the laptop; NVIDIA
models for both the AI and the judge; llama.cpp + vision-capable Ollama models as
fallback *for the judge only* (it needs vision); for the other steps, switch
models or retry; publish the best variant's exports plus a ranked report; scope =
biped/v2 and quadruped/v2 only, v1 stays the minimal reference.

## Architecture

```
recipes/<kind>/v2/  ──┐
                      ├─► variants (grid from improve.yml + NVIDIA text rewrite)
                      │
   providers.yml ─────┴─► judge chain, chosen per run by the canary
```

Three cooperating pieces in `verify/improve/`, each independently testable:

| Module | Responsibility |
|---|---|
| `providers.py` | Load `providers.yml`, health-check each provider with the manifest's **canary**, return the first that answers it correctly |
| `sweep.py` | Expand the declared axes in `recipes/<kind>/v2/improve.yml` into concrete variant `.bd` files by explicit substitutions |
| `rewrite.py` | Ask an NVIDIA text model for a better `.bd`, with model rotation, transport retry, and one repair retry that feeds the engine's lint error back |
| `decide.py` | Ask an NVIDIA **reasoning** model (Nemotron) to triage variants and explain the winner — advisory only |
| `run_improve.py` | The loop: generate → `run_pipeline.py` (strict eval + structural gate) → contact sheet → judge → score → next round → rank → publish |

`run_improve.py` does **not** re-implement export or validation. It calls
`verify/run_pipeline.py --no-judge` exactly as `recipe-gate` does, so every
variant faces the identical gate the shipped pack passed. The panel render and
the eight engine exports come out of that one call.

## The judge provider chain

`verify/improve/providers.yml` declares ordered providers behind one
OpenAI-compatible chat interface:

1. **NVIDIA NIM** — `nvidia/nemotron-3.5-super-vl-120b-a12b`, the cloud path the
   recipe gate uses today, `chat_template_kwargs: {thinking: false}`.
2. **llama.cpp** — `llama-server` started by the CI job on the runner itself
   (CPU, no key), serving a small VLM: **Qwen2-VL-2B-Instruct**, Q4 gguf + the
   Qwen2 mmproj, both version-pinned in `providers.yml`.
3. **Ollama vision** — `http://127.0.0.1:11434/v1`, model auto-discovered from
   Ollama's `/api/tags` (any vision-capable pull: `qwen2.5vl`, `llama3.2-vision`,
   `granite3-vision`, `moondream`). CI runners have no Ollama, so this rung
   serves laptop runs and self-hosted runners. The owner has Ollama installed
   (not serving during design) — the provider is declared regardless; a declared
   provider that is down is skipped, never fatal.

**The canary selects the provider.** Every manifest already carries
`judge_canary` with an expected answer that is false for the real subject.
Before judging, the loop asks each provider the canary in order and takes the
first one that answers it correctly. A provider that fails the canary is
skipped — the canary is a health check in addition to a rubber-stamp check. If
no provider passes, the judge is recorded `INCONCLUSIVE` and the loop continues
advisory-only, which is exactly today's behaviour. **A failing fallback model can
never turn the job red.**

## The Nemotron decider

A third NVIDIA slot, a *reasoning* model, doing what numeric ranking cannot:

- **Triage:** given each variant's judge mismatches and structural numbers,
  decide keep/discard and state the single change most worth trying next round.
- **Final read:** one paragraph explaining why the winner won, written into the
  report for the human who promotes it.

Advisory by construction: the report's ordering always comes from the numeric
score, the decider's rationale is attached to it, and an unreachable decider
degrades to ranking by score with the gap recorded.

## Bounds

- ≤ 8 variants per recipe per round; ≤ 3 rounds, stopping early when the decider
  says no variant improved.
- A variant that fails `--strict --deny-warnings` or the structural gate never
  reaches the judge — the frozen-walk class of bug cannot win on aesthetics.
- One repair retry per variant, and only for variants the sweep generated (LLM
  rewrites already carry their own retry budget).
- Total judge questions per run ≤ 6 variants × 8 questions × 3 rounds ≈ 144;
  the loop prints its spend so the owner sees the cost of a run.

## Output

Artifact `agentrig-improve-<recipe>` containing:

- the winning variant's eight exports in their engine-native formats,
- its contact sheet,
- `report.json` + `report.md` ranking every variant (score, judge mismatches,
  structural numbers, provider used, decider rationale),
- every rejected variant's lint error, so a failure is diagnosable after the
  artifact's logs are gone.

## Trigger and cost

`improve-loop` runs on `pull_request` and `workflow_dispatch`, **not** on pushes
to `main`: a merge must not spend the owner's API quota. `recipe-gate` is
untouched — the loop is additive and can be disabled by skipping the job without
weakening the merge gate.