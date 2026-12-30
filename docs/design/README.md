# Design docs

| File | Contents |
|---|---|
| [system-design.md](system-design.md) | Purpose, hardware target, components, data files, trust boundaries, judging and promotion rules, limits |
| [workflow.md](workflow.md) | Local happy path, asset creation, improve loop, CI job graph, skill loop, movie pipeline |
| [modular-low-cpu-design.md](modular-low-cpu-design.md) | Knowledge, Logic and Reasoning modules for i3/i5 laptops. Steps 1 and 2 are built |

Where these pages and the code disagree, the code wins.

[../architecture.md](../architecture.md) describes BoneDry, an engine this repository has since removed
([`verify/run_pipeline.py`](../../verify/run_pipeline.py) now has only the `direct_mesh` path). It is kept
as history. Do not read it as the current design. BoneDry names that survive in code, such as the
`BONEDRY_BLENDER` variable, are leftovers.

Related: [../AGENT_MAP.md](../AGENT_MAP.md) (generated code map), [../../README.md](../../README.md),
[../../CHANGELOG.md](../../CHANGELOG.md).
