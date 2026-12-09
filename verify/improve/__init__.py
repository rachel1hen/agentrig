"""The AgentRig self-improving CI loop: variant sweep, vision judge, ranking.

Nothing here re-implements the gate. Export and structural validation go through
verify/run_pipeline.py exactly as the recipe-gate job does, and judging goes
through verify/judge_vision.py, so every variant faces the identical checks the
shipped packs passed.
"""