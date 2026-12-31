"""The decision model: a reasoning pass over judge results, advisory only.

Two calls, both optional. `triage` runs between rounds and decides what to try
next; `explain` runs once at the end and writes the paragraph a human reads
before promoting a variant. Neither can change the outcome: the report's ordering
always comes from the numeric score, so an unreachable or wrong decider costs a
round's insight and nothing else.
"""

from __future__ import annotations

import json
import re

from providers import ProviderError, TextModel

EMPTY = {"keep": [], "changes": [], "continue": False,
         "rationale": "decider unreachable — ranked by score alone"}


def _as_json(text: str) -> dict:
    """Reasoners wrap JSON in fences or prose; find the first object."""
    text = (text or "").strip()
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)
    if blocks:
        text = max(blocks, key=len).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return {}
    return {}


def _fallback(reason: str) -> dict:
    out = dict(EMPTY)
    out["rationale"] = reason
    return out


def _rows(variants: list[dict], limit: int = 10) -> str:
    rows = []
    for v in variants[:limit]:
        fails = ", ".join(f.get("id", "?") for f in v.get("failures") or []) or "none"
        parts = [
            f"score {v.get('score')}/{v.get('total', '?')}",
            f"quality {v.get('quality_score', 0):.1f}" if v.get("quality_score") is not None else "",
            f"ab_wins={v.get('ab_wins', 0)}" if v.get("ab_wins") else "",
            f"changes={','.join(v.get('changes') or [])}" if v.get("changes") else "",
            f"failing: {fails}",
            f"status {v.get('status')}",
            f"note {v.get('detail')}" if v.get("detail") else "",
        ]
        if v.get("second_opinion"):
            disagree = [s["id"] for s in v["second_opinion"] if s.get("ok")]
            if disagree:
                parts.append(f"2nd_vlm_passed=[{','.join(disagree)}]")
        if v.get("perceived_subject"):
            parts.append(f"looks_like={v['perceived_subject']!r}")
        if v.get("silhouette_match") is not None:
            parts.append(f"silhouette_match={v['silhouette_match']}/100")
        if v.get("kit_critic_score") is not None:
            parts.append(f"kit_critic={v['kit_critic_score']}/100")
        if v.get("aesthetic_score") is not None:
            parts.append(f"aesthetic={v['aesthetic_score']}/10")
        if v.get("failures"):
            qsum = "; ".join(
                f"{f.get('id')}: {str(f.get('q') or f.get('question') or '')[:90]} (got={f.get('got') or f.get('answer')})"
                for f in (v.get("failures") or [])[:4]
                if isinstance(f, dict)
            )
            if qsum:
                parts.append(f"failed_checks=[{qsum}]")
        if v.get("visual_defects"):
            dsum = " | ".join(
                f"[{d.get('source', 'visual')}/{d.get('severity', 'minor')}] {d.get('part')}: "
                f"{str(d.get('issue') or '')[:110]}"
                + (f" -> {str(d.get('fix_hint'))[:100]}" if d.get("fix_hint") else "")
                for d in v["visual_defects"][:5]
                if isinstance(d, dict)
            )
            parts.append(f"defects=[{dsum}]")
        if v.get("vision_guidance"):
            parts.append("vision_guidance=[" + " | ".join(str(g)[:110] for g in (v.get("vision_guidance") or [])[:3]) + "]")
        rows.append(f"- {v.get('name')}: " + "; ".join(p for p in parts if p))
    return "\n".join(rows) or "(nothing judged yet)"


def triage(variants: list[dict], model: TextModel, *, round_no: int,
           max_rounds: int, axes: list[str] | None = None) -> dict:
    """Keep/discard, concrete next edits, and explicit rationale."""
    axes_line = (
        f"\nAvailable sweep parameters in this recipe: {', '.join(axes)}"
        if axes else ""
    )
    prompt = f"""You are the Lead 3D Technical Director triaging automated variants of a 3D asset and guiding the next blueprint/rig rewrite. Round {round_no} of {max_rounds}.
{axes_line}
Variants and detailed visual/geometric diagnostics:
{_rows(variants)}

Guide the sculptor LLM with concrete, actionable structural fixes:
- Inspect `looks_like`, `silhouette_match`, `failed_checks`, `defects` (including `[blueprint_audit]` and `[kit_critic]` findings), and `vision_guidance`.
- Give 2-4 SPECIFIC, actionable directives in `changes` naming exact parts, Euler `rot` fixes (`+X` forward=[0,90,0], `-X` backward tail=[0,-90,0], `+Y` outward left wing/arm=[-90,0,0]), primitive swaps (flat `extrude_poly`/`beveled_box` for membranes/fins instead of `lathe`), torso Z ground-clearance raises, and proportion/attachment fixes.
- NEVER set `continue=false` if `silhouette_match < 80`, if `looks_like` disagrees with the intended asset, if any `major` visual/audit defect remains, or if any check still fails. Only set `continue=false` when checks are full AND silhouette_match >= 85 AND zero major defects remain.

Answer with JSON only, no prose:
{{"keep": ["1-2 top variant names worth building on next round"],
 "changes": ["concrete structural/blueprint/rotation/proportion directive 1", "directive 2", "directive 3"],
 "continue": true or false,
 "rationale": "one concrete sentence explaining what worked, what still fails, and the top structural priority"}}"""
    return _run(prompt, model)


def explain(ranking: list[dict], model: TextModel) -> str:
    """Two sentences for the human choosing whether to promote the winner."""
    if not ranking:
        return ""
    prompt = f"""You are explaining an automated 3D asset-ranking result to the engineer who
will decide whether to promote it. Ranking, best first:
{_rows(ranking, limit=len(ranking))}

Write two concise sentences: which variant won and the biggest measurable reason
(judge checks, structural detail/quality score, or dual-VLM A/B tie-break).
No preamble, no hedging, no restating the full table."""
    import providers as _prov
    handoff = _prov._handoff_mod()
    if handoff.split_cloud_local_enabled():
        m_prov = getattr(model, "provider", None)
        if m_prov is not None and _prov.judge_vision.is_remote_endpoint(m_prov.base_url):
            workers = _prov.local_worker_models()
            if workers:
                try:
                    out_txt, _meta = handoff.handoff_reason_then_local(
                        planner=model,
                        local_worker=workers[0],
                        task_prompt=prompt,
                        output_kind="text",
                        schema_hint="Two concise plain-text sentences summarizing which variant won and why.",
                        plan_tokens=768,
                        worker_tokens=512,
                    )
                    if out_txt:
                        return out_txt.strip()
                except Exception:  # noqa: BLE001
                    pass
    try:
        return model.complete([{"role": "user", "content": prompt}], max_tokens=900).strip()
    except ProviderError as e:
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 30:
            rescued, _ = _prov.rescue_and_format_output(
                partial, output_kind="text",
                schema_hint="Two concise plain-text sentences summarizing which variant won and why.",
                models=[model], exclude_model=model, context_label="decider_summary:timeout_rescue",
            )
            if rescued:
                return rescued.strip()
        return f"(decider unreachable: {e})"


def arbitrate_promotion(base: dict, candidate: dict, ab_verdicts: list[dict],
                        model: TextModel) -> dict:
    """Decision-model arbitration over dual-VLM A/B and quality signals on promotion ties."""
    ab_lines = "\n".join(
        f"- {v.get('judge')} ({v.get('model')}): prefers_candidate={bool(v.get('prefers_candidate'))} "
        f"[pair_ab={v.get('pick_ab')}, pair_ba={v.get('pick_ba')}]"
        for v in ab_verdicts
    ) or "- (no A/B verdicts)"
    prompt = f"""You are the promotion arbiter for a 3D rigged asset pipeline.
Decide whether `{candidate.get('name')}` should be promoted over `base`, given strict
metrics and multi-judge A/B votes:

Baseline vs Candidate:
{_rows([base, candidate], limit=2)}

Position-debiased VLM pairwise votes:
{ab_lines}

Promote only if evidence shows an improvement or clear visual preference without regressions.
Answer with JSON only:
{{"decision": "promote" or "hold",
 "confidence": "high" | "medium" | "low",
 "rationale": "one sentence citing judge agreement and quality delta"}}"""
    all_agree = bool(ab_verdicts) and all(v.get("prefers_candidate") for v in ab_verdicts)
    majority = sum(1 for v in ab_verdicts if v.get("prefers_candidate")) > (len(ab_verdicts) / 2.0)
    fallback_decision = "promote" if (all_agree or majority) else "hold"
    import providers as _prov
    _arb_hint = 'JSON object with keys: "decision" ("promote" or "hold"), "confidence" ("high"|"medium"|"low"), "rationale" (string).'
    raw = ""
    handoff = _prov._handoff_mod()
    if handoff.split_cloud_local_enabled():
        m_prov = getattr(model, "provider", None)
        if m_prov is not None and _prov.judge_vision.is_remote_endpoint(m_prov.base_url):
            workers = _prov.local_worker_models()
            if workers:
                try:
                    out_txt, _meta = handoff.handoff_reason_then_local(
                        planner=model,
                        local_worker=workers[0],
                        task_prompt=prompt,
                        output_kind="json",
                        schema_hint=_arb_hint,
                        plan_tokens=768,
                        worker_tokens=512,
                        validate_fn=lambda s: bool(_as_json(s)),
                    )
                    if out_txt and _as_json(out_txt):
                        raw = out_txt
                except Exception:  # noqa: BLE001
                    raw = ""
    try:
        if not raw:
            raw = model.complete([{"role": "user", "content": prompt}], max_tokens=700, retries=1)
    except ProviderError as e:
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 30:
            rescued, _ = _prov.rescue_and_format_json(
                partial, schema_hint=_arb_hint, models=[model], exclude_model=model,
                context_label="arbiter:timeout_rescue",
            )
            if rescued:
                raw = rescued
        if not raw:
            return {
                "decision": fallback_decision,
                "confidence": "low",
                "rationale": f"arbiter unreachable ({e}) — fell back to VLM vote ({fallback_decision})",
            }
    data = _as_json(raw)
    if not data and len((raw or "").strip()) >= 20:
        rescued, _ = _prov.rescue_and_format_json(
            raw, schema_hint=_arb_hint, models=[model], exclude_model=model,
            context_label="arbiter:format_rescue",
        )
        if rescued:
            data = _as_json(rescued)
    if not data:
        return {
            "decision": fallback_decision,
            "confidence": "low",
            "rationale": f"arbiter returned non-JSON — fell back to VLM vote ({fallback_decision})",
        }
    dec = str(data.get("decision") or "").strip().lower()
    if dec not in ("promote", "hold"):
        dec = fallback_decision
    conf = str(data.get("confidence") or "medium").strip().lower()
    if conf not in ("high", "medium", "low"):
        conf = "medium"
    rat = str(data.get("rationale") or "").strip() or f"arbiter selected {dec}"
    return {"decision": dec, "confidence": conf, "rationale": rat}


def _run(prompt: str, model: TextModel) -> dict:
    import providers as _prov
    _dec_hint = 'JSON object with keys: "keep" (list of strings), "changes" (list of strings), "continue" (bool), "rationale" (string).'
    raw = ""
    handoff = _prov._handoff_mod()
    if handoff.split_cloud_local_enabled():
        m_prov = getattr(model, "provider", None)
        if m_prov is not None and _prov.judge_vision.is_remote_endpoint(m_prov.base_url):
            workers = _prov.local_worker_models()
            if workers:
                try:
                    out_txt, _meta = handoff.handoff_reason_then_local(
                        planner=model,
                        local_worker=workers[0],
                        task_prompt=prompt,
                        output_kind="json",
                        schema_hint=_dec_hint,
                        plan_tokens=1024,
                        worker_tokens=1024,
                        validate_fn=lambda s: bool(_as_json(s)),
                    )
                    if out_txt and _as_json(out_txt):
                        raw = out_txt
                except Exception:  # noqa: BLE001
                    raw = ""
    try:
        if not raw:
            raw = model.complete([{"role": "user", "content": prompt}], max_tokens=1600)
    except ProviderError as e:
        partial = (getattr(e, "partial_text", "") or "").strip()
        if len(partial) >= 40:
            rescued, _ = _prov.rescue_and_format_json(
                partial, schema_hint=_dec_hint, models=[model], exclude_model=model, context_label="decider:timeout_rescue",
            )
            if rescued:
                raw = rescued
        if not raw:
            return _fallback(f"decider unreachable: {e}")
    data = _as_json(raw)
    if not data and len((raw or "").strip()) >= 20:
        rescued, _ = _prov.rescue_and_format_json(
            raw, schema_hint=_dec_hint, models=[model], context_label="decider:format_rescue",
        )
        if rescued:
            data = _as_json(rescued)
    if not data:
        return _fallback("decider reply was not parseable JSON — ranked by score alone")
    keep = data.get("keep") or []
    changes = data.get("changes") or []
    if isinstance(keep, str):
        keep = [keep]
    if isinstance(changes, str):
        changes = [changes]
    return {"keep": [str(k) for k in keep],
            "changes": [str(c) for c in changes],
            "continue": bool(data.get("continue", False)),
            "rationale": (str(data.get("rationale") or "").strip() or
                          "decider gave no rationale — ranked by score alone"),
            "raw": raw[:600]}