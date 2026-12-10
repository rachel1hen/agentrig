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


def _rows(variants: list[dict], limit: int = 8) -> str:
    rows = []
    for v in variants[:limit]:
        fails = ", ".join(f.get("id", "?") for f in v.get("failures") or []) or "none"
        rows.append(
            f"- {v.get('name')}: score {v.get('score')}/"
            f"{v.get('total', '?')} failing: {fails}; status {v.get('status')}"
            + (f"; note {v.get('detail')}" if v.get("detail") else "")
        )
    return "\n".join(rows) or "(nothing judged yet)"


def triage(variants: list[dict], model: TextModel, *, round_no: int,
           max_rounds: int) -> dict:
    """Keep/discard and the one change most worth trying next round."""
    prompt = f"""You are triaging automated variants of a game-asset rig. Round {round_no} of {max_rounds}.

Variants and their judge results:
{_rows(variants)}

Answer with JSON only, no prose:
{{"keep": ["variant names worth carrying into the next round"],
 "changes": ["one concrete change to try next, in .bd terms"],
 "continue": true or false}}
Set continue=false if no variant scored better than the shipped pack and nothing
plausible is left to try."""
    return _run(prompt, model)


def explain(ranking: list[dict], model: TextModel) -> str:
    """One paragraph for the human choosing whether to promote the winner."""
    if not ranking:
        return ""
    prompt = f"""You are explaining an automated asset-ranking result to the engineer who
will decide whether to promote it. Ranking, best first:
{_rows(ranking, limit=len(ranking))}

Write two sentences: which variant won and the single biggest reason. No
preamble, no hedging, no restating the table."""
    try:
        return model.complete([{"role": "user", "content": prompt}], max_tokens=900).strip()
    except ProviderError as e:
        return f"(decider unreachable: {e})"


def _run(prompt: str, model: TextModel) -> dict:
    try:
        raw = model.complete([{"role": "user", "content": prompt}], max_tokens=1600)
    except ProviderError as e:
        return _fallback(f"decider unreachable: {e}")
    data = _as_json(raw)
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