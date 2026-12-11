"""The skill state that makes a 6-hourly cron resumable.

Lives on the `skill/auto` branch, so run N+1 starts where run N stopped. The
`stage` field is the resume cursor, lessons are deduped and capped, and the
castle history is what tells the owner whether the skill is actually improving.

Nothing here touches `main`: the branch is the loop's notebook, and the owner
merges it when the numbers justify it.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

DEFAULT = {
    "version": 1,
    "run": 0,
    "stage": "start",
    "recipes": {},
    "lessons": [],
    "axes_proven": [],
    "castle": {"attempts": 0, "best_score": 0, "history": []},
}

MAX_LESSONS = 60
MAX_HISTORY = 40


def load(path: Path) -> dict:
    p = Path(path)
    if not p.exists():
        return json.loads(json.dumps(DEFAULT))
    try:
        state = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return json.loads(json.dumps(DEFAULT))
    merged = json.loads(json.dumps(DEFAULT))
    for key, value in state.items():
        if key in ("recipes", "castle") and isinstance(value, dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def lessons_text(state: dict, limit: int = 40) -> str:
    lines = [f"- {l}" for l in (state.get("lessons") or [])[-limit:]]
    return "\n".join(lines)


def merge(state: dict, *, recipe: str | None = None, winner: str | None = None,
          winner_changes: list[str] | None = None, score=None,
          stage: str | None = None, new_lessons: list[str] | None = None,
          castle: dict | None = None, bump_run: bool = True) -> dict:
    """Fold one run's results in, so the next run starts from a better skill."""
    if bump_run:
        state["run"] = int(state.get("run", 0)) + 1
    if stage:
        state["stage"] = stage
    if recipe and winner:
        rec = state.setdefault("recipes", {}).setdefault(recipe,
                                                        {"winner": "base", "score": None})
        if score is not None and (rec.get("score") is None or score > rec["score"]):
            rec["winner"], rec["score"] = winner, score
        elif winner == "base" and rec.get("score") is None:
            rec["winner"] = "base"
    lessons = list(state.get("lessons") or [])
    for item in new_lessons or []:
        if item and item not in lessons:
            lessons.append(item)
    state["lessons"] = lessons[-MAX_LESSONS:]
    axes = list(state.get("axes_proven") or [])
    if winner and winner != "base":
        axes += [c for c in (winner_changes or []) if c]
    state["axes_proven"] = list(dict.fromkeys(axes))[-MAX_LESSONS:]
    if castle is not None:
        c = state.setdefault("castle", {"attempts": 0, "best_score": 0, "history": []})
        c["attempts"] = int(c.get("attempts", 0)) + 1
        c["best_score"] = max(int(c.get("best_score", 0) or 0), int(castle.get("score", 0) or 0))
        history = list(c.get("history") or [])
        history.append({"run": state["run"], "target": castle.get("target", "castle"),
                        "score": castle.get("score", 0),
                        "parts": castle.get("parts", []),
                        "lessons": castle.get("lessons", [])})
        c["history"] = history[-MAX_HISTORY:]
    return state


def render_summary(state: dict) -> str:
    """Human-readable summary saved alongside state.yml on skill/auto."""
    lines = [
        "# AgentRig Skill Auto-Notebook",
        "",
        f"- **Run:** {state.get('run', 0)}",
        f"- **Last stage:** {state.get('stage', 'start')}",
        f"- **Castle attempts:** {state.get('castle', {}).get('attempts', 0)} "
        f"(best score: {state.get('castle', {}).get('best_score', 0)}/100)",
        "",
        "## Proven Recipe Winners",
    ]
    for rid, info in sorted((state.get("recipes") or {}).items()):
        lines.append(f"- `{rid}`: `{info.get('winner')}` (score `{info.get('score')}`)")
    if not state.get("recipes"):
        lines.append("- (none yet)")
    lines += ["", "## Proven Sweep Axes"]
    for ax in state.get("axes_proven") or []:
        lines.append(f"- `{ax}`")
    if not state.get("axes_proven"):
        lines.append("- (none yet)")
    lines += ["", "## Accumulated Lessons"]
    for item in state.get("lessons") or []:
        lines.append(f"- {item}")
    if not state.get("lessons"):
        lines.append("- (none yet)")
    lines.append("")
    return "\n".join(lines)


def extract_lessons(result: dict, *, limit: int = 8) -> list[str]:
    """Distill transferable craft, socket, and defect lessons from an improve report."""
    rid = str(result.get("recipe") or "recipe")
    variants = list(result.get("variants") or [])
    by_name = {v.get("name"): v for v in variants if v.get("name")}
    out: list[str] = []

    winner = str(result.get("winner") or "base")
    if result.get("promoted") and winner != "base" and winner in by_name:
        wrec = by_name[winner]
        changes = ", ".join(str(c) for c in (wrec.get("changes") or [])[:3]) or "visual upgrade"
        qual = wrec.get("quality_score")
        q_s = f" (quality {qual})" if qual is not None else ""
        out.append(f"[{rid}] promoted {winner}{q_s}: {changes}"[:220])

    base_v = by_name.get("base") or (variants[0] if variants else None)
    if base_v:
        glb = ((base_v.get("structural") or {}).get("glb") or {})
        for sw in (glb.get("socket_warnings") or [])[:2]:
            out.append(f"[{rid} socket] {sw}"[:220])
        for d in (base_v.get("visual_defects") or []):
            if not isinstance(d, dict):
                continue
            issue = str(d.get("issue") or "").strip()
            if not issue:
                continue
            part = str(d.get("part") or "asset").strip()
            hint = str(d.get("fix_hint") or "").strip()
            hint_s = f" -> {hint}" if hint else ""
            out.append(f"[{rid} {part}] {issue}{hint_s}"[:220])

    return list(dict.fromkeys(out))[:limit]


def save(path: Path, state: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(state, sort_keys=True, allow_unicode=True), encoding="utf-8")
    (p.parent / "README.md").write_text(render_summary(state), encoding="utf-8")