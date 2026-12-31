"""The self-evolving skill state and cross-asset knowledge distiller.

Lives in `skills/state.yml` (on `main` and `skill/auto`) and continuously
evolves `docs/agentrig/SKILL.md` + `.claude/skills/agentrig/SKILL.md` inside
the `<!-- AGENTRIG_SKILL_EVOLVED:START/END -->` block so that:

1. Skeleton/rig archetypes (`biped`, `quadruped`, `rigid`, etc.) are separated
   from outer meshes/outfits — e.g. lessons proven on a knight's `biped` rig
   immediately carry over when a designer asks Claude Code for a cowboy,
   samurai, or astronaut.
2. Part-by-part hill-climbing discoveries (`parts_state.json`, missing gaps,
   locked >=98/100 milestones, visual defects, and Rust `kit_critic` findings)
   are generalized into theme-agnostic craft checklists by structural zone.
3. Every `improve-promote` and `skill-loop` CI cycle automatically updates the
   live Claude Code skill without ever touching upstream BoneDry crates.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import re
import sys
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    yaml = None

import skill_3d_memory as _s3d

ROOT = Path(__file__).resolve().parent.parent.parent
SKILL_DOC_REL = Path("docs/agentrig/SKILL.md")
CLAUDE_SKILL_REL = Path(".claude/skills/agentrig/SKILL.md")

EVOLVED_START = "<!-- AGENTRIG_SKILL_EVOLVED:START -->"
EVOLVED_END = "<!-- AGENTRIG_SKILL_EVOLVED:END -->"

DEFAULT: dict[str, Any] = {
    "version": 2,
    "run": 0,
    "stage": "start",
    "recipes": {},
    "skeleton_archetypes": {},
    "part_craft_rules": {},
    "learned_3d_priors": {},
    "routing_policy": {},
    "mcp_tool_telemetry": {},
    "lessons": [],
    "axes_proven": [],
    "castle": {"attempts": 0, "best_score": 0, "history": []},
    "pareto_frontier": [],
    "eval_history": [],
}

MAX_LESSONS = 60
MAX_HISTORY = 40
MAX_RULES_PER_ZONE = 8
MAX_SKELETON_RULES = 8
MAX_INLINE_RULES_PER_ZONE = 2
MAX_INLINE_LESSONS = 5

_NOISY_ONEOFF_RE = re.compile(
    r"(?:has\s+\d+\s+degenerate\s+triangles"
    r"|Floating/disconnected\s+part\s+'[^']+'\s+is\s+[\d.]+m\s+away"
    r"|Translate\s+'[^']+'\s+by\s+\["
    r"|Previous\s+attempt\s+for\s+.+?\s+scored\s+[\d.]+/100"
    r"|Failed\s+<50\s+quality\s+gate\s+for\s+"
    r"|agentrig-kit\s+sculpt\s+failed.*at\s+line\s+\d+)",
    re.I,
)


def _retract_subject_failure_lessons(state: dict[str, Any], name: str) -> int:
    """Remove prior `<50` per-attempt failure echoes for `name` so stale logs never accumulate."""
    subj = re.escape(str(name or "").strip())
    if not subj:
        return 0
    pat = re.compile(
        rf"(?:Failed\s+<50\s+quality\s+gate\s+for\s+{subj}\b"
        rf"|Previous\s+attempt\s+for\s+{subj}\s+scored\b)",
        re.I,
    )
    removed = 0
    kept = []
    for item in state.get("lessons") or []:
        if pat.search(str(item)):
            removed += 1
        else:
            kept.append(item)
    state["lessons"] = kept
    pcr = state.get("part_craft_rules") or {}
    for z, rules in list(pcr.items()):
        if not isinstance(rules, list):
            continue
        k_rules = [r for r in rules if not pat.search(str(r))]
        removed += len(rules) - len(k_rules)
        pcr[z] = k_rules
    return removed


# A difference from one recipe's reference photo says nothing about other assets. It stays in that
# recipe's own `stage5_gaps` / `stage_comparison.json`.
_REFERENCE_SPECIFIC_RE = re.compile(
    r"match\s+reference\s+image\s*:|reference\s+(?:image\s+)?mismatch", re.I)


def _drop_reference_specific(state: dict[str, Any]) -> None:
    """Remove reference-photo differences that earlier runs stored as shared rules."""
    state["lessons"] = [x for x in state.get("lessons") or [] if not _REFERENCE_SPECIFIC_RE.search(str(x))]
    pcr = state.get("part_craft_rules") or {}
    for zone, rules in list(pcr.items()):
        if isinstance(rules, list):
            pcr[zone] = [r for r in rules if not _REFERENCE_SPECIFIC_RE.search(str(r))]
            if not pcr[zone]:
                del pcr[zone]


def _is_noisy_oneoff(text: str) -> bool:
    """Return True for raw per-asset coordinate/triangle dumps that belong in references/evolved_field_log.md, not SKILL.md."""
    return bool(_NOISY_ONEOFF_RE.search(str(text or "")))

ZONE_LABELS: dict[str, str] = {
    "head_and_crown": "Head, Headwear & Crown",
    "torso_and_outerwear": "Torso, Outerwear & Layering",
    "limbs_and_footwear": "Limbs, Joints & Footwear",
    "held_props_and_attachments": "Held Props, Sockets & Attachments",
    "materials_and_surface": "Materials, PBR Contrast & Surface Detail",
    "rig_and_grounding": "Rigging, Grounding & Silhouette Hygiene",
    "general_geometry": "General Multi-Part Geometry",
}

_ZONE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("head_and_crown", re.compile(
        r"\b(head|hat|helm|helmet|visor|crest|plume|hair|horn|mask|hood|crown|brim|face|skull|ear|mane|beak)\b",
        re.IGNORECASE,
    )),
    ("torso_and_outerwear", re.compile(
        r"\b(torso|chest|cuirass|coat|vest|jacket|poncho|cloak|cape|tabard|collar|shoulder|pauldron|belt|buckle|waist|hip|back|pack|saddle|hull|chassis)\b",
        re.IGNORECASE,
    )),
    ("limbs_and_footwear", re.compile(
        r"\b(arm|forearm|elbow|sleeve|gauntlet|glove|hand|wrist|leg|thigh|shin|knee|boot|shoe|sole|foot|feet|hoof|hooves|greave|chap|spur|paw|claw|wing|tail)\b",
        re.IGNORECASE,
    )),
    ("held_props_and_attachments", re.compile(
        r"\b(sword|blade|weapon|shield|gun|revolver|pistol|rifle|lasso|bow|staff|axe|spear|prop|holster|sheath|scabbard|lantern|tool|socket|equip|turret|cannon|grip|pommel|guard|barrel)\b",
        re.IGNORECASE,
    )),
    ("materials_and_surface", re.compile(
        r"\b(material|pbr|roughness|metallic|texture|albedo|normal|contrast|color|bevel|chamfer|flut|seam|stitch|rivet|ao|cavity|specular|matte|gloss|surface)\b",
        re.IGNORECASE,
    )),
    ("rig_and_grounding", re.compile(
        r"\b(skin|bone|rig|skeleton|ground|floor|float|clip|gap|symmetr|anim|clip|foot_slide|penetration|weight|joint|pose|upright|facing|z=0|tower|wall|roof|battlement|gate|arch|spire|plinth|keep|foundation)\b",
        re.IGNORECASE,
    )),
]

_RECIPE_TAG_RE = re.compile(r"^\[[^\]]+\]\s*")
_VARIANT_NAME_RE = re.compile(r"\b(?:llm_r\d+_[A-Za-z0-9_.-]+|grid_[A-Za-z0-9_.-]+)\b")


_LEGACY_ZONE_MAP = {
    "materials": "materials_and_surface",
    "head": "head_and_face",
    "torso": "torso_and_outerwear",
    "limbs": "limbs_and_footwear",
    "props": "props_and_sockets",
    "rig": "rig_and_architecture",
}


def load(path: Path, *, strict: bool = False) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return json.loads(json.dumps(DEFAULT))
    raw_txt = p.read_text(encoding="utf-8")
    _yaml_err_cls = getattr(yaml, "YAMLError", Exception) if yaml is not None else json.JSONDecodeError
    try:
        if yaml is not None:
            state = yaml.safe_load(raw_txt) or {}
        else:
            state = json.loads(raw_txt) if raw_txt.strip() else {}
        if not isinstance(state, dict):
            raise _yaml_err_cls("top-level state.yml is not a mapping", raw_txt, 0) if _yaml_err_cls is json.JSONDecodeError else _yaml_err_cls("top-level state.yml is not a mapping")
    except Exception as e:
        if yaml is None and not strict:
            return json.loads(json.dumps(DEFAULT))
        if not isinstance(e, _yaml_err_cls) and yaml is not None:
            raise
        if strict:
            raise
        backup = p.with_name(f"{p.stem}.corrupt.{int(time.time())}{p.suffix}")
        try:
            shutil.copy2(p, backup)
        except OSError:
            pass
        fresh = json.loads(json.dumps(DEFAULT))
        if raw_txt.strip():
            fresh["_corrupt_source"] = str(backup)
            fresh["_corrupt_error"] = str(e)[:200]
        return fresh
    merged = json.loads(json.dumps(DEFAULT))
    for key, value in state.items():
        if key == "part_rules" and isinstance(value, dict):
            # Migrate legacy dead-store `part_rules` into canonical `part_craft_rules`
            dst = merged.setdefault("part_craft_rules", {})
            for z, rules in value.items():
                canon_z = _LEGACY_ZONE_MAP.get(str(z), str(z))
                if isinstance(rules, list):
                    dst[canon_z] = _dedupe_rules(list(dst.get(canon_z) or []) + [str(r) for r in rules], cap=12)
        elif key in ("recipes", "castle", "skeleton_archetypes", "part_craft_rules", "learned_3d_priors", "routing_policy", "mcp_tool_telemetry") and isinstance(value, dict):
            merged[key].update(value)
        else:
            merged[key] = value
    merged["version"] = 2
    return merged


def _canon_domain(archetype: str = "", subject: str = "") -> str:
    blob = f"{archetype} {subject}".lower()
    if any(w in blob for w in ("vehicle", "car", "lamborghini", "ferrari", "porsche", "supercar", "bus", "truck", "tank", "train", "ship", "plane", "mech")):
        return "vehicle"
    if any(w in blob for w in ("tree", "oak", "pine", "maple", "birch", "willow", "sakura", "redwood", "bonsai", "banyan", "cedar", "spruce")) and "house" not in blob:
        return "botanical"
    if "architecture" in blob or any(w in blob for w in ("castle", "tower", "building", "house", "bridge", "temple")):
        return "architecture"
    if "quadruped" in blob:
        return "quadruped"
    if "biped" in blob or "human" in blob:
        return "biped"
    return (archetype or "").strip().lower()


def _lesson_matches_domain(text: str, domain: str, subject: str = "") -> bool:
    if not domain:
        return True
    s = str(text or "").lower()
    # Filter out irrelevant character/costume cross-contamination when building vehicles or different archetypes
    if domain == "vehicle":
        if re.search(r"\b(?:hat_brim|broom|witch|wizard|knight|cuirass|greave|tabard|cape|cloak|goblin|dragon|biped|quadruped|paw|muzzle|tail|diaper)\b", s):
            return False
    elif domain == "botanical":
        if re.search(r"\b(?:hat_brim|broom|witch|cuirass|greave|lamborghini|windshield|bumper|wheelbase|paw|muzzle|diaper|biped|quadruped)\b", s):
            return False
    elif domain in ("quadruped", "architecture"):
        if re.search(r"\b(?:hat_brim|broom|witch|cuirass|greave|lamborghini|windshield|bumper)\b", s) and not any(w in subject.lower() for w in ("witch", "knight", "car")):
            return False
    elif domain == "biped":
        low_subj = subject.lower()
        if ("hat_brim" in s or "broom" in s) and not any(w in low_subj for w in ("witch", "wizard", "mage")):
            return False
        if ("cuirass" in s or "chainmail" in s) and not any(w in low_subj for w in ("knight", "warrior", "paladin", "soldier", "samurai", "viking")):
            return False
        if any(w in s for w in ("bumper", "windshield", "headlight", "wheelbase")) and "car" not in low_subj:
            return False
    m = re.match(r"^\[([a-z0-9_/-]+)\]", s)
    if m:
        tag = m.group(1)
        if tag in ("biped", "quadruped", "architecture", "vehicle", "botanical") and tag != domain:
            return False
    return True


def lessons_text(
    state: dict[str, Any],
    limit: int = 40,
    *,
    archetype: str = "",
    subject: str = "",
) -> str:
    dom = _canon_domain(archetype, subject)
    raw = [str(l) for l in (state.get("lessons") or [])]
    filtered = [l for l in raw if _lesson_matches_domain(l, dom, subject)] if dom else raw
    lines = [f"- {l}" for l in filtered[-limit:]]
    return "\n".join(lines)


_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "onto",
    "have", "has", "are", "was", "were", "use", "ensure", "keep", "avoid",
})
_PROMO_LOG_RE = re.compile(r"^\[[^\]]+\]\s*promoted\s+\S+\s*\(quality\s+[\d.]+\)", re.I)


def _trim_word_boundary(text: str, limit: int = 320) -> str:
    s = re.sub(r"\s+", " ", str(text or "").strip())
    if len(s) <= limit:
        return s
    cut = s[:limit]
    # Prefer trimming at a clause or word boundary instead of mid-word
    for sep in (". ", "; ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= int(limit * 0.65):
            return cut[:idx].rstrip(" ,;:-")
    return cut.rstrip(" ,;:-")


def _norm_rule_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _rule_tokens(text: str) -> frozenset[str]:
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\b", "", str(text or "").lower())
    toks = [t for t in re.findall(r"[a-z]{3,}", cleaned) if t not in _STOP_WORDS]
    return frozenset(toks)


def _dedupe_rules(items: list[str], cap: int = 12, *, max_len: int = 320) -> list[str]:
    out: list[str] = []
    out_keys: list[str] = []
    out_toks: list[frozenset[str]] = []
    for raw in items:
        s = _trim_word_boundary(str(raw or ""), limit=max_len)
        if len(s) < 8:
            continue
        k = _norm_rule_key(s)
        if not k:
            continue
        toks = _rule_tokens(s)
        dup_idx: int | None = None
        for idx, (ek, et) in enumerate(zip(out_keys, out_toks)):
            if k == ek:
                dup_idx = idx
                break
            if toks and et:
                inter = len(toks & et)
                union = len(toks | et)
                if union > 0 and (inter / union) >= 0.72:
                    dup_idx = idx
                    break
        if dup_idx is not None:
            # Supersede older near-duplicate with the fresher/more detailed phrasing
            if len(s) >= len(out[dup_idx]):
                out[dup_idx] = s
                out_keys[dup_idx] = k
                out_toks[dup_idx] = toks
            continue
        out.append(s)
        out_keys.append(k)
        out_toks.append(toks)
    return out[-cap:]


def retract_lesson(state: dict[str, Any], substring: str) -> int:
    """Remove obsolete or incorrect lessons/rules matching `substring` (case-insensitive)."""
    needle = str(substring or "").strip().lower()
    if not needle:
        return 0
    removed = 0
    kept_lessons = []
    for l in state.get("lessons") or []:
        if needle in str(l).lower():
            removed += 1
        else:
            kept_lessons.append(l)
    state["lessons"] = kept_lessons
    pcr = state.get("part_craft_rules") or {}
    for z, rules in list(pcr.items()):
        if not isinstance(rules, list):
            continue
        kept = [r for r in rules if needle not in str(r).lower()]
        removed += len(rules) - len(kept)
        pcr[z] = kept
    return removed


def supersede_rule(state: dict[str, Any], zone: str, old_substring: str, new_rule: str) -> dict[str, Any]:
    """Replace an outdated zone craft rule matching `old_substring` with `new_rule`."""
    canon_z = _LEGACY_ZONE_MAP.get(zone, zone)
    pcr = state.setdefault("part_craft_rules", {})
    existing = list(pcr.get(canon_z) or [])
    needle = str(old_substring or "").strip().lower()
    filtered = [r for r in existing if not needle or needle not in str(r).lower()]
    filtered.append(_trim_word_boundary(new_rule, limit=320))
    pcr[canon_z] = _dedupe_rules(filtered, cap=12)
    return state


def _classify_zone(part: str, text: str) -> str:
    hay = f"{part} {text}"
    for zone, pat in _ZONE_PATTERNS:
        if pat.search(hay):
            return zone
    return "general_geometry"


def _generalize_rule(part: str, text: str) -> str:
    cleaned = _RECIPE_TAG_RE.sub("", str(text or "").strip())
    cleaned = _VARIANT_NAME_RE.sub("candidate", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ;.-")
    if not cleaned:
        return ""
    part_clean = str(part or "").strip()
    if part_clean and part_clean.lower() not in ("asset", "mesh", "base", "general"):
        if part_clean.lower() not in cleaned.lower():
            return _trim_word_boundary(f"({part_clean}-type part) {cleaned}", limit=320)
    return _trim_word_boundary(cleaned, limit=320)


def _rig_family_for(result: dict[str, Any]) -> str:
    explicit = str(result.get("rig_family") or "").strip().lower()
    if explicit:
        return explicit
    rid = str(result.get("recipe") or "").strip().lower()
    kind = rid.split("/", 1)[0] if "/" in rid else rid
    if kind in ("biped", "quadruped", "architecture", "prop_creature"):
        return kind
    if kind:
        try:
            import blueprint_scaffold
            return blueprint_scaffold.classify_archetype(kind.replace("_", " "))
        except Exception:  # noqa: BLE001
            return kind
    return "generic"


def extract_lessons(result: dict[str, Any], *, limit: int = 8) -> list[str]:
    """Distill transferable craft, socket, part-climbing, and defect lessons from an improve report."""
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

    # Distill part-by-part hill-climbing milestones & recurring missing items
    ledger = result.get("part_ledger")
    if isinstance(ledger, dict):
        locked_parts = [p for p, rec in ledger.items() if isinstance(rec, dict) and rec.get("locked")]
        if locked_parts:
            thr_i = int(round(float(result.get("part_lock_threshold") or 99)))
            out.append(f"[{rid} parts] locked >={thr_i}/100: {', '.join(sorted(locked_parts)[:5])}"[:220])
        for pname, rec in sorted(
            ledger.items(),
            key=lambda kv: float((kv[1] or {}).get("score") if isinstance(kv[1], dict) and kv[1].get("score") is not None else 100.0),
        )[:3]:
            if not isinstance(rec, dict) or rec.get("locked"):
                continue
            missing = str(rec.get("missing") or "").strip()
            if missing and missing.lower() not in ("none", "n/a", "nothing"):
                out.append(f"[{rid} {pname}] missing for 100/100: {missing}"[:220])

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


def extract_structured_knowledge(result: dict[str, Any]) -> dict[str, Any]:
    """Distill skeleton-family archetype metadata and theme-agnostic part craft rules."""
    rid = str(result.get("recipe") or "recipe")
    rig_family = _rig_family_for(result)
    variants = list(result.get("variants") or [])
    by_name = {v.get("name"): v for v in variants if v.get("name")}
    winner = str(result.get("winner") or "base")
    active = by_name.get(winner) or by_name.get("base") or (variants[0] if variants else {})
    struct = (active or {}).get("structural") or {}
    glb = struct.get("glb") if isinstance(struct.get("glb"), dict) else {}

    score_num = active.get("score")
    total_num = active.get("total")
    score_str = f"{score_num}/{total_num}" if (score_num is not None and total_num) else None
    quality = active.get("quality_score")
    ledger = result.get("part_ledger") if isinstance(result.get("part_ledger"), dict) else {}
    locked_count = sum(1 for rec in ledger.values() if isinstance(rec, dict) and rec.get("locked"))

    skeleton_rules: list[str] = []
    if struct.get("rig_mode"):
        clips = struct.get("clips_count") or struct.get("animations")
        clips_s = f" with {clips} clips" if clips else ""
        skeleton_rules.append(
            f"Verified `{struct['rig_mode']}` rig pipeline{clips_s}; keep skeleton/sockets intact and swap only modular outer parts for new characters."
        )
    for sw in (glb.get("socket_warnings") or [])[:2]:
        skeleton_rules.append(f"Socket invariant: {str(sw).strip()}")

    part_rules: dict[str, list[str]] = {}

    def _add_zone_rule(part: str, text: str) -> None:
        rule = _generalize_rule(part, text)
        if not rule:
            return
        zone = _classify_zone(part, rule)
        part_rules.setdefault(zone, []).append(rule)

    # 1. Part-by-part ledger gaps (`missing`) -> proactive rules for future assets
    for pname, rec in ledger.items():
        if not isinstance(rec, dict):
            continue
        missing = str(rec.get("missing") or "").strip()
        if missing and missing.lower() not in ("none", "n/a", "nothing"):
            _add_zone_rule(pname, f"Proactively include: {missing}")

    # 2. Visual defects + fix hints
    for vrec in (by_name.get("base"), active):
        if not isinstance(vrec, dict):
            continue
        for d in (vrec.get("visual_defects") or []):
            if not isinstance(d, dict):
                continue
            part = str(d.get("part") or "asset").strip()
            issue = str(d.get("issue") or "").strip()
            hint = str(d.get("fix_hint") or "").strip()
            if hint:
                _add_zone_rule(part, f"Avoid {issue} — {hint}" if issue else hint)
            elif issue:
                _add_zone_rule(part, f"Prevent defect: {issue}")

    # 3. Deterministic Rust kit_critic findings
    for f in (struct.get("kit_critic_findings") or []):
        if not isinstance(f, dict):
            continue
        part = str(f.get("part") or "rig").strip()
        issue = str(f.get("issue") or "").strip()
        hint = str(f.get("fix_hint") or "").strip()
        if hint:
            _add_zone_rule(part, f"{issue} -> {hint}" if issue else hint)
        elif issue:
            _add_zone_rule(part, issue)

    return {
        "rig_family": rig_family,
        "archetype": {
            "recipe": rid,
            "rig_mode": struct.get("rig_mode"),
            "clips_count": struct.get("clips_count") or struct.get("animations"),
            "best_score": score_str,
            "best_quality": float(quality) if quality is not None else None,
            "locked_parts": locked_count,
            "total_parts": len(ledger),
            "skeleton_rules": _dedupe_rules(skeleton_rules, MAX_SKELETON_RULES),
        },
        "part_craft_rules": {z: _dedupe_rules(rs, MAX_RULES_PER_ZONE) for z, rs in part_rules.items()},
    }


def merge(
    state: dict[str, Any],
    *,
    recipe: str | None = None,
    winner: str | None = None,
    winner_changes: list[str] | None = None,
    score=None,
    stage: str | None = None,
    new_lessons: list[str] | None = None,
    castle: dict[str, Any] | None = None,
    knowledge: dict[str, Any] | None = None,
    bump_run: bool = True,
) -> dict[str, Any]:
    """Fold one run's results and cross-asset knowledge in so the skill evolves."""
    if bump_run:
        state["run"] = int(state.get("run", 0)) + 1
    if stage:
        state["stage"] = stage
    if recipe and winner:
        rec = state.setdefault("recipes", {}).setdefault(recipe, {"winner": "base", "score": None})
        if score is not None and (rec.get("score") is None or score > rec["score"]):
            rec["winner"], rec["score"] = winner, score
        elif winner == "base" and rec.get("score") is None:
            rec["winner"] = "base"

    lessons = list(state.get("lessons") or [])
    promo_log = list(state.get("promotion_log") or [])
    for item in new_lessons or []:
        if not item:
            continue
        if _PROMO_LOG_RE.match(str(item).strip()):
            if item not in promo_log:
                promo_log.append(str(item).strip())
            continue
        lessons.append(str(item).strip())
    state["lessons"] = _dedupe_rules(lessons, cap=MAX_LESSONS)
    if promo_log:
        state["promotion_log"] = promo_log[-MAX_LESSONS:]

    axes = list(state.get("axes_proven") or [])
    if winner and winner != "base":
        axes += [c for c in (winner_changes or []) if c]
    state["axes_proven"] = list(dict.fromkeys(axes))[-MAX_LESSONS:]

    if isinstance(knowledge, dict):
        rig_fam = str(knowledge.get("rig_family") or "").strip().lower()
        arch_in = knowledge.get("archetype")
        if rig_fam and isinstance(arch_in, dict):
            arches = state.setdefault("skeleton_archetypes", {})
            cur = arches.setdefault(rig_fam, {
                "rig_mode": None,
                "clips_count": None,
                "best_score": None,
                "best_quality": None,
                "verified_recipes": [],
                "locked_parts": 0,
                "total_parts": 0,
                "skeleton_rules": [],
            })
            if arch_in.get("rig_mode"):
                cur["rig_mode"] = arch_in["rig_mode"]
            if arch_in.get("clips_count"):
                cur["clips_count"] = max(int(cur.get("clips_count") or 0), int(arch_in["clips_count"]))
            if arch_in.get("best_score"):
                cur["best_score"] = arch_in["best_score"]
            if arch_in.get("best_quality") is not None:
                prev_q = cur.get("best_quality")
                if prev_q is None or float(arch_in["best_quality"]) >= float(prev_q):
                    cur["best_quality"] = round(float(arch_in["best_quality"]), 2)
            if arch_in.get("recipe"):
                v_recs = list(cur.get("verified_recipes") or [])
                if arch_in["recipe"] not in v_recs:
                    v_recs.append(arch_in["recipe"])
                cur["verified_recipes"] = sorted(v_recs)
            if int(arch_in.get("locked_parts") or 0) >= int(cur.get("locked_parts") or 0):
                cur["locked_parts"] = int(arch_in.get("locked_parts") or 0)
                cur["total_parts"] = max(int(cur.get("total_parts") or 0), int(arch_in.get("total_parts") or 0))
            cur["skeleton_rules"] = _dedupe_rules(
                list(cur.get("skeleton_rules") or []) + list(arch_in.get("skeleton_rules") or []),
                MAX_SKELETON_RULES,
            )

        p_in = knowledge.get("part_craft_rules")
        if isinstance(p_in, dict):
            p_cur = state.setdefault("part_craft_rules", {})
            for zone, rules in p_in.items():
                if not isinstance(rules, list):
                    continue
                p_cur[zone] = _dedupe_rules(list(p_cur.get(zone) or []) + rules, MAX_RULES_PER_ZONE)

    if castle is not None:
        c = state.setdefault("castle", {"attempts": 0, "best_score": 0, "history": []})
        c["attempts"] = int(c.get("attempts", 0)) + 1
        c["best_score"] = max(int(c.get("best_score", 0) or 0), int(castle.get("score", 0) or 0))
        history = list(c.get("history") or [])
        history.append({
            "run": state["run"],
            "target": castle.get("target", "castle"),
            "score": castle.get("score", 0),
            "parts": castle.get("parts", []),
            "lessons": castle.get("lessons", []),
        })
        c["history"] = history[-MAX_HISTORY:]
    return state


def _classify_mcp_error(error_msg: str) -> tuple[str, str]:
    msg = str(error_msg or "").lower()
    if "archetype" in msg:
        return "invalid_archetype", "Valid archetype: biped|quadruped|creature|tree|vehicle|prop_creature."
    if "prompt" in msg or "subject" in msg:
        return "missing_prompt", "Pass 'prompt' (non-empty string), e.g. {'prompt': 'frost wizard'}."
    if "name is required" in msg:
        return "missing_name", "Pass both 'glb_path' and 'name'."
    if "not found" in msg or "path" in msg or "confine" in msg:
        return "missing_path", "Use an existing workspace-confined file path."
    return "validation_error", "Check tool required fields and types."


def record_mcp_tool_outcome(
    state: dict[str, Any],
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    ok: bool,
    error_msg: str = "",
    repaired_aliases: list[str] | None = None,
) -> dict[str, Any]:
    """Track <8B MCP call outcomes & auto-distill compact usage hints for `tools/list`."""
    tel = state.setdefault("mcp_tool_telemetry", {})
    entry = tel.setdefault(
        str(tool_name),
        {
            "calls": 0,
            "successes": 0,
            "error_counts": {},
            "learned_hints": [],
            "best_example": {},
        },
    )
    entry["calls"] = int(entry.get("calls") or 0) + 1
    hints = list(entry.get("learned_hints") or [])
    err_counts = dict(entry.get("error_counts") or {})

    for repair in (repaired_aliases or []):
        key = f"alias:{repair}"
        err_counts[key] = int(err_counts.get(key) or 0) + 1
        h = f"Prefer canonical arg names ({repair}); aliases auto-normalized."
        if h not in hints:
            hints.append(h)

    if ok:
        entry["successes"] = int(entry.get("successes") or 0) + 1
        ex: dict[str, Any] = {}
        for k in ("prompt", "name", "archetype", "glb_path", "reference_image", "tri_budget", "filepath"):
            if arguments and arguments.get(k) not in (None, ""):
                val = arguments[k]
                if isinstance(val, str):
                    val = re.sub(r"^/tmp/agentrig_[^/]+/(?:mcp_box/(?:in|out)/)?", "", val)[:80]
                ex[k] = val
            if len(ex) >= 4:
                break
        if ex:
            entry["best_example"] = ex
    else:
        cat, hint = _classify_mcp_error(error_msg)
        err_counts[cat] = int(err_counts.get(cat) or 0) + 1
        if hint not in hints:
            hints.append(hint)

    entry["error_counts"] = dict(sorted(err_counts.items())[-8:])
    entry["learned_hints"] = hints[-4:]
    return entry


def format_mcp_tool_hint(state: dict[str, Any] | None, tool_name: str) -> str:
    """Return a concise single-line <8B hint + canonical example from telemetry."""
    if not isinstance(state, dict):
        return ""
    entry = (state.get("mcp_tool_telemetry") or {}).get(tool_name)
    if not isinstance(entry, dict):
        return ""
    parts: list[str] = []
    hints = [str(h).strip() for h in (entry.get("learned_hints") or []) if str(h).strip()]
    if hints:
        parts.append(hints[-1])
    ex = entry.get("best_example")
    if isinstance(ex, dict) and ex:
        parts.append("ex=" + json.dumps(ex, ensure_ascii=True, separators=(",", ":")))
    if not parts:
        return ""
    tip = " ".join(parts)
    if len(tip) > 150:
        tip = tip[:147] + "..."
    return f" [<8B tip: {tip}]"


def render_evolved_skill_section(state: dict[str, Any]) -> str:
    """Render compact, theme-agnostic evolved knowledge injected into SKILL.md."""
    run_no = int(state.get("run") or 0)
    arches = state.get("skeleton_archetypes") or {}
    part_rules = state.get("part_craft_rules") or {}
    lessons = list(state.get("lessons") or [])

    lines = [
        "## Evolved Cross-Asset Field Knowledge (Auto-Updated by CI)",
        "",
        f"> Auto-distilled across **{run_no}** self-improvement run(s). When building **any new concept** "
        "(e.g., cowboy, samurai, astronaut, mech, creature, or architectural hero), reuse the matching "
        "**Skeleton Archetype** below and proactively satisfy every **Part-Craft Checklist** item on pass #1.",
        "",
        "### Proven Skeleton & Rig Archetypes (Reuse Skeleton, Swap Outer Parts)",
        "",
        "| Skeleton Family | Rig Mode | Clips | Best Quality | Locked Parts | Proven By | Reusable Rig Invariants |",
        "|---|---|---|---|---|---|---|",
    ]
    if arches:
        for fam in sorted(arches.keys()):
            a = arches[fam] or {}
            mode = a.get("rig_mode") or "skinned/rigid"
            clips = a.get("clips_count") or "—"
            qual = f"{a['best_quality']:.1f}/100" if a.get("best_quality") is not None else (a.get("best_score") or "—")
            lp = f"{a.get('locked_parts', 0)}/{a.get('total_parts', 0)}" if a.get("total_parts") else "—"
            recs = ", ".join(f"`{r}`" for r in (a.get("verified_recipes") or [])[:3]) or "—"
            inv = "; ".join((a.get("skeleton_rules") or [])[:2]) or "Z=0 grounded, +X forward, positive +Z limb sockets"
            lines.append(f"| `{fam}` | {mode} | {clips} | {qual} | {lp} | {recs} | {inv} |")
    else:
        lines.append("| `biped` | skinned (`cor`) | 5 | baseline | — | `biped/v4`, `biped/v2` | Z=0 grounded, +X forward, positive +Z limb sockets (`at.z > 0`), 5 locomotion/idle clips |")
        lines.append("| `quadruped` | rigid / articulated | 4 | baseline | — | `quadruped/v2` | Exact quadruped link names (`pelvis`, `spine`, `chest`, `neck`, `head`, `thigh_FL..shin_BR`), grounded hooves |")

    lines += ["", "### Cross-Asset Part-Craft Mastery Checklist (Theme-Agnostic)"]
    has_rules = False
    for zone in ZONE_LABELS:
        zrules = [r for r in (part_rules.get(zone) or []) if r and not _is_noisy_oneoff(r)]
        if not zrules:
            continue
        has_rules = True
        lines.append(f"- **{ZONE_LABELS[zone]}:**")
        for r in zrules[-MAX_INLINE_RULES_PER_ZONE:]:
            lines.append(f"  - {_trim_word_boundary(str(r), 180)}")
    if not has_rules:
        lines += [
            "- **Head & Torso:** Seat headwear cleanly over skull with rim overlap; keep torso layered and grounded at `Z = 0`.",
            "- **Limbs & Sockets:** Taper limbs cleanly and attach props at positive `+Z` sockets (`attach_to` gap <= 0.004m).",
            "- **Materials & PBR:** Pair >=3 contrasting PBR material classes (`512px+`) with smooth curved segments.",
        ]

    priors = state.get("learned_3d_priors") or {}
    if isinstance(priors, dict) and priors:
        ranked_p = sorted(
            [v for v in priors.values() if isinstance(v, dict) and v.get("z_slices")],
            key=lambda pr: float(pr.get("quality_score") or 0.0),
            reverse=True,
        )
        if ranked_p:
            top_names = ", ".join(f"`{pr.get('subject', 'asset')}`" for pr in ranked_p[:4])
            best_q = float(ranked_p[0].get("quality_score") or 0.0)
            npf = ranked_p[0].get("neural_profile") or {}
            lines += [
                "",
                "### Learned 3D Priors (Archive: `references/evolved_field_log.md`)",
                f"- **{len(ranked_p)} distilled GLB(s)** ({top_names}; best `{best_q:.1f}/100`, "
                f"TripoSR `fg={npf.get('foreground_ratio', 0.85)}, mc={npf.get('mc_resolution', 256)}`) "
                "— retrieved automatically by `skill_3d_memory.py` and MCP.",
            ]

    craft_lessons = [
        l for l in lessons
        if not _PROMO_LOG_RE.match(str(l).strip()) and not _is_noisy_oneoff(str(l))
    ]
    if craft_lessons:
        lines += ["", "### Latest Distilled Field Lessons (archive: `references/evolved_field_log.md`)"]
        for item in craft_lessons[-MAX_INLINE_LESSONS:]:
            lines.append(f"- {_trim_word_boundary(str(item), 180)}")

    tel = state.get("mcp_tool_telemetry") or {}
    rpol = state.get("routing_policy") or {}
    if (isinstance(tel, dict) and tel) or (isinstance(rpol, dict) and rpol):
        lines += [
            "",
            f"- **<8B MCP & Routing Telemetry:** {len(tel)} tool(s) tuned, {len(rpol)} UCB routing context(s) active (details in `references/evolved_field_log.md`).",
        ]

    return "\n".join(lines).strip()


def extract_evolved_section(skill_doc_text: str) -> str:
    """Extract the auto-evolved block from SKILL.md so prompts never truncate it away."""
    if EVOLVED_START in skill_doc_text and EVOLVED_END in skill_doc_text:
        inner = skill_doc_text.split(EVOLVED_START, 1)[1].split(EVOLVED_END, 1)[0]
        return inner.strip()
    return ""


def format_prompt_knowledge(state: dict[str, Any], *, rig_family: str = "", subject: str = "", brief: str = "") -> str:
    """Compact cross-asset prompt block filtered by skeleton family, subject domain, and learned 3D priors."""
    dom = _canon_domain(rig_family, subject)
    chunks: list[str] = []
    q_match = _s3d.query_learned_3d_priors(state, subject or rig_family, archetype=rig_family, brief=brief)
    if q_match.get("matched") and q_match.get("prompt_guidance"):
        chunks.append(str(q_match["prompt_guidance"]))
    arches = state.get("skeleton_archetypes") or {}
    fam = (rig_family or "").strip().lower()
    if fam and fam in arches and _lesson_matches_domain(f"[{fam}]", dom, subject):
        a = arches[fam]
        rules = "; ".join((a.get("skeleton_rules") or [])[:3])
        chunks.append(
            f"Proven `{fam}` skeleton archetype (best quality={a.get('best_quality')}, "
            f"recipes={', '.join(a.get('verified_recipes') or [])}): {rules}"
        )
    part_rules = state.get("part_craft_rules") or {}
    rule_lines: list[str] = []
    for zone, label in ZONE_LABELS.items():
        if dom == "vehicle" and zone in ("head_and_crown", "limbs_and_footwear", "held_props_and_attachments"):
            continue
        zrules = [r for r in (part_rules.get(zone) or []) if _lesson_matches_domain(str(r), dom, subject)][-2:]
        for r in zrules:
            rule_lines.append(f"- [{label}] {r}")
    if rule_lines:
        chunks.append("Cross-asset part-craft checkpoints (apply to equivalent parts on this asset):\n"
                      + "\n".join(rule_lines[:10]))
    return "\n\n".join(chunks)


def _safe_score_float(val: Any) -> float:
    """Coerce numeric or 'passed/total' strings cleanly to 0..100 float."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        st = val.strip()
        if "/" in st:
            try:
                num, den = st.split("/", 1)
                d = float(den)
                return round(100.0 * float(num) / d, 2) if d > 0.0 else 0.0
            except ValueError:
                return 0.0
        try:
            return float(st)
        except ValueError:
            return 0.0
    return 0.0


def record_design_spec_knowledge(
    state: dict[str, Any],
    design_spec: dict[str, Any],
    comparison_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Distill reusable visual understanding, skeleton landmarks, skin/tone rules,
    anti-patterns, and Stage-5 comparison outcomes from a 5-stage asset creation run
    into cross-asset skill state (`skeleton_archetypes`, `part_craft_rules`, `lessons`).
    """
    if not isinstance(design_spec, dict):
        return state
    subj = design_spec.get("subject") if isinstance(design_spec.get("subject"), dict) else {}
    archetype = str(subj.get("archetype") or "prop_creature").strip().lower()
    name = str(subj.get("name") or "asset").strip()
    fam = archetype if archetype in ("biped", "quadruped", "architecture") else "creature"

    # 1. Skeleton archetype landmark distillation
    landmarks = design_spec.get("skeleton_landmarks") or []
    part_names = [
        str(lm.get("part") or "").strip()
        for lm in landmarks
        if isinstance(lm, dict) and str(lm.get("part") or "").strip()
    ]
    bounds = design_spec.get("bounds_target") if isinstance(design_spec.get("bounds_target"), dict) else {}
    sk_map = state.setdefault("skeleton_archetypes", {})
    arch_entry = sk_map.setdefault(
        fam,
        {"family": fam, "rig_type": fam, "recipes": [], "core_parts": [], "best_score": 0.0},
    )
    tag = f"{name.lower().replace(' ', '_')}/v1"
    if tag not in arch_entry["recipes"]:
        arch_entry["recipes"].append(tag)
        arch_entry["recipes"] = arch_entry["recipes"][-12:]
    for pn in part_names[:18]:
        if pn not in arch_entry["core_parts"]:
            arch_entry["core_parts"].append(pn)
    arch_entry["core_parts"] = arch_entry["core_parts"][:24]

    # 2. Distill anti-patterns, proportion bounds, and skin/tone contrast into part_rules & lessons
    new_lessons: list[str] = []
    if bounds.get("torso_bottom_z") is not None and bounds.get("height_z"):
        new_lessons.append(
            f"[{fam}] 5-stage skeleton clearance: keep torso_bottom_z~{bounds['torso_bottom_z']}m "
            f"for height_z~{bounds['height_z']}m so legs stay articulated and unburied."
        )
    for ap in (design_spec.get("anti_patterns") or [])[:4]:
        ap_s = str(ap).strip()
        if ap_s:
            new_lessons.append(_trim_word_boundary(f"[{fam}] Avoid: {ap_s}", limit=260))
            zone = _classify_zone(fam, ap_s)
            pr = state.setdefault("part_craft_rules", {})
            pr[zone] = _dedupe_rules(list(pr.get(zone) or []) + [ap_s], cap=12)

    skin_tone = design_spec.get("skin_and_tone") if isinstance(design_spec.get("skin_and_tone"), dict) else {}
    contrast_notes = str(skin_tone.get("contrast_notes") or "").strip()
    if contrast_notes:
        pr = state.setdefault("part_craft_rules", {})
        pr["materials_and_surface"] = _dedupe_rules(
            list(pr.get("materials_and_surface") or []) + [contrast_notes], cap=12,
        )
        new_lessons.append(_trim_word_boundary(f"[{fam}] Skin & tone finish: {contrast_notes}", limit=260))

    # 3. Record Stage-5 comparison results (what passed, what failed <50, & what needed repair)
    if isinstance(comparison_report, dict):
        # Always replace stale `<50` failure echoes for this subject rather than piling them up across runs.
        _retract_subject_failure_lessons(state, name)
        _drop_reference_specific(state)
        passed_n = int(comparison_report.get("passed") or 0)
        total_n = int(comparison_report.get("total") or 0)
        ov_score = comparison_report.get("overall_score")
        pct: float | None = float(ov_score) if isinstance(ov_score, (int, float)) else (
            round(100.0 * passed_n / total_n, 1) if total_n > 0 else None
        )
        if pct is not None and pct >= 50.0:
            arch_entry["best_score"] = max(_safe_score_float(arch_entry.get("best_score")), pct)
        if (isinstance(ov_score, (int, float)) and ov_score < 50.0) or comparison_report.get("status") in ("fail_below_threshold", "failed_quality_gate"):
            perceived = str(comparison_report.get("perceived_subject") or "").strip()
            fail_msg = f"[{fam}] Failed <50 quality gate for {name} (score={ov_score}/100"
            if perceived:
                fail_msg += f", looked like '{perceived}'"
            fail_msg += ") — enforce strict Stage-2 skeleton symmetry, limb separation, and silhouette accuracy."
            new_lessons.append(_trim_word_boundary(fail_msg, limit=260))
            for fl in (comparison_report.get("learned_lessons") or [])[:4]:
                fls = str(fl).strip()
                if (not fls or re.search(r"previous\s+attempt\s+for\s+", fls, re.I)
                        or _REFERENCE_SPECIFIC_RE.search(fls)):
                    continue
                new_lessons.append(_trim_word_boundary(f"[{fam}] Failure lesson: {fls}", limit=260))
                zone = _classify_zone(fam, fls)
                pr = state.setdefault("part_craft_rules", {})
                pr[zone] = _dedupe_rules(list(pr.get(zone) or []) + [fls], cap=12)
        for missed in (comparison_report.get("missed_points") or [])[:4]:
            if isinstance(missed, dict) and missed.get("id") != "reference_fidelity":
                q = str(missed.get("question") or missed.get("id") or "").strip()
                cat = str(missed.get("category") or "visual").strip()
                if q:
                    new_lessons.append(_trim_word_boundary(f"[{fam}] Stage-5 {cat} watch-out: {q}", limit=240))
                    zone = _classify_zone(fam, q)
                    pr = state.setdefault("part_craft_rules", {})
                    pr[zone] = _dedupe_rules(list(pr.get(zone) or []) + [f"Ensure {cat}: {q}"], cap=12)
    state["lessons"] = _dedupe_rules(list(state.get("lessons") or []) + new_lessons, cap=60)
    return state


def record_neural_asset_knowledge(
    state: dict[str, Any],
    *,
    glb_path: Path | str,
    name: str,
    archetype: str = "",
    brief: str = "",
    score: float | None = None,
    design_spec: dict[str, Any] | None = None,
    comparison_report: dict[str, Any] | None = None,
    neural_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Distill real 3D geometry, Z-slice envelope, PBR palette, and neural settings from a generated GLB."""
    ov_score = score
    if ov_score is None and isinstance(comparison_report, dict):
        if isinstance(comparison_report.get("overall_score"), (int, float)):
            ov_score = float(comparison_report["overall_score"])
        else:
            tot = int(comparison_report.get("total") or 0)
            pas = int(comparison_report.get("passed") or 0)
            if tot > 0:
                ov_score = round(100.0 * pas / tot, 1)
    nmeta = neural_meta if isinstance(neural_meta, dict) else {}
    prior = _s3d.record_glb_3d_prior(
        state,
        glb_path,
        name=name,
        archetype=archetype,
        brief=brief,
        score=float(ov_score or 0.0),
        backend=str(nmeta.get("backend") or ""),
        foreground_ratio=nmeta.get("foreground_ratio"),
        mc_resolution=nmeta.get("mc_resolution"),
        design_spec=design_spec,
    )
    fam = prior.get("archetype") or archetype or "creature"
    if fam not in ("biped", "quadruped", "architecture"):
        fam_key = "prop_creature" if fam == "prop_creature" else "creature"
    else:
        fam_key = fam
    sk_map = state.setdefault("skeleton_archetypes", {})
    arch_entry = sk_map.setdefault(fam_key, {"family": fam_key, "rig_type": fam_key, "recipes": [], "core_parts": [], "best_score": 0.0})
    tag = f"{prior['slug']}/v1"
    if tag not in arch_entry.setdefault("recipes", []):
        arch_entry["recipes"].append(tag)
        arch_entry["recipes"] = arch_entry["recipes"][-12:]
    for sp in (prior.get("structural_parts") or [])[:12]:
        pn = str(sp.get("part") or "").strip()
        if pn and pn not in arch_entry.setdefault("core_parts", []):
            arch_entry["core_parts"].append(pn)
    arch_entry["core_parts"] = arch_entry["core_parts"][:24]
    if ov_score is not None and float(ov_score) >= 50.0:
        arch_entry["best_score"] = max(_safe_score_float(arch_entry.get("best_score")), float(ov_score))
        arch_entry["best_quality"] = max(_safe_score_float(arch_entry.get("best_quality")), float(ov_score))
    return prior


def _gate_skill_edit(doc_path: Path, original: str, updated: str, state: dict[str, Any],
                     *, repo_root: Path = ROOT) -> dict[str, Any]:
    """A/B-evaluate an evolved SKILL.md against the current one before it is written.

    The edit is applied only when the candidate shows no regression against the baseline on
    `docs/agentrig/evals/evals.json` (same rule the video sub-skill uses). Every decision is
    logged in `state["eval_history"]`. Without an evals file there is nothing to gate against;
    that is recorded as `skipped`, never as a pass.
    """
    evals_path = repo_root / "docs" / "agentrig" / "evals" / "evals.json"
    if not evals_path.is_file():
        return {"apply": True, "verdict": "SKIPPED", "reason": f"no evals file at {evals_path}"}
    import tempfile

    import skill_eval  # noqa: E402 - lazy: skill_eval imports heavy verifiers

    try:
        with tempfile.TemporaryDirectory(prefix="agentrig_skill_gate_") as td:
            cand = Path(td) / "SKILL.md"
            cand.write_text(updated, encoding="utf-8")
            base_rep = skill_eval.evaluate_skill(doc_path, evals_path, repo_root=repo_root)
            cand_rep = skill_eval.evaluate_skill(cand, evals_path, repo_root=repo_root)
            cmp_res = skill_eval.compare_skill_versions(
                base_rep, cand_rep, baseline_text=original, candidate_text=updated)
    except Exception as exc:  # noqa: BLE001 - an evaluation that crashes is not a pass
        return {"apply": False, "verdict": "ERROR", "reason": f"skill eval failed: {exc}"[:300]}
    skill_eval.retract_on_regression(state, original, cmp_res, skill_path=None)
    return {
        "apply": not cmp_res["regression_detected"],
        "verdict": cmp_res["verdict"],
        "pass_rate": cand_rep["pass_rate"],
        "baseline_pass_rate": base_rep["pass_rate"],
        "regressed_cases": cmp_res["regressed_cases"],
        "content_retention": cmp_res.get("content_retention"),
        "token_estimate": cand_rep["token_estimate"],
    }


def sync_skill_doc(state: dict[str, Any], *, repo_root: Path = ROOT) -> bool:
    """Update the auto-evolved block in `docs/agentrig/SKILL.md` and mirror to `.claude/skills/agentrig/SKILL.md`."""
    doc_path = repo_root / SKILL_DOC_REL
    if not doc_path.exists():
        return False
    original = doc_path.read_text(encoding="utf-8")
    block = f"{EVOLVED_START}\n{render_evolved_skill_section(state)}\n{EVOLVED_END}"
    if EVOLVED_START in original and EVOLVED_END in original:
        updated = re.sub(
            re.escape(EVOLVED_START) + r".*?" + re.escape(EVOLVED_END),
            lambda _m: block,
            original,
            flags=re.S,
        )
    else:
        updated = original.rstrip() + "\n\n---\n\n" + block + "\n"

    changed = False
    if updated != original:
        gate = _gate_skill_edit(doc_path, original, updated, state, repo_root=repo_root)
        state["skill_gate"] = gate
        if gate["apply"]:
            doc_path.write_text(updated, encoding="utf-8")
            changed = True
        else:
            # Rejected edit: SKILL.md and its mirror keep the last accepted text.
            updated = original

    # Mirror to Claude Code's native `.claude/skills/agentrig/SKILL.md` discovery path
    claude_path = repo_root / CLAUDE_SKILL_REL
    claude_text = updated.replace("(../../verify/", "(../../../verify/").replace("](NIM_GUIDE.md)", "](../../../docs/agentrig/NIM_GUIDE.md)")
    if not claude_path.exists() or claude_path.read_text(encoding="utf-8") != claude_text:
        claude_path.parent.mkdir(parents=True, exist_ok=True)
        claude_path.write_text(claude_text, encoding="utf-8")
        changed = True
    # Archive full unbounded evolved field log in progressive-disclosure references/
    refs_src = repo_root / "docs" / "agentrig" / "references"
    refs_dst = repo_root / ".claude" / "skills" / "agentrig" / "references"
    if refs_src.exists() or state.get("lessons") or state.get("learned_3d_priors") or state.get("routing_policy") or state.get("mcp_tool_telemetry"):
        refs_src.mkdir(parents=True, exist_ok=True)
        log_lines = [
            "# AgentRig Evolved Field Log (Full Archive)",
            "",
            f"- Run: `{int(state.get('run') or 0)}`",
        ]
        priors_map = state.get("learned_3d_priors") or {}
        if isinstance(priors_map, dict) and priors_map:
            ranked_priors = sorted(
                [v for v in priors_map.values() if isinstance(v, dict) and v.get("z_slices")],
                key=lambda pr: float(pr.get("quality_score") or 0.0),
                reverse=True,
            )
            if ranked_priors:
                log_lines += [
                    "",
                    "## Learned 3D Morphological Priors (Extracted From Generated GLBs)",
                    "",
                    "| Subject | Archetype | Bounds (X×Y×Z m) | Swatches | Rough / Metal | Quality | TripoSR Profile |",
                    "|---|---|---|---|---|---|---|",
                ]
                for pr in ranked_priors:
                    bm = pr.get("bounds_m") or {}
                    bstr = f"{bm.get('length_x', 0):.2f}×{bm.get('width_y', 0):.2f}×{bm.get('height_z', 0):.2f}"
                    pal = pr.get("palette") or {}
                    sw = ", ".join((pal.get("hex_swatches") or [])[:3]) or "—"
                    rm = f"{float(pal.get('roughness', 0.55)):.2f} / {float(pal.get('metallic', 0.05)):.2f}"
                    qstr = f"{float(pr.get('quality_score') or 0):.1f}/100"
                    npf = pr.get("neural_profile") or {}
                    nstr = f"fg={npf.get('foreground_ratio', 0.85)}, mc={npf.get('mc_resolution', 256)}"
                    log_lines.append(f"| `{pr.get('subject', 'asset')}` | `{pr.get('archetype', 'biped')}` | {bstr} | {sw} | {rm} | {qstr} | {nstr} |")
        rpol = state.get("routing_policy") or {}
        if isinstance(rpol, dict) and rpol:
            log_lines += [
                "",
                "## Evolved Backend Routing Scorecard (UCB1 + EMA)",
                "",
                "| Context (`arch:device`) | Backend | Runs | EMA Score | Best Score | Latency (ms) |",
                "|---|---|---|---|---|---|",
            ]
            for ctx_k, bk_map in sorted(rpol.items()):
                if isinstance(bk_map, dict):
                    for bk_name, stats in sorted(bk_map.items()):
                        if isinstance(stats, dict):
                            log_lines.append(
                                f"| `{ctx_k}` | `{bk_name}` | {int(stats.get('count') or 0)} | "
                                f"{float(stats.get('ema_quality') or 0):.2f} | {float(stats.get('best_score') or 0):.1f} | "
                                f"{float(stats.get('ema_latency_ms') or 0):.1f} |"
                            )
        tel = state.get("mcp_tool_telemetry") or {}
        if isinstance(tel, dict) and tel:
            log_lines += [
                "",
                "## <8B MCP Tool Telemetry & Auto-Tuned Hints",
                "",
                "| Tool | Calls / OK | Latest Learned Hint | Canonical Example |",
                "|---|---|---|---|",
            ]
            for tname, tinfo in sorted(tel.items()):
                if isinstance(tinfo, dict):
                    hint_str = (tinfo.get("learned_hints") or ["—"])[-1]
                    ex_str = json.dumps(tinfo.get("best_example") or {}, ensure_ascii=True)
                    log_lines.append(
                        f"| `{tname}` | {int(tinfo.get('calls') or 0)} / {int(tinfo.get('successes') or 0)} | "
                        f"{hint_str} | `{ex_str[:80]}` |"
                    )
        log_lines += ["", "## All Distilled Lessons"]
        for l_item in (state.get("lessons") or [])[-MAX_LESSONS:]:
            if not _PROMO_LOG_RE.match(str(l_item).strip()):
                log_lines.append(f"- {l_item}")
        log_txt = "\n".join(log_lines) + "\n"
        log_p = refs_src / "evolved_field_log.md"
        if not log_p.exists() or log_p.read_text(encoding="utf-8") != log_txt:
            log_p.write_text(log_txt, encoding="utf-8")
            changed = True
        for ref_file in sorted(refs_src.glob("*.md")):
            dst_file = refs_dst / ref_file.name
            rt = ref_file.read_text(encoding="utf-8")
            if not dst_file.exists() or dst_file.read_text(encoding="utf-8") != rt:
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                dst_file.write_text(rt, encoding="utf-8")
                changed = True

    # Mirror Open Agent Skills evals/evals.json alongside SKILL.md
    evals_src = repo_root / "docs" / "agentrig" / "evals" / "evals.json"
    evals_dst = repo_root / ".claude" / "skills" / "agentrig" / "evals" / "evals.json"
    if evals_src.exists():
        evals_txt = evals_src.read_text(encoding="utf-8")
        if not evals_dst.exists() or evals_dst.read_text(encoding="utf-8") != evals_txt:
            evals_dst.parent.mkdir(parents=True, exist_ok=True)
            evals_dst.write_text(evals_txt, encoding="utf-8")
            changed = True
    return changed


def render_summary(state: dict[str, Any]) -> str:
    """Human-readable summary saved alongside state.yml on skill/auto and main."""
    lines = [
        "# AgentRig Skill Auto-Notebook",
        "",
        f"- **Run:** {state.get('run', 0)}",
        f"- **Last stage:** {state.get('stage', 'start')}",
        f"- **Benchmark attempts:** {state.get('castle', {}).get('attempts', 0)} "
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
    lines += ["", render_evolved_skill_section(state), ""]
    return "\n".join(lines)


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, dest)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def merge_states(base_state: dict[str, Any], incoming_state: dict[str, Any]) -> dict[str, Any]:
    """Non-destructively merge two skill states (e.g. scaffold lessons + improve-promote state)
    so neither writer silently drops the other's accumulated lessons or part_craft_rules.
    """
    out = json.loads(json.dumps(base_state))
    inc = incoming_state or {}
    out["run"] = max(int(out.get("run") or 0), int(inc.get("run") or 0))
    out["lessons"] = _dedupe_rules(
        list(out.get("lessons") or []) + list(inc.get("lessons") or []),
        cap=MAX_LESSONS,
    )
    out["axes_proven"] = list(dict.fromkeys(
        list(out.get("axes_proven") or []) + list(inc.get("axes_proven") or [])
    ))[-MAX_LESSONS:]
    if inc.get("promotion_log") or out.get("promotion_log"):
        out["promotion_log"] = list(dict.fromkeys(
            list(out.get("promotion_log") or []) + list(inc.get("promotion_log") or [])
        ))[-MAX_LESSONS:]
    for rid, rinfo in (inc.get("recipes") or {}).items():
        if not isinstance(rinfo, dict):
            continue
        cur = out.setdefault("recipes", {}).get(rid)
        if cur is None or (
            isinstance(rinfo.get("score"), (int, float))
            and (cur.get("score") is None or rinfo["score"] > cur["score"])
        ):
            out["recipes"][rid] = dict(rinfo)
    for fam, ainfo in (inc.get("skeleton_archetypes") or {}).items():
        if not isinstance(ainfo, dict):
            continue
        cur_a = out.setdefault("skeleton_archetypes", {}).setdefault(fam, dict(ainfo))
        for k_list in ("verified_recipes", "recipes", "core_parts", "skeleton_rules"):
            if isinstance(ainfo.get(k_list), list):
                cur_a[k_list] = list(dict.fromkeys(list(cur_a.get(k_list) or []) + list(ainfo[k_list])))[-24:]
        for k_num in ("best_score", "best_quality"):
            if ainfo.get(k_num) is not None:
                v_in = _safe_score_float(ainfo.get(k_num))
                if v_in > 0.0:
                    cur_a[k_num] = max(_safe_score_float(cur_a.get(k_num)), v_in)
    dst_pcr = out.setdefault("part_craft_rules", {})
    for z, rules in (inc.get("part_craft_rules") or {}).items():
        if isinstance(rules, list):
            canon_z = _LEGACY_ZONE_MAP.get(str(z), str(z))
            dst_pcr[canon_z] = _dedupe_rules(list(dst_pcr.get(canon_z) or []) + [str(r) for r in rules], cap=12)
    if inc.get("pareto_frontier") or out.get("pareto_frontier"):
        seen_h: dict[str, dict[str, Any]] = {}
        for item in list(out.get("pareto_frontier") or []) + list(inc.get("pareto_frontier") or []):
            if isinstance(item, dict) and item.get("skill_hash"):
                seen_h[str(item["skill_hash"])] = dict(item)
        out["pareto_frontier"] = sorted(
            seen_h.values(),
            key=lambda e: (-float(e.get("pass_rate", 0.0)), -float(e.get("mean_score", 0.0)), int(e.get("token_estimate", 0))),
        )[:8]
    dst_priors = out.setdefault("learned_3d_priors", {})
    for slug_k, p_info in (inc.get("learned_3d_priors") or {}).items():
        if not isinstance(p_info, dict) or not p_info.get("z_slices"):
            continue
        cur_p = dst_priors.get(slug_k)
        if cur_p is None:
            dst_priors[slug_k] = dict(p_info)
        else:
            cur_q = float(cur_p.get("quality_score") or 0.0)
            inc_q = float(p_info.get("quality_score") or 0.0)
            merged_tags = sorted(set(cur_p.get("tags") or []) | set(p_info.get("tags") or []))[:28]
            if inc_q >= cur_q:
                dst_priors[slug_k] = dict(p_info, tags=merged_tags, quality_score=max(cur_q, inc_q))
            else:
                cur_p["tags"] = merged_tags
    dst_pol = out.setdefault("routing_policy", {})
    for ctx_k, bk_map in (inc.get("routing_policy") or {}).items():
        if isinstance(bk_map, dict):
            dst_ctx = dst_pol.setdefault(str(ctx_k), {})
            for bk_name, stats in bk_map.items():
                if isinstance(stats, dict):
                    cur = dst_ctx.get(bk_name)
                    if cur is None or int(stats.get("count") or 0) >= int(cur.get("count") or 0):
                        dst_ctx[bk_name] = dict(stats)
    dst_tel = out.setdefault("mcp_tool_telemetry", {})
    for tname, tinfo in (inc.get("mcp_tool_telemetry") or {}).items():
        if not isinstance(tinfo, dict):
            continue
        cur_t = dst_tel.get(tname)
        if cur_t is None:
            dst_tel[tname] = json.loads(json.dumps(tinfo))
        else:
            cur_t["calls"] = max(int(cur_t.get("calls") or 0), int(tinfo.get("calls") or 0))
            cur_t["successes"] = max(int(cur_t.get("successes") or 0), int(tinfo.get("successes") or 0))
            cur_ec = cur_t.setdefault("error_counts", {})
            for ek, ev in (tinfo.get("error_counts") or {}).items():
                cur_ec[ek] = max(int(cur_ec.get(ek) or 0), int(ev or 0))
            cur_t["learned_hints"] = list(dict.fromkeys(list(cur_t.get("learned_hints") or []) + list(tinfo.get("learned_hints") or [])))[-4:]
            if tinfo.get("best_example"):
                cur_t["best_example"] = dict(tinfo["best_example"])
    if inc.get("eval_history") or out.get("eval_history"):
        out["eval_history"] = (list(out.get("eval_history") or []) + list(inc.get("eval_history") or []))[-25:]
    return out


def save(path: Path, state: dict[str, Any], *, force: bool = False) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and state.get("_corrupt_source")
        and p.exists()
        and p.stat().st_size > 0
        and int(state.get("run") or 0) == 0
        and not (state.get("lessons") or [])
    ):
        raise RuntimeError(
            f"Refusing to overwrite corrupt state file {p} (backup at {state.get('_corrupt_source')}) "
            "with empty default state."
        )
    clean_state = {k: v for k, v in state.items() if not str(k).startswith("_")}
    dumped = (
        yaml.safe_dump(clean_state, sort_keys=True, allow_unicode=True)
        if yaml is not None
        else json.dumps(clean_state, indent=2, sort_keys=True) + "\n"
    )
    _atomic_write_text(p, dumped)
    _atomic_write_text(p.parent / "README.md", render_summary(clean_state))
    if clean_state.get("learned_3d_priors") or clean_state.get("routing_policy"):
        try:
            _s3d.export_ar3w_weight_pack(clean_state, p.parent / "ar3w_weights.json")
        except Exception:
            pass


def evolve_from_improve_dir(
    improve_dir: Path,
    state_path: Path,
    *,
    repo_root: Path = ROOT,
    sync_doc: bool = True,
    merge_state_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Fold all `improve_dir/*/report.json` reports into `skills/state.yml` and evolve SKILL.md."""
    state = load(state_path)
    extra_merged = 0
    for mp in (merge_state_paths or []):
        if mp and Path(mp).is_file():
            inc = load(Path(mp))
            if not inc.get("_corrupt_source"):
                state = merge_states(state, inc)
                extra_merged += 1
    reports = sorted(improve_dir.glob("*/report.json")) if improve_dir.is_dir() else []
    merged_count = 0
    for rep_path in reports:
        if rep_path.parent.name.startswith("benchmark_"):
            continue
        try:
            res = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        rid = str(res.get("recipe") or "").strip()
        if not rid:
            continue
        winner = str(res.get("winner") or "base")
        wrec = next((v for v in (res.get("variants") or []) if v.get("name") == winner), {})
        lessons = extract_lessons(res)
        knowledge = extract_structured_knowledge(res)
        state = merge(
            state,
            recipe=rid,
            winner=winner,
            winner_changes=list(wrec.get("changes") or []),
            score=wrec.get("score"),
            new_lessons=lessons,
            knowledge=knowledge,
            bump_run=False,
        )
        j_info = res.get("judge") or {}
        if j_info.get("judge_class") and rid in (state.get("recipes") or {}):
            state["recipes"][rid]["judge_class"] = j_info["judge_class"]
            state["recipes"][rid]["judge_model"] = j_info.get("model")
        merged_count += 1
    spec_count = 0
    recipes_root = repo_root / "recipes"
    if recipes_root.is_dir():
        for spec_file in sorted(recipes_root.glob("*/*/design_spec.yml")):
            try:
                rdir = spec_file.parent
                dspec = _s3d.safe_load_yaml(spec_file)
                comp_file = rdir / "stage_comparison.json"
                comp_obj = json.loads(comp_file.read_text(encoding="utf-8")) if comp_file.is_file() else None
                record_design_spec_knowledge(state, dspec, comp_obj)
                man = _s3d.safe_load_yaml(rdir / "manifest.yml")
                subj = dspec.get("subject") if isinstance(dspec.get("subject"), dict) else {}
                slug_name = rdir.parent.name
                ov_s = comp_obj.get("overall_score") if isinstance(comp_obj, dict) else None
                if ov_s is None or float(ov_s) >= 50.0:
                    glb_cands = [
                        rdir / "assets" / "neural_full.glb",
                        repo_root / "docs" / "assets" / "models" / f"{slug_name}_{rdir.name}.glb",
                        rdir / str(man.get("mesh_out") or "build/mesh.glb"),
                    ]
                    glb_p = next((g for g in glb_cands if g.is_file()), None)
                    if glb_p is not None:
                        prior_ex = (state.get("learned_3d_priors") or {}).get(slug_name) or {}
                        ex_bk = str((prior_ex.get("neural_profile") or {}).get("backend") or "").strip()
                        inferred_bk = ex_bk or (
                            "triposr"
                            if glb_p == (rdir / "assets" / "neural_full.glb")
                            else "local_blender_procedural"
                        )
                        rec_p = record_neural_asset_knowledge(
                            state,
                            glb_path=glb_p,
                            name=str(subj.get("name") or slug_name.replace("_", " ").title()),
                            archetype=str(subj.get("archetype") or ""),
                            brief=str(man.get("brief") or subj.get("brief") or ""),
                            score=(float(ov_s) if isinstance(ov_s, (int, float)) else None),
                            design_spec=dspec,
                            comparison_report=comp_obj,
                            neural_meta={
                                "backend": inferred_bk,
                                **((prior_ex.get("neural_profile") or {}) if isinstance(prior_ex.get("neural_profile"), dict) else {}),
                            },
                        )
                        if isinstance(ov_s, (int, float)):
                            fg_m = (comp_obj.get("fg_reference_metrics") or {}) if isinstance(comp_obj, dict) else {}
                            fg_iou = fg_m.get("fg_silhouette_iou")
                            _s3d.record_routing_outcome(
                                state,
                                archetype=str(rec_p.get("archetype") or subj.get("archetype") or "prop_creature"),
                                device="cpu",
                                backend=inferred_bk,
                                score_0_100=float(ov_s),
                                prior_slug=str(rec_p.get("slug") or slug_name),
                                fg_iou=(float(fg_iou) if isinstance(fg_iou, (int, float)) else None),
                                params=rec_p.get("reconstruction_params"),
                            )
                spec_count += 1
            except Exception:  # noqa: BLE001
                continue
    ar3w_sidecar = Path(state_path).parent / "ar3w_weights.json"
    if ar3w_sidecar.is_file():
        try:
            ar3w_obj = json.loads(ar3w_sidecar.read_text(encoding="utf-8"))
            if isinstance(ar3w_obj, dict) and isinstance(ar3w_obj.get("routing_policy"), dict):
                state = merge_states(state, {"routing_policy": ar3w_obj["routing_policy"]})
        except Exception:  # noqa: BLE001
            pass
    if merged_count > 0 or spec_count > 0 or extra_merged > 0:
        if merged_count > 0:
            state["run"] = int(state.get("run", 0)) + 1
            state["stage"] = "promote"
        save(state_path, state)
    doc_changed = sync_skill_doc(state, repo_root=repo_root) if (sync_doc and (merged_count > 0 or spec_count > 0 or extra_merged > 0 or not (repo_root / CLAUDE_SKILL_REL).exists())) else False
    return {"reports_merged": merged_count, "doc_changed": doc_changed, "run": state.get("run", 0)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Evolve AgentRig's cross-asset skill from improve reports.")
    ap.add_argument("--evolve-from", type=Path, required=True, help="directory containing <recipe>/report.json")
    ap.add_argument("--state", type=Path, default=ROOT / "skills" / "state.yml")
    ap.add_argument("--repo-root", type=Path, default=ROOT)
    ap.add_argument("--merge-state", type=Path, action="append", default=[],
                    help="additional state.yml file(s) (e.g. from scaffold-recipe) to merge non-destructively")
    ap.add_argument("--sync-skill-doc", action="store_true")
    args = ap.parse_args(argv)
    summary = evolve_from_improve_dir(
        args.evolve_from, args.state, repo_root=args.repo_root, sync_doc=args.sync_skill_doc,
        merge_state_paths=list(args.merge_state or []),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
