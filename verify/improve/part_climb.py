"""Generic, zero-hardcoding part-by-part hill-climbing and automatic part locking.

Discovers logical parts dynamically from any asset (YAML/JSON blueprint parts,
Python mesh.py builder functions/mesh names, BoneDry .bd part declarations, or
exported GLB/critic names), tracks per-part 0-100 craftsmanship scores and
"what is missing to reach 100" across rounds and runs, automatically locks
parts once they reach >= lock_threshold (default 99/100) with zero major
defects, and mechanically restores locked parts if an LLM rewrite touches them.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_LOCK_THRESHOLD = 99.0
LEDGER_FILENAME = "parts_state.json"
MAX_DISCOVERED_PARTS = 24

_PY_NAME_RE = re.compile(
    r"""(?:add_part|Part|mesh_name|part_name|box_beveled|lathe|loft|extrude_poly|sphere|cone|torus|capsule|cylinder|tube)\s*\(\s*["']([A-Za-z0-9_.-]{2,48})["']"""
    r"""|(?:name|part)\s*=\s*["']([A-Za-z0-9_.-]{2,48})["']"""
)
_BD_PART_RE = re.compile(
    r"""\b(?:part_[a-z0-9_]+|equip|cloth|hair|weapon|shield)\s*\(\s*["']([A-Za-z0-9_.-]{2,48})["']"""
    r"""|\bpart_([a-z0-9_]{2,48})\s*\(""",
    re.IGNORECASE,
)


def _bd_match_name(m: re.Match[str]) -> str:
    return m.group(1) or m.group(2) or ""


def _norm_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().lower()).strip("_")


def _dedupe(items: list[str], limit: int = MAX_DISCOVERED_PARTS) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = str(raw or "").strip()
        k = _norm_key(s)
        if not s or not k or k in seen:
            continue
        seen.add(k)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def discover_parts(
    *,
    mesh_text: str | None = None,
    is_blueprint: bool = False,
    pack_text: str | None = None,
    verdict: dict | None = None,
    manifest: dict | None = None,
) -> list[str]:
    """Dynamically discover all named parts of any 3D asset with zero hardcoded part lists."""
    found: list[str] = []

    # 1. Explicit manifest part list if authored (optional)
    if isinstance(manifest, dict):
        for p in manifest.get("parts") or []:
            if isinstance(p, str):
                found.append(p)
            elif isinstance(p, dict) and p.get("name"):
                found.append(str(p["name"]))

    # 2. Declarative YAML/JSON blueprint (`parts[].name`)
    if mesh_text and is_blueprint:
        try:
            doc = yaml.safe_load(mesh_text)
            if isinstance(doc, dict):
                for entry in doc.get("parts") or []:
                    if isinstance(entry, dict) and entry.get("name"):
                        found.append(str(entry["name"]))
        except Exception:  # noqa: BLE001
            pass

    # 3. Procedural Python mesh.py (builder functions + named part/mesh calls)
    if mesh_text and not is_blueprint:
        try:
            tree = ast.parse(mesh_text)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    fn = node.name
                    if fn in ("main",):
                        continue
                    for pref in ("build_", "make_", "add_", "sculpt_"):
                        if fn.startswith(pref) and len(fn) > len(pref):
                            cand = fn[len(pref):]
                            # Skip whole-asset top-level entrypoints when sub-parts also exist
                            if cand not in ("mesh", "asset", "scene", "model"):
                                found.append(cand)
                            break
        except SyntaxError:
            pass
        for m in _PY_NAME_RE.finditer(mesh_text):
            val = m.group(1) or m.group(2)
            if val and not val.endswith((".glb", ".png", ".yml", ".json")):
                found.append(val)

    # 4. BoneDry .bd named part/equip/cloth/hair calls
    if pack_text:
        for m in _BD_PART_RE.finditer(pack_text):
            nm = _bd_match_name(m)
            if nm:
                found.append(nm)

    # 5. Exported GLB mesh names & deterministic Rust kit_critic part names
    if isinstance(verdict, dict):
        glb = verdict.get("glb")
        if isinstance(glb, dict):
            for nm in glb.get("mesh_names") or []:
                found.append(str(nm))
        kc = verdict.get("kit_critic")
        if isinstance(kc, dict):
            for f in kc.get("findings") or []:
                if isinstance(f, dict) and f.get("part") and f["part"] not in ("asset", "mesh", "rig"):
                    found.append(str(f["part"]))

    return _dedupe(found)


def load_ledger(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        parts = data.get("parts") if isinstance(data, dict) else None
        if isinstance(parts, dict):
            return {str(k): dict(v) for k, v in parts.items() if isinstance(v, dict)}
    except Exception:  # noqa: BLE001
        pass
    return {}


def save_ledger(path: Path, ledger: dict[str, dict[str, Any]], *, lock_threshold: float = DEFAULT_LOCK_THRESHOLD) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "lock_threshold": lock_threshold,
        "locked_count": sum(1 for v in ledger.values() if v.get("locked")),
        "total_parts": len(ledger),
        "parts": ledger,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def update_ledger(
    prev_ledger: dict[str, dict[str, Any]] | None,
    parts: list[str],
    critique: dict | None,
    verdict: dict | None,
    *,
    lock_threshold: float = DEFAULT_LOCK_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    """Fuse VLM per-part scores + kit_critic geometric findings into an updated Part Ledger."""
    ledger: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in (prev_ledger or {}).items() if isinstance(v, dict)
    }

    # Index canonical names by normalized key
    norm_to_name: dict[str, str] = {}
    for p in list(ledger.keys()) + list(parts):
        nk = _norm_key(p)
        if nk and nk not in norm_to_name:
            norm_to_name[nk] = p
        if p not in ledger:
            ledger[p] = {
                "score": None,
                "best_score": None,
                "locked": False,
                "missing": "",
                "major_defects": 0,
                "history": [],
            }

    # Collect per-part VLM scores & missing hints
    raw_ps = (critique or {}).get("part_scores") if isinstance(critique, dict) else None
    vlm_by_norm: dict[str, tuple[float | None, str]] = {}
    if isinstance(raw_ps, dict):
        for k, val in raw_ps.items():
            nk = _norm_key(k)
            if not nk:
                continue
            if nk not in norm_to_name:
                norm_to_name[nk] = str(k).strip()
                ledger[norm_to_name[nk]] = {
                    "score": None, "best_score": None, "locked": False,
                    "missing": "", "major_defects": 0, "history": [],
                }
            if isinstance(val, dict):
                sc = val.get("score")
                try:
                    sc_f = max(0.0, min(100.0, float(sc))) if sc is not None else None
                except (TypeError, ValueError):
                    sc_f = None
                miss = str(val.get("missing") or "").strip()[:200]
                vlm_by_norm[nk] = (sc_f, miss)
            else:
                try:
                    vlm_by_norm[nk] = (max(0.0, min(100.0, float(val))), "")
                except (TypeError, ValueError):
                    pass

    # Collect deterministic kit_critic & visual defect counts per part
    major_by_norm: dict[str, int] = {}
    minor_by_norm: dict[str, int] = {}
    hint_by_norm: dict[str, list[str]] = {}

    def _add_issue(part_name: str, severity: str, msg: str) -> None:
        nk = _norm_key(part_name)
        if not nk:
            return
        # Match exact or substring to known discovered parts
        target_nk = nk if nk in norm_to_name else next(
            (known for known in norm_to_name if known in nk or nk in known),
            None,
        )
        if not target_nk:
            return
        if severity == "major":
            major_by_norm[target_nk] = major_by_norm.get(target_nk, 0) + 1
        else:
            minor_by_norm[target_nk] = minor_by_norm.get(target_nk, 0) + 1
        if msg:
            hint_by_norm.setdefault(target_nk, []).append(msg[:140])

    def _fmt_issue(item: dict) -> str:
        issue = str(item.get("issue") or "").strip()
        hint = str(item.get("fix_hint") or "").strip()
        if issue and hint and hint.lower() not in issue.lower():
            return f"{issue} -> {hint}"
        return hint or issue

    if isinstance(critique, dict):
        for d in critique.get("defects") or []:
            if isinstance(d, dict):
                _add_issue(
                    str(d.get("part") or ""),
                    str(d.get("severity") or "minor").lower(),
                    _fmt_issue(d),
                )
    if isinstance(verdict, dict):
        kc = verdict.get("kit_critic")
        if isinstance(kc, dict):
            for f in kc.get("findings") or []:
                if isinstance(f, dict):
                    _add_issue(
                        str(f.get("part") or ""),
                        str(f.get("severity") or "minor").lower(),
                        _fmt_issue(f),
                    )

    overall_craft = (critique or {}).get("craftsmanship_score") if isinstance(critique, dict) else None

    for name, rec in ledger.items():
        nk = _norm_key(name)
        maj = major_by_norm.get(nk, 0)
        minr = minor_by_norm.get(nk, 0)
        vlm_sc, vlm_miss = vlm_by_norm.get(nk, (None, ""))

        if vlm_sc is not None:
            # Apply deterministic geometric deductions on top of VLM score
            score = round(max(0.0, min(100.0, vlm_sc - 8.0 * maj - 2.0 * minr)), 1)
        elif overall_craft is not None and (maj > 0 or minr > 0):
            score = round(max(0.0, min(100.0, float(overall_craft) - 10.0 * maj - 3.0 * minr)), 1)
        else:
            score = rec.get("score")

        if score is not None:
            rec["score"] = score
            prev_best = rec.get("best_score")
            rec["best_score"] = max(float(prev_best), score) if prev_best is not None else score
            hist = list(rec.get("history") or [])
            hist.append(score)
            rec["history"] = hist[-12:]

        rec["major_defects"] = maj
        hints = [h for h in ([vlm_miss] + hint_by_norm.get(nk, [])) if h]
        if hints:
            rec["missing"] = "; ".join(dict.fromkeys(hints))[:240]
        elif score is not None and score >= lock_threshold and maj == 0:
            rec["missing"] = ""

        # Automatic lock once part hits >= lock_threshold with zero major defects;
        # keep previously locked parts locked unless a major defect regressed them.
        if score is not None and score >= lock_threshold and maj == 0:
            rec["locked"] = True
        elif rec.get("locked") and maj > 0:
            rec["locked"] = False

    return ledger


_JOINT_RECONCILE_KEYWORDS = (
    "gap", "floating", "detach", "attach", "seam", "proportion",
    "scale", "oversize", "undersize", "intersect", "clip", "penetrat",
    "alignment", "offset", "ground", "disconnect",
)


def reconcile_locked_parts(
    ledger: dict[str, dict[str, Any]] | None,
    defects: list[dict[str, Any]] | None = None,
    *,
    round_no: int = 1,
    reconcile_interval: int = 3,
) -> tuple[list[str], list[str], str]:
    """Guard against greedy part-locking trapping global proportions or socket joints.

    Returns `(effective_locked, temporarily_unlocked, reason)`.
    - Unlocks specific locked parts referenced by socket/gap/proportion defects.
    - Every `reconcile_interval` rounds when unlocked work remains, opens a global
      proportion-reconciliation pass across locked structural hubs if needed.
    """
    locked = locked_part_names(ledger)
    if not locked:
        return [], [], ""

    unlocked_norms: set[str] = set()
    reasons: list[str] = []
    for d in defects or []:
        if not isinstance(d, dict):
            continue
        part_s = str(d.get("part") or "").strip()
        txt = f"{part_s} {d.get('issue') or ''} {d.get('fix_hint') or ''}".lower()
        if not any(kw in txt for kw in _JOINT_RECONCILE_KEYWORDS):
            continue
        matched = False
        pnk = _norm_key(part_s)
        for lp in locked:
            lnk = _norm_key(lp)
            if (pnk and (pnk == lnk or lnk in pnk or pnk in lnk)) or (lp.lower() in txt) or (lnk.replace("_", " ") in txt):
                unlocked_norms.add(lnk)
                matched = True
        if not matched and ("proportion" in txt or "floating" in txt or "gap" in txt):
            # Whole-asset junction/proportion issue: allow anchor hubs to adjust
            for lp in locked:
                lnk = _norm_key(lp)
                if any(hub in lnk for hub in ("torso", "pelvis", "chest", "root", "body", "spine", "head")):
                    unlocked_norms.add(lnk)
            reasons.append("global proportion/socket defect")

    if unlocked_norms:
        reasons.append("joint/proportion defect overlap")
    elif reconcile_interval > 0 and round_no >= reconcile_interval and (round_no % reconcile_interval == 0):
        has_unlocked = any(
            isinstance(v, dict) and not v.get("locked")
            for v in (ledger or {}).values()
        )
        if has_unlocked:
            for lp in locked[:2]:
                unlocked_norms.add(_norm_key(lp))
            reasons.append(f"periodic global harmony pass (round {round_no})")

    if not unlocked_norms:
        return locked, [], ""

    eff_locked = [p for p in locked if _norm_key(p) not in unlocked_norms]
    reconciled = [p for p in locked if _norm_key(p) in unlocked_norms]
    return eff_locked, reconciled, "; ".join(dict.fromkeys(reasons))


def locked_part_names(ledger: dict[str, dict[str, Any]] | None) -> list[str]:
    if not ledger:
        return []
    return sorted(k for k, v in ledger.items() if isinstance(v, dict) and v.get("locked"))


def select_focus_parts(
    ledger: dict[str, dict[str, Any]] | None,
    *,
    max_focus: int = 3,
    lock_threshold: float = DEFAULT_LOCK_THRESHOLD,
) -> list[dict[str, Any]]:
    """Return the lowest-scoring unlocked parts to focus the next hill-climbing step on."""
    if not ledger:
        return []
    cands: list[tuple[float, str, dict[str, Any]]] = []
    for name, rec in ledger.items():
        if not isinstance(rec, dict) or rec.get("locked"):
            continue
        sc = rec.get("score")
        sort_sc = float(sc) if sc is not None else 70.0
        if sort_sc < lock_threshold or int(rec.get("major_defects") or 0) > 0:
            cands.append((sort_sc, name, rec))
    cands.sort(key=lambda x: (x[0], x[1]))
    out: list[dict[str, Any]] = []
    for sc, name, rec in cands[:max_focus]:
        out.append({
            "name": name,
            "part": name,
            "score": rec.get("score"),
            "missing": str(rec.get("missing") or "").strip(),
            "major_defects": int(rec.get("major_defects") or 0),
        })
    return out


def format_part_directive(
    ledger: dict[str, dict[str, Any]] | None,
    *,
    max_focus: int = 3,
    lock_threshold: float = DEFAULT_LOCK_THRESHOLD,
) -> str:
    """Render a compact, generic prompt block instructing the LLM what to freeze and what to refine."""
    if not ledger:
        return ""
    locked = locked_part_names(ledger)
    focus = select_focus_parts(ledger, max_focus=max_focus, lock_threshold=lock_threshold)
    if not locked and not focus:
        return ""
    lines = ["PART-BY-PART HILL-CLIMBING LEDGER (generic, discovered from this asset):"]
    if locked:
        locked_desc = ", ".join(
            f"{p} ({ledger[p].get('score', lock_threshold):.0f}/100)" for p in locked
        )
        lines.append(
            f"- LOCKED / PERFECT PARTS (>= {lock_threshold:.0f}/100) — DO NOT MODIFY OR REMOVE: "
            f"{locked_desc}. Keep these parts byte-for-byte identical; edits to locked parts are reverted automatically."
        )
    if focus:
        lines.append("- FOCUS PARTS TO PUSH TOWARD 100/100 THIS ROUND:")
        for f in focus:
            sc_s = f"{f['score']:.0f}/100" if f["score"] is not None else "unscored"
            miss = f["missing"] or "add crisp secondary/tertiary geometry, clean seams, and PBR surface detail"
            lines.append(f"  * {f['part']} ({sc_s}): missing -> {miss}")
    return "\n".join(lines)


def _effective_baseline_score(rec: dict[str, Any] | None) -> float | None:
    """Return the higher of current score and persisted previous-run best_score."""
    if not isinstance(rec, dict):
        return None
    vals = [float(v) for v in (rec.get("score"), rec.get("best_score")) if v is not None]
    return max(vals) if vals else None


def evaluate_part_progress(
    base_ledger: dict[str, dict[str, Any]] | None,
    cand_ledger: dict[str, dict[str, Any]] | None,
    focus_parts: list[str],
    *,
    min_delta: float = 1.0,
) -> dict[str, Any]:
    """Compare candidate per-part scores against base/previous-run scores."""
    if not base_ledger or not cand_ledger:
        return {
            "locked_regressed": [],
            "focus_delta": 0.0,
            "max_part_delta": 0.0,
            "improved_parts": [],
            "improved_map": {},
        }

    locked_regressed: list[str] = []
    for p in locked_part_names(base_ledger):
        b_sc = base_ledger.get(p, {}).get("score")
        c_rec = cand_ledger.get(p, {})
        c_sc = c_rec.get("score")
        if int(c_rec.get("major_defects") or 0) > 0:
            locked_regressed.append(p)
        elif b_sc is not None and c_sc is not None and float(c_sc) < float(b_sc) - 1.5:
            locked_regressed.append(p)

    # Measure mean delta over focus_parts (or all unlocked parts)
    deltas: list[float] = []
    targets = focus_parts or [k for k in base_ledger if not base_ledger[k].get("locked")]
    for p in targets:
        b_sc = _effective_baseline_score(base_ledger.get(p))
        c_sc = cand_ledger.get(p, {}).get("score")
        if b_sc is not None and c_sc is not None:
            deltas.append(float(c_sc) - float(b_sc))

    # Track ALL unlocked parts that improved by >= min_delta (e.g. 95 -> 96) without new major defects
    improved: list[str] = []
    improved_map: dict[str, dict[str, float]] = {}
    max_delta = 0.0
    for p, b_rec in base_ledger.items():
        if not isinstance(b_rec, dict) or b_rec.get("locked"):
            continue
        b_sc = _effective_baseline_score(b_rec)
        c_rec = cand_ledger.get(p) or {}
        c_sc = c_rec.get("score")
        if b_sc is None or c_sc is None:
            continue
        b_maj = int(b_rec.get("major_defects") or 0)
        c_maj = int(c_rec.get("major_defects") or 0)
        d = round(float(c_sc) - float(b_sc), 2)
        if d > max_delta:
            max_delta = d
        if d >= min_delta and c_maj <= b_maj:
            improved.append(f"{p} ({b_sc:.0f}->{float(c_sc):.0f})")
            improved_map[p] = {"from": round(float(b_sc), 1), "to": round(float(c_sc), 1), "delta": round(d, 1)}

    mean_delta = (sum(deltas) / len(deltas)) if deltas else 0.0
    return {
        "locked_regressed": locked_regressed,
        "focus_delta": round(mean_delta, 2),
        "max_part_delta": round(max_delta, 2),
        "improved_parts": improved,
        "improved_map": improved_map,
    }


def select_promoted_components(
    base_ledger: dict[str, dict[str, Any]] | None,
    candidate_records: list[dict[str, Any]],
    *,
    base_score: int = 0,
    base_major_defects: int = 0,
    min_delta: float = 1.0,
    lock_threshold: float = DEFAULT_LOCK_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    """For each unlocked component, pick the highest-scoring non-regressing candidate that beat previous/base score.

    Returns `{part_name: {"variant", "from_score", "to_score", "delta", "locks_part"}}`
    for all `n` components that improved by at least `min_delta` (default +1.0, e.g. 95 -> 96).
    """
    if not base_ledger or not candidate_records:
        return {}

    def _rec_major(rec: dict[str, Any]) -> int:
        return sum(1 for d in (rec.get("visual_defects") or []) if d.get("severity") == "major")

    eligible: list[dict[str, Any]] = []
    for rec in candidate_records:
        if not isinstance(rec, dict) or rec.get("name") == "base":
            continue
        if rec.get("status") != "judged":
            continue
        if (rec.get("score") or 0) < base_score:
            continue
        prog = rec.get("part_progress") or {}
        if prog.get("locked_regressed"):
            continue
        if _rec_major(rec) > base_major_defects:
            continue
        if isinstance(rec.get("part_ledger"), dict):
            eligible.append(rec)

    if not eligible:
        return {}

    winners: dict[str, dict[str, Any]] = {}
    for part_name, b_rec in base_ledger.items():
        if not isinstance(b_rec, dict) or b_rec.get("locked"):
            continue
        b_ref = _effective_baseline_score(b_rec)
        if b_ref is None:
            continue
        b_maj = int(b_rec.get("major_defects") or 0)

        best_choice: tuple[tuple[float, float, int, int], dict[str, Any]] | None = None
        for rec in eligible:
            c_part = (rec.get("part_ledger") or {}).get(part_name)
            if not isinstance(c_part, dict):
                continue
            c_sc = c_part.get("score")
            if c_sc is None:
                continue
            c_sc_f = float(c_sc)
            c_maj = int(c_part.get("major_defects") or 0)
            if c_maj > b_maj:
                continue
            delta = round(c_sc_f - b_ref, 2)
            if delta < min_delta:
                continue
            rank_key = (
                c_sc_f,
                float(rec.get("quality_score") or 0.0),
                int(rec.get("score") or 0),
                -_rec_major(rec),
            )
            info = {
                "variant": str(rec["name"]),
                "from_score": round(b_ref, 1),
                "to_score": round(c_sc_f, 1),
                "delta": round(delta, 1),
                "locks_part": bool(c_sc_f >= lock_threshold and c_maj == 0),
            }
            if best_choice is None or rank_key > best_choice[0]:
                best_choice = (rank_key, info)

        if best_choice is not None:
            winners[part_name] = best_choice[1]

    return winners


# ---------------------------------------------------------------------------
# Mechanical Part-Lock Enforcement & Multi-Component Splicing
# ---------------------------------------------------------------------------

def enforce_blueprint_locks(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
) -> tuple[str, list[str]]:
    """Copy exact YAML/JSON definitions of `locked_parts` from `base_text` into `cand_text`."""
    if not locked_parts:
        return cand_text, []
    try:
        base_doc = yaml.safe_load(base_text)
        cand_doc = yaml.safe_load(cand_text)
    except Exception:  # noqa: BLE001
        return cand_text, []
    if not (isinstance(base_doc, dict) and isinstance(cand_doc, dict)):
        return cand_text, []
    base_parts = base_doc.get("parts")
    cand_parts = cand_doc.get("parts")
    if not (isinstance(base_parts, list) and isinstance(cand_parts, list)):
        return cand_text, []

    locked_norms = {_norm_key(p) for p in locked_parts}
    base_by_norm: dict[str, dict] = {}
    for entry in base_parts:
        if isinstance(entry, dict) and entry.get("name"):
            nk = _norm_key(str(entry["name"]))
            if nk in locked_norms:
                base_by_norm[nk] = entry

    if not base_by_norm:
        return cand_text, []

    restored: list[str] = []
    new_parts: list[Any] = []
    seen_locked: set[str] = set()
    for entry in cand_parts:
        if isinstance(entry, dict) and entry.get("name"):
            nk = _norm_key(str(entry["name"]))
            if nk in base_by_norm:
                seen_locked.add(nk)
                if entry != base_by_norm[nk]:
                    restored.append(str(base_by_norm[nk]["name"]))
                new_parts.append(base_by_norm[nk])
                continue
        new_parts.append(entry)

    # Re-insert any requested part that was absent in target
    for nk, orig in base_by_norm.items():
        if nk not in seen_locked:
            new_parts.append(orig)
            restored.append(str(orig["name"]))

    if not restored:
        return cand_text, []

    cand_doc["parts"] = new_parts
    stripped = cand_text.lstrip()
    if stripped.startswith("{"):
        return json.dumps(cand_doc, indent=2) + "\n", restored
    return yaml.safe_dump(cand_doc, sort_keys=False), restored


def _part_keys_from_call(call: ast.Call) -> tuple[set[str], set[str]]:
    """Extract (exact_norm_keys, fstring_prefixes) for a meshkit/builder call node."""
    exact: set[str] = set()
    prefixes: set[str] = set()

    def _add_name(raw: str, mirrored: bool = False) -> None:
        nk = _norm_key(raw)
        if not nk:
            return
        exact.add(nk)
        if mirrored:
            if nk.endswith("_l"):
                stem = nk[:-2]
                exact.add(stem)
                exact.add(stem + "_r")
            elif nk.endswith("_r"):
                stem = nk[:-2]
                exact.add(stem)
                exact.add(stem + "_l")

    def _inspect_call(c: ast.Call, mirrored: bool = False) -> None:
        # Unwrap asm.add(<prim>(...)) / asm.add_both(<prim>(...))
        fn_attr = c.func.attr if isinstance(c.func, ast.Attribute) else (c.func.id if isinstance(c.func, ast.Name) else "")
        is_mirror = mirrored or fn_attr == "add_both"
        if fn_attr in ("add", "add_both", "add_part") and c.args and isinstance(c.args[0], ast.Call):
            _inspect_call(c.args[0], mirrored=is_mirror)
        # First positional arg string or JoinedStr
        if c.args:
            a0 = c.args[0]
            if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                _add_name(a0.value, mirrored=is_mirror)
            elif isinstance(a0, ast.JoinedStr) and a0.values:
                v0 = a0.values[0]
                if isinstance(v0, ast.Constant) and isinstance(v0.value, str):
                    pk = _norm_key(v0.value)
                    if pk:
                        prefixes.add(pk)
        for kw in c.keywords:
            if kw.arg in ("name", "part", "part_name", "mesh_name") and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                _add_name(kw.value.value, mirrored=is_mirror)

    _inspect_call(call)
    return exact, prefixes


def _stmt_used_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _stmt_assigned_names(node: ast.AST) -> set[str]:
    if not isinstance(node, (ast.Assign, ast.AnnAssign)):
        return set()
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    out: set[str] = set()
    for t in targets:
        for n in ast.walk(t):
            if isinstance(n, ast.Name):
                out.add(n.id)
    return out


def _extract_python_part_spans(
    src: str,
    part_names: list[str],
) -> dict[str, tuple[int, int, str, str]]:
    """Locate AST line spans `(start_0idx, end_excl, snippet, canonical_part_label)` for `part_names`.

    Supports both:
      1. Top-level builder functions (`def build_helmet()`, `def helmet()`, etc.)
      2. Individual part statements inside a builder function (`asm.add(loft("helmet_plume", ...))`,
         `asm.add_both(...)`, or `for` loops emitting `f"fauld_tier_{k}"`), including any exclusive
         immediately-preceding helper variable assignment (e.g. `crest_poly = [...]`).
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {}

    lines = src.splitlines(keepends=True)
    target_by_norm = {_norm_key(p): p for p in part_names if _norm_key(p)}
    if not target_by_norm:
        return {}

    def _match_fn(fn_name: str) -> str | None:
        nk = _norm_key(fn_name)
        if nk in target_by_norm:
            return nk
        for pref in ("build_", "make_", "add_", "sculpt_"):
            if nk.startswith(pref) and nk[len(pref):] in target_by_norm:
                return nk[len(pref):]
        return None

    spans: dict[str, tuple[int, int, str, str]] = {}

    # 1. Top-level builder functions
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            matched_nk = _match_fn(node.name)
            if matched_nk:
                start = min([d.lineno for d in node.decorator_list] + [node.lineno]) - 1
                end = node.end_lineno or node.lineno
                spans[matched_nk] = (start, end, "".join(lines[start:end]), target_by_norm[matched_nk])

    # 2. Statements inside function bodies (for meshkit AssemblyBuilder scripts like biped/v4/mesh.py)
    for fn_node in tree.body:
        if not isinstance(fn_node, ast.FunctionDef):
            continue
        body = fn_node.body
        # Precompute variable usage counts across statements in this function
        stmt_uses = [_stmt_used_names(st) for st in body]
        for idx, st in enumerate(body):
            exact_keys: set[str] = set()
            prefix_keys: set[str] = set()
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                exact_keys, prefix_keys = _part_keys_from_call(st.value)
            elif isinstance(st, ast.For):
                for sub in ast.walk(st):
                    if isinstance(sub, ast.Call):
                        ek, pk = _part_keys_from_call(sub)
                        exact_keys |= ek
                        prefix_keys |= pk
            else:
                continue

            matched_nks: set[str] = set()
            for ek in exact_keys:
                if ek in target_by_norm:
                    matched_nks.add(ek)
            for pk in prefix_keys:
                for tnk in target_by_norm:
                    if tnk == pk or tnk.startswith(pk + "_") or tnk.startswith(pk):
                        matched_nks.add(tnk)
            if not matched_nks:
                continue

            # Expand upward to include immediately-preceding helper assignments used ONLY by this statement
            start_idx = idx
            while start_idx > 0:
                prev_st = body[start_idx - 1]
                assigned = _stmt_assigned_names(prev_st)
                if not assigned:
                    break
                cur_used = set().union(*stmt_uses[start_idx:idx + 1])
                other_used = set().union(*(stmt_uses[j] for j in range(len(body)) if j < start_idx - 1 or j > idx)) if len(body) > (idx - start_idx + 2) else set()
                if (assigned & cur_used) and not (assigned & other_used):
                    start_idx -= 1
                else:
                    break

            start_line = body[start_idx].lineno - 1
            end_line = st.end_lineno or st.lineno
            snippet = "".join(lines[start_line:end_line])
            for mnk in matched_nks:
                if mnk not in spans:
                    spans[mnk] = (start_line, end_line, snippet, target_by_norm[mnk])

    return spans


def splice_python_parts(
    target_text: str,
    source_text: str,
    part_names: list[str],
) -> tuple[str, list[str]]:
    """Copy exact AST spans for `part_names` from `source_text` into `target_text`."""
    if not part_names:
        return target_text, []
    src_spans = _extract_python_part_spans(source_text, part_names)
    if not src_spans:
        return target_text, []
    dst_spans = _extract_python_part_spans(target_text, list(part_names))
    if not dst_spans:
        return target_text, []

    # Deduplicate overlapping target spans (e.g. a `for` loop or `add_both` matching multiple part names)
    repl_by_range: dict[tuple[int, int], tuple[str, list[str]]] = {}
    for nk, (d_start, d_end, d_snip, label) in dst_spans.items():
        if nk not in src_spans:
            continue
        _, _, s_snip, _ = src_spans[nk]
        if s_snip == d_snip:
            continue
        rng = (d_start, d_end)
        if rng not in repl_by_range:
            repl_by_range[rng] = (s_snip, [label])
        else:
            repl_by_range[rng][1].append(label)

    if not repl_by_range:
        return target_text, []

    # Reject any overlapping ranges safely
    ordered = sorted(repl_by_range.items(), key=lambda kv: kv[0][0])
    non_overlap: list[tuple[int, int, str, list[str]]] = []
    last_end = -1
    for (start, end), (snip, labels) in ordered:
        if start < last_end:
            continue
        non_overlap.append((start, end, snip, labels))
        last_end = end

    out_lines = target_text.splitlines(keepends=True)
    spliced: list[str] = []
    for start, end, snip, labels in sorted(non_overlap, key=lambda r: r[0], reverse=True):
        out_lines[start:end] = snip.splitlines(keepends=True)
        spliced.extend(labels)

    merged = "".join(out_lines)
    try:
        ast.parse(merged)
    except SyntaxError:
        return target_text, []
    return merged, list(dict.fromkeys(reversed(spliced)))


def enforce_python_locks(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
) -> tuple[str, list[str]]:
    """Restore exact Python builder functions or meshkit part statements matching locked parts via AST."""
    return splice_python_parts(cand_text, base_text, locked_parts)


def enforce_bd_locks(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
) -> tuple[str, list[str]]:
    """Copy exact `.bd` call lines for `locked_parts` from `base_text` into `cand_text`."""
    if not locked_parts:
        return cand_text, []
    locked_norms = {_norm_key(p) for p in locked_parts}
    base_by_norm: dict[str, str] = {}
    for line in base_text.splitlines():
        m = _BD_PART_RE.search(line)
        if m:
            nm = _bd_match_name(m)
            nk = _norm_key(nm)
            if nk in locked_norms and nk not in base_by_norm:
                base_by_norm[nk] = line

    if not base_by_norm:
        return cand_text, []

    restored: list[str] = []
    out_lines: list[str] = []
    for line in cand_text.splitlines():
        m = _BD_PART_RE.search(line)
        if m:
            nm = _bd_match_name(m)
            nk = _norm_key(nm)
            if nk in base_by_norm and line != base_by_norm[nk]:
                out_lines.append(base_by_norm[nk])
                restored.append(nm)
                continue
        out_lines.append(line)

    if not restored:
        return cand_text, []
    trailing = "\n" if cand_text.endswith("\n") else ""
    return "\n".join(out_lines) + trailing, restored


def splice_parts(
    target_text: str,
    source_text: str,
    part_names: list[str],
    *,
    kind: str,
) -> tuple[str, list[str]]:
    """Splice exact definitions for `part_names` from `source_text` into `target_text`."""
    if kind == "blueprint":
        return enforce_blueprint_locks(source_text, target_text, part_names)
    if kind in ("mesh", "python"):
        return splice_python_parts(target_text, source_text, part_names)
    if kind == "bd":
        return enforce_bd_locks(source_text, target_text, part_names)
    return target_text, []


def enforce_locked_parts(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
    *,
    kind: str,
) -> tuple[str, list[str]]:
    """Dispatch hard lock restoration by source kind (`blueprint`, `mesh`, or `bd`)."""
    return splice_parts(cand_text, base_text, locked_parts, kind=kind)


def merge_promoted_components(
    base_text: str,
    candidate_texts: dict[str, str],
    promoted_components: dict[str, dict[str, Any]],
    *,
    kind: str,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Replace all `n` promoted components in `base_text` with their respective winning candidate definitions.

    Returns `(merged_text, applied_components)` containing only the components whose definitions
    actually spliced cleanly and modified `merged_text`.
    """
    if not promoted_components or not candidate_texts:
        return base_text, {}

    by_variant: dict[str, list[str]] = {}
    for part_name, info in promoted_components.items():
        vname = str(info.get("variant") or "")
        if vname and vname in candidate_texts:
            by_variant.setdefault(vname, []).append(part_name)

    merged = base_text
    applied: dict[str, dict[str, Any]] = {}
    for vname in sorted(by_variant):
        parts = by_variant[vname]
        new_text, spliced = splice_parts(merged, candidate_texts[vname], parts, kind=kind)
        if spliced and new_text != merged:
            merged = new_text
            spliced_norms = {_norm_key(s) for s in spliced}
            for p in parts:
                if _norm_key(p) in spliced_norms:
                    applied[p] = promoted_components[p]
    return merged, applied
