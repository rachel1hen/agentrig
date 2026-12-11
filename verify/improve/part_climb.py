"""Generic, zero-hardcoding part-by-part hill-climbing and automatic part locking.

Discovers logical parts dynamically from any asset (YAML/JSON blueprint parts,
Python mesh.py builder functions/mesh names, BoneDry .bd part declarations, or
exported GLB/critic names), tracks per-part 0-100 craftsmanship scores and
"what is missing to reach 100" across rounds and runs, automatically locks
parts once they reach >= lock_threshold (default 98/100) with zero major
defects, and mechanically restores locked parts if an LLM rewrite touches them.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_LOCK_THRESHOLD = 98.0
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


def evaluate_part_progress(
    base_ledger: dict[str, dict[str, Any]] | None,
    cand_ledger: dict[str, dict[str, Any]] | None,
    focus_parts: list[str],
) -> dict[str, Any]:
    """Compare candidate per-part scores against base: check locked stability and focus-part gain."""
    if not base_ledger or not cand_ledger:
        return {"locked_regressed": [], "focus_delta": 0.0, "improved_parts": []}

    locked_regressed: list[str] = []
    for p in locked_part_names(base_ledger):
        b_sc = base_ledger.get(p, {}).get("score")
        c_rec = cand_ledger.get(p, {})
        c_sc = c_rec.get("score")
        if int(c_rec.get("major_defects") or 0) > 0:
            locked_regressed.append(p)
        elif b_sc is not None and c_sc is not None and float(c_sc) < float(b_sc) - 1.5:
            locked_regressed.append(p)

    deltas: list[float] = []
    improved: list[str] = []
    targets = focus_parts or [k for k in base_ledger if not base_ledger[k].get("locked")]
    for p in targets:
        b_sc = base_ledger.get(p, {}).get("score")
        c_sc = cand_ledger.get(p, {}).get("score")
        if b_sc is not None and c_sc is not None:
            d = float(c_sc) - float(b_sc)
            deltas.append(d)
            if d >= 2.0:
                improved.append(f"{p} ({b_sc:.0f}->{c_sc:.0f})")

    mean_delta = (sum(deltas) / len(deltas)) if deltas else 0.0
    return {
        "locked_regressed": locked_regressed,
        "focus_delta": round(mean_delta, 2),
        "improved_parts": improved,
    }


# ---------------------------------------------------------------------------
# Mechanical Part-Lock Enforcement (restores frozen parts verbatim)
# ---------------------------------------------------------------------------

def enforce_blueprint_locks(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
) -> tuple[str, list[str]]:
    """Restore exact YAML/JSON definitions of all locked parts from `base_text` into `cand_text`."""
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

    # Re-insert any locked part the LLM accidentally deleted
    for nk, orig in base_by_norm.items():
        if nk not in seen_locked:
            new_parts.append(orig)
            restored.append(str(orig["name"]))

    if not restored:
        return cand_text, []

    cand_doc["parts"] = new_parts
    # Preserve JSON formatting if candidate was JSON, otherwise clean YAML
    stripped = cand_text.lstrip()
    if stripped.startswith("{"):
        return json.dumps(cand_doc, indent=2) + "\n", restored
    return yaml.safe_dump(cand_doc, sort_keys=False), restored


def enforce_python_locks(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
) -> tuple[str, list[str]]:
    """Restore exact top-level Python builder functions matching locked parts via AST."""
    if not locked_parts:
        return cand_text, []
    try:
        base_tree = ast.parse(base_text)
        cand_tree = ast.parse(cand_text)
    except SyntaxError:
        return cand_text, []

    locked_by_norm = {_norm_key(p): p for p in locked_parts}

    def _matches_locked(fn_name: str) -> str | None:
        nk = _norm_key(fn_name)
        if nk in locked_by_norm:
            return locked_by_norm[nk]
        for pref in ("build_", "make_", "add_", "sculpt_"):
            if nk.startswith(pref) and nk[len(pref):] in locked_by_norm:
                return locked_by_norm[nk[len(pref):]]
        return None

    base_lines = base_text.splitlines(keepends=True)
    base_funcs: dict[str, tuple[str, str]] = {}
    for node in base_tree.body:
        if isinstance(node, ast.FunctionDef):
            matched_part = _matches_locked(node.name)
            if matched_part:
                start = (min([d.lineno for d in node.decorator_list] + [node.lineno])) - 1
                end = node.end_lineno or node.lineno
                base_funcs[node.name] = ("".join(base_lines[start:end]), matched_part)

    if not base_funcs:
        return cand_text, []

    cand_lines = cand_text.splitlines(keepends=True)
    replacements: list[tuple[int, int, str, str]] = []
    for node in cand_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in base_funcs:
            start = (min([d.lineno for d in node.decorator_list] + [node.lineno])) - 1
            end = node.end_lineno or node.lineno
            cur_src = "".join(cand_lines[start:end])
            orig_src, part_label = base_funcs[node.name]
            if cur_src != orig_src:
                replacements.append((start, end, orig_src, part_label))

    if not replacements:
        return cand_text, []

    out_lines = list(cand_lines)
    restored: list[str] = []
    for start, end, orig_src, fn_name in sorted(replacements, key=lambda r: r[0], reverse=True):
        out_lines[start:end] = orig_src.splitlines(keepends=True)
        restored.append(fn_name)
    merged = "".join(out_lines)
    try:
        ast.parse(merged)
    except SyntaxError:
        return cand_text, []
    return merged, list(reversed(restored))


def enforce_bd_locks(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
) -> tuple[str, list[str]]:
    """Restore exact `.bd` call lines for any locked named part (`part_*`, `equip`, `cloth`, `hair`)."""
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


def enforce_locked_parts(
    base_text: str,
    cand_text: str,
    locked_parts: list[str],
    *,
    kind: str,
) -> tuple[str, list[str]]:
    """Dispatch hard lock restoration by source kind (`blueprint`, `mesh`, or `bd`)."""
    if kind == "blueprint":
        return enforce_blueprint_locks(base_text, cand_text, locked_parts)
    if kind in ("mesh", "python"):
        return enforce_python_locks(base_text, cand_text, locked_parts)
    if kind == "bd":
        return enforce_bd_locks(base_text, cand_text, locked_parts)
    return cand_text, []
