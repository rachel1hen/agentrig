#!/usr/bin/env python3
"""Coordinate-first spatial architect audit for 3D AgentRig blueprints.

Enables large billion-parameter frontier text models (e.g. 70B-600B+ DeepSeek/Qwen/Llama)
to inspect an assembled 3D blueprint purely from world coordinates, bounding boxes, radii,
and loft station tapers -- catching geometric absurdities (eyes bigger than the head,
upside-down skirts, straight-pipe limbs, missing brief features like long ears) and
coaching smaller builders/repair models with exact numeric coordinate fixes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

_HEAD_RE = re.compile(r"(?:^|_)(?:head|skull|cranium)(?:_|$|\d)", re.I)
_EYE_RE = re.compile(r"(?:^|_)(?:eye|eyeball)(?:_|$|\d)", re.I)
_SKIRT_RE = re.compile(r"(?:^|_)(?:skirt|robe|dress|tunic|kilt)(?:_|$|\d)", re.I)
_PIPE_CHECK_RE = re.compile(r"(?:^|_)(?:upper_arm|forearm|arm|thigh|shin|calf|leg|torso|tail|neck)(?:_|$|\d)", re.I)
_HARD_SURFACE_SUBJECT_RE = re.compile(
    r"\b(?:robot|mech|android|cyborg|golem|minecraft|voxel|crate|chest|cabinet|table|chair|desk|"
    r"house|castle|fortress|tower|building|bridge|car|bus|truck|van|tank|train|ship|boat|plane|"
    r"spaceship|tractor|jeep|wagon|cart|motorcycle)\b",
    re.I,
)
_ALWAYS_ORGANIC_PART_RE = re.compile(
    r"(?:^|_)(?:head|skull|face|cheek|ear|nose|tail|snout|muzzle|"
    r"mud|puddle|mound|splash|clump|pile|soil|dirt|water)(?:_|$|\d)",
    re.I,
)
_ORGANIC_PART_RE = re.compile(
    r"(?:^|_)(?:head|skull|face|cheek|jaw|torso|belly|chest|diaper|thigh|shin|calf|"
    r"foot|feet|toe|upper_?arm|forearm|arm|hand|finger|ear|nose|tail|neck|snout|muzzle|"
    r"mud|puddle|mound|splash|clump|pile|soil|dirt|water|hair)(?:_|$|\d)",
    re.I,
)

# (brief keyword regex, part-name regex, human feature label)
_BRIEF_FEATURE_CHECKS: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (re.compile(r"\bmud\b|\bpuddle\b", re.I),
     re.compile(r"mud|puddle|mound|splash|dirt|soil|clay", re.I),
     "grounded sculpted mud puddle/mounds (loft/sdf_blend/sphere, NEVER boxes)"),
    (re.compile(r"\b(?:long|pointed|goblin|elf|floppy|cat|fox|bunny|rabbit)\s+ears?\b|\bears?\b", re.I),
     re.compile(r"ear", re.I),
     "ears (e.g. ear_L mirrored with mirror_y: true on sides/top of head)"),
    (re.compile(r"\bhorns?\b|\bantlers?\b", re.I),
     re.compile(r"horn|antler", re.I),
     "horns/antlers"),
    (re.compile(r"\btail\b", re.I),
     re.compile(r"tail", re.I),
     "tail extending rearward (-X)"),
    (re.compile(r"\bwings?\b", re.I),
     re.compile(r"wing", re.I),
     "wings fanning laterally (+-Y)"),
    (re.compile(r"\bsnout\b|\bmuzzle\b|\bbeak\b|\bnose\b", re.I),
     re.compile(r"snout|muzzle|beak|nose", re.I),
     "forward (+X) snout/nose"),
    (re.compile(r"\bshield\b", re.I),
     re.compile(r"shield", re.I),
     "shield"),
    (re.compile(r"\bsword\b|\bblade\b|\bdagger\b", re.I),
     re.compile(r"sword|blade|dagger|weapon", re.I),
     "sword/blade"),
)


def _as_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _loft_station_radii(part: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Return (bottom_r, top_r, min_r, max_r) for loft stations, or None."""
    sts = part.get("stations")
    if not isinstance(sts, list) or len(sts) < 2:
        return None
    pairs: list[tuple[float, float]] = []
    for st in sts:
        if not isinstance(st, dict):
            continue
        z = _as_float(st.get("z"), 0.0)
        rx = abs(_as_float(st.get("rx"), _as_float(st.get("r"), 0.0)))
        ry = abs(_as_float(st.get("ry"), _as_float(st.get("r"), rx)))
        pairs.append((z, max(rx, ry)))
    if len(pairs) < 2:
        return None
    pairs.sort(key=lambda t: t[0])
    radii = [p[1] for p in pairs]
    return pairs[0][1], pairs[-1][1], min(radii), max(radii)


def summarize_blueprint_coordinates(
    bp: dict[str, Any],
    *,
    name: str = "",
    brief: str = "",
    tri_budget: int | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Compute a compact world-coordinate table + deterministic math flags from `blueprint.yml`."""
    import blueprint_scaffold as bs

    if not isinstance(bp, dict):
        return "(invalid blueprint)", []
    parts = [p for p in (bp.get("parts") or []) if isinstance(p, dict)]
    if not parts:
        return "(no parts in blueprint)", [{
            "part": "asset",
            "severity": "critical",
            "code": "EMPTY_PARTS",
            "issue": "Blueprint has 0 parts.",
            "coordinate_fix": "Populate full articulated parts list.",
        }]

    asset = bp.get("asset") if isinstance(bp.get("asset"), dict) else {}
    sc_g = max(0.05, _as_float(asset.get("scale"), 1.0))
    cat = str(asset.get("category") or "").strip().lower()
    lo_all, hi_all = bs.estimate_blueprint_bounds(bp)
    tot_x = max(0.0, hi_all[0] - lo_all[0])
    tot_y = max(0.0, hi_all[1] - lo_all[1])
    tot_z = max(0.0, hi_all[2] - lo_all[2])

    lines: list[str] = [
        f"Global bbox (m, +X forward, +Y left, +Z up): X=[{lo_all[0]:.3f}..{hi_all[0]:.3f}] ({tot_x:.3f}m), "
        f"Y=[{lo_all[1]:.3f}..{hi_all[1]:.3f}] ({tot_y:.3f}m), Z=[{lo_all[2]:.3f}..{hi_all[2]:.3f}] ({tot_z:.3f}m)"
    ]

    flags: list[dict[str, Any]] = []
    head_widths: list[float] = []
    head_heights: list[float] = []
    eye_items: list[tuple[str, float, list[float], float | None]] = []
    part_names_lower: list[str] = []
    subj_blob = f"{name} {brief} {cat}".strip()
    is_organic_subject = (cat != "architecture") and not bool(_HARD_SURFACE_SUBJECT_RE.search(subj_blob))
    high_detail_organic_count = 0

    for p in parts:
        pnm = str(p.get("name") or "part").strip()
        part_names_lower.append(pnm.lower())
        prim = str(p.get("primitive") or "?").strip()
        mat = str(p.get("material") or "?").strip()
        mir = bool(p.get("mirror_y", False))
        boxes = bs.part_world_boxes(p, sc_g)
        lo, hi = boxes[0]
        wx = max(0.0, hi[0] - lo[0])
        wy = max(0.0, hi[1] - lo[1])
        wz = max(0.0, hi[2] - lo[2])
        cx = 0.5 * (lo[0] + hi[0])
        cy = 0.5 * (lo[1] + hi[1])
        cz = 0.5 * (lo[2] + hi[2])

        extra = []
        if "r" in p:
            extra.append(f"r={_as_float(p.get('r')):.3f}")
        if "len" in p:
            extra.append(f"len={_as_float(p.get('len')):.3f}")
        if isinstance(p.get("size"), (list, tuple)) and len(p["size"]) >= 3:
            sv = p["size"]
            extra.append(f"size=[{_as_float(sv[0]):.3f},{_as_float(sv[1]):.3f},{_as_float(sv[2]):.3f}]")
        if p.get("subdiv_levels") is not None:
            extra.append(f"subdiv={int(_as_float(p.get('subdiv_levels')))}")
        if p.get("segments") is not None:
            extra.append(f"segs={int(_as_float(p.get('segments')))}")
        if prim.lower() in ("beveled_box", "box", "cube") and is_organic_subject:
            is_high_detail = bool(tri_budget and int(tri_budget) >= 4000)
            if _ALWAYS_ORGANIC_PART_RE.search(pnm) or (
                is_high_detail and (_ORGANIC_PART_RE.search(pnm) or not re.search(r"crate|bucket|plank|board|step|brick|pelvis", pnm, re.I))
            ):
                flags.append({
                    "part": pnm,
                    "severity": "major",
                    "code": "BLOCKY_BOX_ON_ORGANIC",
                    "issue": f"Part '{pnm}' uses blocky '{prim}' cube/box on an organic subject/terrain.",
                    "coordinate_fix": (
                        f"Replace '{pnm}' from '{prim}' with contoured multi-station `loft` (5-7 stations, segments=24), "
                        "`sdf_blend`, `capsule`, or `sphere` (`subdiv_levels: 1`, `smooth_passes: 2`)."
                    ),
                })
        elif prim.lower() in ("loft", "sphere", "capsule", "lathe", "sdf_blend", "sdf"):
            if int(_as_float(p.get("subdiv_levels"), 0)) >= 1 or (prim.lower() == "loft" and len(p.get("stations") or []) >= 5) or prim.lower() in ("sdf_blend", "sdf"):
                high_detail_organic_count += 1
        loft_info = _loft_station_radii(p) if prim.lower() == "loft" else None
        if loft_info is not None:
            bot_r, top_r, min_r, max_r = loft_info
            extra.append(f"loft_r={bot_r:.3f}->{top_r:.3f} (span={min_r:.3f}..{max_r:.3f})")
            if _SKIRT_RE.search(pnm) and bot_r > 0.01 and top_r > bot_r * 1.15:
                flags.append({
                    "part": pnm,
                    "severity": "major",
                    "code": "INVERTED_SKIRT_TAPER",
                    "issue": f"Garment '{pnm}' flares wider at the top (r={top_r:.3f}m) than bottom (r={bot_r:.3f}m) like an upside-down funnel.",
                    "coordinate_fix": f"Make bottom station wider (rx/ry~{top_r:.3f}) and top waist narrower (rx/ry~{bot_r:.3f}).",
                })
            elif _PIPE_CHECK_RE.search(pnm) and len(p.get("stations") or []) >= 3 and (max_r - min_r) < 0.004:
                flags.append({
                    "part": pnm,
                    "severity": "minor",
                    "code": "UNSCULPTED_PIPE_LOFT",
                    "issue": f"Loft '{pnm}' has uniform constant radius {max_r:.3f}m across all stations (straight pipe).",
                    "coordinate_fix": f"Vary station rx/ry along '{pnm}' for anatomical muscle/joint taper.",
                })

        if _HEAD_RE.search(pnm):
            head_widths.append(max(wx, wy))
            head_heights.append(wz)
        if _EYE_RE.search(pnm):
            eye_items.append((pnm, max(wx, wy, wz), [cx, cy, cz], _as_float(p.get("r")) if "r" in p else None))

        mir_tag = ", mirror_y" if mir else ""
        ex_str = (" | " + ", ".join(extra)) if extra else ""
        lines.append(
            f"- {pnm} ({prim}, mat={mat}{mir_tag}): "
            f"bbox=[{lo[0]:.3f}..{hi[0]:.3f}, {lo[1]:.3f}..{hi[1]:.3f}, {lo[2]:.3f}..{hi[2]:.3f}] "
            f"dim=({wx:.3f}x{wy:.3f}x{wz:.3f}m) ctr=({cx:.3f},{cy:.3f},{cz:.3f}){ex_str}"
        )

    ref_head_w = max(head_widths) if head_widths else 0.0
    ref_head_h = max(head_heights) if head_heights else 0.0
    if ref_head_w > 0.02:
        for enm, edim, _ectr, er in eye_items:
            if edim >= ref_head_w * 0.42:
                target_r = round(max(0.012, min(0.028, ref_head_w * 0.11)), 3)
                flags.append({
                    "part": enm,
                    "severity": "critical",
                    "code": "EYE_OVERSIZED",
                    "issue": f"Eye '{enm}' diameter is {edim:.3f}m (r={er or edim/2:.3f}m) vs head width {ref_head_w:.3f}m — eyeballs bulge grotesquely out of the skull.",
                    "coordinate_fix": f"Shrink '{enm}' radius to ~{target_r:.3f}m and seat it cleanly on the +X face of the head.",
                })

    if ref_head_h > 0.01 and tot_z > 0.4 and cat in ("biped", "character", "humanoid", ""):
        ratio = ref_head_h / tot_z
        if ratio < 0.095:
            flags.append({
                "part": "head",
                "severity": "major",
                "code": "HEAD_TOO_SMALL",
                "issue": f"Head height ({ref_head_h:.3f}m) is only {ratio * 100:.1f}% of total height ({tot_z:.3f}m), looking like a tiny pin-head.",
                "coordinate_fix": f"Scale head radius/height up (~{max(0.12, tot_z * 0.14):.2f}m+) for stronger stylized silhouette.",
            })

    if tri_budget and int(tri_budget) >= 4000 and is_organic_subject and high_detail_organic_count == 0 and len(parts) >= 3:
        flags.append({
            "part": "asset",
            "severity": "minor",
            "code": "LOW_SMOOTH_DETAIL_FOR_BUDGET",
            "issue": f"Target budget is ~{int(tri_budget)} tris, yet no organic part uses subdiv_levels>=1, sdf_blend, or 5+ station sculpted lofts.",
            "coordinate_fix": "Use 5-7 station contoured `loft` (segments=24), `sdf_blend`, and `subdiv_levels: 1, smooth_passes: 2` on hero organic volumes.",
        })
    brief_txt = f"{name} {brief}".strip()
    if brief_txt:
        joined_names = " ".join(part_names_lower)
        for b_pat, p_pat, label in _BRIEF_FEATURE_CHECKS:
            if b_pat.search(brief_txt) and not p_pat.search(joined_names):
                flags.append({
                    "part": label.split()[0],
                    "severity": "critical",
                    "code": "MISSING_BRIEF_FEATURE",
                    "issue": f"Brief asks for '{brief}', but no part matching '{label}' exists in the coordinate table.",
                    "coordinate_fix": f"Add articulated {label} positioned cleanly relative to head/torso world coordinates.",
                })

    if flags:
        lines.append("Deterministic coordinate anomalies:")
        for fl in flags[:8]:
            lines.append(f"  * [{fl['severity']}] {fl['part']}: {fl['issue']} Fix: {fl['coordinate_fix']}")

    return "\n".join(lines), flags


def select_architect_model(models: list[Any]) -> list[Any]:
    """Order candidate text models with largest billion-parameter cloud models first."""
    import judge_vision as _jv
    import providers as _prov

    ranked: list[tuple[int, float, int, Any]] = []
    for idx, m in enumerate(models or []):
        if m is None or not hasattr(m, "complete"):
            continue
        slug = str(getattr(m, "model", None) or getattr(m, "id", "") or "")
        prov_obj = getattr(m, "provider", None)
        is_remote = bool(prov_obj and _jv.is_remote_endpoint(getattr(prov_obj, "base_url", "")))
        pb = float(_prov._model_param_billions(slug))
        tier = 0 if (is_remote and pb >= 65.0) else (1 if is_remote else 2)
        ranked.append((tier, -pb, idx, m))
    ranked.sort(key=lambda t: (t[0], t[1], t[2]))
    return [t[3] for t in ranked]


def _extract_json_dict(raw: str) -> dict[str, Any]:
    txt = str(raw or "").strip()
    if not txt:
        return {}
    dec = json.JSONDecoder()
    best: dict[str, Any] | None = None
    pos = 0
    while True:
        idx = txt.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end_idx = dec.raw_decode(txt, idx)
            if isinstance(obj, dict) and (best is None or len(obj) >= len(best)):
                best = obj
            pos = max(idx + 1, end_idx)
        except json.JSONDecodeError:
            pos = idx + 1
    return best if best is not None else {}


def audit_coordinates_with_architect(
    bp: dict[str, Any],
    *,
    name: str,
    archetype: str = "",
    brief: str = "",
    models: list[Any] | None = None,
    design_spec: dict[str, Any] | None = None,
    visual_defects: list[dict[str, Any]] | None = None,
    tri_budget: int | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Ask the largest billion-parameter model to audit 3D shape & proportions purely from coordinates."""
    table_text, det_flags = summarize_blueprint_coordinates(bp, name=name, brief=brief, tri_budget=tri_budget)
    out: dict[str, Any] = {
        "model": "deterministic",
        "coordinate_table": table_text,
        "deterministic_flags": det_flags,
        "overall_coordinate_score": max(20, 88 - 18 * sum(1 for f in det_flags if f.get("severity") == "critical") - 10 * sum(1 for f in det_flags if f.get("severity") == "major")),
        "perceived_shape_from_coords": "",
        "spatial_defects": list(det_flags),
        "missing_features": [f["part"] for f in det_flags if f.get("code") == "MISSING_BRIEF_FEATURE"],
        "coaching_directives": [f["coordinate_fix"] for f in det_flags[:4] if f.get("coordinate_fix")],
    }

    cands = select_architect_model(list(models or []))
    if not cands:
        return out

    vu = (design_spec or {}).get("visual_understanding") if isinstance(design_spec, dict) else {}
    cues = list((vu or {}).get("silhouette_cues") or [])[:6]
    spec_summary = str((vu or {}).get("summary") or "").strip()[:320]
    v_notes = [
        f"- [{d.get('severity', 'major')}] {d.get('part', 'asset')}: {d.get('issue', '')}"
        for d in (visual_defects or [])[:6]
        if isinstance(d, dict) and d.get("issue")
    ]

    sys_msg = (
        "You are a Principal 3D Character/Asset Technical Director with deep expertise in spatial geometry, "
        "anatomy, and procedural CAD coordinates (+X forward, +Y left, +Z up, meters, Z=0 floor). "
        "Even without viewing an image, evaluate the exact coordinate & bounding-box table rigorously to spot "
        "broken proportions, ugly silhouette defects, missing brief features, bloated/pinhead scales, "
        "straight-pipe limbs, upside-down garments, and wrong facing axes, and give exact metric coordinate fixes."
    )
    user_parts = [
        f"Target Asset: {name} (archetype={archetype or 'asset'})",
        f"User Brief: {brief or name}",
    ]
    if tri_budget and int(tri_budget) > 0:
        user_parts.append(
            f"Target Poly Budget: ~{int(tri_budget)} tris (demand smooth sculpted multi-station loft/sdf_blend/sphere/capsule with subdiv_levels>=1 — NEVER cubes/beveled_box on organic shapes or mud)."
        )
    if spec_summary:
        user_parts.append(f"Design Goal: {spec_summary}")
    if cues:
        user_parts.append("Silhouette Cues: " + "; ".join(str(c) for c in cues))
    user_parts += ["", "Assembled Coordinate & Bounding-Box Table:", table_text]
    if v_notes:
        user_parts += ["", "Visual Judge Findings:", *v_notes]
    user_parts += [
        "",
        "Reply with ONE valid JSON object ONLY (no markdown):",
        "{",
        '  "overall_coordinate_score": 0-100 int,',
        '  "perceived_shape_from_coords": "honest 1-sentence description of what these coordinates actually build",',
        '  "spatial_defects": [{"part": "part_name", "severity": "critical|major|minor", "issue": "...", "coordinate_fix": "exact numeric at/size/r/stations/rot change in meters"}],',
        '  "missing_features": ["any anatomical/prop feature required by the brief that is absent"],',
        '  "coaching_directives": ["up to 4 concrete numeric coordinate changes for the builder model"]',
        "}",
    ]
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n".join(user_parts)},
    ]

    for m in cands[:2]:
        mname = str(getattr(m, "model", None) or getattr(m, "id", "model"))
        try:
            try:
                raw = m.complete(msgs, max_tokens=1400, timeout=timeout, response_format={"type": "json_object"})
            except TypeError:
                raw = m.complete(msgs, max_tokens=1400)
        except Exception:  # noqa: BLE001
            continue
        parsed = _extract_json_dict(raw)
        if not parsed:
            continue
        out["model"] = mname
        if parsed.get("overall_coordinate_score") is not None:
            try:
                out["overall_coordinate_score"] = max(0, min(100, int(round(float(parsed["overall_coordinate_score"])))))
            except (TypeError, ValueError):
                pass
        if parsed.get("perceived_shape_from_coords"):
            out["perceived_shape_from_coords"] = str(parsed["perceived_shape_from_coords"]).strip()[:300]

        merged_defects: list[dict[str, Any]] = list(det_flags)
        seen_keys = {(str(d.get("part") or "").lower(), str(d.get("issue") or "")[:40].lower()) for d in merged_defects}
        for row in parsed.get("spatial_defects") or []:
            if not isinstance(row, dict):
                continue
            part = str(row.get("part") or "asset").strip()
            issue = str(row.get("issue") or "").strip()[:240]
            fix = str(row.get("coordinate_fix") or "").strip()[:240]
            sev = str(row.get("severity") or "major").strip().lower()
            if not issue:
                continue
            key = (part.lower(), issue[:40].lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged_defects.append({
                "part": part,
                "severity": sev if sev in ("critical", "major", "minor") else "major",
                "issue": issue,
                "coordinate_fix": fix,
            })
        out["spatial_defects"] = merged_defects[:10]

        miss = [str(x).strip() for x in (parsed.get("missing_features") or []) if str(x).strip()]
        for f in out["missing_features"]:
            if f not in miss:
                miss.append(f)
        out["missing_features"] = miss[:6]

        dirs = [str(x).strip() for x in (parsed.get("coaching_directives") or []) if str(x).strip()]
        for f in det_flags:
            cf = str(f.get("coordinate_fix") or "").strip()
            if cf and cf not in dirs:
                dirs.append(cf)
        out["coaching_directives"] = dirs[:6]
        break

    return out


def format_architect_prompt_block(audit: dict[str, Any], *, compact: bool = False) -> str:
    """Format coordinate audit + bounding-box table for injection into smaller builder/rewrite prompts."""
    if not isinstance(audit, dict):
        return ""
    lines: list[str] = []
    mdl = str(audit.get("model") or "coordinate-audit")
    sc = audit.get("overall_coordinate_score")
    perc = str(audit.get("perceived_shape_from_coords") or "").strip()
    lines.append(f"COORDINATE ARCHITECT AUDIT ({mdl}, score={sc}/100):")
    if perc:
        lines.append(f"- Shape read purely from coordinates: {perc}")
    missing = [str(x).strip() for x in (audit.get("missing_features") or []) if str(x).strip()]
    if missing:
        lines.append("- Missing required features from brief: " + ", ".join(missing[:5]))
    defs = [d for d in (audit.get("spatial_defects") or []) if isinstance(d, dict)]
    for d in defs[: (4 if compact else 8)]:
        fix = f" -> FIX: {d['coordinate_fix']}" if d.get("coordinate_fix") else ""
        lines.append(f"- [{d.get('severity', 'major')}] {d.get('part', 'asset')}: {d.get('issue', '')}{fix}")
    dirs = [str(x).strip() for x in (audit.get("coaching_directives") or []) if str(x).strip()]
    if dirs:
        lines.append("Concrete coordinate directives:")
        for dr in dirs[: (3 if compact else 5)]:
            lines.append(f"  * {dr}")
    tbl = str(audit.get("coordinate_table") or "").strip()
    if tbl and not compact:
        lines.append("World bounding-box reference:\n" + tbl)
    return "\n".join(lines)
