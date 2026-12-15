#!/usr/bin/env python3
"""Self-evolving skill loop, hygiene validator, and A/B regression gate for `agentrig-video`.

Mirrors core `agentrig`'s `verify/improve/skill_state.py` + `skill_eval.run_hillclimb(...)` and
incorporates `JamesDimachkie/make-the-film`'s hygiene validation (`check_skill.py`):
  1. Distills film-agnostic, durable lessons from `movie_report.json` (Step 4 VLM "Look, name,
     change" critiques, workprint->master edits, Step 5 `deliver_check.py` AAC headroom / A/V sync
     findings, and `custom_code` proof-frame fallbacks) into `skills/video_state.yml`.
  2. Projects top compact lessons (max 5 bullets) into the
     `<!-- AGENTRIG_VIDEO_SKILL_EVOLVED:START/END -->` section of `docs/agentrig-video/SKILL.md`.
  3. Runs `skill_eval.run_hillclimb(...)` against `docs/agentrig-video/evals/evals.json` plus
     hygiene checks (frontmatter, zero CRLF, zero leaked tokens/paths, valid relative links,
     strict `< 2500` token cap) — auto-retracting any regressive edit.
  4. Keeps `docs/agentrig-video/` and `.claude/skills/agentrig-video/` byte-identical.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent
IMPROVE_DIR = VERIFY_DIR / "improve"
for _p in (str(HERE), str(VERIFY_DIR), str(IMPROVE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import skill_eval  # noqa: E402

EVOLVED_START = "<!-- AGENTRIG_VIDEO_SKILL_EVOLVED:START -->"
EVOLVED_END = "<!-- AGENTRIG_VIDEO_SKILL_EVOLVED:END -->"
MAX_EVOLVED_BULLETS = 5
MAX_STORED_LESSONS = 24

HYGIENE_PATTERNS = (
    (re.compile(r"[A-Za-z]:\\Users\\", re.I), "Windows user path"),
    (re.compile(r"/Users/[A-Za-z0-9._-]+/"), "macOS user path"),
    (re.compile(r"/home/[A-Za-z0-9._-]+/"), "Linux home path"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "GitHub token"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "GitHub fine-grained PAT"),
    (re.compile(r"BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY"), "private key block"),
)

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")
SRC_RE = re.compile(r"""(?:src|href)=["']([^"'#]+)(?:#[^"']*)?["']""")


def default_video_state() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "skill_name": "agentrig-video",
        "runs_analyzed": 0,
        "delivery_passes": 0,
        "avg_vlm_score": None,
        "lessons": [
            {
                "id": "causal_arc_frame_one",
                "rule": "Anchor every short to a 2-sentence causal arc ('this happens, so that happens') and establish visible motion in frame one.",
                "support": 2,
                "source": "make-the-film",
            },
            {
                "id": "aac_true_peak_headroom",
                "rule": "Keep intermediate WAV peaks <= -1.5 dBTP and verify EBU R128 true peak on the delivered AAC MP4 (AAC overshoots WAV peaks).",
                "support": 2,
                "source": "make-the-film",
            },
            {
                "id": "workprint_breakpoint_check",
                "rule": "Inspect first frame, last frame, every shot join, and peak motion frames on a fast workprint before rendering the master.",
                "support": 2,
                "source": "make-the-film",
            },
            {
                "id": "forward_strike_verify",
                "rule": "Verify character attack/slash clips sweep forward (+X) across camera on decoded motion frames, never backward behind the shoulder.",
                "support": 2,
                "source": "agentrig-live",
            },
        ],
        "recent_runs": [],
        "eval_history": [],
        "pareto_frontier": [],
    }


def load_video_state(path: Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return default_video_state()
    txt = p.read_text(encoding="utf-8").strip()
    if not txt:
        return default_video_state()
    try:
        import yaml  # type: ignore[import-not-found]
        data = yaml.safe_load(txt)
    except Exception:  # noqa: BLE001
        data = json.loads(txt)
    if not isinstance(data, dict):
        return default_video_state()
    base = default_video_state()
    base.update(data)
    return base


def save_video_state(path: Path, state: dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # Valid JSON is valid YAML 1.2 and parses identically with or without PyYAML.
    try:
        import yaml  # type: ignore[import-not-found]
        body = yaml.safe_dump(state, sort_keys=False, allow_unicode=True, width=110)
    except Exception:  # noqa: BLE001
        body = json.dumps(state, indent=2, ensure_ascii=False) + "\n"
    p.write_text(body, encoding="utf-8")
    return p


def _lesson_id(rule: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", rule.lower()).strip("_")
    h = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:8]
    return f"{clean[:28]}_{h}"


def _upsert_lesson(state: dict[str, Any], rule: str, *, source: str, lesson_id: str = "") -> bool:
    txt = re.sub(r"\s+", " ", str(rule or "")).strip()
    if len(txt) < 16 or len(txt) > 190:
        return False
    # Never allow prompt-specific URLs, paths, or secrets into skill rules
    for rx, _ in HYGIENE_PATTERNS:
        if rx.search(txt):
            return False
    lid = lesson_id or _lesson_id(txt)
    lessons = state.setdefault("lessons", [])
    for item in lessons:
        if item.get("id") == lid or item.get("rule", "").lower() == txt.lower():
            item["support"] = int(item.get("support") or 1) + 1
            item["last_seen"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
            return False
    lessons.append({
        "id": lid,
        "rule": txt,
        "support": 1,
        "source": source,
        "last_seen": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"),
    })
    lessons.sort(key=lambda x: (-int(x.get("support") or 1), str(x.get("id") or "")))
    state["lessons"] = lessons[:MAX_STORED_LESSONS]
    return True


def evolve_from_movie_report(state: dict[str, Any], movie_report: dict[str, Any]) -> dict[str, Any]:
    """Extract durable film-agnostic lessons from a completed `movie_report.json`."""
    state["runs_analyzed"] = int(state.get("runs_analyzed") or 0) + 1
    added: list[str] = []

    dc = movie_report.get("delivery_check") or {}
    if dc.get("status") == "PASS":
        state["delivery_passes"] = int(state.get("delivery_passes") or 0) + 1

    # Distill delivery check warnings into concrete prevention rules
    for warn in dc.get("warnings") or []:
        low = str(warn).lower()
        if "true peak" in low or "headroom" in low:
            rule = "Keep intermediate WAV peaks <= -1.5 dBTP and verify EBU R128 true peak on the delivered AAC MP4 (AAC overshoots WAV peaks)."
            if _upsert_lesson(state, rule, source="delivery_check", lesson_id="aac_true_peak_headroom"):
                added.append(rule)
        elif "a/v" in low or "drift" in low or "duration" in low:
            rule = "Drive picture frames and audio cues from one shared clock and mux with `-shortest` so A/V duration drift stays <= 0.30s."
            if _upsert_lesson(state, rule, source="delivery_check", lesson_id="shared_clock_av_sync"):
                added.append(rule)
        elif "decode" in low:
            rule = "Encode delivered MP4s as `yuv420p` H.264 + AAC with BT.709 color tags and verify zero errors via `ffmpeg -v error -xerror -f null -`."
            if _upsert_lesson(state, rule, source="delivery_check", lesson_id="h264_bt709_decode_gate"):
                added.append(rule)

    # Distill Step 4 "Look, name, change" refinements and VLM scores
    vlm = movie_report.get("vlm_review") or {}
    score = vlm.get("score")
    if isinstance(score, (int, float)):
        prev = state.get("avg_vlm_score")
        n = max(1, int(state["runs_analyzed"]))
        state["avg_vlm_score"] = round(float(score) if prev is None else ((float(prev) * (n - 1) + float(score)) / n), 2)

    edits = movie_report.get("look_name_change_edits") or []
    if edits:
        rule = "Run a fast low-res workprint pass with Step 4 camera/HDRI critique before rendering master so staging fixes land cleanly."
        if _upsert_lesson(state, rule, source="workprint_refinement", lesson_id="workprint_camera_refine"):
            added.append(rule)

    for defect in vlm.get("defects") or []:
        dlow = str(defect).lower()
        if any(k in dlow for k in ("dark", "underexposed", "dim", "shadow")):
            rule = "Lift fill/rim light or switch to `warm_cafe_hdri` / `studio_softbox` when workprint contact sheets read too dark."
            if _upsert_lesson(state, rule, source="vlm_critique", lesson_id="avoid_underexposed_shots"):
                added.append(rule)
        elif any(k in dlow for k in ("static", "same angle", "repetitive", "camera")):
            rule = "Alternate wide establishing, close-up hero, and orbit/rack-focus camera arcs across adjacent shots so cuts carry visual momentum."
            if _upsert_lesson(state, rule, source="vlm_critique", lesson_id="alternate_camera_contrast"):
                added.append(rule)
        elif any(k in dlow for k in ("crop", "cut off", "margin", "clipped")):
            rule = "Keep hero subjects and captions inside 85% title-safe margins on first/last frames and inspect workprint tiles before master."
            if _upsert_lesson(state, rule, source="vlm_critique", lesson_id="safe_framing_margins"):
                added.append(rule)

    # Distill custom_code fallback findings
    render_rep = (movie_report.get("video_report") or {}).get("render") or {}
    if render_rep.get("used_fallback"):
        rule = "Validate custom Python film renderers via AST sandbox and a non-degenerate Step 2 proof frame before rendering the full cut."
        if _upsert_lesson(state, rule, source="custom_code", lesson_id="custom_code_proof_gate"):
            added.append(rule)

    recent = state.setdefault("recent_runs", [])
    recent.append({
        "ts": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": (movie_report.get("storyboard") or {}).get("mode"),
        "status": movie_report.get("status"),
        "delivery_status": dc.get("status"),
        "vlm_score": score,
        "workprint_edits": len(edits),
        "new_lessons": len(added),
    })
    state["recent_runs"] = recent[-20:]
    return {"added_lessons": added, "total_lessons": len(state.get("lessons") or []), "runs_analyzed": state["runs_analyzed"]}


def check_video_skill_hygiene(repo_root: Path = ROOT) -> tuple[bool, list[str]]:
    """Run make-the-film-style hygiene, frontmatter, CRLF, relative-link, and mirror parity checks."""
    errors: list[str] = []
    docs_dir = repo_root / "docs" / "agentrig-video"
    claude_dir = repo_root / ".claude" / "skills" / "agentrig-video"
    video_dir = repo_root / "verify" / "video"

    required = [
        docs_dir / "SKILL.md",
        docs_dir / "TOOLING.md",
        docs_dir / "examples" / "prompts.md",
        docs_dir / "evals" / "evals.json",
        claude_dir / "SKILL.md",
        claude_dir / "TOOLING.md",
        claude_dir / "examples" / "prompts.md",
    ]
    for req in required:
        if not req.is_file():
            errors.append(f"Missing required file: {req.relative_to(repo_root)}")

    # Mirror byte-parity between docs/agentrig-video and .claude/skills/agentrig-video
    for rel in ("SKILL.md", "TOOLING.md", "examples/prompts.md"):
        a = docs_dir / rel
        b = claude_dir / rel
        if a.is_file() and b.is_file() and a.read_bytes() != b.read_bytes():
            errors.append(f"Mirror mismatch between docs/agentrig-video/{rel} and .claude/skills/agentrig-video/{rel}")

    # Frontmatter check on SKILL.md
    skill_md = docs_dir / "SKILL.md"
    if skill_md.is_file():
        text = skill_md.read_text(encoding="utf-8")
        if not text.startswith("---\n") or len(text.split("---\n", 2)) < 3:
            errors.append("docs/agentrig-video/SKILL.md must have closed YAML frontmatter")
        else:
            fm = text.split("---\n", 2)[1]
            if not re.search(r"^name:\s*agentrig-video\s*$", fm, re.M):
                errors.append("SKILL.md frontmatter must declare 'name: agentrig-video'")
            if not re.search(r"^description:\s*.{20,}", fm, re.M):
                errors.append("SKILL.md frontmatter must include a descriptive 'description'")
            if "requires:" not in fm or "agentrig" not in fm:
                errors.append("SKILL.md frontmatter must declare 'requires: agentrig'")

    # Scan tracked video skill docs & scripts for CRLF, leaked paths/tokens, and broken relative links
    self_path = Path(__file__).resolve()
    for scan_root in (docs_dir, claude_dir, video_dir):
        if not scan_root.is_dir():
            continue
        for fp in sorted(scan_root.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts:
                continue
            if fp.suffix.lower() not in {".md", ".py", ".json", ".yml", ".yaml"}:
                continue
            raw = fp.read_bytes()
            rel = fp.relative_to(repo_root)
            if b"\r\n" in raw:
                errors.append(f"CRLF line endings found in {rel}")
            txt = raw.decode("utf-8", errors="replace")
            if fp.resolve() != self_path:
                for rx, label in HYGIENE_PATTERNS:
                    if rx.search(txt):
                        errors.append(f"Hygiene violation ({label}) in {rel}")
            if fp.suffix.lower() == ".md":
                for target in list(LINK_RE.findall(txt)) + list(SRC_RE.findall(txt)):
                    t = target.strip()
                    if not t or t.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    resolved = (fp.parent / t).resolve()
                    if not resolved.exists():
                        errors.append(f"Broken relative link '{t}' in {rel}")

    return len(errors) == 0, errors


def render_evolved_block(state: dict[str, Any]) -> str:
    lessons = list(state.get("lessons") or [])
    lessons.sort(key=lambda x: (-int(x.get("support") or 1), str(x.get("id") or "")))
    top = lessons[:MAX_EVOLVED_BULLETS]
    lines = [
        EVOLVED_START,
        "## Evolved Production Rules (Auto-Updated via `video_skill_state.py`)",
        "",
    ]
    for item in top:
        lines.append(f"- {item['rule']}")
    lines.append(EVOLVED_END)
    return "\n".join(lines)


def inject_evolved_block(skill_text: str, evolved_block: str) -> str:
    if EVOLVED_START in skill_text and EVOLVED_END in skill_text:
        pattern = re.compile(
            re.escape(EVOLVED_START) + r".*?" + re.escape(EVOLVED_END),
            re.S,
        )
        return pattern.sub(evolved_block, skill_text, count=1)
    return skill_text.rstrip() + "\n\n" + evolved_block + "\n"


def sync_video_skill_doc(
    state: dict[str, Any],
    *,
    repo_root: Path = ROOT,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Project distilled video lessons into SKILL.md with A/B regression protection & mirror sync."""
    docs_skill = repo_root / "docs" / "agentrig-video" / "SKILL.md"
    claude_skill = repo_root / ".claude" / "skills" / "agentrig-video" / "SKILL.md"
    evals_path = repo_root / "docs" / "agentrig-video" / "evals" / "evals.json"

    baseline_text = docs_skill.read_text(encoding="utf-8")
    candidate_text = inject_evolved_block(baseline_text, render_evolved_block(state))

    with tempfile.TemporaryDirectory(prefix="video_skill_hc_") as td:
        cand_file = Path(td) / "SKILL_candidate.md"
        cand_file.write_text(candidate_text, encoding="utf-8")
        hc = skill_eval.run_hillclimb(
            docs_skill,
            evals_path,
            candidate_paths=[cand_file],
            state=state,
            repo_root=repo_root,
            dry_run=True,
        )

    rnd = (hc.get("rounds") or [{}])[0]
    cmp_res = rnd.get("comparison") or {}
    cand_pass = float((cmp_res.get("candidate_pass_rate") if "candidate_pass_rate" in cmp_res else hc["best_report"]["pass_rate"]))
    regressed = bool(cmp_res.get("regression_detected"))
    # Allow updating evolved bullets whenever candidate passes 100% of evals and has zero regression & respects token budget.
    cand_eval = skill_eval.evaluate_skill(
        docs_skill, evals_path, repo_root=repo_root
    )
    with tempfile.TemporaryDirectory(prefix="video_skill_eval_") as td2:
        cf2 = Path(td2) / "SKILL.md"
        cf2.write_text(candidate_text, encoding="utf-8")
        cand_eval = skill_eval.evaluate_skill(cf2, evals_path, repo_root=repo_root)

    can_apply = (
        not regressed
        and cand_eval.get("pass_rate", 0.0) >= 1.0
        and int(cand_eval.get("token_estimate") or 9999) <= 2500
    )
    changed = candidate_text != baseline_text
    applied = False
    if can_apply and changed and not dry_run:
        docs_skill.write_text(candidate_text, encoding="utf-8")
        claude_skill.parent.mkdir(parents=True, exist_ok=True)
        claude_skill.write_text(candidate_text, encoding="utf-8")
        applied = True

    hygiene_ok, hygiene_errors = check_video_skill_hygiene(repo_root)
    if applied and not hygiene_ok:
        # Roll back immediately if hygiene check failed
        docs_skill.write_text(baseline_text, encoding="utf-8")
        claude_skill.write_text(baseline_text, encoding="utf-8")
        applied = False
        regressed = True

    return {
        "status": "PASS" if (hygiene_ok and not regressed and cand_eval.get("pass_rate", 0.0) >= 1.0) else "RETRACTED",
        "changed": changed,
        "applied": applied,
        "regressed": regressed,
        "token_estimate": cand_eval.get("token_estimate"),
        "pass_rate": cand_eval.get("pass_rate"),
        "hygiene_ok": hygiene_ok,
        "hygiene_errors": hygiene_errors,
        "comparison": cmp_res,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Self-evolving skill manager & hygiene gate for `agentrig-video`.")
    ap.add_argument("--state", default="skills/video_state.yml", help="Path to video skill state YAML/JSON")
    ap.add_argument("--evolve-from", default="", help="Movie output directory or movie_report.json to learn from")
    ap.add_argument("--sync-skill-doc", action="store_true", help="Sync distilled lessons into SKILL.md with A/B regression gate")
    ap.add_argument("--verify-evals", action="store_true", help="Run hygiene + Open Agent Skills eval checks only")
    ap.add_argument("--dry-run", action="store_true", help="Evaluate without modifying SKILL.md or saving state")
    args = ap.parse_args(argv)

    state_path = (ROOT / args.state) if not Path(args.state).is_absolute() else Path(args.state)
    state = load_video_state(state_path)
    out: dict[str, Any] = {"state_path": str(state_path)}

    if args.evolve_from:
        src = Path(args.evolve_from)
        rep_file = (src / "movie_report.json") if src.is_dir() else src
        if rep_file.is_file():
            movie_rep = json.loads(rep_file.read_text(encoding="utf-8"))
            out["evolution"] = evolve_from_movie_report(state, movie_rep)
        else:
            out["evolution"] = {"status": "SKIPPED", "reason": f"report not found: {rep_file}"}

    if args.sync_skill_doc:
        out["sync"] = sync_video_skill_doc(state, repo_root=ROOT, dry_run=bool(args.dry_run))

    if args.verify_evals or not (args.evolve_from or args.sync_skill_doc):
        hyg_ok, hyg_errs = check_video_skill_hygiene(ROOT)
        ev = skill_eval.evaluate_skill(
            ROOT / "docs" / "agentrig-video" / "SKILL.md",
            ROOT / "docs" / "agentrig-video" / "evals" / "evals.json",
            repo_root=ROOT,
        )
        out["hygiene"] = {"ok": hyg_ok, "errors": hyg_errs}
        out["eval"] = {"pass_rate": ev["pass_rate"], "total": ev["total"], "token_estimate": ev["token_estimate"]}
        if not hyg_ok or ev["pass_rate"] < 1.0:
            print(json.dumps(out, indent=2))
            return 1

    if not args.dry_run and (args.evolve_from or args.sync_skill_doc):
        save_video_state(state_path, state)

    print(json.dumps(out, indent=2))
    sync_status = (out.get("sync") or {}).get("status", "PASS")
    return 0 if sync_status != "RETRACTED" else 1


if __name__ == "__main__":
    sys.exit(main())
