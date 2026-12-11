#!/usr/bin/env python3
"""Sync pack-assets and README showcase with the best verified outputs from improve-loop.

For each showcase recipe (`biped/v2`, `quadruped/v2`, `biped/v4`), inspects
`<improve_dir>/<kind>_<ver>/report.json`:
  - When `promoted` is True and `<improve_dir>/<kind>_<ver>/best/<kind>.glb` exists,
    promotes that enhanced variant into `pack-assets` (and optionally `docs/assets/` +
    the README showcase block).
  - Otherwise, exports & captures studio views for the shipped recipe `recipes/<rid>`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_RECIPES = ("biped/v2", "quadruped/v2", "biped/v4")
START_MARK = "<!-- AGENTRIG_SHOWCASE:START -->"
END_MARK = "<!-- AGENTRIG_SHOWCASE:END -->"

DOC_IMAGE_MAP = {
    "biped_v4": ("three_quarter.png", "docs/assets/biped_v4_knight.png", "docs/assets/biped_v4_turnaround.png"),
    "biped_v2": ("three_quarter.png", "docs/assets/biped_v2_knight.png", None),
    "quadruped_v2": ("three_quarter.png", "docs/assets/quadruped_v2_horse.png", None),
}


def _winner_record(report: dict) -> dict | None:
    winner = report.get("winner")
    for v in report.get("variants") or []:
        if v.get("name") == winner:
            return v
    for v in report.get("variants") or []:
        if v.get("name") == "base":
            return v
    return None


def _capture_views(glb: Path, outdir: Path) -> None:
    render_js = ROOT / "verify" / "web" / "render_shots.mjs"
    if not shutil.which("node") or not render_js.exists():
        return
    outdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "node", str(render_js),
            "--file", str(glb),
            "--outdir", str(outdir / "views"),
            "--json", str(outdir / "views.json"),
        ],
        cwd=str(ROOT),
        check=False,
    )


def _export_shipped(rid: str, outdir: Path) -> Path | None:
    kind = rid.split("/", 1)[0]
    manifest = ROOT / "recipes" / rid / "manifest.yml"
    run_out = outdir / "out"
    subprocess.run(
        [
            sys.executable, str(ROOT / "verify" / "run_pipeline.py"),
            "--manifest", str(manifest),
            "--outdir", str(run_out),
            "--no-judge",
        ],
        cwd=str(ROOT),
        check=False,
    )
    glb = run_out / f"{kind}.glb"
    return glb if glb.exists() and glb.stat().st_size > 0 else None


def _ver_sort_key(rid: str) -> tuple[str, int, str]:
    kind, _, ver = rid.partition("/")
    num = int(ver[1:]) if ver.startswith("v") and ver[1:].isdigit() else 999
    return (kind, num, ver)


def discover_showcase_recipes(
    improve_dir: Path | None = None,
    *,
    repo_root: Path = ROOT,
) -> tuple[str, ...]:
    """Auto-discover all improvable or evaluated recipes without hardcoding asset names."""
    import yaml

    found: set[str] = set()
    if improve_dir is not None and improve_dir.is_dir():
        for rep in improve_dir.glob("*_*/report.json"):
            if rep.parent.name.startswith("benchmark_"):
                continue
            rid = None
            try:
                rid = str(json.loads(rep.read_text(encoding="utf-8")).get("recipe") or "").strip() or None
            except Exception:  # noqa: BLE001
                rid = None
            if not rid or "/" not in rid:
                kind_p, ver_p = rep.parent.name.rsplit("_", 1)
                rid = f"{kind_p}/{ver_p}"
            found.add(rid)
    recipes_root = repo_root / "recipes"
    if recipes_root.is_dir():
        for man_path in recipes_root.glob("*/*/manifest.yml"):
            rdir = man_path.parent
            try:
                man = yaml.safe_load(man_path.read_text(encoding="utf-8")) or {}
            except Exception:  # noqa: BLE001
                continue
            if man.get("improve") is False:
                continue
            rid = str(man.get("id") or f"{rdir.parent.name}/{rdir.name}")
            has_axes = (rdir / "improve.yml").is_file()
            bp_cand = man.get("mesh_blueprint") or next(
                (c for c in ("blueprint.yml", "blueprint.yaml", "blueprint.json") if (rdir / c).is_file()),
                None,
            )
            has_mesh = (
                (bool(man.get("mesh_script")) and (rdir / str(man["mesh_script"])).is_file())
                or (bool(bp_cand) and (rdir / str(bp_cand)).is_file())
            )
            if has_axes or man.get("improve") is True or (has_mesh and man.get("judge_questions")):
                found.add(rid)
    if not found:
        return SHOWCASE_RECIPES
    return tuple(sorted(found, key=_ver_sort_key))


def _doc_mapping_for(key: str) -> tuple[str, str, str | None]:
    if key in DOC_IMAGE_MAP:
        return DOC_IMAGE_MAP[key]
    return ("three_quarter.png", f"docs/assets/{key}.png", f"docs/assets/{key}_turnaround.png")


def collect_showcase(
    improve_dir: Path,
    pack_dir: Path,
    *,
    recipes: tuple[str, ...] | None = None,
    render_missing: bool = True,
    repo_root: Path = ROOT,
) -> list[dict]:
    """Build `pack_dir/<kind>_<ver>` choosing promoted winners over shipped baselines."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if recipes is None:
        recipes = discover_showcase_recipes(improve_dir, repo_root=repo_root)

    for rid in recipes:
        kind, ver = rid.split("/", 1)
        key = f"{kind}_{ver}"
        dest = pack_dir / key
        dest.mkdir(parents=True, exist_ok=True)

        rep_path = improve_dir / key / "report.json"
        best_dir = improve_dir / key / "best"
        report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
        promoted = bool(report.get("promoted"))
        best_glb = best_dir / f"{kind}.glb"

        used_source = "shipped"
        winner_name = "base"
        src_glb: Path | None = None
        src_contact: Path | None = None
        src_views: Path | None = None

        if promoted and best_glb.exists() and best_glb.stat().st_size > 0:
            used_source = "promoted"
            winner_name = str(report.get("winner") or "promoted")
            src_glb = best_glb
            if (best_dir / "renders" / "beauty.contact.png").exists():
                src_contact = best_dir / "renders" / "beauty.contact.png"
            elif (best_dir / f"{kind}.contact.png").exists():
                src_contact = best_dir / f"{kind}.contact.png"
            if (best_dir / "renders" / "shots").is_dir():
                src_views = best_dir / "renders" / "shots"
        elif best_glb.exists() and best_glb.stat().st_size > 0:
            # Reuse already-exported base from improve-loop when available, else export fresh.
            src_glb = best_glb
            if (best_dir / "renders" / "beauty.contact.png").exists():
                src_contact = best_dir / "renders" / "beauty.contact.png"
            elif (best_dir / f"{kind}.contact.png").exists():
                src_contact = best_dir / f"{kind}.contact.png"
            if (best_dir / "renders" / "shots").is_dir():
                src_views = best_dir / "renders" / "shots"
        elif render_missing:
            src_glb = _export_shipped(rid, dest)
            if (dest / "out" / f"{kind}.contact.png").exists():
                src_contact = dest / "out" / f"{kind}.contact.png"
            if (dest / "out" / "renders" / "shots").is_dir():
                src_views = dest / "out" / "renders" / "shots"

        if src_glb and src_glb.exists():
            shutil.copy2(src_glb, dest / f"{key}.glb")
        if src_contact and src_contact.exists():
            shutil.copy2(src_contact, dest / "contact.png")

        views_dest = dest / "views"
        if src_views and src_views.is_dir() and any(src_views.glob("*.png")):
            views_dest.mkdir(parents=True, exist_ok=True)
            for shot in src_views.glob("*.png"):
                shutil.copy2(shot, views_dest / shot.name)
        elif render_missing and (dest / f"{key}.glb").exists():
            _capture_views(dest / f"{key}.glb", dest)

        wrec = _winner_record(report) or {}
        score_s = (
            f"{wrec['score']}/{wrec['total']}"
            if wrec.get("score") is not None and wrec.get("total")
            else "n/a"
        )
        qual_s = f"{wrec['quality_score']:.1f}" if wrec.get("quality_score") else "n/a"
        aes = wrec.get("aesthetic_score")
        aes_s = f"{aes}/10" if aes is not None else "n/a"

        meta = {
            "recipe": rid,
            "key": key,
            "source": used_source,
            "promoted": promoted,
            "winner": winner_name,
            "score": score_s,
            "quality_score": qual_s,
            "aesthetic_score": aes_s,
            "explanation": str(report.get("explanation") or "").strip(),
        }
        (dest / "showcase.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        rows.append(meta)

    return rows


def render_showcase_table(rows: list[dict]) -> str:
    lines = [
        "| Pack | Active Best | Origin | Vision Judge | Quality Score | Aesthetic |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        origin = "**promoted**" if r["promoted"] else "shipped (`base`)"
        lines.append(
            f"| `{r['recipe']}` | `{r['winner']}` | {origin} | "
            f"{r['score']} | {r['quality_score']} | {r['aesthetic_score']} |"
        )
    return "\n".join(lines)


def apply_docs(rows: list[dict], pack_dir: Path, *, repo_root: Path = ROOT, only_promoted: bool = False) -> bool:
    """Copy selected renders & GLBs into `docs/assets/` and refresh the README showcase table."""
    changed = False
    has_promoted = any(r["promoted"] for r in rows)
    if only_promoted and not has_promoted:
        return False

    for r in rows:
        if only_promoted and not r["promoted"]:
            continue
        key = r["key"]
        pdir = pack_dir / key
        glb = pdir / f"{key}.glb"
        if glb.exists() and glb.stat().st_size > 0:
            dst_glb = repo_root / "docs" / "assets" / "models" / f"{key}.glb"
            dst_glb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(glb, dst_glb)
            changed = True
        mapping = _doc_mapping_for(key)
        if mapping:
            shot_name, hero_rel, turn_rel = mapping
            shot_src = pdir / "views" / shot_name
            if not shot_src.exists():
                shot_src = pdir / "contact.png"
            if shot_src.exists():
                dst_hero = repo_root / hero_rel
                dst_hero.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(shot_src, dst_hero)
                changed = True
            if turn_rel and (pdir / "contact.png").exists():
                dst_turn = repo_root / turn_rel
                dst_turn.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pdir / "contact.png", dst_turn)
                changed = True

    readme = repo_root / "README.md"
    if readme.exists():
        txt = readme.read_text(encoding="utf-8")
        table = f"{START_MARK}\n{render_showcase_table(rows)}\n{END_MARK}"
        if START_MARK in txt and END_MARK in txt:
            new_txt = re.sub(
                re.escape(START_MARK) + r".*?" + re.escape(END_MARK),
                table,
                txt,
                flags=re.S,
            )
            if new_txt != txt:
                readme.write_text(new_txt, encoding="utf-8")
                changed = True
    return changed


def apply_promoted_recipes(
    improve_dir: Path,
    *,
    recipes: tuple[str, ...] | None = None,
    repo_root: Path = ROOT,
) -> list[str]:
    """Copy winning script files (`pack.bd`, `mesh.py`) into `recipes/<rid>` when promoted."""
    import yaml

    if recipes is None:
        recipes = discover_showcase_recipes(improve_dir, repo_root=repo_root)
    updated: list[str] = []
    for rid in recipes:
        kind, ver = rid.split("/", 1)
        key = f"{kind}_{ver}"
        rep_path = improve_dir / key / "report.json"
        best_dir = improve_dir / key / "best"
        if not rep_path.exists() or not best_dir.is_dir():
            continue
        report = json.loads(rep_path.read_text(encoding="utf-8"))
        winner = str(report.get("winner") or "base")
        if not report.get("promoted") or winner == "base":
            continue
        wrec = _winner_record(report) or {}
        if wrec.get("status") not in (None, "judged") or (wrec.get("total") or 0) <= 0:
            continue
        best_glb = best_dir / f"{kind}.glb"
        if not best_glb.exists() or best_glb.stat().st_size <= 0:
            continue

        rdir = repo_root / "recipes" / rid
        manifest_path = rdir / "manifest.yml"
        if not manifest_path.exists():
            continue
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        candidates = [manifest.get("script") or "pack.bd"]
        if manifest.get("mesh_script"):
            candidates.append(str(manifest["mesh_script"]))
        if manifest.get("mesh_blueprint"):
            candidates.append(str(manifest["mesh_blueprint"]))
        else:
            for cand in ("blueprint.yml", "blueprint.yaml", "blueprint.json"):
                if (best_dir / cand).is_file() or (rdir / cand).is_file():
                    candidates.append(cand)
                    break
        if (best_dir / "parts_state.json").is_file():
            candidates.append("parts_state.json")

        recipe_changed = False
        for rel in candidates:
            src = best_dir / rel
            dst = rdir / rel
            if not src.is_file():
                continue
            data = src.read_bytes()
            if not dst.exists() or dst.read_bytes() != data:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
                recipe_changed = True
        if recipe_changed:
            updated.append(rid)
    return updated


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Package best improve-loop assets for README showcase.")
    ap.add_argument("--improve-dir", default="improve-out")
    ap.add_argument("--out", default="pack-assets")
    ap.add_argument("--apply-docs", action="store_true",
                    help="always update docs/assets/ and README showcase table")
    ap.add_argument("--apply-docs-if-promoted", action="store_true",
                    help="update docs/assets/ and README showcase table only when a variant is promoted")
    ap.add_argument("--apply-recipes-if-promoted", action="store_true",
                    help="copy promoted recipe source scripts (.bd / mesh.py) into recipes/<rid>")
    ap.add_argument("--no-render", action="store_true",
                    help="skip exporting/rendering if packs are missing")
    args = ap.parse_args(argv)

    rows = collect_showcase(
        Path(args.improve_dir),
        Path(args.out),
        render_missing=not args.no_render,
    )
    table_md = render_showcase_table(rows)
    (Path(args.out) / "README_SHOWCASE.md").write_text(table_md + "\n", encoding="utf-8")
    print(table_md)

    if args.apply_docs or args.apply_docs_if_promoted:
        updated = apply_docs(
            rows,
            Path(args.out),
            only_promoted=args.apply_docs_if_promoted and not args.apply_docs,
        )
        print(f"docs showcase updated: {updated}")
    if args.apply_recipes_if_promoted:
        promoted_recipes = apply_promoted_recipes(Path(args.improve_dir), repo_root=ROOT)
        print(f"recipes promoted: {promoted_recipes}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
