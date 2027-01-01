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
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHOWCASE_RECIPES = ("oak_tree/v1",)
DEFAULT_KEEP_VERSIONS = 3
MIN_PROMOTION_QUALITY = 70.0
MIN_PROMOTION_VISION_RATIO = 0.75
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
    proc = subprocess.run(
        [
            sys.executable, str(ROOT / "verify" / "run_pipeline.py"),
            "--manifest", str(manifest),
            "--outdir", str(run_out),
            "--no-judge",
        ],
        cwd=str(ROOT),
        check=False,
    )
    if proc.returncode != 0:
        print(
            f"[sync_readme_assets] shipped export failed for {rid} (rc={proc.returncode})",
            file=sys.stderr,
        )
        return None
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
    # Keep every newer version (e.g. biped_v6, biped_v7, quadruped_v4) version-keyed
    # instead of overwriting historical biped_v4_knight.png / quadruped_v2_horse.png.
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

        export_ok = bool(src_glb and src_glb.exists() and src_glb.stat().st_size > 0)
        if export_ok and src_glb is not None:
            shutil.copy2(src_glb, dest / f"{key}.glb")
        else:
            used_source = "missing"
            promoted = False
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
        if aes is None:
            cal_src = wrec.get("craftsmanship_score")
            if cal_src is None:
                cal_src = wrec.get("quality_score")
            if isinstance(cal_src, (int, float)):
                aes = max(1, min(10, int(round(float(cal_src) / 10.0))))
        aes_s = f"{aes}/10" if aes is not None else "n/a"

        meta = {
            "recipe": rid,
            "key": key,
            "source": used_source,
            "export_ok": export_ok,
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
        if r.get("source") == "missing" or r.get("export_ok") is False:
            origin = "export failed"
        elif r["promoted"]:
            origin = "**promoted**"
        else:
            origin = "shipped (`base`)"
        lines.append(
            f"| `{r['recipe']}` | `{r['winner']}` | {origin} | "
            f"{r['score']} | {r['quality_score']} | {r['aesthetic_score']} |"
        )
    return "\n".join(lines)


def apply_docs(
    rows: list[dict],
    pack_dir: Path,
    *,
    repo_root: Path = ROOT,
    only_promoted: bool = False,
    force_recipes: set[str] | None = None,
) -> bool:
    """Copy selected renders & GLBs into `docs/assets/` and refresh the README showcase table."""
    changed = False
    forced = {s.strip() for s in (force_recipes or set()) if s.strip()}

    def _is_eligible(r: dict) -> bool:
        if r.get("promoted"):
            return True
        rid_base = str(r.get("recipe") or "").split("->", 1)[0].strip()
        return rid_base in forced or str(r.get("recipe") or "").strip() in forced

    if only_promoted and not any(_is_eligible(r) for r in rows):
        return False

    for r in rows:
        if r.get("source") == "missing" or r.get("export_ok") is False:
            continue
        if only_promoted and not _is_eligible(r):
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
            views_dir = pdir / "views"
            shot_src = views_dir / shot_name
            if not shot_src.exists():
                for alt in ("three_quarter.png", "front_three_quarter.png", "iso.png", "front.png", "side.png"):
                    cand = views_dir / alt
                    if cand.exists() and cand.stat().st_size > 0:
                        shot_src = cand
                        break
            contact_src = pdir / "contact.png"
            hero_is_contact = False
            if not shot_src.exists():
                shot_src = contact_src
                hero_is_contact = True
            if shot_src.exists() and shot_src.stat().st_size > 0:
                dst_hero = repo_root / hero_rel
                dst_hero.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(shot_src, dst_hero)
                changed = True
            # Avoid duplicating contact.png identically into both hero and turnaround PNGs.
            if turn_rel and contact_src.exists() and contact_src.stat().st_size > 0 and not hero_is_contact:
                dst_turn = repo_root / turn_rel
                dst_turn.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(contact_src, dst_turn)
                changed = True

    readme = repo_root / "README.md"
    valid_rows = [r for r in rows if r.get("source") != "missing" and r.get("export_ok") is not False]
    if readme.exists() and valid_rows:
        rows = valid_rows
        txt = readme.read_text(encoding="utf-8")
        new_txt = txt
        table = f"{START_MARK}\n{render_showcase_table(rows)}\n{END_MARK}"
        if START_MARK in new_txt and END_MARK in new_txt:
            new_txt = re.sub(
                re.escape(START_MARK) + r".*?" + re.escape(END_MARK),
                table,
                new_txt,
                flags=re.S,
            )
        # Keep top hero showcase <img> tags pointing at the latest genuinely promoted asset
        # (preserving historical biped_v2_knight.png as the before/after baseline).
        for r in rows:
            if not r.get("promoted"):
                continue
            key = str(r.get("key") or "")
            kind_k, _, ver_k = key.partition("_")
            ver_num = int(ver_k[1:]) if ver_k.startswith("v") and ver_k[1:].isdigit() else 0
            if kind_k == "biped" and ver_num > 4:
                hero_p = f"docs/assets/{key}.png"
                turn_p = f"docs/assets/{key}_turnaround.png"
                if (repo_root / hero_p).is_file():
                    new_txt = re.sub(
                        r'src="docs/assets/biped_v(?!2_knight\.)(?!\d+_turnaround\.)\d+(?:_knight)?\.png"',
                        f'src="{hero_p}"',
                        new_txt,
                        count=1,
                    )
                if (repo_root / turn_p).is_file():
                    new_txt = re.sub(
                        r'src="docs/assets/biped_v\d+_turnaround\.png"',
                        f'src="{turn_p}"',
                        new_txt,
                        count=1,
                    )
            elif kind_k == "quadruped" and ver_num > 2:
                hero_p = f"docs/assets/{key}.png"
                if (repo_root / hero_p).is_file():
                    new_txt = re.sub(
                        r'src="docs/assets/quadruped_v\d+(?:_horse)?\.png"',
                        f'src="{hero_p}"',
                        new_txt,
                        count=1,
                    )
        if new_txt != txt:
            readme.write_text(new_txt, encoding="utf-8")
            changed = True
    return changed


def _numeric_versions(kind: str, repo_root: Path) -> list[tuple[int, str, Path]]:
    """Return existing numeric `v<N>` recipe directories for `kind`, sorted ascending."""
    kdir = repo_root / "recipes" / kind
    if not kdir.is_dir():
        return []
    vers: list[tuple[int, str, Path]] = []
    for sub in kdir.iterdir():
        if sub.is_dir() and (sub / "manifest.yml").is_file():
            m = re.fullmatch(r"v(\d+)", sub.name)
            if m:
                vers.append((int(m.group(1)), sub.name, sub))
    vers.sort(key=lambda t: t[0])
    return vers


def _readme_referenced_assets(repo_root: Path) -> set[str]:
    """Return relative `docs/assets/...` paths explicitly referenced in README.md (so pruning never breaks README images)."""
    readme = repo_root / "README.md"
    if not readme.is_file():
        return set()
    content = readme.read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r"docs/assets/[A-Za-z0-9_./-]+", content))


def _prune_old_docs_assets(
    kind: str,
    repo_root: Path,
    keep_versions: int = DEFAULT_KEEP_VERSIONS,
) -> list[str]:
    """Keep only the newest `keep_versions` showcase PNGs & exported GLBs for `kind` under `docs/assets/`."""
    if keep_versions <= 0:
        return []
    pruned: list[str] = []
    protected = _readme_referenced_assets(repo_root)
    assets_dir = repo_root / "docs" / "assets"
    models_dir = assets_dir / "models"
    pat_png = re.compile(rf"^{re.escape(kind)}_v(\d+)(?:_.*)?\.png$")
    pat_glb = re.compile(rf"^{re.escape(kind)}_v(\d+)\.glb$")

    if assets_dir.is_dir():
        png_by_ver: dict[int, list[Path]] = {}
        for fp in assets_dir.iterdir():
            if not fp.is_file():
                continue
            m = pat_png.match(fp.name)
            if not m:
                continue
            png_by_ver.setdefault(int(m.group(1)), []).append(fp)
        vers_sorted = sorted(png_by_ver.keys())
        if len(vers_sorted) > keep_versions:
            for vnum in vers_sorted[:-keep_versions]:
                for fp in png_by_ver[vnum]:
                    rel = fp.relative_to(repo_root).as_posix()
                    if rel in protected:
                        continue
                    fp.unlink(missing_ok=True)
                    pruned.append(rel)

    if models_dir.is_dir():
        glb_by_ver: dict[int, Path] = {}
        for fp in models_dir.iterdir():
            if not fp.is_file():
                continue
            m = pat_glb.match(fp.name)
            if not m:
                continue
            glb_by_ver[int(m.group(1))] = fp
        vers_sorted = sorted(glb_by_ver.keys())
        if len(vers_sorted) > keep_versions:
            for vnum in vers_sorted[:-keep_versions]:
                fp = glb_by_ver[vnum]
                rel = fp.relative_to(repo_root).as_posix()
                if rel in protected:
                    continue
                fp.unlink(missing_ok=True)
                pruned.append(rel)

    return pruned


def _prune_old_versions(kind: str, repo_root: Path, keep_versions: int = DEFAULT_KEEP_VERSIONS) -> list[str]:
    """Keep only the newest `keep_versions` directories under `recipes/<kind>/` and matching `docs/assets/`."""
    if keep_versions <= 0:
        return []
    pruned: list[str] = []
    vers = _numeric_versions(kind, repo_root)
    if len(vers) > keep_versions:
        for _, vname, vpath in vers[:-keep_versions]:
            shutil.rmtree(vpath, ignore_errors=True)
            pruned.append(f"{kind}/{vname}")
    pruned.extend(_prune_old_docs_assets(kind, repo_root, keep_versions=keep_versions))
    return pruned


def prune_repo_versions(
    repo_root: Path = ROOT,
    keep_versions: int = DEFAULT_KEEP_VERSIONS,
) -> dict[str, list[str]]:
    """Prune every asset kind in `recipes/` and `docs/assets/` down to the last `keep_versions`."""
    if keep_versions <= 0:
        return {}
    kinds: set[str] = set()
    recipes_root = repo_root / "recipes"
    if recipes_root.is_dir():
        for d in recipes_root.iterdir():
            if d.is_dir() and not d.name.startswith((".", "_")):
                kinds.add(d.name)
    for folder in (repo_root / "docs" / "assets", repo_root / "docs" / "assets" / "models"):
        if folder.is_dir():
            for fp in folder.iterdir():
                if fp.is_file():
                    m = re.match(r"^([a-z][a-z0-9-]*)_v\d+", fp.name)
                    if m:
                        kinds.add(m.group(1))
    summary: dict[str, list[str]] = {}
    for kind in sorted(kinds):
        removed = _prune_old_versions(kind, repo_root, keep_versions=keep_versions)
        if removed:
            summary[kind] = removed
    return summary


def _copy_recipe_tree(src_dir: Path, dst_dir: Path) -> None:
    """Copy a recipe directory into a new version folder, skipping transient build output."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns("out", "__pycache__", "*.pyc", ".pytest_cache"),
    )


def _rewrite_manifest_id(manifest_path: Path, new_rid: str) -> None:
    """Update `id:` in manifest.yml in place while preserving comments and layout."""
    txt = manifest_path.read_text(encoding="utf-8")
    new_txt, count = re.subn(r"(?m)^id:\s*.*$", f"id: {new_rid}", txt, count=1)
    if count == 0:
        new_txt = f"id: {new_rid}\n" + txt
    manifest_path.write_text(new_txt, encoding="utf-8")


def apply_promoted_recipes(
    improve_dir: Path,
    *,
    recipes: tuple[str, ...] | None = None,
    repo_root: Path = ROOT,
    bump_version: bool = False,
    keep_versions: int = DEFAULT_KEEP_VERSIONS,
) -> list[str]:
    """Promote winning recipe source files into `recipes/`.

    - When `bump_version=False`: updates `recipes/<rid>` in place.
    - When `bump_version=True`: creates `recipes/<kind>/v<N+1>` (preserving `<rid>`
      untouched as a rollback buffer) and prunes older versions beyond `keep_versions`
      so only the last `keep_versions` (default 2) remain per asset kind.
    """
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
        w_total = int(wrec.get("total") or 0)
        w_score = int(wrec.get("score") or 0)
        raw_qual = wrec.get("quality_score")
        w_qual = float(raw_qual) if raw_qual is not None else (100.0 * w_score / max(1, w_total))
        if wrec.get("status") not in (None, "judged") or w_total <= 0:
            continue
        if w_qual < MIN_PROMOTION_QUALITY or (w_score / max(1, w_total)) < MIN_PROMOTION_VISION_RATIO:
            print(
                f"[sync_readme_assets] skipping {rid} winner {winner}: "
                f"below quality floor ({w_qual:.1f}/100, {w_score}/{w_total})",
                file=sys.stderr,
            )
            continue
        best_glb = best_dir / f"{kind}.glb"
        if not best_glb.exists() or best_glb.stat().st_size <= 0:
            continue

        rdir = repo_root / "recipes" / rid
        manifest_path = rdir / "manifest.yml"
        if not manifest_path.exists():
            continue
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        source_candidates = [str(manifest["script"])] if manifest.get("script") else []
        if manifest.get("mesh_script"):
            source_candidates.append(str(manifest["mesh_script"]))
        if manifest.get("mesh_blueprint"):
            source_candidates.append(str(manifest["mesh_blueprint"]))
        else:
            for cand in ("blueprint.yml", "blueprint.yaml", "blueprint.json"):
                if (best_dir / cand).is_file() or (rdir / cand).is_file():
                    source_candidates.append(cand)
                    break
        nf_rel = str(manifest.get("neural_full_glb") or "").strip()
        if nf_rel and (best_dir / nf_rel).is_file():
            source_candidates.append(nf_rel)
        candidates = list(source_candidates)
        if (best_dir / "parts_state.json").is_file():
            candidates.append("parts_state.json")

        # Check whether at least one *source* file (blueprint.yml / mesh.py) actually differs
        # (never bump a version if only parts_state.json score history changed).
        changed_files: list[tuple[str, bytes]] = []
        source_changed = False
        source_set = set(source_candidates)
        for rel in candidates:
            src = best_dir / rel
            dst = rdir / rel
            if not src.is_file():
                continue
            data = src.read_bytes()
            if not dst.exists() or dst.read_bytes() != data:
                changed_files.append((rel, data))
                if rel in source_set:
                    source_changed = True
        if not changed_files or not source_changed:
            continue

        # Anti-oscillation: compute combined source fingerprint and reject bumping to a state
        # that already exists in an earlier recipes/<kind>/v* version.
        def _src_fp(base_d: Path, overrides: dict[str, bytes] | None = None) -> str:
            h = hashlib.sha256()
            ov = overrides or {}
            for rel in source_candidates:
                raw_b = ov.get(rel)
                if raw_b is None:
                    fp_p = base_d / rel
                    raw_b = fp_p.read_bytes() if fp_p.is_file() else b""
                if rel.lower().endswith((".glb", ".gltf", ".png", ".bin")):
                    h.update(rel.encode("utf-8") + b"\0" + raw_b + b"\0")
                else:
                    norm = "\n".join(
                        ln.rstrip() for ln in raw_b.decode("utf-8", errors="replace").splitlines()
                    ).strip()
                    h.update(rel.encode("utf-8") + b"\0" + norm.encode("utf-8") + b"\0")
            return h.hexdigest()

        cand_overrides = {rel: data for rel, data in changed_files if rel in source_set}
        cand_fp = _src_fp(rdir, cand_overrides)
        dup_ver = None
        for _, vname, vpath in _numeric_versions(kind, repo_root):
            if _src_fp(vpath) == cand_fp:
                dup_ver = f"{kind}/{vname}"
                break
        if dup_ver is not None:
            print(
                f"[sync_readme_assets] skipping {rid} winner {winner}: "
                f"source files identical to existing {dup_ver} (anti-oscillation)",
                file=sys.stderr,
            )
            continue

        if bump_version:
            existing_vers = _numeric_versions(kind, repo_root)
            cur_num = int(ver[1:]) if ver.startswith("v") and ver[1:].isdigit() else 0
            next_num = max([cur_num] + [n for n, _, _ in existing_vers]) + 1
            target_rid = f"{kind}/v{next_num}"
            target_dir = repo_root / "recipes" / target_rid
            _copy_recipe_tree(rdir, target_dir)
            _rewrite_manifest_id(target_dir / "manifest.yml", target_rid)
            for rel, data in changed_files:
                dst = target_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
            pruned = _prune_old_versions(kind, repo_root, keep_versions=keep_versions)
            if pruned:
                print(f"pruned older {kind} versions (keeping last {keep_versions}): {pruned}")
            updated.append(target_rid)
        else:
            for rel, data in changed_files:
                dst = rdir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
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
                    help="promote winning recipe sources (blueprint.yml / mesh.py) into recipes/")
    ap.add_argument("--bump-version", action="store_true",
                    help="create a new version directory (vN+1) on promotion instead of overwriting vN in place")
    ap.add_argument("--keep-versions", type=int, default=DEFAULT_KEEP_VERSIONS,
                    help="rolling version buffer size per asset kind for recipes/ and docs/assets/ (0 = never prune, default: 3)")
    ap.add_argument("--prune-only", action="store_true",
                    help="prune recipes/ and docs/assets/ down to --keep-versions per asset kind and exit")
    ap.add_argument("--include-scaffolded", action="append", default=[],
                    help="newly scaffolded recipe IDs (e.g. cat/v1) to include in docs/README showcase even on v1")
    ap.add_argument("--no-render", action="store_true",
                    help="skip exporting/rendering if packs are missing")
    args = ap.parse_args(argv)
    if args.prune_only:
        pruned_map = prune_repo_versions(ROOT, keep_versions=args.keep_versions)
        print(json.dumps({"keep_versions": args.keep_versions, "pruned": pruned_map}, indent=2))
        return 0

    rows = collect_showcase(
        Path(args.improve_dir),
        Path(args.out),
        render_missing=not args.no_render,
    )
    promoted_recipes: list[str] = []
    if args.apply_recipes_if_promoted:
        promoted_recipes = apply_promoted_recipes(
            Path(args.improve_dir),
            repo_root=ROOT,
            bump_version=args.bump_version,
            keep_versions=args.keep_versions,
        )
        print(f"recipes promoted: {promoted_recipes}")
        by_kind = {rid.split("/", 1)[0]: rid for rid in promoted_recipes}
        for r in rows:
            k = r["recipe"].split("/", 1)[0]
            if r.get("promoted"):
                if k in by_kind:
                    if args.bump_version:
                        r["recipe"] = f"{r['recipe']} -> {by_kind[k]}"
                else:
                    # Promotion was blocked by quality floor or anti-oscillation guard.
                    r["promoted"] = False
                    r["source"] = "shipped"
                    r["winner"] = "base"

    table_md = render_showcase_table(rows)
    (Path(args.out) / "README_SHOWCASE.md").write_text(table_md + "\n", encoding="utf-8")
    print(table_md)

    force_set = {
        part.strip()
        for raw in (args.include_scaffolded or [])
        for part in str(raw).split(",")
        if part.strip()
    }
    if args.apply_docs or args.apply_docs_if_promoted:
        updated = apply_docs(
            rows,
            Path(args.out),
            only_promoted=args.apply_docs_if_promoted and not args.apply_docs,
            force_recipes=force_set,
        )
        print(f"docs showcase updated: {updated}")
    if args.keep_versions > 0 and (args.apply_recipes_if_promoted or args.apply_docs or args.apply_docs_if_promoted):
        pruned_all = prune_repo_versions(ROOT, keep_versions=args.keep_versions)
        if pruned_all:
            print(f"pruned older versions across repo (keeping last {args.keep_versions}): {pruned_all}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
