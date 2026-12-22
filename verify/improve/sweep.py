"""Declared parameter sweep: axes in recipes/<kind>/vN/improve.yml -> variants.

Every axis is an explicit regex substitution on the pack script, so a variant is
fully reproducible from the recipe directory plus improve.yml — no hidden state,
and no model in the loop unless the rewrite module is asked for one. A variant
that does not survive --strict --deny-warnings is dropped by the loop before any
judge call, so a declared axis can safely probe values that turn out to be illegal.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

AXES_FILE = "improve.yml"


@dataclass
class Variant:
    name: str
    recipe_dir: Path
    origin: str                      # "grid" | "llm"
    changes: list[str] = field(default_factory=list)
    # Filled in by the loop as it runs.
    status: str = "pending"          # pending | ok | rejected | judged
    detail: str = ""
    score: int | None = None
    judge: dict = field(default_factory=dict)
    mesh_script: str | None = None


def load_axes(recipe_dir: Path) -> list[dict]:
    path = Path(recipe_dir) / AXES_FILE
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    axes = []
    for a in raw.get("axes") or []:
        if not a.get("id") or not a.get("find") or not a.get("sub"):
            raise ValueError(f"{path.name}: axis needs id, find and sub — got {a!r}")
        axes.append(a)
    return axes


def apply_axis(text: str, axis: dict, value) -> tuple[str, int]:
    """Substitute one axis value; return (new_text, substitution_count)."""
    pattern = re.compile(str(axis["find"]))
    sub = str(axis["sub"]).replace("{v}", str(value))
    count = 0 if str(axis.get("count", "1")).lower() == "all" else 1
    new, n = pattern.subn(sub, text, count=count or 0)
    return new, n


def expand_axes(base_text: str, axes: list[dict], *, grid: bool = False
                ) -> list[tuple[str, str, list[str]]]:
    """Return (name, new_text, changes) for the declared axes.

    One axis at a time from the base unless `grid: true`, which takes the full
    cartesian product — far more variants, and only worth it once a single-axis
    sweep has narrowed the interesting axes. An axis whose `find` no longer
    matches the pack contributes nothing rather than a silently-unchanged variant.
    """
    if not axes:
        return []
    out: list[tuple[str, str, list[str]]] = []
    if not grid:
        for axis in axes:
            for value in axis.get("values", []):
                text, n = apply_axis(base_text, axis, value)
                if n == 0 or text == base_text:
                    continue
                out.append((f"{axis['id']}-{value}", text,
                            [f"{axis['id']}={value}"]))
        return out

    # Pairwise (2-axis) combinations first so multi-round sweeps test focused
    # interactions before falling back to full multi-axis Cartesian combos.
    seen_labels: set[str] = set()
    for i in range(len(axes)):
        for j in range(i + 1, len(axes)):
            a1, a2 = axes[i], axes[j]
            for v1 in a1.get("values", []):
                t1, n1 = apply_axis(base_text, a1, v1)
                if n1 == 0 or t1 == base_text:
                    continue
                for v2 in a2.get("values", []):
                    t2, n2 = apply_axis(t1, a2, v2)
                    if n2 == 0 or t2 == t1:
                        continue
                    label = f"{a1['id']}-{v1}_{a2['id']}-{v2}"
                    if label not in seen_labels:
                        seen_labels.add(label)
                        out.append((label, t2, [f"{a1['id']}={v1}", f"{a2['id']}={v2}"]))

    if len(axes) != 2:
        combos: list[tuple[str, str, list[str]]] = [("", base_text, [])]
        for axis in axes:
            nxt: list[tuple[str, str, list[str]]] = []
            for label, text, changes in combos:
                for value in axis.get("values", []):
                    new, n = apply_axis(text, axis, value)
                    if n == 0:
                        continue
                    suffix = f"{axis['id']}-{value}"
                    nxt.append((f"{label}_{suffix}" if label else suffix, new,
                                changes + [f"{axis['id']}={value}"]))
            combos = nxt
            if not combos:
                break
        for label, text, changes in combos:
            if label and text != base_text and label not in seen_labels:
                seen_labels.add(label)
                out.append((label, text, changes))
    return out


def build_variants(base_recipe: Path, outdir: Path, *, max_variants: int = 8,
                   grid: bool = False,
                   rewrites: list[tuple[str, str, list[str]]] | None = None,
                   mesh_rewrites: list[tuple[str, str, list[str]]] | None = None,
                   skip: set[str] | None = None,
                   include_axes: bool = True,
                   base_text_override: str | None = None,
                   mesh_text_override: str | None = None) -> list[Variant]:
    """Write one recipe directory per variant under `outdir`.

    `rewrites` carries LLM-produced variants as (name, script_text, notes).
    `skip` drops variants by name, so round two only proposes something new.
    `include_axes=False` writes only the rewrites. Without it the grid expansion
    runs first and a one-variant request writes a grid variant instead of the
    rewrite — which is how the rewrite path spent its first week writing
    duplicates of the first declared axis.
    """
    base_recipe = Path(base_recipe)
    manifest = yaml.safe_load((base_recipe / "manifest.yml").read_text(encoding="utf-8"))
    fallback = base_recipe.name + ".bd"
    script = Path(base_recipe) / manifest.get("script", fallback)
    if not script.exists():
        script = Path(base_recipe) / fallback
    direct_mode = str(manifest.get("pipeline_mode") or "").strip().lower() == "direct_mesh"
    if not script.exists() and not (direct_mode or mesh_rewrites):
        raise FileNotFoundError(f"no pack script in {base_recipe}")
    base_text = (
        base_text_override
        if base_text_override is not None
        else (script.read_text(encoding="utf-8") if script.exists() else "")
    )
    skip = skip or set()

    # (name, bd_text, mesh_text_to_write, changes, is_mesh_rewrite)
    candidates: list[tuple[str, str, str | None, list[str], bool]] = []
    if include_axes:
        candidates += [(n, t, mesh_text_override, c, False) for n, t, c
                       in expand_axes(base_text, load_axes(base_recipe), grid=grid)]
    for n, t, c in (rewrites or []):
        candidates.append((n, t, mesh_text_override, c, False))
    for n, mt, c in (mesh_rewrites or []):
        candidates.append((n, base_text, mt, c, True))

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Variant] = []
    seen: set[str] = set()
    mesh_rel_opt, _ = resolve_mesh_source(manifest, base_recipe)
    mesh_rel = str(mesh_rel_opt or "")
    for name, text, mesh_text, changes, is_mesh_rewrite in candidates:
        if name in skip or name in seen:
            continue
        seen.add(name)
        if len(written) >= max_variants:
            break
        dest = outdir / name
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(base_recipe, dest,
                        ignore=shutil.ignore_patterns(AXES_FILE, "__pycache__", "*.pyc"))
        if text or script.exists():
            (dest / script.name).write_text(text, encoding="utf-8")
        if mesh_text is not None and mesh_rel:
            mpath = dest / mesh_rel
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(mesh_text, encoding="utf-8")
        written.append(Variant(
            name, dest, "llm" if name.startswith("llm_") else "grid",
            changes, mesh_script=(mesh_rel if is_mesh_rewrite and mesh_rel else None),
        ))
    return written


def resolve_mesh_source(manifest: dict, rdir: Path) -> tuple[str | None, bool]:
    """Return `(rel_path, is_blueprint)` for a recipe's mesh source, auto-detecting blueprints."""
    bp = manifest.get("mesh_blueprint")
    if bp:
        return str(bp), True
    ms = manifest.get("mesh_script")
    if ms:
        return str(ms), False
    for cand in ("blueprint.yml", "blueprint.yaml", "blueprint.json"):
        if (rdir / cand).is_file():
            return cand, True
    return None, False


def read_variant_script(variant: Variant, manifest: dict) -> str:
    """The variant's current pack source, for feeding back to a rewriter."""
    script = variant.recipe_dir / manifest.get("script", "pack.bd")
    return script.read_text(encoding="utf-8") if script.exists() else ""


def read_variant_mesh_script(variant: Variant, manifest: dict) -> str:
    """The variant's current mesh_script or blueprint source (if any), for repair."""
    rel = variant.mesh_script
    if not rel:
        rel, _ = resolve_mesh_source(manifest, variant.recipe_dir)
    if not rel:
        return ""
    mpath = variant.recipe_dir / str(rel)
    return mpath.read_text(encoding="utf-8") if mpath.exists() else ""