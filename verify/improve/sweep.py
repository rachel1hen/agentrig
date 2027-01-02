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
    script_rel = manifest.get("script")
    script = (Path(base_recipe) / str(script_rel)) if script_rel else None
    mesh_rel_opt, _ = resolve_mesh_source(manifest, base_recipe)
    mesh_rel = str(mesh_rel_opt or "")
    has_script = bool(script is not None and script.exists())
    has_mesh = bool(mesh_rel and (base_recipe / mesh_rel).exists())
    if not has_script and not has_mesh and not mesh_rewrites and not manifest.get("neural_full_glb"):
        raise FileNotFoundError(f"no blueprint.yml or mesh_script in {base_recipe}")
    base_text = (
        base_text_override
        if base_text_override is not None
        else (script.read_text(encoding="utf-8") if has_script and script is not None else "")
    )
    eff_mesh_base = (
        mesh_text_override
        if mesh_text_override is not None
        else ((base_recipe / mesh_rel).read_text(encoding="utf-8") if has_mesh else "")
    )
    skip = skip or set()
    candidates: list[tuple[str, str, str | None, list[str], bool]] = []
    if include_axes:
        axes = load_axes(base_recipe)
        if base_text:
            candidates += [(n, t, mesh_text_override, c, False) for n, t, c
                           in expand_axes(base_text, axes, grid=grid)]
        elif eff_mesh_base:
            candidates += [(n, "", t, c, True) for n, t, c
                           in expand_axes(eff_mesh_base, axes, grid=grid)]
    for n, t, c in (rewrites or []):
        candidates.append((n, t, mesh_text_override, c, False))
    for n, mt, c in (mesh_rewrites or []):
        candidates.append((n, base_text, mt, c, True))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Variant] = []
    seen: set[str] = set()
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
        if script is not None and (text or script.exists()):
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
    rel = manifest.get("script")
    if not rel:
        return ""
    script = variant.recipe_dir / str(rel)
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
NEURAL_POLISH_PRESETS: tuple[dict, ...] = (
    {
        "name": "pbr_crisp_cavity",
        "changes": ["normal_strength=3.2", "ao_floor=0.35", "contrast_boost=1.09", "roughness_factor=0.52"],
        "polish": {
            "normal_strength": 3.2,
            "normal_scale": 1.05,
            "ao_floor": 0.35,
            "ao_strength": 0.94,
            "roughness_base": 0.80,
            "roughness_range": 0.18,
            "roughness_factor": 0.52,
            "metallic_factor": 0.04,
            "contrast_boost": 1.09,
            "luma_gain": 1.04,
        },
        "render_fx": {
            "rim_light": True,
            "contact_shadows": True,
            "subsurface_scattering": True,
            "bloom": True,
            "ao_maps": True,
            "roughness_maps": True,
            "albedo_maps": True,
        },
    },
    {
        "name": "pbr_carved_stone",
        "changes": ["normal_strength=3.6", "ao_floor=0.30", "roughness_factor=0.68", "contrast_boost=1.12"],
        "polish": {
            "normal_strength": 3.6,
            "normal_scale": 1.15,
            "ao_floor": 0.30,
            "ao_strength": 0.96,
            "roughness_base": 0.88,
            "roughness_range": 0.12,
            "roughness_factor": 0.68,
            "metallic_factor": 0.02,
            "contrast_boost": 1.12,
            "luma_gain": 1.02,
        },
        "render_fx": {
            "rim_light": True,
            "contact_shadows": True,
            "cascaded_shadows": True,
            "ao_maps": True,
            "roughness_maps": True,
            "albedo_maps": True,
        },
    },
    {
        "name": "pbr_satin_subsurface",
        "changes": ["normal_strength=2.5", "roughness_factor=0.44", "luma_gain=1.07", "subsurface=on"],
        "polish": {
            "normal_strength": 2.5,
            "normal_scale": 0.92,
            "ao_floor": 0.42,
            "ao_strength": 0.85,
            "roughness_base": 0.72,
            "roughness_range": 0.22,
            "roughness_factor": 0.44,
            "metallic_factor": 0.05,
            "contrast_boost": 1.06,
            "luma_gain": 1.07,
        },
        "render_fx": {
            "rim_light": True,
            "subsurface_scattering": True,
            "bloom": True,
            "contact_shadows": True,
            "ao_maps": True,
            "roughness_maps": True,
            "albedo_maps": True,
        },
    },
    {
        "name": "pbr_hero_studio_rim",
        "changes": ["normal_strength=3.0", "ao_floor=0.38", "roughness_factor=0.50", "bloom=on"],
        "polish": {
            "normal_strength": 3.0,
            "normal_scale": 1.0,
            "ao_floor": 0.38,
            "ao_strength": 0.90,
            "roughness_base": 0.78,
            "roughness_range": 0.18,
            "roughness_factor": 0.50,
            "metallic_factor": 0.06,
            "contrast_boost": 1.08,
            "luma_gain": 1.06,
        },
        "render_fx": {
            "rim_light": True,
            "bloom": True,
            "contact_shadows": True,
            "volumetric_fog": True,
            "ao_maps": True,
            "roughness_maps": True,
            "albedo_maps": True,
        },
    },
)


def build_neural_polish_variants(
    base_recipe: Path,
    outdir: Path,
    *,
    max_variants: int = 4,
    skip: set[str] | None = None,
    specs: list[dict] | None = None,
    origin: str = "grid",
) -> list[Variant]:
    """Build non-destructive PBR surface & render_fx polish variants for `preserve_source_mesh` neural_full_glb recipes."""
    base_recipe = Path(base_recipe)
    manifest = yaml.safe_load((base_recipe / "manifest.yml").read_text(encoding="utf-8")) or {}
    raw_rel = manifest.get("neural_full_glb")
    if not raw_rel:
        return []
    src_glb = base_recipe / str(raw_rel)
    if not src_glb.is_file():
        return []

    import hybrid_front as _hf

    skip_set = set(skip or ())
    cand_specs = list(specs) if specs is not None else [dict(p) for p in NEURAL_POLISH_PRESETS]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Variant] = []
    seen: set[str] = set()
    for sp in cand_specs:
        if len(written) >= max_variants:
            break
        name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(sp.get("name") or "pbr_polish")).strip("_")
        if not name or name in skip_set or name in seen:
            continue
        seen.add(name)
        dest = outdir / name
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(base_recipe, dest, ignore=shutil.ignore_patterns(AXES_FILE, "__pycache__", "*.pyc"))
        polish_kw = {k: float(v) for k, v in (sp.get("polish") or {}).items() if isinstance(v, (int, float))}
        try:
            _hf.polish_neural_glb_surface(src_glb, dest / str(raw_rel), **polish_kw)
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            continue
        rfx_patch = sp.get("render_fx")
        if isinstance(rfx_patch, dict) and rfx_patch:
            cur_man = yaml.safe_load((dest / "manifest.yml").read_text(encoding="utf-8")) or {}
            cur_rfx = dict(cur_man.get("render_fx") or {})
            for fk, fv in rfx_patch.items():
                cur_rfx[str(fk)] = fv
            cur_man["render_fx"] = cur_rfx
            (dest / "manifest.yml").write_text(yaml.safe_dump(cur_man, sort_keys=False, allow_unicode=True), encoding="utf-8")
        changes = [str(c) for c in (sp.get("changes") or ["neural_pbr_polish"])]
        written.append(Variant(name, dest, origin, changes))
    return written


NEURAL_REFINE_PRESETS: tuple[dict, ...] = (
    {
        "name": "ref_uv_focal_crisp",
        "changes": ["uv_front_sharpness=0.86", "procedural_focal_parts=auto", "normal_strength=2.9"],
        "uv_front_sharpness": 0.86,
        "procedural_focal_parts": "auto",
        "polish": {
            "normal_strength": 2.9,
            "normal_scale": 0.96,
            "contrast_boost": 1.05,
            "luma_gain": 1.02,
        },
        "params": {
            "grid_res": 84,
            "taubin_passes": 1,
            "relief_scale": 0.055,
            "depth_exponent": 0.44,
            "back_delight_mix": 0.40,
            "uv_front_sharpness": 0.86,
            "procedural_focal_parts": "auto",
        },
    },
    {
        "name": "ref_uv_focal_strong",
        "changes": ["uv_front_sharpness=0.95", "procedural_focal_parts=head_and_horn", "normal_strength=3.2"],
        "uv_front_sharpness": 0.95,
        "procedural_focal_parts": "head_and_horn",
        "polish": {
            "normal_strength": 3.2,
            "normal_scale": 1.00,
            "contrast_boost": 1.08,
            "luma_gain": 1.03,
        },
        "params": {
            "grid_res": 92,
            "taubin_passes": 0,
            "relief_scale": 0.064,
            "depth_exponent": 0.48,
            "back_delight_mix": 0.44,
            "uv_front_sharpness": 0.95,
            "procedural_focal_parts": "head_and_horn",
        },
    },
    {
        "name": "reconstruct_hybrid_rust",
        "mode": "reconstruct",
        "changes": ["reconstruct=agentrig_kit_reconstruct", "grid_res=92", "taubin_passes=1", "uv_front_sharpness=0.88", "procedural_focal_parts=auto"],
        "uv_front_sharpness": 0.88,
        "procedural_focal_parts": "auto",
        "params": {
            "grid_res": 92,
            "taubin_passes": 1,
            "relief_scale": 0.062,
            "depth_exponent": 0.46,
            "thickness_scale": 1.05,
            "back_delight_mix": 0.42,
            "uv_front_sharpness": 0.88,
            "procedural_focal_parts": "auto",
            "back_dome_ratio": 0.82,
            "keep_largest_component": True,
        },
    },
    {
        "name": "reconstruct_hybrid_crisp",
        "mode": "reconstruct",
        "changes": ["reconstruct=agentrig_kit_reconstruct", "grid_res=108", "taubin_passes=1", "uv_front_sharpness=0.94", "relief_scale=0.072"],
        "uv_front_sharpness": 0.94,
        "procedural_focal_parts": "auto",
        "params": {
            "grid_res": 108,
            "taubin_passes": 1,
            "relief_scale": 0.072,
            "depth_exponent": 0.44,
            "thickness_scale": 1.05,
            "back_delight_mix": 0.46,
            "back_dome_ratio": 0.80,
            "keep_largest_component": True,
            "uv_front_sharpness": 0.94,
            "procedural_focal_parts": "auto",
        },
    },
    {
        "name": "reconstruct_hybrid_deep",
        "mode": "reconstruct",
        "changes": ["reconstruct=agentrig_kit_reconstruct", "grid_res=100", "taubin_passes=2", "depth_exponent=0.52", "thickness_scale=1.14"],
        "uv_front_sharpness": 0.90,
        "procedural_focal_parts": "auto",
        "params": {
            "grid_res": 100,
            "taubin_passes": 2,
            "relief_scale": 0.068,
            "depth_exponent": 0.52,
            "thickness_scale": 1.14,
            "back_delight_mix": 0.52,
            "back_dome_ratio": 0.90,
            "keep_largest_component": True,
            "uv_front_sharpness": 0.90,
            "procedural_focal_parts": "auto",
        },
    },
)


def build_neural_refinement_variants(
    base_recipe: Path,
    outdir: Path,
    *,
    ref_image: Path | None = None,
    max_variants: int = 3,
    skip: set[str] | None = None,
    specs: list[dict] | None = None,
    origin: str = "grid",
    allow_reconstruct: bool = True,
) -> list[Variant]:
    """Unlock frozen `neural_full.glb` meshes on ref-fidelity failure: project sharp front UV, attach eyes/horn, and sweep params."""
    base_recipe = Path(base_recipe)
    manifest = yaml.safe_load((base_recipe / "manifest.yml").read_text(encoding="utf-8")) or {}
    raw_rel = manifest.get("neural_full_glb")
    if not raw_rel:
        return []
    src_glb = base_recipe / str(raw_rel)
    if not src_glb.is_file():
        return []
    eff_ref = Path(ref_image) if ref_image else None
    if eff_ref is None or not eff_ref.is_file():
        r_str = str(manifest.get("reference_image") or "").strip()
        if r_str:
            cand = base_recipe / r_str
            if cand.is_file():
                eff_ref = cand
    if eff_ref is None or not eff_ref.is_file():
        return build_neural_polish_variants(base_recipe, outdir, max_variants=max_variants, skip=skip, origin=origin)

    import hybrid_front as _hf
    try:
        import local_gen3d as _lg
    except Exception:  # noqa: BLE001
        _lg = None

    subj_hint = str(manifest.get("kind") or manifest.get("id") or base_recipe.parent.name).split("/")[0].replace("_", " ").strip()
    arch_hint = ""
    dspec_p = base_recipe / str(manifest.get("design_spec") or "design_spec.yml")
    if dspec_p.is_file():
        try:
            ds = yaml.safe_load(dspec_p.read_text(encoding="utf-8")) or {}
            arch_hint = str(((ds.get("subject") or {}).get("archetype")) or "").strip()
        except Exception:  # noqa: BLE001
            pass

    skip_set = set(skip or ())
    cand_specs = list(specs) if specs is not None else [dict(p) for p in NEURAL_REFINE_PRESETS]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: list[Variant] = []
    seen: set[str] = set()
    has_horn_subj = any(k in subj_hint.lower() for k in ("unicorn", "horn", "narwhal", "rhino", "triceratops", "demon", "imp"))

    for sp in cand_specs:
        if len(written) >= max_variants:
            break
        name = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(sp.get("name") or "ref_refine")).strip("_")
        if not name or name in skip_set or name in seen:
            continue
        mode = str(sp.get("mode") or "refine")
        focal_mode = str(sp.get("procedural_focal_parts") or "auto")
        if focal_mode == "head_and_horn" and not has_horn_subj:
            focal_mode = "eyes_only"
        uv_sharp = float(sp.get("uv_front_sharpness", 0.86))
        params = dict(sp.get("params") or {})
        params["uv_front_sharpness"] = uv_sharp
        params["procedural_focal_parts"] = focal_mode

        seen.add(name)
        dest = outdir / name
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(base_recipe, dest, ignore=shutil.ignore_patterns(AXES_FILE, "__pycache__", "*.pyc"))
        dest_glb = dest / str(raw_rel)

        ok_written = False
        if mode == "reconstruct" and allow_reconstruct and _lg is not None:
            raw_tmp = dest / "assets" / "_raw_reconstruct.glb"
            try:
                gres = _lg.generate_local_mesh(
                    prompt=f"{subj_hint}. {manifest.get('brief') or ''}".strip(),
                    out_glb=raw_tmp,
                    reference_image=eff_ref,
                    prefer_backend="agentrig_kit_reconstruct",
                    strict_backend=True,
                    skip_retopo=True,
                    archetype=arch_hint,
                    recon_params_override=params,
                )
                if gres.ok and raw_tmp.is_file() and raw_tmp.stat().st_size > 0:
                    _hf.prepare_neural_full_glb(
                        raw_tmp,
                        dest_glb,
                        bake_size=1024,
                        source_backend=str(gres.backend_used or "agentrig_kit_reconstruct"),
                        ref_image=eff_ref,
                        uv_front_sharpness=uv_sharp,
                        procedural_focal_parts=focal_mode,
                        subject_hint=subj_hint,
                        archetype_hint=arch_hint,
                    )
                    raw_tmp.unlink(missing_ok=True)
                    ok_written = True
            except Exception:  # noqa: BLE001
                ok_written = False
            if not ok_written:
                raw_tmp.unlink(missing_ok=True)

        if not ok_written and mode != "reconstruct":
            polish_kw = {k: float(v) for k, v in (sp.get("polish") or {}).items() if isinstance(v, (int, float))}
            try:
                _hf.refine_neural_glb_with_reference(
                    src_glb,
                    dest_glb,
                    ref_image=eff_ref,
                    uv_front_sharpness=uv_sharp,
                    procedural_focal_parts=focal_mode,
                    subject_hint=subj_hint,
                    archetype_hint=arch_hint,
                    **polish_kw,
                )
                ok_written = True
            except Exception:  # noqa: BLE001
                ok_written = False

        if not ok_written:
            shutil.rmtree(dest, ignore_errors=True)
            continue

        cur_man = yaml.safe_load((dest / "manifest.yml").read_text(encoding="utf-8")) or {}
        cur_man["unlocked_from_preserve"] = True
        cur_man["reconstruction_params"] = params
        if isinstance(sp.get("render_fx"), dict) and sp.get("render_fx"):
            rfx = dict(cur_man.get("render_fx") or {})
            for rk, rv in sp["render_fx"].items():
                if isinstance(rv, bool):
                    rfx[str(rk)] = rv
            cur_man["render_fx"] = rfx
        (dest / "manifest.yml").write_text(yaml.safe_dump(cur_man, sort_keys=False, allow_unicode=True), encoding="utf-8")
        changes = [str(c) for c in (sp.get("changes") or ["neural_ref_refine"])]
        written.append(Variant(name, dest, origin, changes))
    return written
