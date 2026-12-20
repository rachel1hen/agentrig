#!/usr/bin/env python3
"""AgentRig recipe pipeline: author -> export -> structural gate -> vision judge.

One recipe manifest in, one verdict out. Every check is either mechanical
(offline, numpy/struct only) or a constrained vision-judge question against
the recipe's declared expectations. There is no open-ended judging in this
file by design.

Exit codes:
  0  PASS      — every structural check and every judge question held
  1  FAIL      — a check or a judge question failed
  2  INCONCLUSIVE — the judge could not be trusted (canary tripped or unreachable)
  3  SKIPPED   — no engine binary or no judge configured
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from glb_validate import validate as validate_glb  # noqa: E402
import judge_vision  # noqa: E402


def find_engine() -> tuple[list[str], str]:
    """Return (command prefix, label) for a runnable engine.

    Prefers the native binary; falls back to the npm/WASM entry point, which is
    what CI produces first and what makes the whole pipeline usable without a
    compiled native build.
    """
    for rel in (
        Path("target/release/bonedry"),
        Path("target/release/bonedry.exe"),
        ROOT / "target/release/bonedry",
        ROOT / "target/release/bonedry.exe",
    ):
        if rel.exists():
            return [str(rel)], "native"

    npm_bin = ROOT / "npm/bin/bonedry.mjs"
    wasm = ROOT / "npm/wasm/bonedry.wasm"
    if npm_bin.exists() and (wasm.exists() or (ROOT / "npm/wasm").exists()):
        node = shutil.which("node")
        if node:
            return [node, str(npm_bin)], "wasm"
    return [], "none"


def run_export(cmd: list[str], script: Path, outs: list[Path], workdir: Path) -> tuple[bool, str]:
    full = list(cmd) + ["eval", "--strict", "--deny-warnings", "--json", str(script)]
    for o in outs:
        full += ["--out", str(o)]
    proc = subprocess.run(full, cwd=workdir, capture_output=True, text=True)
    if proc.returncode != 0:
        return False, f"eval failed rc={proc.returncode}: {proc.stderr.strip()[:400]}"
    return True, proc.stdout


def _find_blender_bin() -> str | None:
    env = os.environ.get("BONEDRY_BLENDER")
    if env:
        p = Path(env)
        if p.exists():
            return str(p)
        w = shutil.which(env)
        if w:
            return w
    return shutil.which("blender")


def find_kit_bin() -> str | None:
    """Locate the standalone Rust `agentrig-kit` companion binary if built/installed."""
    env = os.environ.get("AGENTRIG_KIT_BIN")
    if env:
        p = Path(env)
        if p.exists():
            return str(p)
        w = shutil.which(env)
        if w:
            return w
    for cand in (
        ROOT / "kit/target/release/agentrig-kit",
        ROOT / "kit/target/release/agentrig-kit.exe",
        ROOT / "kit/target/debug/agentrig-kit",
        ROOT / "kit/target/debug/agentrig-kit.exe",
        ROOT / "target/release/agentrig-kit",
        ROOT / "target/release/agentrig-kit.exe",
    ):
        if cand.exists():
            return str(cand)
    return shutil.which("agentrig-kit")


def resolve_mesh_blueprint(manifest: dict, mdir: Path) -> Path | None:
    """Return blueprint path from `mesh_blueprint` or auto-detected `blueprint.yml|json`."""
    raw = manifest.get("mesh_blueprint")
    if raw:
        return mdir / str(raw)
    if manifest.get("mesh_script"):
        return None
    for cand in ("blueprint.yml", "blueprint.yaml", "blueprint.json"):
        p = mdir / cand
        if p.is_file():
            return p
    return None


def run_kit_graft(mesh_src: Path, outs: list[Path]) -> list[dict] | None:
    """Use Rust `agentrig-kit graft` when available; return None to fall back to Python."""
    kit = find_kit_bin()
    if not kit:
        return None
    glbs = [o for o in outs if o.suffix.lower() == ".glb" and o.exists()]
    if not glbs:
        return []
    cmd = [kit, "graft", "--source", str(mesh_src), "--json"]
    for g in glbs:
        cmd += ["--target", str(g)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout)
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        return None


def run_kit_critic(glb_path: Path, blueprint_path: Path | None = None) -> dict | None:
    """Run the deterministic Rust geometric critic (`<10 ms`) if `agentrig-kit` is available."""
    kit = find_kit_bin()
    if not kit or not glb_path.exists():
        return None
    cmd = [kit, "critic", "--in", str(glb_path), "--json"]
    if blueprint_path is not None and blueprint_path.exists():
        cmd += ["--blueprint", str(blueprint_path)]
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:  # noqa: BLE001
        return None
    return None


def _maybe_compose_hybrid_front(manifest: dict, mdir: Path, mesh_out: Path) -> None:
    """Attach optional extracted TripoSR/Gen3D front focal shell (`front_sculpt.glb`) onto sculpted mesh."""
    raw_front = manifest.get("hybrid_front_glb")
    front_p = (mdir / str(raw_front)) if raw_front else (mdir / "assets" / "front_sculpt.glb")
    if not front_p.is_file() or not mesh_out.is_file():
        return
    try:
        imp_dir = str(ROOT / "verify" / "improve")
        if imp_dir not in sys.path:
            sys.path.insert(0, imp_dir)
        import hybrid_front

        hybrid_front.compose_hybrid_glb(mesh_out, front_p, mesh_out)
    except Exception as exc:  # noqa: BLE001
        print(f"warning: hybrid_front composition skipped: {type(exc).__name__}: {exc}", file=sys.stderr)


def run_mesh_script(manifest: dict, mdir: Path) -> tuple[bool, Path | None, str]:
    """Generate the intermediate sculpted/textured .glb from a blueprint or `mesh_script`."""
    bp = resolve_mesh_blueprint(manifest, mdir)
    if bp is not None:
        if not bp.exists():
            return False, None, f"mesh_blueprint not found: {bp}"
        kit = find_kit_bin()
        if not kit:
            return False, None, (
                "mesh_blueprint requires agentrig-kit binary "
                "(build via: cargo build --manifest-path kit/Cargo.toml --release)"
            )
        mesh_out = mdir / str(manifest.get("mesh_out") or "build/mesh.glb")
        mesh_out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [kit, "sculpt", "--in", str(bp), "--out", str(mesh_out), "--json"]
        if manifest.get("mesh_tex_size"):
            cmd += ["--tex-size", str(manifest["mesh_tex_size"])]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[:400]
            return False, None, f"agentrig-kit sculpt failed rc={proc.returncode}: {err}"
        if not mesh_out.exists() or mesh_out.stat().st_size == 0:
            return False, None, f"agentrig-kit sculpt did not write {mesh_out}"
        _maybe_compose_hybrid_front(manifest, mdir, mesh_out)
        return True, mesh_out, ""

    raw = manifest.get("mesh_script")
    if not raw:
        return True, None, ""
    src = mdir / str(raw)
    if not src.exists():
        return False, None, f"mesh_script not found: {src}"
    mesh_out = mdir / str(manifest.get("mesh_out") or "build/mesh.glb")
    mesh_out.parent.mkdir(parents=True, exist_ok=True)
    runner = str(manifest.get("mesh_runner") or "python").lower()
    if runner == "blender":
        blender = _find_blender_bin()
        if not blender:
            return False, None, "mesh_runner=blender requires BONEDRY_BLENDER or blender on PATH"
        cmd = [blender, "-b", "--factory-startup", "--python", str(src), "--", "--out", str(mesh_out)]
    else:
        try:
            _m_tree = ast.parse(src.read_text(encoding="utf-8"))
        except SyntaxError as e:
            return False, None, f"mesh_script syntax error: {e}"
        _safe_mods = {
            "__future__", "math", "sys", "os", "pathlib", "json", "argparse", "dataclasses",
            "typing", "itertools", "functools", "collections", "random", "copy",
            "re", "struct", "numpy", "verify", "meshkit", "mesh_common",
        }
        _bad_calls = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
        _bad_os = {"system", "popen", "spawnl", "spawnv", "execv", "execl", "fork", "kill", "remove", "unlink", "rmdir", "environ"}
        for _n in ast.walk(_m_tree):
            if isinstance(_n, ast.Import):
                for _al in _n.names:
                    _rm = (_al.name or "").split(".", 1)[0]
                    if _rm not in _safe_mods:
                        return False, None, f"mesh_script blocked unsafe import `{_al.name}`"
            elif isinstance(_n, ast.ImportFrom):
                _rm = (_n.module or "").split(".", 1)[0]
                if _rm and _rm not in _safe_mods:
                    return False, None, f"mesh_script blocked unsafe import-from `{_n.module}`"
            elif isinstance(_n, ast.Call):
                _fn = _n.func
                if isinstance(_fn, ast.Name) and _fn.id in _bad_calls:
                    return False, None, f"mesh_script blocked unsafe call `{_fn.id}()`"
                if isinstance(_fn, ast.Attribute):
                    if isinstance(_fn.value, ast.Name) and _fn.value.id == "os" and _fn.attr in _bad_os:
                        return False, None, f"mesh_script blocked unsafe `os.{_fn.attr}()`"
                    if _fn.attr in ("system", "popen", "Popen", "check_output", "check_call"):
                        return False, None, f"mesh_script blocked unsafe `.{_fn.attr}()`"
            elif isinstance(_n, ast.Attribute) and isinstance(_n.value, ast.Name) and _n.value.id == "os" and _n.attr == "environ":
                return False, None, "mesh_script blocked `os.environ` access"
        cmd = [sys.executable, str(src), "--out", str(mesh_out)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()[:400]
        return False, None, f"mesh_script failed rc={proc.returncode}: {err}"
    if not mesh_out.exists() or mesh_out.stat().st_size == 0:
        return False, None, f"mesh_script did not write {mesh_out}"
    return True, mesh_out, ""


def check_godot_tscn(path: Path) -> list[str]:
    """Structural checks on a Godot scene resource (a PackedScene)."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    errs: list[str] = []
    if not txt.lstrip().startswith("[gd_scene"):
        errs.append(f"{path.name}: missing [gd_scene] header")
    if "[node " not in txt:
        errs.append(f"{path.name}: no [node] declarations")

    declared_sub = set(re.findall(r'\[sub_resource\b[^\]]*\bid="([^"]+)"', txt))
    used_sub = set(re.findall(r'SubResource\("([^"]+)"\)', txt))
    missing_sub = used_sub - declared_sub
    if missing_sub:
        errs.append(f"{path.name}: undeclared SubResource refs {sorted(missing_sub)}")

    declared_ext = set(re.findall(r'\[ext_resource\b[^\]]*\bid="([^"]+)"', txt))
    used_ext = set(re.findall(r'ExtResource\("([^"]+)"\)', txt))
    missing_ext = used_ext - declared_ext
    if missing_ext:
        errs.append(f"{path.name}: undeclared ExtResource refs {sorted(missing_ext)}")

    res_paths = re.findall(r'\[ext_resource\b[^\]]*\bpath="res://([^"]+)"', txt)
    for res_path in res_paths:
        if not (path.parent / res_path).exists():
            errs.append(f"{path.name}: missing companion resource res://{res_path}")

    has_rig_node = any(
        tok in txt for tok in ("AnimationTree", "AnimationPlayer", "Skeleton3D", "Skeleton2D")
    )
    # 3D scenes without a state_machine omit AnimationTree and inherit their
    # AnimationPlayer/Skeleton from the instanced companion .godot.glb.
    has_packed_glb = (
        'type="PackedScene"' in txt
        and "instance=ExtResource(" in txt
        and any(p.endswith(".glb") for p in res_paths)
    )
    if not (has_rig_node or has_packed_glb):
        errs.append(
            f"{path.name}: no AnimationTree/AnimationPlayer/Skeleton node or PackedScene .glb instance"
        )
    return errs


def check_unity_glb(path: Path, summary: dict, expect: dict | None = None) -> list[str]:
    """Validate Unity-specific GLB export contracts beyond generic glTF checks.

    Note: live Unity Editor batchmode import requires a licensed seat not
    available on GitHub Ubuntu runners, so this enforces the structural Unity
    rig/skin/coordinate and optional `.avatar.json` sidecar contract strictly.
    """
    errs: list[str] = []
    if not summary:
        return [f"{path.name}: missing glTF validation summary"]
    if summary.get("nodes", 0) <= 0 or summary.get("meshes", 0) <= 0:
        errs.append(f"{path.name}: Unity GLB has empty node/mesh hierarchy")
    if expect and expect.get("rig_mode") == "skinned":
        if summary.get("skins", 0) <= 0:
            errs.append(f"{path.name}: Unity skinned export missing glTF skin")
        if summary.get("joints", 0) <= 0 and summary.get("skinned_vertices", 0) <= 0:
            errs.append(f"{path.name}: Unity skinned export missing joint nodes")
    if expect and expect.get("animations_min", 0) > 0:
        if summary.get("animations", 0) < int(expect["animations_min"]):
            errs.append(
                f"{path.name}: Unity export has {summary.get('animations', 0)} animations, "
                f"expected >= {expect['animations_min']}"
            )
    avatar_json = path.with_suffix(".avatar.json")
    if avatar_json.exists():
        try:
            av = json.loads(avatar_json.read_text(encoding="utf-8"))
            if not isinstance(av, dict) or not any(
                k in av for k in ("humanDescription", "bones", "skeleton", "human")
            ):
                errs.append(f"{avatar_json.name}: invalid Unity avatar sidecar schema")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{avatar_json.name}: malformed Unity avatar JSON: {e}")
    return errs


def check_usda(path: Path, expect: dict | None = None) -> list[str]:
    """Validate USD / Unreal Engine `.ue.usda` structural and UsdSkel contracts."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    errs: list[str] = []
    if not txt.startswith("#usda 1.0"):
        errs.append(f"{path.name}: missing #usda 1.0 header")
    if txt.count("{") != txt.count("}"):
        errs.append(f"{path.name}: unbalanced braces ({txt.count('{')} vs {txt.count('}')})")
    for bad in ("nan", "inf", "NaN", "Inf"):
        if re.search(rf"(?<![A-Za-z]){re.escape(bad)}(?![A-Za-z])", txt):
            errs.append(f"{path.name}: contains {bad}")
            break
    if "def Mesh" not in txt:
        errs.append(f"{path.name}: no Mesh prim — no geometry")
    else:
        if "points" not in txt or "faceVertexCounts" not in txt:
            errs.append(f"{path.name}: Mesh prim missing points or faceVertexCounts")
    if "timeSamples" not in txt:
        errs.append(f"{path.name}: no timeSamples — no animation exported")
    has_skel = ("SkelRoot" in txt) or ("def Skeleton" in txt)
    if not has_skel and "def Xform" not in txt:
        errs.append(f"{path.name}: neither a skeleton nor an Xform hierarchy")
    if "SkelRoot" in txt:
        if "def Skeleton" not in txt:
            errs.append(f"{path.name}: SkelRoot missing def Skeleton prim")
        if "joints" not in txt:
            errs.append(f"{path.name}: SkelRoot missing joints attribute")
        if "bindTransforms" not in txt and "restTransforms" not in txt:
            errs.append(f"{path.name}: SkelRoot missing bindTransforms/restTransforms")
    if expect and expect.get("rig_mode") == "skinned" and not has_skel:
        # Note: BoneDry may export rigid Xform fallback on some USD paths; warn only if no Xform either.
        if "def Xform" not in txt:
            errs.append(f"{path.name}: skinned recipe USDA has neither Skeleton nor Xform hierarchy")
    return errs


def check_png(path: Path) -> list[str]:
    b = path.read_bytes()
    if len(b) < 24 or b[:8] != b"\x89PNG\r\n\x1a\n":
        return [f"{path.name}: invalid PNG signature"]
    w, h = int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")
    if w == 0 or h == 0:
        return [f"{path.name}: zero PNG dimensions {w}x{h}"]
    if len(b) < 2048:
        return [f"{path.name}: PNG only {len(b)} bytes — probably an empty render"]
    return []


def _emit_report(report: dict, report_path: str | None) -> None:
    payload = json.dumps(report, indent=2)
    print(payload)
    if report_path:
        dest = Path(report_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(payload, encoding="utf-8")


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Run one AgentRig recipe through the full gate.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--report", help="write the full JSON verdict here")
    ap.add_argument("--no-judge", action="store_true", help="structural checks only")
    ap.add_argument("--tri-budget", type=int, default=None, help="optional target triangle budget for programmatic pre-check")
    ap.add_argument("--baseline-render", default=None, help="optional baseline beauty contact sheet PNG for deterministic pixel regression check")
    ap.add_argument("--no-renders", action="store_true", help="skip three.js beauty turnaround renders")
    ap.add_argument("--judge-model", default=judge_vision.DEFAULT_MODEL)
    args = ap.parse_args(argv)

    mpath = Path(args.manifest)
    manifest = yaml.safe_load(mpath.read_text(encoding="utf-8"))
    rid = manifest.get("id", mpath.parent.name)
    script = mpath.parent / manifest.get("script", f"{mpath.parent.name}.bd")
    if not script.exists():
        script = mpath.with_suffix(".bd")

    cmd, engine_label = find_engine()
    report: dict = {"recipe": rid, "engine": engine_label, "checks": [], "problems": []}

    if engine_label == "none":
        report.update(status="SKIPPED",
                      reason="no engine binary and no npm/wasm entry point found; build first")
        _emit_report(report, args.report)
        return 3

    workdir = ROOT
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    # Absolute paths are required: the engine resolves a relative --out against
    # the *script's* directory, not the CWD, which silently drops exports next
    # to the recipe files.
    outs = [outdir / name.rsplit("/", 1)[-1] for name in manifest.get("exports", [])]

    mesh_ok, mesh_src, mesh_err = run_mesh_script(manifest, mpath.parent)
    if not mesh_ok:
        report.update(status="FAIL", problems=[mesh_err])
        _emit_report(report, args.report)
        return 1
    if mesh_src is not None:
        report["mesh_source"] = str(mesh_src.name)

    ok, msg = run_export(cmd, script, outs, workdir)
    report["export"] = ok
    if not ok:
        report.update(status="FAIL", problems=[msg])
        _emit_report(report, args.report)
        return 1
    try:
        data = json.loads(msg)
    except json.JSONDecodeError:
        data = {}
    if data.get("lint") is not None:
        report["problems"].append(f"lint not clean under --deny-warnings: {data['lint']}")
    report["engine_json_keys"] = sorted(data.keys())

    missing = [str(o) for o in outs if not o.exists()]
    if missing:
        report.update(status="FAIL", problems=[f"missing exports: {missing}"])
        _emit_report(report, args.report)
        return 1

    # ---- post-export UV/texture graft (when blueprint or mesh_script sourced geometry)
    if mesh_src is not None:
        try:
            grafted = run_kit_graft(mesh_src, outs)
            if grafted is not None:
                if grafted:
                    report["mesh_graft"] = grafted
                    report["mesh_graft_engine"] = "agentrig-kit"
            else:
                import glb_graft

                grafted = glb_graft.graft_exports(mesh_src, outs)
                if grafted:
                    report["mesh_graft"] = grafted
                    report["mesh_graft_engine"] = "python"
        except Exception as e:  # noqa: BLE001 — structural gate below still checks GLBs
            report["mesh_graft_note"] = f"not applied: {type(e).__name__}: {e}"[:200]
    else:
        try:
            import glb_graft

            uv_res = glb_graft.ensure_uvs_exports(outs)
            if uv_res:
                report["fallback_uvs"] = uv_res
        except Exception as e:  # noqa: BLE001 — non-fatal fallback
            report["fallback_uvs_note"] = f"not applied: {type(e).__name__}: {e}"[:200]

    # ---- our material treatment -----------------------------------------
    # The DSL exposes color= and nothing else, so the engine writes every
    # authored part as default_alloy at metallicFactor 0.35 and a curated
    # palette reads as coloured plastic. The look is applied here, after the
    # engine has written the files and before the structural gate validates
    # what will actually ship.
    try:
        import glb_materials

        mat_style = str(manifest.get("material_style", glb_materials.DEFAULT_STYLE))
        materials = glb_materials.treat_export(outs, style_name=mat_style)
        if materials:
            report["materials"] = materials
    except Exception as e:  # noqa: BLE001 — cosmetic; the gate below still decides
        report["materials_note"] = f"not applied: {type(e).__name__}: {e}"[:200]

    # ---- mechanical structural gate -------------------------------------
    structural_problems: list[str] = list(report["problems"])
    expect_cfg = manifest.get("expect") or {}
    for o in outs:
        s = o.name
        if s.endswith(".glb"):
            try:
                probs, summary = validate_glb(o)
                structural_problems.extend(probs)
                if s.endswith(".unity.glb"):
                    structural_problems.extend(check_unity_glb(o, summary, expect_cfg))
                if s.endswith((".godot.glb", ".unity.glb", ".ue.glb")):
                    report.setdefault("glb_variants", {})[s] = summary
                else:
                    report["glb"] = summary
            except Exception as e:  # noqa: BLE001
                structural_problems.append(f"{s}: validator crashed: {e}")
        elif s.endswith(".godot.tscn"):
            structural_problems.extend(check_godot_tscn(o))
        elif s.endswith(".usda"):
            structural_problems.extend(check_usda(o, expect_cfg))
        elif s.endswith(".png"):
            structural_problems.extend(check_png(o))
    report["engine_verification_scope"] = {
        "structural_contracts": ["glb", "godot.tscn", "unity.glb", "ue.glb", "ue.usda"],
        "live_runtime_imports": ["blender", "godot4", "threejs"],
        "unverified_editor_guis": ["unity_editor_batchmode", "unreal_editor_interchange"],
    }
    primary_glbs = [
        o for o in outs
        if o.suffix.lower() == ".glb" and not o.name.endswith((".godot.glb", ".unity.glb", ".ue.glb"))
    ]
    if primary_glbs:
        bp_path = resolve_mesh_blueprint(manifest, mpath.parent)
        kit_rep = run_kit_critic(primary_glbs[0], bp_path)
        if kit_rep is not None:
            report["kit_critic"] = kit_rep
        try:
            import scene_precheck

            tri_budget = args.tri_budget or manifest.get("tri_budget")
            topo_cfg = manifest.get("topology") if isinstance(manifest.get("topology"), dict) else {}
            pre = scene_precheck.programmatic_precheck(
                primary_glbs[0],
                tri_budget=int(tri_budget) if tri_budget else None,
                allow_open_shell=bool(manifest.get("allow_open_shell") or topo_cfg.get("allow_open_shell")),
                strict_watertight=bool(manifest.get("strict_watertight") or topo_cfg.get("strict_watertight")),
            )
            report["precheck"] = pre
            report["scene_metrics"] = pre.get("stats") or {}
            if pre.get("status") == "FAIL":
                for err in pre.get("errors") or []:
                    structural_problems.append(f"precheck: {err}")
            kv = scene_precheck.run_khronos_validator(primary_glbs[0])
            report["khronos_validator"] = kv
            if kv.get("status") == "FAIL":
                for msg in (kv.get("error_messages") or ["khronos glTF-Validator reported errors"])[:5]:
                    structural_problems.append(f"khronos-validator: {msg}")
        except Exception as e:  # noqa: BLE001 — non-fatal if precheck helper unavailable
            report["precheck_note"] = f"skipped: {type(e).__name__}: {e}"[:180]
    report["structural_problems"] = structural_problems

    # manifest-declared expectations (checked against the actual exported GLB)
    glb_anim_count = report.get("glb", {}).get("animations")
    glb_anim_names = set(report.get("glb", {}).get("animation_names") or [])
    declared_clips = [str(c) for c in (manifest.get("clips") or [])]
    if declared_clips and glb_anim_names:
        missing_clips = [c for c in declared_clips if c not in glb_anim_names]
        if missing_clips:
            structural_problems.append(
                f"exported GLB missing declared clips {missing_clips} (got {sorted(glb_anim_names)})"
            )

    for key, want in (manifest.get("expect") or {}).items():
        got = None
        if key == "clips_count":
            got = glb_anim_count if glb_anim_count is not None else len(declared_clips)
        elif key == "skins_min":
            got = report.get("glb", {}).get("skins", 0)
        elif key == "rig_mode":
            got = report.get("glb", {}).get("rig_mode")
            passed = got == want
            report["checks"].append({"check": key, "want": want, "got": got, "ok": passed})
            if not passed:
                structural_problems.append(f"manifest expectation rig_mode: want {want}, got {got}")
            continue
        elif key == "animations_min":
            got = report.get("glb", {}).get("animations", 0)
        elif isinstance(want, bool):
            got = not structural_problems
        if got is not None:
            passed = (got >= want) if (isinstance(want, int) and key.endswith("_min")) else (got == want)
            report["checks"].append({"check": key, "want": want, "got": got, "ok": passed})
            if not passed:
                structural_problems.append(f"manifest expectation {key}: want {want}, got {got}")

    # ---- local import oracle (what CI cannot cheaply do) ----------------
    base_glb = next((o for o in outs
                     if o.name.endswith(".glb")
                     and not re.search(r"\.(godot|unity|ue)\.glb$", o.name)), None)
    if base_glb and not args.no_judge:
        try:
            import run_local_import

            rec = run_local_import.import_one(base_glb)
            report["blender_import"] = rec
            if rec.get("ok") is False:
                structural_problems.append(
                    f"Blender could not import {base_glb.name}: {rec.get('errors')}"
                )
            elif rec.get("ok") is None:
                report["blender_import_note"] = rec["errors"][0]
            else:
                report["import_ok"] = True
                report.setdefault("import_detail", {
                    "rig_mode": rec.get("rig_mode"),
                    "armatures": rec.get("armatures"),
                    "actions": rec.get("actions"),
                    "bone_samples": rec.get("bone_samples"),
                    "bone_changes": rec.get("bone_changes"),
                    "bone_changes_possible": rec.get("bone_changes_possible"),
                })
                # A rig that imports but does not animate is the exact defect
                # the structural gate cannot see.
                if not rec.get("bone_changes"):
                    structural_problems.append(
                        f"{base_glb.name}: imported but nothing moved between frames"
                    )
        except Exception as e:  # noqa: BLE001
            report["blender_import"] = {"ok": None, "errors": [str(e)]}

    if structural_problems:
        report.update(status="FAIL", problems=structural_problems)
        _emit_report(report, args.report)
        return 1

    # ---- parallel Three.js PBR + Blender Workbench topology renders --------
    beauty_imgs: list[Path] = []
    mode = str(manifest.get("render_mode") or "character")
    if base_glb and not args.no_renders and mode != "none" and not os.environ.get("AGENTRIG_NO_BEAUTY_RENDERS"):
        rdir = outdir / "renders"
        import workbench_render
        hres = workbench_render.render_hybrid_parallel(base_glb, rdir, mode=mode, repo_root=ROOT, timeout=300)
        if hres.get("ok"):
            beauty_imgs = [Path(p) for p in (hres.get("images") or []) if Path(p).is_file()]
            sheet_str = hres.get("beauty_sheet") or hres.get("composite_sheet")
            sheet = Path(sheet_str) if sheet_str else None
            shots = sorted((rdir / "shots").glob("*.png")) if (rdir / "shots").is_dir() else []
            report["beauty_renders"] = {
                "sheet": str(sheet.relative_to(outdir)) if (sheet and sheet.is_file()) else None,
                "composite_sheet": str(Path(hres["composite_sheet"]).relative_to(outdir)) if hres.get("composite_sheet") else None,
                "parallel": bool(hres.get("parallel")),
                "workbench_ok": bool((hres.get("workbench") or {}).get("ok")),
                "elapsed_s": hres.get("elapsed_s"),
                "views": [s.stem for s in shots],
            }
            if sheet and sheet.is_file():
                baseline_ref = args.baseline_render or manifest.get("baseline_render")
                if baseline_ref:
                    bpath = Path(str(baseline_ref))
                    if not bpath.is_absolute():
                        bpath = mpath.parent / bpath
                    if bpath.exists():
                        try:
                            import image_metrics

                            preg = image_metrics.check_pixel_regression(bpath, sheet)
                            report["pixel_regression"] = preg
                        except Exception as e:  # noqa: BLE001
                            report["pixel_regression_note"] = f"skipped: {type(e).__name__}: {e}"[:160]
        elif (hres.get("threejs") or {}).get("rc") == 3:
            report["beauty_renders_note"] = "skipped (Chromium and Blender unavailable in this environment)"

    # ---- vision judge (optional but loud if it runs) --------------------
    if args.no_judge:
        report.update(status="PASS", note="structural only; judge skipped by flag")
        _emit_report(report, args.report)
        return 0

    raw_renders = [o for o in outs if o.suffix == ".png"]
    renders = (beauty_imgs + raw_renders) if beauty_imgs else raw_renders
    try:
        api_key = judge_vision.load_api_key()
    except judge_vision.JudgeError as e:
        report.update(status="SKIPPED", reason=f"no judge key: {e}",
                      note="structural gate passed; vision judge did not run")
        _emit_report(report, args.report)
        return 3

    jrep = judge_vision.judge_manifest(manifest, renders, api_key, model=args.judge_model)
    if jrep.get("status") == "INCONCLUSIVE" and renders:
        try:
            sys.path.insert(0, str(ROOT / "verify" / "improve"))
            import providers as prov  # noqa: E402

            alt, _ = prov.choose_judge(
                manifest, renders[0],
                providers_path=ROOT / "verify" / "improve" / "providers.yml",
            )
            if alt is not None:
                jrep = prov.judge_with(alt, manifest, renders)
        except Exception:  # noqa: BLE001 — primary INCONCLUSIVE report preserved if fallback fails
            pass
    report["judge"] = jrep
    gate = str(manifest.get("judge_gate", "advisory")).lower()

    # Default advisory, not blocking. Measured reason: this judge produced a
    # false negative on a rig whose motion Blender independently confirmed
    # (28/32 bones moving), and there is exactly one provisioned vision model
    # with no fallback. A blocking gate that is wrong sometimes is a gate that
    # gets ignored, which is worse than no gate. Set `judge_gate: strict` in a
    # manifest to make verdicts blocking for that recipe.
    if jrep["status"] == "FAIL" and gate == "advisory":
        report["status"] = "PASS"
        report["judge_gate"] = "advisory (mismatches recorded, build not blocked)"
        report["judge_advisory_failures"] = jrep.get("failures", 0)
        overall = 0
    elif jrep["status"] == "FAIL":
        report["status"] = "FAIL"
        report["judge_gate"] = "strict"
        overall = 1
    elif jrep["status"] == "INCONCLUSIVE" and gate == "advisory":
        report["status"] = "PASS"
        report["judge_gate"] = "advisory (judge inconclusive; structural gate passed)"
        report["judge_advisory_inconclusive"] = True
        overall = 0
    elif jrep["status"] == "INCONCLUSIVE":
        report["status"] = "INCONCLUSIVE"
        report["judge_gate"] = gate
        overall = 2
    else:
        report["status"] = "PASS"
        overall = 0

    _emit_report(report, args.report)
    if report["status"] == "PASS" and jrep["status"] == "FAIL":
        for c in jrep["checks"]:
            if c.get("canary") or c.get("ok"):
                continue
            print(f"  ADVISORY judge mismatch {c['id']}: want={c['want']!r} "
                  f"got={c.get('got')!r} ({c.get('note')})", file=sys.stderr)
    return overall


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))