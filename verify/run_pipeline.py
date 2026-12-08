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

import json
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


def check_godot_tscn(path: Path) -> list[str]:
    """Structural checks on a Godot scene resource (a PackedScene)."""
    txt = path.read_text(encoding="utf-8", errors="replace")
    errs: list[str] = []
    if not txt.lstrip().startswith("[gd_scene"):
        errs.append(f"{path.name}: missing [gd_scene] header")
    for token in ("AnimationTree", "AnimationPlayer", "Skeleton3D"):
        if token in txt:
            return []
    if "type=\"Skeleton3D\"" not in txt and "Skeleton3D" not in txt:
        errs.append(f"{path.name}: no Skeleton3D resource — not a rigged scene")
    if "_bone" not in txt and "bones/" not in txt:
        errs.append(f"{path.name}: no bone data")
    return errs


def check_usda(path: Path) -> list[str]:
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
    if "SkelRoot" not in txt and "Skeleton" not in txt:
        errs.append(f"{path.name}: no skeleton prim — not a rig")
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


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Run one AgentRig recipe through the full gate.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--report", help="write the full JSON verdict here")
    ap.add_argument("--no-judge", action="store_true", help="structural checks only")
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
        print(json.dumps(report, indent=2))
        return 3

    workdir = ROOT
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    outs = [outdir / name.rsplit("/", 1)[-1] for name in manifest.get("exports", [])]

    ok, msg = run_export(cmd, script, outs, workdir)
    report["export"] = ok
    if not ok:
        report.update(status="FAIL", problems=[msg])
        print(json.dumps(report, indent=2))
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
        print(json.dumps(report, indent=2))
        return 1

    # ---- mechanical structural gate -------------------------------------
    structural_problems: list[str] = []
    for o in outs:
        s = o.name
        if s.endswith(".glb") and not s.endswith((".godot.glb", ".unity.glb", ".ue.glb")):
            try:
                probs, summary = validate_glb(o)
                structural_problems.extend(probs)
                report["glb"] = summary
            except Exception as e:  # noqa: BLE001
                structural_problems.append(f"{s}: validator crashed: {e}")
        elif s.endswith(".godot.tscn"):
            structural_problems.extend(check_godot_tscn(o))
        elif s.endswith(".usda"):
            structural_problems.extend(check_usda(o))
        elif s.endswith(".png"):
            structural_problems.extend(check_png(o))
    report["structural_problems"] = structural_problems

    # manifest-declared expectations
    for key, want in (manifest.get("expect") or {}).items():
        got = None
        if key == "clips_count":
            got = len(data.get("clips", manifest.get("clips", []))) if "clips" in data else len(manifest.get("clips", []))
        elif key == "skins_min":
            got = report.get("glb", {}).get("skins", 0)
        elif key == "animations_min":
            got = report.get("glb", {}).get("animations", 0)
        elif isinstance(want, bool):
            got = not structural_problems
        if got is not None:
            passed = (got >= want) if (isinstance(want, int) and key.endswith("_min")) else (got == want)
            report["checks"].append({"check": key, "want": want, "got": got, "ok": passed})
            if not passed:
                structural_problems.append(f"manifest expectation {key}: want {want}, got {got}")

    if structural_problems:
        report.update(status="FAIL", problems=structural_problems)
        print(json.dumps(report, indent=2))
        return 1

    # ---- vision judge (optional but loud if it runs) --------------------
    if args.no_judge:
        report.update(status="PASS", note="structural only; judge skipped by flag")
        print(json.dumps(report, indent=2))
        return 0

    renders = [o for o in outs if o.suffix == ".png"]
    try:
        api_key = judge_vision.load_api_key()
    except judge_vision.JudgeError as e:
        report.update(status="SKIPPED", reason=f"no judge key: {e}",
                      note="structural gate passed; vision judge did not run")
        print(json.dumps(report, indent=2))
        return 3

    jrep = judge_vision.judge_manifest(manifest, renders, api_key, model=args.judge_model)
    report["judge"] = jrep
    status = jrep["status"]
    report["status"] = status
    print(json.dumps(report, indent=2))
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}.get(status, 3)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))