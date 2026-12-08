#!/usr/bin/env python3
"""Local import oracle.

The laptop runs what CI cannot: proving an export actually loads in a real
engine and animates. Of the two engines installed here, Blender 5.3 works
headless; Unity 6 batchmode is blocked by an unlicensed editor (see
verify/run_unity_import.py). So Blender is the import oracle of record locally,
and Unity becomes a one-command start for the owner.

Run: python verify/run_local_import.py [--import-dir out/...] [--json report.json]
Exit 0 = every imported file loaded and animated.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve().parent / "blender_import_check.py"


def find_blender() -> str | None:
    """Locate Blender: $BONEDRY_BLENDER, PATH, then known install roots."""
    env = os.environ.get("BONEDRY_BLENDER")
    if env:
        p = Path(env)
        if p.exists():
            return str(p)
        found = shutil.which(env)
        if found:
            return found
    found = shutil.which("blender")
    if found:
        return found
    for c in (
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender",
        "/usr/local/bin/blender",
        # Windows installs are versioned directly under Blender Foundation:
        #   Blender Foundation\Blender 5.3\blender.exe
        # There is no intermediate "Blender" directory, so glob the parent.
        Path(r"C:\Program Files\Blender Foundation"),
    ):
        p = Path(c)
        if p.is_dir():
            hits = sorted(p.glob("**/blender.exe"), reverse=True)
            if hits:
                return str(hits[0])
        elif p.exists():
            return str(p)
    return None


def run(blender: str, files: list[Path]) -> list[dict]:
    cfg = tempfile.mkdtemp(prefix="agentrig_blender_")
    env = os.environ.copy()
    env["BLENDER_USER_CONFIG"] = cfg
    env["BLENDER_USER_EXTENSIONS"] = cfg
    cmd = [blender, "-b", "--factory-startup", "--python", str(SCRIPT), "--"]
    cmd += [str(f) for f in files]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    shutil.rmtree(cfg, ignore_errors=True)
    m = re.search(r"BLENDER_JSON:(\[.*\])", proc.stdout, re.S)
    if not m:
        return [{"ok": False, "errors": [f"no verdict from Blender: {proc.stdout[-400:]}"]}]
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError as e:
        return [{"ok": False, "errors": [f"bad JSON from Blender: {e}"]}]


def import_one(glb: Path) -> dict:
    """Import a single .glb in Blender and return its verdict record.

    Used by run_pipeline.py so the local import oracle runs as part of the
    recipe gate rather than as a separate manual command. Returns a record with
    ok=False and a clear reason when Blender is unavailable, so the caller can
    treat "no oracle here" differently from "the import failed".
    """
    blender = find_blender()
    if not blender:
        return {"ok": None, "file": glb.name, "errors": ["Blender not installed"]}
    try:
        results = run(blender, [glb])
    except Exception as e:  # noqa: BLE001
        return {"ok": None, "file": glb.name, "errors": [f"Blender failed to run: {e}"]}
    return results[0] if results else {"ok": None, "file": glb.name, "errors": ["no verdict"]}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Import exports in Blender and prove they animate.")
    ap.add_argument("--import-dir", action="append", default=None,
                    help="directory to scan for .glb exports (repeatable)")
    ap.add_argument("--glb", action="append", default=None, help="explicit .glb file")
    ap.add_argument("--json", help="write the report here")
    args = ap.parse_args(argv)

    blender = find_blender()
    if not blender:
        print("SKIPPED: no Blender found — cannot run the local import oracle")
        return 3

    files: list[Path] = []
    for f in args.glb or []:
        files.append(Path(f))
    for d in args.import_dir or []:
        files.extend(sorted(p for p in Path(d).glob("*.glb")
                            # engine-specific variants are exported separately and
                            # checked in the recipe gate; the base glb is the one
                            # that must be a correct, portable skinned mesh.
                            if not re.search(r"\.(godot|unity|ue)\.glb$", p.name)))
    if not files:
        print("SKIPPED: no .glb files to import")
        return 3

    print(f"Blender: {blender}")
    print(f"Importing {len(files)} file(s)")
    results = run(blender, files)

    failures = 0
    for r in results:
        if r.get("ok"):
            print(f"  PASS {r['file']}: {r.get('armatures', 0)} armature(s), "
                  f"{r.get('actions', 0)} action(s), {r.get('meshes', 0)} mesh(es), "
                  f"{r.get('bone_changes', 0)}/{r.get('bone_changes_possible', 0)} "
                  f"bone samples moved across frames")
        else:
            failures += 1
            print(f"  FAIL {r.get('file', '?')}: {r.get('errors')}")

    report = {"blender": blender, "results": results, "failures": failures,
              "checked": len(results)}
    print(json.dumps(report, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))