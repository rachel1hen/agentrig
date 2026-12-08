#!/usr/bin/env python3
"""Drive the Unity batchmode import check.

BLOCKED ON THIS MACHINE. Unity 6 batchmode exits 198 with:

    No valid Unity Editor license found. Please activate your license.
    Exiting without the bug reporter. Application will terminate with return
    code 198

and the entitlement server answers 404 with "Found 0 entitlement groups and 0
free entitlements matching requested entitlement ids" for this account, so
`com.unity.editor.headless` cannot be resolved. Activating a licence needs a
Unity ID sign-in, which cannot be done from here.

So this driver exists to (a) run the check the moment a licence exists, and
(b) say clearly *why* it cannot run, rather than reporting a silent skip.

Usage:
    python verify/run_unity_import.py --glb out/biped/biped.glb \\
        --project C:\\path\\to\\AgentRigUnityCheck
Exit 0 = import passed, 1 = import failed, 3 = blocked.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EDITOR_CANDIDATES = [
    r"C:\Program Files\Unity\Hub\Editor",
    "/opt/unity/editors",
    "/Applications/Unity/Hub/Editor",
]

EDITOR_SCRIPT = Path(__file__).resolve().parent / "unity" / "AgentRigImportCheck.cs"


def find_unity() -> Path | None:
    env = os.environ.get("AGENTRIG_UNITY")
    if env and Path(env).exists():
        return Path(env)
    for root in EDITOR_CANDIDATES:
        p = Path(root)
        if not p.is_dir():
            continue
        hits = sorted(p.glob("*/Editor/Unity.exe"), reverse=True)
        hits += sorted(p.glob("*/*/Unity.app/Contents/MacOS/Unity"), reverse=True)
        hits += sorted(p.glob("*/Editor/Unity"), reverse=True)
        if hits:
            return hits[0]
    return shutil.which("unity")


def probe_licence(editor: Path) -> tuple[bool, str]:
    """Run Unity batchmode for a moment; 198 means unlicensed."""
    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as fh:
        log = Path(fh.name)
    try:
        proc = subprocess.run(
            [str(editor), "-batchmode", "-quit", "-logFile", str(log)],
            capture_output=True, text=True, timeout=900,
        )
    finally:
        try:
            text = log.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        try:
            os.unlink(log)
        except OSError:
            pass
    if proc.returncode == 198 or "No valid Unity Editor license" in text:
        return False, "no valid Unity Editor license (exit 198)"
    return True, f"licence probe exit {proc.returncode}"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Unity import check (blocked without a licence)")
    ap.add_argument("--glb", required=True)
    ap.add_argument("--clip", action="append", default=[])
    ap.add_argument("--manifest", help="recipe manifest.yml to read clip names from")
    ap.add_argument("--project", help="scratch Unity project to create/use")
    args = ap.parse_args(argv)

    editor = find_unity()
    if not editor:
        print("SKIPPED: no Unity editor found")
        return 3
    print(f"Unity: {editor}")

    ok, why = probe_licence(editor)
    print(f"Licence probe: {why}")
    if not ok:
        print(
            "BLOCKED: Unity batchmode is unlicensed here, so the game-ready\n"
            "import cannot be run on this machine. Activate a licence\n"
            "interactively (Unity Hub -> Unity ID sign-in) and re-run this.\n"
            "Until then Blender is the import oracle of record:\n"
            "  python verify/run_local_import.py --glb <file.glb>"
        )
        return 3

    clips = list(args.clip)
    if args.manifest and not clips:
        import yaml
        clips = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8")).get("clips", [])

    project = Path(args.project or "verify/unity-sandbox")
    (project / "Assets" / "AgentRig").mkdir(parents=True, exist_ok=True)
    (project / "Assets" / "Editor").mkdir(parents=True, exist_ok=True)
    (project / "Assets" / "AgentRig").joinpath(Path(args.glb).name).write_bytes(
        Path(args.glb).read_bytes()
    )
    shutil.copyfile(EDITOR_SCRIPT, project / "Assets" / "Editor" / "AgentRigImportCheck.cs")
    (project / "ProjectSettings").mkdir(exist_ok=True)
    (project / "ProjectSettings" / "ProjectVersion.txt").write_text(
        'm_EditorVersion: 6000.4.7f1\nm_EditorVersionWithRevision: 6000.4.7f1 (8cf496087c8f)\n'
    )
    (project / "AgentRig").mkdir(parents=True, exist_ok=True)
    (project / "AgentRig" / "request.json").write_text(json.dumps({
        "glb": f"Assets/AgentRig/{Path(args.glb).name}",
        "clip_names": clips,
    }))
    result_path = project / "AgentRig" / "result.json"

    for attempt in (1, 2):
        subprocess.run(
            [str(editor), "-batchmode", "-quit", "-projectPath", str(project),
             "-executeMethod", "AgentRigImportCheck.Run", "-logFile", "-"],
            timeout=1800,
        )
        if result_path.exists():
            break
        print(f"attempt {attempt}: no result.json yet (first launch may be compiling)")

    if not result_path.exists():
        print("FAIL: Unity produced no result.json after two launches")
        return 1
    report = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps(report, indent=2))
    for c in report.get("clips", []):
        mark = "ok  " if c["ok"] else "FAIL"
        print(f"  {mark} {c['name']}: {c.get('changed', 0)}/{c.get('samples', 0) * c.get('bones', 0)}"
              f" samples moved ({'; '.join(c.get('errors', []))})")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))