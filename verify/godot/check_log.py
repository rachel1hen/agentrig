#!/usr/bin/env python3
"""Validate Godot 4 --headless --import / --script logs.

Godot prints engine errors as two-line records:
  ERROR: <message>
     at: <function> (<source_file>:<line>)

Under `--headless` (dummy rendering driver, no UI loop), Godot 4.4 emits two
known benign engine diagnostics even when every scene imports cleanly:
  1. `editor/progress_dialog.cpp` ("Do not use progress dialog" /
     `Condition "!tasks.has(p_task)" is true`)
  2. `servers/rendering/dummy/storage/texture_storage.h`
     (`Parameter "t" is null.` in `texture_2d_get`)
  3. `scene/resources/surface_tool.cpp`
     (`UVs are required to generate tangents.` in `generate_tangents` on
     untextured BoneDry `.glb` exports that carry `NORMAL` without `TEXCOORD_0`)

Filtering single lines with `grep -v` strips the `at:` context line and leaves
the bare `ERROR:` line orphaned. Instead, this script pairs each error line with
its immediately following `at:` line and suppresses only exact (message, site)
matches, failing on any unexpected error or asset load failure.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

FATAL_LINE_RE = re.compile(
    r"Failed loading|Failed to load|Parse Error|Cannot open|Failed to import|error opening|SCRIPT ERROR:",
    re.IGNORECASE,
)
ERROR_LINE_RE = re.compile(r"^(?:ERROR|USER ERROR|SCRIPT ERROR):")
AT_LINE_RE = re.compile(r"^\s*at:\s*(.+)$")


def _is_benign_godot_headless_pair(err_line: str, at_line: str) -> bool:
    if "editor/progress_dialog.cpp:" in at_line and (
        "Do not use progress dialog" in err_line
        or '!tasks.has(p_task)' in err_line
    ):
        return True
    if "servers/rendering/dummy/storage/texture_storage.h:" in at_line and (
        'Parameter "t" is null.' in err_line
        and "texture_2d_get" in at_line
    ):
        return True
    if "scene/resources/surface_tool.cpp:" in at_line and (
        "UVs are required to generate tangents." in err_line
        and "generate_tangents" in at_line
    ):
        return True
    return False


def find_real_errors(log_text: str) -> list[str]:
    """Return formatted non-benign error entries found in a Godot log."""
    lines = log_text.splitlines()
    problems: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if ERROR_LINE_RE.match(stripped):
            next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
            if AT_LINE_RE.match(next_line):
                if not _is_benign_godot_headless_pair(stripped, next_line):
                    problems.append(f"L{i + 1}: {stripped} [{next_line}]")
                i += 2
                continue
            problems.append(f"L{i + 1}: {stripped}")
        elif FATAL_LINE_RE.search(stripped):
            problems.append(f"L{i + 1}: {stripped}")
        i += 1
    return problems


def _self_test() -> int:
    benign = "\n".join([
        "Godot Engine v4.4.stable.official.4c311cbee - https://godotengine.org",
        "",
        "ERROR: Do not use progress dialog (task) while flushing the message queue or using call_deferred()!",
        "   at: add_task (editor/progress_dialog.cpp:183)",
        'ERROR: Condition "!tasks.has(p_task)" is true. Returning: canceled',
        "   at: task_step (editor/progress_dialog.cpp:217)",
        'ERROR: Condition "!tasks.has(p_task)" is true.',
        "   at: end_task (editor/progress_dialog.cpp:240)",
        'ERROR: Parameter "t" is null.',
        "   at: texture_2d_get (servers/rendering/dummy/storage/texture_storage.h:107)",
        "ERROR: UVs are required to generate tangents.",
        "   at: generate_tangents (scene/resources/surface_tool.cpp:1158)",
    ])
    assert find_real_errors(benign) == [], f"unexpected benign hit: {find_real_errors(benign)}"

    real_cases = [
        'ERROR: Parameter "t" is null.\n   at: set_mesh (scene/3d/mesh_instance_3d.cpp:99)',
        "ERROR: Cannot open file 'res://biped.godot.glb'.\n   at: _load (core/io/resource_loader.cpp:10)",
        "ERROR: Orphaned error with no location",
        "Failed to load resource: res://biped.godot.tscn",
        "SCRIPT ERROR: Parse Error: Unexpected token",
    ]
    for case in real_cases:
        hits = find_real_errors(case)
        assert len(hits) == 1, f"expected 1 hit for {case!r}, got {hits}"
    print("check_log self-test: PASS (6/6 cases)")
    return 0


def main(argv: list[str]) -> int:
    if argv == ["--self-test"]:
        return _self_test()
    if len(argv) != 1:
        print("usage: check_log.py <logfile> | --self-test", file=sys.stderr)
        return 2
    text = Path(argv[0]).read_text(encoding="utf-8", errors="replace")
    probs = find_real_errors(text)
    if probs:
        for p in probs:
            print(p)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
