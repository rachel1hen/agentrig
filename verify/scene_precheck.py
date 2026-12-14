#!/usr/bin/env python3
"""Programmatic Pre-Check, Before/After Scene Diff, & Official Khronos glTF-Validator.

Runs zero-LLM-cost geometric and standards-conformance verification BEFORE any VLM
call (BlendHarness + Khronos glTF-Validator pattern):
  1. `inspect_glb_geometry()` extracts exact triangles, vertices, AABB bounds,
     ground clearance, UV coverage, materials, skins, and animations from a GLB.
  2. `programmatic_precheck()` rejects degenerate, micro/giant, floating, or
     severely over-budget meshes immediately without wasting a VLM round-trip.
  3. `diff_scenes()` computes before/after geometry deltas for critic prompts.
  4. `run_khronos_validator()` runs the official Khronos `glTF-Validator` CLI
     (or local npm `gltf-validator`) and reports exact spec error/warning counts.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

def _parse_glb_json(path: Path) -> tuple[dict[str, Any], bytes]:
    """Pure-Python GLB header + JSON chunk parser (zero numpy dependency)."""
    import struct
    raw = Path(path).read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"not a valid GLB file: {path}")
    pos = 12
    gltf: dict[str, Any] = {}
    bin_chunk = b""
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, pos)
        pos += 8
        cdata = raw[pos:pos + clen]
        pos += clen
        if ctype == 0x4E4F534A:  # JSON
            gltf = json.loads(cdata.decode("utf-8"))
        elif ctype == 0x004E4942:  # BIN
            bin_chunk = cdata
    return gltf, bin_chunk


def inspect_glb_geometry(path: Path) -> dict[str, Any]:
    """Extract deterministic geometry, bounds, UV, material, and budget metrics from a GLB."""
    gltf, _bin = _parse_glb_json(path)
    accessors = gltf.get("accessors") or []
    meshes = gltf.get("meshes") or []
    materials = gltf.get("materials") or []
    skins = gltf.get("skins") or []
    animations = gltf.get("animations") or []

    total_verts = 0
    total_tris = 0
    total_prims = 0
    uv_prims = 0
    mn = [float("inf"), float("inf"), float("inf")]
    mx = [float("-inf"), float("-inf"), float("-inf")]

    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            total_prims += 1
            attrs = prim.get("attributes") or {}
            if "TEXCOORD_0" in attrs:
                uv_prims += 1
            pos_idx = attrs.get("POSITION")
            vcount = 0
            if isinstance(pos_idx, int) and 0 <= pos_idx < len(accessors):
                acc = accessors[pos_idx]
                vcount = int(acc.get("count") or 0)
                total_verts += vcount
                amin = acc.get("min")
                amax = acc.get("max")
                if isinstance(amin, list) and len(amin) == 3 and isinstance(amax, list) and len(amax) == 3:
                    for k in range(3):
                        mn[k] = min(mn[k], float(amin[k]))
                        mx[k] = max(mx[k], float(amax[k]))
            idx_acc = prim.get("indices")
            mode = int(prim.get("mode", 4))
            if mode == 4:  # TRIANGLES
                if isinstance(idx_acc, int) and 0 <= idx_acc < len(accessors):
                    total_tris += int(accessors[idx_acc].get("count") or 0) // 3
                else:
                    total_tris += vcount // 3

    has_bounds = all(v != float("inf") for v in mn) and all(v != float("-inf") for v in mx)
    extents = [round(mx[k] - mn[k], 4) for k in range(3)] if has_bounds else [0.0, 0.0, 0.0]
    # glTF is Y-up (height = extents[1], ground = mn[1]); record both Y-up height and max extent
    height_y = extents[1] if has_bounds else 0.0
    ground_y = round(mn[1], 4) if has_bounds else 0.0
    uv_cov = round(100.0 * uv_prims / max(1, total_prims), 1)
    joints_total = sum(len(s.get("joints") or []) for s in skins)

    return {
        "meshes": len(meshes),
        "primitives": total_prims,
        "vertices": total_verts,
        "triangles": total_tris,
        "materials": len(materials),
        "skins": len(skins),
        "joints": joints_total,
        "animations": len(animations),
        "uv_prims": uv_prims,
        "uv_coverage_pct": uv_cov,
        "bounds_min": [round(v, 4) for v in mn] if has_bounds else None,
        "bounds_max": [round(v, 4) for v in mx] if has_bounds else None,
        "extents": extents,
        "height_m": height_y,
        "ground_offset_m": ground_y,
        "file_bytes": path.stat().st_size,
    }


def programmatic_precheck(
    glb_path: Path,
    *,
    tri_budget: int | None = None,
    min_height: float = 0.05,
    max_height: float = 120.0,
    max_ground_gap: float = 0.35,
    require_uvs: bool = False,
) -> dict[str, Any]:
    """Zero-LLM-cost geometric pre-check run before any vision judge call."""
    stats = inspect_glb_geometry(glb_path)
    errors: list[str] = []
    warnings: list[str] = []

    if stats["vertices"] <= 0 or stats["triangles"] <= 0:
        errors.append(f"degenerate geometry: {stats['vertices']} verts, {stats['triangles']} tris")
    max_dim = max(stats["extents"]) if stats["extents"] else 0.0
    if max_dim < min_height:
        errors.append(f"collapsed/micro asset scale: max extent {max_dim:.4f}m < {min_height}m")
    if max_dim > max_height:
        errors.append(f"oversized asset scale: max extent {max_dim:.2f}m > {max_height}m")
    if stats["ground_offset_m"] > max_ground_gap:
        warnings.append(f"floating above ground plane by {stats['ground_offset_m']:.3f}m")
    if require_uvs and stats["uv_coverage_pct"] < 50.0:
        errors.append(f"insufficient UV coverage ({stats['uv_coverage_pct']}% < 50%)")
    if tri_budget and tri_budget > 0:
        if stats["triangles"] > int(tri_budget * 2.5):
            errors.append(f"triangle count {stats['triangles']} exceeds 2.5x budget ({tri_budget})")
        elif stats["triangles"] > tri_budget:
            warnings.append(f"triangle count {stats['triangles']} exceeds soft budget ({tri_budget})")

    budget_ratio = (
        round(stats["triangles"] / float(tri_budget), 3)
        if (tri_budget and tri_budget > 0)
        else None
    )
    return {
        "status": "FAIL" if errors else "PASS",
        "stats": stats,
        "tri_budget": tri_budget,
        "budget_ratio": budget_ratio,
        "errors": errors,
        "warnings": warnings,
    }


def diff_scenes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute exact before/after geometric diff (BlendHarness scene-diff pattern)."""
    def _delta(key: str) -> Any:
        b = before.get(key)
        a = after.get(key)
        if isinstance(b, (int, float)) and isinstance(a, (int, float)):
            return round(a - b, 4) if isinstance(b, float) or isinstance(a, float) else (a - b)
        return None

    changed_keys = [
        k for k in ("meshes", "vertices", "triangles", "materials", "uv_coverage_pct", "height_m", "ground_offset_m")
        if _delta(k) not in (None, 0, 0.0)
    ]
    return {
        "changed": bool(changed_keys),
        "changed_fields": changed_keys,
        "deltas": {
            "meshes": _delta("meshes"),
            "vertices": _delta("vertices"),
            "triangles": _delta("triangles"),
            "materials": _delta("materials"),
            "uv_coverage_pct": _delta("uv_coverage_pct"),
            "height_m": _delta("height_m"),
            "ground_offset_m": _delta("ground_offset_m"),
        },
    }


def find_khronos_validator() -> list[str] | None:
    """Locate official Khronos glTF-Validator CLI or local npm `gltf-validator`."""
    for exe in ("gltf_validator", "gltf-validator"):
        found = shutil.which(exe)
        if found:
            return [found]
    for local_bin in (
        ROOT / "verify" / "web" / "node_modules" / ".bin" / "gltf-validator",
        ROOT / "node_modules" / ".bin" / "gltf-validator",
    ):
        if local_bin.exists():
            return [str(local_bin)]
    # Check node + gltf-validator package in verify/web/node_modules or root node_modules
    node = shutil.which("node")
    for pkg in (
        ROOT / "verify" / "web" / "node_modules" / "gltf-validator",
        ROOT / "node_modules" / "gltf-validator",
    ):
        if node and pkg.is_dir():
            return [
                node, "-e",
                f"const fs=require('fs'), v=require({json.dumps(str(pkg))});"
                "v.validateBytes(new Uint8Array(fs.readFileSync(process.argv[1])))"
                ".then(r=>{console.log(JSON.stringify(r)); process.exit(r.issues.numErrors>0?1:0);})"
                ".catch(e=>{console.error(e); process.exit(2);});",
            ]
    if False:
        return [
            node, "-e",
            f"const fs=require('fs'), v=require({json.dumps(str(pkg))});"
            "v.validateBytes(new Uint8Array(fs.readFileSync(process.argv[1])))"
            ".then(r=>{console.log(JSON.stringify(r)); process.exit(r.issues.numErrors>0?1:0);})"
            ".catch(e=>{console.error(e); process.exit(2);});",
        ]
    return None


def run_khronos_validator(glb_path: Path, *, timeout: int = 30) -> dict[str, Any]:
    """Run official Khronos glTF-Validator on `glb_path` (returns SKIPPED if unavailable)."""
    cmd_prefix = find_khronos_validator()
    if not cmd_prefix:
        return {"status": "SKIPPED", "reason": "khronos gltf-validator not installed"}

    if len(cmd_prefix) == 1:
        # Native Khronos binary: `-o` outputs JSON to stdout when given `-r` or write to report
        cmd = [cmd_prefix[0], "-o", str(glb_path)]
    else:
        cmd = cmd_prefix + [str(glb_path)]

    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, check=False)
    parsed: dict[str, Any] = {}
    try:
        parsed = json.loads(proc.stdout)
    except Exception:  # noqa: BLE001
        pass

    issues = parsed.get("issues") if isinstance(parsed.get("issues"), dict) else {}
    num_errors = int(issues.get("numErrors") or 0)
    num_warnings = int(issues.get("numWarnings") or 0)
    msgs = issues.get("messages") or []
    err_lines = [
        f"{m.get('code', 'GLTF_ERR')}@{m.get('pointer', '')}: {m.get('message', '')}"
        for m in msgs
        if isinstance(m, dict) and int(m.get("severity", 0)) == 0
    ][:12]

    if num_errors > 0 or (proc.returncode != 0 and not parsed):
        return {
            "status": "FAIL",
            "num_errors": num_errors,
            "num_warnings": num_warnings,
            "errors": err_lines or [(proc.stderr or proc.stdout).strip()[:240]],
        }
    return {
        "status": "PASS",
        "num_errors": num_errors,
        "num_warnings": num_warnings,
        "errors": [],
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Programmatic GLB pre-check & Khronos glTF-Validator.")
    ap.add_argument("glb", help="Path to GLB file")
    ap.add_argument("--tri-budget", type=int, default=0)
    ap.add_argument("--require-uvs", action="store_true")
    ap.add_argument("--khronos", action="store_true")
    args = ap.parse_args(argv)
    p = Path(args.glb)
    res = programmatic_precheck(
        p,
        tri_budget=args.tri_budget or None,
        require_uvs=args.require_uvs,
    )
    if args.khronos:
        res["khronos"] = run_khronos_validator(p)
    print(json.dumps(res, indent=2))
    failed = res["status"] == "FAIL" or (args.khronos and res.get("khronos", {}).get("status") == "FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
