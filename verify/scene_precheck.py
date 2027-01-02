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
import math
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



def inspect_glb_trimesh(path: Path) -> dict[str, Any]:
    """Run fast (~50-200 ms) trimesh topology checks: manifoldness, winding, watertightness, slivers."""
    import time
    t0 = time.monotonic()
    try:
        import numpy as np
        import trimesh
    except ImportError as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}

    loaded = trimesh.load(str(path), process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = [
            (str(name), g) for name, g in loaded.geometry.items()
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) > 0:
        geoms = [("mesh", loaded)]
    else:
        geoms = []

    if not geoms:
        return {
            "available": True,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "mesh_count": 0,
            "total_faces": 0,
            "watertight_meshes": 0,
            "watertight_mesh_ratio": 0.0,
            "inverted_volume_meshes": 0,
            "inconsistent_winding_meshes": 0,
            "non_manifold_edges": 0,
            "open_boundary_edges": 0,
            "total_unique_edges": 0,
            "degenerate_faces": 0,
            "sliver_faces": 0,
            "sliver_ratio": 0.0,
            "euler_numbers": [],
        }

    wt_meshes = 0
    inv_vol_meshes = 0
    bad_wind_meshes = 0
    non_manif_edges = 0
    open_edges = 0
    total_unique_edges = 0
    degen_faces = 0
    sliver_faces = 0
    total_faces = 0
    connected_components = 0
    floating_islands = 0
    main_face_counts: list[int] = []
    euler_numbers: list[int] = []

    _MULTI_SHELL_KEYS = (
        "leaf", "foliage", "canopy", "spray", "petal", "blossom",
        "bough", "branch", "trunk", "root", "grass", "needle",
    )
    for gname, g in geoms:
        gm = g.copy()
        gm.merge_vertices(merge_tex=True, merge_norm=True)
        gm.remove_unreferenced_vertices()
        faces_n = int(len(gm.faces))
        if faces_n <= 0:
            continue
        total_faces += faces_n
        if gm.is_watertight:
            wt_meshes += 1
            try:
                if float(gm.volume) < -1e-9:
                    inv_vol_meshes += 1
            except Exception:
                pass
        if not gm.is_winding_consistent:
            bad_wind_meshes += 1
        try:
            euler_numbers.append(int(gm.euler_number))
        except Exception:
            pass
        try:
            gl = gname.lower()
            is_multi_shell = any(k in gl for k in _MULTI_SHELL_KEYS)
            if is_multi_shell:
                connected_components += 1
                main_face_counts.append(faces_n)
            else:
                faces_arr = gm.faces
                n_v = int(len(gm.vertices))
                par = list(range(n_v))
                def _uf_find(x: int) -> int:
                    while par[x] != x:
                        par[x] = par[par[x]]
                        x = par[x]
                    return x
                for a, b, c in faces_arr.tolist():
                    ra = _uf_find(a)
                    rb = _uf_find(b)
                    rc = _uf_find(c)
                    if rb != ra:
                        par[rb] = ra
                    if rc != ra:
                        par[rc] = ra
                root_counts: dict[int, int] = {}
                for a in faces_arr[:, 0].tolist():
                    r = _uf_find(a)
                    root_counts[r] = root_counts.get(r, 0) + 1
                fc_list = sorted(root_counts.values(), reverse=True)
                c_len = len(fc_list) if fc_list else 1
                connected_components += c_len
                if c_len > 1:
                    main_face_counts.append(fc_list[0])
                    floating_islands += sum(1 for fc in fc_list[1:] if fc < max(20, int(fc_list[0] * 0.25)))
                else:
                    main_face_counts.append(faces_n)
        except Exception:
            connected_components += 1
            main_face_counts.append(faces_n)

        edges = gm.edges_sorted
        if len(edges) > 0:
            _, counts = np.unique(edges, axis=0, return_counts=True)
            total_unique_edges += int(len(counts))
            non_manif_edges += int(np.sum(counts > 2))
            open_edges += int(np.sum(counts == 1))

        areas = gm.area_faces
        degen_mask = areas <= 1e-10
        degen_faces += int(np.sum(degen_mask))
        verts = gm.vertices[gm.faces]
        e0 = np.linalg.norm(verts[:, 1] - verts[:, 0], axis=1)
        e1 = np.linalg.norm(verts[:, 2] - verts[:, 1], axis=1)
        e2 = np.linalg.norm(verts[:, 0] - verts[:, 2], axis=1)
        denom = (e0 ** 2 + e1 ** 2 + e2 ** 2) + 1e-12
        tri_qual = (4.0 * np.sqrt(3.0) * areas) / denom
        sliver_faces += int(np.sum((~degen_mask) & (tri_qual < 0.02)))

    mesh_count = len(geoms)
    wt_ratio = round(wt_meshes / max(1, mesh_count), 4)
    sliver_ratio = round(sliver_faces / max(1, total_faces), 4)
    return {
        "available": True,
        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        "mesh_count": mesh_count,
        "total_faces": total_faces,
        "watertight_meshes": wt_meshes,
        "watertight_mesh_ratio": wt_ratio,
        "inverted_volume_meshes": inv_vol_meshes,
        "inconsistent_winding_meshes": bad_wind_meshes,
        "non_manifold_edges": non_manif_edges,
        "open_boundary_edges": open_edges,
        "total_unique_edges": total_unique_edges,
        "degenerate_faces": degen_faces,
        "sliver_faces": sliver_faces,
        "sliver_ratio": sliver_ratio,
        "connected_components": connected_components,
        "floating_island_count": floating_islands,
        "largest_component_face_ratio": round(sum(main_face_counts) / max(1, total_faces), 4) if main_face_counts else 1.0,
        "euler_numbers": euler_numbers[:16],
    }


def programmatic_precheck(
    glb_path: Path,
    *,
    tri_budget: int | None = None,
    min_height: float = 0.05,
    max_height: float | None = None,
    max_ground_gap: float = 0.35,
    require_uvs: bool = False,
    allow_open_shell: bool = False,
    strict_watertight: bool = False,
) -> dict[str, Any]:
    """Zero-LLM-cost geometric pre-check run before any vision judge call."""
    stats = inspect_glb_geometry(glb_path)
    errors: list[str] = []
    warnings: list[str] = []

    if stats["vertices"] <= 0 or stats["triangles"] <= 0:
        errors.append(f"degenerate geometry: {stats['vertices']} verts, {stats['triangles']} tris")
    extents = stats["extents"] or []
    if not extents or not all(math.isfinite(float(x)) for x in extents):
        errors.append("non-finite geometry bounds")
    max_dim = max(extents) if extents else 0.0
    if max_dim < min_height:
        errors.append(f"collapsed/micro asset scale: max extent {max_dim:.4f}m < {min_height}m")
    if max_height is not None and max_height > 0 and max_dim > max_height:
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
    tm = inspect_glb_trimesh(glb_path)
    if tm.get("available"):
        tf = max(1, int(tm.get("total_faces") or 0))
        mc = max(1, int(tm.get("mesh_count") or 0))
        ue = max(1, int(tm.get("total_unique_edges") or 0))
        inv_vol = int(tm.get("inverted_volume_meshes") or 0)
        bad_wind = int(tm.get("inconsistent_winding_meshes") or 0)
        nm_edges = int(tm.get("non_manifold_edges") or 0)
        degen_n = int(tm.get("degenerate_faces") or 0)
        sliver_r = float(tm.get("sliver_ratio") or 0.0)
        wt_r = float(tm.get("watertight_mesh_ratio") or 0.0)
        open_r = float(tm.get("open_boundary_edges") or 0) / float(ue)

        if int(tm.get("total_faces") or 0) == 0:
            errors.append("trimesh: zero valid mesh faces")
        if inv_vol > 0:
            errors.append(f"trimesh: {inv_vol} closed sub-mesh(es) have inverted negative volume (inside-out faces)")
        if (mc == 1 and bad_wind > 0) or bad_wind > max(1, int(mc * 0.25)):
            errors.append(f"trimesh: inconsistent face winding on {bad_wind}/{mc} sub-mesh(es)")
        if nm_edges > max(12, int(ue * 0.02)):
            errors.append(f"trimesh: {nm_edges} non-manifold edges ({round(100.0 * nm_edges / ue, 2)}% of edges)")
        elif nm_edges > 0:
            warnings.append(f"trimesh: {nm_edges} minor non-manifold edge(s)")
        float_cnt = int(tm.get("floating_island_count") or 0)
        main_ratio = float(tm.get("largest_component_face_ratio") if tm.get("largest_component_face_ratio") is not None else 1.0)
        if float_cnt >= 35 or (float_cnt >= 4 and main_ratio < 0.65):
            errors.append(
                f"trimesh: {float_cnt} disconnected floating island(s) ({round((1.0 - main_ratio) * 100.0, 1)}% detached geometry)"
            )
        elif float_cnt >= 2:
            warnings.append(
                f"trimesh: {float_cnt} detached floating island(s) ({round((1.0 - main_ratio) * 100.0, 1)}% detached geometry)"
            )
        if degen_n > max(10, int(tf * 0.25)):
            errors.append(f"trimesh: {degen_n}/{tf} degenerate zero-area triangles")
        if sliver_r > 0.20:
            errors.append(f"trimesh: extreme sliver ratio {round(sliver_r * 100.0, 1)}% (>20% thin slivers)")
        elif sliver_r > 0.08:
            warnings.append(f"trimesh: elevated sliver triangle ratio {round(sliver_r * 100.0, 1)}%")
        if not allow_open_shell:
            if strict_watertight and wt_r < 0.95:
                errors.append(f"trimesh: strict watertight check failed ({round(wt_r * 100.0, 1)}% closed sub-meshes)")
            elif wt_r == 0.0 and open_r > 0.45:
                errors.append(
                    f"trimesh: non-watertight open triangle soup (0% closed meshes, {round(open_r * 100.0, 1)}% open boundary edges)"
                )
            elif wt_r < 0.35:
                warnings.append(f"trimesh: low closed-mesh ratio ({round(wt_r * 100.0, 1)}% watertight)")

    return {
        "status": "FAIL" if errors else "PASS",
        "stats": stats,
        "trimesh_metrics": tm,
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
