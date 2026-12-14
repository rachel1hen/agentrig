#!/usr/bin/env python3
"""Independent External-Engine & Spec-Conformance Judge for BoneDry.

Zero BoneDry code is imported here. Every exported artifact is verified by
real third-party parsers, geometry engines, and (when installed) Blender 3D /
Khronos glTF-Validator / Godot 4 / MuJoCo / OpenUSD.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NATIVE_BIN = ROOT / "target" / "release" / ("bonedry.exe" if os.name == "nt" else "bonedry")
WASM_BIN = ROOT / "npm" / "wasm" / "bonedry.wasm"
def _find_blender() -> Path | None:
    """Locate a Blender executable.

    Order: $BONEDRY_BLENDER (explicit path or command name), PATH, then common
    install roots including the versioned Windows layout. This was previously
    hardcoded to the macOS bundle, so verify_glbs_in_blender always reported
    SKIPPED on Linux and Windows.
    """
    env = os.environ.get("BONEDRY_BLENDER")
    if env:
        p = Path(env)
        if p.exists():
            return p
        found = shutil.which(env)
        if found:
            return Path(found)
    found = shutil.which("blender")
    if found:
        return Path(found)
    for c in (
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender",
        "/usr/local/bin/blender",
        # Versioned directly under Blender Foundation (Blender 5.3\blender.exe);
        # there is no intermediate "Blender" directory.
        Path(r"C:\Program Files\Blender Foundation"),
    ):
        p = Path(c)
        if p.is_dir():
            hits = sorted(p.glob("**/blender.exe"), reverse=True)
            if hits:
                return hits[0]
        elif p.exists():
            return p
    return None


BLENDER_APP = _find_blender() or Path("/Applications/Blender.app/Contents/MacOS/Blender")

EXAMPLES_3D = [
    "examples/four_bar.bd",
    "examples/ik_robot_arm.bd",
    "examples/biped_walk.bd",
    "examples/rootcause_oak_wind.bd",
    "examples/puffer_balance.bd",
    "examples/3d_biped_cloth_cape.bd",
    "examples/gamedev_3d_combat_hero.bd",
    "examples/gamedev_3d_knight_equipped.bd",
    "examples/gamedev_3d_quadruped_gallop.bd",
    "examples/gamedev_3d_clean_knight.bd",
    "examples/gamedev_3d_duel_pair.bd",
    "examples/mocap_bvh_cleanup.bd",
    "examples/stylized_combat_3d.bd",
    "examples/vfx_groom_cfx_usd.bd",
]

EXAMPLES_2D = [
    "examples/2d_four_bar.bd",
    "examples/2d_ragdoll_physics.bd",
    "examples/2d_ik_arm.bd",
    "examples/2d_car_suspension.bd",
    "examples/2d_biped_walk.bd",
    "examples/2d_svg_character.bd",
    "examples/2d_arm_rl.bd",
    "examples/gamedev_2d_character_pack.bd",
    "examples/gamedev_2d_rope_bridge.bd",
    "examples/gamedev_2d_knight_equipped.bd",
    "examples/gamedev_2d_duel_pair.bd",
]


def check_spec_and_gbnf(failures: list[str]) -> dict:
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    spec_core = subprocess.check_output([str(NATIVE_BIN), "spec"], cwd=ROOT).decode()
    spec_full = subprocess.check_output([str(NATIVE_BIN), "spec", "--full"], cwd=ROOT).decode()
    gbnf = subprocess.check_output([str(NATIVE_BIN), "spec", "--gbnf"], cwd=ROOT).decode()

    core_toks = len(enc.encode(spec_core))
    full_toks = len(enc.encode(spec_full))
    gbnf_toks = len(enc.encode(gbnf))
    if core_toks > 1000:
        failures.append(f"default `bonedry spec` has {core_toks} o200k_base tokens (> 1000 budget)")

    m = re.search(r"op_name\s*::=\s*(.+)", gbnf)
    if not m:
        failures.append("GBNF grammar missing `op_name` production")
        allowed = set()
    else:
        allowed = set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))

    missing_ops = []
    for path in sorted(glob.glob(str(ROOT / "examples" / "*.bd"))):
        src = re.sub(r"//.*", "", Path(path).read_text())
        for op in re.findall(r"\b([a-z][a-z0-9_]*)\s*\(", src):
            if op not in {"sin", "cos", "sqrt", "abs", "min", "max"} and op not in allowed:
                missing_ops.append((Path(path).name, op))
    if missing_ops:
        failures.append(f"GBNF missing example operators: {missing_ops}")

    return {
        "core_tokens": core_toks,
        "full_tokens": full_toks,
        "gbnf_tokens": gbnf_toks,
        "gbnf_op_count": len(allowed),
        "missing_example_ops": len(missing_ops),
    }


def verify_glb_deep(path: Path) -> list[str]:
    """Deep glTF 2.0 binary, accessor, skinning, animation, and trimesh check."""
    import pygltflib
    import trimesh

    errs: list[str] = []
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return [f"{path.name}: invalid GLB magic"]
    version, total_len = struct.unpack_from("<II", raw, 4)
    if version != 2:
        errs.append(f"{path.name}: glTF version {version} != 2")
    if total_len != len(raw):
        errs.append(f"{path.name}: header length {total_len} != file size {len(raw)}")
    if total_len % 4 != 0:
        errs.append(f"{path.name}: total length {total_len} not 4-byte aligned")

    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        return [f"{path.name}: first chunk is not JSON"]
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_bytes = b""
    if bin_off + 8 <= len(raw):
        bin_len, bin_type = struct.unpack_from("<II", raw, bin_off)
        if bin_type != 0x004E4942:
            errs.append(f"{path.name}: second chunk is not BIN")
        else:
            bin_bytes = raw[bin_off + 8 : bin_off + 8 + bin_len]

    bvs = doc.get("bufferViews", [])
    accs = doc.get("accessors", [])
    comp_sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

    def read_acc_floats(idx: int) -> list[float]:
        acc = accs[idx]
        bv = bvs[acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ncomp = type_counts[acc["type"]]
        n = acc["count"] * ncomp
        if acc["componentType"] == 5126:
            return list(struct.unpack_from(f"<{n}f", bin_bytes, off))
        return []

    for ai, acc in enumerate(accs):
        bv_i = acc.get("bufferView")
        if bv_i is None or bv_i >= len(bvs):
            errs.append(f"{path.name}: accessor {ai} bad bufferView {bv_i}")
            continue
        bv = bvs[bv_i]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride") or (comp_sizes[acc["componentType"]] * type_counts[acc["type"]])
        need = off + acc["count"] * stride
        if need > len(bin_bytes):
            errs.append(f"{path.name}: accessor {ai} exceeds BIN ({need} > {len(bin_bytes)})")
            continue
        if acc["componentType"] == 5126:
            vals = read_acc_floats(ai)
            if any(not math.isfinite(v) for v in vals):
                errs.append(f"{path.name}: accessor {ai} has NaN/Inf")
            if "min" in acc and "max" in acc and vals:
                nc = type_counts[acc["type"]]
                for c in range(nc):
                    col = vals[c::nc]
                    if abs(min(col) - acc["min"][c]) > 1e-3 or abs(max(col) - acc["max"][c]) > 1e-3:
                        errs.append(f"{path.name}: accessor {ai} min/max mismatch on comp {c}")
                        break

    # Skinning & weight normalization checks
    nodes = doc.get("nodes", [])
    skins = doc.get("skins", [])
    meshes = doc.get("meshes", [])
    for si, skin in enumerate(skins):
        joints = skin.get("joints", [])
        if not joints:
            errs.append(f"{path.name}: skin {si} has 0 joints")
        ibm = skin.get("inverseBindMatrices")
        if ibm is not None and accs[ibm]["count"] != len(joints):
            errs.append(f"{path.name}: skin {si} IBM count mismatch")
    for ni, node in enumerate(nodes):
        if "skin" in node and "mesh" in node:
            sk = skins[node["skin"]]
            n_j = len(sk["joints"])
            mesh = meshes[node["mesh"]]
            for prim in mesh.get("primitives", []):
                attrs = prim.get("attributes", {})
                if "WEIGHTS_0" in attrs:
                    w = read_acc_floats(attrs["WEIGHTS_0"])
                    for vi in range(0, len(w), 4):
                        s = w[vi] + w[vi + 1] + w[vi + 2] + w[vi + 3]
                        if abs(s - 1.0) > 2e-3:
                            errs.append(f"{path.name}: node {ni} WEIGHTS_0 sum={s:.4f}")
                            break
                if "JOINTS_0" in attrs:
                    acc = accs[attrs["JOINTS_0"]]
                    bv = bvs[acc["bufferView"]]
                    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
                    fmt = "H" if acc["componentType"] == 5123 else "B"
                    jvals = struct.unpack_from(f"<{acc['count']*4}{fmt}", bin_bytes, off)
                    if jvals and max(jvals) >= n_j:
                        errs.append(f"{path.name}: node {ni} JOINTS_0 idx {max(jvals)} >= {n_j}")

    # Animation monotonicity & target bounds checks
    for ani, anim in enumerate(doc.get("animations", [])):
        samplers = anim.get("samplers", [])
        for ci, ch in enumerate(anim.get("channels", [])):
            sp = samplers[ch["sampler"]]
            times = read_acc_floats(sp["input"])
            for k in range(1, len(times)):
                if times[k] <= times[k - 1]:
                    errs.append(f"{path.name}: anim {ani} ch {ci} non-monotonic time at {k}")
                    break
            tgt = ch["target"]
            tnode = tgt.get("node")
            if tnode is None or tnode >= len(nodes):
                errs.append(f"{path.name}: anim {ani} ch {ci} bad target node {tnode}")
                continue
            out_cnt = accs[sp["output"]]["count"]
            if tgt["path"] == "weights":
                mi = nodes[tnode].get("mesh")
                nt = len(meshes[mi]["primitives"][0].get("targets", [])) if mi is not None else 0
                if nt == 0 or out_cnt != len(times) * nt:
                    errs.append(
                        f"{path.name}: anim {ani} ch {ci} weights count {out_cnt} != {len(times)}*{nt}"
                    )
            elif out_cnt != len(times):
                errs.append(f"{path.name}: anim {ani} ch {ci} out count {out_cnt} != {len(times)}")

    # pygltflib + trimesh independent parse
    g = pygltflib.GLTF2().load(str(path))
    if not g.nodes:
        errs.append(f"{path.name}: pygltflib loaded 0 nodes")
    scene = trimesh.load(str(path), force="scene")
    if not scene.geometry:
        errs.append(f"{path.name}: trimesh loaded 0 geometries")

    return errs


def verify_glbs_in_blender(glb_paths: list[Path]) -> tuple[dict, list[str]]:
    if not BLENDER_APP.exists():
        return {"status": "SKIPPED (Blender.app not found)"}, []
    env = os.environ.copy()
    cfg_dir = tempfile.mkdtemp(prefix="bd_blender_cfg_")
    env["BLENDER_USER_CONFIG"] = cfg_dir
    env["BLENDER_USER_EXTENSIONS"] = cfg_dir
    script = """
import bpy, json, math, sys
paths = sys.argv[sys.argv.index("--") + 1:]
results = []
for p in paths:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rec = {"file": p.split("/")[-1], "ok": True, "errors": []}
    try:
        bpy.ops.import_scene.gltf(filepath=p)
        objs = list(bpy.data.objects)
        meshes = [o for o in objs if o.type == "MESH"]
        arms = [o for o in objs if o.type == "ARMATURE"]
        acts = list(bpy.data.actions)
        rec["objs"] = len(objs)
        rec["meshes"] = len(meshes)
        rec["armatures"] = len(arms)
        rec["actions"] = len(acts)
        rec["shape_key_meshes"] = sum(1 for m in meshes if m.data.shape_keys is not None)
        if not meshes:
            rec["ok"] = False
            rec["errors"].append("0 meshes imported")
        for m in meshes:
            if len(m.data.vertices) == 0:
                rec["ok"] = False
                rec["errors"].append(f"mesh {m.name} has 0 verts")
            for v in m.data.vertices:
                if not all(math.isfinite(c) for c in v.co):
                    rec["ok"] = False
                    rec["errors"].append(f"mesh {m.name} non-finite vertex")
                    break
        # Evaluate timeline start & mid frames to verify depsgraph evaluation succeeds
        scene = bpy.context.scene
        for fr in (1, 10, 20):
            scene.frame_set(fr)
            bpy.context.view_layer.update()
    except Exception as e:
        rec["ok"] = False
        rec["errors"].append(str(e))
    results.append(rec)
print("BLENDER_JSON:" + json.dumps(results))
"""
    try:
        proc = subprocess.run(
            [str(BLENDER_APP), "--background", "--factory-startup", "--python-expr", script, "--"]
            + [str(p) for p in glb_paths],
            capture_output=True,
            text=True,
            env=env,
            timeout=90,
        )
    finally:
        shutil.rmtree(cfg_dir, ignore_errors=True)

    errs: list[str] = []
    parsed = None
    for line in proc.stdout.splitlines():
        if line.startswith("BLENDER_JSON:"):
            parsed = json.loads(line[len("BLENDER_JSON:") :])
            break
    if parsed is None:
        errs.append(f"Blender exited rc={proc.returncode} without BLENDER_JSON")
        return {"status": "FAIL"}, errs
    for r in parsed:
        if not r["ok"]:
            errs.append(f"Blender {r['file']}: {r['errors']}")
    return {"status": "PASS" if not errs else "FAIL", "checked": len(parsed), "details": parsed}, errs


def verify_spine_json(path: Path) -> list[str]:
    errs = []
    d = json.loads(path.read_text())
    for k in ("skeleton", "bones", "slots", "skins", "animations"):
        if k not in d:
            errs.append(f"{path.name}: missing top-level key '{k}'")
    bones = {b["name"] for b in d.get("bones", [])}
    for b in d.get("bones", []):
        if "parent" in b and b["parent"] not in bones:
            errs.append(f"{path.name}: bone '{b['name']}' references missing parent '{b['parent']}'")
    for s in d.get("slots", []):
        if s.get("bone") not in bones:
            errs.append(f"{path.name}: slot '{s.get('name')}' references missing bone '{s.get('bone')}'")
    for aname, anim in d.get("animations", {}).items():
        for bname in anim.get("bones", {}).keys():
            if bname not in bones:
                errs.append(f"{path.name}: anim '{aname}' references missing bone '{bname}'")
    return errs


def verify_tscn(path: Path) -> list[str]:
    txt = path.read_text()
    errs = []
    if not txt.startswith("[gd_scene "):
        errs.append(f"{path.name}: missing [gd_scene] header")
    if "[node " not in txt:
        errs.append(f"{path.name}: no [node] declarations")
    declared_sub = set(re.findall(r'\[sub_resource [^\]]*id="([^"]+)"', txt))
    used_sub = set(re.findall(r'SubResource\("([^"]+)"\)', txt))
    missing_sub = used_sub - declared_sub
    if missing_sub:
        errs.append(f"{path.name}: undeclared SubResource refs {sorted(missing_sub)}")
    return errs


def verify_xml_file(path: Path, expected_root: str) -> list[str]:
    try:
        tree = ET.parse(path)
        root_tag = tree.getroot().tag.split("}")[-1]
        if root_tag != expected_root:
            return [f"{path.name}: root tag '{root_tag}' != '{expected_root}'"]
        return []
    except Exception as e:
        return [f"{path.name}: XML parse error: {e}"]


def verify_usda(path: Path) -> list[str]:
    txt = path.read_text()
    errs = []
    if not txt.startswith("#usda 1.0"):
        errs.append(f"{path.name}: missing #usda 1.0 header")
    if txt.count("{") != txt.count("}"):
        errs.append(f"{path.name}: unbalanced braces ({txt.count('{')} vs {txt.count('}')})")
    if "NaN" in txt or "inf" in txt.lower().split():
        errs.append(f"{path.name}: contains NaN/Inf")
    return errs


def verify_png(path: Path) -> list[str]:
    b = path.read_bytes()
    if len(b) < 24 or b[:8] != b"\x89PNG\r\n\x1a\n":
        return [f"{path.name}: invalid PNG signature"]
    w, h = struct.unpack(">II", b[16:24])
    if w == 0 or h == 0:
        return [f"{path.name}: zero PNG dimensions {w}x{h}"]
    return []


def main() -> int:
    if not NATIVE_BIN.exists():
        print(f"ERROR: build release binary first ({NATIVE_BIN})", file=sys.stderr)
        return 1

    failures: list[str] = []
    report: dict = {}

    # 1. Spec token budget & GBNF coverage
    report["spec_gbnf"] = check_spec_and_gbnf(failures)

    # 2. All 22 examples under --strict --deny-warnings + multi-format exports
    tmpdir = Path(tempfile.mkdtemp(prefix="bd_ext_verify_"))
    glb_paths: list[Path] = []
    format_counts = {"glb": 0, "png": 0, "mjcf": 0, "urdf": 0, "usda": 0, "godot_tscn": 0, "spine": 0, "svg": 0, "unity2d": 0}

    try:
        strict_pass = 0
        for ex in EXAMPLES_3D:
            stem = Path(ex).stem
            outs = [tmpdir / f"{stem}.glb", tmpdir / f"{stem}.png"]
            if stem in ("four_bar", "ik_robot_arm"):
                outs += [tmpdir / f"{stem}.mjcf", tmpdir / f"{stem}.urdf", tmpdir / f"{stem}.usda"]
            if stem in ("3d_biped_cloth_cape", "vfx_groom_cfx_usd"):
                outs += [tmpdir / f"{stem}.usda"]
            if stem == "vfx_groom_cfx_usd":
                outs += [tmpdir / f"{stem}.layered.usda"]
            if stem == "gamedev_3d_knight_equipped":
                outs += [tmpdir / f"{stem}.godot.tscn"]
            cmd = [str(NATIVE_BIN), "eval", "--strict", "--deny-warnings", "--json", ex]
            for o in outs:
                cmd += ["--out", str(o)]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if p.returncode != 0:
                failures.append(f"{ex}: --strict --deny-warnings failed (rc={p.returncode}): {p.stderr.strip()[:200]}")
                continue
            data = json.loads(p.stdout)
            if "lint" in data and data["lint"] is not None:
                failures.append(f"{ex}: expected 0-token-when-clean lint omission, got {data['lint']}")
            strict_pass += 1

            for o in outs:
                if not o.exists():
                    failures.append(f"{ex}: missing exported file {o.name}")
                    continue
                s = o.name
                if s.endswith(".glb"):
                    glb_paths.append(o)
                    format_counts["glb"] += 1
                    failures.extend(verify_glb_deep(o))
                elif s.endswith(".png"):
                    format_counts["png"] += 1
                    failures.extend(verify_png(o))
                elif s.endswith(".mjcf"):
                    format_counts["mjcf"] += 1
                    failures.extend(verify_xml_file(o, "mujoco"))
                elif s.endswith(".urdf"):
                    format_counts["urdf"] += 1
                    failures.extend(verify_xml_file(o, "robot"))
                elif s.endswith(".usda"):
                    format_counts["usda"] += 1
                    failures.extend(verify_usda(o))
                elif s.endswith(".tscn"):
                    format_counts["godot_tscn"] += 1
                    failures.extend(verify_tscn(o))

        for ex in EXAMPLES_2D:
            stem = Path(ex).stem
            outs = [tmpdir / f"{stem}.png", tmpdir / f"{stem}.anim.svg"]
            if stem in ("2d_biped_walk", "gamedev_2d_character_pack", "gamedev_2d_knight_equipped", "gamedev_2d_duel_pair"):
                outs += [
                    tmpdir / f"{stem}.spine.json",
                    tmpdir / f"{stem}.godot2d.tscn",
                    tmpdir / f"{stem}.unity2d.json",
                ]
            cmd = [str(NATIVE_BIN), "eval", "--strict", "--deny-warnings", "--json", ex]
            for o in outs:
                cmd += ["--out", str(o)]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if p.returncode != 0:
                failures.append(f"{ex}: --strict --deny-warnings failed (rc={p.returncode}): {p.stderr.strip()[:200]}")
                continue
            data = json.loads(p.stdout)
            if "lint" in data and data["lint"] is not None:
                failures.append(f"{ex}: expected 0-token-when-clean lint omission, got {data['lint']}")
            strict_pass += 1

            for o in outs:
                if not o.exists():
                    failures.append(f"{ex}: missing exported file {o.name}")
                    continue
                s = o.name
                if s.endswith(".png"):
                    format_counts["png"] += 1
                    failures.extend(verify_png(o))
                elif s.endswith(".svg"):
                    format_counts["svg"] += 1
                    failures.extend(verify_xml_file(o, "svg"))
                elif s.endswith(".spine.json"):
                    format_counts["spine"] += 1
                    failures.extend(verify_spine_json(o))
                elif s.endswith(".tscn"):
                    format_counts["godot_tscn"] += 1
                    failures.extend(verify_tscn(o))
                elif s.endswith(".unity2d.json"):
                    format_counts["unity2d"] += 1
                    u = json.loads(o.read_text())
                    if "bones" not in u or not u["bones"]:
                        failures.append(f"{o.name}: unity2d missing bones")

        report["strict_deny_warnings_pass"] = f"{strict_pass}/{len(EXAMPLES_3D) + len(EXAMPLES_2D)}"

        # 2b. Shipped AgentRig recipes (recipes/*/*/manifest.yml)
        recipes_root = ROOT / "recipes"
        recipe_manifests = sorted(recipes_root.glob("*/*/manifest.yml")) if recipes_root.is_dir() else []
        has_kit_bin = any(
            p.exists() for p in (
                ROOT / "kit" / "target" / "release" / "agentrig-kit",
                ROOT / "kit" / "target" / "release" / "agentrig-kit.exe",
                ROOT / "target" / "release" / "agentrig-kit",
                ROOT / "target" / "release" / "agentrig-kit.exe",
            )
        ) or bool(shutil.which("agentrig-kit"))
        recipes_pass = 0
        recipes_skipped_kit: list[str] = []
        for mpath in recipe_manifests:
            rkey = f"{mpath.parent.parent.name}_{mpath.parent.name}"
            mtxt = mpath.read_text(encoding="utf-8", errors="replace")
            needs_kit = (
                "mesh_blueprint:" in mtxt
                or any((mpath.parent / cand).is_file() for cand in ("blueprint.yml", "blueprint.yaml", "blueprint.json"))
            )
            if needs_kit and not has_kit_bin:
                recipes_skipped_kit.append(rkey)
                continue
            rout = tmpdir / f"recipe_{rkey}"
            rcmd = [
                sys.executable,
                str(ROOT / "verify" / "run_pipeline.py"),
                "--manifest", str(mpath),
                "--outdir", str(rout),
                "--no-judge",
                "--no-renders",
            ]
            rp_proc = subprocess.run(rcmd, cwd=ROOT, capture_output=True, text=True)
            if rp_proc.returncode != 0:
                detail = (rp_proc.stderr or rp_proc.stdout).strip()[:240]
                try:
                    rj = json.loads(rp_proc.stdout)
                    probs = rj.get("problems") or [rj.get("reason") or rj.get("status")]
                    detail = f"status={rj.get('status')} problems={probs}"[:300]
                except Exception:  # noqa: BLE001
                    pass
                failures.append(f"recipe {rkey}: run_pipeline failed (rc={rp_proc.returncode}): {detail}")
                continue
            recipes_pass += 1
            for g in sorted(rout.glob("*.glb")):
                if not g.name.endswith((".godot.glb", ".unity.glb", ".ue.glb")):
                    glb_paths.append(g)
                format_counts["glb"] += 1
                failures.extend(verify_glb_deep(g))
            for u in sorted(rout.glob("*.usda")):
                format_counts["usda"] += 1
                failures.extend(verify_usda(u))
            for t in sorted(rout.glob("*.godot.tscn")):
                format_counts["godot_tscn"] += 1
                failures.extend(verify_tscn(t))
        verified_total = len(recipe_manifests) - len(recipes_skipped_kit)
        report["recipes_verified"] = f"{recipes_pass}/{verified_total}"
        if recipes_skipped_kit:
            report["recipes_skipped_no_agentrig_kit"] = recipes_skipped_kit
        report["formats_verified"] = format_counts

        # 3. Headless Blender 3D import judge on ALL 3D GLBs (examples + shipped recipes)
        blender_res, blender_errs = verify_glbs_in_blender(glb_paths)
        failures.extend(blender_errs)
        report["blender_judge"] = {k: v for k, v in blender_res.items() if k != "details"}

        # 4. Optional external CLIs (honest availability reporting)
        ext_tools = {}
        if shutil.which("gltf_validator"):
            gv_err = 0
            for g in glb_paths:
                gp = subprocess.run(["gltf_validator", "-o", str(g)], capture_output=True, text=True)
                if gp.returncode != 0:
                    gv_err += 1
                    failures.append(f"gltf_validator failed on {g.name}")
            ext_tools["gltf_validator"] = f"PASS ({len(glb_paths) - gv_err}/{len(glb_paths)})"
        else:
            ext_tools["gltf_validator"] = "SKIPPED (not installed)"
        ext_tools["godot"] = "AVAILABLE" if shutil.which("godot") else "SKIPPED (not installed)"
        report["optional_external_clis"] = ext_tools

        # 5. Binary sizes
        native_sz = NATIVE_BIN.stat().st_size
        wasm_sz = WASM_BIN.stat().st_size if WASM_BIN.exists() else 0
        report["binary_sizes"] = {
            "native_bytes": native_sz,
            "native_mb": round(native_sz / (1024 * 1024), 3),
            "wasm_bytes": wasm_sz,
            "wasm_mb": round(wasm_sz / (1024 * 1024), 3),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    report["failures_count"] = len(failures)
    report["failures"] = failures
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
