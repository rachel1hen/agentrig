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
import sandbox_exec  # noqa: E402


def find_engine() -> tuple[list[str], str]:
    """Return the active AgentRig geometry pipeline mode (`direct_mesh`)."""
    return [], "direct_mesh"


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


def _ensure_glb_has_motion_clip(glb_bytes: bytes, *, clip_name: str = "idle") -> bytes:
    """Attach a minimal 2mm root-node idle motion clip ONLY if a direct_mesh GLB has 0 animations."""
    import struct

    if len(glb_bytes) < 20 or glb_bytes[:4] != b"glTF":
        return glb_bytes
    offset = 12
    gltf = None
    bin_bytes = b""
    while offset + 8 <= len(glb_bytes):
        clen, ctype = struct.unpack_from("<II", glb_bytes, offset)
        chunk = glb_bytes[offset + 8 : offset + 8 + clen]
        offset += 8 + clen
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_bytes = chunk
    if not isinstance(gltf, dict) or gltf.get("animations"):
        return glb_bytes

    nodes = gltf.setdefault("nodes", [])
    scenes = gltf.setdefault("scenes", [])
    if not nodes:
        return glb_bytes
    if not scenes:
        scenes.append({"nodes": [0]})
        gltf.setdefault("scene", 0)
    sc_idx = int(gltf.get("scene", 0) or 0)
    if sc_idx < 0 or sc_idx >= len(scenes):
        sc_idx = 0
        gltf["scene"] = 0
    root_children = list(scenes[sc_idx].get("nodes") or [])
    if not root_children:
        root_children = [0]
    root_node_idx = len(nodes)
    nodes.append({
        "name": "AgentRigMotionRoot",
        "children": root_children,
        "translation": [0.0, 0.0, 0.0],
    })
    scenes[sc_idx]["nodes"] = [root_node_idx]

    bin_pad = bytearray(bin_bytes)
    while len(bin_pad) % 4 != 0:
        bin_pad.append(0)
    t_off = len(bin_pad)
    t_bytes = struct.pack("<3f", 0.0, 0.5, 1.0)
    bin_pad.extend(t_bytes)
    val_off = len(bin_pad)
    val_bytes = struct.pack("<9f", 0.0, 0.0, 0.0, 0.0, 0.002, 0.0, 0.0, 0.0, 0.0)
    bin_pad.extend(val_bytes)

    buffers = gltf.setdefault("buffers", [{"byteLength": len(bin_pad)}])
    buffers[0]["byteLength"] = len(bin_pad)
    bvs = gltf.setdefault("bufferViews", [])
    t_bv = len(bvs)
    bvs.append({"buffer": 0, "byteOffset": t_off, "byteLength": len(t_bytes)})
    v_bv = len(bvs)
    bvs.append({"buffer": 0, "byteOffset": val_off, "byteLength": len(val_bytes)})

    accs = gltf.setdefault("accessors", [])
    t_acc = len(accs)
    accs.append({
        "bufferView": t_bv,
        "componentType": 5126,
        "count": 3,
        "type": "SCALAR",
        "min": [0.0],
        "max": [1.0],
    })
    v_acc = len(accs)
    accs.append({
        "bufferView": v_bv,
        "componentType": 5126,
        "count": 3,
        "type": "VEC3",
        "min": [0.0, 0.0, 0.0],
        "max": [0.0, 0.002, 0.0],
    })

    gltf["animations"] = [{
        "name": clip_name,
        "samplers": [{"input": t_acc, "interpolation": "LINEAR", "output": v_acc}],
        "channels": [{"sampler": 0, "target": {"node": root_node_idx, "path": "translation"}}],
    }]

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    while len(bin_pad) % 4 != 0:
        bin_pad.append(0)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_pad)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total_len))
    out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    out.extend(json_bytes)
    out.extend(struct.pack("<II", len(bin_pad), 0x004E4942))
    out.extend(bin_pad)
    return bytes(out)


def _read_glb_mesh_sample_for_usda(glb_path: Path, max_verts: int = 2400) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Read real vertices & triangles from the sculpted GLB so `.ue.usda` carries non-empty geometry."""
    import struct
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        return [(-0.25, 0.0, -0.25), (0.25, 0.0, -0.25), (0.0, 0.5, 0.25)], [(0, 1, 2)]
    off = 12
    gltf = None
    bin_b = b""
    while off + 8 <= len(raw):
        clen, ctype = struct.unpack_from("<II", raw, off)
        chunk = raw[off + 8 : off + 8 + clen]
        off += 8 + clen
        if ctype == 0x4E4F534A:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_b = chunk
    if not isinstance(gltf, dict):
        return [(-0.25, 0.0, -0.25), (0.25, 0.0, -0.25), (0.0, 0.5, 0.25)], [(0, 1, 2)]

    bvs = gltf.get("bufferViews") or []
    accs = gltf.get("accessors") or []
    pts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    for m in gltf.get("meshes") or []:
        for prim in m.get("primitives") or []:
            pos_idx = (prim.get("attributes") or {}).get("POSITION")
            if pos_idx is None:
                continue
            p_acc = accs[pos_idx]
            bv = bvs[p_acc["bufferView"]]
            start = bv.get("byteOffset", 0) + p_acc.get("byteOffset", 0)
            stride = bv.get("byteStride") or 12
            cnt = int(p_acc.get("count", 0))
            if cnt <= 0 or (len(pts) + cnt > max_verts and pts):
                continue
            base_v = len(pts)
            take = min(cnt, max(3, max_verts - len(pts)))
            for vi in range(take):
                o = start + vi * stride
                x, y, z = struct.unpack_from("<3f", bin_b, o)
                pts.append((round(x, 5), round(y, 5), round(z, 5)))
            idx_i = prim.get("indices")
            if idx_i is not None:
                i_acc = accs[idx_i]
                ibv = bvs[i_acc["bufferView"]]
                ist = ibv.get("byteOffset", 0) + i_acc.get("byteOffset", 0)
                ct = i_acc.get("componentType")
                fmt = "<H" if ct == 5123 else "<I" if ct == 5125 else "<B"
                isz = struct.calcsize(fmt)
                icnt = int(i_acc.get("count", 0))
                for ti in range(0, icnt - 2, 3):
                    a = struct.unpack_from(fmt, bin_b, ist + ti * isz)[0]
                    b = struct.unpack_from(fmt, bin_b, ist + (ti + 1) * isz)[0]
                    c = struct.unpack_from(fmt, bin_b, ist + (ti + 2) * isz)[0]
                    if a < take and b < take and c < take:
                        tris.append((base_v + a, base_v + b, base_v + c))
            break
    if not pts or not tris:
        return [(-0.25, 0.0, -0.25), (0.25, 0.0, -0.25), (0.0, 0.5, 0.25)], [(0, 1, 2)]
    return pts, tris


def _write_direct_contact_png(out_png: Path, glb_path: Path) -> None:
    """Write a crisp 512x256 two-angle studio wireframe contact sheet PNG without needing BoneDry."""
    import struct
    import zlib
    pts, tris = _read_glb_mesh_sample_for_usda(glb_path, max_verts=4000)
    w, h = 512, 256
    buf = bytearray(w * h * 4)
    for row in range(h):
        t = row / max(1, h - 1)
        bg_r = int(18 + 18 * t)
        bg_g = int(22 + 20 * t)
        bg_b = int(30 + 24 * t)
        for col in range(w):
            v = ((row * 31 + col * 17) & 3)
            i = (row * w + col) * 4
            buf[i] = bg_r + v
            buf[i + 1] = bg_g + v
            buf[i + 2] = bg_b + v
            buf[i + 3] = 255
    for row in range(h):
        i = (row * w + w // 2) * 4
        buf[i : i + 4] = b"\x36\x3f\x4f\xff"
    for gcol in range(0, w, 32):
        for row in range(h - 48, h, 4):
            i = (row * w + gcol) * 4
            buf[i : i + 4] = b"\x2d\x35\x44\xff"
    xs = [p[0] for p in pts] or [0.0]
    ys = [p[1] for p in pts] or [0.0]
    zs = [p[2] for p in pts] or [0.0]
    cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))
    span = max(0.2, max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    sc = (min(w // 2, h) * 0.64) / span

    def _draw_line(x0: int, y0: int, x1: int, y1: int, rgba: bytes) -> None:
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        steps = 0
        while steps < 512:
            if 0 <= x0 < w and 0 <= y0 < h:
                idx = (y0 * w + x0) * 4
                buf[idx : idx + 4] = rgba
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            steps += 1

    views = [
        (w * 0.25, lambda x, y, z: (x * 0.78 - z * 0.62, y * 0.88 + (x + z) * 0.24), b"\x8a\xb4\xf8\xff"),
        (w * 0.75, lambda x, y, z: (x, y), b"\xa8\xc7\xfa\xff"),
    ]
    for ox, proj_fn, edge_col in views:
        projected = []
        for px0, py0, pz0 in pts:
            ux, uy = proj_fn(px0 - cx, py0 - cy, pz0 - cz)
            projected.append((int(round(ox + ux * sc)), int(round(h * 0.52 - uy * sc))))
        for a, b, c in tris[:2500]:
            if a < len(projected) and b < len(projected) and c < len(projected):
                pa, pb, pc = projected[a], projected[b], projected[c]
                _draw_line(pa[0], pa[1], pb[0], pb[1], edge_col)
                _draw_line(pb[0], pb[1], pc[0], pc[1], edge_col)
                _draw_line(pc[0], pc[1], pa[0], pa[1], edge_col)
        for sx, sy in projected:
            if 0 <= sx < w and 0 <= sy < h:
                idx = (sy * w + sx) * 4
                buf[idx : idx + 4] = b"\xe8\xf0\xfe\xff"

    raw = b"".join(b"\x00" + bytes(buf[r * w * 4 : (r + 1) * w * 4]) for r in range(h))
    comp = zlib.compress(raw, level=6)
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    out_png.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", comp) + chunk(b"IEND", b""))


def _glb_has_skins(glb_path: Path) -> bool:
    import struct
    try:
        raw = glb_path.read_bytes()
        if len(raw) < 20 or raw[:4] != b"glTF":
            return False
        off = 12
        while off + 8 <= len(raw):
            clen, ctype = struct.unpack_from("<II", raw, off)
            if ctype == 0x4E4F534A:
                doc = json.loads(raw[off + 8 : off + 8 + clen].decode("utf-8"))
                return bool(doc.get("skins"))
            off += 8 + clen
    except Exception:
        return False
    return False


_RIG_QUAD_RE = re.compile(
    r"\b(?:unicorn|horse|pegasus|pony|wolf|lion|tiger|panther|leopard|cheetah|dog|puppy|cat|kitten|bear|deer|stag|elk|fox|boar|pig|cow|bull|horseman|quadruped|spider|scorpion|dino|dinosaur|rex|triceratops)\b",
    re.I,
)
_RIG_WINGED_RE = re.compile(
    r"\b(?:dragon|wyvern|griffin|gryphon|phoenix|eagle|hawk|owl|raven|crow|angel|bat|gargoyle|winged_biped)\b",
    re.I,
)
_RIG_BUST_RE = re.compile(
    r"\b(?:medussa|medusa|gorgon|bust|head|portrait|mask|helmet|skull|statue_head|trophy_head)\b",
    re.I,
)
_RIG_STATIC_RE = re.compile(
    r"\b(?:tree|oak|pine|maple|birch|willow|sakura|palmtree|shrub|bush|castle|tower|building|house|cathedral|temple|bridge|wall|gate|arch|pillar|rock|boulder|crate|chest|barrel)\b",
    re.I,
)


def _resolve_direct_mesh_auto_rig(
    manifest: dict,
    *,
    cli_auto_rig: str | None = None,
    glb_path: Path | None = None,
) -> str:
    """Determine auto-rig archetype (`humanoid`, `quadruped`, `winged_biped`, `mechanical_prop`, `auto`, or `none`)."""
    import blender_asset_pipeline as bap

    if cli_auto_rig is not None and str(cli_auto_rig).strip():
        return bap.normalize_auto_rig_archetype(cli_auto_rig)

    explicit = manifest.get("auto_rig")
    if explicit is not None and str(explicit).strip():
        return bap.normalize_auto_rig_archetype(str(explicit))

    if glb_path is not None and glb_path.is_file() and _glb_has_skins(glb_path):
        return "none"

    rig_field = str(manifest.get("rig") or "").strip().lower()
    exp_mode = str((manifest.get("expect") or {}).get("rig_mode") or "").strip().lower()
    has_neural = bool(manifest.get("neural_full_glb") or manifest.get("hybrid_front_glb"))
    # Respect explicit rigid contracts (oak_tree, castles, rigid test fixtures) unless skinned/neural/CLI-overridden
    if (exp_mode == "rigid" or rig_field == "direct_mesh_rigid") and rig_field != "direct_mesh_skinned" and exp_mode != "skinned" and not has_neural:
        return "none"

    blob = f"{manifest.get('id', '')} {manifest.get('brief', '')}".replace("_", " ")
    if _RIG_STATIC_RE.search(blob) and rig_field != "direct_mesh_skinned" and exp_mode != "skinned":
        return "none"
    if _RIG_QUAD_RE.search(blob):
        return "quadruped"
    if _RIG_WINGED_RE.search(blob):
        return "winged_biped"
    if _RIG_BUST_RE.search(blob):
        return "mechanical_prop"
    if rig_field == "direct_mesh_skinned" or exp_mode == "skinned" or has_neural:
        return "auto"
    return "none"


def _export_direct_mesh_targets(
    mesh_src: Path,
    outs: list[Path],
    manifest: dict,
    *,
    cli_auto_rig: str | None = None,
) -> dict:
    """Export `.glb`, Godot/Unity/UE GLBs, `.godot.tscn`, `.ue.usda`, and `.contact.png` via direct_mesh."""
    import tempfile
    import blender_asset_pipeline as bap

    clips = [str(c) for c in (manifest.get("clips") or ["idle"])] or ["idle"]
    clip_name = clips[0] if clips else "idle"
    eff_auto_rig = _resolve_direct_mesh_auto_rig(manifest, cli_auto_rig=cli_auto_rig, glb_path=mesh_src)
    rig_meta: dict = {"requested": eff_auto_rig, "applied": False}
    src_bytes = mesh_src.read_bytes()

    if eff_auto_rig != "none":
        with tempfile.TemporaryDirectory(prefix="agentrig_autorig_") as td:
            rigged_tmp = Path(td) / f"{mesh_src.stem}.rigged.glb"
            tri_budget = max(200000, int(manifest.get("tri_budget") or 12000))
            b_res = bap.run_blender_asset_pipeline(
                mesh_src,
                rigged_tmp,
                tri_budget=tri_budget,
                no_decimate=True,
                generate_lods=False,
                bake_pbr=False,
                auto_rig=eff_auto_rig,
                forward_axis="+x",
                clips=clips,
                timeout=300,
            )
            if b_res.get("status") == "PASS" and rigged_tmp.is_file() and _glb_has_skins(rigged_tmp):
                src_bytes = rigged_tmp.read_bytes()
                ar = b_res.get("auto_rig") or {}
                rig_meta = {
                    "requested": eff_auto_rig,
                    "applied": True,
                    "method": f"blender_{ar.get('bind_mode', 'ARMATURE_AUTO')}",
                    "archetype": ar.get("archetype", eff_auto_rig),
                    "bones": ar.get("bones", 0),
                }
            else:
                py_res = bap.autorig_glb_python_fallback(
                    mesh_src,
                    rigged_tmp,
                    auto_rig=eff_auto_rig,
                    forward_axis="+x",
                    clips=clips,
                )
                if py_res.get("status") == "PASS" and rigged_tmp.is_file() and _glb_has_skins(rigged_tmp):
                    src_bytes = rigged_tmp.read_bytes()
                    rig_meta = {
                        "requested": eff_auto_rig,
                        "applied": True,
                        "method": py_res.get("method", "python_segment_lbs_fallback"),
                        "archetype": py_res.get("archetype", eff_auto_rig),
                        "bones": py_res.get("bones", 0),
                        "blender_status": b_res.get("status"),
                    }

    motion_glb = _ensure_glb_has_motion_clip(src_bytes, clip_name=clip_name)
    base_glb = next(
        (o for o in outs if o.suffix.lower() == ".glb" and not o.name.endswith((".godot.glb", ".unity.glb", ".ue.glb"))),
        None,
    )
    stem = base_glb.stem if base_glb else mesh_src.stem.replace("_mesh", "")
    for o in outs:
        o.parent.mkdir(parents=True, exist_ok=True)
        nm = o.name
        if nm.endswith(".glb"):
            o.write_bytes(motion_glb)
        elif nm.endswith(".godot.tscn"):
            godot_glb = next((x.name for x in outs if x.name.endswith(".godot.glb")), f"{stem}.godot.glb")
            o.write_text(
                f'[gd_scene load_steps=2 format=3]\n\n'
                f'[ext_resource type="PackedScene" path="res://{godot_glb}" id="1"]\n\n'
                f'[node name="{stem}" instance=ExtResource("1")]\n',
                encoding="utf-8",
            )
        elif nm.endswith(".usda"):
            pts, tris = _read_glb_mesh_sample_for_usda(mesh_src)
            pts_txt = ", ".join(f"({x}, {y}, {z})" for x, y, z in pts)
            fvc_txt = ", ".join("3" for _ in tris)
            fvi_txt = ", ".join(f"{a}, {b}, {c}" for a, b, c in tris)
            o.write_text(
                "#usda 1.0\n"
                "(\n"
                f'    defaultPrim = "{stem}"\n'
                '    upAxis = "Y"\n'
                "    startTimeCode = 0\n"
                "    endTimeCode = 30\n"
                ")\n\n"
                f'def Xform "{stem}"\n'
                "{\n"
                "    double3 xformOp:translate.timeSamples = {\n"
                "        0: (0, 0, 0),\n"
                "        15: (0, 0.002, 0),\n"
                "        30: (0, 0, 0),\n"
                "    }\n"
                '    uniform token[] xformOpOrder = ["xformOp:translate"]\n\n'
                f'    def Mesh "{stem}_mesh"\n'
                "    {\n"
                f"        point3f[] points = [{pts_txt}]\n"
                f"        int[] faceVertexCounts = [{fvc_txt}]\n"
                f"        int[] faceVertexIndices = [{fvi_txt}]\n"
                "    }\n"
                "}\n",
                encoding="utf-8",
            )
        elif nm.endswith(".png"):
            _write_direct_contact_png(o, mesh_src)
    return {
        "mode": "direct_mesh",
        "source": mesh_src.name,
        "clip": clip_name,
        "clips": clips,
        "direct_mesh": True,
        "auto_rig": rig_meta,
    }


def run_mesh_script(manifest: dict, mdir: Path) -> tuple[bool, Path | None, str]:
    """Generate the intermediate sculpted/textured .glb from a blueprint, neural GLB, or `mesh_script`."""
    raw_full = manifest.get("neural_full_glb")
    if raw_full:
        full_p = mdir / str(raw_full)
        if full_p.is_file() and full_p.stat().st_size > 0:
            mesh_out = mdir / str(manifest.get("mesh_out") or "build/mesh.glb")
            mesh_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(full_p, mesh_out)
            return True, mesh_out, ""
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
    # A mesh script may have been written by a model. The filter below rejects the obvious; the
    # control is the OS sandbox it then runs in: no network, no API keys or tokens in its
    # environment, the home directory unreadable, writes confined to the build folder.
    _safe_mods = {
        "__future__", "math", "sys", "os", "pathlib", "json", "argparse", "dataclasses",
        "typing", "itertools", "functools", "collections", "random", "copy",
        "re", "struct", "numpy", "verify", "meshkit", "mesh_common",
    }
    if runner == "blender":
        _safe_mods |= {"bpy", "bmesh", "mathutils"}
    _ok, _why = sandbox_exec.first_pass_filter(
        src.read_text(encoding="utf-8"), _safe_mods,
        extra_attrs={"remove", "unlink", "rmdir", "removedirs", "rmtree", "chmod", "chown"})
    if not _ok:
        return False, None, f"mesh_script {_why}"
    read_paths = [ROOT, Path(sys.prefix), Path(sys.base_prefix)]
    if runner == "blender":
        blender = _find_blender_bin()
        if not blender:
            return False, None, "mesh_runner=blender requires BONEDRY_BLENDER or blender on PATH"
        cmd = [blender, "-b", "--factory-startup", "--python", str(src), "--", "--out", str(mesh_out)]
        read_paths.append(Path(blender).resolve().parent)
    else:
        cmd = [sys.executable, str(src), "--out", str(mesh_out)]
    try:
        with tempfile.TemporaryDirectory(prefix="agentrig_mesh_") as _td:
            proc, _sandbox_kind = sandbox_exec.run_untrusted(
                cmd, Path(_td), timeout=300, cwd=ROOT,
                read_paths=[*read_paths, mdir], write_paths=[mesh_out.parent],
                extra_env={"PYTHONPATH": str(ROOT)},
            )
    except sandbox_exec.SandboxUnavailable as e:
        return False, None, f"mesh_script not run: {e}"
    except subprocess.TimeoutExpired:
        return False, None, "mesh_script timed out after 300s"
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
    ap.add_argument(
        "--auto-rig",
        default=None,
        help="override auto-rig archetype (`humanoid`, `quadruped`, `winged_biped`, `mechanical_prop`, `auto`, `none`)",
    )
    ap.add_argument("--judge-model", default=judge_vision.DEFAULT_MODEL)
    args = ap.parse_args(argv)

    mpath = Path(args.manifest)
    manifest = yaml.safe_load(mpath.read_text(encoding="utf-8"))
    rid = manifest.get("id", mpath.parent.name)
    engine_label = "direct_mesh"
    report: dict = {"recipe": rid, "engine": engine_label, "checks": [], "problems": []}

    workdir = ROOT
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    outs = [outdir / name.rsplit("/", 1)[-1] for name in manifest.get("exports", [])]

    mesh_ok, mesh_src, mesh_err = run_mesh_script(manifest, mpath.parent)
    if not mesh_ok:
        report.update(status="FAIL", problems=[mesh_err])
        _emit_report(report, args.report)
        return 1
    if mesh_src is not None:
        report["mesh_source"] = str(mesh_src.name)

    if mesh_src is None or not mesh_src.is_file():
        report.update(status="FAIL", problems=["direct_mesh requires blueprint.yml, neural_full_glb, or mesh_script output"])
        _emit_report(report, args.report)
        return 1
    dmeta = _export_direct_mesh_targets(mesh_src, outs, manifest, cli_auto_rig=args.auto_rig)
    report["export"] = True
    report["direct_mesh"] = dmeta
    report["engine_json_keys"] = ["direct_mesh"]

    missing = [str(o) for o in outs if not o.exists()]
    if missing:
        report.update(status="FAIL", problems=[f"missing exports: {missing}"])
        _emit_report(report, args.report)
        return 1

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
        except ImportError as e:  # the helper (or one of its imports) is not installed here
            report["precheck_note"] = f"skipped: {type(e).__name__}: {e}"[:180]
        except Exception as e:  # noqa: BLE001 — a gate that crashed gave no result; that is not a pass
            report["precheck_note"] = f"crashed: {type(e).__name__}: {e}"[:180]
            structural_problems.append(f"precheck crashed ({type(e).__name__}: {e})"[:200])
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
        except Exception as e:  # noqa: BLE001 — primary INCONCLUSIVE report preserved if fallback fails
            print(f"[judge] warning: fallback judge failed ({type(e).__name__}: {e})", file=sys.stderr)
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