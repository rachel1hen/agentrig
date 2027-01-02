"""Genuine 3D morphological & appearance skill memory for AgentRig.

Extracts real 3D geometry bounds, vertical Z-slice silhouette envelopes,
surface albedo/PBR swatches, and neural generator profiles directly from
reference-generated GLBs, stores them in `skills/state.yml` (`learned_3d_priors`),
retrieves/adapts matching priors for new prompts, and synthesizes valid
multi-part `agentrig-kit` blueprints when no reference image is provided.

Pure Python stdlib (optional `yaml` if installed) so both lightweight MCP hosts
and full CI runners can execute extraction, retrieval, and synthesis offline.
"""
from __future__ import annotations

import json
import math
import re
import struct
import zlib
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - stdlib fallback for minimal hosts
    yaml = None

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "with", "of", "in", "on", "to", "for", "by",
    "is", "are", "was", "be", "from", "into", "over", "under", "as", "at",
    "style", "model", "asset", "3d", "figure", "character", "prop", "hero",
    "strict", "reference", "fidelity", "guidance", "front", "swatches", "shown",
    "visible", "looking", "stands", "upright", "only", "extra", "body", "parts",
})

_SEMANTIC_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset({"wizard", "mage", "sorcerer", "sorceress", "witch", "warlock", "necromancer", "druid", "sage", "enchanter", "archmage"}),
    frozenset({"goblin", "orc", "imp", "gremlin", "troll", "kobold", "gnome", "ogre", "dwarf"}),
    frozenset({"unicorn", "pegasus", "horse", "pony", "stallion", "mare", "steed", "stag", "deer", "elk", "centaur", "kelpie"}),
    frozenset({"tree", "oak", "pine", "willow", "maple", "palm", "birch", "redwood", "ent", "treant", "sapling"}),
    frozenset({"medusa", "medussa", "gorgon", "bust", "head", "skull", "mask", "helmet", "statue"}),
    frozenset({"knight", "warrior", "paladin", "samurai", "soldier", "astronaut", "cowboy", "ranger", "guard"}),
    frozenset({"dragon", "drake", "wyvern", "wyrm", "griffin", "gryphon", "phoenix", "gargoyle"}),
    frozenset({"car", "supercar", "hypercar", "sports_car", "coupe", "roadster", "sedan", "buggy", "rover"}),
)

_THEME_PALETTES: dict[str, dict[str, Any]] = {
    "frost": {
        "tokens": ("frost", "ice", "icy", "glacial", "glacier", "snow", "frozen", "winter", "blizzard", "arctic", "cryo"),
        "primary": [0.40, 0.72, 0.90],
        "secondary": [0.80, 0.91, 0.97],
        "accent": [0.62, 0.92, 1.00],
        "emissive": True,
    },
    "fire": {
        "tokens": ("fire", "flame", "ember", "lava", "magma", "inferno", "crimson", "pyro", "phoenix", "volcanic", "solar"),
        "primary": [0.76, 0.24, 0.14],
        "secondary": [0.22, 0.16, 0.16],
        "accent": [0.98, 0.62, 0.16],
        "emissive": True,
    },
    "shadow": {
        "tokens": ("shadow", "dark", "void", "obsidian", "midnight", "abyss", "eclipse", "night", "phantom", "umbra"),
        "primary": [0.24, 0.22, 0.32],
        "secondary": [0.38, 0.32, 0.48],
        "accent": [0.68, 0.38, 0.96],
        "emissive": True,
    },
    "emerald": {
        "tokens": ("emerald", "forest", "jade", "moss", "verdant", "nature", "sylvan", "vine", "venom"),
        "primary": [0.18, 0.52, 0.30],
        "secondary": [0.42, 0.32, 0.20],
        "accent": [0.48, 0.88, 0.42],
        "emissive": False,
    },
    "royal_gold": {
        "tokens": ("gold", "golden", "royal", "gilded", "celestial", "paladin", "sun", "angelic"),
        "primary": [0.24, 0.30, 0.58],
        "secondary": [0.86, 0.82, 0.72],
        "accent": [0.88, 0.68, 0.24],
        "emissive": False,
    },
}


def safe_load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return {}
    if yaml is not None:
        data = yaml.safe_load(raw)
        return data if isinstance(data, dict) else {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def safe_dump_yaml(data: dict[str, Any]) -> str:
    if yaml is not None:
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return json.dumps(data, indent=2) + "\n"


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return s or "asset"


def _rgb_to_hex(rgb: list[float] | tuple[float, float, float]) -> str:
    r, g, b = [max(0, min(255, int(round(float(c) * 255.0)))) for c in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _clamp_pbr_rgb(rgb: list[float] | tuple[float, float, float]) -> list[float]:
    r, g, b = [max(0.04, min(0.96, float(c))) for c in rgb[:3]]
    # Keep dark cloth/albedo readable in renders (>= 0.24 max channel when desaturated/dark)
    mx = max(r, g, b)
    if mx < 0.24:
        scale = 0.24 / max(1e-4, mx)
        r, g, b = min(0.95, r * scale), min(0.95, g * scale), min(0.95, b * scale)
    return [round(r, 3), round(g, 3), round(b, 3)]


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", str(text or "").lower().replace("_", " "))
    return {w for w in words if len(w) >= 2 and w not in _STOPWORDS}


def _expand_semantic_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for fam in _SEMANTIC_FAMILIES:
        if tokens & fam:
            expanded |= fam
    return expanded


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_rgb_pure(raw_bytes: bytes) -> tuple[int, int, bytes] | None:
    """Minimal pure-Python 8-bit PNG decoder returning (width, height, rgb_bytes) or None."""
    if not raw_bytes or len(raw_bytes) < 33 or raw_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    w = h = bit_depth = color_type = 0
    interlace = 0
    idat_parts: list[bytes] = []
    while pos + 8 <= len(raw_bytes):
        clen, ctype = struct.unpack_from(">I4s", raw_bytes, pos)
        pos += 8
        if pos + clen + 4 > len(raw_bytes):
            break
        chunk = raw_bytes[pos:pos + clen]
        pos += clen + 4
        if ctype == b"IHDR" and len(chunk) >= 13:
            w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk[:13])
            if comp != 0 or filt != 0 or interlace != 0 or bit_depth != 8:
                return None
        elif ctype == b"IDAT":
            idat_parts.append(chunk)
        elif ctype == b"IEND":
            break
    if w <= 0 or h <= 0 or not idat_parts or color_type not in (0, 2, 4, 6):
        return None
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error:
        return None
    stride = w * bpp
    if len(raw) < h * (stride + 1):
        return None
    recon = bytearray(h * stride)
    for y in range(h):
        in_off = y * (stride + 1)
        ftype = raw[in_off]
        row = raw[in_off + 1:in_off + 1 + stride]
        out_off = y * stride
        prev_off = (y - 1) * stride
        if ftype == 0:
            recon[out_off:out_off + stride] = row
        elif ftype == 1:
            for x in range(stride):
                left = recon[out_off + x - bpp] if x >= bpp else 0
                recon[out_off + x] = (row[x] + left) & 0xFF
        elif ftype == 2:
            for x in range(stride):
                up = recon[prev_off + x] if y > 0 else 0
                recon[out_off + x] = (row[x] + up) & 0xFF
        elif ftype == 3:
            for x in range(stride):
                left = recon[out_off + x - bpp] if x >= bpp else 0
                up = recon[prev_off + x] if y > 0 else 0
                recon[out_off + x] = (row[x] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            for x in range(stride):
                left = recon[out_off + x - bpp] if x >= bpp else 0
                up = recon[prev_off + x] if y > 0 else 0
                ul = recon[prev_off + x - bpp] if (x >= bpp and y > 0) else 0
                recon[out_off + x] = (row[x] + _paeth_predictor(left, up, ul)) & 0xFF
        else:
            return None
    if color_type == 2:
        return w, h, bytes(recon)
    rgb = bytearray(w * h * 3)
    if color_type == 6:
        rgb[0::3] = recon[0::4]
        rgb[1::3] = recon[1::4]
        rgb[2::3] = recon[2::4]
    elif color_type == 0:
        rgb[0::3] = recon
        rgb[1::3] = recon
        rgb[2::3] = recon
    elif color_type == 4:
        g = recon[0::2]
        rgb[0::3] = g
        rgb[1::3] = g
        rgb[2::3] = g
    return w, h, bytes(rgb)


def _mat4_identity() -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_mul(a: list[float], b: list[float]) -> list[float]:
    # Column-major glTF matrices: C = A * B
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = (
                a[0 * 4 + row] * b[col * 4 + 0]
                + a[1 * 4 + row] * b[col * 4 + 1]
                + a[2 * 4 + row] * b[col * 4 + 2]
                + a[3 * 4 + row] * b[col * 4 + 3]
            )
    return out


def _node_local_mat4(node: dict[str, Any]) -> list[float]:
    if isinstance(node.get("matrix"), list) and len(node["matrix"]) == 16:
        return [float(x) for x in node["matrix"]]
    tx, ty, tz = [float(x) for x in (node.get("translation") or [0.0, 0.0, 0.0])[:3]]
    qx, qy, qz, qw = [float(x) for x in (node.get("rotation") or [0.0, 0.0, 0.0, 1.0])[:4]]
    sx, sy, sz = [float(x) for x in (node.get("scale") or [1.0, 1.0, 1.0])[:3]]
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0,
        (2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0,
        (2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        tx, ty, tz, 1.0,
    ]


def _transform_point(m: list[float], x: float, y: float, z: float) -> tuple[float, float, float]:
    nx = m[0] * x + m[4] * y + m[8] * z + m[12]
    ny = m[1] * x + m[5] * y + m[9] * z + m[13]
    nz = m[2] * x + m[6] * y + m[10] * z + m[14]
    return nx, ny, nz


def _read_glb_json_bin(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    data = glb_path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"not a valid GLB file: {glb_path}")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    if jtype != 0x4E4F534A or 20 + jlen > len(data):
        raise ValueError(f"missing glTF JSON chunk: {glb_path}")
    gltf = json.loads(data[20:20 + jlen].decode("utf-8"))
    bin_bytes = b""
    boff = 20 + jlen
    if boff + 8 <= len(data):
        blen, btype = struct.unpack_from("<II", data, boff)
        if btype == 0x004E4942:
            bin_bytes = data[boff + 8:boff + 8 + blen]
    return gltf, bin_bytes


def _iter_mesh_instances(gltf: dict[str, Any]) -> list[tuple[int, list[float]]]:
    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []
    if not nodes:
        return [(mi, _mat4_identity()) for mi in range(len(gltf.get("meshes") or []))]
    root_indices: list[int] = []
    scene_idx = int(gltf.get("scene") or 0)
    if 0 <= scene_idx < len(scenes):
        root_indices = [int(i) for i in (scenes[scene_idx].get("nodes") or [])]
    if not root_indices:
        children = {int(c) for nd in nodes for c in (nd.get("children") or [])}
        root_indices = [i for i in range(len(nodes)) if i not in children]
    out: list[tuple[int, list[float]]] = []

    def _walk(idx: int, parent_mat: list[float]) -> None:
        if idx < 0 or idx >= len(nodes):
            return
        nd = nodes[idx]
        cur = _mat4_mul(parent_mat, _node_local_mat4(nd))
        if "mesh" in nd and nd["mesh"] is not None:
            out.append((int(nd["mesh"]), cur))
        for ch in (nd.get("children") or []):
            _walk(int(ch), cur)

    for r in root_indices:
        _walk(r, _mat4_identity())
    if not out:
        return [(mi, _mat4_identity()) for mi in range(len(gltf.get("meshes") or []))]
    return out


def _accessor_layout(gltf: dict[str, Any], acc_idx: int) -> tuple[int, int, int, int, str, bool]:
    acc = (gltf.get("accessors") or [])[acc_idx]
    bvs = gltf.get("bufferViews") or []
    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        return 0, 0, 0, 0, "", False
    bv = bvs[int(bv_idx)]
    atype = str(acc.get("type") or "VEC3")
    comp = int(acc.get("componentType") or 5126)
    comps = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}.get(atype, 3)
    fmt_char, csize = {
        5126: ("f", 4),
        5123: ("H", 2),
        5121: ("B", 1),
        5125: ("I", 4),
    }.get(comp, ("f", 4))
    stride = int(bv.get("byteStride") or (comps * csize))
    offset = int(bv.get("byteOffset") or 0) + int(acc.get("byteOffset") or 0)
    count = int(acc.get("count") or 0)
    norm = bool(acc.get("normalized") or False)
    return count, offset, stride, comps, fmt_char, norm


def _decode_png_for_material(
    gltf: dict[str, Any],
    bin_bytes: bytes,
    mat_idx: int | None,
) -> tuple[tuple[int, int, bytes] | None, list[float], float, float]:
    mats = gltf.get("materials") or []
    base_col = [0.68, 0.65, 0.60]
    rough = 0.72
    metal = 0.04
    tex_img: tuple[int, int, bytes] | None = None
    if mat_idx is not None and 0 <= mat_idx < len(mats):
        pbr = (mats[mat_idx].get("pbrMetallicRoughness") or {})
        bcf = pbr.get("baseColorFactor")
        if isinstance(bcf, list) and len(bcf) >= 3:
            base_col = [float(bcf[0]), float(bcf[1]), float(bcf[2])]
        has_mr_tex = isinstance(pbr.get("metallicRoughnessTexture"), dict)
        if pbr.get("roughnessFactor") is not None:
            rough = float(pbr["roughnessFactor"])
            if has_mr_tex and rough >= 0.99:
                rough = 0.72
        if pbr.get("metallicFactor") is not None:
            metal = float(pbr["metallicFactor"])
            if has_mr_tex and metal >= 0.99:
                metal = 0.04
        bct = pbr.get("baseColorTexture")
        if isinstance(bct, dict) and bct.get("index") is not None:
            t_idx = int(bct["index"])
            textures = gltf.get("textures") or []
            images = gltf.get("images") or []
            if 0 <= t_idx < len(textures):
                src_idx = textures[t_idx].get("source")
                if src_idx is not None and 0 <= int(src_idx) < len(images):
                    img_obj = images[int(src_idx)]
                    bv_idx = img_obj.get("bufferView")
                    if bv_idx is not None:
                        bv = (gltf.get("bufferViews") or [])[int(bv_idx)]
                        bo = int(bv.get("byteOffset") or 0)
                        bl = int(bv.get("byteLength") or 0)
                        tex_img = decode_png_rgb_pure(bin_bytes[bo:bo + bl])
    return tex_img, base_col, rough, metal


def extract_glb_3d_prior(
    glb_path: Path | str,
    *,
    name: str = "",
    archetype: str = "",
    brief: str = "",
    score: float = 0.0,
    backend: str = "",
    foreground_ratio: float | None = None,
    mc_resolution: int | None = None,
    design_spec: dict[str, Any] | None = None,
    num_slices: int = 8,
) -> dict[str, Any]:
    """Extract real 3D geometry, vertical Z-slice envelope, PBR swatches, and traits from a GLB."""
    p = Path(glb_path)
    gltf, bin_bytes = _read_glb_json_bin(p)
    meshes = gltf.get("meshes") or []
    instances = _iter_mesh_instances(gltf)

    # First count vertices across instances so we can stride-sample large neural meshes quickly (~16k pts).
    total_verts = 0
    for m_idx, _mat in instances:
        if 0 <= m_idx < len(meshes):
            for prim in (meshes[m_idx].get("primitives") or []):
                p_idx = (prim.get("attributes") or {}).get("POSITION")
                if p_idx is not None:
                    cnt, *_ = _accessor_layout(gltf, int(p_idx))
                    total_verts += cnt
    step = max(1, total_verts // 16000)

    pts_ag: list[tuple[float, float, float, list[float] | None]] = []
    mat_roughnesses: list[float] = []
    mat_metallics: list[float] = []
    mat_cache: dict[int | None, tuple[tuple[int, int, bytes] | None, list[float], float, float]] = {}

    for m_idx, world_m in instances:
        if m_idx < 0 or m_idx >= len(meshes):
            continue
        for prim in (meshes[m_idx].get("primitives") or []):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            cnt, p_off, p_str, p_comps, p_fmt, _ = _accessor_layout(gltf, int(attrs["POSITION"]))
            if cnt <= 0 or p_fmt != "f" or p_comps < 3:
                continue
            uv_layout = _accessor_layout(gltf, int(attrs["TEXCOORD_0"])) if "TEXCOORD_0" in attrs else None
            col_layout = _accessor_layout(gltf, int(attrs["COLOR_0"])) if "COLOR_0" in attrs else None
            mat_idx = int(prim["material"]) if prim.get("material") is not None else None
            if mat_idx not in mat_cache:
                mat_cache[mat_idx] = _decode_png_for_material(gltf, bin_bytes, mat_idx)
            tex_img, base_col, rough, metal = mat_cache[mat_idx]
            mat_roughnesses.append(rough)
            mat_metallics.append(metal)

            for i in range(0, cnt, step):
                po = p_off + i * p_str
                if po + 12 > len(bin_bytes):
                    break
                gx, gy, gz = struct.unpack_from("<fff", bin_bytes, po)
                wx, wy, wz = _transform_point(world_m, gx, gy, gz)
                # Convert glTF (+X forward/right, +Y up, +Z out) -> AgentRig Z-up (+X, -Z, +Y)
                ax, ay, az = wx, -wz, wy

                rgb_pt: list[float] | None = None
                if tex_img is not None and uv_layout is not None and i < uv_layout[0] and uv_layout[4] == "f":
                    u_off = uv_layout[1] + i * uv_layout[2]
                    if u_off + 8 <= len(bin_bytes):
                        u, v = struct.unpack_from("<ff", bin_bytes, u_off)
                        tw, th, trgb = tex_img
                        px = max(0, min(tw - 1, int((u % 1.0) * (tw - 1))))
                        py = max(0, min(th - 1, int((v % 1.0) * (th - 1))))
                        t_off = (py * tw + px) * 3
                        rgb_pt = [
                            trgb[t_off] / 255.0 * base_col[0],
                            trgb[t_off + 1] / 255.0 * base_col[1],
                            trgb[t_off + 2] / 255.0 * base_col[2],
                        ]
                elif col_layout is not None and i < col_layout[0] and col_layout[3] >= 3:
                    co = col_layout[1] + i * col_layout[2]
                    c_fmt = col_layout[4]
                    c_sz = {"f": 4, "H": 2, "B": 1}.get(c_fmt, 4)
                    if co + 3 * c_sz <= len(bin_bytes):
                        vals = struct.unpack_from(f"<3{c_fmt}", bin_bytes, co)
                        denom = 1.0 if c_fmt == "f" else (65535.0 if c_fmt == "H" else 255.0)
                        c3 = [float(v) / denom for v in vals]
                        if max(c3) > 1.05:
                            c3 = [v / 255.0 for v in c3]
                        rgb_pt = c3
                if rgb_pt is None and base_col != [1.0, 1.0, 1.0]:
                    rgb_pt = list(base_col)
                pts_ag.append((ax, ay, az, rgb_pt))

    if not pts_ag:
        raise ValueError(f"no POSITION vertices found in {p}")

    xs = [pt[0] for pt in pts_ag]
    ys = [pt[1] for pt in pts_ag]
    zs = [pt[2] for pt in pts_ag]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)
    lx = max(0.02, x_max - x_min)
    wy = max(0.02, y_max - y_min)
    hz = max(0.02, z_max - z_min)

    n_slices = max(4, min(12, int(num_slices)))
    buckets: list[list[tuple[float, float, float, list[float] | None]]] = [[] for _ in range(n_slices)]
    for pt in pts_ag:
        frac = max(0.0, min(0.999999, (pt[2] - z_min) / hz))
        buckets[int(frac * n_slices)].append(pt)

    slices: list[dict[str, Any]] = []
    all_rgbs: list[list[float]] = []
    for si, b in enumerate(buckets):
        z_lo = round((si / n_slices) * hz, 3)
        z_hi = round(((si + 1) / n_slices) * hz, 3)
        z_mid = round(0.5 * (z_lo + z_hi), 3)
        if not b:
            prev = slices[-1] if slices else {"cx": 0.0, "cy": 0.0, "rx": 0.08, "ry": 0.08, "rgb": [0.65, 0.62, 0.58]}
            slices.append({
                "idx": si,
                "z_frac": round((si + 0.5) / n_slices, 3),
                "z_m": z_mid,
                "cx": prev["cx"],
                "cy": prev["cy"],
                "rx": round(max(0.015, prev["rx"] * 0.8), 3),
                "ry": round(max(0.015, prev["ry"] * 0.8), 3),
                "density": 0.0,
                "rgb": prev["rgb"],
                "hex": _rgb_to_hex(prev["rgb"]),
            })
            continue
        bxs = [pt[0] for pt in b]
        bys = [pt[1] for pt in b]
        cx = round(0.5 * (min(bxs) + max(bxs)), 3)
        cy = round(0.5 * (min(bys) + max(bys)), 3)
        rx = round(max(0.015, 0.5 * (max(bxs) - min(bxs))), 3)
        ry = round(max(0.015, 0.5 * (max(bys) - min(bys))), 3)
        cols = [pt[3] for pt in b if pt[3] is not None]
        if cols:
            mr = sum(c[0] for c in cols) / len(cols)
            mg = sum(c[1] for c in cols) / len(cols)
            mb = sum(c[2] for c in cols) / len(cols)
            rgb = [round(mr, 3), round(mg, 3), round(mb, 3)]
            all_rgbs.extend(cols[:16])
        else:
            rgb = [0.65, 0.62, 0.58]
        slices.append({
            "idx": si,
            "z_frac": round((si + 0.5) / n_slices, 3),
            "z_m": z_mid,
            "cx": cx,
            "cy": cy,
            "rx": rx,
            "ry": ry,
            "density": round(len(b) / max(1, len(pts_ag)), 3),
            "rgb": rgb,
            "hex": _rgb_to_hex(rgb),
        })

    # Detect morphological features from vertical slices
    radii = [0.5 * (s["rx"] + s["ry"]) for s in slices]
    max_r = max(radii) if radii else 0.25
    top_r = radii[-1] if radii else 0.05
    mid_lo = min(radii[1:max(2, n_slices // 2)]) if n_slices >= 4 else max_r
    waist_pinch = round(mid_lo / max(1e-4, max_r), 3)
    has_tapered_peak = bool(top_r <= max_r * 0.42)
    # Check if an upper slice widens notably above a neck constriction (hat brim / canopy / crown flare)
    has_upper_flare = False
    if n_slices >= 6:
        for idx in range(n_slices // 2, n_slices - 1):
            if radii[idx] > radii[idx - 1] * 1.18 and radii[idx] > top_r * 1.35:
                has_upper_flare = True
                break

    eff_arch = str(archetype or "").strip().lower()
    if not eff_arch:
        if design_spec and isinstance(design_spec.get("subject"), dict):
            eff_arch = str(design_spec["subject"].get("archetype") or "").lower()
        if not eff_arch:
            blob = f"{name} {brief}".lower()
            if any(k in blob for k in ("unicorn", "horse", "dog", "cat", "wolf", "stag", "deer")):
                eff_arch = "quadruped"
            elif any(k in blob for k in ("tree", "oak", "pine", "willow", "palm")):
                eff_arch = "tree"
            elif any(k in blob for k in ("head", "bust", "skull", "mask", "medusa", "medussa")):
                eff_arch = "prop_creature"
            else:
                eff_arch = "biped"

    is_bust_like = bool(
        eff_arch == "prop_creature"
        or re.search(r"\b(?:bust|head\s+to\s+bust|no\s+lower\s+body|head\s+only|sculpted\s+head)\b", f"{name} {brief}", re.I)
        or (eff_arch == "biped" and hz / max(0.05, wy) < 1.50 and slices[0]["rx"] > radii[min(3, len(radii) - 1)] * 0.65)
    )
    torso_bottom_z = 0.0
    if eff_arch == "quadruped":
        torso_bottom_z = round(hz * 0.34, 3)
    elif eff_arch == "biped" and not is_bust_like:
        torso_bottom_z = round(hz * 0.42, 3)

    # Color swatches across bottom/mid/top thirds + distinct palette
    low_rgb = slices[max(0, n_slices // 6)]["rgb"]
    mid_rgb = slices[n_slices // 2]["rgb"]
    top_rgb = slices[max(0, n_slices - 2)]["rgb"]
    roughness_avg = round(sum(mat_roughnesses) / max(1, len(mat_roughnesses)), 3)
    metallic_avg = round(sum(mat_metallics) / max(1, len(mat_metallics)), 3)
    swatches = []
    for cand_rgb in (mid_rgb, low_rgb, top_rgb):
        hx = _rgb_to_hex(cand_rgb)
        if hx not in swatches:
            swatches.append(hx)

    # Build concrete structural landmarks derived from real Z slices
    landmarks: list[dict[str, Any]] = []
    zone_names = (
        ["base_skirt", "lower_body", "waist_core", "chest_shoulders", "neck_beard", "head_face", "hat_brim_crest", "hat_tip_crown"]
        if n_slices == 8 else [f"zone_{i}" for i in range(n_slices)]
    )
    for idx, sl in enumerate(slices):
        zname = zone_names[idx] if idx < len(zone_names) else f"band_{idx}"
        if eff_arch == "quadruped":
            zname = ["hooves_stance", "lower_legs", "upper_legs", "barrel_belly", "spine_withers", "neck_mane", "head_snout", "ears_horn_crest"][idx] if n_slices == 8 else zname
        elif eff_arch == "tree":
            zname = ["root_flare", "lower_trunk", "mid_trunk", "primary_fork", "lower_canopy", "mid_canopy", "upper_canopy", "crown_tips"][idx] if n_slices == 8 else zname
        landmarks.append({
            "part": zname,
            "role": "primary" if 0 < idx < n_slices - 1 else ("base" if idx == 0 else "crown"),
            "primitive": "cone" if (idx == n_slices - 1 and has_tapered_peak) else "loft",
            "extends_along": "+Z",
            "rot_deg": [0.0, 0.0, 0.0],
            "world_span": f"Z [{round((idx / n_slices) * hz, 2)}..{round(((idx + 1) / n_slices) * hz, 2)}]m, r~{round(0.5 * (sl['rx'] + sl['ry']), 2)}m",
        })

    subj_name = name.strip() or p.stem.replace("_", " ").title()
    dspec_summary = ""
    if isinstance(design_spec, dict):
        dspec_summary = str((design_spec.get("visual_understanding") or {}).get("summary") or "").strip()
    tags = sorted(_tokenize(f"{subj_name} {eff_arch} {brief} {dspec_summary}"))[:24]

    return {
        "slug": _slugify(subj_name),
        "subject": subj_name,
        "archetype": eff_arch,
        "is_bust_like": is_bust_like,
        "source_glb": str(p.name),
        "vertex_count": int(total_verts),
        "quality_score": round(float(score or 0.0), 1),
        "tags": tags,
        "bounds_m": {
            "length_x": round(lx, 3),
            "width_y": round(wy, 3),
            "height_z": round(hz, 3),
            "aspect_x_over_h": round(lx / hz, 3),
            "aspect_y_over_h": round(wy / hz, 3),
            "torso_bottom_z": torso_bottom_z,
        },
        "morphology_traits": {
            "has_tapered_peak": has_tapered_peak,
            "has_upper_flare": has_upper_flare,
            "waist_pinch_ratio": waist_pinch,
            "is_elongated_horizontally": bool(wy > hz * 1.05 or lx > hz * 1.05),
        },
        "z_slices": slices,
        "palette": {
            "primary_rgb": _clamp_pbr_rgb(mid_rgb),
            "secondary_rgb": _clamp_pbr_rgb(low_rgb),
            "accent_rgb": _clamp_pbr_rgb(top_rgb),
            "hex_swatches": swatches,
            "roughness": roughness_avg,
            "metallic": metallic_avg,
        },
        "structural_parts": landmarks,
        "neural_profile": {
            "backend": str(backend or "triposr"),
            "foreground_ratio": float(foreground_ratio) if foreground_ratio is not None else 0.85,
            "mc_resolution": int(mc_resolution) if mc_resolution is not None else 256,
        },
        "reconstruction_params": dict(DEFAULT_RECONSTRUCTION_PARAMS),
        "eval_stats": {
            "critic_score": round(float(score or 0.0), 2),
            "fg_iou": 0.0,
            "signed_volume_m3": 0.0,
            "uses": 1 if float(score or 0.0) > 0 else 0,
            "wins": 1 if float(score or 0.0) >= 70.0 else 0,
        },
    }


def record_glb_3d_prior(
    state: dict[str, Any],
    glb_path: Path | str,
    *,
    name: str,
    archetype: str = "",
    brief: str = "",
    score: float = 0.0,
    backend: str = "",
    foreground_ratio: float | None = None,
    mc_resolution: int | None = None,
    design_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract a GLB's 3D morphological prior and store/merge it into `state['learned_3d_priors']`."""
    prior = extract_glb_3d_prior(
        glb_path,
        name=name,
        archetype=archetype,
        brief=brief,
        score=score,
        backend=backend,
        foreground_ratio=foreground_ratio,
        mc_resolution=mc_resolution,
        design_spec=design_spec,
    )
    priors = state.setdefault("learned_3d_priors", {})
    key = prior["slug"]
    prev = priors.get(key) if isinstance(priors.get(key), dict) else None
    if prev:
        # Preserve best score & merge tags cleanly; replace geometry if new run is >= prev or prev lacks slices
        prev_q = float(prev.get("quality_score") or 0.0)
        new_q = float(prior.get("quality_score") or 0.0)
        merged_tags = sorted(set(prev.get("tags") or []) | set(prior.get("tags") or []))[:28]
        prev_ev = prev.get("eval_stats") if isinstance(prev.get("eval_stats"), dict) else {}
        prev_rp = prev.get("reconstruction_params") if isinstance(prev.get("reconstruction_params"), dict) else None
        if new_q > 0 and prev_q > new_q and prev.get("z_slices"):
            prev["tags"] = merged_tags
            if isinstance(prev_ev, dict):
                prev_ev["uses"] = int(prev_ev.get("uses") or 0) + 1
                prev["eval_stats"] = prev_ev
            return prev
        prior["tags"] = merged_tags
        prior["quality_score"] = max(prev_q, new_q)
        if prev_rp:
            prior["reconstruction_params"] = normalize_reconstruction_params(prev_rp)
        prior["eval_stats"] = {
            "critic_score": round(max(prev_q, new_q, float(prev_ev.get("critic_score") or 0.0)), 2),
            "fg_iou": float(prev_ev.get("fg_iou") or 0.0),
            "signed_volume_m3": float(prev_ev.get("signed_volume_m3") or 0.0),
            "uses": int(prev_ev.get("uses") or 0) + 1,
            "wins": int(prev_ev.get("wins") or 0) + (1 if new_q >= 70.0 else 0),
        }
    priors[key] = prior
    # Keep bounded count (keep top 32 highest-quality priors)
    if len(priors) > 32:
        ordered = sorted(
            priors.items(),
            key=lambda kv: float((kv[1] or {}).get("quality_score") or 0.0),
            reverse=True,
        )[:32]
        state["learned_3d_priors"] = dict(ordered)
    return prior


def discover_recipe_priors(repo_root: Path) -> dict[str, dict[str, Any]]:
    """Fallback: distill any already-shipped recipe GLBs in `recipes/*/v*` if state has no priors yet."""
    found: dict[str, dict[str, Any]] = {}
    rec_root = Path(repo_root) / "recipes"
    if not rec_root.is_dir():
        return found
    for rdir in sorted(rec_root.glob("*/v*")):
        if not rdir.is_dir():
            continue
        man = safe_load_yaml(rdir / "manifest.yml")
        dspec = safe_load_yaml(rdir / "design_spec.yml")
        slug = rdir.parent.name
        glb_cands = [
            rdir / "assets" / "neural_full.glb",
            Path(repo_root) / "docs" / "assets" / "models" / f"{slug}_{rdir.name}.glb",
            rdir / str(man.get("mesh_out") or "build/mesh.glb"),
        ]
        glb = next((g for g in glb_cands if g.is_file()), None)
        if glb is None:
            continue
        comp_p = rdir / "stage_comparison.json"
        score = 80.0
        if comp_p.is_file():
            try:
                comp = json.loads(comp_p.read_text(encoding="utf-8"))
                if isinstance(comp.get("overall_score"), (int, float)):
                    score = float(comp["overall_score"])
            except Exception:  # noqa: BLE001
                pass
        subj = dspec.get("subject") if isinstance(dspec.get("subject"), dict) else {}
        name = str(subj.get("name") or slug.replace("_", " ").title())
        arch = str(subj.get("archetype") or "")
        brief = str(man.get("brief") or subj.get("brief") or "")
        try:
            prior = extract_glb_3d_prior(
                glb, name=name, archetype=arch, brief=brief, score=score, design_spec=dspec,
            )
            found[prior["slug"]] = prior
        except Exception:  # noqa: BLE001
            continue
    return found


def _adapt_palette_for_prompt(palette: dict[str, Any], prompt_tokens: set[str]) -> tuple[dict[str, Any], str]:
    pal = {
        "primary_rgb": list(palette.get("primary_rgb") or [0.42, 0.48, 0.62]),
        "secondary_rgb": list(palette.get("secondary_rgb") or [0.74, 0.72, 0.68]),
        "accent_rgb": list(palette.get("accent_rgb") or [0.86, 0.72, 0.34]),
        "roughness": float(palette.get("roughness") or 0.72),
        "metallic": float(palette.get("metallic") or 0.05),
        "emissive": False,
        "theme": "learned",
    }
    for theme_name, spec in _THEME_PALETTES.items():
        if prompt_tokens & set(spec["tokens"]):
            # Blend 70% requested theme color + 30% learned palette luminance character
            p0 = pal["primary_rgb"]
            s0 = pal["secondary_rgb"]
            pal["primary_rgb"] = _clamp_pbr_rgb([0.72 * spec["primary"][i] + 0.28 * p0[i] for i in range(3)])
            pal["secondary_rgb"] = _clamp_pbr_rgb([0.72 * spec["secondary"][i] + 0.28 * s0[i] for i in range(3)])
            pal["accent_rgb"] = _clamp_pbr_rgb(spec["accent"])
            pal["emissive"] = bool(spec["emissive"])
            pal["theme"] = theme_name
            break
    pal["hex_swatches"] = [
        _rgb_to_hex(pal["primary_rgb"]),
        _rgb_to_hex(pal["secondary_rgb"]),
        _rgb_to_hex(pal["accent_rgb"]),
    ]
    return pal, pal["theme"]


def query_learned_3d_priors(
    state: dict[str, Any] | None,
    prompt: str,
    *,
    archetype: str = "",
    brief: str = "",
    top_k: int = 3,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Retrieve and adapt the best matching learned 3D priors for a subject/brief."""
    st = state if isinstance(state, dict) else {}
    priors = dict(st.get("learned_3d_priors") or {})
    if not priors and repo_root is not None:
        priors = discover_recipe_priors(repo_root)

    q_raw = _tokenize(f"{prompt} {brief}")
    q_exp = _expand_semantic_tokens(q_raw)
    req_arch = str(archetype or "").strip().lower()

    ranked: list[tuple[float, dict[str, Any]]] = []
    for _slug, pr in priors.items():
        if not isinstance(pr, dict) or not pr.get("z_slices"):
            continue
        p_raw = set(pr.get("tags") or []) | _tokenize(f"{pr.get('subject', '')} {pr.get('slug', '')}")
        p_exp = _expand_semantic_tokens(p_raw)
        exact_overlap = len(q_raw & p_raw)
        fam_overlap = len(q_exp & p_exp)
        union_n = max(1, len(q_exp | p_exp))
        tok_sim = (exact_overlap * 2.0 + fam_overlap) / (union_n + exact_overlap + 1.0)
        arch_bonus = 0.28 if (req_arch and str(pr.get("archetype") or "").lower() == req_arch) else 0.0
        q_bonus = 0.10 * min(1.0, float(pr.get("quality_score") or 50.0) / 100.0)
        ev_s = pr.get("eval_stats") if isinstance(pr.get("eval_stats"), dict) else {}
        uses_n = max(0, int(ev_s.get("uses") or 0))
        wins_n = max(0, min(uses_n, int(ev_s.get("wins") or 0)))
        win_rate = (wins_n / uses_n) if uses_n > 0 else 0.5
        conf_w = min(1.0, uses_n / 5.0)
        ref_fid = float(ev_s.get("ref_fidelity_score") or 75.0) / 100.0
        rel_bonus = 0.08 * conf_w * win_rate + 0.06 * min(1.0, max(0.0, ref_fid))
        score = round(tok_sim + arch_bonus + q_bonus + rel_bonus, 4)
        ranked.append((score, pr))

    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked:
        return {
            "matched": False,
            "confidence": 0.0,
            "primary": None,
            "matches": [],
            "prompt_guidance": "",
        }

    top = ranked[:max(1, int(top_k))]
    best_score, primary = top[0]
    adapted_pal, theme_used = _adapt_palette_for_prompt(primary.get("palette") or {}, q_raw)
    bounds = dict(primary.get("bounds_m") or {})
    # Scale character full-body targets cleanly if a bust-learned prior is asked as a full character,
    # while keeping exact bust bounds when the prompt asks for a bust/head or matches closely.
    wants_bust = bool(re.search(r"\b(?:bust|head|skull|mask|helmet)\b", f"{prompt} {brief}", re.I))
    wants_full = bool(re.search(r"\b(?:full[\s_-]?body|standing|walking|legs|boots|warrior|knight|striding)\b", f"{prompt} {brief}", re.I))
    if primary.get("is_bust_like") and wants_full and not wants_bust:
        bounds["height_z"] = max(1.65, round(float(bounds.get("height_z") or 1.0) * 1.65, 3))
        bounds["torso_bottom_z"] = round(bounds["height_z"] * 0.44, 3)

    slices = list(primary.get("z_slices") or [])
    traits = dict(primary.get("morphology_traits") or {})
    neural_prof = dict(primary.get("neural_profile") or {"backend": "triposr", "foreground_ratio": 0.85, "mc_resolution": 256})

    slice_summary = ", ".join(
        f"z={sl['z_frac']:.2f}(r={0.5 * (sl['rx'] + sl['ry']):.2f}m,{sl['hex']})"
        for sl in slices[::max(1, len(slices) // 4)]
    )
    guide_lines = [
        f"Learned 3D Skill Prior (matched `{primary['subject']}`, archetype={primary['archetype']}, score={primary.get('quality_score', 0)}/100, sim={best_score:.2f}):",
        f"- Learned Metric Bounds: length_x~{bounds.get('length_x', 0.6)}m, width_y~{bounds.get('width_y', 0.6)}m, height_z~{bounds.get('height_z', 1.2)}m"
        + (f", torso_bottom_z~{bounds['torso_bottom_z']}m" if bounds.get("torso_bottom_z") else ""),
        f"- Extracted Vertical Silhouette Envelope: {slice_summary}",
        f"- Morphological Traits: tapered_peak={traits.get('has_tapered_peak')}, upper_flare={traits.get('has_upper_flare')}, waist_pinch={traits.get('waist_pinch_ratio')}",
        f"- Adapted PBR Palette ({theme_used}): primary={adapted_pal['hex_swatches'][0]}, secondary={adapted_pal['hex_swatches'][1]}, accent={adapted_pal['hex_swatches'][2]}, roughness~{adapted_pal['roughness']}, metallic~{adapted_pal['metallic']}",
    ]

    matches_summary = [
        {
            "slug": pr["slug"],
            "subject": pr["subject"],
            "archetype": pr["archetype"],
            "similarity": sc,
            "quality_score": pr.get("quality_score", 0.0),
            "bounds_m": pr.get("bounds_m"),
            "palette_hex": (pr.get("palette") or {}).get("hex_swatches", []),
            "neural_profile": pr.get("neural_profile"),
        }
        for sc, pr in top
    ]

    return {
        "matched": True,
        "confidence": min(1.0, round(best_score, 3)),
        "primary": primary,
        "matches": matches_summary,
        "adapted_bounds": bounds,
        "adapted_z_slices": slices,
        "adapted_palette": adapted_pal,
        "recommended_neural_profile": neural_prof,
        "prompt_guidance": "\n".join(guide_lines),
    }


def _infer_archetype(prompt: str, brief: str = "", explicit_arch: str = "", prior: dict[str, Any] | None = None) -> str:
    if explicit_arch:
        return explicit_arch.strip().lower()
    blob = f"{prompt} {brief}".lower()
    if any(k in blob for k in ("tree", "oak", "pine", "willow", "maple", "palm", "sapling")):
        return "tree"
    if any(k in blob for k in ("unicorn", "pegasus", "horse", "dog", "cat", "wolf", "lion", "tiger", "bear", "deer", "stag", "dragon")):
        return "quadruped" if "dragon" not in blob else "creature"
    if any(k in blob for k in ("medusa", "medussa", "gorgon", "bust", "skull", "mask", "helmet")):
        return "prop_creature"
    if any(k in blob for k in ("car", "supercar", "truck", "ship", "tank", "plane")):
        return "vehicle"
    if prior and prior.get("archetype"):
        return str(prior["archetype"]).lower()
    return "biped"


def synthesize_blueprint_from_skill_priors(
    name: str,
    brief: str = "",
    *,
    archetype: str = "",
    prior_match: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    tri_budget: int = 8000,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Synthesize a complete, grounded, high-detail `agentrig-kit` blueprint + design_spec
    driven directly by learned 3D priors (when no reference image is supplied).
    """
    if prior_match is None:
        prior_match = query_learned_3d_priors(
            state or {}, name, archetype=archetype, brief=brief, repo_root=repo_root,
        )
    primary = prior_match.get("primary") if isinstance(prior_match, dict) else None
    eff_arch = _infer_archetype(name, brief, archetype, primary)
    slug = _slugify(name)
    blob = f"{name} {brief}".lower()

    pal = dict((prior_match or {}).get("adapted_palette") or {})
    if not pal:
        pal, _ = _adapt_palette_for_prompt({}, _tokenize(blob))
    c_prim = list(pal.get("primary_rgb") or [0.36, 0.48, 0.72])
    c_sec = list(pal.get("secondary_rgb") or [0.78, 0.76, 0.72])
    c_acc = list(pal.get("accent_rgb") or [0.88, 0.72, 0.28])
    rough = float(pal.get("roughness") or 0.74)

    bounds = dict((prior_match or {}).get("adapted_bounds") or {})
    slices = list((prior_match or {}).get("adapted_z_slices") or [])
    traits = dict((primary or {}).get("morphology_traits") or {})

    materials: dict[str, Any] = {
        "primary_surface": {
            "base_color": _clamp_pbr_rgb(c_prim),
            "roughness": round(max(0.35, min(0.92, rough)), 3),
            "metallic": 0.02,
            "preset": "woven_cloth" if eff_arch == "biped" else "organic_skin",
        },
        "secondary_layer": {
            "base_color": _clamp_pbr_rgb(c_sec),
            "roughness": round(max(0.38, min(0.88, rough * 0.92)), 3),
            "metallic": 0.04,
            "preset": "organic_skin" if eff_arch in ("biped", "prop_creature") else "stitched_leather",
        },
        "accent_hardware": {
            "base_color": _clamp_pbr_rgb(c_acc),
            "roughness": 0.24 if not pal.get("emissive") else 0.18,
            "metallic": 0.85 if not pal.get("emissive") else 0.15,
            "preset": "emissive_accent" if pal.get("emissive") else "polished_brass",
            **({"emissive": [round(x * 0.7, 3) for x in c_acc]} if pal.get("emissive") else {}),
        },
    }

    parts: list[dict[str, Any]] = []
    segs = 24 if int(tri_budget) >= 4000 else 14
    subdiv = 1 if int(tri_budget) >= 4000 else 0
    smooth_p = 2 if int(tri_budget) >= 4000 else 0

    if eff_arch == "tree":
        hz = max(2.2, float(bounds.get("height_z") or 3.6))
        r_base = max(0.22, float(bounds.get("width_y") or 0.9) * 0.25)
        materials = {
            "bark_trunk": {"base_color": [0.36, 0.25, 0.16], "roughness": 0.88, "metallic": 0.0, "preset": "tree_bark"},
            "canopy_leaves": {"base_color": _clamp_pbr_rgb(c_prim if "emerald" in blob else [0.22, 0.48, 0.22]), "roughness": 0.68, "metallic": 0.0, "preset": "foliage_leaf", "doubleSided": True},
            "moss_accent": {"base_color": [0.28, 0.44, 0.20], "roughness": 0.82, "metallic": 0.0, "preset": "foliage_leaf"},
        }
        parts = [
            {
                "name": "trunk_main",
                "tier": "primary",
                "primitive": "botanical_branch",
                "material": "bark_trunk",
                "at": [0.0, 0.0, 0.0],
                "rot": [0.0, 0.0, 0.0],
                "points": [
                    [0.0, 0.0, 0.0, round(r_base * 1.45, 3)],
                    [0.03, 0.01, round(hz * 0.28, 3), round(r_base * 0.72, 3)],
                    [-0.02, 0.02, round(hz * 0.58, 3), round(r_base * 0.44, 3)],
                    [0.04, -0.02, round(hz * 0.82, 3), round(r_base * 0.22, 3)],
                ],
                "flute_count": 5,
                "flute_amp": 0.16,
                "fork_depth": 2,
                "fork_count": 3,
                "segments": 16,
                "subdiv_levels": subdiv,
                "smooth_passes": smooth_p,
            },
            {
                "name": "canopy_crown",
                "tier": "primary",
                "primitive": "leaf_spray",
                "material": "canopy_leaves",
                "attach_to": "trunk_main",
                "at": [0.02, 0.0, round(hz * 0.74, 3)],
                "rot": [0.0, 0.0, 0.0],
                "spread": [round(hz * 0.55, 2), round(hz * 0.55, 2), round(hz * 0.34, 2)],
                "leaf_count": 180,
                "leaf_len": 0.22,
                "leaf_width": 0.13,
                "leaf_style": "oak",
                "twig_branches": 5,
            },
            {
                "name": "canopy_side_L",
                "tier": "secondary",
                "primitive": "leaf_spray",
                "material": "canopy_leaves",
                "attach_to": "trunk_main",
                "at": [0.0, round(hz * 0.24, 3), round(hz * 0.62, 3)],
                "rot": [0.0, 0.0, 0.0],
                "mirror_y": True,
                "spread": [round(hz * 0.34, 2), round(hz * 0.34, 2), round(hz * 0.26, 2)],
                "leaf_count": 140,
                "leaf_len": 0.20,
                "leaf_width": 0.12,
                "leaf_style": "oak",
                "twig_branches": 4,
            },
        ]
    elif eff_arch == "quadruped":
        hz = max(0.85, min(1.8, float(bounds.get("height_z") or 1.0)))
        lx_b = float(bounds.get("length_x") or 0.45)
        wy_b = float(bounds.get("width_y") or 0.95)
        body_len = max(0.75, max(lx_b, wy_b))
        body_rad = max(0.14, min(0.32, min(lx_b, wy_b) * 0.36))
        leg_h = max(0.34, round(hz * 0.46, 3))
        belly_z = round(leg_h + body_rad * 0.62, 3)
        parts = [
            {
                "name": "torso_barrel",
                "tier": "primary",
                "primitive": "loft",
                "material": "primary_surface",
                "at": [round(-0.5 * body_len, 3), 0.0, belly_z],
                "rot": [0.0, 90.0, 0.0],
                "segments": segs,
                "subdiv_levels": subdiv,
                "smooth_passes": smooth_p,
                "stations": [
                    {"z": 0.0, "rx": round(body_rad * 0.72, 3), "ry": round(body_rad * 0.68, 3)},
                    {"z": round(body_len * 0.28, 3), "rx": round(body_rad * 0.96, 3), "ry": round(body_rad * 0.90, 3)},
                    {"z": round(body_len * 0.62, 3), "rx": round(body_rad * 0.90, 3), "ry": round(body_rad * 0.84, 3)},
                    {"z": round(body_len * 0.88, 3), "rx": round(body_rad * 1.04, 3), "ry": round(body_rad * 0.95, 3)},
                    {"z": round(body_len, 3), "rx": round(body_rad * 0.74, 3), "ry": round(body_rad * 0.70, 3)},
                ],
            },
            {
                "name": "front_leg_L",
                "tier": "primary",
                "primitive": "loft",
                "material": "secondary_layer",
                "attach_to": "torso_barrel",
                "at": [round(body_len * 0.30, 3), round(body_rad * 0.56, 3), 0.0],
                "rot": [0.0, 0.0, 0.0],
                "mirror_y": True,
                "segments": segs,
                "subdiv_levels": subdiv,
                "smooth_passes": smooth_p,
                "stations": [
                    {"z": 0.0, "rx": 0.048, "ry": 0.048},
                    {"z": round(leg_h * 0.45, 3), "rx": 0.036, "ry": 0.038},
                    {"z": round(leg_h * 0.82, 3), "rx": 0.056, "ry": 0.052},
                    {"z": round(leg_h + 0.06, 3), "rx": 0.072, "ry": 0.068},
                ],
            },
            {
                "name": "hind_leg_L",
                "tier": "primary",
                "primitive": "loft",
                "material": "secondary_layer",
                "attach_to": "torso_barrel",
                "at": [round(-body_len * 0.30, 3), round(body_rad * 0.58, 3), 0.0],
                "rot": [0.0, 0.0, 0.0],
                "mirror_y": True,
                "segments": segs,
                "subdiv_levels": subdiv,
                "smooth_passes": smooth_p,
                "stations": [
                    {"z": 0.0, "rx": 0.050, "ry": 0.050},
                    {"z": round(leg_h * 0.48, 3), "rx": 0.042, "ry": 0.042},
                    {"z": round(leg_h * 0.84, 3), "rx": 0.072, "ry": 0.064},
                    {"z": round(leg_h + 0.06, 3), "rx": 0.086, "ry": 0.076},
                ],
            },
            {
                "name": "neck_arch",
                "tier": "primary",
                "primitive": "loft",
                "material": "primary_surface",
                "attach_to": "torso_barrel",
                "at": [round(body_len * 0.36, 3), 0.0, round(belly_z + body_rad * 0.25, 3)],
                "rot": [0.0, 38.0, 0.0],
                "segments": segs,
                "subdiv_levels": subdiv,
                "smooth_passes": smooth_p,
                "stations": [
                    {"z": -0.04, "rx": round(body_rad * 0.66, 3), "ry": round(body_rad * 0.55, 3)},
                    {"z": round(hz * 0.16, 3), "rx": round(body_rad * 0.50, 3), "ry": round(body_rad * 0.42, 3)},
                    {"z": round(hz * 0.32, 3), "rx": round(body_rad * 0.42, 3), "ry": round(body_rad * 0.36, 3)},
                ],
            },
            {
                "name": "head_muzzle",
                "tier": "primary",
                "primitive": "loft",
                "material": "primary_surface",
                "attach_to": "neck_arch",
                "at": [round(body_len * 0.48, 3), 0.0, round(belly_z + hz * 0.30, 3)],
                "rot": [0.0, 108.0, 0.0],
                "segments": segs,
                "subdiv_levels": subdiv,
                "smooth_passes": smooth_p,
                "stations": [
                    {"z": -0.04, "rx": round(body_rad * 0.46, 3), "ry": round(body_rad * 0.42, 3)},
                    {"z": 0.11, "rx": round(body_rad * 0.36, 3), "ry": round(body_rad * 0.32, 3)},
                    {"z": 0.24, "rx": round(body_rad * 0.24, 3), "ry": round(body_rad * 0.22, 3)},
                ],
            },
            {
                "name": "tail_flowing",
                "tier": "secondary",
                "primitive": "loft",
                "material": "accent_hardware",
                "attach_to": "torso_barrel",
                "at": [round(-body_len * 0.46, 3), 0.0, round(belly_z + body_rad * 0.35, 3)],
                "rot": [0.0, -122.0, 0.0],
                "segments": 18,
                "subdiv_levels": subdiv,
                "smooth_passes": smooth_p,
                "stations": [
                    {"z": -0.02, "rx": 0.042, "ry": 0.042},
                    {"z": 0.16, "rx": 0.068, "ry": 0.058},
                    {"z": 0.34, "rx": 0.030, "ry": 0.028},
                ],
            },
        ]
        if any(k in blob for k in ("unicorn", "horn", "alicorn", "pegasus", "stag")):
            parts.append({
                "name": "spiral_horn",
                "tier": "secondary",
                "primitive": "cone",
                "material": "accent_hardware",
                "attach_to": "head_muzzle",
                "at": [round(body_len * 0.56, 3), 0.0, round(belly_z + hz * 0.37, 3)],
                "rot": [0.0, 26.0, 0.0],
                "r_bottom": 0.028,
                "r_top": 0.004,
                "h": 0.22,
                "segments": 18,
                "crease_deg": 40.0,
            })
    else:
        # Biped or Bust/Prop Creature: shape core directly from learned 3D z_slices!
        hz = max(0.85, float(bounds.get("height_z") or 1.25))
        if not slices:
            # Sensible 8-slice character envelope fallback
            slices = [
                {"z_frac": round((i + 0.5) / 8.0, 3), "rx": r, "ry": r * 1.1}
                for i, r in enumerate([0.22, 0.20, 0.17, 0.21, 0.12, 0.14, 0.22, 0.04])
            ]
        wants_bust = bool(
            eff_arch == "prop_creature"
            or re.search(r"\b(?:bust|head\s+only|medusa|medussa|gorgon|statue)\b", blob)
            or (primary and primary.get("is_bust_like") and not re.search(r"\b(?:full[\s_-]?body|legs|boots|knight|warrior|walking)\b", blob))
        )
        has_hat = bool(
            traits.get("has_tapered_peak")
            or any(k in blob for k in ("wizard", "witch", "mage", "sorcerer", "hat", "crown", "hood", "helm"))
        )
        has_staff = bool(any(k in blob for k in ("wizard", "mage", "sorcerer", "druid", "staff", "wand", "scepter")))
        if wants_bust:
            stations = []
            for sl in slices:
                z_val = round(float(sl.get("z_frac") or 0.5) * hz, 3)
                rx = round(max(0.022, float(sl.get("rx") or 0.18)), 3)
                ry = round(max(0.022, float(sl.get("ry") or 0.20)), 3)
                stations.append({"z": z_val, "rx": rx, "ry": ry})
            if stations[0]["z"] > 0.02:
                stations.insert(0, {"z": 0.0, "rx": stations[0]["rx"], "ry": stations[0]["ry"]})
            parts = [
                {
                    "name": "sculpted_core_loft",
                    "tier": "primary",
                    "primitive": "loft",
                    "material": "primary_surface",
                    "at": [0.0, 0.0, 0.0],
                    "rot": [0.0, 0.0, 0.0],
                    "segments": segs,
                    "subdiv_levels": subdiv,
                    "smooth_passes": smooth_p,
                    "stations": stations,
                },
                {
                    "name": "head_facial_sculpt",
                    "tier": "primary",
                    "primitive": "sphere",
                    "material": "secondary_layer",
                    "attach_to": "sculpted_core_loft",
                    "at": [round(float(slices[min(5, len(slices) - 1)].get("rx") or 0.15) * 0.25, 3), 0.0, round(hz * 0.56, 3)],
                    "rot": [0.0, 0.0, 0.0],
                    "r": round(max(0.11, min(0.24, float(slices[min(5, len(slices) - 1)].get("ry") or 0.16) * 0.78)), 3),
                    "segments": segs,
                    "rings": 14,
                },
            ]
            if has_hat:
                brim_z = round(hz * 0.66, 3)
                brim_r = round(max(0.22, float(bounds.get("width_y") or 0.65) * 0.44), 3)
                parts.append({
                    "name": "crowned_brim",
                    "tier": "secondary",
                    "primitive": "lathe",
                    "material": "primary_surface",
                    "attach_to": "sculpted_core_loft",
                    "at": [0.0, 0.0, brim_z],
                    "rot": [0.0, 0.0, 0.0],
                    "segments": segs,
                    "subdiv_levels": subdiv,
                    "smooth_passes": smooth_p,
                    "profile": [
                        [0.015, 0.0],
                        [brim_r, 0.015],
                        [round(brim_r * 0.94, 3), 0.045],
                        [round(brim_r * 0.46, 3), 0.08],
                        [0.025, round(hz * 0.34, 3)],
                    ],
                })
                parts.append({
                    "name": "hat_accent_band",
                    "tier": "secondary",
                    "primitive": "torus",
                    "material": "accent_hardware",
                    "attach_to": "crowned_brim",
                    "at": [0.0, 0.0, round(brim_z + 0.05, 3)],
                    "rot": [0.0, 0.0, 0.0],
                    "major_r": round(brim_r * 0.46, 3),
                    "minor_r": 0.018,
                    "segments": 20,
                    "tube_segments": 12,
                })
            if has_staff:
                parts.append({
                    "name": "arcane_staff",
                    "tier": "secondary",
                    "primitive": "capsule",
                    "material": "accent_hardware",
                    "attach_to": "sculpted_core_loft",
                    "at": [0.14, -round(max(0.18, float(bounds.get("width_y") or 0.55) * 0.34), 3), round(hz * 0.04, 3)],
                    "rot": [8.0, 10.0, 0.0],
                    "r": 0.022,
                    "len": round(hz * 0.58, 3),
                    "segments": 16,
                })
        else:
            # Full biped using learned torso ratios + grounded vertical legs (Law 6: rot=[0,0,0])
            hz = max(1.55, hz)
            leg_h = round(hz * 0.43, 3)
            torso_h = round(hz * 0.33, 3)
            mid_r = max(0.16, sum(float(sl.get("rx") or 0.16) for sl in slices[2:5]) / 3.0)
            sh_r = max(0.18, float(slices[min(4, len(slices) - 1)].get("ry") or 0.20))
            head_z = round(leg_h + torso_h + 0.08, 3)
            parts = [
                {
                    "name": "torso_loft",
                    "tier": "primary",
                    "primitive": "loft",
                    "material": "primary_surface",
                    "at": [0.0, 0.0, round(leg_h - 0.04, 3)],
                    "rot": [0.0, 0.0, 0.0],
                    "segments": segs,
                    "subdiv_levels": subdiv,
                    "smooth_passes": smooth_p,
                    "stations": [
                        {"z": 0.0, "rx": round(mid_r * 0.92, 3), "ry": round(sh_r * 0.88, 3)},
                        {"z": round(torso_h * 0.35, 3), "rx": round(mid_r * 0.82, 3), "ry": round(sh_r * 0.78, 3)},
                        {"z": round(torso_h * 0.75, 3), "rx": round(mid_r * 1.06, 3), "ry": round(sh_r * 1.08, 3)},
                        {"z": round(torso_h + 0.04, 3), "rx": round(mid_r * 0.62, 3), "ry": round(sh_r * 0.62, 3)},
                    ],
                },
                {
                    "name": "leg_L",
                    "tier": "primary",
                    "primitive": "loft",
                    "material": "secondary_layer",
                    "attach_to": "torso_loft",
                    "at": [0.0, round(sh_r * 0.45, 3), 0.0],
                    "rot": [0.0, 0.0, 0.0],
                    "mirror_y": True,
                    "segments": segs,
                    "subdiv_levels": subdiv,
                    "smooth_passes": smooth_p,
                    "stations": [
                        {"z": 0.0, "rx": 0.072, "ry": 0.056},
                        {"z": round(leg_h * 0.14, 3), "rx": 0.052, "ry": 0.050},
                        {"z": round(leg_h * 0.52, 3), "rx": 0.062, "ry": 0.060},
                        {"z": round(leg_h + 0.03, 3), "rx": 0.082, "ry": 0.078},
                    ],
                },
                {
                    "name": "arm_L",
                    "tier": "primary",
                    "primitive": "loft",
                    "material": "primary_surface",
                    "attach_to": "torso_loft",
                    "at": [0.0, round(sh_r * 0.96, 3), round(leg_h + torso_h * 0.72, 3)],
                    "rot": [-145.0, 0.0, 0.0],
                    "mirror_y": True,
                    "segments": 18,
                    "subdiv_levels": subdiv,
                    "smooth_passes": smooth_p,
                    "stations": [
                        {"z": -0.04, "rx": 0.064, "ry": 0.064},
                        {"z": 0.20, "rx": 0.054, "ry": 0.054},
                        {"z": 0.44, "rx": 0.046, "ry": 0.042},
                    ],
                },
                {
                    "name": "head_sculpt",
                    "tier": "primary",
                    "primitive": "sphere",
                    "material": "secondary_layer",
                    "attach_to": "torso_loft",
                    "at": [0.01, 0.0, head_z],
                    "rot": [0.0, 0.0, 0.0],
                    "r": 0.125,
                    "segments": segs,
                    "rings": 14,
                },
                {
                    "name": "belt_trim",
                    "tier": "secondary",
                    "primitive": "torus",
                    "material": "accent_hardware",
                    "attach_to": "torso_loft",
                    "at": [0.0, 0.0, round(leg_h + torso_h * 0.30, 3)],
                    "rot": [0.0, 0.0, 0.0],
                    "major_r": round(max(mid_r, sh_r) * 0.84, 3),
                    "minor_r": 0.022,
                    "segments": 22,
                    "tube_segments": 12,
                },
            ]
            if has_hat:
                parts.append({
                    "name": "hat_crown",
                    "tier": "secondary",
                    "primitive": "lathe",
                    "material": "primary_surface",
                    "attach_to": "head_sculpt",
                    "at": [0.0, 0.0, round(head_z + 0.07, 3)],
                    "rot": [0.0, 0.0, 0.0],
                    "segments": segs,
                    "subdiv_levels": subdiv,
                    "smooth_passes": smooth_p,
                    "profile": [
                        [0.02, 0.0],
                        [0.24, 0.01],
                        [0.22, 0.035],
                        [0.12, 0.06],
                        [0.018, 0.34],
                    ],
                })
            if has_staff:
                parts.append({
                    "name": "staff_shaft",
                    "tier": "secondary",
                    "primitive": "capsule",
                    "material": "accent_hardware",
                    "attach_to": "arm_L",
                    "at": [0.04, round(sh_r * 1.45, 3), 0.0],
                    "rot": [0.0, 0.0, 0.0],
                    "r": 0.02,
                    "len": round(hz * 0.82, 3),
                    "segments": 14,
                })

    blueprint = {
        "version": 1,
        "asset": {
            "name": slug,
            "display_name": name,
            "ground_z": 0.0,
            "units": "m",
            "scale": 1.0,
            "notes": (
                f"Synthesized from learned 3D skill prior ({primary['subject']}, "
                f"score={primary.get('quality_score', 0)}/100)"
                if primary else f"Procedural asset for {name}"
            ),
        },
        "materials": materials,
        "parts": parts,
    }
    design_spec = {
        "version": 1,
        "subject": {
            "name": name,
            "slug": slug,
            "archetype": eff_arch,
            "brief": brief.strip(),
            "space": "Z-up meters, +X forward, +Y left, -Y right, Z=0.0 ground",
        },
        "visual_understanding": {
            "summary": (
                f"Skill-synthesized 3D {name} ({eff_arch}) guided by learned 3D prior "
                f"`{primary['subject']}`." if primary else f"3D {name} ({eff_arch})."
            ),
            "prior_source": primary["slug"] if primary else "none",
        },
        "bounds_target": dict((prior_match or {}).get("adapted_bounds") or bounds),
        "skeleton_landmarks": list((primary or {}).get("structural_parts") or []),
        "skin_and_tone": {
            "primary_skin": f"Matte/textured {pal.get('theme', 'learned')} surface ({_rgb_to_hex(c_prim)})",
            "secondary_surfaces": f"Contrast material ({_rgb_to_hex(c_sec)})",
            "accents": f"Metallic/emissive focal accent ({_rgb_to_hex(c_acc)})",
            "contrast_notes": f"Pair primary {_rgb_to_hex(c_prim)} (roughness {rough}) with contrasting {_rgb_to_hex(c_acc)} accents.",
        },
        "anti_patterns": [],
        "saved_points": [
            {
                "id": "subject_identity",
                "category": "silhouette",
                "view": "three_quarter",
                "q": f"Does the 3D render clearly depict {name} with layered silhouette and grounded posture?",
                "want": "yes",
            },
            {
                "id": "ground_and_clearance",
                "category": "skeleton",
                "view": "side_profile",
                "q": f"Does {name} rest cleanly on the ground plane at Z=0 with zero floating parts?",
                "want": "yes",
            },
        ],
    }
    return {
        "blueprint": blueprint,
        "design_spec": design_spec,
        "archetype": eff_arch,
        "prior_used": primary["slug"] if primary else None,
        "prior_confidence": (prior_match or {}).get("confidence", 0.0),
    }


DEFAULT_RECONSTRUCTION_PARAMS: dict[str, Any] = {
    "depth_exponent": 0.42,
    "relief_scale": 0.045,
    "thickness_scale": 1.0,
    "grid_res": 72,
    "taubin_passes": 2,
    "back_delight_mix": 0.38,
    "uv_front_sharpness": 0.72,
    "procedural_focal_parts": "auto",
    "back_dome_ratio": 0.78,
    "keep_largest_component": True,
}


def normalize_reconstruction_params(raw: dict[str, Any] | None) -> dict[str, Any]:
    r = raw if isinstance(raw, dict) else {}
    focal_raw = str(r.get("procedural_focal_parts", DEFAULT_RECONSTRUCTION_PARAMS["procedural_focal_parts"]) or "auto").strip().lower()
    if focal_raw not in ("auto", "eyes_only", "head_and_horn", "off"):
        focal_raw = "auto"
    return {
        "depth_exponent": round(max(0.22, min(0.85, float(r.get("depth_exponent", DEFAULT_RECONSTRUCTION_PARAMS["depth_exponent"])))), 4),
        "relief_scale": round(max(0.0, min(0.14, float(r.get("relief_scale", DEFAULT_RECONSTRUCTION_PARAMS["relief_scale"])))), 4),
        "thickness_scale": round(max(0.55, min(1.55, float(r.get("thickness_scale", DEFAULT_RECONSTRUCTION_PARAMS["thickness_scale"])))), 4),
        "grid_res": int(max(28, min(128, int(r.get("grid_res", DEFAULT_RECONSTRUCTION_PARAMS["grid_res"]))))),
        "taubin_passes": int(max(0, min(6, int(r.get("taubin_passes", DEFAULT_RECONSTRUCTION_PARAMS["taubin_passes"]))))),
        "back_delight_mix": round(max(0.05, min(0.85, float(r.get("back_delight_mix", DEFAULT_RECONSTRUCTION_PARAMS["back_delight_mix"])))), 4),
        "uv_front_sharpness": round(max(0.0, min(1.0, float(r.get("uv_front_sharpness", DEFAULT_RECONSTRUCTION_PARAMS["uv_front_sharpness"])))), 4),
        "procedural_focal_parts": focal_raw,
        "back_dome_ratio": round(max(0.45, min(1.15, float(r.get("back_dome_ratio", DEFAULT_RECONSTRUCTION_PARAMS["back_dome_ratio"])))), 4),
        "keep_largest_component": bool(r.get("keep_largest_component", DEFAULT_RECONSTRUCTION_PARAMS["keep_largest_component"])),
    }


def cold_start_quality(backend: str, device: str, has_image: bool) -> float:
    is_gpu = str(device or "cpu").lower() in ("cuda", "mps")
    b = str(backend or "").strip()
    if b == "isolated_http_endpoint":
        return 95.0
    if has_image:
        table = {
            "trellis2": 91.0 if is_gpu else 30.0,
            "hunyuan3d": 90.0 if is_gpu else 30.0,
            "spar3d": 89.0 if is_gpu else 78.0,
            "sf3d": 87.0 if is_gpu else 84.0,
            "triposr": 84.0 if is_gpu else 79.0,
            "agentrig_kit_reconstruct": 82.0,
            "local_blender_procedural": 65.0,
        }
        return table.get(b, 72.0)
    table_no_img = {
        "local_blender_procedural": 84.0,
        "trellis2": 82.0 if is_gpu else 20.0,
    }
    return table_no_img.get(b, 60.0)


def _load_bank_or_state(src: dict[str, Any] | Path | str | None) -> dict[str, Any]:
    if isinstance(src, dict):
        return src
    if src is None:
        return {}
    p = Path(src)
    if not p.is_file():
        return {}
    try:
        if p.suffix.lower() in (".yml", ".yaml"):
            return safe_load_yaml(p)
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def select_backend_ucb(
    bank_or_state: dict[str, Any] | Path | str | None,
    *,
    archetype: str = "prop_creature",
    device: str = "cpu",
    has_image: bool = True,
    available_backends: list[str] | None = None,
) -> dict[str, Any]:
    """Contextual UCB1 + EMA router matching Pure Rust `agentrig-kit route`."""
    doc = _load_bank_or_state(bank_or_state)
    arch = (archetype or "prop_creature").strip().lower() or "prop_creature"
    dev = (device or "cpu").strip().lower() or "cpu"
    ctx_key = f"{arch}:{dev}"

    candidates = list(available_backends or [])
    if not candidates:
        candidates = ["agentrig_kit_reconstruct", "local_blender_procedural"] if has_image else ["local_blender_procedural"]

    policy = doc.get("routing_policy") if isinstance(doc.get("routing_policy"), dict) else {}
    ledger = policy.get(ctx_key) if isinstance(policy.get(ctx_key), dict) else {}
    total_runs = sum(int(v.get("count") or 0) for v in ledger.values() if isinstance(v, dict))

    scored: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for b in candidates:
        entry = ledger.get(b) if isinstance(ledger.get(b), dict) else None
        if entry and int(entry.get("count") or 0) > 0:
            cnt = int(entry.get("count") or 0)
            ema_q = float(entry.get("ema_quality") or cold_start_quality(b, dev, has_image))
            ema_ms = float(entry.get("ema_latency_ms") or 0.0)
            best_p = entry.get("best_params") if isinstance(entry.get("best_params"), dict) else None
        else:
            cnt = 0
            ema_q = cold_start_quality(b, dev, has_image)
            ema_ms = 0.0
            best_p = None
        explore = 0.14 * math.sqrt(math.log(total_runs + 1.0) / (cnt + 1.0))
        ucb = (ema_q / 100.0) + explore
        scored.append((
            {
                "backend": b,
                "ucb_score": round(ucb, 4),
                "ema_quality": round(ema_q, 2),
                "count": cnt,
                "ema_latency_ms": round(ema_ms, 1),
            },
            normalize_reconstruction_params(best_p) if best_p else None,
        ))

    scored.sort(key=lambda item: item[0]["ucb_score"], reverse=True)
    selected = scored[0][0]["backend"] if scored else "local_blender_procedural"
    rec_params = scored[0][1] if (scored and scored[0][1]) else None
    if rec_params is None:
        priors = doc.get("priors") or doc.get("learned_3d_priors") or {}
        if isinstance(priors, dict):
            for pr in priors.values():
                if isinstance(pr, dict) and str(pr.get("archetype") or "").lower() == arch:
                    rp = pr.get("reconstruction_params")
                    if isinstance(rp, dict):
                        rec_params = normalize_reconstruction_params(rp)
                        break
    return {
        "context_key": ctx_key,
        "selected_backend": selected,
        "ranked_backends": [item[0]["backend"] for item in scored],
        "scores": [item[0] for item in scored],
        "recommended_params": rec_params or dict(DEFAULT_RECONSTRUCTION_PARAMS),
    }


def record_routing_outcome(
    bank_or_state: dict[str, Any],
    *,
    archetype: str,
    device: str,
    backend: str,
    score_0_100: float,
    latency_ms: float = 0.0,
    prior_slug: str = "",
    fg_iou: float | None = None,
    signed_vol: float | None = None,
    params: dict[str, Any] | None = None,
    ref_fidelity_score: float | None = None,
    ref_head_score: float | None = None,
) -> dict[str, Any]:
    """Update `routing_policy` EMA + best_params and `eval_stats` cleanly (alpha=0.35)."""
    arch = (archetype or "prop_creature").strip().lower() or "prop_creature"
    dev = (device or "cpu").strip().lower() or "cpu"
    ctx_key = f"{arch}:{dev}"
    sc = max(0.0, min(100.0, float(score_0_100)))
    lat = max(0.0, float(latency_ms or 0.0))

    policy = bank_or_state.setdefault("routing_policy", {})
    ctx_map = policy.setdefault(ctx_key, {})
    entry = ctx_map.setdefault(backend, {"count": 0, "ema_quality": 0.0, "ema_latency_ms": 0.0, "best_score": 0.0, "best_params": None})

    alpha = 0.35
    cnt = int(entry.get("count") or 0)
    if cnt == 0:
        entry["ema_quality"] = round(sc, 2)
        entry["ema_latency_ms"] = round(lat, 1)
    else:
        entry["ema_quality"] = round((1.0 - alpha) * float(entry.get("ema_quality") or 0.0) + alpha * sc, 2)
        entry["ema_latency_ms"] = round((1.0 - alpha) * float(entry.get("ema_latency_ms") or 0.0) + alpha * lat, 1)
    entry["count"] = cnt + 1

    promoted = False
    used_params = normalize_reconstruction_params(params)
    if sc >= float(entry.get("best_score") or 0.0):
        entry["best_score"] = round(sc, 2)
        entry["best_params"] = used_params
        promoted = True

    updated_prior = ""
    priors = bank_or_state.get("priors")
    if not isinstance(priors, dict):
        priors = bank_or_state.get("learned_3d_priors")
    if prior_slug and isinstance(priors, dict) and isinstance(priors.get(prior_slug), dict):
        pr = priors[prior_slug]
        es = pr.setdefault("eval_stats", {"critic_score": 0.0, "fg_iou": 0.0, "signed_volume_m3": 0.0, "uses": 0, "wins": 0})
        es["uses"] = int(es.get("uses") or 0) + 1
        if sc >= 70.0:
            es["wins"] = int(es.get("wins") or 0) + 1
        if ref_fidelity_score is not None:
            es["ref_fidelity_score"] = round(max(0.0, min(100.0, float(ref_fidelity_score))), 2)
        if ref_head_score is not None:
            es["ref_head_score"] = round(max(0.0, min(1.0, float(ref_head_score))), 4)
        if sc >= float(es.get("critic_score") or 0.0):
            es["critic_score"] = round(sc, 2)
            if fg_iou is not None:
                es["fg_iou"] = round(float(fg_iou), 4)
            if signed_vol is not None:
                es["signed_volume_m3"] = round(float(signed_vol), 4)
            if params is not None:
                pr["reconstruction_params"] = used_params
                promoted = True
        updated_prior = prior_slug

    if isinstance(bank_or_state.get("generator_sources"), list) and backend not in bank_or_state["generator_sources"]:
        bank_or_state["generator_sources"].append(backend)

    return {
        "context_key": ctx_key,
        "backend": backend,
        "score_recorded": round(sc, 2),
        "ema_quality_after": entry["ema_quality"],
        "count_after": entry["count"],
        "promoted_params": promoted,
        "prior_updated": updated_prior,
        "recommended_params": entry.get("best_params") or used_params,
    }


def export_ar3w_weight_pack(
    state: dict[str, Any],
    out_path: Path | str,
    *,
    sources: list[str] | None = None,
) -> Path:
    """Export `learned_3d_priors` & `routing_policy` into a compact JSON/AR3W weight pack read directly by Rust `agentrig-kit`."""
    dest = Path(out_path)
    existing: dict[str, Any] = {}
    if dest.is_file():
        try:
            loaded = json.loads(dest.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:  # noqa: BLE001
            existing = {}

    priors = state.get("learned_3d_priors") if isinstance(state, dict) else {}
    clean_priors: dict[str, Any] = {}
    used_sources: set[str] = set(sources or []) | set(existing.get("generator_sources") or [])
    if isinstance(priors, dict):
        for slug, pr in sorted(priors.items()):
            if isinstance(pr, dict) and pr.get("z_slices"):
                pr_copy = dict(pr)
                pr_copy["reconstruction_params"] = normalize_reconstruction_params(pr.get("reconstruction_params"))
                if not isinstance(pr_copy.get("eval_stats"), dict):
                    q_val = round(float(pr_copy.get("quality_score") or 0.0), 2)
                    pr_copy["eval_stats"] = {
                        "critic_score": q_val,
                        "fg_iou": 0.0,
                        "signed_volume_m3": 0.0,
                        "uses": 1 if q_val > 0 else 0,
                        "wins": 1 if q_val >= 70.0 else 0,
                    }
                clean_priors[slug] = pr_copy
                bk = str((pr_copy.get("neural_profile") or {}).get("backend") or "").strip()
                if bk:
                    used_sources.add(bk)

    merged_policy: dict[str, dict[str, Any]] = {}
    for src_pol in (existing.get("routing_policy"), (state or {}).get("routing_policy") if isinstance(state, dict) else None):
        if isinstance(src_pol, dict):
            for ctx_k, bk_map in src_pol.items():
                if not isinstance(bk_map, dict):
                    continue
                dst_ctx = merged_policy.setdefault(str(ctx_k), {})
                for bk_name, stats in bk_map.items():
                    if isinstance(stats, dict):
                        cur = dst_ctx.get(bk_name)
                        if cur is None or int(stats.get("count") or 0) >= int(cur.get("count") or 0):
                            dst_ctx[bk_name] = dict(stats)

    pack = {
        "version": 1,
        "format": "agentrig_ar3w_v1",
        "generator_sources": sorted(used_sources or {"triposr", "sf3d", "spar3d", "agentrig_kit_reconstruct"}),
        "priors": clean_priors,
        "routing_policy": merged_policy,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(pack, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest
