"""mesh_script for recipes/castle/v1 — enhances TRELLIS.2 castle_source.glb into a crisp multi-part game-engine castle.

Preserves `recipes/castle/v1/castle_source.glb` as the genuine GPU-generated
architectural core, sharpens its 2048x2048 albedo & adds a synthesized tangent-
space normal map via `verify/meshkit`, and integrates:
  - A grounded rocky/grassy embankment skirt (Z=0.0 -> 0.98m) eliminating the floating saucer look
  - Reflective moat water ring sitting cleanly below the drawbridge deck
  - Volumetric multi-part oak & cypress trees around the outer grassy bank
  - Crisp 3D architectural details: forged iron portcullis grating, drawbridge chains,
    gatehouse torch sconces, keep turret & tower gold finials, and central keep flagpole
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = next(
    (p for p in (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents)
     if (p / "verify" / "meshkit").exists()),
    Path(__file__).resolve().parents[3],
)
sys.path.insert(0, str(ROOT / "verify"))

from meshkit import (  # noqa: E402
    AssemblyBuilder,
    MeshPart,
    PbrMaterial,
    bake_material,
    box_beveled,
    cone,
    lathe,
    loft,
    sharpen_albedo_and_derive_normal,
    sphere,
    torus,
    write_glb,
)


def _read_accessor(gltf: dict, bin_b: bytes, idx: int) -> np.ndarray:
    acc = gltf["accessors"][idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dt = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[int(acc["componentType"])]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    off = int(bv.get("byteOffset") or 0) + int(acc.get("byteOffset") or 0)
    arr = np.frombuffer(bin_b, dtype=dt, count=int(acc["count"]) * ncomp, offset=off).copy()
    return arr.reshape(-1, ncomp) if ncomp > 1 else arr


def _yup_to_zup(vec: np.ndarray) -> np.ndarray:
    """Inverse of meshkit glTF export: glTF (x, y, z) -> BoneDry Z-up (x, -z, y)."""
    out = np.empty_like(vec, dtype=np.float64)
    out[:, 0] = vec[:, 0]
    out[:, 1] = -vec[:, 2]
    out[:, 2] = vec[:, 1]
    return out


def _extract_img_bytes(gltf: dict, bin_b: bytes, img_idx: int) -> bytes | None:
    imgs = gltf.get("images") or []
    if img_idx < 0 or img_idx >= len(imgs):
        return None
    im = imgs[img_idx]
    if "bufferView" not in im:
        return None
    bv = gltf["bufferViews"][int(im["bufferView"])]
    off = int(bv.get("byteOffset") or 0)
    return bytes(bin_b[off:off + int(bv["byteLength"])])


def _load_source_castle_part(src_glb: Path) -> MeshPart:
    data = src_glb.read_bytes()
    clen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + clen].decode("utf-8"))
    bin_b = data[20 + clen + 8:]

    prim = gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    pos_y = _read_accessor(gltf, bin_b, int(attrs["POSITION"])).astype(np.float64)
    nrm_y = _read_accessor(gltf, bin_b, int(attrs["NORMAL"])).astype(np.float64)
    uv = _read_accessor(gltf, bin_b, int(attrs["TEXCOORD_0"])).astype(np.float32)
    idx = _read_accessor(gltf, bin_b, int(prim["indices"])).reshape(-1, 3).astype(np.uint32)

    albedo_png = None
    mr_png = None
    normal_png = None
    texs = gltf.get("textures") or []
    mats = gltf.get("materials") or []
    if mats:
        mat0 = mats[int(prim.get("material") or 0)]
        pbr = mat0.get("pbrMetallicRoughness") or {}
        if isinstance(pbr.get("baseColorTexture"), dict):
            ti = int(pbr["baseColorTexture"]["index"])
            albedo_png = _extract_img_bytes(gltf, bin_b, int(texs[ti]["source"]))
        if isinstance(pbr.get("metallicRoughnessTexture"), dict):
            ti = int(pbr["metallicRoughnessTexture"]["index"])
            mr_png = _extract_img_bytes(gltf, bin_b, int(texs[ti]["source"]))
        if isinstance(mat0.get("normalTexture"), dict):
            ti = int(mat0["normalTexture"]["index"])
            normal_png = _extract_img_bytes(gltf, bin_b, int(texs[ti]["source"]))

    if albedo_png:
        sharp_png, derived_nrm = sharpen_albedo_and_derive_normal(albedo_png, strength=0.72, bump=2.2)
        albedo_png = sharp_png
        if normal_png is None and derived_nrm:
            normal_png = derived_nrm

    pos_z = _yup_to_zup(pos_y)
    nrm_z = _yup_to_zup(nrm_y)
    mat = PbrMaterial(
        name="castle_source_pbr",
        base_color=(1.0, 1.0, 1.0, 1.0),
        metallic=0.05,
        roughness=0.82,
        albedo_png=albedo_png,
        mr_png=mr_png,
        normal_png=normal_png,
    )
    return MeshPart(
        name="castle_main",
        positions=pos_z,
        normals=nrm_z,
        uvs=uv,
        indices=idx,
        material=mat,
    )


def _add_bridge_beam_between(
    asm: AssemblyBuilder,
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r: float,
    material: PbrMaterial,
) -> None:
    dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist < 1e-4:
        return
    pitch = math.degrees(math.acos(max(-1.0, min(1.0, dz / dist))))
    yaw = math.degrees(math.atan2(dy, dx))
    mx = 0.5 * (p0[0] + p1[0])
    my = 0.5 * (p0[1] + p1[1])
    mz = 0.5 * (p0[2] + p1[2])
    asm.add(box_beveled(
        name,
        (r * 2.0, r * 2.0, dist),
        bevel=r * 0.25,
        segs=1,
        at=(mx, my, mz),
        rot=(0.0, pitch, yaw),
        material=material,
    ))


def _displace_organic(
    part: MeshPart,
    *,
    amp: float = 0.14,
    freq: float = 2.6,
    seed: int = 7,
    min_z: float | None = None,
    planar_uv_scale: float | None = None,
    cyl_uv: tuple[float, float] | None = None,
) -> MeshPart:
    """Apply deterministic rocky/foliage vertex perturbation and optional world UVs."""
    pos = part.positions.copy()
    p1 = seed * 1.37
    p2 = seed * 2.71 + 0.9
    n = (
        0.55 * np.sin(pos[:, 0] * freq + p1) * np.cos(pos[:, 1] * freq * 0.9 + p2)
        + 0.30 * np.sin((pos[:, 0] + pos[:, 2]) * (freq * 1.8) + p2)
        + 0.15 * np.cos((pos[:, 1] - pos[:, 2]) * (freq * 2.4) + p1)
    )
    ctr = pos.mean(axis=0, keepdims=True)
    rad = pos - ctr
    rlen = np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-4)
    disp = pos + (rad / rlen) * (n[:, None] * amp)
    if min_z is not None:
        disp[:, 2] = np.maximum(disp[:, 2], float(min_z))
    uvs = part.uvs
    if planar_uv_scale is not None:
        uvs = np.column_stack([disp[:, 0] * planar_uv_scale, disp[:, 1] * planar_uv_scale]).astype(np.float32)
    elif cyl_uv is not None:
        ang = np.arctan2(disp[:, 1], disp[:, 0])
        uvs = np.column_stack([ang * cyl_uv[0], disp[:, 2] * cyl_uv[1]]).astype(np.float32)

    tris = part.indices
    p0 = disp[tris[:, 0]]
    p1v = disp[tris[:, 1]]
    p2v = disp[tris[:, 2]]
    fn = np.cross(p1v - p0, p2v - p0)
    vn = np.zeros_like(disp)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    nl = np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)
    vn = vn / nl
    return MeshPart(
        name=part.name,
        positions=disp,
        normals=vn,
        uvs=uvs,
        indices=tris,
        material=part.material,
    )


def _add_organic_broadleaf(
    asm: AssemblyBuilder,
    idx: int,
    tx: float,
    ty: float,
    tz: float,
    scale: float,
    bark: PbrMaterial,
    foliage: PbrMaterial,
) -> None:
    """Build an irregular multi-bough organic broadleaf tree grounded into the outer bank."""
    # meshkit.cone centers vertically at at[2], so anchor span [tz - 0.15, tz + 1.25 * scale].
    trunk_h = 0.15 + 1.25 * scale
    asm.add(cone(
        f"oak_trunk_{idx}",
        r_bottom=0.20 * scale,
        r_top=0.07 * scale,
        h=trunk_h,
        at=(tx, ty, tz - 0.15 + 0.5 * trunk_h),
        material=bark,
        segs=7,
    ))
    lobe_offsets = [
        (0.00, 0.00, 1.32, 0.68, (1.12, 1.06, 0.78)),
        (-0.32, 0.22, 1.22, 0.50, (1.05, 0.96, 0.84)),
        (0.30, -0.18, 1.28, 0.46, (0.98, 1.08, 0.80)),
        (0.08, 0.26, 1.62, 0.48, (1.04, 0.98, 0.86)),
        (-0.10, -0.20, 1.74, 0.40, (0.95, 0.95, 0.88)),
    ]
    for li, (ox, oy, oz, rr, sc) in enumerate(lobe_offsets):
        part = sphere(
            f"oak_foliage_{idx}_{li + 1}",
            r=rr * scale,
            scale=sc,
            at=(tx + ox * scale, ty + oy * scale, tz + oz * scale),
            material=foliage,
            rings=6,
            segs=9,
        )
        asm.add(_displace_organic(part, amp=0.14 * scale, freq=3.4, seed=idx * 17 + li, min_z=0.0))


def _add_cypress_tree(
    asm: AssemblyBuilder,
    idx: int,
    tx: float,
    ty: float,
    tz: float,
    scale: float,
    bark: PbrMaterial,
    foliage: PbrMaterial,
) -> None:
    """Build a crisp tapered medieval conifer tree with stepped overhanging bough tiers."""
    trunk_h = 0.15 + 0.85 * scale
    asm.add(cone(
        f"cypress_trunk_{idx}",
        r_bottom=0.15 * scale,
        r_top=0.05 * scale,
        h=trunk_h,
        at=(tx, ty, tz - 0.15 + 0.5 * trunk_h),
        material=bark,
        segs=7,
    ))
    tiers = [
        (0.65, 0.60, 0.18, 0.82),
        (1.08, 0.49, 0.14, 0.78),
        (1.48, 0.37, 0.10, 0.74),
        (1.86, 0.25, 0.03, 0.72),
    ]
    for ti, (oz, rb, rt, th) in enumerate(tiers):
        ch = th * scale
        part = cone(
            f"cypress_tier_{idx}_{ti + 1}",
            r_bottom=rb * scale,
            r_top=rt * scale,
            h=ch,
            at=(tx, ty, tz + oz * scale + 0.5 * ch - 0.15),
            material=foliage,
            segs=10,
            crease_deg=34.0,
        )
        asm.add(_displace_organic(part, amp=0.09 * scale, freq=4.8, seed=idx * 29 + ti, min_z=0.0))


def build_castle(out_path: Path) -> None:
    src = Path(__file__).resolve().parent / "castle_source.glb"
    if not src.exists() or src.stat().st_size == 0:
        src = ROOT / "recipes" / "castle" / "v1" / "castle_source.glb"
    if not src.exists() or src.stat().st_size == 0:
        raise SystemExit(f"castle mesh.py: missing source mesh {src}")

    asm = AssemblyBuilder("medieval_castle")
    asm.add(_load_source_castle_part(src))

    # Crisp 512px procedural PBR materials for grounding, moat water, stone, iron, gold, wood, and foliage
    rock_earth = bake_material("carved_stone", "terrain_rock", tint=(0.45, 0.45, 0.40), roughness=0.90, size=512, seed=101)
    turf_rim = bake_material("foliage_leaf", "terrain_turf", tint=(0.35, 0.48, 0.20), roughness=0.86, size=512, seed=109)
    moat_water = bake_material("water_moat", "moat_water_pbr", tint=(0.14, 0.42, 0.48), metallic=0.12, roughness=0.06, size=512, seed=121)
    dark_iron = bake_material("blackened_steel", "ironwork_pbr", tint=(0.20, 0.22, 0.26), metallic=0.88, roughness=0.32, size=512, seed=131)
    forged_steel = bake_material("forged_steel", "steel_pbr", tint=(0.66, 0.70, 0.76), metallic=0.90, roughness=0.26, size=512, seed=141)
    gold = bake_material("gilded_gold", "finial_gold", tint=(0.94, 0.74, 0.24), metallic=0.94, roughness=0.22, size=512, seed=151)
    bark = bake_material("polished_wood", "tree_bark", tint=(0.32, 0.22, 0.14), roughness=0.86, size=512, seed=161)
    foliage = bake_material("foliage_leaf", "tree_canopy", tint=(0.24, 0.48, 0.19), roughness=0.80, size=512, seed=171)
    foliage_deep = bake_material("foliage_leaf", "cypress_canopy", tint=(0.19, 0.42, 0.18), roughness=0.82, size=512, seed=177)
    torch_glow = bake_material("emissive_accent", "lantern_ember", tint=(1.0, 0.62, 0.18), roughness=0.22, size=256, seed=181)

    # 1. Steep Craggy Stone Escarpment & Overhanging Turf Edge (strictly Z >= 0.0, isotropic cylindrical UVs)
    cliff = lathe(
        "terrain_rock_skirt",
        [
            (0.00, 0.00),
            (10.08, 0.00),
            (9.92, 0.42),
            (9.78, 0.76),
            (9.62, 0.94),
            (9.05, 0.88),
            (8.68, 0.35),
            (8.58, 0.08),
            (0.00, 0.08),
        ],
        material=rock_earth,
        segs=40,
        crease_deg=32.0,
    )
    asm.add(_displace_organic(cliff, amp=0.16, freq=1.35, seed=31, min_z=0.0, cyl_uv=(4.5, 1.8)))

    turf = torus("terrain_turf_crown", major_r=9.72, minor_r=0.28, at=(0.0, 0.0, 0.91), material=turf_rim, major_segs=40, minor_segs=8)
    asm.add(_displace_organic(turf, amp=0.09, freq=1.4, seed=43, min_z=0.0, planar_uv_scale=0.35))

    # Craggy low rock outcrops embedded naturally along cliff base on Z=0
    boulder_spots = [
        (-8.1, -5.6, 0.36, 0.56),
        (8.0, -5.8, 0.34, 0.60),
        (9.1, 3.8, 0.34, 0.55),
        (-8.9, 4.0, 0.36, 0.58),
        (2.4, 9.5, 0.32, 0.56),
        (-2.8, -9.4, 0.32, 0.54),
    ]
    for bi, (bx, by, bz, bs) in enumerate(boulder_spots):
        bpart = sphere(f"terrain_boulder_{bi + 1}", r=bs, scale=(1.25, 1.05, 0.62), at=(bx, by, bz), material=rock_earth, rings=6, segs=8)
        asm.add(_displace_organic(bpart, amp=0.22 * bs, freq=3.2, seed=61 + bi, min_z=0.0))

    # 2. Reflective Water Moat Ring with isotropic planar UVs (no radial stretching!)
    water = lathe(
        "moat_water_ring",
        [
            (4.75, 0.65),
            (7.55, 0.65),
            (7.55, 0.84),
            (4.75, 0.84),
        ],
        material=moat_water,
        segs=36,
        crease_deg=24.0,
    )
    asm.add(_displace_organic(water, amp=0.0, freq=1.0, seed=1, min_z=0.0, planar_uv_scale=0.45))

    # 3. Organic Trees & Cypresses placed in open outer-bank sectors complementing source foliage
    broadleaf_spots = [
        (7.90, 4.55, 1.02, 1.08),
        (-4.50, 8.15, 1.02, 1.12),
        (-7.65, 4.95, 1.00, 1.05),
        (-7.10, -5.90, 1.02, 1.10),
        (4.85, -7.25, 1.00, 1.06),
    ]
    for ti, (tx, ty, tz, ts) in enumerate(broadleaf_spots):
        _add_organic_broadleaf(asm, ti + 1, tx, ty, tz, ts, bark, foliage)

    cypress_spots = [
        (8.95, -1.95, 1.02, 1.12),
        (-2.20, 8.75, 1.02, 1.08),
        (-9.15, -0.55, 1.00, 1.05),
        (3.45, 8.10, 1.00, 1.04),
    ]
    for ci, (cx, cy, cz, cs) in enumerate(cypress_spots):
        _add_cypress_tree(asm, ci + 1, cx, cy, cz, cs, bark, foliage_deep)

    # Low flanking greenery shrubs along the bridge approach
    for shi, (shx, shy, shz) in enumerate([(-2.35, -7.60, 1.08), (2.25, -7.55, 1.08)]):
        sh = sphere(f"bridge_shrub_{shi + 1}", r=0.45, scale=(1.2, 1.0, 0.72), at=(shx, shy, shz), material=foliage, rings=5, segs=8)
        asm.add(_displace_organic(sh, amp=0.10, freq=4.0, seed=91 + shi, min_z=0.0))

    # 4. Aligned Gatehouse Portcullis Bars, Symmetric Drawbridge Chains & Seated Pedestal Lanterns (arch x=-0.05)
    bx = -0.05
    for bi in range(4):
        gx = bx - 0.30 + bi * 0.20
        asm.add(box_beveled(f"portcullis_bar_{bi + 1}", (0.042, 0.042, 1.38), bevel=0.008, segs=1,
                            at=(gx, -4.18, 2.02), material=dark_iron))
    asm.add(box_beveled("portcullis_crossbar", (0.90, 0.055, 0.06), bevel=0.008, segs=1,
                        at=(bx, -4.18, 2.12), material=dark_iron))

    _add_bridge_beam_between(asm, "drawbridge_chain_L", (bx + 0.62, -4.38, 3.25), (bx + 0.60, -6.55, 1.40), 0.032, dark_iron)
    _add_bridge_beam_between(asm, "drawbridge_chain_R", (bx - 0.62, -4.38, 3.25), (bx - 0.60, -6.55, 1.40), 0.032, dark_iron)

    for s_tag, sx in (("L", bx + 0.94), ("R", bx - 0.94)):
        asm.add(box_beveled(f"gate_plinth_{s_tag}", (0.24, 0.24, 0.46), bevel=0.02, segs=1, at=(sx, -7.25, 0.98), material=rock_earth))
        # post span [1.14 .. 2.04] -> midpoint 1.59
        asm.add(cone(f"gate_post_{s_tag}", r_bottom=0.055, r_top=0.040, h=0.90, at=(sx, -7.25, 1.59), material=dark_iron, segs=6))
        asm.add(sphere(f"gate_lantern_{s_tag}", r=0.10, at=(sx, -7.25, 2.04), material=torch_glow, rings=6, segs=8))
        asm.add(cone(f"gate_lantern_cap_{s_tag}", r_bottom=0.14, r_top=0.02, h=0.12, at=(sx, -7.25, 2.15), material=dark_iron, segs=6))

    # 5. Keep & Outer Tower Gold Finial Spires + Keep Flagpole (cone centers at at[2])
    finial_peaks = [
        ("keep_finial_1", 1.35, 2.36, 6.26, 0.55),
        ("keep_finial_2", -1.35, 2.36, 6.26, 0.55),
        ("keep_finial_3", 1.36, 3.92, 6.26, 0.55),
        ("keep_finial_4", -1.43, 3.85, 6.26, 0.55),
        ("tower_finial_1", 4.24, -2.28, 5.05, 0.42),
        ("tower_finial_2", -4.09, -2.20, 5.05, 0.42),
        ("tower_finial_3", 4.24, 2.14, 5.07, 0.42),
        ("tower_finial_4", -4.30, 2.25, 5.07, 0.42),
    ]
    for fname, fx, fy, fz, fh in finial_peaks:
        asm.add(cone(fname, r_bottom=0.11, r_top=0.012, h=fh, at=(fx, fy, fz), material=gold, segs=8))

    # Flagpole span [5.10 .. 6.66] -> midpoint 5.88, h=1.56
    asm.add(cone("keep_flagpole", r_bottom=0.045, r_top=0.025, h=1.56, at=(0.0, 3.12, 5.88), material=forged_steel, segs=8))
    asm.add(sphere("keep_flagpole_orb", r=0.08, at=(0.0, 3.12, 6.70), material=gold, rings=6, segs=8))

    write_glb(asm, out_path)
    print(f"wrote {len(asm.parts)} game-ready castle parts to {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build crisp multi-part Castle PBR mesh.glb")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    build_castle(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
