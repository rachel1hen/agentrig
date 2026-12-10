"""Give our exports the look the engine's DSL cannot express.

The base repo's DSL exposes `color=(r,g,b)` on parts and nothing else: no
roughness, no metallic, no emissive. Every authored part therefore exports as
`default_alloy` at metallicFactor 0.35 — which is why the knight's steel reads
as steel but its *cloth and skin* also read as brushed metal, and why a flat,
modern palette is impossible from the recipe alone.

This is the piece the fork is missing, and it lives entirely in our layer: it
rewrites the materials of an exported .glb after the engine has written it,
keyed by material name, without touching the engine or the geometry. Meshes,
skins, joints, animation and every other channel are copied through untouched.

    python verify/glb_materials.py --glb out/biped_v2/biped.glb [--in-place] \
        [--report out/biped_v2/materials.json]

Styles are declared in verify/materials.yml. The default is `modern_flat`:
matte, low-metal, slightly desaturated — the treatment that lets a curated
palette read as deliberate art direction rather than as coloured plastic.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

DEFAULT_STYLE = "modern_flat"
MATERIALS_YML = Path(__file__).resolve().parent / "materials.yml"

# Fallback table when PyYAML is unavailable or materials.yml is absent; kept in
# sync with verify/materials.yml.
STYLES = {
    "modern_flat": {
        "metallic": 0.0,
        "roughness": 0.92,
        "desaturate": 0.18,
        "note": "matte, low-metal, slightly desaturated — art direction with class overrides",
        "classes": [
            {"name": "precious_metal", "match": ["gold", "crest", "crown", "brass", "bronze", "trim",
                                                  "buckle", "couter", "poleyn", "knuckle", "rivet", "plate_ridge", "tabard_hem"],
             "metallic": 0.90, "roughness": 0.24, "desaturate": 0.04},
            {"name": "forged_metal", "match": ["steel", "iron", "metal", "blade", "sword", "greatsword",
                                                "axe", "helmet", "pauldron", "armor", "shield", "hilt", "guard",
                                                "plate", "fauld", "mail", "rerebrace", "vambrace", "gauntlet",
                                                "cuisse", "greave", "sabaton", "visor", "bevor", "gorget", "stirrup"],
             "metallic": 0.85, "roughness": 0.28, "desaturate": 0.05},
            {"name": "leather_wood", "match": ["leather", "jerkin", "boot", "foot", "saddle", "pommel",
                                                "cantle", "handle", "shaft", "wood", "hoof", "shin", "strap",
                                                "belt", "cuff", "bridle", "girth", "crupper", "rein", "muzzle"],
             "metallic": 0.0, "roughness": 0.76, "desaturate": 0.12},
            {"name": "cloth_hair", "match": ["cloth", "cape", "hair", "mane", "tuft", "blanket", "banner", "skirt", "tabard", "plume"],
             "metallic": 0.0, "roughness": 0.94, "desaturate": 0.10},
        ],
    },
    "polished_ceramic": {
        "metallic": 0.0,
        "roughness": 0.28,
        "desaturate": 0.10,
        "note": "glazed and saturated — the same palette, toy-like",
        "classes": [],
    },
    "engine_default": {
        "metallic": None,
        "roughness": None,
        "desaturate": 0.0,
        "note": "leave exactly as the engine wrote it",
        "classes": [],
    },
}

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A


def _load_styles() -> dict:
    if MATERIALS_YML.exists():
        try:
            import yaml
            raw = yaml.safe_load(MATERIALS_YML.read_text(encoding="utf-8")) or {}
            if isinstance(raw.get("styles"), dict) and raw["styles"]:
                return raw["styles"]
        except Exception:  # noqa: BLE001 — fall back to built-in table
            pass
    return STYLES


def _luminance(r: float, g: float, b: float) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _apply(base: list[float], style: dict) -> list[float]:
    r, g, b = base[0], base[1], base[2]
    if style.get("desaturate"):
        lum = _luminance(r, g, b)
        k = style["desaturate"]
        r, g, b = r * (1 - k) + lum * k, g * (1 - k) + lum * k, b * (1 - k) + lum * k
    return [max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b))] + base[3:]


def read_glb(path: Path) -> tuple[dict, bytes]:
    """Return (json_chunk, raw_glb_bytes) from a .glb container."""
    data = path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"{path} is not a glb (magic {data[:4]!r})")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != CHUNK_JSON:
        raise ValueError(f"{path} first chunk is not JSON")
    json_bytes = data[20:20 + json_len]
    return json.loads(json_bytes.decode("utf-8")), data


def write_glb(path: Path, doc: dict, original: bytes, json_len_old: int) -> None:
    """Write a glb whose JSON chunk may have changed length, preserving all trailing chunks."""
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - len(json_bytes) % 4) % 4
    json_bytes += b" " * json_pad
    pad_old = (4 - (json_len_old % 4)) % 4
    tail_start = 20 + json_len_old + pad_old
    tail = original[tail_start:]
    total_len = 12 + 8 + len(json_bytes) + len(tail)
    out = bytearray()
    out += b"glTF"
    out += struct.pack("<II", 2, total_len)
    out += struct.pack("<I", len(json_bytes))
    out += b"JSON"
    out += json_bytes
    out += tail
    path.write_bytes(bytes(out))


def _material_owners(doc: dict) -> dict[int, list[str]]:
    """Map material index -> owning mesh names so default_alloy materials classify accurately."""
    owners: dict[int, list[str]] = {}
    for mesh in doc.get("meshes") or []:
        mname = str(mesh.get("name") or "")
        for prim in mesh.get("primitives") or []:
            mi = prim.get("material")
            if isinstance(mi, int) and mname:
                owners.setdefault(mi, []).append(mname)
    return owners


def _rule_for(mat_name: str, owner_names: list[str], style: dict) -> tuple[dict, str]:
    tokens = [mat_name.lower()] + [o.lower() for o in owner_names]
    for cls in style.get("classes") or []:
        patterns = [str(p).lower() for p in (cls.get("match") or [])]
        if any(pat in tok for tok in tokens for pat in patterns):
            return cls, str(cls.get("name") or "override")
    return style, "base"


def treat(path: Path, style_name: str = DEFAULT_STYLE, *, report: Path | None = None) -> dict:
    styles = _load_styles()
    style = styles[style_name]
    doc, original = read_glb(path)
    materials = doc.get("materials") or []
    owners = _material_owners(doc)
    changed = []
    dirty = False
    classes_used: dict[str, int] = {}
    for idx, mat in enumerate(materials):
        mat_name = str(mat.get("name") or "")
        owner_names = owners.get(idx, [])
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr or "metallicRoughnessTexture" in pbr or "normalTexture" in mat:
            classes_used["textured"] = classes_used.get("textured", 0) + 1
            continue
        rule, cls_name = _rule_for(mat_name, owner_names, style)
        classes_used[cls_name] = classes_used.get(cls_name, 0) + 1
        if mat_name == "default_alloy" and len(owner_names) == 1:
            mat["name"] = f"{owner_names[0]}_mat"
            dirty = True
        before = list(pbr.get("baseColorFactor", [1, 1, 1, 1]))
        after = _apply(before, rule)
        if after != before:
            pbr["baseColorFactor"] = after
            changed.append(mat.get("name", "?"))
            dirty = True
        if rule.get("metallic") is not None and pbr.get("metallicFactor") != rule["metallic"]:
            pbr["metallicFactor"] = rule["metallic"]
            dirty = True
        if rule.get("roughness") is not None and pbr.get("roughnessFactor") != rule["roughness"]:
            pbr["roughnessFactor"] = rule["roughness"]
            dirty = True
    summary = {
        "file": path.name,
        "style": style_name,
        "materials": len(materials),
        "recoloured": len(changed),
        "metallicFactor": style.get("metallic"),
        "roughnessFactor": style.get("roughness"),
        "classes": classes_used,
        "names": [m.get("name") for m in materials],
    }
    if dirty:
        json_len_old = struct.unpack_from("<I", original, 12)[0]
        write_glb(path, doc, original, json_len_old)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def treat_export(outs: list[Path], style_name: str = DEFAULT_STYLE) -> list[dict]:
    """Apply the treatment to every glb in an export set, never fatally.

    The engine's material model is engine-set, so this is where our look comes
    from. A failure here must not take down the gate: a badly-formed glb would
    fail the structural validator immediately afterwards anyway, and losing the
    whole verdict to a cosmetic step would be the wrong trade.
    """
    summaries = []
    for o in outs:
        if o.suffix.lower() != ".glb" or not o.exists():
            continue
        try:
            summaries.append(treat(o, style_name))
        except Exception as e:  # noqa: BLE001 — cosmetic step, structural gate decides
            summaries.append({"file": o.name, "style": style_name,
                              "error": f"{type(e).__name__}: {e}"[:200]})
    return summaries


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Apply our material treatment to an exported glb.")
    ap.add_argument("--glb", action="append", required=True)
    ap.add_argument("--style", default=DEFAULT_STYLE, choices=sorted(STYLES))
    ap.add_argument("--report")
    args = ap.parse_args(argv)

    summaries = []
    for f in args.glb:
        p = Path(f)
        if not p.exists():
            print(f"skip {p} (not found)")
            continue
        s = treat(p, args.style)
        summaries.append(s)
        print(f"{p}: {s['materials']} materials, {s['recoloured']} recoloured "
              f"({args.style}: metallic={s['metallicFactor']}, roughness={s['roughnessFactor']})")
    if args.report:
        Path(args.report).write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))