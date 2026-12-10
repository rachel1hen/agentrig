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

# Declared here rather than in a yml so the module works standalone; the same
# table is mirrored into verify/materials.yml for editing without code.
STYLES = {
    "modern_flat": {
        "metallic": 0.0,
        "roughness": 0.92,
        "desaturate": 0.18,
        "note": "matte, low-metal, slightly desaturated — art direction over surface detail",
    },
    "polished_ceramic": {
        "metallic": 0.0,
        "roughness": 0.28,
        "desaturate": 0.10,
        "note": "glazed and saturated — the same palette, toy-like",
    },
    "engine_default": {
        "metallic": None,
        "roughness": None,
        "desaturate": 0.0,
        "note": "leave exactly as the engine wrote it",
    },
}

GLB_MAGIC = 0x46546C67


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
    """Return (json_chunk, all_other_bytes_concat) from a .glb container."""
    data = path.read_bytes()
    if data[:4] != b"glTF":
        raise ValueError(f"{path} is not a glb (magic {data[:4]!r})")
    json_len = struct.unpack("<I", data[12:16])[0]
    json_bytes = data[20:20 + json_len]
    return json.loads(json_bytes.decode("utf-8")), data


def write_glb(path: Path, doc: dict, original: bytes, json_len_old: int) -> None:
    """Write a glb whose JSON chunk may have changed length.

    The BIN chunk is copied whole — its 8-byte header included — by byte range
    from the original, so only the JSON chunk can move. The range therefore
    starts at the *chunk header*, not at its data.
    """
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - len(json_bytes) % 4) % 4
    json_bytes += b" " * json_pad
    bin_start = 20 + json_len_old          # the BIN chunk's own 8-byte header
    bin_end = len(original)
    out = bytearray()
    out += b"glTF"
    out += struct.pack("<II", 2, 12 + 8 + len(json_bytes) + (bin_end - bin_start))
    out += struct.pack("<I", len(json_bytes))
    out += b"JSON"
    out += json_bytes
    out += original[bin_start:bin_end]
    path.write_bytes(bytes(out))


def treat(path: Path, style_name: str = DEFAULT_STYLE, *, report: Path | None = None) -> dict:
    style = STYLES[style_name]
    doc, original = read_glb(path)
    materials = doc.get("materials") or []
    changed = []
    for mat in materials:
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        before = list(pbr.get("baseColorFactor", [1, 1, 1, 1]))
        after = _apply(before, style)
        if after != before:
            pbr["baseColorFactor"] = after
            changed.append(mat.get("name", "?"))
        if style.get("metallic") is not None:
            pbr["metallicFactor"] = style["metallic"]
        if style.get("roughness") is not None:
            pbr["roughnessFactor"] = style["roughness"]
    summary = {
        "file": path.name,
        "style": style_name,
        "materials": len(materials),
        "recoloured": len(changed),
        "metallicFactor": style.get("metallic"),
        "roughnessFactor": style.get("roughness"),
        "names": [m.get("name") for m in materials],
    }
    if changed or style.get("metallic") is not None:
        json_len_old = struct.unpack("<I", original[12:16])[0]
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