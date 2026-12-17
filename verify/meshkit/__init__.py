"""AgentRig pure-Python + NumPy 3D geometry sculptor & PBR texture bakery.

Builds game-ready multi-part `.glb` meshes in BoneDry's canonical RH Z-up meters
(+X forward, +Y left, +Z up) with crease-aware normals, UVs (`TEXCOORD_0`), and
embedded procedural PNG PBR textures (`baseColor`, `metallicRoughness`, `normal`).

Designed so any AI agent can author rich, curved, beveled, sculpted 3D game
assets without needing Rust changes or hand-placing raw primitives, then feed
them into `bonedry` via `load("mesh.glb") | skeleton(...) | bind_skin(...)`
and graft UVs/textures back post-export via `verify/glb_graft.py`.
"""

from .geom import (
    BIPED_BONES,
    QUADRUPED_BONES,
    AssemblyBuilder,
    MeshPart,
    box_beveled,
    cone,
    extrude_poly,
    lathe,
    loft,
    mirror_y,
    sphere,
    subdivide_loop,
    taubin_smooth,
    torus,
)
from .glb_io import compute_tangents, load_glb, write_glb
from .textures import (
    PbrMaterial,
    bake_material,
    encode_rgba_png,
    list_presets,
    sharpen_albedo_and_derive_normal,
)

__all__ = [
    "BIPED_BONES",
    "QUADRUPED_BONES",
    "AssemblyBuilder",
    "MeshPart",
    "PbrMaterial",
    "bake_material",
    "box_beveled",
    "compute_tangents",
    "cone",
    "encode_rgba_png",
    "extrude_poly",
    "lathe",
    "list_presets",
    "load_glb",
    "loft",
    "mirror_y",
    "sharpen_albedo_and_derive_normal",
    "sphere",
    "subdivide_loop",
    "taubin_smooth",
    "torus",
    "write_glb",
]
