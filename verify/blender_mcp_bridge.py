#!/usr/bin/env python3
"""Standard MCP JSON-RPC 2.0 stdio bridge for local headless Blender & AgentRig.

Provides an `mcp-for-blender`-compatible local tool interface (100% local GPU/CPU,
zero remote SaaS proxies) so any MCP-capable coding agent can inspect scenes,
execute AST-sandboxed Blender Python scripts, capture renders, run PBR/LOD baking,
or auto-rig imported meshes over standard MCP transport.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "improve"))

import blender_asset_pipeline as bap  # noqa: E402
import local_gen3d  # noqa: E402

MCP_PROTOCOL_VERSION = "2024-11-05"

_SAFE_BLENDER_IMPORTS = frozenset({
    "__future__", "bpy", "bmesh", "mathutils", "math", "json", "pathlib",
    "random", "itertools", "collections", "dataclasses", "typing", "numpy",
})
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "breakpoint", "input"})

TOOLS: list[dict[str, Any]] = [
    {
        "name": "detect_local_compute",
        "description": "Probe local GPU (CUDA/MPS) vs CPU capabilities, Blender, Khronos validator, and local open-weight 3D models.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_scene_info",
        "description": "Inspect a local GLB/OBJ/FBX scene in headless Blender (meshes, triangles, bounds, UVs, armatures).",
        "inputSchema": {
            "type": "object",
            "properties": {"filepath": {"type": "string"}},
            "required": ["filepath"],
        },
    },
    {
        "name": "execute_blender_code",
        "description": "Execute AST-sandboxed Blender Python code headlessly and optionally export a GLB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "out_glb": {"type": "string"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "process_asset_pbr_lod",
        "description": "Run local headless Blender Smart UV unwrap, optional Cycles PBR bake, LOD0-LOD2 decimation, and triangle-budget enforcement.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "in_mesh": {"type": "string"},
                "out_glb": {"type": "string"},
                "tri_budget": {"type": "integer", "default": 12000},
                "lods": {"type": "boolean", "default": True},
                "bake_pbr": {"type": "boolean", "default": False},
            },
            "required": ["in_mesh", "out_glb"],
        },
    },
    {
        "name": "auto_rig_mesh",
        "description": "Locally auto-fit a Mixamo-compatible humanoid or quadruped Blender armature + skin weights onto an unrigged mesh.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "in_mesh": {"type": "string"},
                "out_glb": {"type": "string"},
                "archetype": {"type": "string", "enum": ["auto", "humanoid", "quadruped"], "default": "auto"},
                "bvh_path": {"type": "string"},
            },
            "required": ["in_mesh", "out_glb"],
        },
    },
]


def validate_blender_code_ast(code: str) -> tuple[bool, str]:
    """AST sandbox for MCP-submitted Blender Python code (blocks shell/network/fs abuse)."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError as e:
        return False, f"syntax error: {e.msg} (line {e.lineno})"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = (alias.name or "").split(".", 1)[0]
                if root_mod not in _SAFE_BLENDER_IMPORTS:
                    return False, f"blocked unsafe import `{alias.name}`"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".", 1)[0]
            if root_mod and root_mod not in _SAFE_BLENDER_IMPORTS:
                return False, f"blocked unsafe import-from `{node.module}`"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _FORBIDDEN_CALLS:
                return False, f"blocked unsafe call `{fn.id}()`"
            if isinstance(fn, ast.Attribute) and fn.attr in ("system", "popen", "Popen", "check_output", "check_call"):
                return False, f"blocked unsafe `.{fn.attr}()`"
    return True, "ok"


def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one MCP tool call locally and return a structured result payload."""
    args = arguments or {}
    if name == "detect_local_compute":
        return {"ok": True, "result": local_gen3d.detect_local_compute().to_dict()}

    if name == "get_scene_info":
        fp = Path(str(args.get("filepath") or ""))
        if not fp.is_file():
            return {"ok": False, "error": f"file not found: {fp}"}
        with tempfile.TemporaryDirectory() as td:
            res = bap.run_blender_asset_pipeline(
                fp, Path(td) / "inspect.glb", generate_lods=False, bake_pbr=False, auto_rig="none",
            )
            return {"ok": res.get("status") == "PASS", "result": res}

    if name == "execute_blender_code":
        code = str(args.get("code") or "")
        safe, reason = validate_blender_code_ast(code)
        if not safe:
            return {"ok": False, "error": f"sandbox rejected code: {reason}"}
        blender_bin = bap.find_blender_bin()
        if not blender_bin:
            return {"ok": False, "error": "blender binary not installed"}
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "mcp_script.py"
            body = code
            if args.get("out_glb"):
                out_p = Path(str(args["out_glb"])).resolve()
                body += f"\nimport bpy\nbpy.ops.export_scene.gltf(filepath={str(out_p)!r}, export_format='GLB', export_yup=True)\n"
            script.write_text(body, encoding="utf-8")
            proc = subprocess.run(
                [blender_bin, "--background", "--factory-startup", "--python", str(script)],
                capture_output=True, text=True, timeout=180, check=False,
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout[-1500:],
                "stderr": proc.stderr[-1500:],
            }

    if name == "process_asset_pbr_lod":
        prof = local_gen3d.detect_local_compute()
        res = bap.run_blender_asset_pipeline(
            Path(str(args["in_mesh"])),
            Path(str(args["out_glb"])),
            tri_budget=int(args.get("tri_budget", 12000)),
            generate_lods=bool(args.get("lods", True)),
            bake_pbr=bool(args.get("bake_pbr", False)),
            device=prof.device,
        )
        return {"ok": res.get("status") == "PASS", "result": res}

    if name == "auto_rig_mesh":
        prof = local_gen3d.detect_local_compute()
        bvh = Path(str(args["bvh_path"])) if args.get("bvh_path") else None
        res = bap.run_blender_asset_pipeline(
            Path(str(args["in_mesh"])),
            Path(str(args["out_glb"])),
            generate_lods=False,
            bake_pbr=False,
            auto_rig=str(args.get("archetype") or "auto"),
            bvh_path=bvh,
            device=prof.device,
        )
        return {"ok": res.get("status") == "PASS", "result": res}

    return {"ok": False, "error": f"unknown tool: {name}"}


def handle_jsonrpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one MCP JSON-RPC 2.0 request dict and return response dict (or None for notifications)."""
    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "agentrig-blender-mcp", "version": "1.0.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        out = dispatch_tool(tname, targs)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                "isError": not bool(out.get("ok")),
            },
        }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    for line in sys.stdin:
        s = line.strip()
        if not s:
            continue
        try:
            msg = json.loads(s)
        except json.JSONDecodeError as e:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    if "--list-tools" in sys.argv:
        print(json.dumps({"tools": TOOLS}, indent=2))
        sys.exit(0)
    sys.exit(serve_stdio())
