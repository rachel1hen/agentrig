#!/usr/bin/env python3
"""Standard MCP JSON-RPC 2.0 stdio bridge for local headless Blender & AgentRig.

Provides an `mcp-for-blender`-compatible local tool interface (100% local GPU/CPU,
zero remote SaaS proxies) so any MCP-capable coding agent can inspect scenes,
execute Blender Python scripts, capture renders, run PBR/LOD baking, or auto-rig imported
meshes over standard MCP transport.

Trust model. Whoever can send a message to this bridge can make it run code, and that sender
may be an agent steered by text it read somewhere. So:

  * `execute_blender_code` runs inside an OS sandbox (`verify/sandbox_exec.py`): no network,
    no API keys or tokens in the environment, the home directory unreadable, writes confined
    to a temp directory plus the folder of the requested `out_glb`. With no working sandbox
    the call is refused unless the owner set AGENTRIG_ALLOW_UNSANDBOXED_CODE=1.
  * The AST check below is a first, cheap rejection of obviously unsafe code. It is a name
    filter and is NOT the control; do not rely on it alone.
  * Every path argument must resolve inside an allowed root: AGENTRIG_MCP_ROOT (a list
    separated like PATH), default the directory the bridge was started in.
"""

from __future__ import annotations

import ast
import json
import os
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
import sandbox_exec  # noqa: E402

MCP_PROTOCOL_VERSION = "2024-11-05"

_SAFE_BLENDER_IMPORTS = frozenset({
    "__future__", "bpy", "bmesh", "mathutils", "math", "json",
    "random", "itertools", "collections", "dataclasses", "typing", "numpy",
})
# Names that reach code execution, the filesystem or the interpreter's internals. Blocked as
# calls AND as bare references, so `f = open` or `getattr(x, 'ex' + 'ec')` is rejected too.
_FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "input", "open", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "memoryview", "__builtins__", "__loader__", "__spec__",
})
_FORBIDDEN_ATTRS = frozenset({
    "system", "popen", "Popen", "check_output", "check_call", "run_path", "run_module", "environ",
    "getenv", "putenv", "os", "_os", "sys", "_sys", "subprocess", "modules", "ctypeslib", "f2py",
    "read_text", "read_bytes", "write_text", "write_bytes", "fromfile", "tofile", "memmap",
    "load", "save", "savez", "loadtxt", "savetxt", "genfromtxt",
})


def allowed_roots() -> list[Path]:
    """Directories the bridge may read inputs from and write outputs to."""
    raw = os.environ.get("AGENTRIG_MCP_ROOT", "").strip()
    roots = [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()] if raw else []
    return roots or [Path.cwd().resolve()]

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
        "description": "Execute Blender Python code headlessly inside an OS sandbox (no network, no secrets, writes confined) and optionally export a GLB.",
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
    """First-pass rejection of obviously unsafe code. A name filter, not a sandbox: the OS
    sandbox in `sandbox_exec.run_untrusted` is what actually confines the code."""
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
            if isinstance(fn, ast.Name) and fn.id in _FORBIDDEN_NAMES:
                return False, f"blocked unsafe call `{fn.id}()`"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES or (node.id.startswith("__") and node.id != "__name__"):
                return False, f"blocked unsafe name `{node.id}`"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                return False, f"blocked unsafe `.{node.attr}`"
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"blocked dunder attribute `.{node.attr}`"
    return True, "ok"


def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one MCP tool call locally and return a structured result payload."""
    args = arguments or {}
    roots = allowed_roots()
    try:
        for key in ("filepath", "in_mesh", "out_glb", "bvh_path"):
            if args.get(key):
                args = dict(args, **{key: str(sandbox_exec.confine(str(args[key]), roots))})
    except PermissionError as e:
        return {"ok": False, "error": str(e)}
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
            workdir = Path(td).resolve()
            script = workdir / "mcp_script.py"
            body = code
            write_paths: list[Path] = []
            if args.get("out_glb"):
                out_p = Path(str(args["out_glb"]))          # already confined to the allowed roots
                write_paths.append(out_p.parent)
                body += f"\nimport bpy\nbpy.ops.export_scene.gltf(filepath={str(out_p)!r}, export_format='GLB', export_yup=True)\n"
            script.write_text(body, encoding="utf-8")
            try:
                proc, sandbox_kind = sandbox_exec.run_untrusted(
                    [blender_bin, "--background", "--factory-startup", "--python", str(script)],
                    workdir, timeout=180,
                    read_paths=[Path(blender_bin).resolve().parent, *roots], write_paths=write_paths,
                )
            except sandbox_exec.SandboxUnavailable as e:
                return {"ok": False, "error": str(e)}
            except subprocess.TimeoutExpired:
                return {"ok": False, "error": "blender timed out after 180s"}
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "sandbox": sandbox_kind,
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
