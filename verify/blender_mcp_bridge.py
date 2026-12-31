#!/usr/bin/env python3
"""Standard MCP JSON-RPC 2.0 stdio bridge for AgentRig's self-evolving 3D skill & local Blender.

Provides an `mcp-for-blender`-compatible local tool interface (100% local GPU/CPU,
zero remote SaaS proxies) PLUS self-evolving 3D skill tools so any MCP client
(Claude Code, Cursor, CI) can:
  1. Generate 3D assets from a reference image (with skill-tuned TripoSR/neural settings)
     and automatically distill the resulting mesh bounds, vertical Z-slice silhouette envelope,
     and PBR palette into `skills/state.yml` + `SKILL.md` (`distill_asset_to_skill`).
  2. Query learned 3D morphological & material priors (`query_learned_skill`) and synthesize
     new grounded procedural 3D assets (`scaffold_3d_asset`) directly from the evolved skill
     when NO reference image is supplied.
  3. Inspect scenes, run sandboxed Blender Python, bake PBR/LODs, and auto-rig meshes.

Trust model. Whoever can send a message to this bridge can make it run code, and that sender
may be an agent steered by text it read somewhere. So:

  * `execute_blender_code` runs inside an OS sandbox (`verify/sandbox_exec.py`): no network,
    no API keys or tokens in the environment, the home directory unreadable, writes confined
    to a temp directory plus the folder of the requested `out_glb`. With no working sandbox
    the call is refused unless the owner set AGENTRIG_ALLOW_UNSANDBOXED_CODE=1.
  * The AST check below is a first, cheap rejection of obviously unsafe code. It is a name
    filter and is NOT the control; do not rely on it alone.
  * Every explicit path argument must resolve inside an allowed root: AGENTRIG_MCP_ROOT (a list
    separated like PATH), default the directory the bridge was started in.
"""

from __future__ import annotations

import ast
import json
import os
import re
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
import skill_3d_memory  # noqa: E402
import skill_state  # noqa: E402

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
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "query_learned_skill",
        "description": "Retrieve evolved 3D morphological priors (metric bounds, vertical Z-slice silhouette envelope, PBR palette, and TripoSR tuning) from skills/state.yml for any asset prompt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "archetype": {"type": "string"},
                "brief": {"type": "string"},
                "state_path": {"type": "string"},
                "top_k": {"type": "integer", "default": 3},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "distill_asset_to_skill",
        "description": "Extract real 3D silhouette Z-slices, metric bounds, PBR swatches, and neural profile directly from a GLB and evolve skills/state.yml (+ optionally SKILL.md).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "glb_path": {"type": "string"},
                "name": {"type": "string"},
                "archetype": {"type": "string"},
                "brief": {"type": "string"},
                "score": {"type": "number", "default": 85.0},
                "backend": {"type": "string", "default": "triposr"},
                "foreground_ratio": {"type": "number"},
                "mc_resolution": {"type": "integer"},
                "state_path": {"type": "string"},
                "sync_skill_doc": {"type": "boolean", "default": False},
            },
            "required": ["glb_path", "name"],
        },
    },
    {
        "name": "scaffold_3d_asset",
        "description": "Generate a 3D asset via reference image (skill-tuned TripoSR/Gen3D -> auto-distill back into skill) OR synthesize from learned 3D skill priors when no reference image is given.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "name": {"type": "string"},
                "reference_image": {"type": "string"},
                "out_dir": {"type": "string"},
                "archetype": {"type": "string"},
                "tri_budget": {"type": "integer", "default": 8000},
                "state_path": {"type": "string"},
                "prefer_skill_synthesis": {"type": "boolean", "default": True},
                "distill_on_success": {"type": "boolean", "default": True},
                "sync_skill_doc": {"type": "boolean", "default": False},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "get_scene_info",
        "description": "Inspect a local mesh/GLB scene (meshes, triangles, UV coverage, materials, bounding box).",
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


def _find_kit_bin() -> Path | None:
    for cand in (
        os.environ.get("AGENTRIG_KIT_BIN", ""),
        str(ROOT / "kit" / "target" / "release" / "agentrig-kit"),
        str(ROOT / "kit" / "target" / "debug" / "agentrig-kit"),
    ):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _derive_asset_name(prompt: str, explicit_name: str = "") -> str:
    if explicit_name.strip():
        return explicit_name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9\s_-]+", " ", prompt or "").strip()
    words = [w for w in cleaned.split() if w.lower() not in {"a", "an", "the", "3d", "model", "asset", "with", "of"}]
    return " ".join(words[:4]).title() or "Asset"


def _default_state_path() -> Path:
    cand = os.environ.get("AGENTRIG_MCP_STATE_PATH", "").strip()
    if cand:
        return Path(cand).expanduser().resolve()
    return (ROOT / "skills" / "state.yml").resolve()


_VALID_SKILL_ARCHETYPES = frozenset({
    "biped", "quadruped", "creature", "tree", "vehicle", "prop_creature", "architecture", "rigid", "auto", "humanoid",
})
_ARCHETYPE_ALIASES = {
    "character": "biped",
    "person": "biped",
    "hero": "biped",
    "animal": "quadruped",
    "beast": "quadruped",
    "car": "vehicle",
    "botanical": "tree",
    "plant": "tree",
    "bust": "prop_creature",
    "head": "prop_creature",
    "prop": "prop_creature",
}


def _coerce_bool(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return val


def _normalize_small_model_args(name: str, raw_args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str | None]:
    """Defensively normalize common <8B parameter aliases & scalar coercions."""
    args = dict(raw_args or {})
    repaired: list[str] = []

    if name in ("query_learned_skill", "scaffold_3d_asset"):
        if not str(args.get("prompt") or "").strip():
            for alias in ("subject", "concept", "query", "description", "title"):
                if str(args.get(alias) or "").strip():
                    args["prompt"] = str(args[alias]).strip()
                    repaired.append(f"{alias}->prompt")
                    break
            else:
                if name == "query_learned_skill" and str(args.get("name") or "").strip():
                    args["prompt"] = str(args["name"]).strip()
                    repaired.append("name->prompt")
        if not str(args.get("reference_image") or "").strip():
            for alias in ("image", "image_path", "ref_image", "ref"):
                if str(args.get(alias) or "").strip():
                    args["reference_image"] = str(args[alias]).strip()
                    repaired.append(f"{alias}->reference_image")
                    break
        if "tri_budget" in args and isinstance(args["tri_budget"], str):
            args["tri_budget"] = local_gen3d.parse_tri_budget(args["tri_budget"], default=8000)
            repaired.append("str->tri_budget")
    elif name == "distill_asset_to_skill":
        if not str(args.get("glb_path") or "").strip():
            for alias in ("glb", "path", "filepath", "mesh"):
                if str(args.get(alias) or "").strip():
                    args["glb_path"] = str(args[alias]).strip()
                    repaired.append(f"{alias}->glb_path")
                    break
        if not str(args.get("name") or "").strip():
            for alias in ("subject", "prompt", "title"):
                if str(args.get(alias) or "").strip():
                    args["name"] = str(args[alias]).strip()
                    repaired.append(f"{alias}->name")
                    break

    for bk in ("prefer_skill_synthesis", "distill_on_success", "sync_skill_doc", "lods", "bake_pbr"):
        if bk in args and isinstance(args[bk], str):
            args[bk] = _coerce_bool(args[bk])
            repaired.append(f"str->{bk}")

    if "archetype" in args and str(args.get("archetype") or "").strip():
        arch_raw = str(args["archetype"]).strip().lower()
        if arch_raw in _ARCHETYPE_ALIASES:
            args["archetype"] = _ARCHETYPE_ALIASES[arch_raw]
            repaired.append(f"archetype:{arch_raw}->{args['archetype']}")
        elif arch_raw not in _VALID_SKILL_ARCHETYPES:
            return args, repaired, (
                f"invalid archetype '{args['archetype']}' — valid options: "
                "biped, quadruped, creature, tree, vehicle, prop_creature"
            )
        else:
            args["archetype"] = arch_raw

    return args, repaired, None


def get_tools_with_evolved_hints(state: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return MCP tool list enriched with compact auto-tuned <8B usage hints."""
    st = state
    if st is None:
        st_p = _default_state_path()
        st = skill_state.load(st_p) if st_p.is_file() else None
    out: list[dict[str, Any]] = []
    for tool in TOOLS:
        tcopy = json.loads(json.dumps(tool))
        tip = skill_state.format_mcp_tool_hint(st, tcopy["name"])
        if tip:
            tcopy["description"] = tcopy["description"].rstrip() + tip
        out.append(tcopy)
    return out


def _record_telemetry_if_enabled(
    tool_name: str,
    args: dict[str, Any],
    res: dict[str, Any],
    repaired: list[str],
    explicit_tel_path: str | None = None,
) -> dict[str, Any]:
    tel_target: Path | None = None
    if explicit_tel_path:
        tel_target = Path(explicit_tel_path)
    elif os.environ.get("AGENTRIG_MCP_TELEMETRY", "").strip() == "1":
        tel_target = Path(str(args["state_path"])) if args.get("state_path") else _default_state_path()
    if tel_target is None:
        return res
    try:
        st = skill_state.load(tel_target) if tel_target.is_file() else json.loads(json.dumps(skill_state.DEFAULT))
        skill_state.record_mcp_tool_outcome(
            st,
            tool_name,
            args,
            ok=bool(res.get("ok")),
            error_msg=str(res.get("error") or ""),
            repaired_aliases=repaired,
        )
        skill_state.save(tel_target, st)
        if not res.get("ok") and not res.get("hint"):
            _, hint = skill_state._classify_mcp_error(str(res.get("error") or ""))
            res["hint"] = hint
    except Exception:  # noqa: BLE001
        pass
    return res


def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one MCP tool call locally and return a structured result payload."""
    args, repaired, norm_err = _normalize_small_model_args(name, dict(arguments or {}))
    roots = allowed_roots()
    explicit_tel = str(args.get("telemetry_path") or "").strip() or None
    try:
        for key in ("filepath", "in_mesh", "out_glb", "bvh_path", "glb_path", "state_path", "out_dir", "telemetry_path"):
            if args.get(key):
                args[key] = str(sandbox_exec.confine(str(args[key]), roots))
        if explicit_tel and args.get("telemetry_path"):
            explicit_tel = str(args["telemetry_path"])
        ref_val = str(args.get("reference_image") or "").strip()
        if ref_val and not ref_val.startswith(("http://", "https://")):
            args["reference_image"] = str(sandbox_exec.confine(ref_val, roots))
    except PermissionError as e:
        out = {"ok": False, "error": str(e)}
        return _record_telemetry_if_enabled(name, args, out, repaired, explicit_tel)

    if norm_err:
        out = {
            "ok": False,
            "error": norm_err,
            "hint": "Use a valid archetype (biped|quadruped|creature|tree|vehicle|prop_creature).",
        }
        return _record_telemetry_if_enabled(name, args, out, repaired, explicit_tel)

    res = _dispatch_tool_core(name, args, roots)
    if repaired and isinstance(res, dict) and res.get("ok") and isinstance(res.get("result"), dict):
        res["result"]["normalized_args"] = repaired
    return _record_telemetry_if_enabled(name, args, res, repaired, explicit_tel)


def _dispatch_tool_core(name: str, args: dict[str, Any], roots: list[Path]) -> dict[str, Any]:

    if name == "detect_local_compute":
        return {"ok": True, "result": local_gen3d.detect_local_compute().to_dict()}

    if name == "query_learned_skill":
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return {"ok": False, "error": "prompt is required"}
        st_path = Path(str(args["state_path"])) if args.get("state_path") else _default_state_path()
        state = skill_state.load(st_path) if st_path.is_file() else dict(skill_state.DEFAULT)
        res = skill_3d_memory.query_learned_3d_priors(
            state,
            prompt,
            archetype=str(args.get("archetype") or ""),
            brief=str(args.get("brief") or prompt),
            top_k=int(args.get("top_k") or 3),
            repo_root=ROOT,
        )
        res["state_path"] = str(st_path)
        res["learned_prior_count"] = len(state.get("learned_3d_priors") or {})
        return {"ok": True, "result": res}

    if name == "distill_asset_to_skill":
        glb_p = Path(str(args.get("glb_path") or ""))
        if not glb_p.is_file():
            return {"ok": False, "error": f"glb_path not found: {glb_p}"}
        asset_name = str(args.get("name") or "").strip()
        if not asset_name:
            return {"ok": False, "error": "name is required"}
        st_path = Path(str(args["state_path"])) if args.get("state_path") else _default_state_path()
        state = skill_state.load(st_path) if st_path.is_file() else dict(skill_state.DEFAULT)
        prior = skill_state.record_neural_asset_knowledge(
            state,
            glb_path=glb_p,
            name=asset_name,
            archetype=str(args.get("archetype") or ""),
            brief=str(args.get("brief") or ""),
            score=float(args.get("score") or 85.0),
            neural_meta={
                "backend": str(args.get("backend") or "triposr"),
                "foreground_ratio": args.get("foreground_ratio"),
                "mc_resolution": args.get("mc_resolution"),
            },
        )
        skill_state.save(st_path, state)
        synced = False
        if bool(args.get("sync_skill_doc", False)):
            synced = bool(skill_state.sync_skill_doc(state, repo_root=ROOT))
        return {
            "ok": True,
            "result": {
                "prior": prior,
                "total_priors": len(state.get("learned_3d_priors") or {}),
                "state_path": str(st_path),
                "skill_doc_synced": synced,
            },
        }

    if name == "scaffold_3d_asset":
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return {"ok": False, "error": "prompt is required"}
        asset_name = _derive_asset_name(prompt, str(args.get("name") or ""))
        slug = skill_3d_memory._slugify(asset_name)
        arch_hint = str(args.get("archetype") or "").strip().lower()
        tri_budget = max(500, int(args.get("tri_budget") or 8000))
        st_path = Path(str(args["state_path"])) if args.get("state_path") else _default_state_path()
        state = skill_state.load(st_path) if st_path.is_file() else dict(skill_state.DEFAULT)

        out_dir = Path(str(args["out_dir"])) if args.get("out_dir") else (roots[0] / "out" / slug)
        out_dir.mkdir(parents=True, exist_ok=True)

        ref_arg = str(args.get("reference_image") or "").strip() or None
        prior_match = skill_3d_memory.query_learned_3d_priors(
            state, asset_name, archetype=arch_hint, brief=prompt, repo_root=ROOT,
        )
        rec_neural = dict(prior_match.get("recommended_neural_profile") or {})

        # Path 1: Reference image provided -> tune local neural generator using learned skill profile & distill back!
        if ref_arg is not None:
            raw_glb = out_dir / "build" / "local_gen3d_raw.glb"
            raw_glb.parent.mkdir(parents=True, exist_ok=True)
            ar3w_sidecar = (st_path.parent / "ar3w_weights.json") if args.get("state_path") else (ROOT / "skills" / "ar3w_weights.json")
            gen_res = local_gen3d.generate_local_mesh(
                prompt=prompt,
                out_glb=raw_glb,
                reference_image=ref_arg,
                poly_budget=max(tri_budget, 85000),
                mc_resolution=rec_neural.get("mc_resolution"),
                foreground_ratio=rec_neural.get("foreground_ratio"),
                archetype=arch_hint or skill_3d_memory._infer_archetype(asset_name, prompt),
                weights_path=ar3w_sidecar if ar3w_sidecar.is_file() else (ROOT / "skills" / "ar3w_weights.json"),
                evolve_weights=ar3w_sidecar if (args.get("state_path") or bool(args.get("evolve_weights", False))) else None,
            )
            if gen_res.ok and not gen_res.fallback_to_procedural and raw_glb.is_file():
                final_glb = out_dir / "assets" / "neural_full.glb"
                final_glb.parent.mkdir(parents=True, exist_ok=True)
                try:
                    import hybrid_front as hf_mod
                    hf_mod.prepare_neural_full_glb(
                        raw_glb,
                        final_glb,
                        bake_size=1024,
                        source_backend=str(gen_res.backend_used or ""),
                        ref_image=local_gen3d.resolve_reference_image(ref_arg),
                    )
                except Exception:  # noqa: BLE001
                    final_glb.write_bytes(raw_glb.read_bytes())
                prior = None
                if bool(args.get("distill_on_success", True)):
                    prior = skill_state.record_neural_asset_knowledge(
                        state,
                        glb_path=final_glb,
                        name=asset_name,
                        archetype=arch_hint,
                        brief=prompt,
                        score=85.0,
                        neural_meta={
                            "backend": gen_res.backend_used,
                            "foreground_ratio": rec_neural.get("foreground_ratio"),
                            "mc_resolution": rec_neural.get("mc_resolution"),
                        },
                    )
                    if args.get("state_path") or st_path.parent.exists():
                        skill_state.save(st_path, state)
                        if bool(args.get("sync_skill_doc", False)):
                            skill_state.sync_skill_doc(state, repo_root=ROOT)
                return {
                    "ok": True,
                    "result": {
                        "mode": "image_guided_and_distilled",
                        "name": asset_name,
                        "slug": slug,
                        "backend_used": gen_res.backend_used,
                        "neural_profile_used": rec_neural,
                        "glb_path": str(final_glb),
                        "distilled_prior": prior,
                        "learned_priors_count": len(state.get("learned_3d_priors") or {}),
                    },
                }

        # Path 2: No reference image (or neural backend unavailable locally) -> synthesize directly from learned 3D skill priors!
        syn = skill_3d_memory.synthesize_blueprint_from_skill_priors(
            asset_name,
            prompt,
            archetype=arch_hint,
            prior_match=prior_match,
            state=state,
            tri_budget=tri_budget,
            repo_root=ROOT,
        )
        bp_path = out_dir / "blueprint.yml"
        dspec_path = out_dir / "design_spec.yml"
        man_path = out_dir / "manifest.yml"
        bp_path.write_text(skill_3d_memory.safe_dump_yaml(syn["blueprint"]), encoding="utf-8")
        dspec_path.write_text(skill_3d_memory.safe_dump_yaml(syn["design_spec"]), encoding="utf-8")
        manifest = {
            "id": f"{slug}/v1",
            "pipeline_mode": "direct_mesh",
            "rig": "direct_mesh_rigid",
            "mesh_blueprint": "blueprint.yml",
            "mesh_out": f"build/{slug}_mesh.glb",
            "mesh_tex_size": 512,
            "design_spec": "design_spec.yml",
            "brief": prompt,
            "tri_budget": tri_budget,
        }
        man_path.write_text(skill_3d_memory.safe_dump_yaml(manifest), encoding="utf-8")

        glb_out: Path | None = None
        kit_bin = _find_kit_bin()
        critic_report: dict[str, Any] | None = None
        if kit_bin is not None:
            cand_glb = out_dir / f"build/{slug}_mesh.glb"
            cand_glb.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [str(kit_bin), "sculpt", "--in", str(bp_path), "--tex-size", "512", "--out", str(cand_glb)],
                capture_output=True, text=True, timeout=120, check=False,
            )
            if proc.returncode == 0 and cand_glb.is_file():
                glb_out = cand_glb
                cproc = subprocess.run(
                    [str(kit_bin), "critic", "--in", str(cand_glb), "--blueprint", str(bp_path), "--json"],
                    capture_output=True, text=True, timeout=60, check=False,
                )
                if cproc.returncode == 0 and cproc.stdout.strip():
                    try:
                        critic_report = json.loads(cproc.stdout)
                    except json.JSONDecodeError:
                        critic_report = None

        if bool(args.get("distill_on_success", True)) and glb_out is not None and glb_out.is_file():
            c_score = float((critic_report or {}).get("score_0_100") or 80.0)
            skill_state.record_neural_asset_knowledge(
                state,
                glb_path=glb_out,
                name=asset_name,
                archetype=syn["archetype"],
                brief=prompt,
                score=c_score,
                design_spec=syn["design_spec"],
                neural_meta={"backend": "skill_prior_procedural"},
            )
            if args.get("state_path") or st_path.parent.exists():
                skill_state.save(st_path, state)
                if bool(args.get("sync_skill_doc", False)):
                    skill_state.sync_skill_doc(state, repo_root=ROOT)

        return {
            "ok": True,
            "result": {
                "mode": "learned_skill_synthesis",
                "name": asset_name,
                "slug": slug,
                "archetype": syn["archetype"],
                "prior_used": syn["prior_used"],
                "prior_confidence": syn["prior_confidence"],
                "blueprint_path": str(bp_path),
                "design_spec_path": str(dspec_path),
                "manifest_path": str(man_path),
                "glb_path": str(glb_out) if glb_out else "",
                "parts_count": len(syn["blueprint"]["parts"]),
                "materials_count": len(syn["blueprint"]["materials"]),
                "critic": critic_report,
                "learned_priors_count": len(state.get("learned_3d_priors") or {}),
            },
        }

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
                "serverInfo": {"name": "agentrig-blender-mcp", "version": "1.1.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": get_tools_with_evolved_hints()}}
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
        print(json.dumps({"tools": get_tools_with_evolved_hints()}, indent=2))
        sys.exit(0)
    sys.exit(serve_stdio())
