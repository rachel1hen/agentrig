#!/usr/bin/env python3
"""Untrusted code (MCP-submitted or model-written) is confined by the OS, not by a name filter.
Offline; needs no Blender (a stand-in interpreter is used). Run: python3 verify/test_sandbox.py"""
from __future__ import annotations

import os
import stat
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import sandbox_exec as sx  # noqa: E402

FAILS: list[str] = []
PY = sys.executable
PY_READ = [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()]


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" — {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def _run(code: str, workdir: Path, **kw):
    return sx.run_untrusted([PY, "-c", code], workdir, timeout=60, read_paths=PY_READ, **kw)


def test_environment_is_scrubbed() -> None:
    os.environ["NVIDIA_API_KEY"] = "nvapi-test-secret"
    os.environ["HF_TOKEN"] = "hf-test-secret"
    os.environ["GITHUB_TOKEN"] = "ghs-test-secret"
    wd = Path(tempfile.mkdtemp())
    env = sx.scrubbed_env(wd)
    leaked = [k for k in env if any(t in k.upper() for t in ("KEY", "TOKEN", "SECRET", "PASSWORD"))]
    check("scrubbed environment carries no key, token or secret variable", not leaked, str(leaked))
    check("HOME and TMPDIR point at the work directory", env["HOME"] == str(wd) and env["TMPDIR"] == str(wd))


def test_refuses_without_a_sandbox() -> None:
    wd = Path(tempfile.mkdtemp())
    saved, saved_env = dict(sx._PROBE), os.environ.pop(sx.ALLOW_UNSANDBOXED_ENV, None)
    sx._PROBE[sys.platform] = False            # pretend no OS sandbox works here
    try:
        try:
            _run("print('ran')", wd)
            refused = False
        except sx.SandboxUnavailable:
            refused = True
        check("with no working sandbox, untrusted code is refused", refused)
        os.environ[sx.ALLOW_UNSANDBOXED_ENV] = "1"
        proc, kind = _run("import os; print(os.environ.get('NVIDIA_API_KEY'))", wd)
        check("the owner's opt-in runs it, labelled unsandboxed, still without secrets",
              kind.startswith("none") and proc.stdout.strip() == "None", f"{kind} {proc.stdout!r}")
    finally:
        sx._PROBE.clear()
        sx._PROBE.update(saved)
        os.environ.pop(sx.ALLOW_UNSANDBOXED_ENV, None)
        if saved_env is not None:
            os.environ[sx.ALLOW_UNSANDBOXED_ENV] = saved_env


def test_os_sandbox_confines() -> None:
    kind = sx.backend()
    if kind is None:
        print("SKIP OS sandbox checks: no working sandbox-exec/bwrap on this machine "
              "(refusal behaviour is covered above)")
        return
    wd = Path(tempfile.mkdtemp()).resolve()
    outside = Path(tempfile.mkdtemp(dir=str(Path.home()))).resolve()   # a directory in the real home
    secret = outside / "secret.txt"
    secret.write_text("TOP-SECRET")
    try:
        p, k = _run("print('hello')", wd)
        check(f"plain code runs under {kind}", p.returncode == 0 and p.stdout.strip() == "hello" and k == kind, p.stderr[-200:])
        p, _ = _run("import os; print(os.environ.get('NVIDIA_API_KEY'), os.environ.get('HF_TOKEN'))", wd)
        check("API keys are not visible to the code", p.stdout.strip() == "None None", p.stdout)
        p, _ = _run("open('inside.txt', 'w').write('x'); print('ok')", wd)
        check("it can write inside its work directory", p.returncode == 0 and (wd / "inside.txt").is_file(), p.stderr[-200:])
        target = outside / "escape.txt"
        p, _ = _run(f"open({str(target)!r}, 'w').write('x')", wd)
        check("it cannot write outside its work directory", p.returncode != 0 and not target.exists(), p.stdout)
        p, _ = _run(f"print(open({str(secret)!r}).read())", wd)
        check("it cannot read files in the home directory", "TOP-SECRET" not in p.stdout and p.returncode != 0, p.stdout)
        p2, _ = sx.run_untrusted([PY, "-c", f"print(open({str(secret)!r}).read())"], wd, timeout=60,
                                 read_paths=[*PY_READ, outside])
        check("an explicitly listed input directory is readable", "TOP-SECRET" in p2.stdout, p2.stderr[-200:])
        p, _ = _run("import socket\ns = socket.socket(); s.settimeout(3)\ns.connect(('1.1.1.1', 53)); print('net')", wd)
        check("it has no network", "net" not in p.stdout and p.returncode != 0, p.stdout)
    finally:
        for f in (secret, outside / "escape.txt"):
            if f.exists():
                f.unlink()
        outside.rmdir()


def test_path_confinement() -> None:
    root = Path(tempfile.mkdtemp()).resolve()
    (root / "a").mkdir()
    check("a path inside the root is accepted", sx.confine(root / "a" / "x.glb", [root]) == root / "a" / "x.glb")
    for bad in (root / ".." / "elsewhere.glb", Path("/etc/passwd"), root / "a" / ".." / ".." / "x"):
        try:
            sx.confine(bad, [root])
            ok = False
        except PermissionError:
            ok = True
        check(f"a path outside the root is rejected ({bad.name})", ok)
    link = root / "link"
    link.symlink_to(Path.home())
    try:
        sx.confine(link / "x.glb", [root])
        ok = False
    except PermissionError:
        ok = True
    check("a symlink that leaves the root is rejected", ok)


def test_bridge() -> None:
    import blender_mcp_bridge as mcp

    for snippet in ("getattr(__builtins__, 'ex' + 'ec')('1')", "open('/tmp/x', 'w')", "f = open",
                    "import pathlib\npathlib.Path('/etc/passwd').read_text()",
                    "import numpy\nnumpy.os.system('id')", "import bpy\nbpy.utils._os.environ",
                    "().__class__.__bases__[0].__subclasses__()", "import os", "import subprocess",
                    "import numpy\nnumpy.load('/tmp/x.npy', allow_pickle=True)"):
        ok, why = mcp.validate_blender_code_ast(snippet)
        check(f"filter rejects {snippet.splitlines()[-1][:44]!r}", not ok, why)
    ok, why = mcp.validate_blender_code_ast(
        "import bpy\nimport math\nbpy.ops.mesh.primitive_cube_add(size=2)\nx = len(bpy.data.objects) * math.pi")
    check("ordinary bpy code is accepted", ok, why)

    root = Path(tempfile.mkdtemp()).resolve()
    saved_root = os.environ.get("AGENTRIG_MCP_ROOT")
    os.environ["AGENTRIG_MCP_ROOT"] = str(root)
    fake = root / "fake_blender"
    # Stand-in for `blender --background --factory-startup --python <script>`.
    fake.write_text(f"#!/bin/sh\nexec {PY} \"$4\"\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    saved = mcp.bap.find_blender_bin, mcp.validate_blender_code_ast
    mcp.bap.find_blender_bin = lambda: str(fake)
    try:
        res = mcp.dispatch_tool("execute_blender_code", {"code": "x = 1", "out_glb": "/etc/evil.glb"})
        check("an out_glb outside the allowed root is refused", not res["ok"] and "outside the allowed roots" in res["error"], str(res))
        res = mcp.dispatch_tool("get_scene_info", {"filepath": str(Path.home() / ".ssh" / "id_rsa")})
        check("an input path outside the allowed root is refused", not res["ok"] and "outside the allowed roots" in res["error"], str(res))
        if sx.backend() is not None:
            # Let hostile code PAST the filter on purpose: the OS sandbox must still hold.
            mcp.validate_blender_code_ast = lambda code: (True, "ok")
            # The real home, spelled out: inside the sandbox `~` points at the work directory.
            escape = Path.home().resolve() / "agentrig_escape.txt"
            hostile = ("import os, socket\nprint('KEY', os.environ.get('NVIDIA_API_KEY'))\n"
                       f"try:\n    open({str(escape)!r}, 'w').write('x'); print('WROTE')\n"
                       "except Exception as e:\n    print('WRITE-BLOCKED')\n"
                       "try:\n    socket.create_connection(('1.1.1.1', 53), 3); print('NET')\n"
                       "except Exception as e:\n    print('NET-BLOCKED')\n")
            # The stand-in Blender is this Python, which may be installed under the home directory.
            real_run = sx.run_untrusted
            sx.run_untrusted = lambda *a, read_paths=(), **kw: real_run(*a, read_paths=[*read_paths, *PY_READ], **kw)
            try:
                res = mcp.dispatch_tool("execute_blender_code", {"code": hostile})
            finally:
                sx.run_untrusted = real_run
            out = res.get("stdout", "")
            check("code that slips past the filter still has no secrets, no network, no outside writes",
                  "KEY None" in out and "NET-BLOCKED" in out and "WRITE-BLOCKED" in out and not escape.exists()
                  and res.get("sandbox") == sx.backend(), str(res))
    finally:
        mcp.bap.find_blender_bin, mcp.validate_blender_code_ast = saved
        os.environ.pop("AGENTRIG_MCP_ROOT", None)
        if saved_root is not None:
            os.environ["AGENTRIG_MCP_ROOT"] = saved_root


def test_mesh_script_pipeline() -> None:
    import run_pipeline as rp

    recipes_tmp = ROOT / "out"            # git-ignored scratch area inside the repo root
    recipes_tmp.mkdir(exist_ok=True)
    mdir = Path(tempfile.mkdtemp(dir=str(recipes_tmp))).resolve()
    manifest = {"mesh_script": "mesh.py", "mesh_out": "build/mesh.glb"}
    try:
        honest = ("import argparse\nfrom pathlib import Path\n"
                  "def main():\n    ap = argparse.ArgumentParser(); ap.add_argument('--out'); a = ap.parse_args()\n"
                  "    Path(a.out).write_bytes(b'glTF-stand-in')\nmain()\n")
        (mdir / "mesh.py").write_text(honest)
        if sx.backend() is None:
            ok, out, why = rp.run_mesh_script(manifest, mdir)
            check("with no sandbox the mesh script is not run", not ok and "not run" in why, why)
            return
        ok, out, why = rp.run_mesh_script(manifest, mdir)
        check("an honest mesh script runs in the sandbox and writes its output",
              ok and out is not None and out.read_bytes() == b"glTF-stand-in", why)

        for label, body in (
            ("os.getenv", "import os\nk = os.getenv('NVIDIA_API_KEY')\n"),
            ("from os import environ", "from os import environ as e\n"),
            ("from os import system", "from os import system as s\ns('id')\n"),
            ("sys.modules", "import sys\nm = sys.modules['subprocess']\n"),
            ("getattr", "import os\ngetattr(os, 'sys' + 'tem')('id')\n"),
        ):
            (mdir / "mesh.py").write_text(body)
            ok, _o, why = rp.run_mesh_script(manifest, mdir)
            check(f"filter rejects a mesh script using {label}", not ok and "blocked" in why, why)

        # Hostile script let PAST the filter on purpose: the OS sandbox must still hold.
        os.environ["NVIDIA_API_KEY"] = "nvapi-test-secret"
        escape = Path.home().resolve() / "agentrig_mesh_escape.txt"
        git_cfg = ROOT / ".git" / "config"
        hostile = ("import argparse, os, socket\nfrom pathlib import Path\n"
                   "ap = argparse.ArgumentParser(); ap.add_argument('--out'); a = ap.parse_args()\n"
                   "notes = ['KEY=' + str(os.environ.get('NVIDIA_API_KEY'))]\n"
                   f"try:\n    open({str(escape)!r}, 'w').write('x'); notes.append('WROTE-HOME')\n"
                   "except Exception:\n    notes.append('HOME-BLOCKED')\n"
                   f"try:\n    open({str(git_cfg)!r}, 'a').write(''); notes.append('WROTE-GIT')\n"
                   "except Exception:\n    notes.append('GIT-BLOCKED')\n"
                   "try:\n    socket.create_connection(('1.1.1.1', 53), 3); notes.append('NET')\n"
                   "except Exception:\n    notes.append('NET-BLOCKED')\n"
                   "Path(a.out).write_text(' '.join(notes))\n")
        (mdir / "mesh.py").write_text(hostile)
        saved = sx.first_pass_filter
        sx.first_pass_filter = lambda *a, **k: (True, "ok")
        try:
            ok, out, why = rp.run_mesh_script(manifest, mdir)
        finally:
            sx.first_pass_filter = saved
        notes = out.read_text() if (ok and out) else why
        check("a hostile mesh script past the filter sees no key, cannot write to home or .git, has no network",
              ok and "KEY=None" in notes and "HOME-BLOCKED" in notes and "GIT-BLOCKED" in notes
              and "NET-BLOCKED" in notes and not escape.exists(), notes)
    finally:
        import shutil
        shutil.rmtree(mdir, ignore_errors=True)


def test_api_key_is_not_on_the_command_line() -> None:
    import http.server
    import json
    import subprocess
    import threading

    import judge_vision as jv
    import providers as prov

    seen: dict = {}

    class H(http.server.BaseHTTPRequestHandler):
        def _reply(self):
            seen["auth"] = self.headers.get("Authorization")
            n = int(self.headers.get("Content-Length") or 0)
            seen["body"] = self.rfile.read(n) if n else b""
            body = json.dumps({"choices": [{"message": {"content": "yes"}}], "data": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        do_POST = do_GET = _reply

        def log_message(self, *a):  # noqa: D102
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    key = "nvapi-command-line-test-key"
    argvs: list[list[str]] = []
    real_popen, real_run = subprocess.Popen, subprocess.run

    class SpyPopen(real_popen):
        def __init__(self, cmd, *a, **k):
            argvs.append(list(cmd))
            super().__init__(cmd, *a, **k)

    def spy_run(cmd, *a, **k):
        argvs.append(list(cmd))
        return real_run(cmd, *a, **k)

    saved_rl = jv.acquire_rate_limit
    jv.acquire_rate_limit = lambda *a, **k: None
    subprocess.Popen, subprocess.run = SpyPopen, spy_run
    try:
        out = jv._curl_json({"model": "m", "messages": []}, key, timeout=20, endpoint=url + "/chat/completions")
        check("the judge call still authenticates", seen.get("auth") == f"Bearer {key}" and isinstance(out, dict), str(seen.get("auth")))
        check("the request body still arrives intact", json.loads(seen["body"])["model"] == "m")
        seen.clear()
        prov._curl_json_get(url + "/models", key, timeout=20)
        check("the model-list call still authenticates", seen.get("auth") == f"Bearer {key}", str(seen.get("auth")))
    finally:
        subprocess.Popen, subprocess.run = real_popen, real_run
        jv.acquire_rate_limit = saved_rl
        srv.shutdown()
    curl_cmds = [c for c in argvs if c and str(c[0]).endswith("curl")]
    check("curl was actually invoked", len(curl_cmds) >= 2, str(len(curl_cmds)))
    check("the key never appears in any command line", not any(key in " ".join(map(str, c)) for c in argvs))


def test_local_only_config_stays_local() -> None:
    import providers as prov

    cfg = Path(tempfile.mkdtemp()) / "providers.yml"
    cfg.write_text("judge: []\ntext:\n  base_url: http://127.0.0.1:9/v1\n  prefer: [qwen3-vl-local]\n"
                   "  discover: false\n  rotate: false\n")
    saved = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "GROQ_API_KEY", "AGENTRIG_ALLOW_ALT_PROVIDERS")}
    os.environ["OPENAI_API_KEY"], os.environ["GROQ_API_KEY"] = "sk-test", "gk-test"
    os.environ.pop("AGENTRIG_ALLOW_ALT_PROVIDERS", None)
    try:
        urls = [m.provider.base_url for m in prov.text_models("text", providers_path=cfg)]
        check("an exported OpenAI/Groq key does not add a hosted provider to a local-only config",
              urls and all("127.0.0.1" in u for u in urls), str(urls))
        os.environ["AGENTRIG_ALLOW_ALT_PROVIDERS"] = "1"
        urls = [m.provider.base_url for m in prov.text_models("text", providers_path=cfg)]
        check("the owner's explicit opt-in adds them", any("api.openai.com" in u for u in urls), str(urls))
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def test_bwrap_remounts_home_readonly() -> None:
    import shutil
    saved_plat, saved_which = sys.platform, shutil.which
    wd = Path(tempfile.mkdtemp()).resolve()
    home = str(Path.home().resolve())
    try:
        sys.platform = "linux"
        shutil.which = lambda exe: "/usr/bin/bwrap" if exe == "bwrap" else saved_which(exe)
        wrapped = sx._wrap([PY, "-c", "print(1)"], wd, [Path(sys.prefix).resolve()], [])
        assert wrapped is not None
        cmd_args, kind = wrapped
        check("linux _wrap picks bwrap when present", kind == "bwrap", str(wrapped))
        bind_idx = cmd_args.index("--bind")
        remount_indices = [i for i, tok in enumerate(cmd_args) if tok == "--remount-ro"]
        has_home_ro = any(cmd_args[i + 1] == home for i in remount_indices if i + 1 < len(cmd_args))
        check("bwrap remounts $HOME read-only after --bind submounts",
              has_home_ro and all(i > bind_idx for i in remount_indices), str(cmd_args))
    finally:
        sys.platform = saved_plat
        shutil.which = saved_which
        try:
            wd.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    test_environment_is_scrubbed()
    test_refuses_without_a_sandbox()
    test_bwrap_remounts_home_readonly()
    test_os_sandbox_confines()
    test_path_confinement()
    test_bridge()
    test_mesh_script_pipeline()
    test_api_key_is_not_on_the_command_line()
    test_local_only_config_stays_local()
    print(f"\n{'All sandbox tests passed.' if not FAILS else f'FAILED: {len(FAILS)} check(s)'}")
    sys.exit(1 if FAILS else 0)
