#!/usr/bin/env python3
"""Run code that a model wrote, or that arrived over MCP, with the operating system as the guard.

An AST filter is a name check: it can be walked around (`getattr`, `open`, a module that
re-exports `os`). It stays as a first, cheap rejection, but it is not the control. The control
is here and is enforced outside the code being run:

  * environment: only an allow-list of variables is passed on, so API keys and tokens that the
    parent process holds never reach the child;
  * filesystem: writes are confined to one work directory (plus explicitly listed outputs),
    and the user's home directory is unreadable apart from explicitly listed inputs;
  * network: denied;
  * time: every run has a timeout.

Backends: `sandbox-exec` on macOS, `bwrap` (bubblewrap) on Linux. Each is probed once by
actually running a command under it. When no backend works the run is REFUSED, unless the
owner has set AGENTRIG_ALLOW_UNSANDBOXED_CODE=1, in which case the code runs with the scrubbed
environment only and the result says so. Stdlib only.
"""
from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ALLOW_UNSANDBOXED_ENV = "AGENTRIG_ALLOW_UNSANDBOXED_CODE"
# Variables a child may inherit. Nothing that names a key, token, secret or credential.
_ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
              "DISPLAY", "XDG_RUNTIME_DIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHASHSEED")
_PROBE: dict[str, bool] = {}


class SandboxUnavailable(RuntimeError):
    """No working OS sandbox, and the owner has not allowed running without one."""


def scrubbed_env(workdir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for untrusted code: the allow-list, with HOME and temp pointed at workdir."""
    env = {k: os.environ[k] for k in _ENV_ALLOW if k in os.environ}
    env.setdefault("PATH", os.defpath)
    wd = str(workdir)
    env.update({"HOME": wd, "USERPROFILE": wd, "TMPDIR": wd, "TEMP": wd, "TMP": wd,
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    for k, v in (extra or {}).items():
        env[str(k)] = str(v)
    return env


def _sb_quote(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _macos_profile(workdir: Path, read_paths: list[Path], write_paths: list[Path]) -> str:
    home = Path.home().resolve()
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/dtracehelper") (regex #"^/dev/tty"))',
        f"(deny file-read* (subpath {_sb_quote(home)}))",
        # Path lookups need to stat the parents of an allowed directory.
        f"(allow file-read-metadata (subpath {_sb_quote(home)}))",
    ]
    for p in [workdir, *read_paths, *write_paths]:
        lines.append(f"(allow file-read* (subpath {_sb_quote(p)}))")
    for p in [workdir, *write_paths]:
        lines.append(f"(allow file-write* (subpath {_sb_quote(p)}))")
    return "\n".join(lines) + "\n"


def _wrap(cmd: list[str], workdir: Path, read_paths: list[Path], write_paths: list[Path]) -> tuple[list[str], str] | None:
    """The command wrapped in an OS sandbox, with the backend's name; None if there is none."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return (["sandbox-exec", "-p", _macos_profile(workdir, read_paths, write_paths), *cmd], "sandbox-exec")
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        home = str(Path.home().resolve())
        args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                "--tmpfs", "/tmp", "--tmpfs", home]
        if home != "/root" and Path("/root").is_dir():
            args += ["--tmpfs", "/root"]
        for p in read_paths:
            args += ["--ro-bind", str(p), str(p)]
        for p in [workdir, *write_paths]:
            args += ["--bind", str(p), str(p)]
        writable_strs = {str(p) for p in [workdir, *write_paths]}
        if home not in writable_strs:
            args += ["--remount-ro", home]
        if home != "/root" and Path("/root").is_dir() and "/root" not in writable_strs:
            args += ["--remount-ro", "/root"]
        return ([*args, "--chdir", str(workdir), *cmd], "bwrap")
    return None


def backend() -> str | None:
    """Name of the OS sandbox that works on this machine, or None. Probed by running under it."""
    key = sys.platform
    if key not in _PROBE:
        ok = False
        with tempfile.TemporaryDirectory(prefix="agentrig_sbx_probe_") as td:
            wd = Path(td).resolve()
            wrapped = _wrap([sys.executable, "-c", "print('ok')"], wd,
                            [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()], [])
            if wrapped is not None:
                try:
                    proc = subprocess.run(wrapped[0], cwd=str(wd), env=scrubbed_env(wd), capture_output=True,
                                          text=True, timeout=30, check=False)
                    ok = proc.returncode == 0 and proc.stdout.strip() == "ok"
                except (OSError, subprocess.SubprocessError):
                    ok = False
        _PROBE[key] = ok
    if not _PROBE[key]:
        return None
    return "sandbox-exec" if sys.platform == "darwin" else "bwrap"


def unsandboxed_allowed() -> bool:
    return os.environ.get(ALLOW_UNSANDBOXED_ENV, "").strip() == "1"


def run_untrusted(cmd: list[str], workdir: Path, *, timeout: int,
                  read_paths: list[Path] | None = None, write_paths: list[Path] | None = None,
                  extra_env: dict[str, str] | None = None,
                  cwd: Path | None = None) -> tuple[subprocess.CompletedProcess, str]:
    """Run cmd under the OS sandbox. Returns (process, sandbox kind).

    Raises SandboxUnavailable when there is no working sandbox and the owner has not set
    AGENTRIG_ALLOW_UNSANDBOXED_CODE=1. In that opt-in case the kind is "none (env scrubbed)".
    `cwd` is where the command starts (default workdir); it must be workdir or a read path.
    """
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    reads = [Path(p).resolve() for p in (read_paths or [])]
    writes = [Path(p).resolve() for p in (write_paths or [])]
    for w in writes:
        w.mkdir(parents=True, exist_ok=True)
    env = scrubbed_env(workdir, extra_env)
    kind = backend()
    if kind is None:
        if not unsandboxed_allowed():
            raise SandboxUnavailable(
                "no working OS sandbox (sandbox-exec on macOS, bwrap on Linux); refusing to run untrusted "
                f"code. Install one, or set {ALLOW_UNSANDBOXED_ENV}=1 to accept running it with only a "
                "scrubbed environment.")
        run_cmd, kind = list(cmd), "none (env scrubbed)"
    else:
        run_cmd = _wrap(list(cmd), workdir, reads, writes)[0]
    start = Path(cwd).resolve() if cwd is not None else workdir
    if kind == "bwrap" and start != workdir:
        i = run_cmd.index("--chdir")
        run_cmd[i + 1] = str(start)
    proc = subprocess.run(run_cmd, cwd=str(start), env=env, capture_output=True, text=True,
                          timeout=timeout, check=False)
    return proc, kind


# Names and attributes that reach code execution or the interpreter's internals. A first-pass
# rejection only: a name filter can be walked around, the OS sandbox above is the control.
FILTER_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "input", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "__builtins__", "__loader__", "__spec__",
})
FILTER_ATTRS = frozenset({
    "system", "popen", "Popen", "check_output", "check_call", "spawnl", "spawnv", "spawnlp", "spawnvp",
    "execv", "execl", "execve", "execvp", "fork", "kill", "environ", "getenv", "putenv", "unsetenv",
    "modules", "run_path", "run_module", "subprocess", "ctypeslib",
})


def first_pass_filter(code: str, safe_imports: frozenset[str] | set[str], *,
                      extra_names: frozenset[str] | set[str] = frozenset(),
                      extra_attrs: frozenset[str] | set[str] = frozenset()) -> tuple[bool, str]:
    """(ok, reason). Rejects imports outside safe_imports, the names and attributes above
    (called, referenced, or imported with `from x import name`), and dunder attributes."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError as e:
        return False, f"syntax error: {e.msg} (line {e.lineno})"
    names, attrs = FILTER_NAMES | set(extra_names), FILTER_ATTRS | set(extra_attrs)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (alias.name or "").split(".", 1)[0] not in safe_imports:
                    return False, f"blocked unsafe import `{alias.name}`"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".", 1)[0] not in safe_imports:
                return False, f"blocked unsafe import-from `{node.module}`"
            for alias in node.names:
                if alias.name in attrs or alias.name in names:
                    return False, f"blocked unsafe import-from name `{alias.name}`"
        elif isinstance(node, ast.Name):
            if node.id in names or (node.id.startswith("__") and node.id not in ("__name__", "__file__", "__doc__")):
                return False, f"blocked unsafe name `{node.id}`"
        elif isinstance(node, ast.Attribute):
            if node.attr in attrs:
                return False, f"blocked unsafe `.{node.attr}`"
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"blocked dunder attribute `.{node.attr}`"
    return True, "ok"


def confine(path: str | os.PathLike, roots: list[Path]) -> Path:
    """Resolve path (symlinks and `..` included) and require it to be inside one of roots."""
    p = Path(path).expanduser()
    resolved = (p if p.is_absolute() else Path.cwd() / p).resolve()
    for root in roots:
        r = Path(root).resolve()
        if resolved == r or r in resolved.parents:
            return resolved
    raise PermissionError(f"path {str(path)!r} is outside the allowed roots: {[str(r) for r in roots]}")
