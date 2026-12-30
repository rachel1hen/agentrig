"""Time, memory and model-call log for one improve-loop run.

Answers one question: where does a run on a small CPU spend its time? Every recorded span belongs
to a module (`reasoning` = model call, `logic` = export and structural gate, `knowledge` = lesson
lookup) and to the stage that was active when it started. Prompts, answers and keys are not recorded.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]


def _busy_seconds(spans: list[dict]) -> float:
    """Wall time covered by at least one span, so parallel work is not counted twice."""
    total, end = 0.0, float("-inf")
    for s in sorted(spans, key=lambda s: s["start"]):
        if s["end"] > end:
            total += s["end"] - max(s["start"], end)
            end = s["end"]
    return total


def _usage() -> dict[str, float] | None:
    if resource is None:
        return None
    own = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    unit = 1024 * 1024 if sys.platform == "darwin" else 1024
    return {
        "cpu_s": own.ru_utime + own.ru_stime + kids.ru_utime + kids.ru_stime,
        "self_peak_mb": own.ru_maxrss / unit,
        "child_peak_mb": kids.ru_maxrss / unit,
    }


def _model_server_usage(proc_root: Path = Path("/proc")) -> dict[str, float] | None:
    """CPU seconds and peak memory of a running llama-server. Linux only; None when not found."""
    if not proc_root.is_dir():
        return None
    cpu = peak = 0.0
    found = False
    for d in proc_root.iterdir():
        if not d.name.isdigit():
            continue
        try:
            if (d / "comm").read_text().strip() != "llama-server":
                continue
            # The command name may contain spaces, so count fields after its closing bracket.
            fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
            cpu += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
            for line in (d / "status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    peak += int(line.split()[1]) / 1024
            found = True
        except (OSError, IndexError, ValueError):
            continue  # the process ended while it was being read
    return {"cpu_s": cpu, "peak_mb": peak} if found else None


class Recorder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._t0 = time.monotonic()
            self._spans: list[dict[str, Any]] = []
            self._stages: list[dict[str, Any]] = []
            self._in_flight = 0
            self._usage0 = _usage()
            self._server0 = _model_server_usage()

    def _now(self) -> float:
        return time.monotonic() - self._t0

    def stage(self, name: str) -> None:
        """Start a stage; the previous one ends here."""
        with self._lock:
            now = self._now()
            if self._stages:
                self._stages[-1]["end"] = now
            self._stages.append({"name": name, "start": now, "end": None})

    @contextlib.contextmanager
    def span(self, module: str, **info: Any) -> Iterator[dict[str, Any]]:
        rec: dict[str, Any] = {"module": module, **info}
        local_model = info.get("where") == "local"
        with self._lock:
            rec["stage"] = self._stages[-1]["name"] if self._stages else None
            rec["start"] = self._now()
            if local_model:
                self._in_flight += 1
                rec["in_flight"] = self._in_flight
        try:
            yield rec
            rec.setdefault("ok", True)
        except BaseException as e:
            rec["ok"] = False
            rec["error"] = type(e).__name__
            raise
        finally:
            with self._lock:
                rec["end"] = self._now()
                if local_model:
                    self._in_flight -= 1
                self._spans.append(rec)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            now = self._now()
            spans = list(self._spans)
            stages = [dict(s, end=now if s["end"] is None else s["end"]) for s in self._stages]
            usage0, server0 = self._usage0, self._server0
        out: dict[str, Any] = {"wall_s": round(now, 1), "stages": [], "modules": {}}
        for st in stages:
            calls = [s for s in spans if s["module"] == "reasoning" and st["start"] <= s["start"] < st["end"]]
            out["stages"].append({"name": st["name"], "wall_s": round(st["end"] - st["start"], 1),
                                  "model_calls": len(calls), "model_busy_s": round(_busy_seconds(calls), 1)})
        for module in sorted({s["module"] for s in spans}):
            own = [s for s in spans if s["module"] == module]
            out["modules"][module] = {"calls": len(own), "busy_s": round(_busy_seconds(own), 1),
                                      "failed": sum(1 for s in own if not s.get("ok"))}
        local = [s for s in spans if s.get("where") == "local"]
        if local:
            timed = [s for s in local if s.get("server_s") is not None]
            out["local_model"] = {
                "calls": len(local),
                "busy_s": round(_busy_seconds(local), 1),
                # A call that starts while another is running waits for a one-slot server.
                "started_while_busy": sum(1 for s in local if s.get("in_flight", 1) > 1),
                "server_s": round(sum(s["server_s"] for s in timed), 1) if timed else None,
                "waiting_s": round(sum(max(0.0, s["end"] - s["start"] - s["server_s"]) for s in timed), 1)
                if timed else None,
            }
        usage = _usage()
        if usage and usage0:
            out["cpu_s"] = round(usage["cpu_s"] - usage0["cpu_s"], 1)
            # Highest single process since this program started, not a sum.
            out["peak_mb"] = {"self": round(usage["self_peak_mb"]), "largest_child": round(usage["child_peak_mb"])}
        server = _model_server_usage()
        if server:
            out["model_server"] = {"cpu_s": round(server["cpu_s"] - (server0 or {}).get("cpu_s", 0.0), 1),
                                   "peak_mb": round(server["peak_mb"])}
        out["calls"] = [
            {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()}
            for s in spans if s["module"] == "reasoning"
        ]
        return out


RECORDER = Recorder()


def timed(module: str) -> Callable:
    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with RECORDER.span(module):
                return fn(*args, **kwargs)
        return wrapper
    return deco


def timed_model_call(is_remote: Callable[[str], bool]) -> Callable:
    """Record a chat-completions transport function taking `payload` and `endpoint`."""
    def deco(fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            payload = bound.arguments["payload"]
            has_image = any(
                isinstance(part, dict) and part.get("type") == "image_url"
                for m in payload.get("messages") or [] if isinstance(m, dict) and isinstance(m.get("content"), list)
                for part in m["content"]
            )
            with RECORDER.span(
                "reasoning", kind="vision" if has_image else "text", model=str(payload.get("model") or ""),
                where="hosted" if is_remote(bound.arguments["endpoint"]) else "local",
            ) as rec:
                resp = fn(*args, **kwargs)
                if isinstance(resp, dict):
                    if "choices" not in resp:
                        rec["ok"] = False  # an error reply, not an answer
                    t = resp.get("timings")
                    if isinstance(t, dict):  # llama-server reports its own processing time
                        rec["server_s"] = (float(t.get("prompt_ms") or 0) + float(t.get("predicted_ms") or 0)) / 1000
                return resp
        return wrapper
    return deco


def summary_lines(perf: dict[str, Any]) -> list[str]:
    """Markdown lines for the improve-loop report."""
    if not perf.get("stages"):
        return []
    lines = [f"### Where the time went ({perf['wall_s'] / 60:.1f} min)", "",
             "| stage | time | model calls | model busy |", "|---|---|---|---|"]
    lines += [f"| {s['name']} | {s['wall_s']:.0f} s | {s['model_calls']} | {s['model_busy_s']:.0f} s |"
              for s in perf["stages"]]
    lines.append("")
    lm = perf.get("local_model")
    if lm:
        wait = f", {lm['waiting_s']:.0f} s of waiting" if lm.get("waiting_s") is not None else ""
        lines += [f"Local model: {lm['calls']} calls, {lm['started_while_busy']} started while another was running{wait}.", ""]
    return lines
