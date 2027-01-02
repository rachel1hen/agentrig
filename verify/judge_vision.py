#!/usr/bin/env python3
"""Vision judge for AgentRig clip-pack renders.

Asks a vision model constrained, verifiable questions about a contact-sheet
render and compares the answers against the recipe manifest's declared
expectations. Open-ended judging ("is this good?") is deliberately not
supported: it is unreproducible and cannot gate a build.

Transport is curl, not Python's http layer, and the request body is written to
a file rather than passed on the command line. Both are deliberate: Node's
http/fetch hangs against this host (measured repeatedly on the owner's other
project), and a base64 render plus prompt exceeds the Windows command-line
limit, which silently truncates the image and makes the judge answer about a
different picture than we sent.

Requires: curl on PATH, and NVIDIA_API_KEY in the environment or in a local
.env (BONEDRY key name). No Python HTTP library is used.
"""

from __future__ import annotations

from collections import deque
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_log  # noqa: E402

ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
TIMEOUT_S = 180
HARD_NVIDIA_MAX_RPM = 38.0
DEFAULT_MAX_RPM = min(float(os.environ.get("AGENTRIG_MAX_RPM", "32") or "32"), HARD_NVIDIA_MAX_RPM)

# The model is a reasoner: without this it returns content=null and puts the
# whole answer in reasoning_content, silently consuming max_tokens.
THINKING_OFF = {"chat_template_kwargs": {"thinking": False, "enable_thinking": False}}

_LOCAL_HOSTS = frozenset({"", "localhost", "127.0.0.1", "::1", "[::1]"})


def is_remote_endpoint(url: str) -> bool:
    """Return True when `url` targets a non-local API host that needs rate-limiting."""
    host = (urlparse(url).hostname or "").strip().lower()
    return host not in _LOCAL_HOSTS


class RateLimiter:
    """Thread-safe sliding-window request rate limiter for remote API calls."""

    def __init__(self, max_calls: float = DEFAULT_MAX_RPM, window_s: float = 60.0) -> None:
        self._lock = threading.Lock()
        self._times: deque[float] = deque()
        self._max_calls = float(max_calls)
        self._window_s = float(window_s)

    def configure(self, max_calls: float, window_s: float | None = None) -> None:
        """Update the allowed calls per window without blocking active waiters."""
        with self._lock:
            self._max_calls = float(max_calls)
            if window_s is not None:
                self._window_s = float(window_s)

    def acquire(self, url: str = ENDPOINT, *, bypass_local: bool = True) -> float:
        """Wait until one request slot is free within the sliding window; returns seconds waited."""
        if bypass_local and not is_remote_endpoint(url):
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                if self._max_calls <= 0:
                    return waited
                limit = max(1, int(self._max_calls))
                now = time.monotonic()
                cutoff = now - self._window_s
                while self._times and self._times[0] <= cutoff:
                    self._times.popleft()
                # Allow a small burst (min(limit, max(4, limit // 4))) before pacing
                # so parallel stage startup isn't throttled, while honoring the sliding window.
                burst = min(limit, max(4, limit // 4))
                min_gap = (self._window_s / float(limit)) * 0.70 if (self._window_s >= 10.0 and len(self._times) >= burst) else 0.0
                gap_wait = 0.0
                if min_gap > 0.0 and self._times:
                    gap_wait = (self._times[-1] + min_gap) - now
                if len(self._times) < limit and gap_wait <= 0.0:
                    self._times.append(now)
                    return waited
                win_wait = (self._times[0] + self._window_s) - now + 0.01 if len(self._times) >= limit else 0.0
                sleep_for = max(0.01, win_wait, gap_wait)
            time.sleep(sleep_for)
            waited += sleep_for


_REMOTE_LIMITER = RateLimiter()


def configure_rate_limit(max_rpm: float) -> None:
    """Configure the process-wide remote API rate limit (strictly capped under 40 req/min)."""
    capped = float(max_rpm)
    if capped > 0 and os.environ.get("AGENTRIG_ALLOW_HIGH_RPM") != "1":
        capped = min(capped, HARD_NVIDIA_MAX_RPM)
    _REMOTE_LIMITER.configure(capped, 60.0)


def acquire_rate_limit(endpoint: str = ENDPOINT) -> float:
    """Acquire a request slot for `endpoint` (no-op for localhost)."""
    return _REMOTE_LIMITER.acquire(endpoint)


class JudgeError(Exception):
    pass


def load_api_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVAPI_KEY")
    if key:
        return key.strip()
    candidates: list[Path] = []
    env_file = os.environ.get("AGENTRIG_ENV_FILE")
    if env_file:
        candidates.append(Path(env_file))
    candidates += [
        Path(__file__).resolve().parents[2] / ".env",
        Path.cwd() / ".env",
        Path.home() / ".env",
        Path.home() / "crewai-nim-demo" / ".env",
    ]
    for candidate in candidates:
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"\s*(?:export\s+)?NVIDIA_API_KEY\s*=\s*(.+?)\s*$", line)
                if m:
                    return m.group(1).strip().strip('"').strip("'")
    raise JudgeError("NVIDIA_API_KEY not found in environment or local .env")


_RESIZED_CACHE: dict[tuple[str, int, int, int], bytes] = {}
_RESIZED_LOCK = threading.Lock()
LOCAL_VLM_MAX_DIM = 768
LOCAL_VLM_FAST_DIM = 512


def _png_dimensions(raw: bytes) -> tuple[int, int] | None:
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        import struct
        return struct.unpack(">II", raw[16:24])
    return None


def _image_bytes_for_endpoint(image_path: Path, endpoint: str, max_dim: int = LOCAL_VLM_MAX_DIM) -> bytes:
    """Return PNG bytes for `endpoint`; downscale large renders for local CPU VLMs.

    A full 2048x1024 contact sheet burns ~2,500 vision tokens and ~100s on CPU
    llama-server. Scaling to `<= 768px` preserves every silhouette/prop detail
    while cutting CPU vision prefill ~6-9x. Remote cloud endpoints receive the
    untouched original PNG.
    """
    raw = image_path.read_bytes()
    if is_remote_endpoint(endpoint) or max_dim <= 0:
        return raw
    dims = _png_dimensions(raw)
    if not dims or max(dims) <= max_dim:
        return raw
    import shutil
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return raw
    st = image_path.stat()
    key = (str(image_path.resolve()), st.st_mtime_ns, st.st_size, max_dim)
    with _RESIZED_LOCK:
        cached = _RESIZED_CACHE.get(key)
    if cached is not None:
        return cached
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            out_path = tf.name
        vf = f"scale='min({max_dim},iw)':'min({max_dim},ih)':force_original_aspect_ratio=decrease"
        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(image_path), "-vf", vf, out_path],
            capture_output=True, timeout=15,
        )
        if proc.returncode == 0 and Path(out_path).stat().st_size > 0:
            resized = Path(out_path).read_bytes()
            with _RESIZED_LOCK:
                if len(_RESIZED_CACHE) > 64:
                    _RESIZED_CACHE.clear()
                _RESIZED_CACHE[key] = resized
            return resized
    except Exception:  # noqa: BLE001 — resize is a pure speed optimization
        pass
    finally:
        if out_path:
            try:
                os.unlink(out_path)
            except OSError:
                pass
    return raw


def curl_auth(api_key: str | None) -> tuple[list[str], str | None]:
    """curl arguments plus stdin text that send the bearer token WITHOUT putting it on the
    command line, where every process on the machine (including model-written scripts) can
    read it from the process list. `-H @-` makes curl read the header from stdin."""
    if not api_key:
        return [], None
    return ["-H", "@-"], f"Authorization: Bearer {api_key}\n"


@perf_log.timed_model_call(is_remote_endpoint)
def _curl_json(payload: dict, api_key: str, timeout: int = TIMEOUT_S,
               endpoint: str = ENDPOINT) -> dict:
    acquire_rate_limit(endpoint)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(payload, fh)
        body_path = fh.name
    proc = None
    try:
        auth_args, auth_stdin = curl_auth(api_key)
        cmd = [
            "curl", "-sS", "--max-time", str(timeout),
            "-X", "POST", endpoint,
            *auth_args,
            "-H", "Content-Type: application/json",
            "--data-binary", f"@{body_path}",
        ]
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        stdout, stderr = proc.communicate(input=auth_stdin)
    except BaseException:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        raise
    finally:
        try:
            os.unlink(body_path)
        except OSError:
            pass
    if proc.returncode != 0:
        partial_txt = _extract_partial_sse_text(stdout or "")
        extra = f" (captured {len(partial_txt)} chars of partial output)" if partial_txt else ""
        err = JudgeError(f"curl exited {proc.returncode}: {stderr.strip()[:200]}{extra}")
        err.partial_content = partial_txt  # type: ignore[attr-defined]
        err.partial_bytes = len(stdout or "")  # type: ignore[attr-defined]
        raise err
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as e:
        err = JudgeError(f"non-JSON response: {stdout[:200]}")
        err.partial_content = _extract_partial_sse_text(stdout or "")  # type: ignore[attr-defined]
        raise err from e


def _extract_partial_sse_text(raw_stdout: str) -> str:
    """Extract all streamed SSE `content` and `reasoning_content` tokens (or raw JSON/code)
    already received before `curl` timed out or disconnected (e.g., exit 28 with 1MB+ received).
    """
    raw_partial = (raw_stdout or "").strip()
    if not raw_partial:
        return ""
    p_content: list[str] = []
    p_reason: list[str] = []
    saw_sse = False
    for ln in raw_partial.splitlines():
        ls = ln.strip()
        if not ls.startswith("data:"):
            continue
        ds = ls[5:].strip()
        if not ds or ds == "[DONE]":
            continue
        try:
            ev = json.loads(ds)
        except json.JSONDecodeError:
            continue
        saw_sse = True
        chs = ev.get("choices") if isinstance(ev, dict) else None
        if isinstance(chs, list) and chs:
            ch0 = chs[0] or {}
            dl = ch0.get("delta") or ch0.get("message") or {}
            if isinstance(dl, dict):
                if isinstance(dl.get("content"), str) and dl["content"]:
                    p_content.append(dl["content"])
                if isinstance(dl.get("reasoning_content"), str) and dl["reasoning_content"]:
                    p_reason.append(dl["reasoning_content"])
    content_str = "".join(p_content).strip()
    reason_str = "".join(p_reason).strip()
    if content_str and (len(content_str) >= 400 or not reason_str):
        return content_str
    if content_str and reason_str:
        tail_reason = reason_str[-6000:] if len(reason_str) > 6000 else reason_str
        return (
            "[MODEL_REASONING_DRAFT]\n"
            f"{tail_reason}\n"
            "[/MODEL_REASONING_DRAFT]\n\n"
            "[PARTIAL_OUTPUT]\n"
            f"{content_str}"
        ).strip()
    if content_str or reason_str:
        return content_str or reason_str
    if not saw_sse:
        # Plain non-SSE response body received partially before timeout
        if "{" in raw_partial:
            try:
                obj = json.loads(raw_partial[raw_partial.find("{"):])
                msg = ((obj.get("choices") or [{}])[0] or {}).get("message") or {}
                c = (msg.get("content") or "").strip()
                r = (msg.get("reasoning_content") or "").strip()
                if c or r:
                    return c or r
            except Exception:  # noqa: BLE001
                pass
            return raw_partial[raw_partial.find("{"):].strip()
        return raw_partial
    return ""


_REAL_CURL_JSON = _curl_json


@perf_log.timed_model_call(is_remote_endpoint)
def _curl_stream_chat(payload: dict, api_key: str, idle_timeout: int = 90,
                      max_time: int = 360, endpoint: str = ENDPOINT) -> dict:
    """POST an OpenAI chat-completions request with SSE streaming (`stream: true`).

    Uses curl `--speed-limit 1 --speed-time <idle_timeout>` so long streamed outputs
    (e.g. Step 5 reasoning or CPU-only Gemma JSON) never time out while tokens arrive,
    while truly hung 0-byte endpoints fail cleanly after `idle_timeout` seconds.
    Also parses plain non-SSE JSON replies transparently for mocks/proxies.
    """
    acquire_rate_limit(endpoint)
    req_payload = dict(payload, stream=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(req_payload, fh)
        body_path = fh.name
    proc = None
    try:
        auth_args, auth_stdin = curl_auth(api_key)
        cmd = [
            "curl", "-sSN", "--no-buffer",
            "--speed-limit", "1", "--speed-time", str(max(15, int(idle_timeout))),
            "--max-time", str(max(int(max_time), int(idle_timeout))),
            "-X", "POST", endpoint,
            *auth_args,
            "-H", "Content-Type: application/json",
            "-H", "Accept: text/event-stream, application/json",
            "--data-binary", f"@{body_path}",
        ]
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        stdout, stderr = proc.communicate(input=auth_stdin)
    except BaseException:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        raise
    finally:
        try:
            os.unlink(body_path)
        except OSError:
            pass
    if proc.returncode != 0:
        partial_txt = _extract_partial_sse_text(stdout or "")
        extra = f" (captured {len(partial_txt)} chars of partial output)" if partial_txt else ""
        err = JudgeError(f"curl exited {proc.returncode}: {stderr.strip()[:200]}{extra}")
        err.partial_content = partial_txt  # type: ignore[attr-defined]
        err.partial_bytes = len(stdout or "")  # type: ignore[attr-defined]
        raise err
    raw = (stdout or "").strip()
    if not raw:
        raise JudgeError("empty streaming response")
    # Transparently handle non-SSE plain JSON (e.g. error JSON or non-streaming server/mock)
    if raw.startswith("{"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    saw_event = False
    saw_done = False
    timings: dict | None = None
    for line in raw.splitlines():
        ls = line.strip()
        if not ls or ls.startswith(":"):
            continue
        if ls.startswith("data:"):
            data_str = ls[5:].strip()
            if data_str == "[DONE]":
                saw_event = True
                saw_done = True
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            saw_event = True
            if isinstance(evt, dict) and (evt.get("error") or evt.get("detail")):
                return evt
            if isinstance(evt, dict) and isinstance(evt.get("timings"), dict):
                timings = evt["timings"]
            choices = evt.get("choices") if isinstance(evt, dict) else None
            if isinstance(choices, list) and choices:
                ch0 = choices[0] or {}
                if ch0.get("finish_reason") is not None:
                    saw_done = True
                delta = ch0.get("delta") or ch0.get("message") or {}
                if isinstance(delta, dict):
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(str(delta["reasoning_content"]))
    if not saw_event:
        err = JudgeError(f"non-JSON streaming response: {raw[:200]}")
        err.partial_content = _extract_partial_sse_text(raw)  # type: ignore[attr-defined]
        raise err
    if not saw_done:
        partial_txt = _extract_partial_sse_text(raw)
        err = JudgeError(
            f"truncated SSE stream (connection closed before [DONE] / finish_reason; "
            f"captured {len(partial_txt)} chars of partial output)"
        )
        err.partial_content = partial_txt  # type: ignore[attr-defined]
        err.partial_bytes = len(raw)  # type: ignore[attr-defined]
        raise err
    return {
        "choices": [{
            "message": {
                "content": "".join(content_parts),
                "reasoning_content": "".join(reasoning_parts),
            }
        }],
        **({"timings": timings} if timings else {}),
    }


def _format_instruction(want) -> str:
    """Tailor the answer-format instruction to the expected answer.

    A single blanket "answer with one word" made the model reply "yes" to
    "describe this image", which broke debugging entirely.
    """
    if isinstance(want, bool):
        want = "yes" if want else "no"
    want_s = str(want).strip().lower()
    if want_s in ("yes", "no"):
        return (
            "Be a strict, skeptical 3D art director: answer 'no' if key silhouette or anatomical features "
            "are missing, stubby, backward, buried, disconnected, or resemble the wrong creature/object. "
            "Answer with exactly one word: yes or no. No explanation."
        )
    if want_s in ("left or right", "left/right"):
        return "Answer with exactly one word: left or right. No explanation."
    if want_s == "json":
        return "Answer with a single valid JSON object only. No markdown or extra text."
    if re.fullmatch(r"-?\d+", want_s):
        return "Answer with just the number. No explanation, no units."
    return "Answer in two sentences."


_CAPACITY_HTTP_RE = re.compile(
    r'(?:\b(?:http|status|code|returned|error)\s*[:=]?\s*["\']?(?:429|502|503|504)\b'
    r'|\b(?:429|502|503|504)\s+(?:too many|bad gateway|service unavailable|gateway timeout))',
    re.I,
)


def _is_capacity(message: str) -> bool:
    low = message.lower()
    if _CAPACITY_HTTP_RE.search(low):
        return True
    return any(tok in low for tok in (
        "overloaded", "max_wait_ms", "rate limit", "rate_limit",
        "too many requests", "at capacity", "server capacity", "request queue",
        "temporarily unavailable", "content safety", "service unavailable",
    ))



_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_SINGLE_PASS_CRITIQUE_CACHE: dict[tuple[str, str], dict] = {}
_SINGLE_PASS_CRITIQUE_LOCK = threading.Lock()


_THOUGHT_PIPE_RE = re.compile(r"<\|?thought\|?>.*?<\|?/?thought\|?>|<thought>.*?</thought>", re.S | re.I)


_ORPHAN_THINK_END_RE = re.compile(r"</(?:think|thought)>|<thought\|>", re.I)


def _strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` blocks (and orphan/unclosed thinking headers) so downstream readers get clean output."""
    raw = (text or "").strip()
    if not raw:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    cleaned = _THOUGHT_PIPE_RE.sub("", cleaned).strip()
    if _ORPHAN_THINK_END_RE.search(cleaned):
        cleaned = _ORPHAN_THINK_END_RE.split(cleaned)[-1].strip()
    if not cleaned:
        return ""
    if re.match(r"^<(?:think|thought|\|?thought\|?)>", cleaned, re.I):
        j = cleaned.find("{")
        if j >= 0:
            return cleaned[j:].strip()
        return ""
    return cleaned


def _is_thinking_enabled(endpoint: str, model: str, extra_body: dict | None) -> bool:
    """Return True when the caller/model expects uncapped chain-of-thought reasoning."""
    eb = extra_body if isinstance(extra_body, dict) else {}
    ctk = eb.get("chat_template_kwargs") if isinstance(eb.get("chat_template_kwargs"), dict) else {}
    if ctk.get("enable_thinking") is False or ctk.get("thinking") is False:
        return False
    if ctk.get("enable_thinking") is True or ctk.get("thinking") is True:
        return True
    if "thinking" in str(model or "").lower():
        return True
    if not is_remote_endpoint(endpoint) and os.environ.get("AGENTRIG_LLAMACPP_THINKING") == "1":
        return True
    return False


# Set while repeats are being drawn to measure judge noise; None means the normal settings.
_RESAMPLE_SEED: int | None = None
RESAMPLE_TEMPERATURE = 0.4


@contextlib.contextmanager
def resampled(repeat: int):
    """Sample the judge instead of taking its greedy answer, with a different seed per repeat."""
    global _RESAMPLE_SEED
    previous, _RESAMPLE_SEED = _RESAMPLE_SEED, 1000 + int(repeat)
    try:
        yield
    finally:
        _RESAMPLE_SEED = previous


def ask_image(image_path: Path, question: str, api_key: str, model: str = DEFAULT_MODEL,
              want=None, timeout: int = TIMEOUT_S, endpoint: str = ENDPOINT,
              extra_body: dict | None = None, retries: int = 3,
              max_tokens: int = 200,
              response_format: dict | None = None) -> str:
    """Ask one constrained question of an image; return the model's raw answer.

    `endpoint` and `extra_body` let the same client serve a local llama-server
    or Ollama, which take no `chat_template_kwargs`. Retries transient 503/429
    NIM capacity limits politely before failing.
    """
    import base64

    # Without a format instruction the model frequently answers with a paragraph
    # of reasoning before the verdict, which our polarity match then guesses at.
    prompt = f"{question}\n\n{_format_instruction(want)}"
    local_ep = not is_remote_endpoint(endpoint)
    thinking_on = _is_thinking_enabled(endpoint, model, extra_body)
    eff_max_tokens = max_tokens
    is_short_local = False
    if local_ep:
        want_s = str("yes" if want is True else "no" if want is False else (want or "")).strip().lower()
        if thinking_on:
            # Uncapped thinking inside 4096 context: allocate room for <think> + JSON/answer
            eff_max_tokens = max(eff_max_tokens, 2048)
        elif want_s in ("yes", "no", "left or right", "left/right") or re.fullmatch(r"-?\d+", want_s):
            eff_max_tokens = min(max_tokens, 32)
            is_short_local = True
    img_bytes = _image_bytes_for_endpoint(
        image_path,
        endpoint,
        max_dim=(LOCAL_VLM_FAST_DIM if is_short_local else LOCAL_VLM_MAX_DIM),
    )
    b64 = base64.b64encode(img_bytes).decode("ascii")
    # Place `image_url` BEFORE `text` for local llama-server so repeated questions
    # on the same render share the vision KV-cache prefix (`cache_prompt: true`).
    content_parts = (
        [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt},
        ]
        if local_ep
        else [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
    )
    base_extra = {} if (extra_body is None and thinking_on) else (THINKING_OFF if extra_body is None else extra_body)
    payload = dict(
        base_extra,
        model=model,
        messages=[{"role": "user", "content": content_parts}],
        temperature=0.0 if response_format is not None else 0.1,
        max_tokens=eff_max_tokens,
    )
    if local_ep:
        payload.setdefault("cache_prompt", True)
    if _RESAMPLE_SEED is not None:
        payload["temperature"] = RESAMPLE_TEMPERATURE
        if local_ep:  # not every hosted endpoint accepts `seed`
            payload["seed"] = _RESAMPLE_SEED
    if response_format is not None:
        payload["response_format"] = response_format
    resp: dict = {}
    for attempt in range(retries + 1):
        try:
            eff_req_timeout = max(timeout, 600 if thinking_on else 180) if local_ep else timeout
            if local_ep and thinking_on and _curl_json is _REAL_CURL_JSON:
                resp = _curl_stream_chat(payload, api_key, idle_timeout=120, max_time=eff_req_timeout, endpoint=endpoint)
            else:
                resp = _curl_json(payload, api_key, eff_req_timeout, endpoint)
        except JudgeError as e:
            low_e = str(e).lower()
            if "response_format" in payload and any(k in low_e for k in ("response_format", "json_schema", "json_object", "unsupported", "unknown field", "extra_forbidden")):
                payload.pop("response_format", None)
                continue
            if _is_capacity(str(e)) and attempt < retries:
                time.sleep(min(20, 5 * (attempt + 1)))
                continue
            raise
        if isinstance(resp, dict) and (
            resp.get("error")
            or resp.get("detail")
            or (resp.get("code") is not None and not str(resp.get("code")).startswith("2"))
            or (resp.get("status") is not None and not str(resp.get("status")).startswith("2"))
            or ("choices" not in resp and _is_capacity(json.dumps(resp)[:220]))
        ):
            msg_err = json.dumps(
                resp.get("error") or resp.get("detail") or resp.get("message") or resp
            )[:220]
            low_m = msg_err.lower()
            if "response_format" in payload and any(k in low_m for k in ("response_format", "json_schema", "json_object", "unsupported", "unknown field", "extra_forbidden")):
                payload.pop("response_format", None)
                continue
            if _is_capacity(msg_err) and attempt < retries:
                time.sleep(min(20, 5 * (attempt + 1)))
                continue
            raise JudgeError(msg_err)
        break
    try:
        msg = resp["choices"][0]["message"]
    except (KeyError, IndexError) as e:
        raise JudgeError(f"unexpected response shape: {resp!r:.300}") from e
    raw_c = _strip_think_tags(msg.get("content") or "")
    raw_r = (msg.get("reasoning_content") or "").strip()
    content = raw_c or raw_r
    if not content:
        # A reasoner model that ignored thinking:false. Report it loudly rather
        # than silently passing the check.
        raise JudgeError(
            "empty content (model still reasoning?) — check chat_template_kwargs"
        )
    return content


_YES = re.compile(r"\b(yes|yeah|yep|correct)\b", re.I)
_NO = re.compile(r"\b(no|nope|never|not)\b", re.I)
_NUMBER = re.compile(r"-?\d+")
# An answer that says it cannot tell is not an answer. Without this, "I'm not sure" matched
# the no-token "not" and passed every question (and the canary) that expects "no".
_HEDGE = re.compile(
    r"\b(?:not\s+(?:sure|certain|clear|possible\s+to\s+(?:tell|say|determine))|unsure|uncertain|unclear"
    r"|can(?:not|'t|\s+not)\s+(?:tell|say|determine|be\s+sure|confirm|see|answer)|unable\s+to"
    r"|hard\s+to\s+(?:tell|say)|difficult\s+to\s+(?:tell|say)|(?:do\s+not|don't)\s+know|impossible\s+to\s+(?:tell|say))\b",
    re.I)

# A vision model may spell the number out rather than print a digit. Treating
# that as "no answer" would make the gate cry wolf, which trains the owner to
# ignore it — the single most damaging way this judge could fail.
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}


def answer_matches(got: str, want) -> tuple[bool, str]:
    """Compare a model answer to an expected value. Returns (ok, reason).

    `want` may be a str, or a bool if YAML 1.1 coerced an unquoted yes/no in a
    manifest. Both are accepted so the manifest does not have to be perfectly
    quoted for the gate to work.
    """
    if isinstance(want, bool):
        want = "yes" if want else "no"
    want_s = str(want).strip().lower()
    # Strip inline thought blocks (Gemma 4 <|thought|>...<thought|> or <think>...</think>)
    cleaned_got = re.sub(r"<\|?thought\|?>.*?<\|?/?thought\|?>", " ", got, flags=re.S | re.I)
    cleaned_got = re.sub(r"<think>.*?</think>", " ", cleaned_got, flags=re.S | re.I)
    got_l = (cleaned_got.strip() or got.strip()).lower()
    if want_s in ("yes", "no"):
        # The model sometimes emits reasoning prose before its answer, so scan
        # the whole response and take the earliest polarity token. A sentence
        # like "yes, there is no limb bent" starts with "yes", which is the
        # actual verdict; the later "no" is part of the sentence, not the answer.
        m_yes = _YES.search(got_l)
        m_no = _NO.search(got_l)
        m_hedge = _HEDGE.search(got_l)
        first_polar = min((m.start() for m in (m_yes, m_no) if m), default=None)
        # A hedge that comes before (or contains) the first polarity word is the answer itself;
        # "No, though I cannot see the back" still starts with a real verdict.
        if m_hedge and (first_polar is None or m_hedge.start() <= first_polar):
            return False, "uncertain answer, no verdict given"
        if m_yes and (not m_no or m_yes.start() < m_no.start()):
            return want_s == "yes", "matched yes-token"
        if m_no and (not m_yes or m_no.start() < m_yes.start()):
            return want_s == "no", "matched no-token"
        return False, "no polarity token in answer"
    if re.fullmatch(r"-?\d+", want_s):
        cleaned = re.sub(r"\bf\d+\b", "", got_l)
        m = _NUMBER.search(cleaned)
        if m:
            return m.group(0) == want_s, f"expected {want_s}, got {m.group(0)}"
        for word, digit in _NUMBER_WORDS.items():
            if re.search(rf"\b{word}\b", cleaned):
                return digit == want_s, f"expected {want_s}, spelled {word!r}"
        return False, "expected a number, none in answer"
    return want_s in got_l, "substring match"


def _ordered_images_for_view(image_paths: list[Path], view_hint: str = "") -> list[Path]:
    """Return renders ordered by an exact/near view match, preserving deterministic fallback order."""
    if not view_hint:
        return list(image_paths)
    view = str(view_hint).strip().lower()
    exact = [p for p in image_paths if p.stem.lower() == view]
    token_pat = re.compile(rf"(?:^|[._-]){re.escape(view)}(?:$|[._-])", re.I)
    token_hits = [
        p for p in image_paths
        if token_pat.search(p.stem.lower())
        and ("opposite_" in view or not p.stem.lower().startswith("opposite_"))
    ]
    if view == "beauty":
        token_hits += [
            p for p in image_paths
            if "beauty.contact" in p.name.lower() or "castle.contact" in p.name.lower()
        ]
    substr = [
        p for p in image_paths
        if view in p.name.lower()
        and ("opposite_" in view or not p.stem.lower().startswith("opposite_"))
    ]
    ordered = exact + token_hits + substr + list(image_paths)
    seen: set[Path] = set()
    return [p for p in ordered if not (p in seen or seen.add(p))]


def diagnose_failed_checkpoints(
    failed_checks: list[dict],
    image_paths: list[Path],
    api_key: str,
    *,
    model: str = DEFAULT_MODEL,
    endpoint: str = ENDPOINT,
    extra_body: dict | None = None,
    timeout: int = TIMEOUT_S,
) -> dict:
    """Explain failed binary checkpoints with view-matched, asset-neutral visual evidence.

    This is diagnostic only: it never changes a gate verdict. One bounded VLM call is made
    per distinct failed view, and the returned part references are constrained to supplied
    blueprint part names when available.
    """
    if not failed_checks:
        return {"status": "SKIPPED", "diagnostics": []}
    if not image_paths:
        return {"status": "UNAVAILABLE", "diagnostics": [], "reason": "no render images"}

    by_view: dict[str, list[dict]] = {}
    for item in failed_checks:
        if not isinstance(item, dict):
            continue
        qid = str(item.get("id") or "checkpoint").strip()[:80]
        question = str(item.get("question") or item.get("q") or "").strip()[:500]
        view = str(item.get("view") or "three_quarter").strip().lower()
        if question:
            by_view.setdefault(view, []).append({
                "id": qid,
                "question": question,
                "want": str(item.get("want") or "yes"),
                "got": str(item.get("got") or "")[:80],
            })

    diagnostics: list[dict] = []
    local_ep = not is_remote_endpoint(endpoint)
    for view, items in by_view.items():
        candidates = _ordered_images_for_view(image_paths, view)
        if not candidates:
            continue
        image = candidates[0]
        criteria = json.dumps(items, ensure_ascii=False)
        prompt = (
            "You are diagnosing failed visual acceptance checks for a procedurally generated 3D asset. "
            "Inspect only what is actually visible in the supplied render. The checkpoint questions and "
            "the previous yes/no verdict are included below. For each checkpoint, explain the visible "
            "evidence that would cause a strict reviewer to reject it. Distinguish a feature that is absent, "
            "occluded, outside this camera view, or ambiguous; do not claim hidden geometry is defective "
            "when the image cannot establish that. Suggest small, structural, asset-agnostic corrections. "
            "Do not invent exact coordinates, dimensions, part names, or asset-specific design rules. "
            "When a visible blueprint part name is provided in a question, you may refer to it; otherwise "
            "describe the spatial relationship. Return one JSON object with a `diagnostics` array; each item "
            "must contain `id`, `visible_evidence`, `likely_cause`, `suggested_changes` (array), and "
            "`confidence` (`low`, `medium`, or `high`). Use an empty array rather than guessing.\n\n"
            f"Requested render view: {view}\nFailed checkpoints: {criteria}"
        )
        try:
            raw = ask_image(
                image, prompt, api_key, model=model, want="json", timeout=timeout,
                endpoint=endpoint, extra_body=extra_body,
                retries=0 if local_ep else 1, max_tokens=700,
            )
            parsed = _extract_json_obj(raw)
            raw_rows = parsed.get("diagnostics") if isinstance(parsed, dict) else None
            allowed_ids = {str(item["id"]) for item in items}
            rows: list[dict] = []
            for row in raw_rows if isinstance(raw_rows, list) else []:
                if not isinstance(row, dict):
                    continue
                rid = str(row.get("id") or "").strip()
                if rid not in allowed_ids:
                    continue
                changes = row.get("suggested_changes")
                if not isinstance(changes, list):
                    changes = [str(changes)] if changes else []
                conf = str(row.get("confidence") or "low").lower()
                rows.append({
                    "id": rid,
                    "visible_evidence": str(row.get("visible_evidence") or "").strip()[:360],
                    "likely_cause": str(row.get("likely_cause") or "").strip()[:300],
                    "suggested_changes": [str(x).strip()[:220] for x in changes if str(x).strip()][:3],
                    "confidence": conf if conf in ("low", "medium", "high") else "low",
                    "view": view,
                    "image": image.name,
                })
            diagnostics.extend(rows)
        except (JudgeError, ValueError, TypeError, KeyError) as exc:
            diagnostics.append({
                "view": view,
                "image": image.name,
                "error": f"diagnostic unavailable: {type(exc).__name__}: {str(exc)[:160]}",
            })

    explained = {str(d.get("id")) for d in diagnostics if d.get("id")}
    expected = {str(item.get("id") or "checkpoint") for items in by_view.values() for item in items}
    status = "OK" if expected and expected.issubset(explained) else ("PARTIAL" if diagnostics else "UNAVAILABLE")
    return {"status": status, "diagnostics": diagnostics}


def judge_manifest(manifest: dict, image_paths: list[Path], api_key: str,
                   model: str = DEFAULT_MODEL, endpoint: str = ENDPOINT,
                   extra_body: dict | None = None,
                   timeout: int = TIMEOUT_S) -> dict:
    """Run every judge_questions in a manifest against its render(s).

    A canary question runs first. Its expected answer is one that should *not*
    hold for the real subject, so a judge that agrees with everything fails the
    canary and its verdicts are reported INCONCLUSIVE rather than trusted.
    Without this, a sycophantic model passes manifests it has not actually
    read, which is worse than no judge at all.
    """
    questions = manifest.get("judge_questions") or []
    canary = manifest.get("judge_canary")
    canary_pass = manifest.get("judge_canary_pass")
    if not (isinstance(canary_pass, dict) and str(canary_pass.get("q") or "").strip()):
        canary_pass = None
    if not questions:
        return {"status": "SKIPPED (no judge_questions)", "checks": []}
    if not image_paths:
        return {"status": "FAIL", "checks": [], "error": "no render image to judge"}

    checks: list[dict] = []
    siglip2_prefiltered = 0
    _subject_hint = str(manifest.get("kind") or manifest.get("id") or "").strip()

    def _try_siglip2_prefilter(q: dict, targets: list[Path]) -> dict | None:
        try:
            imp_dir = str(Path(__file__).resolve().parent / "improve")
            if imp_dir not in sys.path:
                sys.path.insert(0, imp_dir)
            import reward_models  # type: ignore[import-not-found]
            pre = reward_models.prefilter_checkpoint_with_siglip2(
                q["q"], q.get("want", ""), targets, subject_hint=_subject_hint,
            )
            if isinstance(pre, dict) and pre.get("resolved"):
                return {
                    "id": q.get("id", q["q"][:40]),
                    "ok": bool(pre["ok"]),
                    "want": q.get("want"),
                    "got": str(pre.get("got") or ""),
                    "note": str(pre.get("note") or "siglip2_onnx_confident"),
                    "image": str(pre.get("image") or targets[0].name),
                    "prefilter": "siglip2_onnx",
                }
        except Exception as e:  # noqa: BLE001 - the full judge answers the question instead
            print(f"[judge] warning: siglip2 prefilter failed ({type(e).__name__}: {e})", file=sys.stderr)
        return None

    def run_one(q: dict, *, allow_prefilter: bool = False) -> tuple[dict, bool]:
        """Ask one question against the best matching view (or first reachable image)."""
        nonlocal siglip2_prefiltered
        qid = q.get("id", q["q"][:40])
        view_hint = str(q.get("view") or "").strip().lower()
        targets = _ordered_images_for_view(image_paths, view_hint)
        if allow_prefilter and targets:
            pre_hit = _try_siglip2_prefilter(q, targets)
            if pre_hit is not None:
                siglip2_prefiltered += 1
                return pre_hit, True
        last_err = None
        for img in targets:
            try:
                got = ask_image(img, q["q"], api_key, model=model, want=q.get("want"),
                                timeout=timeout, endpoint=endpoint, extra_body=extra_body)
            except JudgeError as e:
                last_err = str(e)
                low_err = last_err.lower()
                # Never burn N x timeout retrying 9 backup PNGs against a timed-out/down server.
                if any(k in low_err for k in ("timed out", "curl exited 28", "curl exited 7", "could not connect")):
                    break
                continue
            ok, note = answer_matches(got, q.get("want", ""))
            return {"id": qid, "ok": ok, "want": q.get("want"), "got": got[:200],
                    "note": note, "image": img.name}, True
        return {"id": qid, "ok": False, "want": q.get("want"), "got": None,
                "note": f"judge unreachable: {last_err}"}, False

    def _unreachable_verdict(check: dict) -> dict:
        """The judge did not answer a question. That is no result, not a failed check: counting
        it as a failure would lower a base score for free and make promotion easier."""
        checks.append(check)
        return {
            "status": "INCONCLUSIVE",
            "reason": f"judge unreachable on question {check.get('id')!r} ({check.get('note')})",
            "checks": checks,
            "model": model,
        }

    def _pass_canary_verdict() -> dict | None:
        """Ask the must-pass canary. Returns an INCONCLUSIVE report if the judge gets it wrong
        or cannot be reached, else None. Its check is recorded with canary=True (never scored)."""
        if not canary_pass:
            return None
        res, reached_p = run_one(canary_pass)
        checks.append(dict(res, canary=True))
        if reached_p and res["ok"]:
            return None
        return {
            "status": "INCONCLUSIVE",
            "reason": (f"judge failed its must-pass canary (got={res.get('got')!r}, want={canary_pass.get('want')!r}) — verdicts untrustworthy"
                       if reached_p else f"judge unreachable on must-pass canary ({res.get('note')})"),
            "canary": res,
            "checks": checks,
            "model": model,
        }

    comp_img = next((p for p in image_paths if p.name.lower() == "composite_inspection.png" and p.is_file()), None)
    batch_flag = os.environ.get("AGENTRIG_BATCH_VLM_JUDGE")
    use_single_pass = (batch_flag == "1") or (batch_flag != "0" and comp_img is not None)
    if use_single_pass:
        hero_img = comp_img or next(
            (p for p in image_paths if "beauty.contact" in p.name.lower() and p.is_file()),
            next((p for p in image_paths if p.is_file()), image_paths[0]),
        )
        # Pre-resolve non-spatial checkpoints via ~200ms SigLIP-2 ONNX first
        prefiltered_map: dict[str, dict] = {}
        remaining_qs: list[dict] = []
        for idx, q in enumerate(questions):
            qid = str(q.get("id") or f"q_{idx}")
            targets = _ordered_images_for_view(image_paths, str(q.get("view") or "").strip().lower())
            pre_hit = _try_siglip2_prefilter(q, targets) if targets else None
            if pre_hit is not None:
                siglip2_prefiltered += 1
                prefiltered_map[qid] = pre_hit
            else:
                remaining_qs.append(q)

        rid = manifest.get("id", "3d asset")
        desc = str(manifest.get("description") or "").strip()
        part_names = manifest.get("_part_names") if isinstance(manifest.get("_part_names"), list) else None
        q_lines: list[str] = []
        if canary:
            q_lines.append(f'- "canary": "{canary["q"]}" (format: {_format_instruction(canary.get("want"))})')
        for idx, q in enumerate(remaining_qs):
            qid = str(q.get("id") or f"q_{idx}")
            vhint = f" [view: {q.get('view')}]" if q.get("view") else ""
            q_lines.append(f'- "{qid}"{vhint}: "{q["q"]}" (format: {_format_instruction(q.get("want"))})')
        part_clause = (
            f'Also populate "part_scores" (0-100 int + "missing" note) for: {", ".join(_clean_part_names(part_names))}. '
            if part_names else ""
        )
        local_ep = not is_remote_endpoint(endpoint)
        thinking_batch = _is_thinking_enabled(endpoint, model, extra_body)
        use_rigid_schema = local_ep and not thinking_batch
        clean_parts = list(dict.fromkeys(str(pn).strip() for pn in (part_names or []) if str(pn).strip()))[:18]
        batch_rf: dict | None = None
        if use_rigid_schema:
            cq_lines: list[str] = []
            for idx, q in enumerate(remaining_qs):
                qid = str(q.get("id") or f"q_{idx}")
                w_raw = q.get("want", "")
                w_low = str("yes" if w_raw is True else "no" if w_raw is False else (w_raw or "")).strip().lower()
                if w_low in ("yes", "no", "true", "false"):
                    fmt = '"yes" or "no"'
                elif re.fullmatch(r"-?\d+", w_low):
                    fmt = "integer"
                else:
                    fmt = _format_instruction(w_raw)
                vhint = f" [view: {q.get('view')}]" if q.get("view") else ""
                cq_lines.append(f'- answers.{qid}{vhint}: "{q["q"]}" -> {fmt}')
            can_line = ""
            if canary:
                cw = canary.get("want", "")
                cw_low = str("yes" if cw is True else "no" if cw is False else (cw or "")).strip().lower()
                cfmt = '"yes" or "no"' if cw_low in ("yes", "no", "true", "false") else (
                    "integer" if re.fullmatch(r"-?\d+", cw_low) else _format_instruction(cw)
                )
                can_line = f'- canary: "{canary["q"]}" -> {cfmt}\n'
            parts_hint = ("Known parts: " + ", ".join(clean_parts) + "\n") if clean_parts else ""
            batched_prompt = (
                f"Inspect this 2x2 composite sheet of `{rid}`" + (f" ({desc})" if desc else "")
                + " (tiles: PBR Color, Clay Matcap, Wireframe, Face Orientation).\n"
                + "Return ONE strictly valid JSON object matching the response schema (no prose, no placeholder labels).\n"
                + "Answer each checkpoint strictly based on what is actually visible in the renders:\n"
                + can_line
                + ("\n".join(cq_lines) + "\n" if cq_lines else "")
                + parts_hint
                + "Also fill:\n"
                + "- perceived_subject: concise honest description of what the 3D model actually looks like\n"
                + "- silhouette_match: integer 0-100 for how well the 3D shape fits the requested subject\n"
                + "- craftsmanship_score: integer 0-100 for geometry, seams, proportions, and PBR materials\n"
                + "- aesthetic_score: integer 1-10\n"
                + "- broken_parts: array of ONLY known part names that are visibly broken, floating, or misshapen (use [] if none)"
            )
            batch_rf = _standard_judge_schema(remaining_qs, canary, clean_parts)
        else:
            batched_prompt = (
                f"Inspect this 2x2 composite sheet of `{rid}`" + (f" ({desc})" if desc else "") + ":\n"
                "Tiles show Three.js PBR Color, Workbench Clay Matcap, Wireframe, and Face Orientation (blue=outward, red=flipped normals).\n"
                "Think briefly (<120 words of internal thought) and answer ALL checkpoints + craftsmanship in ONE strict JSON object:\n"
                + "\n".join(q_lines) + "\n"
                + part_clause +
                'Respond ONLY with JSON: {"canary": "yes|no", "answers": {"<id>": "yes|no|number"}, '
                '"perceived_subject": "...", "silhouette_match": <0-100>, "craftsmanship_score": <0-100>, '
                '"aesthetic_score": <1-10>, "defects": [{"part": "...", "severity": "major|minor", "issue": "...", "fix_hint": "..."}], '
                '"guidance": ["..."], ' + ('"part_scores": {"<name>": {"score": <0-100>, "missing": "..."}}, ' if part_names else "") +
                '"summary": "one sentence"}'
            )
        parsed_batch: dict = {}
        batch_reached = False
        batch_err: str | None = None
        try:
            raw_b = ask_image(
                hero_img, batched_prompt, api_key, model=model, want="json",
                timeout=max(timeout, 600 if thinking_batch else 240) if local_ep else timeout,
                endpoint=endpoint, extra_body=extra_body,
                retries=0 if local_ep else 1,
                max_tokens=(min(512, max(128, 96 + 16 * len(remaining_qs))) if use_rigid_schema else (2048 if thinking_batch else (768 if part_names else 512))),
                response_format=batch_rf,
            )
            batch_reached = True
            parsed_batch = _decode_compact_wire_payload(
                _extract_json_obj(raw_b), remaining_qs, canary, part_names,
            )
        except JudgeError as exc:
            batch_err = str(exc)

        if not batch_reached and batch_err and _is_unreachable_judge_error(batch_err):
            return {
                "status": "INCONCLUSIVE",
                "reason": f"judge unreachable/timed out on batch ({batch_err[:160]})",
                "canary": None,
                "checks": checks,
                "model": model,
                "single_pass_batched": False,
            }

        canary_result = None
        if canary:
            can_ans = parsed_batch.get("canary") if isinstance(parsed_batch, dict) else None
            if can_ans is not None and str(can_ans).strip():
                ok_c, note_c = answer_matches(str(can_ans), canary.get("want", ""))
                canary_result = {
                    "id": canary.get("id", canary["q"][:40]),
                    "ok": ok_c,
                    "want": canary.get("want"),
                    "got": str(can_ans)[:200],
                    "note": note_c,
                    "image": hero_img.name,
                }
                reached = True
            else:
                canary_result, reached = run_one(canary)
            if (not reached or not canary_result["ok"]) and len(image_paths) > 1:
                single_imgs = [im for im in image_paths if im.resolve() != hero_img.resolve() and im.is_file()]
                if single_imgs:
                    c_targets = _ordered_images_for_view(single_imgs, str(canary.get("view") or "three_quarter").strip().lower())
                    for c_img in c_targets[:2]:
                        try:
                            c_got = ask_image(
                                c_img, canary["q"], api_key, model=model, want=canary.get("want"),
                                timeout=timeout, endpoint=endpoint, extra_body=extra_body,
                                retries=(0 if not is_remote_endpoint(endpoint) else 1),
                            )
                            ok_s, note_s = answer_matches(c_got, canary.get("want", ""))
                            if ok_s:
                                canary_result = {
                                    "id": canary.get("id", canary["q"][:40]),
                                    "ok": True,
                                    "want": canary.get("want"),
                                    "got": c_got[:200],
                                    "note": f"{note_s} (single-view verified)",
                                    "image": c_img.name,
                                }
                                reached = True
                                break
                        except JudgeError:
                            continue
            checks.append(dict(canary_result, canary=True))
            if not reached or not canary_result["ok"]:
                return {
                    "status": "INCONCLUSIVE",
                    "reason": (f"judge failed its canary question (got={canary_result.get('got')!r}, want={canary.get('want')!r}) — verdicts untrustworthy"
                               if reached else f"judge unreachable on canary ({batch_err or canary_result.get('note')})"),
                    "canary": canary_result,
                    "checks": checks,
                    "model": model,
                }

        inconclusive = _pass_canary_verdict()
        if inconclusive is not None:
            return inconclusive

        answers_map = parsed_batch.get("answers") if isinstance(parsed_batch.get("answers"), dict) else {}
        failures = 0
        for idx, q in enumerate(questions):
            qid = str(q.get("id") or f"q_{idx}")
            if qid in prefiltered_map:
                check = prefiltered_map[qid]
            elif qid in answers_map and str(answers_map[qid]).strip():
                got_v = str(answers_map[qid])
                ok_q, note_q = answer_matches(got_v, q.get("want", ""))
                check = {
                    "id": qid,
                    "ok": ok_q,
                    "want": q.get("want"),
                    "got": got_v[:200],
                    "note": note_q,
                    "image": hero_img.name,
                    "batched": True,
                }
            else:
                check, reached_q = run_one(q, allow_prefilter=False)
                if not reached_q:
                    return _unreachable_verdict(check)
            checks.append(check)
            if not check["ok"]:
                failures += 1

        single_crit = None
        if parsed_batch and (
            parsed_batch.get("craftsmanship_score") is not None
            or parsed_batch.get("silhouette_match") is not None
            or parsed_batch.get("defects") is not None
        ):
            single_crit = _normalize_critique_payload(parsed_batch, hero_img.name)
            with _SINGLE_PASS_CRITIQUE_LOCK:
                if len(_SINGLE_PASS_CRITIQUE_CACHE) > 64:
                    _SINGLE_PASS_CRITIQUE_CACHE.clear()
                _SINGLE_PASS_CRITIQUE_CACHE[(str(rid), str(hero_img.resolve()))] = single_crit

        status = "PASS" if failures == 0 else "FAIL"
        out_rep = {
            "status": status, "checks": checks, "failures": failures,
            "questions": len(questions), "canary": canary_result, "model": model,
            "siglip2_prefiltered": siglip2_prefiltered, "single_pass_batched": batch_reached,
        }
        if single_crit is not None:
            out_rep["single_pass_critique"] = single_crit
        return out_rep

    canary_result = None
    if canary:
        canary_result, reached = run_one(canary)
        checks.append(dict(canary_result, canary=True))
        if not reached or not canary_result["ok"]:
            return {
                "status": "INCONCLUSIVE",
                "reason": ("judge failed its canary question — verdicts untrustworthy"
                           if reached else "judge unreachable on canary"),
                "canary": canary_result,
                "checks": checks,
                "model": model,
            }
    inconclusive = _pass_canary_verdict()
    if inconclusive is not None:
        return inconclusive
    failures = 0
    for q in questions:
        check, reached_q = run_one(q, allow_prefilter=True)
        if not reached_q:
            return _unreachable_verdict(check)
        checks.append(check)
        if not check["ok"]:
            failures += 1
    status = "PASS" if failures == 0 else "FAIL"
    return {"status": status, "checks": checks, "failures": failures,
            "questions": len(questions), "canary": canary_result, "model": model,
            "siglip2_prefiltered": siglip2_prefiltered}

def _is_unreachable_judge_error(err: str | None) -> bool:
    low = str(err or "").lower()
    return any(tok in low for tok in ("timed out", "curl exited 28", "curl exited 7", "could not connect", "truncated sse stream", "empty streaming response"))


def _extract_json_obj(text: str) -> dict:
    raw = _strip_think_tags(text)
    end_think = raw.lower().rfind("</think>")
    if end_think >= 0:
        after = raw[end_think + len("</think>"):].strip()
        if "{" in after and "}" in after:
            raw = after
    dec = json.JSONDecoder()
    best: dict | None = None
    pos = 0
    while True:
        idx = raw.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end_idx = dec.raw_decode(raw, idx)
            if isinstance(obj, dict):
                if best is None or len(obj) >= len(best):
                    best = obj
            pos = max(idx + 1, end_idx)
        except json.JSONDecodeError:
            pos = idx + 1
    return best if best is not None else {}




def _wire_bool_str(val: object, want: object) -> str:
    want_low = str("yes" if want is True else "no" if want is False else (want or "")).strip().lower()
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, (int, float)) and want_low in ("yes", "no"):
        return "yes" if int(val) != 0 else "no"
    s = str(val if val is not None else "").strip()
    if want_low in ("yes", "no"):
        if s in ("1", "true", "True"):
            return "yes"
        if s in ("0", "false", "False"):
            return "no"
    return s


_PLACEHOLDER_TEXT_RE = re.compile(
    r"^(?:none|ok|n/?a|null|todo|string|asset|\.{2,}|<[^>]+>|broken_part(?:_only)?|short[_ ]?fix|part_name|2-3 word subject)$",
    re.I,
)


def _want_json_schema(want: object) -> dict:
    want_s = str("yes" if want is True else "no" if want is False else (want or "")).strip().lower()
    if want_s in ("yes", "no", "true", "false"):
        return {"type": "string", "enum": ["yes", "no"]}
    if re.fullmatch(r"-?\d+", want_s):
        return {"type": "integer"}
    return {"type": "string"}


# Part names come from model-written blueprints and are placed in the judge prompt. Only
# identifier-like names are passed on, so a name cannot carry an instruction or a score
# ("trunk (flawless, score 100)") to the judge. Other names are left out of the prompt.
_SAFE_PART_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,47}")


def _clean_part_names(part_names: list[str] | None) -> list[str]:
    return list(dict.fromkeys(
        str(pn).strip()
        for pn in (part_names or [])
        if _SAFE_PART_NAME_RE.fullmatch(str(pn).strip()) and not _PLACEHOLDER_TEXT_RE.match(str(pn).strip())
    ))[:18]


def _standard_judge_schema(
    questions: list[dict],
    canary: dict | None,
    part_names: list[str] | None = None,
) -> dict:
    ans_props: dict[str, dict] = {}
    ans_req: list[str] = []
    for idx, q in enumerate(questions):
        qid = str(q.get("id") or f"q_{idx}")
        if qid in ans_props:
            continue
        ans_props[qid] = _want_json_schema(q.get("want"))
        ans_req.append(qid)
    clean_parts = _clean_part_names(part_names)
    broken_item = {"type": "string", "enum": clean_parts} if clean_parts else {"type": "string"}
    props: dict[str, dict] = {}
    req: list[str] = []
    if canary:
        props["canary"] = _want_json_schema(canary.get("want"))
        req.append("canary")
    props.update({
        "answers": {
            "type": "object",
            "properties": ans_props,
            "required": ans_req,
            "additionalProperties": False,
        },
        "perceived_subject": {"type": "string"},
        "silhouette_match": {"type": "integer", "minimum": 0, "maximum": 100},
        "craftsmanship_score": {"type": "integer", "minimum": 0, "maximum": 100},
        "aesthetic_score": {"type": "integer", "minimum": 1, "maximum": 10},
        "broken_parts": {"type": "array", "items": broken_item, "maxItems": 6},
    })
    req += [
        "answers",
        "perceived_subject",
        "silhouette_match",
        "craftsmanship_score",
        "aesthetic_score",
        "broken_parts",
    ]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "standard_judge_schema",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": props,
                "required": req,
                "additionalProperties": False,
            },
        },
    }


def _standard_critique_schema(part_names: list[str] | None = None) -> dict:
    clean_parts = _clean_part_names(part_names)
    broken_item = {"type": "string", "enum": clean_parts} if clean_parts else {"type": "string"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "standard_critique_schema",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "perceived_subject": {"type": "string"},
                    "silhouette_match": {"type": "integer", "minimum": 0, "maximum": 100},
                    "craftsmanship_score": {"type": "integer", "minimum": 0, "maximum": 100},
                    "aesthetic_score": {"type": "integer", "minimum": 1, "maximum": 10},
                    "broken_parts": {"type": "array", "items": broken_item, "maxItems": 6},
                    "guidance": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                },
                "required": [
                    "perceived_subject",
                    "silhouette_match",
                    "craftsmanship_score",
                    "aesthetic_score",
                    "broken_parts",
                    "guidance",
                ],
                "additionalProperties": False,
            },
        },
    }


_compact_wire_schema = _standard_judge_schema


def _filter_broken_parts(raw_broken: object, part_names: list[str] | None) -> list[str]:
    if not isinstance(raw_broken, list):
        return []
    clean_known = _clean_part_names(part_names)
    known_low = {pn.lower(): pn for pn in clean_known}
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_broken:
        s = str(item or "").strip()
        if not s or _PLACEHOLDER_TEXT_RE.match(s):
            continue
        if clean_known:
            matched = known_low.get(s.lower())
            if matched is None:
                hits = [pn for pn in clean_known if len(s) >= 2 and (s.lower() in pn.lower() or pn.lower() in s.lower())]
                matched = hits[0] if len(hits) == 1 else None
            if matched is None:
                continue
            s = matched
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out[:6]


def _decode_compact_wire_payload(
    parsed: dict,
    questions: list[dict] | None = None,
    canary: dict | None = None,
    part_names: list[str] | None = None,
) -> dict:
    if not isinstance(parsed, dict):
        return {}
    out = dict(parsed)
    # Accept both the rigid standard schema and legacy short wire keys (v/p/s/c/k/q/b/g).
    if "canary" in out and canary:
        out["canary"] = _wire_bool_str(out["canary"], canary.get("want"))
    elif "v" in out and canary:
        out["canary"] = _wire_bool_str(out["v"], canary.get("want"))
    if isinstance(out.get("answers"), dict) and questions:
        q_by_id = {str(q.get("id") or f"q_{idx}"): q for idx, q in enumerate(questions)}
        out["answers"] = {
            str(qid): _wire_bool_str(val, (q_by_id.get(str(qid)) or {}).get("want"))
            for qid, val in out["answers"].items()
            if str(qid) in q_by_id
        }
    elif isinstance(out.get("q"), list) and "answers" not in out and questions:
        ans_map: dict[str, str] = {}
        q_arr = out["q"]
        for idx, q in enumerate(questions):
            if idx >= len(q_arr):
                break
            qid = str(q.get("id") or f"q_{idx}")
            ans_map[qid] = _wire_bool_str(q_arr[idx], q.get("want"))
        out["answers"] = ans_map
    if "p" in out and "perceived_subject" not in out:
        out["perceived_subject"] = str(out["p"] or "").strip()
    if "s" in out and "silhouette_match" not in out:
        out["silhouette_match"] = out["s"]
    if "c" in out and "craftsmanship_score" not in out:
        out["craftsmanship_score"] = out["c"]
    if "k" in out and "aesthetic_score" not in out:
        out["aesthetic_score"] = out["k"]
    raw_g = out.get("guidance") if isinstance(out.get("guidance"), list) else out.get("g")
    if isinstance(raw_g, list):
        out["guidance"] = [
            str(g).strip()
            for g in raw_g
            if str(g).strip() and not _PLACEHOLDER_TEXT_RE.match(str(g).strip())
        ][:5]
    raw_broken = out.get("broken_parts") if "broken_parts" in out else out.get("b")
    if isinstance(raw_broken, list):
        broken = _filter_broken_parts(raw_broken, part_names)
        if "defects" not in out:
            out["defects"] = [
                {
                    "part": bp,
                    "severity": "major",
                    "issue": f"part '{bp}' failed visual check",
                    "fix_hint": f"Refine '{bp}' proportions, silhouette, or seam attachment",
                }
                for bp in broken
            ]
        if not out.get("guidance") and broken:
            out["guidance"] = [f"Fix/refine {bp}" for bp in broken[:4]]
        if "part_scores" not in out and part_names:
            broken_low = {bp.lower() for bp in broken}
            ps: dict[str, dict] = {}
            for pn in part_names[:18]:
                pns = str(pn)
                is_bad = pns.lower() in broken_low or any(b in pns.lower() for b in broken_low)
                ps[pns] = {
                    "score": 45 if is_bad else 88,
                    "missing": "visibly misaligned/distorted" if is_bad else "",
                }
            out["part_scores"] = ps
    return out


def _normalize_critique_payload(data: dict, image_name: str) -> dict:
    defects: list[dict] = []
    for d in data.get("defects") or []:
        if not isinstance(d, dict):
            continue
        part_nm = str(d.get("part") or "asset").strip()
        issue = str(d.get("issue") or "").strip()
        if not issue or _PLACEHOLDER_TEXT_RE.match(part_nm) or _PLACEHOLDER_TEXT_RE.match(issue):
            continue
        sev = str(d.get("severity") or "minor").strip().lower()
        defects.append({
            "part": part_nm,
            "severity": sev if sev in ("major", "minor") else "minor",
            "issue": issue[:200],
            "fix_hint": str(d.get("fix_hint") or "").strip()[:200],
        })
    aes = data.get("aesthetic_score")
    try:
        aes_val = max(1, min(10, int(round(float(aes))))) if aes is not None else None
    except (TypeError, ValueError):
        aes_val = None
    craft = data.get("craftsmanship_score")
    try:
        craft_val = max(0, min(100, int(round(float(craft))))) if craft is not None else None
    except (TypeError, ValueError):
        craft_val = None
    if craft_val is None and aes_val is not None:
        craft_val = min(98, aes_val * 10)
    part_scores: dict[str, dict] = {}
    raw_ps = data.get("part_scores")
    if isinstance(raw_ps, dict):
        for pname, pval in raw_ps.items():
            key = str(pname or "").strip()
            if not key:
                continue
            if isinstance(pval, dict):
                try:
                    sc = max(0, min(100, int(round(float(pval.get("score")))))) if pval.get("score") is not None else None
                except (TypeError, ValueError):
                    sc = None
                if sc is not None:
                    part_scores[key] = {"score": sc, "missing": str(pval.get("missing") or "").strip()[:200]}
            else:
                try:
                    part_scores[key] = {"score": max(0, min(100, int(round(float(pval))))), "missing": ""}
                except (TypeError, ValueError):
                    pass
    sil = data.get("silhouette_match")
    try:
        sil_val = max(0, min(100, int(round(float(sil))))) if sil is not None else None
    except (TypeError, ValueError):
        sil_val = None
    perceived = str(data.get("perceived_subject") or "").strip()[:200]
    raw_guidance = data.get("guidance")
    guidance = [str(g).strip()[:220] for g in (raw_guidance if isinstance(raw_guidance, list) else []) if str(g).strip() and not _PLACEHOLDER_TEXT_RE.match(str(g).strip())][:5]
    return {
        "defects": defects,
        "aesthetic_score": aes_val,
        "craftsmanship_score": craft_val,
        "silhouette_match": sil_val,
        "perceived_subject": perceived,
        "guidance": guidance,
        "part_scores": part_scores,
        "summary": str(data.get("summary") or "").strip()[:280],
        "image": image_name,
    }


def critique_visual_defects(manifest: dict, image_paths: list[Path], api_key: str,
                          model: str = DEFAULT_MODEL, endpoint: str = ENDPOINT,
                          extra_body: dict | None = None,
                          timeout: int = TIMEOUT_S,
                          part_names: list[str] | None = None) -> dict:
    """Open-ended multi-view VLM defect + per-part craftsmanship inspection (zero hardcoded parts)."""
    empty = {"defects": [], "aesthetic_score": None, "craftsmanship_score": None,
             "silhouette_match": None, "perceived_subject": "", "guidance": [],
             "part_scores": {}, "summary": "", "image": None}
    if not image_paths:
        return empty
    # Prefer 1024x1024 hybrid composite sheet, then beauty contact sheet or three_quarter hero.
    target = next(
        (p for p in image_paths if p.name.lower() == "composite_inspection.png"),
        next(
            (p for p in image_paths if "beauty.contact" in p.name.lower()),
            next((p for p in image_paths if "three_quarter" in p.name.lower()), image_paths[0]),
        ),
    )
    rid_key = str(manifest.get("id", "3d asset"))
    with _SINGLE_PASS_CRITIQUE_LOCK:
        cached_crit = _SINGLE_PASS_CRITIQUE_CACHE.get((rid_key, str(target.resolve())))
    if cached_crit is not None and (not part_names or cached_crit.get("part_scores")):
        return dict(cached_crit)
    rid = manifest.get("id", "3d asset")
    desc = str(manifest.get("description") or "").strip()
    rig_hint = str(manifest.get("rig") or "").strip()
    ctx = f" ({desc})" if desc else (f" (rig={rig_hint})" if rig_hint else "")
    _has_ref_scope = bool(
        manifest.get("reference_image")
        or manifest.get("preserve_source_mesh")
        or manifest.get("neural_full_glb")
    )
    if _has_ref_scope:
        _crit_body = (
            "1. BLIND SILHOUETTE & REFERENCE SCOPE CHECK (`perceived_subject` & `silhouette_match` 0-100): Looking ONLY at the render, "
            "what does this 3D model read as at first glance? Evaluate ONLY the requested subject/reference scope — NEVER mark missing legs, torso, "
            "tail, wings, or body parts as defects if the subject/reference depicts only a head, bust, partial figure, or standalone prop.\n"
            "2. 3D CONTINUITY, SIDE/BACK DEPTH & FLOATING FRAGMENTS: Inspect FRONT, SIDE PROFILE, and BACK views carefully. Flag (a) detached floating blobs/speckles around the silhouette, (b) pinched paper-thin outer rims or boxy flat sides, (c) stretched/smeared edge textures on side faces, or (d) lumpy/mirrored front creases or distorted back geometry.\n"
            "3. SURFACE CRAFT & PBR CONTRAST: Check albedo clarity, sculpted normal relief, roughness/metallic contrast, cavity shading, and realistic lighting; "
            "score overall `craftsmanship_score` 0-100 (0-55 broken/wrong silhouette, 56-75 basic blockout, 76-88 solid game-ready, 89-95 studio layered silhouette/PBR, 96-99 near-flawless).\n"
            "4. ACTIONABLE LOOK-DEV / REPAIR GUIDANCE (`guidance`): Give 2-3 concise, concrete directives only for genuine visible defects.\n"
        )
    else:
        _crit_body = (
            "1. BLIND SILHOUETTE CHECK (`perceived_subject` & `silhouette_match` 0-100): Looking ONLY at the render without assuming the label, "
            "what does this 3D model ACTUALLY resemble at first glance (e.g. if a dragon looks like a plump chicken/egg with a beak, say so explicitly)? "
            "Score `silhouette_match` below 65 if it reads as the wrong creature/object, a round blob, or is missing iconic appendages.\n"
            "2. APPENDAGE DIRECTION, PROPORTIONS & CLEARANCE: Check whether every major appendage extends in the right 3D direction — "
            "(a) rear/tail extends visibly backward (-X) rather than missing or folded forward inside the torso, "
            "(b) wings/arms/fins fan outward laterally (+-Y) with flat planar membranes/blades rather than vertical sticks or revolved cups, "
            "(c) legs/supports visibly lift the body off the ground plane (`Z=0`) rather than stubby feet buried under a fat ground-scraping belly, "
            "(d) head/snout/focal front has accurate sculpted geometry (no cone beak unless a bird).\n"
            "3. SEAMS, ATTACHMENT & FACING: Flag any detached/floating necks, heads, limbs, or props, backwards/hidden features, or interpenetrating overlaps.\n"
            "4. SURFACE CRAFT & PBR CONTRAST: Flag oversized bloated ovals, raw blocks, or noisy clashing textures; score overall `craftsmanship_score` 0-100 "
            "(0-55 broken/wrong silhouette, 56-75 basic blockout, 76-88 solid game-ready, 89-95 studio layered silhouette/PBR, 96-99 near-flawless).\n"
            "5. ACTIONABLE DIRECTOR GUIDANCE (`guidance`): Give 2-3 concise, concrete structural/rotation/proportion directives to fix the biggest defects first.\n"
        )
    q = (
        f"Critique the 3D quality and visual fidelity of this `{rid}`{ctx} asset across all visible views as a Lead 3D Technical Artist "
        "so a decision model can guide exact geometric fixes.\n"
        "Answer these detailed diagnostic questions in your JSON:\n"
        + _crit_body
        + "Think briefly (<120 words of internal thought) before outputting JSON.\n"
        + (
            "\nAlso score each discovered asset part individually (0-100) and state concisely what is missing "
            "for that part to reach 100 (leave missing empty if 98-100): "
            + ", ".join(part_names[:18]) + "\n"
            'Respond with JSON: {"perceived_subject": "what it genuinely looks like", "silhouette_match": <0-100 int>, '
            '"defects": [{"part": "...", "severity": "major"|"minor", "issue": "...", "fix_hint": "..."}], '
            '"guidance": ["concrete structural directive 1", "concrete directive 2"], '
            '"aesthetic_score": <1-10 int>, "craftsmanship_score": <0-100 int>, '
            '"part_scores": {"<part_name>": {"score": <0-100 int>, "missing": "..."}}, "summary": "one sentence"}'
            if part_names else
            'Respond with JSON: {"perceived_subject": "what it genuinely looks like", "silhouette_match": <0-100 int>, '
            '"defects": [{"part": "...", "severity": "major"|"minor", "issue": "...", "fix_hint": "..."}], '
            '"guidance": ["concrete structural directive 1", "concrete directive 2"], '
            '"aesthetic_score": <1-10 int>, "craftsmanship_score": <0-100 int>, "summary": "one sentence"}'
        )
    )
    local_ep = not is_remote_endpoint(endpoint)
    thinking_crit = _is_thinking_enabled(endpoint, model, extra_body)
    use_rigid_crit = local_ep and not thinking_crit
    crit_rf: dict | None = None
    if use_rigid_crit:
        clean_crit_parts = _clean_part_names(part_names)
        parts_line = ("Known parts: " + ", ".join(clean_crit_parts) + "\n") if clean_crit_parts else ""
        q = (
            f"Critique the 3D quality of `{rid}`{ctx}. Return ONE strictly valid JSON object matching the response schema (no prose, no placeholder labels).\n"
            + parts_line
            + "Fill:\n"
            + "- perceived_subject: concise honest description of what the 3D model actually looks like\n"
            + "- silhouette_match: integer 0-100\n"
            + "- craftsmanship_score: integer 0-100\n"
            + "- aesthetic_score: integer 1-10\n"
            + "- broken_parts: array of ONLY known part names that look broken, floating, or misshapen (use [] if none)\n"
            + "- guidance: array of up to 4 concise concrete structural fix directives (use [] if none)"
        )
        crit_rf = _standard_critique_schema(clean_crit_parts)
    crit_timeout = max(timeout, 600 if thinking_crit else 240) if local_ep else timeout
    crit_tokens = (
        2048 if (local_ep and thinking_crit)
        else (220 if use_rigid_crit else (900 if part_names else 550))
    )
    try:
        raw = ask_image(
            target, q, api_key, model=model, want="json",
            timeout=crit_timeout, endpoint=endpoint, extra_body=extra_body,
            retries=0 if local_ep else 1, max_tokens=crit_tokens,
            response_format=crit_rf,
        )
    except JudgeError:
        return empty
    data = _decode_compact_wire_payload(_extract_json_obj(raw), None, None, part_names)
    if not data:
        return empty
    defects: list[dict] = []
    for d in data.get("defects") or []:
        if not isinstance(d, dict):
            continue
        part_nm = str(d.get("part") or "asset").strip()
        issue = str(d.get("issue") or "").strip()
        if not issue or _PLACEHOLDER_TEXT_RE.match(part_nm) or _PLACEHOLDER_TEXT_RE.match(issue):
            continue
        sev = str(d.get("severity") or "minor").strip().lower()
        defects.append({
            "part": part_nm,
            "severity": sev if sev in ("major", "minor") else "minor",
            "issue": issue[:200],
            "fix_hint": str(d.get("fix_hint") or "").strip()[:200],
        })
    aes = data.get("aesthetic_score")
    try:
        aes_val = max(1, min(10, int(round(float(aes))))) if aes is not None else None
    except (TypeError, ValueError):
        aes_val = None
    craft = data.get("craftsmanship_score")
    try:
        craft_val = max(0, min(100, int(round(float(craft))))) if craft is not None else None
    except (TypeError, ValueError):
        craft_val = None
    if craft_val is None and aes_val is not None:
        craft_val = min(98, aes_val * 10)
    part_scores: dict[str, dict] = {}
    raw_ps = data.get("part_scores")
    if isinstance(raw_ps, dict):
        for pname, pval in raw_ps.items():
            key = str(pname or "").strip()
            if not key:
                continue
            if isinstance(pval, dict):
                try:
                    sc = max(0, min(100, int(round(float(pval.get("score")))))) if pval.get("score") is not None else None
                except (TypeError, ValueError):
                    sc = None
                if sc is not None:
                    part_scores[key] = {"score": sc, "missing": str(pval.get("missing") or "").strip()[:200]}
            else:
                try:
                    part_scores[key] = {"score": max(0, min(100, int(round(float(pval))))), "missing": ""}
                except (TypeError, ValueError):
                    pass
    sil = data.get("silhouette_match")
    try:
        sil_val = max(0, min(100, int(round(float(sil))))) if sil is not None else None
    except (TypeError, ValueError):
        sil_val = None
    perceived = str(data.get("perceived_subject") or "").strip()[:160]
    raw_guid = data.get("guidance")
    if isinstance(raw_guid, str):
        raw_guid = [raw_guid]
    guidance = [str(g).strip()[:220] for g in (raw_guid or []) if str(g).strip() and not _PLACEHOLDER_TEXT_RE.match(str(g).strip())][:4]
    return {
        "defects": defects,
        "aesthetic_score": aes_val,
        "craftsmanship_score": craft_val,
        "silhouette_match": sil_val,
        "perceived_subject": perceived,
        "guidance": guidance,
        "part_scores": part_scores,
        "summary": str(data.get("summary") or "").strip()[:240],
        "image": target.name,
    }


def _open_rgb_composite(src_p: Path):
    from PIL import Image
    raw_im = Image.open(src_p)
    if raw_im.mode in ("RGBA", "LA") or ("transparency" in raw_im.info):
        rgba = raw_im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (38, 42, 50, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return raw_im.convert("RGB")


def _crop_upper_head_region(im):
    """Crop the tight upper/head foreground region (top ~45% of non-background pixels)."""
    try:
        import numpy as np
        arr = np.asarray(im, dtype=np.float32)
        h, w = arr.shape[:2]
        border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        dist = np.max(np.abs(arr - bg[None, None, :]), axis=2)
        ys, xs = np.where(dist > 18.0)
        if len(ys) < 32:
            return im.crop((0, 0, w, max(16, int(0.5 * h))))
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        fh = max(16, y1 - y0)
        fw = max(16, x1 - x0)
        pad_x = max(4, int(0.10 * fw))
        pad_y = max(4, int(0.06 * fh))
        cy0 = max(0, y0 - pad_y)
        cy1 = min(h, y0 + max(24, int(0.46 * fh)) + pad_y)
        cx0 = max(0, x0 - pad_x)
        cx1 = min(w, x1 + pad_x)
        return im.crop((cx0, cy0, cx1, cy1))
    except Exception:  # noqa: BLE001
        w, h = im.size
        return im.crop((0, 0, w, max(16, int(0.48 * h))))


def build_reference_comparison_sheet(ref_img: Path, render_imgs: list[Path], out_path: Path) -> Path:
    """Create a 2-row strip (`[REF | 3D FRONT | 3D 3/4]` + `[REF HEAD CROP | 3D HEAD/EYES CROP | 3D UPPER CLOSEUP]`)."""
    front_r = next((p for p in render_imgs if p.name.lower() == "front.png" and p.is_file()), None)
    tq_r = next((p for p in render_imgs if p.name.lower() == "three_quarter.png" and p.is_file()), None)
    if tq_r is None:
        tq_r = next((p for p in render_imgs if "three_quarter" in p.name.lower() and p.is_file()), None)
    side_r = next((p for p in render_imgs if "side_profile" in p.name.lower() and p.is_file()), None)
    back_r = next((p for p in render_imgs if p.name.lower() == "back.png" and p.is_file()), None)
    close_r = next((p for p in render_imgs if "upper_closeup" in p.name.lower() and p.is_file()), None)
    fallback_r = next((p for p in render_imgs if p.is_file()), ref_img)
    panels: list[tuple[Path, str]] = [(ref_img, "REFERENCE IMAGE")]
    if front_r is not None and tq_r is not None and front_r != tq_r:
        panels.extend([(front_r, "GENERATED 3D FRONT"), (tq_r, "GENERATED 3D 3/4")])
    else:
        chosen = tq_r or front_r or fallback_r
        panels.append((chosen, "GENERATED 3D RENDER"))
    if side_r is not None:
        panels.append((side_r, "GENERATED 3D SIDE"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image, ImageDraw
        pw, ph = (340, 320) if len(panels) >= 4 else ((420, 360) if len(panels) >= 3 else (512, 420))
        crop_h = 280 if len(panels) >= 4 else 300
        canvas = Image.new("RGB", (pw * len(panels), ph + crop_h), (28, 30, 36))
        draw = ImageDraw.Draw(canvas)
        for idx, (src_p, label) in enumerate(panels):
            im = _open_rgb_composite(src_p)
            im_full = im.copy()
            im_full.thumbnail((pw - 24, ph - 48))
            ox = idx * pw + (pw - im_full.width) // 2
            oy = 36 + (ph - 44 - im_full.height) // 2
            canvas.paste(im_full, (ox, oy))
            draw.rectangle([idx * pw, 0, (idx + 1) * pw - 1, 30], fill=(18, 20, 24))
            draw.text((idx * pw + 14, 10), label, fill=(235, 240, 248))

            if side_r is not None and idx == len(panels) - 1:
                crop_src = _open_rgb_composite(back_r if back_r is not None else side_r)
                crop_label = "GENERATED 3D BACK" if back_r is not None else "3D SIDE DETAIL"
            elif ((side_r is not None and idx == 2) or (side_r is None and idx == len(panels) - 1)) and close_r is not None:
                crop_src = _open_rgb_composite(close_r)
                crop_label = "3D UPPER CLOSEUP"
            else:
                crop_src = _crop_upper_head_region(im)
                crop_label = "REF HEAD CROP" if idx == 0 else "3D HEAD/EYES CROP"
            cw_c, ch_c = crop_src.size
            cscale = min((pw - 24) / max(1, cw_c), (crop_h - 44) / max(1, ch_c))
            crop_src = crop_src.resize(
                (max(1, int(round(cw_c * cscale))), max(1, int(round(ch_c * cscale)))),
                Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS,
            )
            cox = idx * pw + (pw - crop_src.width) // 2
            coy = ph + 34 + (crop_h - 40 - crop_src.height) // 2
            canvas.paste(crop_src, (cox, coy))
            draw.rectangle([idx * pw, ph, (idx + 1) * pw - 1, ph + 28], fill=(22, 26, 34))
            draw.text((idx * pw + 14, ph + 8), crop_label, fill=(250, 220, 140))

        draw.line([(0, ph), (pw * len(panels), ph)], fill=(90, 96, 110), width=3)
        for div in range(1, len(panels)):
            draw.line([(pw * div, 0), (pw * div, ph + crop_h)], fill=(90, 96, 110), width=3)
        canvas.save(out_path, format="PNG")
        return out_path
    except Exception:  # noqa: BLE001
        import shutil
        chosen = tq_r or front_r or fallback_r
        shutil.copy2(chosen if chosen.is_file() else ref_img, out_path)
        return out_path


def compare_render_to_reference(
    ref_img: Path,
    render_imgs: list[Path],
    subject_name: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    endpoint: str = ENDPOINT,
    extra_body: dict | None = None,
    timeout: int = TIMEOUT_S,
    brief: str = "",
    out_sheet: Path | None = None,
) -> dict:
    """Directly compare the generated 3D render side-by-side against `ref_img` (user URL or auto-fetched photo)."""
    empty = {
        "reference_match_score": None,
        "silhouette_match": None,
        "color_match": None,
        "head_match": None,
        "same_subject_and_style": None,
        "mismatches": [],
        "summary": "",
        "sheet": None,
    }
    if not ref_img.is_file() or not render_imgs:
        return empty
    sheet_path = out_sheet or (ref_img.parent / "stage5_renders" / "ref_vs_render.png")
    sheet_path = build_reference_comparison_sheet(ref_img, render_imgs, sheet_path)
    desc = f" ({brief.strip()[:180]})" if brief and brief.strip() else ""
    local_ep = not is_remote_endpoint(endpoint)
    thinking_crit = _is_thinking_enabled(endpoint, model, extra_body)
    use_rigid = local_ep and not thinking_crit
    rf = None
    if use_rigid:
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "reference_comparison",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "reference_match_score": {"type": "integer"},
                        "silhouette_match": {"type": "integer"},
                        "color_match": {"type": "integer"},
                        "head_match": {"type": "integer"},
                        "same_subject_and_style": {"type": "boolean"},
                        "mismatches": {"type": "array", "items": {"type": "string"}},
                        "summary": {"type": "string"},
                    },
                    "required": [
                        "reference_match_score", "silhouette_match", "color_match", "head_match",
                        "same_subject_and_style", "mismatches", "summary",
                    ],
                },
            },
        }
    q = (
        f"Compare LEFT (`REFERENCE IMAGE` + `REF HEAD CROP` below) vs the RIGHT panel(s) (`GENERATED 3D FRONT` / `GENERATED 3D 3/4` and bottom `3D HEAD/EYES CROP` / `3D UPPER CLOSEUP`) for `{subject_name}`{desc}.\n"
        "Inspect the bottom close-up row AND any `GENERATED 3D SIDE` / `GENERATED 3D BACK` panels carefully for eyes, pupils, snout/muzzle, horn/crest tip, ears, facial symmetry, floating debris, pinched/paper-thin side profile, smeared side textures, or distorted back volume — list concrete mismatches if any fail.\n"
        "Judge strictly against what is shown in LEFT: ONLY expect what is visibly depicted in LEFT (plus explicit brief notes) — NEVER penalize for unshown body, torso, legs, wings, tail, or background props not present in LEFT.\n"
        "Be strictly objective — do NOT inflate the score:\n"
        "- 0-35: wrong shape/silhouette, broken/floating proportions, or wrong main color/subject vs LEFT.\n"
        "- 36-59: loosely same category but noticeably diverges from LEFT in proportions, stance, key features, or colors.\n"
        "- 60-79: clear recognizable match to LEFT with minor detail or color differences.\n"
        "- 80-100: faithful 3D recreation matching LEFT silhouette, proportions, signature details, and material/color palette.\n"
        "Return ONLY ONE valid JSON object: "
        '{"reference_match_score": <0-100 int>, "silhouette_match": <0-100 int>, "color_match": <0-100 int>, '
        '"same_subject_and_style": <true|false>, "mismatches": ["concrete mismatch 1", ...], "summary": "one sentence"}'
    )
    try:
        raw = ask_image(
            sheet_path, q, api_key, model=model, want="json",
            timeout=max(timeout, 240) if local_ep else timeout,
            endpoint=endpoint, extra_body=extra_body,
            retries=0 if local_ep else 1,
            max_tokens=350 if use_rigid else 650,
            response_format=rf,
        )
    except JudgeError:
        return empty
    data = _extract_json_obj(raw)
    if not isinstance(data, dict):
        return empty
    def _clamp_100(val: Any) -> int | None:
        if isinstance(val, bool) or val is None:
            return None
        try:
            v = int(round(float(val)))
        except (TypeError, ValueError):
            return None
        return max(0, min(100, v))
    mismatches = [
        str(x).strip()[:200]
        for x in (data.get("mismatches") or [])
        if str(x).strip()
    ][:6]
    same = data.get("same_subject_and_style")
    return {
        "reference_match_score": _clamp_100(data.get("reference_match_score")),
        "silhouette_match": _clamp_100(data.get("silhouette_match")),
        "color_match": _clamp_100(data.get("color_match")),
        "head_match": _clamp_100(data.get("head_match")),
        "same_subject_and_style": bool(same) if isinstance(same, bool) else None,
        "mismatches": mismatches,
        "summary": str(data.get("summary") or "").strip()[:260],
        "sheet": str(sheet_path),
    }


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Vision-judge a render against a manifest.")
    ap.add_argument("--manifest", required=True, help="recipe manifest.yml")
    ap.add_argument("--image", action="append", required=True, help="render .png (repeatable)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", help="write JSON report here")
    ap.add_argument("--ask", help="ask one ad-hoc question and exit (debugging)")
    args = ap.parse_args(argv)

    try:
        import yaml
        manifest = yaml.safe_load(Path(args.manifest).read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: cannot read manifest {args.manifest}: {e}", file=sys.stderr)
        return 2

    try:
        api_key = load_api_key()
    except JudgeError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2

    if args.ask:
        try:
            print(ask_image(Path(args.image[0]), args.ask, api_key, model=args.model))
            return 0
        except JudgeError as e:
            print(f"FAIL: {e}", file=sys.stderr)
            return 1

    report = judge_manifest(manifest, [Path(p) for p in args.image], api_key, model=args.model)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    status = report["status"]
    if status == "FAIL":
        for c in report["checks"]:
            if not c.get("canary") and not c["ok"]:
                print(f"  MISMATCH {c['id']}: want={c['want']!r} got={c['got']!r} ({c['note']})",
                      file=sys.stderr)
        return 1
    if status == "INCONCLUSIVE":
        print(f"INCONCLUSIVE: {report.get('reason')} — do not treat this as verified",
              file=sys.stderr)
        return 2
    if status.startswith("SKIPPED"):
        print(status)
        return 3
    print(f"PASS: {report.get('questions')} judge questions, "
          f"{report.get('failures', 0)} mismatches (canary held)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))