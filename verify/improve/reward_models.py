#!/usr/bin/env python3
"""Multi-signal 3D render reward scoring: SigLIP-2 ONNX + PickScore v1 + Cosmos Reason + HPSv2.

Designed for 16 GB CPU-only CI runners and local workstations:
  - Deterministic metrics (`verify/image_metrics.py`): SSIM, PSNR, CIE76 Lab Delta-E, silhouette IoU.
  - SigLIP-2 Base ONNX (`onnx-community/siglip2-base-patch16-224-ONNX`): ~0.5 GB RAM, ~0.2-0.5s CPU
    zero-shot semantic alignment + high-confidence binary checkpoint pre-filter (avoids NIM calls
    on basic subject/presence checks while deferring fine spatial/attachment checks to the VLM).
  - PickScore v1 (`yuvalkirstain/PickScore_v1`): CLIP-ViT-H-14 human-preference ranker (~4.5 GB RAM
    when loaded). Executes in an isolated subprocess (or dedicated parallel CI runner) so RAM is
    immediately released after scoring candidate variants for the scorecard.
  - NVIDIA NIM Cosmos Reason (`nvidia/cosmos-reason1-7b` or discovered `cosmos-reason` model).
  - Local `hpsv2` (optional, if installed locally).
  - Every optional scorer degrades gracefully to `status: "SKIPPED"` when unavailable so CI stays green.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
VERIFY_DIR = HERE.parent
ROOT = VERIFY_DIR.parent

for _p in (str(VERIFY_DIR), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

COSMOS_RUBRIC_KEYS = (
    "silhouette_coherent",
    "proportions_accurate",
    "materials_distinct",
    "grounding_clean",
    "no_floating_parts",
)
COSMOS_DEFAULT_MODEL = "nvidia/cosmos-reason1-7b"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

SIGLIP2_DEFAULT_REPO = "onnx-community/siglip2-base-patch16-224-ONNX"
PICKSCORE_DEFAULT_REPO = "yuvalkirstain/PickScore_v1"

_SIGLIP2_DEFAULT_NEGATIVES = (
    "broken disconnected floating geometric primitives",
    "untextured featureless abstract blockout shapes",
    "distorted collapsed silhouette blob",
)

# Checkpoints mentioning fine spatial geometry, attachments, counts, or view-relative layout
# must ALWAYS be evaluated by the reasoning VLM rather than fast-filtered by SigLIP-2.
_SPATIAL_OR_COUNT_CHECKPOINT_RE = re.compile(
    r"\b("
    r"attach\w*|weld\w*|connect\w*|joint\w*|seam\w*|gap\w*|float\w*|hover\w*|"
    r"intersect\w*|clip\w*|penetrat\w*|overlap\w*|flush|"
    r"symmetr\w*|asymmetr\w*|align\w*|parallel|perpendicular|upright|tilt\w*|slope\w*|lean\w*|"
    r"wider\s+than|taller\s+than|longer\s+than|shorter\s+than|larger\s+than|smaller\s+than|"
    r"proportion\w*|ratio|scale|"
    r"how\s+many|count|number\s+of|two|three|four|five|six|both|pair|each\s+side|"
    r"left|right|front|back|behind|underneath|below|above|between|touch\w*|rest\w*|ground\w*"
    r")\b",
    re.I,
)

_SIGLIP2_SESSION_CACHE: dict[str, tuple[Any, Any, Any, float, float, Path]] = {}
_SIGLIP2_IMG_EMB_CACHE: dict[tuple[str, int, int], Any] = {}


def parse_cosmos_binary_verdict(text: str) -> dict[str, Any]:
    """Parse structured JSON or `<answer>` binary rubric output from Cosmos Reason."""
    raw = str(text or "").strip()
    if not raw:
        return {"ok": False, "error": "empty response", "checks": {}, "score_0_100": None}

    ans_m = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL | re.IGNORECASE)
    body = ans_m.group(1).strip() if ans_m else raw

    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body, flags=re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", body, re.DOTALL)
    parsed: dict[str, Any] = {}
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = {}

    checks: dict[str, bool] = {}
    for k in COSMOS_RUBRIC_KEYS:
        val = parsed.get(k)
        if isinstance(val, bool):
            checks[k] = val
        elif isinstance(val, str):
            lv = val.strip().lower()
            if lv in ("yes", "true", "pass", "1"):
                checks[k] = True
            elif lv in ("no", "false", "fail", "0"):
                checks[k] = False
        elif isinstance(val, (int, float)):
            checks[k] = bool(val)
        else:
            km = re.search(rf"{re.escape(k)}[\"'\s:=]+(true|false|yes|no|pass|fail)", body, re.IGNORECASE)
            if km:
                checks[k] = km.group(1).lower() in ("true", "yes", "pass")

    if not checks:
        if re.search(r"\b(yes|pass)\b", body, re.IGNORECASE) and not re.search(r"\b(no|fail)\b", body, re.IGNORECASE):
            return {"ok": True, "checks": {"overall": True}, "passed": 1, "total": 1, "reward_0_1": 1.0, "score_0_100": 100.0}
        return {"ok": False, "error": "could not parse binary rubric", "checks": {}, "score_0_100": None}

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    frac = passed / float(total)
    return {
        "ok": True,
        "checks": checks,
        "passed": passed,
        "total": total,
        "reward_0_1": round(frac, 4),
        "score_0_100": round(frac * 100.0, 2),
        "rationale": str(parsed.get("rationale") or "")[:240],
    }


def _discover_cosmos_model(api_key: str, base_url: str = NVIDIA_BASE_URL) -> str | None:
    """Look up a provisioned `cosmos-reason` model id from NVIDIA NIM /v1/models."""
    override = os.environ.get("AGENTRIG_COSMOS_MODEL", "").strip()
    if override:
        return override
    try:
        # Bearer token goes over stdin (`-H @-`), never on the command line.
        proc = subprocess.run(
            ["curl", "-sS", "--max-time", "12", "-H", "@-", f"{base_url.rstrip('/')}/models"],
            capture_output=True, text=True, timeout=16, input=f"Authorization: Bearer {api_key}\n",
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return COSMOS_DEFAULT_MODEL
        data = json.loads(proc.stdout)
        ids = [str(m.get("id") or "") for m in (data.get("data") or []) if isinstance(m, dict)]
        for mid in ids:
            if "cosmos-reason" in mid.lower():
                return mid
    except Exception as e:  # noqa: BLE001
        print(f"[reward] warning: model list unavailable, using default ({type(e).__name__}: {e})", file=sys.stderr)
    return COSMOS_DEFAULT_MODEL


def score_with_cosmos_reason(
    image_paths: list[Path],
    subject_description: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str = NVIDIA_BASE_URL,
    timeout: int = 45,
) -> dict[str, Any]:
    """Run structured binary visual-physics rubric on NVIDIA NIM Cosmos Reason."""
    key = api_key or os.environ.get("NVIDIA_API_KEY", "").strip()
    if not key:
        return {"status": "SKIPPED", "reason": "NVIDIA_API_KEY not configured", "score_0_100": None}
    imgs = [Path(p) for p in image_paths if Path(p).is_file()][:2]
    if not imgs:
        return {"status": "SKIPPED", "reason": "no render images provided", "score_0_100": None}

    chosen_model = model or _discover_cosmos_model(key, base_url=base_url) or COSMOS_DEFAULT_MODEL
    prompt = (
        f"Evaluate this 3D asset render of '{subject_description}' with strict physical & geometric reasoning.\n"
        "Respond inside <answer>{...}</answer> with ONLY valid JSON containing these 5 booleans and a short rationale:\n"
        '{"silhouette_coherent": true/false, "proportions_accurate": true/false, '
        '"materials_distinct": true/false, "grounding_clean": true/false, '
        '"no_floating_parts": true/false, "rationale": "one sentence"}'
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for img in imgs:
        b64 = base64.b64encode(img.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    payload = {
        "model": chosen_model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    try:
        proc = subprocess.run(
            [
                "curl", "-sS", "--max-time", str(timeout),
                "-H", "@-",
                "-H", "Content-Type: application/json",
                "-d", json.dumps(payload),
                f"{base_url.rstrip('/')}/chat/completions",
            ],
            capture_output=True, text=True, timeout=timeout + 10, input=f"Authorization: Bearer {key}\n",
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"status": "SKIPPED", "model": chosen_model, "reason": f"transport rc={proc.returncode}", "score_0_100": None}
        resp = json.loads(proc.stdout)
        if "error" in resp:
            return {"status": "SKIPPED", "model": chosen_model, "reason": str(resp["error"])[:180], "score_0_100": None}
        msg = (((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        parsed = parse_cosmos_binary_verdict(str(msg))
        if not parsed.get("ok"):
            return {"status": "INCONCLUSIVE", "model": chosen_model, "reason": parsed.get("error", "unparseable"), "score_0_100": None}
        return {
            "status": "OK",
            "model": chosen_model,
            "checks": parsed["checks"],
            "passed": parsed["passed"],
            "total": parsed["total"],
            "reward_0_1": parsed["reward_0_1"],
            "score_0_100": parsed["score_0_100"],
            "rationale": parsed.get("rationale", ""),
        }
    except Exception as e:  # noqa: BLE001
        return {"status": "SKIPPED", "model": chosen_model, "reason": f"{type(e).__name__}: {e}"[:180], "score_0_100": None}


def score_with_local_hpsv2(image_path: Path, prompt_text: str) -> dict[str, Any]:
    """Run optional local GPU/CPU HPSv2 human-preference scorer if `hpsv2` is installed locally."""
    img = Path(image_path)
    if not img.is_file():
        return {"status": "SKIPPED", "reason": f"image not found: {img}", "score_0_100": None}
    try:
        import hpsv2  # type: ignore[import-not-found]
    except Exception:
        return {"status": "SKIPPED", "reason": "hpsv2 not installed locally (install on GPU workstation for preference rewards)", "score_0_100": None}
    try:
        scores = hpsv2.score(str(img), prompt_text, hps_version="v2.1")
        raw = float(scores[0] if isinstance(scores, (list, tuple)) else scores)
        norm = max(0.0, min(100.0, (raw - 0.15) / 0.23 * 100.0))
        return {
            "status": "OK",
            "raw_score": round(raw, 4),
            "score_0_100": round(norm, 2),
        }
    except Exception as e:  # noqa: BLE001
        return {"status": "SKIPPED", "reason": f"hpsv2 execution error: {e}"[:180], "score_0_100": None}


# ---------------------------------------------------------------------------
# SigLIP-2 Base ONNX (fast CPU zero-shot alignment & binary pre-filter)
# ---------------------------------------------------------------------------

def _siglip2_cache_dir(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.environ.get("AGENTRIG_SIGLIP2_CACHE", "").strip()
    if env_dir:
        return Path(env_dir)
    return ROOT / ".hf-cache" / "siglip2"


def _hf_download_file(repo: str, rel_path: str, dest: Path, *, min_bytes: int = 16, timeout: int = 300) -> Path:
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_part = dest.with_suffix(dest.suffix + ".part")
    url = f"https://huggingface.co/{repo}/resolve/main/{rel_path}"
    headers = {"User-Agent": "agentrig-reward/1.0"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if tok.strip():
        headers["Authorization"] = f"Bearer {tok.strip()}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        with open(tmp_part, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
    if tmp_part.stat().st_size < min_bytes:
        tmp_part.unlink(missing_ok=True)
        raise RuntimeError(f"downloaded file too small: {rel_path}")
    tmp_part.replace(dest)
    return dest


def _siglip2_onnx_filenames(quant: str | None = None) -> tuple[str, str]:
    q = (quant or os.environ.get("AGENTRIG_SIGLIP2_QUANT") or "int8").strip().lower()
    if q in ("fp32", "full", "default"):
        return "onnx/vision_model.onnx", "onnx/text_model.onnx"
    if q in ("fp16",):
        return "onnx/vision_model_fp16.onnx", "onnx/text_model_fp16.onnx"
    if q in ("q4", "q4f16"):
        return f"onnx/vision_model_{q}.onnx", f"onnx/text_model_{q}.onnx"
    return "onnx/vision_model_int8.onnx", "onnx/text_model_int8.onnx"


def ensure_siglip2_onnx(
    *,
    repo: str = SIGLIP2_DEFAULT_REPO,
    cache_dir: Path | None = None,
    quant: str | None = None,
    allow_download: bool = True,
) -> Path | None:
    """Ensure SigLIP-2 Base ONNX vision+text weights and tokenizer files exist locally."""
    cdir = _siglip2_cache_dir(cache_dir)
    vis_rel, txt_rel = _siglip2_onnx_filenames(quant)
    required = [
        (vis_rel, 1_000_000),
        (txt_rel, 1_000_000),
        ("tokenizer.json", 100_000),
        ("config.json", 32),
        ("preprocessor_config.json", 32),
        ("tokenizer_config.json", 32),
    ]
    missing = [
        (rel, mb) for rel, mb in required
        if not (cdir / rel).is_file() or (cdir / rel).stat().st_size < mb
    ]
    if missing and not allow_download:
        return None
    for rel, mb in missing:
        _hf_download_file(repo, rel, cdir / rel, min_bytes=mb)
    return cdir


def _load_siglip2_sessions(
    *,
    repo: str = SIGLIP2_DEFAULT_REPO,
    cache_dir: Path | None = None,
    quant: str | None = None,
    allow_download: bool | None = None,
) -> tuple[Any, Any, Any, float, float, Path]:
    import onnxruntime as ort  # type: ignore[import-not-found]
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    if allow_download is None:
        allow_download = os.environ.get("AGENTRIG_SIGLIP2_AUTO_DOWNLOAD", "0") == "1"
    cdir = ensure_siglip2_onnx(repo=repo, cache_dir=cache_dir, quant=quant, allow_download=allow_download)
    if cdir is None:
        raise FileNotFoundError("SigLIP-2 ONNX weights not cached locally")
    vis_rel, txt_rel = _siglip2_onnx_filenames(quant)
    cache_key = f"{cdir}|{vis_rel}|{txt_rel}"
    if cache_key in _SIGLIP2_SESSION_CACHE:
        return _SIGLIP2_SESSION_CACHE[cache_key]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(4, int(os.cpu_count() or 4)))
    vis_sess = ort.InferenceSession(str(cdir / vis_rel), opts, providers=["CPUExecutionProvider"])
    txt_sess = ort.InferenceSession(str(cdir / txt_rel), opts, providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(cdir / "tokenizer.json"))
    logit_scale = 4.72445
    logit_bias = -16.77172
    try:
        cfg = json.loads((cdir / "config.json").read_text(encoding="utf-8"))
        if isinstance(cfg.get("logit_scale"), (int, float)):
            logit_scale = float(cfg["logit_scale"])
        if isinstance(cfg.get("logit_bias"), (int, float)):
            logit_bias = float(cfg["logit_bias"])
    except Exception as e:  # noqa: BLE001
        print(f"[reward] warning: SigLIP2 calibration unreadable, using defaults ({type(e).__name__}: {e})", file=sys.stderr)
    bundle = (vis_sess, txt_sess, tok, logit_scale, logit_bias, cdir)
    _SIGLIP2_SESSION_CACHE[cache_key] = bundle
    return bundle


def _preprocess_siglip2_image(img_path: Path, size: int = 224):
    import numpy as np
    try:
        from PIL import Image  # type: ignore[import-not-found]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
            arr = np.asarray(rgb, dtype=np.float32)
    except Exception:
        # Pure-numpy PNG fallback via run_improve._read_png_rgb when Pillow isn't installed
        import run_improve  # type: ignore[import-not-found]
        arr_u8 = run_improve._read_png_rgb(img_path)
        if arr_u8 is None:
            raise ValueError(f"cannot decode image: {img_path}")
        h, w, _ = arr_u8.shape
        ys = (np.linspace(0, max(0, h - 1), size)).astype(np.int64)
        xs = (np.linspace(0, max(0, w - 1), size)).astype(np.int64)
        arr = arr_u8[np.ix_(ys, xs)].astype(np.float32)
    norm = (arr * (1.0 / 255.0) - 0.5) / 0.5
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


def _tokenize_siglip2_texts(tok: Any, texts: list[str], max_len: int = 64):
    import numpy as np

    eos_id = tok.token_to_id("<eos>")
    if eos_id is None:
        eos_id = 1
    pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0

    rows: list[list[int]] = []
    for raw_text in texts:
        enc = tok.encode(str(raw_text).strip().lower(), add_special_tokens=False)
        ids = list(enc.ids)[: max_len - 1]
        ids.append(int(eos_id))
        if len(ids) < max_len:
            ids.extend([int(pad_id)] * (max_len - len(ids)))
        rows.append(ids[:max_len])
    return np.asarray(rows, dtype=np.int64)


def _extract_2d_embed(outputs: list[Any]):
    import numpy as np

    for out in outputs:
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 2:
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            norms = np.where(norms > 1e-8, norms, 1.0)
            return arr / norms
    arr = np.asarray(outputs[0], dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, 0, :]
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms


def score_with_siglip2(
    image_paths: list[Path],
    subject_description: str,
    *,
    negative_prompts: list[str] | tuple[str, ...] | None = None,
    cache_dir: Path | None = None,
    allow_download: bool | None = None,
) -> dict[str, Any]:
    """Score render views locally on CPU using SigLIP-2 Base ONNX contrastive alignment."""
    imgs = [Path(p) for p in image_paths if Path(p).is_file()][:3]
    if not imgs:
        return {"status": "SKIPPED", "reason": "no render images provided", "score_0_100": None}
    subj = str(subject_description or "").strip()
    if not subj:
        return {"status": "SKIPPED", "reason": "empty subject description", "score_0_100": None}

    try:
        import numpy as np
        vis_sess, txt_sess, tok, logit_scale, logit_bias, _ = _load_siglip2_sessions(
            cache_dir=cache_dir, allow_download=allow_download,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "SKIPPED",
            "model": SIGLIP2_DEFAULT_REPO,
            "reason": f"siglip2 unavailable: {type(exc).__name__}: {str(exc)[:140]}",
            "score_0_100": None,
        }

    negs = list(negative_prompts or _SIGLIP2_DEFAULT_NEGATIVES)
    prompts = [f"a clean 3D game asset render of {subj}"] + [f"a 3D render showing {n}" for n in negs]
    try:
        txt_in_name = txt_sess.get_inputs()[0].name
        vis_in_name = vis_sess.get_inputs()[0].name
        input_ids = _tokenize_siglip2_texts(tok, prompts)
        txt_emb = _extract_2d_embed(txt_sess.run(None, {txt_in_name: input_ids}))

        best_score = -1.0
        best_detail: dict[str, Any] = {}
        scale = math.exp(logit_scale)
        for img in imgs:
            st = img.stat()
            ck = (str(img.resolve()), st.st_mtime_ns, st.st_size)
            img_emb = _SIGLIP2_IMG_EMB_CACHE.get(ck)
            if img_emb is None:
                px = _preprocess_siglip2_image(img)
                img_emb = _extract_2d_embed(vis_sess.run(None, {vis_in_name: px}))
                _SIGLIP2_IMG_EMB_CACHE[ck] = img_emb
            cos = (img_emb @ txt_emb.T)[0]
            logits = cos * scale + logit_bias
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
            pos_logit = float(logits[0])
            best_neg_logit = float(np.max(logits[1:])) if len(logits) > 1 else 0.0
            margin = pos_logit - best_neg_logit
            pos_prob = float(probs[0])
            # Map contrastive margin [-2.0, +4.0] smoothly + positive sigmoid alignment -> [0, 100]
            margin_norm = max(0.0, min(1.0, (margin + 1.5) / 5.0))
            score = round(100.0 * (0.65 * margin_norm + 0.35 * pos_prob), 2)
            if score > best_score:
                best_score = score
                best_detail = {
                    "image": img.name,
                    "pos_prob": round(pos_prob, 4),
                    "best_neg_prob": round(float(np.max(probs[1:])) if len(probs) > 1 else 0.0, 4),
                    "margin": round(margin, 4),
                    "score_0_100": score,
                }
        return {
            "status": "OK",
            "model": SIGLIP2_DEFAULT_REPO,
            **best_detail,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "SKIPPED",
            "model": SIGLIP2_DEFAULT_REPO,
            "reason": f"siglip2 inference error: {type(exc).__name__}: {str(exc)[:140]}",
            "score_0_100": None,
        }


def is_basic_visual_checkpoint(question: str, want: Any) -> bool:
    """Return True only for simple presence/subject/look binary checks safe for SigLIP-2 ONNX."""
    if isinstance(want, bool):
        want_s = "yes" if want else "no"
    else:
        want_s = str(want or "").strip().lower()
    if want_s not in ("yes", "no"):
        return False
    q = str(question or "").strip()
    if len(q) < 12:
        return False
    if _SPATIAL_OR_COUNT_CHECKPOINT_RE.search(q):
        return False
    return True


def _checkpoint_to_contrastive_pair(question: str, subject_hint: str = "") -> tuple[str, str]:
    """Convert a yes/no checkpoint question into positive and opposite visual phrases."""
    q = re.sub(r"^(?:in\s+this\s+view,?\s*|from\s+the\s+\w+\s+view,?\s*)", "", question.strip(), flags=re.I)
    q = re.sub(r"[?!.]+$", "", q).strip()
    q_low = q.lower()
    for prefix in (
        "does the asset clearly read as ",
        "does this render clearly read as ",
        "does the silhouette read as ",
        "does this look like ",
        "is there clearly ",
        "is there ",
        "are there ",
        "does the asset have ",
        "does it have ",
        "is the ",
        "are the ",
    ):
        if q_low.startswith(prefix):
            q = q[len(prefix):].strip()
            break
    subj = f"{subject_hint.strip()}, " if subject_hint.strip() else ""
    pos = f"a 3D render of {subj}{q}"
    neg = f"a 3D render of {subj}without {q}, plain featureless broken geometry"
    return pos, neg


def prefilter_checkpoint_with_siglip2(
    question: str,
    want: Any,
    image_paths: list[Path],
    *,
    subject_hint: str = "",
    margin_threshold: float = 1.6,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve high-confidence basic presence/subject binary checkpoints locally via SigLIP-2 ONNX.

    Returns `{"resolved": True, "ok": bool, "got": str, "note": str, ...}` ONLY when:
      1) the checkpoint is a basic non-spatial binary yes/no check, AND
      2) SigLIP-2 ONNX is cached/installed locally, AND
      3) the contrastive logit margin exceeds `margin_threshold`.
    Otherwise returns `{"resolved": False, "reason": ...}` so the VLM handles it.
    """
    if os.environ.get("AGENTRIG_SIGLIP2_PREFILTER", "1") == "0":
        return {"resolved": False, "reason": "disabled"}
    if not is_basic_visual_checkpoint(question, want):
        return {"resolved": False, "reason": "requires_spatial_vlm"}
    imgs = [Path(p) for p in image_paths if Path(p).is_file()][:2]
    if not imgs:
        return {"resolved": False, "reason": "no_images"}

    want_s = "yes" if want is True or str(want).strip().lower() == "yes" else "no"
    pos_txt, neg_txt = _checkpoint_to_contrastive_pair(question, subject_hint=subject_hint)
    try:
        vis_sess, txt_sess, tok, logit_scale, logit_bias, _ = _load_siglip2_sessions(
            cache_dir=cache_dir, allow_download=False,
        )
        txt_in_name = txt_sess.get_inputs()[0].name
        vis_in_name = vis_sess.get_inputs()[0].name
        input_ids = _tokenize_siglip2_texts(tok, [pos_txt, neg_txt])
        txt_emb = _extract_2d_embed(txt_sess.run(None, {txt_in_name: input_ids}))
        scale = math.exp(logit_scale)
        best_abs_margin = -1.0
        best_margin = 0.0
        best_img = imgs[0]
        for img in imgs:
            st = img.stat()
            ck = (str(img.resolve()), st.st_mtime_ns, st.st_size)
            img_emb = _SIGLIP2_IMG_EMB_CACHE.get(ck)
            if img_emb is None:
                px = _preprocess_siglip2_image(img)
                img_emb = _extract_2d_embed(vis_sess.run(None, {vis_in_name: px}))
                _SIGLIP2_IMG_EMB_CACHE[ck] = img_emb
            cos = (img_emb @ txt_emb.T)[0]
            logits = cos * scale + logit_bias
            margin = float(logits[0] - logits[1])
            if abs(margin) > best_abs_margin:
                best_abs_margin = abs(margin)
                best_margin = margin
                best_img = img
        if best_abs_margin < float(margin_threshold):
            return {"resolved": False, "reason": "uncertain_margin", "margin": round(best_margin, 3)}
        answer_yes = best_margin > 0.0
        got = "yes" if answer_yes else "no"
        return {
            "resolved": True,
            "ok": got == want_s,
            "want": want_s,
            "got": got,
            "note": f"siglip2_onnx_confident (margin={best_margin:+.2f})",
            "image": best_img.name,
            "margin": round(best_margin, 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {"resolved": False, "reason": f"unavailable:{type(exc).__name__}"}


# ---------------------------------------------------------------------------
# PickScore v1 (`yuvalkirstain/PickScore_v1`) — isolated subprocess / 16 GB CI job
# ---------------------------------------------------------------------------

def _pickscore_raw_to_0_100(raw_score: float) -> float:
    # Raw CLIP-H PickScore logits typically sit around [15.0, 25.0]
    return round(max(0.0, min(100.0, (float(raw_score) - 15.0) / 10.0 * 100.0)), 2)


def _score_pickscore_inprocess(
    items: list[tuple[str, Path]],
    prompt_text: str,
    *,
    repo: str = PICKSCORE_DEFAULT_REPO,
) -> dict[str, Any]:
    """Load PickScore_v1 in the current process and score all (key, image_path) pairs."""
    if not items:
        return {"status": "SKIPPED", "reason": "no images provided", "results": {}}
    try:
        import torch  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]
        from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "SKIPPED",
            "model": repo,
            "reason": f"pickscore deps unavailable ({type(exc).__name__})",
            "results": {},
        }

    try:
        torch.set_num_threads(max(1, min(4, int(os.cpu_count() or 4))))
        local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
        processor = AutoProcessor.from_pretrained(repo, local_files_only=local_only)
        model = AutoModel.from_pretrained(repo, local_files_only=local_only).eval()
        pil_images = []
        valid_keys: list[str] = []
        for k, path in items:
            if not path.is_file():
                continue
            with Image.open(path) as im:
                pil_images.append(im.convert("RGB"))
            valid_keys.append(k)
        if not pil_images:
            return {"status": "SKIPPED", "model": repo, "reason": "no readable images", "results": {}}

        img_inputs = processor(images=pil_images, padding=True, truncation=True, max_length=77, return_tensors="pt")
        txt_inputs = processor(text=[prompt_text], padding=True, truncation=True, max_length=77, return_tensors="pt")
        with torch.no_grad():
            img_embs = model.get_image_features(**img_inputs)
            img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True)
            txt_embs = model.get_text_features(**txt_inputs)
            txt_embs = txt_embs / txt_embs.norm(dim=-1, keepdim=True)
            raw_scores = (model.logit_scale.exp() * (txt_embs @ img_embs.T))[0]
            probs = torch.softmax(raw_scores, dim=-1) if len(valid_keys) > 1 else torch.ones_like(raw_scores)

        out: dict[str, Any] = {}
        for idx, k in enumerate(valid_keys):
            raw = float(raw_scores[idx].item())
            out[k] = {
                "raw_score": round(raw, 4),
                "score_0_100": _pickscore_raw_to_0_100(raw),
                "preference_prob": round(float(probs[idx].item()), 4),
                "image": items[idx][1].name,
            }
        return {"status": "OK", "model": repo, "results": out}
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "SKIPPED",
            "model": repo,
            "reason": f"pickscore error: {type(exc).__name__}: {str(exc)[:160]}",
            "results": {},
        }


def score_candidates_with_pickscore(
    candidate_images: dict[str, Path],
    prompt_text: str,
    *,
    isolated_subprocess: bool = True,
    timeout: int = 300,
) -> dict[str, Any]:
    """Score a dict of `{variant_name: render_path}` with PickScore v1.

    When `isolated_subprocess=True`, executes in a child Python process so ~4.5 GB PyTorch weights
    are completely reclaimed by the OS as soon as scoring finishes.
    """
    items = [(str(k), Path(v)) for k, v in (candidate_images or {}).items() if Path(v).is_file()]
    if not items:
        return {"status": "SKIPPED", "reason": "no render images provided", "results": {}}
    if not isolated_subprocess:
        return _score_pickscore_inprocess(items, prompt_text)

    payload = {
        "prompt": str(prompt_text or "").strip(),
        "items": [[k, str(p)] for k, p in items],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        json.dump(payload, fh)
        req_path = Path(fh.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--pickscore-worker", str(req_path)],
            capture_output=True, text=True, timeout=timeout,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {
                "status": "SKIPPED",
                "model": PICKSCORE_DEFAULT_REPO,
                "reason": f"pickscore worker rc={proc.returncode}: {(proc.stderr or '').strip()[:140]}",
                "results": {},
            }
        return json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "SKIPPED",
            "model": PICKSCORE_DEFAULT_REPO,
            "reason": f"pickscore worker error: {type(exc).__name__}: {str(exc)[:140]}",
            "results": {},
        }
    finally:
        req_path.unlink(missing_ok=True)


def score_with_pickscore(
    image_path: Path,
    prompt_text: str,
    *,
    isolated_subprocess: bool = True,
    timeout: int = 240,
) -> dict[str, Any]:
    """Score a single render image with PickScore v1 (returns `{status, raw_score, score_0_100}`)."""
    res = score_candidates_with_pickscore(
        {"render": Path(image_path)}, prompt_text, isolated_subprocess=isolated_subprocess, timeout=timeout,
    )
    if res.get("status") != "OK":
        return {"status": res.get("status", "SKIPPED"), "reason": res.get("reason", ""), "score_0_100": None}
    row = (res.get("results") or {}).get("render") or {}
    return {
        "status": "OK",
        "model": res.get("model", PICKSCORE_DEFAULT_REPO),
        "raw_score": row.get("raw_score"),
        "score_0_100": row.get("score_0_100"),
    }


def combine_reward_signals(
    *,
    cosmos_result: dict[str, Any] | None = None,
    siglip2_result: dict[str, Any] | None = None,
    pickscore_result: dict[str, Any] | None = None,
    hpsv2_result: dict[str, Any] | None = None,
    image_metric_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fuse available multi-signal rewards (Cosmos Reason + SigLIP-2 + PickScore/HPSv2 + image metrics)."""
    components: list[tuple[str, float, float]] = []
    if isinstance(cosmos_result, dict) and cosmos_result.get("score_0_100") is not None:
        components.append(("cosmos_reason", float(cosmos_result["score_0_100"]), 0.35))
    if isinstance(siglip2_result, dict) and siglip2_result.get("score_0_100") is not None:
        components.append(("siglip2", float(siglip2_result["score_0_100"]), 0.25))
    if isinstance(pickscore_result, dict) and pickscore_result.get("score_0_100") is not None:
        components.append(("pickscore", float(pickscore_result["score_0_100"]), 0.25))
    elif isinstance(hpsv2_result, dict) and hpsv2_result.get("score_0_100") is not None:
        components.append(("hpsv2", float(hpsv2_result["score_0_100"]), 0.25))
    if isinstance(image_metric_result, dict) and image_metric_result.get("similarity_score_0_100") is not None:
        components.append(("deterministic_image", float(image_metric_result["similarity_score_0_100"]), 0.15))

    if not components:
        return {"status": "SKIPPED", "score_0_100": None, "signals": {}}

    wsum = sum(w for _, _, w in components)
    fused = sum(s * w for _, s, w in components) / wsum
    return {
        "status": "OK",
        "score_0_100": round(max(0.0, min(100.0, fused)), 2),
        "signals": {name: round(val, 2) for name, val, _ in components},
    }


def _pick_hero_render(variant_dir: Path) -> Path | None:
    if not variant_dir.is_dir():
        return None
    search_roots = [
        variant_dir,
        variant_dir / "renders" / "shots",
        variant_dir / "out" / "renders" / "shots",
    ]
    for root_d in search_roots:
        if not root_d.is_dir():
            continue
        for name in ("three_quarter.png", "beauty.png", "front.png", "side_profile.png"):
            p = root_d / name
            if p.is_file():
                return p
    pngs = sorted(
        p for p in variant_dir.rglob("*.png")
        if not p.name.startswith("opposite_") and not p.name.endswith(".contact.png")
    )
    return pngs[0] if pngs else None


def count_multivariant_candidates(improve_out: Path) -> dict[str, int]:
    """Count reports and how many have >=2 judged variants eligible for PickScore tie-breaking."""
    out_dir = Path(improve_out)
    reports = sorted(out_dir.rglob("report.json"))
    n_rep = 0
    n_multi = 0
    max_judged = 0
    for rep_path in reports:
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(rep, dict) or rep.get("error"):
            continue
        n_rep += 1
        judged = [v for v in (rep.get("variants") or []) if str(v.get("status") or "") == "judged"]
        max_judged = max(max_judged, len(judged))
        if len(judged) >= 2:
            n_multi += 1
    return {"reports": n_rep, "multivariant_reports": n_multi, "max_judged": max_judged}


def apply_pickscore_to_improve_out(improve_out: Path, brief_override: str = "") -> dict[str, Any]:
    """Score all candidate renders in an `improve-out/` directory using PickScore v1 and update reports."""
    import run_improve  # type: ignore[import-not-found]

    out_dir = Path(improve_out)
    reports = sorted(out_dir.rglob("report.json"))
    summary: dict[str, Any] = {"reports": 0, "scored_variants": 0, "winner_updates": []}
    for rep_path in reports:
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(rep, dict) or rep.get("error"):
            continue
        rdir = rep_path.parent
        variants = rep.get("variants") or []
        cand_imgs: dict[str, Path] = {}
        for v in variants:
            vname = str(v.get("name") or "")
            if not vname:
                continue
            sc_png = rdir / "scorecard_renders" / f"{vname}.png"
            if sc_png.is_file():
                cand_imgs[vname] = sc_png
                continue
            vdir = rdir / ("base" if vname == "base" else vname)
            hero = _pick_hero_render(vdir)
            if hero is None and vname == str(rep.get("winner") or "base"):
                hero = _pick_hero_render(rdir / "best")
            if hero is None and vname == "base":
                hero = _pick_hero_render(rdir)
            if hero is not None:
                cand_imgs[vname] = hero
        if not cand_imgs:
            continue
        prompt = str(brief_override or rep.get("recipe_kind") or rep.get("recipe") or "3D game asset").strip()
        ps = score_candidates_with_pickscore(cand_imgs, f"a 3D game asset render of {prompt}", isolated_subprocess=False)
        summary["reports"] += 1
        if ps.get("status") != "OK":
            continue
        ps_rows = ps.get("results") or {}
        for v in variants:
            vname = str(v.get("name") or "")
            row = ps_rows.get(vname)
            if not isinstance(row, dict):
                continue
            v["pickscore"] = row
            sig_dict = v.get("reward_signals") if isinstance(v.get("reward_signals"), dict) else {}
            sig_res = {"score_0_100": sig_dict["siglip2"]} if "siglip2" in sig_dict else None
            cos_res = {"score_0_100": sig_dict["cosmos_reason"]} if "cosmos_reason" in sig_dict else None
            img_res = {"similarity_score_0_100": sig_dict["deterministic_image"]} if "deterministic_image" in sig_dict else None
            fused = combine_reward_signals(
                cosmos_result=cos_res,
                siglip2_result=sig_res,
                pickscore_result=row,
                image_metric_result=img_res,
            )
            if fused.get("status") == "OK":
                v["reward_score"] = fused["score_0_100"]
                v["reward_signals"] = fused["signals"]
            summary["scored_variants"] += 1
            # Recompute quality_score consistently with run_improve
            vctx = v.get("quality_verdict_ctx") if isinstance(v.get("quality_verdict_ctx"), dict) else {
                "status": v.get("gate_status") or ("PASS" if v.get("structural", {}).get("gate_pass") else "FAIL"),
                "glb": v.get("glb") or {},
                "scene_metrics": v.get("scene_metrics") or {},
                "precheck": v.get("precheck") or {},
            }
            v["quality_score"] = run_improve.quality_score(
                vctx,
                v.get("score"),
                v.get("total"),
                ab_wins=int(v.get("ab_wins") or 0),
                craftsmanship_score=v.get("craftsmanship_score"),
                defects=v.get("visual_defects"),
                silhouette_match=v.get("silhouette_match"),
                reward_score=v.get("reward_score"),
            )
        old_winner = str(rep.get("winner") or "base")
        eligible = [
            v for v in variants
            if isinstance(v.get("quality_score"), (int, float))
            and str(v.get("judge_status") or "").upper() in ("PASS", "FAIL")
        ]
        if eligible:
            best = max(eligible, key=lambda x: (float(x.get("score") or 0) / max(1, int(x.get("total") or 1)), float(x.get("quality_score") or 0)))
            new_winner = str(best.get("name") or old_winner)
            if new_winner != old_winner:
                rep["winner_before_pickscore"] = old_winner
                rep["winner"] = new_winner
                summary["winner_updates"].append({"recipe": rep.get("recipe"), "old": old_winner, "new": new_winner})
        rep["pickscore_status"] = "OK"
        rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        try:
            (rdir / "report.md").write_text(run_improve.render_markdown(rep), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            print(f"[reward] warning: report.md not refreshed ({type(e).__name__}: {e})", file=sys.stderr)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AgentRig reward model utilities (SigLIP-2 ONNX + PickScore v1)")
    ap.add_argument("--pickscore-worker", help="Internal JSON request path for isolated PickScore execution")
    ap.add_argument("--warm-siglip2", action="store_true", help="Download/cache SigLIP-2 Base ONNX weights")
    ap.add_argument("--warm-pickscore", action="store_true", help="Download/cache PickScore_v1 weights")
    ap.add_argument("--check-multivariant", help="Check whether any report in improve-out has >=2 judged variants")
    ap.add_argument("--score-improve-out", help="Score candidate variants in improve-out directory with PickScore v1")
    ap.add_argument("--brief", default="", help="Optional subject prompt override")
    args = ap.parse_args(argv)

    if args.pickscore_worker:
        req = json.loads(Path(args.pickscore_worker).read_text(encoding="utf-8"))
        items = [(str(k), Path(p)) for k, p in (req.get("items") or [])]
        res = _score_pickscore_inprocess(items, str(req.get("prompt") or ""))
        print(json.dumps(res))
        return 0
    if args.warm_siglip2:
        cdir = ensure_siglip2_onnx(allow_download=True)
        print(json.dumps({"status": "OK", "siglip2_cache": str(cdir)}))
        return 0
    if args.warm_pickscore:
        from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]
        AutoProcessor.from_pretrained(PICKSCORE_DEFAULT_REPO)
        AutoModel.from_pretrained(PICKSCORE_DEFAULT_REPO)
        print(json.dumps({"status": "OK", "pickscore_repo": PICKSCORE_DEFAULT_REPO}))
        return 0
    if args.check_multivariant:
        stats = count_multivariant_candidates(Path(args.check_multivariant))
        print(json.dumps(stats))
        return 0
    if args.score_improve_out:
        res = apply_pickscore_to_improve_out(Path(args.score_improve_out), brief_override=args.brief)
        print(json.dumps(res, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
