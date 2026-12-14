#!/usr/bin/env python3
"""Multi-signal 3D render reward scoring: Cosmos Reason (NVIDIA NIM) + local GPU HPSv2 + deterministic image metrics.

Designed for 100% local GPU/CPU execution plus the repo's existing `NVIDIA_API_KEY` (NIM):
  - Deterministic metrics (`verify/image_metrics.py`): SSIM, PSNR, CIE76 Lab Delta-E, silhouette IoU.
  - NVIDIA NIM Cosmos Reason (`nvidia/cosmos-reason1-7b` or discovered `cosmos-reason` model):
    structured binary visual-physics & silhouette rubric returning a calibrated 0..100 reward.
  - Local GPU `hpsv2` (optional, if installed locally with PyTorch/CUDA/MPS): scalar human-preference score.
  - Every optional scorer degrades gracefully to `status: "SKIPPED"` when unavailable so CI stays green.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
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


def parse_cosmos_binary_verdict(text: str) -> dict[str, Any]:
    """Parse structured JSON or `<answer>` binary rubric output from Cosmos Reason."""
    raw = str(text or "").strip()
    if not raw:
        return {"ok": False, "error": "empty response", "checks": {}, "score_0_100": None}

    # Prefer content inside <answer>...</answer> when present (Cosmos Reason format)
    ans_m = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL | re.IGNORECASE)
    body = ans_m.group(1).strip() if ans_m else raw

    # Strip markdown fences and locate first JSON object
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
            # Fallback regex match in free-text output
            km = re.search(rf"{re.escape(k)}[\"'\s:=]+(true|false|yes|no|pass|fail)", body, re.IGNORECASE)
            if km:
                checks[k] = km.group(1).lower() in ("true", "yes", "pass")

    if not checks:
        # Final fallback: overall yes/no inside <answer>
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
        proc = subprocess.run(
            ["curl", "-sS", "--max-time", "12", "-H", f"Authorization: Bearer {api_key}", f"{base_url.rstrip('/')}/models"],
            capture_output=True, text=True, timeout=16,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return COSMOS_DEFAULT_MODEL
        data = json.loads(proc.stdout)
        ids = [str(m.get("id") or "") for m in (data.get("data") or []) if isinstance(m, dict)]
        for mid in ids:
            if "cosmos-reason" in mid.lower():
                return mid
    except Exception:  # noqa: BLE001
        pass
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
                "-H", f"Authorization: Bearer {key}",
                "-H", "Content-Type: application/json",
                "-d", json.dumps(payload),
                f"{base_url.rstrip('/')}/chat/completions",
            ],
            capture_output=True, text=True, timeout=timeout + 10,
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
        # HPSv2 raw cosine scores typically sit in [0.15, 0.38]; map smoothly to [0, 100]
        norm = max(0.0, min(100.0, (raw - 0.15) / 0.23 * 100.0))
        return {
            "status": "OK",
            "raw_score": round(raw, 4),
            "score_0_100": round(norm, 2),
        }
    except Exception as e:  # noqa: BLE001
        return {"status": "SKIPPED", "reason": f"hpsv2 execution error: {e}"[:180], "score_0_100": None}


def combine_reward_signals(
    *,
    cosmos_result: dict[str, Any] | None = None,
    hpsv2_result: dict[str, Any] | None = None,
    image_metric_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fuse available multi-signal rewards (Cosmos Reason + local HPSv2 + deterministic image metrics)."""
    components: list[tuple[str, float, float]] = []
    if isinstance(cosmos_result, dict) and cosmos_result.get("score_0_100") is not None:
        components.append(("cosmos_reason", float(cosmos_result["score_0_100"]), 0.45))
    if isinstance(hpsv2_result, dict) and hpsv2_result.get("score_0_100") is not None:
        components.append(("hpsv2", float(hpsv2_result["score_0_100"]), 0.30))
    if isinstance(image_metric_result, dict) and image_metric_result.get("similarity_score_0_100") is not None:
        components.append(("deterministic_image", float(image_metric_result["similarity_score_0_100"]), 0.25))

    if not components:
        return {"status": "SKIPPED", "score_0_100": None, "signals": {}}

    wsum = sum(w for _, _, w in components)
    fused = sum(s * w for _, s, w in components) / wsum
    return {
        "status": "OK",
        "score_0_100": round(max(0.0, min(100.0, fused)), 2),
        "signals": {name: round(val, 2) for name, val, _ in components},
    }
