#!/usr/bin/env python3
"""Automatic Front Reference Image Fetcher & Palette Extractor for AgentRig.

Resolution cascade:
  1. Explicit local file path or http(s):// image URL
  2. Optional NVIDIA NIM GenAI Text-to-Image (when NVIDIA_API_KEY is available)
  3. Free open-license internet search (Wikimedia Commons + Openverse, no API key)

All steps fail-soft (status=skipped) when offline so scaffolding never blocks.
Also extracts dominant foreground RGB palette hints (primary/secondary/accent)
from the resolved PNG/JPEG using Pillow when available or pure-Python PNG fallback.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import struct
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "AgentRig/1.0 (https://github.com/rachel1hen/agentrig)"
MAX_IMAGE_BYTES = 12 * 1024 * 1024

_BAD_IMAGE_TOKENS = (
    "logo", "icon", "flag", "map", "chart", "diagram", "coat_of_arms",
    "signature", "watermark", "placeholder", "banner", "screenshot", "sprite_sheet",
    "sprite", "pixel_art", "pixelart", "8bit", "8-bit", "16bit", "16-bit", "tileset",
    "spiderman", "spider-man", "spider_man", "batman", "superman", "avengers", "marvel", "dc_comics",
    "versus", "fighting", "fight", "battle", "brawl", "clash", "duel", "comic", "poster",
    "collage", "wallpaper", "meme", "gameplay", "arcade", "nes", "snes", "gba",
    "minecraft", "voxel", "lowpoly", "low_poly", "clipart", "silhouette", "vector_art",
)
_QUERY_NEGATIVES = "-spiderman -spider-man -pixel -sprite -fighting -comic -screenshot -logo -minecraft -clipart"


def _detect_image_magic(data: bytes) -> str | None:
    if len(data) < 12:
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"avif", b"avis"):
            return "avif"
        if brand in (b"heic", b"heix", b"hevc", b"mif1", b"msf1"):
            return "heic"
    return None


def _save_normalized_png(raw_bytes: bytes, out_path: Path) -> tuple[bool, tuple[int, int] | None, str]:
    """Convert raw image bytes to a clean RGB/RGBA PNG at `out_path`."""
    kind = _detect_image_magic(raw_bytes)
    if kind is None:
        return False, None, "unsupported or non-image payload"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import io
        from PIL import Image  # type: ignore[import-not-found]

        im = Image.open(io.BytesIO(raw_bytes))
        im.load()
        if max(im.size) > 1024:
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        if im.mode not in ("RGB", "RGBA"):
            im = im.convert("RGBA" if "A" in im.getbands() else "RGB")
        im.save(out_path, format="PNG")
        return True, (int(im.width), int(im.height)), f"normalized {kind}->png ({im.width}x{im.height})"
    except Exception:
        # Pure fallback without Pillow: keep PNG directly and verify IHDR size
        if kind == "png" and len(raw_bytes) >= 24:
            w, h = struct.unpack(">II", raw_bytes[16:24])
            out_path.write_bytes(raw_bytes)
            return True, (int(w), int(h)), f"saved png ({w}x{h})"
        # Container fallback: ffmpeg CLI (baked into CI Dockerfile) converts JPEG/WEBP/GIF -> PNG
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            tmp_in = out_path.with_name(f".tmp_ref_{os.getpid()}.{kind}")
            try:
                tmp_in.write_bytes(raw_bytes)
                proc = subprocess.run(
                    [
                        ffmpeg_bin, "-y", "-v", "error", "-i", str(tmp_in),
                        "-vf", "scale='min(1024,iw)':-1", "-frames:v", "1", str(out_path),
                    ],
                    capture_output=True, text=True, timeout=20,
                )
                if proc.returncode == 0 and out_path.is_file():
                    hdr = out_path.read_bytes()[:24]
                    if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n":
                        w, h = struct.unpack(">II", hdr[16:24])
                        return True, (int(w), int(h)), f"ffmpeg {kind}->png ({w}x{h})"
            except Exception:  # noqa: BLE001
                pass
            finally:
                tmp_in.unlink(missing_ok=True)
        return False, None, f"cannot decode {kind} without Pillow or ffmpeg"


def download_reference_url(url: str, out_path: Path, *, timeout: float = 20.0) -> tuple[bool, tuple[int, int] | None, str]:
    """Download an image URL safely and save as `out_path` PNG."""
    u = str(url or "").strip()
    if not u.startswith(("http://", "https://")):
        return False, None, "not an http/https URL"
    raw = b""
    ctype = ""
    last_err = ""
    user_agents = (
        USER_AGENT,
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    )
    for ua in user_agents:
        req = urllib.request.Request(u, headers={"User-Agent": ua, "Accept": "image/png,image/jpeg,image/webp,image/*;q=0.8,*/*;q=0.5"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = str(resp.headers.get("Content-Type") or "").lower()
                chunks: list[bytes] = []
                total = 0
                while True:
                    blk = resp.read(65536)
                    if not blk:
                        break
                    total += len(blk)
                    if total > MAX_IMAGE_BYTES:
                        return False, None, "image exceeds max size limit"
                    chunks.append(blk)
                raw = b"".join(chunks)
                last_err = ""
                break
        except Exception as e:  # noqa: BLE001
            last_err = f"download error: {type(e).__name__}: {e}"
    if last_err:
        return False, None, last_err
    if ctype and ("svg" in ctype or "html" in ctype or "xml" in ctype):
        return False, None, f"disallowed content-type: {ctype}"
    return _save_normalized_png(raw, out_path)


def _fetch_nvidia_nim_t2i(
    name: str,
    brief: str,
    out_path: Path,
    *,
    timeout: float = 45.0,
) -> tuple[bool, str]:
    """Try NVIDIA NIM Text-to-Image (if NVIDIA_API_KEY is configured) for a clean front turnaround reference."""
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    endpoint = os.environ.get(
        "AGENTRIG_T2I_ENDPOINT",
        "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell",
    ).strip()
    if not api_key and "ai.api.nvidia.com" in endpoint:
        return False, "NVIDIA_API_KEY not set"

    desc = f"{name}" + (f", {brief.strip()[:220]}" if brief.strip() else "")
    prompt = (
        f"Clean 3D game asset concept turnaround front view of {desc}, centered full subject facing forward, "
        "plain uniform neutral light gray studio background, even studio lighting, clear silhouette, no text, no watermark"
    )
    payloads = [
        {"prompt": prompt, "width": 768, "height": 768, "steps": 4, "seed": 42},
        {"text_prompts": [{"text": prompt, "weight": 1}], "cfg_scale": 5, "steps": 25, "seed": 42},
    ]
    endpoints = [endpoint]
    if "flux.1-schnell" in endpoint and "AGENTRIG_T2I_ENDPOINT" not in os.environ:
        endpoints.append("https://ai.api.nvidia.com/v1/genai/stabilityai/sdxl-turbo")

    for ep_idx, ep in enumerate(endpoints):
        body = json.dumps(payloads[min(ep_idx, len(payloads) - 1)]).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": USER_AGENT}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(ep, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:  # noqa: BLE001
            continue
        b64 = ""
        if isinstance(data, dict):
            if isinstance(data.get("image"), str):
                b64 = data["image"]
            elif isinstance(data.get("artifacts"), list) and data["artifacts"]:
                art0 = data["artifacts"][0]
                if isinstance(art0, dict):
                    b64 = str(art0.get("base64") or "")
            elif isinstance(data.get("data"), list) and data["data"]:
                d0 = data["data"][0]
                if isinstance(d0, dict):
                    b64 = str(d0.get("b64_json") or d0.get("image") or "")
        if b64:
            if "," in b64 and b64.startswith("data:image"):
                b64 = b64.split(",", 1)[1]
            try:
                raw = base64.b64decode(b64)
            except Exception:  # noqa: BLE001
                continue
            ok, _dims, msg = _save_normalized_png(raw, out_path)
            if ok:
                ep_name = ep.rsplit("/", 1)[-1]
                return True, f"nvidia_nim_t2i ({ep_name}): {msg}"
    return False, "NVIDIA NIM T2I unavailable"


_SEARCH_STOPWORDS = frozenset({
    "a", "an", "the", "on", "in", "at", "of", "for", "to", "with", "and", "or",
    "by", "from", "into", "onto", "stylized", "low", "poly", "game", "asset",
    "character", "model", "3d", "figure", "creature", "concept", "turnaround",
})


def _is_pixel_art_or_blocky(img_path: Path) -> bool:
    """Detect retro upscaled pixel-art sprites while sparing smooth renders and solid test PNGs."""
    try:
        from PIL import Image
        import numpy as np

        im = Image.open(img_path).convert("RGB")
        w, h = im.size
        if w < 64 or h < 64:
            return False
        arr = np.asarray(im, dtype=np.int16)
        uniq = len(np.unique(arr[::4, ::4].reshape(-1, 3), axis=0))
        if uniq < 6 or uniq > 72:
            return False
        dx = np.abs(arr[:, 1:] - arr[:, :-1]).sum(axis=2)
        dy = np.abs(arr[1:, :] - arr[:-1, :]).sum(axis=2)
        # Upscaled pixel art repeats rows/cols cleanly in >=2px steps with razor-sharp jumps
        same_even_x = float((dx[:, 0::2] == 0).mean())
        same_odd_x = float((dx[:, 1::2] == 0).mean())
        same_even_y = float((dy[0::2, :] == 0).mean())
        same_odd_y = float((dy[1::2, :] == 0).mean())
        stair_x = max(abs(same_even_x - same_odd_x), 0.0)
        stair_y = max(abs(same_even_y - same_odd_y), 0.0)
        sharp_jumps = float((dx > 40).mean() + (dy > 40).mean())
        return sharp_jumps > 0.02 and (stair_x > 0.25 or stair_y > 0.25)
    except Exception:
        return False


def _title_has_extra_subject(title: str, subject_tokens: list[str]) -> bool:
    t = re.sub(r"[^a-z0-9\s_-]+", " ", str(title or "").lower())
    if any(tok in t for tok in _BAD_IMAGE_TOKENS):
        return True
    if any(w in t for w in (" vs ", " versus ", " fighting ", " battling ", " with spider")):
        return True
    if subject_tokens and not any(st in t for st in subject_tokens):
        return False
    return False


_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_BRIEF_STOPWORDS = _SEARCH_STOPWORDS | frozenset({
    "sleek", "detailed", "high", "ultra", "realistic", "pbr", "texture", "textured",
    "model", "mesh", "asset", "game", "render", "view", "angle", "poly", "tris",
    "material", "metallic", "glossy", "matte", "clearcoat", "finish", "style",
})


def _is_localhost_url(url: str) -> bool:
    u = str(url or "").lower()
    return "127.0.0.1" in u or "localhost" in u or "::1" in u


def _extract_brief_keywords(brief: str, exclude: set[str], limit: int = 3) -> list[str]:
    clean_b = re.sub(r"\[[^\]]*\]", " ", str(brief or ""))
    clean_b = re.sub(r"[^A-Za-z0-9\s-]+", " ", clean_b)
    out: list[str] = []
    for tok in clean_b.split():
        low = tok.lower().strip("-")
        if len(low) <= 2 or low in exclude or low in _BRIEF_STOPWORDS or low.isdigit():
            continue
        if low not in out:
            out.append(low)
        if len(out) >= limit:
            break
    return out


def _build_search_queries(name: str, brief: str = "") -> list[str]:
    clean = re.sub(r"[^A-Za-z0-9\s-]+", " ", name).strip()
    raw_tokens = [t.lower() for t in clean.split() if len(t) > 1]
    core = [t for t in raw_tokens if t not in _SEARCH_STOPWORDS][:3]
    if not core:
        core = raw_tokens[:3] or ["character"]
    phrase = " ".join(core)
    lead = core[0]
    brief_kw = _extract_brief_keywords(brief, set(core), limit=3)
    focused = f"{phrase} {' '.join(brief_kw)}".strip() if brief_kw else phrase
    _car_toks = {"lamborghini", "ferrari", "porsche", "car", "supercar", "hypercar", "bus", "truck", "sedan", "suv", "vehicle"}
    _tree_toks = {"tree", "oak", "pine", "maple", "birch", "willow", "redwood", "bonsai", "banyan", "cherry", "spruce", "cedar", "palm"}
    if any(t in _car_toks for t in core):
        queries = [
            f"{focused} three quarter studio photo {_QUERY_NEGATIVES}",
            f"{phrase} studio isolated background photo {_QUERY_NEGATIVES}",
            f"{phrase} side profile exterior",
            phrase,
        ]
    elif any(t in _tree_toks for t in core):
        queries = [
            f"{focused} full isolated white background",
            f"{phrase} full tree branches leaves botanical photo",
            phrase,
            lead,
        ]
    else:
        queries = [
            f"{focused} studio three quarter view {_QUERY_NEGATIVES}",
            f"{phrase} isolated studio reference",
            phrase,
            lead,
        ]
    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        k = q.lower().strip()
        if k and k not in seen:
            seen.add(k)
            out.append(q)
    return out[:4]


def _candidate_url_ok(u: str, title: str = "") -> bool:
    low_u = str(u or "").strip().lower().split("?")[0]
    if not low_u.startswith(("http://", "https://")):
        return False
    if low_u.endswith((".svg", ".gif", ".ico", ".pdf")):
        return False
    low_t = str(title or "").lower()
    if any(tok in low_t for tok in _BAD_IMAGE_TOKENS):
        return False
    bad_hosts = ("gstatic.com", "google.com", "googleapis.com", "favicon", "shutterstock.com", "gettyimages.", "alamy.com", "dreamstime.com")
    if any(h in low_u for h in bad_hosts):
        return False
    return True


def _search_google_images(
    query: str,
    *,
    api_url: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    """Search Google Images via Custom Search JSON / Serper / SerpAPI if configured, else Google udm=2."""
    out: list[dict[str, Any]] = []
    cse_key = (os.environ.get("GOOGLE_CSE_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    cse_cx = (os.environ.get("GOOGLE_CSE_CX") or "").strip()
    if cse_key and cse_cx and not api_url:
        ep = "https://www.googleapis.com/customsearch/v1?" + urllib.parse.urlencode({
            "key": cse_key, "cx": cse_cx, "q": query,
            "searchType": "image", "num": "8", "safe": "active", "imgSize": "large",
        })
        try:
            with urllib.request.urlopen(urllib.request.Request(ep, headers={"User-Agent": USER_AGENT}), timeout=timeout) as resp:
                doc = json.loads(resp.read().decode("utf-8", errors="replace"))
            for item in (doc.get("items") or []):
                if not isinstance(item, dict):
                    continue
                u = str(item.get("link") or "").strip()
                t = str(item.get("title") or "")
                img_info = item.get("image") or {}
                w = int(img_info.get("width") or 768)
                h = int(img_info.get("height") or 768)
                if _candidate_url_ok(u, t) and w >= 256 and h >= 256 and (max(w, h) / max(1, min(w, h))) <= 2.6:
                    out.append({"source": "google_images", "url": u, "title": t, "width": w, "height": h})
            if out:
                return out
        except Exception:  # noqa: BLE001
            pass

    serper_key = (os.environ.get("SERPER_API_KEY") or "").strip()
    if serper_key and not api_url:
        try:
            body = json.dumps({"q": query, "num": 8}).encode("utf-8")
            req = urllib.request.Request(
                "https://google.serper.dev/images",
                data=body,
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json", "User-Agent": USER_AGENT},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                doc = json.loads(resp.read().decode("utf-8", errors="replace"))
            for item in (doc.get("images") or []):
                if not isinstance(item, dict):
                    continue
                u = str(item.get("imageUrl") or "").strip()
                t = str(item.get("title") or "")
                w = int(item.get("imageWidth") or 768)
                h = int(item.get("imageHeight") or 768)
                if _candidate_url_ok(u, t) and w >= 256 and h >= 256 and (max(w, h) / max(1, min(w, h))) <= 2.6:
                    out.append({"source": "google_images", "url": u, "title": t, "width": w, "height": h})
            if out:
                return out
        except Exception:  # noqa: BLE001
            pass

    base_url = api_url or os.environ.get("AGENTRIG_GOOGLE_IMAGES_API", "https://www.google.com/search")
    params = urllib.parse.urlencode({
        "q": query, "tbm": "isch", "udm": "2", "hl": "en", "gl": "us", "safe": "active",
    })
    sep = "&" if "?" in base_url else "?"
    req = urllib.request.Request(
        f"{base_url}{sep}{params}",
        headers={"User-Agent": _BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return []
    seen_u: set[str] = set()
    # Accept optional JSON format for mock tests OR HTML script image payloads from Google udm=2
    if raw.lstrip().startswith("{"):
        try:
            doc = json.loads(raw)
            for item in (doc.get("images") or doc.get("items") or doc.get("results") or []):
                if not isinstance(item, dict):
                    continue
                u = str(item.get("url") or item.get("link") or item.get("imageUrl") or "").strip()
                t = str(item.get("title") or "")
                w = int(item.get("width") or 768)
                h = int(item.get("height") or 768)
                if _candidate_url_ok(u, t) and w >= 256 and h >= 256 and u not in seen_u:
                    seen_u.add(u)
                    out.append({"source": "google_images", "url": u, "title": t, "width": w, "height": h})
            return out[:8]
        except Exception:  # noqa: BLE001
            pass
    for pat in (
        r"\"(https?://[^\"\\]+?\.(?:jpg|jpeg|png|webp)(?:\?[^\"\\]*)?)\"\s*,\s*(\d{3,4})\s*,\s*(\d{3,4})",
        r"\"(https?://[^\"\\]+?\.(?:jpg|jpeg|png|webp)(?:\?[^\"\\]*)?)\"",
    ):
        for m in re.finditer(pat, raw, re.I):
            u = m.group(1).replace("\\u003d", "=").replace("\\u0026", "&")
            if u in seen_u or not _candidate_url_ok(u):
                continue
            seen_u.add(u)
            w = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else 768
            h = int(m.group(3)) if m.lastindex and m.lastindex >= 3 else 768
            if w < 256 or h < 256 or (max(w, h) / max(1, min(w, h))) > 2.6:
                continue
            out.append({"source": "google_images", "url": u, "title": "", "width": w, "height": h})
            if len(out) >= 8:
                return out
    return out


def _search_bing_images(
    query: str,
    *,
    api_url: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    base_url = api_url or os.environ.get("AGENTRIG_BING_IMAGES_API", "https://www.bing.com/images/async")
    params = urllib.parse.urlencode({"q": query, "first": "1", "count": "12", "adlt": "strict"})
    sep = "&" if "?" in base_url else "?"
    req = urllib.request.Request(
        f"{base_url}{sep}{params}",
        headers={"User-Agent": _BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return []
    out: list[dict[str, Any]] = []
    seen_u: set[str] = set()
    for m in re.finditer(r"murl&quot;:&quot;(https?://[^&]+?)&quot;", html):
        u = m.group(1).strip()
        if u in seen_u or not _candidate_url_ok(u):
            continue
        seen_u.add(u)
        out.append({"source": "bing_images", "url": u, "title": "", "width": 768, "height": 768})
        if len(out) >= 8:
            break
    return out


def _search_wikipedia_pageimages(
    query: str,
    *,
    api_url: str | None = None,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    base_url = api_url or os.environ.get("AGENTRIG_WIKIPEDIA_API", "https://en.wikipedia.org/w/api.php")
    clean_q = re.sub(r"-[A-Za-z0-9_-]+", " ", query).strip()
    params = urllib.parse.urlencode({
        "action": "query", "generator": "search", "gsrsearch": clean_q,
        "gsrlimit": "5", "prop": "pageimages", "piprop": "thumbnail",
        "pithumbsize": "1024", "format": "json",
    })
    sep = "&" if "?" in base_url else "?"
    req = urllib.request.Request(f"{base_url}{sep}{params}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return []
    pages = ((doc.get("query") or {}).get("pages") or {}) if isinstance(doc, dict) else {}
    out: list[dict[str, Any]] = []
    for _pid, pg in pages.items():
        if not isinstance(pg, dict):
            continue
        title = str(pg.get("title") or "")
        th = pg.get("thumbnail") or {}
        u = str(th.get("source") or "").strip()
        w = int(th.get("width") or 0)
        h = int(th.get("height") or 0)
        if not u or w < 256 or h < 256 or not _candidate_url_ok(u, title):
            continue
        if (max(w, h) / max(1, min(w, h))) > 2.6:
            continue
        out.append({"source": "wikipedia", "url": u, "title": title, "width": w, "height": h})
    return out


def _search_wikimedia_commons(
    query: str,
    *,
    api_url: str | None = None,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    base_url = api_url or os.environ.get("AGENTRIG_WIKIMEDIA_API", "https://commons.wikimedia.org/w/api.php")
    params = urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrnamespace": "6",
        "gsrsearch": query,
        "gsrlimit": "8",
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": "768",
        "format": "json",
    })
    sep = "&" if "?" in base_url else "?"
    req = urllib.request.Request(f"{base_url}{sep}{params}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return []
    pages = ((doc.get("query") or {}).get("pages") or {}) if isinstance(doc, dict) else {}
    out: list[dict[str, Any]] = []
    for _pid, pg in pages.items():
        if not isinstance(pg, dict):
            continue
        title = str(pg.get("title") or "").lower()
        if any(tok in title for tok in _BAD_IMAGE_TOKENS) or title.endswith((".svg", ".pdf", ".djvu", ".webm", ".ogv")):
            continue
        infos = pg.get("imageinfo") or []
        if not infos or not isinstance(infos[0], dict):
            continue
        info = infos[0]
        mime = str(info.get("mime") or "").lower()
        if mime not in ("image/png", "image/jpeg", "image/webp"):
            continue
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if w < 256 or h < 256:
            continue
        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 2.6:
            continue
        u = str(info.get("thumburl") or info.get("url") or "").strip()
        if u:
            out.append({"source": "wikimedia", "url": u, "title": str(pg.get("title") or ""), "width": w, "height": h})
    return out


def _search_openverse(
    query: str,
    *,
    api_url: str | None = None,
    timeout: float = 12.0,
) -> list[dict[str, Any]]:
    base_url = api_url or os.environ.get("AGENTRIG_OPENVERSE_API", "https://api.openverse.org/v1/images/")
    params = urllib.parse.urlencode({"q": query, "page_size": "8", "mature": "false"})
    sep = "&" if "?" in base_url else "?"
    req = urllib.request.Request(f"{base_url}{sep}{params}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return []
    results = (doc.get("results") or []) if isinstance(doc, dict) else []
    out: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").lower()
        u = str(item.get("url") or "").strip()
        if not u or any(tok in title for tok in _BAD_IMAGE_TOKENS):
            continue
        low_u = u.lower().split("?")[0]
        if low_u.endswith((".svg", ".gif")):
            continue
        w = int(item.get("width") or 512)
        h = int(item.get("height") or 512)
        if w < 256 or h < 256:
            continue
        aspect = max(w, h) / max(1, min(w, h))
        if aspect > 2.6:
            continue
        out.append({"source": "openverse", "url": u, "title": str(item.get("title") or ""), "width": w, "height": h})
    return out


def extract_palette_hint(image_path: Path) -> dict[str, Any]:
    """Extract foreground dominant RGB palette & subject aspect ratio from an image (no heavy deps)."""
    if not image_path.is_file():
        return {}
    try:
        import sys
        verify_dir = Path(__file__).resolve().parent.parent
        if str(verify_dir) not in sys.path:
            sys.path.insert(0, str(verify_dir))
        import image_metrics

        arr = image_metrics.load_rgb_array(image_path)
    except Exception:  # noqa: BLE001
        return {}

    if isinstance(arr, list):
        h = len(arr)
        w = len(arr[0]) if h else 0
        if h == 0 or w == 0:
            return {}
        step_y = max(1, h // 32)
        step_x = max(1, w // 32)
        sample = [
            (int(arr[y][x][0]), int(arr[y][x][1]), int(arr[y][x][2]), y, x)
            for y in range(0, h, step_y)
            for x in range(0, w, step_x)
        ]
    else:
        import numpy as np

        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h == 0 or w == 0:
            return {}
        step_y = max(1, h // 32)
        step_x = max(1, w // 32)
        sub = arr[::step_y, ::step_x]
        sh, sw = sub.shape[:2]
        sample = [
            (int(sub[y, x, 0]), int(sub[y, x, 1]), int(sub[y, x, 2]), y * step_y, x * step_x)
            for y in range(sh)
            for x in range(sw)
        ]

    border = [px[:3] for px in sample if px[3] < int(0.08 * h) or px[3] > int(0.92 * h) or px[4] < int(0.08 * w) or px[4] > int(0.92 * w)]
    if border:
        bg_r = sorted(c[0] for c in border)[len(border) // 2]
        bg_g = sorted(c[1] for c in border)[len(border) // 2]
        bg_b = sorted(c[2] for c in border)[len(border) // 2]
    else:
        bg_r = bg_g = bg_b = 240

    fg = [
        px for px in sample
        if (abs(px[0] - bg_r) + abs(px[1] - bg_g) + abs(px[2] - bg_b)) > 48
    ]
    if len(fg) < max(8, len(sample) // 20):
        fg = [px for px in sample if (int(0.1 * h) <= px[3] <= int(0.9 * h) and int(0.1 * w) <= px[4] <= int(0.9 * w))]
    if not fg:
        return {}

    ys = [px[3] for px in fg]
    xs = [px[4] for px in fg]
    fg_w = max(1, max(xs) - min(xs) + 1)
    fg_h = max(1, max(ys) - min(ys) + 1)

    buckets: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for r, g, b, _y, _x in fg:
        key = (r >> 5, g >> 5, b >> 5)
        buckets.setdefault(key, []).append((r, g, b))
    ranked = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)

    swatches: list[list[float]] = []
    hexes: list[str] = []
    for _k, cols in ranked:
        mr = int(round(sum(c[0] for c in cols) / len(cols)))
        mg = int(round(sum(c[1] for c in cols) / len(cols)))
        mb = int(round(sum(c[2] for c in cols) / len(cols)))
        cand = [round(mr / 255.0, 3), round(mg / 255.0, 3), round(mb / 255.0, 3)]
        if any(math.sqrt(sum((cand[i] - s[i]) ** 2 for i in range(3))) < 0.14 for s in swatches):
            continue
        swatches.append(cand)
        hexes.append(f"#{mr:02x}{mg:02x}{mb:02x}")
        if len(swatches) >= 3:
            break

    return {
        "primary_rgb": swatches[0] if len(swatches) >= 1 else None,
        "secondary_rgb": swatches[1] if len(swatches) >= 2 else None,
        "accent_rgb": swatches[2] if len(swatches) >= 3 else None,
        "hex_swatches": hexes,
        "foreground_aspect_w_over_h": round(fg_w / fg_h, 3),
    }


def _vlm_score_candidate(
    img_path: Path,
    name: str,
    providers_path: Path | None,
    *,
    brief: str = "",
    judge_cache: list[Any] | None = None,
) -> float:
    """Optional fast VLM check: prefer clear single-subject studio views and reject off-topic photos."""
    try:
        import providers
        subj = f"{name} ({brief.strip()[:90]})" if brief.strip() else name
        manifest = {
            "id": "ref_screen/v1",
            "kind": name,
            "judge_questions": [{
                "id": "front_ref",
                "view": "front",
                "q": f"Does this image clearly show a single isolated {subj} as the sole main subject suitable for high-detail 3D modeling (NO fighting/vs crossover with other characters like Spider-Man, NO 8-bit pixel art sprite, NO screenshot, logo, or empty room)?",
                "want": "yes",
            }],
        }
        if judge_cache and judge_cache[0] is False:
            return 0.0
        prov = judge_cache[0] if (judge_cache and judge_cache[0] not in (None, False)) else None
        if prov is None:
            choose_kw: dict[str, Any] = {"timeout": 12, "providers_path": providers_path}
            if providers_path is not None:
                loaded = providers.load_providers(providers_path).get("judge") or []
                remote_judges = [
                    p for p in loaded
                    if providers.judge_vision.is_remote_endpoint(getattr(p, "base_url", ""))
                ]
                if remote_judges:
                    choose_kw["providers"] = remote_judges
            prov, _ = providers.choose_judge(manifest, img_path, **choose_kw)
            if judge_cache is not None:
                judge_cache[:] = [prov if prov is not None else False]
        if prov is None:
            return 0.0
        jrep = providers.judge_with(prov, manifest, [img_path], timeout=20)
        checks = jrep.get("checks") or []
        if checks and bool(checks[0].get("ok")):
            return 2.0
        if jrep.get("status") == "INCONCLUSIVE":
            return 0.0
        return -1.5
    except Exception:  # noqa: BLE001
        if judge_cache is not None:
            judge_cache.clear()
        return 0.0


def resolve_or_fetch_reference(
    name: str,
    brief: str = "",
    *,
    reference_image: str | Path | None = None,
    out_path: Path | None = None,
    repo_root: Path | None = None,
    auto_reference: bool = True,
    providers_path: Path | None = None,
    enable_vlm_screen: bool = False,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Resolve explicit local/URL reference OR auto-fetch a front reference via NVIDIA NIM / Openverse / Wikimedia."""
    root = repo_root or Path(__file__).resolve().parents[2]
    dest = out_path or (root / "build" / "ref_front.png")

    if reference_image:
        raw = str(reference_image).strip()
        if raw.startswith(("http://", "https://")):
            ok, _dims, msg = download_reference_url(raw, dest, timeout=timeout)
            if ok:
                return {
                    "status": "ok",
                    "source": "url",
                    "url": raw,
                    "path": dest,
                    "palette_hint": extract_palette_hint(dest),
                    "note": msg,
                }
            return {"status": "skipped", "source": "url", "url": raw, "path": None, "palette_hint": {}, "note": msg}
        cand = Path(raw)
        if not cand.is_file():
            cand = (root / raw).resolve()
        if cand.is_file():
            data = cand.read_bytes()
            ok, _dims, msg = _save_normalized_png(data, dest)
            if not ok:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, dest)
                msg = f"copied {cand.name}"
            return {
                "status": "ok",
                "source": "local_path",
                "url": "",
                "path": dest,
                "palette_hint": extract_palette_hint(dest),
                "note": msg,
            }
        return {"status": "skipped", "source": "local_path", "url": "", "path": None, "palette_hint": {}, "note": f"not found: {raw}"}

    if not auto_reference:
        return {"status": "skipped", "source": "disabled", "url": "", "path": None, "palette_hint": {}, "note": "auto-reference disabled"}

    # 1. Optional NVIDIA NIM T2I turnaround image
    nim_ok, nim_msg = _fetch_nvidia_nim_t2i(name, brief, dest, timeout=max(25.0, timeout))
    if nim_ok:
        return {
            "status": "ok",
            "source": "nvidia_nim_t2i",
            "url": "",
            "path": dest,
            "palette_hint": extract_palette_hint(dest),
            "note": nim_msg,
        }

    # 2. Google Images + Bing Images + Wikipedia + Openverse + Wikimedia search
    queries = _build_search_queries(name, brief)
    ov_env = os.environ.get("AGENTRIG_OPENVERSE_API", "")
    wm_env = os.environ.get("AGENTRIG_WIKIMEDIA_API", "")
    gg_env = os.environ.get("AGENTRIG_GOOGLE_IMAGES_API", "")
    bg_env = os.environ.get("AGENTRIG_BING_IMAGES_API", "")
    mock_ov_wm_only = (
        (_is_localhost_url(ov_env) or _is_localhost_url(wm_env))
        and not gg_env and not bg_env
    )
    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for q in queries:
        batch: list[dict[str, Any]] = []
        if not mock_ov_wm_only:
            batch.extend(_search_google_images(q, timeout=min(10.0, timeout)))
            batch.extend(_search_bing_images(q, timeout=min(10.0, timeout)))
            batch.extend(_search_wikipedia_pageimages(q, timeout=min(10.0, timeout)))
        batch.extend(_search_openverse(q, timeout=min(10.0, timeout)))
        batch.extend(_search_wikimedia_commons(q, timeout=min(10.0, timeout)))
        for c in batch:
            u = c["url"]
            if u not in seen_urls:
                seen_urls.add(u)
                candidates.append(c)
        if len(candidates) >= 8:
            break

    best_score = -999.0
    best_vlm = 0.0
    vlm_judged = False
    best_meta: dict[str, Any] | None = None
    valid_checked = 0
    max_to_check = 6 if enable_vlm_screen else 3
    vlm_judge_cache: list[Any] = []
    temp_dir = dest.parent / "_ref_candidates"
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        subj_toks = [t.lower() for t in re.findall(r"[a-z0-9]+", name) if len(t) > 2]
        for idx, cand in enumerate(candidates[:8]):
            if _title_has_extra_subject(str(cand.get("title") or ""), subj_toks):
                continue
            tmp_p = temp_dir / f"cand_{idx}.png"
            ok, dims, msg = download_reference_url(cand["url"], tmp_p, timeout=min(15.0, timeout))
            if not ok or dims is None:
                continue
            if _is_pixel_art_or_blocky(tmp_p):
                continue
            w, h = dims
            if w < 256 or h < 256:
                continue
            aspect_penalty = abs((w / max(1, h)) - 1.0)
            res_bonus = min(1.0, min(w, h) / 768.0)
            vlm_bonus = (
                _vlm_score_candidate(tmp_p, name, providers_path, brief=brief, judge_cache=vlm_judge_cache)
                if enable_vlm_screen
                else 0.0
            )
            if abs(vlm_bonus) > 0.05:
                vlm_judged = True
            score = res_bonus - 0.5 * aspect_penalty + vlm_bonus
            if score > best_score:
                best_score = score
                best_vlm = vlm_bonus
                best_meta = {
                    "tmp": tmp_p,
                    "source": cand["source"],
                    "url": cand["url"],
                    "title": cand.get("title", ""),
                    "note": f"{cand.get('source', 'web')}: {msg}",
                }
            valid_checked += 1
            if vlm_bonus > 0.0 or valid_checked >= max_to_check:
                break
        if best_meta is not None:
            if enable_vlm_screen and vlm_judged and best_vlm < 0.0:
                return {
                    "status": "skipped",
                    "source": "vlm_rejected",
                    "url": "",
                    "path": None,
                    "palette_hint": {},
                    "note": "fetched reference candidates failed VLM subject verification",
                }
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_meta["tmp"], dest)
            return {
                "status": "ok",
                "source": best_meta["source"],
                "url": best_meta["url"],
                "path": dest,
                "palette_hint": extract_palette_hint(dest),
                "note": best_meta["note"],
            }
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return {
        "status": "skipped",
        "source": "none",
        "url": "",
        "path": None,
        "palette_hint": {},
        "note": "no reachable internet reference candidate",
    }
