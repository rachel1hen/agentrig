"""Print which text/vision models this provider can actually call, and optionally filter a providers YAML.

Preference is expressed as patterns (step / minimax / glm / ...) rather than
exact slugs because this tier's `/v1/models` list is not the list of what it
provisions — it returns 404 for models it lists, and answers 503 for ones too
busy to serve. Run with `--filter-out <path>` before execution so 404 models
are stripped once and downstream stages only ping responding cloud models.

    python verify/improve/which_models.py --providers verify/improve/providers.yml \
        --role text
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import struct
import sys
import tempfile
import threading
import zlib
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import judge_vision  # noqa: E402
import providers as prov  # noqa: E402


def _write_tiny_png(path: Path) -> Path:
    """Write a minimal valid 16x16 RGB PNG using stdlib only for vision dry-run probes."""
    w, h = 16, 16
    raw = b"".join(b"\x00" + (b"\x40\x60\x80" * w) for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)
    return path


_CACHE_LOCK = threading.Lock()


def _capability_rank(slug: str, idx: int) -> tuple[int, float, int]:
    """Rank responding models so flagship 65B+ models always lead 30B/4B fallbacks."""
    pb = getattr(prov, "_model_param_billions", lambda _s: 0.0)(slug)
    tier = 0 if pb >= 65.0 else (1 if pb >= 24.0 else (2 if pb == 0.0 else 3))
    return (tier, -pb, idx)


def _probe_text_section(
    hub: prov.Provider | None,
    sec: dict[str, Any],
    max_probe: int,
    cache: dict[str, tuple[str, str]],
) -> tuple[list[str], list[str], list[str]]:
    """Probe candidates in `sec` in parallel; return (ok_models, bad_404_models, transient_models)."""
    if hub is None or not judge_vision.is_remote_endpoint(hub.base_url):
        return [], [], []
    if sec.get("discover") is False and not [
        m for m in (sec.get("prefer") or []) if m != sec.get("local_fallback_model")
    ]:
        return [], [], []
    selected = prov._candidates(hub, sec)[:max_probe]
    if not selected:
        return [], [], []

    def _probe_one(slug: str) -> tuple[str, str]:
        with _CACHE_LOCK:
            cached = cache.get(slug)
        if cached is not None:
            return cached[0], slug
        model = prov.TextModel(hub, slug)
        try:
            model.complete(
                [{"role": "user", "content": "reply with the word: ok"}],
                max_tokens=16,
                timeout=45,
                retries=0,
                stream=False,
            )
            st, msg = "ok", ""
        except prov.ProviderError as e:
            emsg = str(e)
            if prov._is_capacity(emsg) or ("timed out" in emsg.lower() and "404" not in emsg):
                st = "unknown"
            else:
                st = "bad"
            msg = emsg
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            st = "unknown" if prov._is_capacity(msg) else "bad"
        with _CACHE_LOCK:
            cache[slug] = (st, msg)
        return st, slug

    statuses: dict[str, str] = {}
    workers = min(4, len(selected))
    if workers <= 1:
        for slug in selected:
            st, s = _probe_one(slug)
            statuses[s] = st
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for st, s in pool.map(_probe_one, selected):
                statuses[s] = st

    ok_m = [s for s in selected if statuses.get(s) == "ok"]
    bad_m = [s for s in selected if statuses.get(s) == "bad"]
    unk_m = [s for s in selected if statuses.get(s) not in ("ok", "bad")]
    ok_m = [s for _idx, s in sorted(enumerate(ok_m), key=lambda pair: _capability_rank(pair[1], pair[0]))]
    return ok_m, bad_m, unk_m


def _apply_text_filter(
    sec: dict[str, Any],
    ok_m: list[str],
    bad_m: list[str],
    unk_m: list[str],
) -> None:
    if not isinstance(sec, dict):
        return
    excl = [str(x) for x in (sec.get("exclude") or [])]
    bad_set = set(bad_m)
    for b in bad_m:
        if b not in excl:
            excl.append(b)
    if bad_m:
        sec["exclude"] = excl
    if ok_m:
        # Pin responding cloud models ranked largest-tier first, PLUS keep up to 3 transient 65B+
        # flagship models (e.g. cold/busy DeepSeek/Qwen-235B during probe) so the Coordinate Architect
        # and full-timeout rewrite passes can still reach billion-parameter frontier models.
        ordered_ok = [s for _idx, s in sorted(enumerate(ok_m), key=lambda pair: _capability_rank(pair[1], pair[0]))]
        large_unk = [
            s for _i, s in sorted(enumerate(unk_m), key=lambda pair: _capability_rank(pair[1], pair[0]))
            if _capability_rank(s, 0)[0] == 0 and s not in ordered_ok
        ]
        extra_unk = [u for u in unk_m if u not in ordered_ok and u not in large_unk]
        pinned = ordered_ok + large_unk[:3] + (extra_unk[:1] if len(ordered_ok) < 2 else [])
        sec["prefer"] = pinned
        sec["discover"] = False
    elif bad_set:
        pref = [str(m) for m in (sec.get("prefer") or []) if str(m) not in bad_set]
        if pref:
            sec["prefer"] = pref


def _probe_and_filter_judges(
    raw_doc: dict[str, Any],
    loaded_judges: list[prov.Provider],
    max_probe: int,
) -> tuple[list[str], list[str], list[str]]:
    """Dry-run remote vision judges once and filter 404/unprovisioned entries out of `raw_doc['judge']`."""
    remote_raw = [
        (idx, entry)
        for idx, entry in enumerate(raw_doc.get("judge") or [])
        if isinstance(entry, dict) and judge_vision.is_remote_endpoint(str(entry.get("base_url") or ""))
    ]
    if not remote_raw:
        return [], [], []

    expanded: list[tuple[prov.Provider, dict[str, Any]]] = []
    seen_slugs: set[str] = set()
    for p in loaded_judges:
        if not judge_vision.is_remote_endpoint(p.base_url):
            continue
        if p.api_key_env and not os.environ.get(p.api_key_env, "").strip():
            continue
        if p.model == "auto_nvidia":
            try:
                cap = min(max_probe, int(p.config.get("max_probe") or max_probe))
                cands = prov._vision_candidates(p)[:cap]
            except prov.ProviderError:
                cands = []
            for m in cands:
                if m in seen_slugs:
                    continue
                seen_slugs.add(m)
                expanded.append((
                    prov.Provider(
                        id=f"{p.id}:{m.split('/')[-1]}",
                        kind=p.kind,
                        base_url=p.base_url,
                        model=m,
                        api_key_env=p.api_key_env,
                        extra_body=p.extra_body if "nemotron" in m.lower() else {},
                        note=p.note,
                        setup=p.setup,
                        config=p.config,
                    ),
                    p.config,
                ))
        elif p.model not in seen_slugs:
            seen_slugs.add(p.model)
            expanded.append((p, p.config))

    if not expanded:
        return [], [], []

    ok_v: list[str] = []
    bad_404_v: list[str] = []
    trans_v: list[str] = []
    ok_entries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        sample = _write_tiny_png(Path(td) / "dry_run_probe.png")
        targets = expanded[: max(1, max_probe)]

        def _probe_v(item: tuple[prov.Provider, dict[str, Any]]) -> tuple[prov.Provider, dict[str, Any]]:
            cand_p, _cfg = item
            rec = prov.probe(
                cand_p,
                sample,
                "Is this a flat rectangular mechanical plate with circular holes?",
                "no",
                timeout=25,
                retries=0,
            )
            return cand_p, rec

        if len(targets) <= 1:
            v_results = [_probe_v(it) for it in targets]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
                v_results = list(pool.map(_probe_v, targets))

        for cand_p, rec in v_results:
            slug = str(rec.get("model") or cand_p.model)
            if rec.get("ok"):
                ok_v.append(slug)
                entry_dict: dict[str, Any] = {
                    "id": cand_p.id,
                    "kind": cand_p.kind,
                    "base_url": cand_p.base_url,
                    "model": slug,
                }
                if cand_p.api_key_env:
                    entry_dict["api_key_env"] = cand_p.api_key_env
                if cand_p.extra_body:
                    entry_dict["extra_body"] = dict(cand_p.extra_body)
                ok_entries.append(entry_dict)
            else:
                err = str(rec.get("error") or "")
                if prov._is_permanent_judge_error(err):
                    bad_404_v.append(slug)
                else:
                    trans_v.append(slug)
    local_entries = [
        entry
        for entry in (raw_doc.get("judge") or [])
        if isinstance(entry, dict) and not judge_vision.is_remote_endpoint(str(entry.get("base_url") or ""))
    ]
    bad_set = set(bad_404_v)
    if ok_entries:
        # Pin ONLY responding cloud vision judges ahead of local fallbacks — no dead 404 or auto-discovery probes left.
        raw_doc["judge"] = ok_entries + local_entries
    elif bad_set:
        cleaned_judges: list[dict[str, Any]] = []
        for entry in (raw_doc.get("judge") or []):
            if not isinstance(entry, dict):
                continue
            mdl = str(entry.get("model") or "")
            if mdl in bad_set:
                continue
            if mdl == "auto_nvidia":
                ent = dict(entry)
                pref = [str(m) for m in (ent.get("prefer") or []) if str(m) not in bad_set]
                excl = [str(m) for m in (ent.get("exclude") or [])]
                for b in bad_404_v:
                    if b not in excl:
                        excl.append(b)
                if pref:
                    ent["prefer"] = pref
                ent["exclude"] = excl
                cleaned_judges.append(ent)
            else:
                cleaned_judges.append(entry)
        raw_doc["judge"] = cleaned_judges

    return ok_v, bad_404_v, trans_v


def filter_providers_file(in_path: Path, out_path: Path, *, max_probe: int = 8) -> dict[str, Any]:
    """Dry-run remote text + decider + vision models and write a clean providers YAML skipping 404s."""
    raw_doc = yaml.safe_load(in_path.read_text(encoding="utf-8")) or {}
    loaded = prov.load_providers(in_path)
    judges = loaded["judge"]

    text_cache: dict[str, tuple[str, str]] = {}
    text_sec = raw_doc.get("text")
    ok_t: list[str] = []
    bad_t: list[str] = []
    if isinstance(text_sec, dict):
        hub_t = prov._text_hub("text", text_sec, judges)
        ok_t, bad_t, unk_t = _probe_text_section(hub_t, text_sec, max_probe, text_cache)
        _apply_text_filter(text_sec, ok_t, bad_t, unk_t)

    dec_sec = raw_doc.get("decider")
    ok_d: list[str] = []
    bad_d: list[str] = []
    if isinstance(dec_sec, dict):
        hub_d = prov._text_hub("decider", dec_sec, judges)
        ok_d, bad_d, unk_d = _probe_text_section(hub_d, dec_sec, max_probe, text_cache)
        _apply_text_filter(dec_sec, ok_d, bad_d, unk_d)

    ok_v, bad_v, trans_v = _probe_and_filter_judges(raw_doc, judges, max_probe)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(raw_doc, sort_keys=False), encoding="utf-8")
    summary = {
        "text_ok": ok_t,
        "text_404_dropped": bad_t,
        "decider_ok": ok_d,
        "decider_404_dropped": bad_d,
        "vision_ok": ok_v,
        "vision_404_dropped": bad_v,
        "vision_transient": trans_v,
    }
    print(
        f"[dry-run] filtered {out_path.name}: "
        f"text ok={len(ok_t)} dropped_404={len(bad_t)} transient={len(unk_t) if isinstance(text_sec, dict) else 0}; "
        f"vision ok={len(ok_v)} dropped_404={len(bad_v)} transient={len(trans_v)}"
    )
    if ok_t:
        print(f"[dry-run] responding cloud text: {ok_t}")
    if ok_v:
        print(f"[dry-run] responding cloud vision: {ok_v}")
    if bad_t or bad_v:
        print(f"[dry-run] stripped unprovisioned/404 models: text={bad_t}, vision={bad_v}")
    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="List and probe this account's NIM models.")
    ap.add_argument("--providers", help="providers.yml override")
    ap.add_argument("--role", default="text", choices=["judge", "text", "decider"])
    ap.add_argument("--probe", type=int, default=6,
                    help="how many selected models to health-probe")
    ap.add_argument("--filter-out", help="write filtered providers YAML containing working / non-404 models only")
    args = ap.parse_args(argv)

    path = Path(args.providers) if args.providers else None
    if args.filter_out:
        in_p = path or (Path(__file__).resolve().parent / "providers.yml")
        filter_providers_file(in_p, Path(args.filter_out), max_probe=max(1, int(args.probe)))
        return 0

    loaded = prov.load_providers(path)
    judges = loaded["judge"]

    if args.role == "judge":
        keys = [p for p in judges if p.api_key_env]
        if not keys:
            print("no judge provider carries an API key")
            return 3
        hub = keys[0]
        listed = prov.nvidia_models(hub)
        v_probe = prov.Provider(
            id="nvidia_vision_probe", kind="openai", base_url=hub.base_url,
            model="auto_nvidia", api_key_env=hub.api_key_env, config={},
        )
        cands = prov._vision_candidates(v_probe)
        print(f"provider {hub.id}: {len(listed)} listed, {len(cands)} vision candidates:")
        for m in cands[:12]:
            print(f"  {m}")
        return 0

    cfg = loaded.get(args.role) or {}
    hub = prov._text_hub(args.role, cfg, judges)
    if hub is None:
        print("no provider carries an API key, so there is nothing to discover")
        return 3
    print(f"provider {hub.id} at {hub.base_url}")
    try:
        listed = prov.nvidia_models(hub)
    except prov.ProviderError as e:
        print(f"FAIL: could not list models: {e}")
        return 2
    patterns = [str(p) for p in (cfg.get("patterns") or prov.TEXT_PATTERNS)]
    exclude = [str(p) for p in (cfg.get("exclude") or prov.NOT_TEXT)]
    print(f"{len(listed)} models listed; patterns {patterns}")
    print(f"excluded by name: "
          f"{[m for m in listed if any(b in m.lower() for b in exclude)][:12]}")
    selected = prov._candidates(hub, cfg)[:args.probe]
    print(f"\nselected for --role {args.role} (best first):")
    for m in selected:
        print(f"  {m}")
    print("\nprobing each with one one-word call:")
    healthy = []
    for m in selected:
        model = prov.TextModel(hub, m)
        try:
            out = model.complete([{"role": "user", "content": "reply with the word: ok"}],
                                 max_tokens=16, timeout=60, retries=0)
            print(f"  OK      {m} -> {out[:24]!r}")
            healthy.append(m)
        except prov.ProviderError as e:
            reason = "capacity" if prov._is_capacity(str(e)) else "unreachable"
            print(f"  {reason:9} {m} -> {str(e)[:110]}")
    print(f"\n{len(healthy)} of {len(selected)} answered: {healthy}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
