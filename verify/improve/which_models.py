"""Print which text models this provider can actually call, and probe them.

Preference is expressed as patterns (step / minimax / glm / ...) rather than
exact slugs because this tier's `/v1/models` list is not the list of what it
provisions — it returns 404 for models it lists, and answers 503 for ones too
busy to serve. This prints the whole truth once: every listed id, which ones the
patterns select, which are excluded as provably non-generative, and which answer
a one-word probe. Run it with a real key, then pin the ids that worked.

    python verify/improve/which_models.py --providers verify/improve/providers.yml \
        --role text
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import providers as prov  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="List and probe this account's NIM models.")
    ap.add_argument("--providers", help="providers.yml override")
    ap.add_argument("--role", default="text", choices=["judge", "text", "decider"])
    ap.add_argument("--probe", type=int, default=6,
                    help="how many selected models to health-probe")
    args = ap.parse_args(argv)

    path = Path(args.providers) if args.providers else None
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