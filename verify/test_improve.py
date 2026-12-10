"""Self-tests for the self-sustaining improve loop.

Runs the loop end to end against a fake OpenAI-compatible judge server on
127.0.0.1, so no API key and no network is involved: the provider chain, the
variant sweep, the gate handoff and the ranked report are all exercised for
real. Needs the engine binary the other jobs build (verify/run_pipeline.py
finds it, exactly as recipe-gate does).

Run: python verify/test_improve.py
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))
sys.path.insert(0, str(ROOT / "verify" / "improve"))

import castle  # noqa: E402
import glb_materials  # noqa: E402
import providers as providers_mod  # noqa: E402
import rewrite as rewrite_mod  # noqa: E402
import run_improve  # noqa: E402
import sweep  # noqa: E402
from providers import choose_judge, load_providers  # noqa: E402

RECIPES = [ROOT / "recipes" / "biped" / "v2", ROOT / "recipes" / "quadruped" / "v2"]

# A canned castle the fake author returns. Thin-walled so the interior oracle has
# something to measure, and built like the horse pack (assembly → rig_from_parts
# → clip → pack_clips → state_machine → lint) so it exercises the same operators
# a real attempt would.
CANNED_CASTLE = """// canned castle for the self-test
keep = assembly()
  | part_box("floor", size=(26.0, 26.0, 0.4), at=(0.0, 0.0, 0.0), color=(0.55, 0.55, 0.58))
  | part_box("wall_n_l", size=(8.0, 0.4, 6.0), at=(-9.0, 12.8, 3.2), color=(0.78, 0.74, 0.68))
  | part_box("wall_n_r", size=(8.0, 0.4, 6.0), at=(9.0, 12.8, 3.2), color=(0.78, 0.74, 0.68))
  | part_box("wall_s", size=(26.0, 0.4, 6.0), at=(0.0, -12.8, 3.2), color=(0.78, 0.74, 0.68))
  | part_box("wall_e", size=(0.4, 26.0, 6.0), at=(12.8, 0.0, 3.2), color=(0.78, 0.74, 0.68))
  | part_box("wall_w", size=(0.4, 26.0, 6.0), at=(-12.8, 0.0, 3.2), color=(0.78, 0.74, 0.68))
  | part_box("roof", size=(26.0, 26.0, 0.5), at=(0.0, 0.0, 6.4), color=(0.35, 0.30, 0.42))
  | part_cyl("tower_nw", r=1.4, h=9.0, axis=z, at=(-11.0, 11.0, 4.5), color=(0.82, 0.80, 0.76))
  | part_cyl("tower_ne", r=1.4, h=9.0, axis=z, at=(11.0, 11.0, 4.5), color=(0.82, 0.80, 0.76))
  | part_cyl("tower_sw", r=1.4, h=9.0, axis=z, at=(-11.0, -11.0, 4.5), color=(0.82, 0.80, 0.76))
  | part_cyl("tower_se", r=1.4, h=9.0, axis=z, at=(11.0, -11.0, 4.5), color=(0.82, 0.80, 0.76))
  | part_cyl("spire_nw", r=0.9, h=2.6, axis=z, at=(-11.0, 11.0, 10.3), color=(0.55, 0.18, 0.20))
  | part_cyl("spire_ne", r=0.9, h=2.6, axis=z, at=(11.0, 11.0, 10.3), color=(0.55, 0.18, 0.20))
  | part_cyl("spire_sw", r=0.9, h=2.6, axis=z, at=(-11.0, -11.0, 10.3), color=(0.55, 0.18, 0.20))
  | part_cyl("spire_se", r=0.9, h=2.6, axis=z, at=(11.0, -11.0, 10.3), color=(0.55, 0.18, 0.20))
  | part_cyl("column_a", r=0.35, h=5.6, axis=z, at=(-3.0, -3.0, 3.0), color=(0.88, 0.86, 0.82))
  | part_cyl("column_b", r=0.35, h=5.6, axis=z, at=(3.0, -3.0, 3.0), color=(0.88, 0.86, 0.82))
  | part_box("dais", size=(8.0, 5.0, 0.6), at=(0.0, -6.0, 0.6), color=(0.62, 0.28, 0.16))
  | part_box("banner", size=(0.1, 0.1, 3.0), at=(0.0, 12.6, 4.5), color=(0.18, 0.24, 0.62))

castle = keep
  | rig_from_parts(root="floor", name="castle", density=750.0)
  | joint("j_tower_nw", parent="floor", child="tower_nw", type="fixed", anchor=(0.0, 0.0, 0.0))
  | joint("j_tower_ne", parent="floor", child="tower_ne", type="fixed", anchor=(0.0, 0.0, 0.0))
  | joint("j_tower_sw", parent="floor", child="tower_sw", type="fixed", anchor=(0.0, 0.0, 0.0))
  | joint("j_tower_se", parent="floor", child="tower_se", type="fixed", anchor=(0.0, 0.0, 0.0))

idle = castle
  | animate(name="idle", duration=4.0, fps=30, loop=true)
  | wind_sway(dir=(1.0, 0.0, 0.0), speed=6.0)
  | lint(swept_collision=false)

pack = pack_clips([idle])
  | state_machine(name="CastleSM", entry="idle", transitions=[])
  | lint(swept_collision=false)
"""


def _echo_script(prompt: str) -> str:
    """Pull the fenced script out of a rewrite prompt and change nothing but form."""
    import re

    blocks = re.findall(r"```\n(.*?)```", prompt, re.S)
    if not blocks:
        return CANNED_CASTLE
    script = max(blocks, key=len)
    return "// fake rewrite: unchanged behaviour\n" + script.rstrip() + "\n"

# Question text -> the answer the fake judge gives. The canary question appears
# in both packs and must answer "no" or the chain is allowed to skip the provider.
FAKE_ANSWERS = [
    ("flat rectangular mechanical plate", "no"),
    ("rigid mechanical component", "no"),
    ("arms", "2"),
    ("legs", "4"),
    ("frames", "8"),
]


class FakeJudge(BaseHTTPRequestHandler):
    def log_message(self, *_args):  # keep test output readable
        pass

    def do_POST(self):  # noqa: N802 — http.server's interface
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        text = ""
        for msg in body.get("messages", []):
            content = msg.get("content")
            text += content if isinstance(content, str) else " ".join(
                str(c.get("text", "")) for c in content or [])

        # Order matters: the skill pack embeds canary and judge-question text
        # verbatim, so the stub discriminates on prompt SHAPE first, content second.
        if "Write the castle script now" in text:
            answer = CANNED_CASTLE
        elif "Current pack script:" in text:
            answer = _echo_script(text)
        elif "JSON only" in text:
            answer = '{"keep": ["base"], "changes": [], "continue": false}'
        elif "reply with the word: ok" in text:
            answer = "ok"
        elif "explaining an automated" in text:
            answer = "The winner matched the shipped pack on every answered question."
        elif "Is this a flat rectangular mechanical plate" in text:
            answer = "no"
        elif "rigid mechanical component" in text:
            answer = "no"
        else:
            answer = "yes"
            for needle, reply in FAKE_ANSWERS:
                if needle in text:
                    answer = reply
                    break
        payload = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": answer}}]
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _fake_providers_yml(path: Path, port: int, fake_model: str = "fake-judge-v1") -> Path:
    # api_key_env marks the fake rung as the API-key holder, which is what makes
    # it the hub for the text and decider models too — one local rung stands in
    # for the whole provider chain.
    os.environ["FAKE_TEST_KEY"] = "fake-key"
    path.write_text(
        "version: 1\n"
        "judge:\n"
        "  - id: fake_openai\n"
        "    kind: openai\n"
        f"    base_url: http://127.0.0.1:{port}/v1\n"
        f"    model: {fake_model}\n"
        "    api_key_env: FAKE_TEST_KEY\n"
        "    extra_body: {}\n"
        "text:\n"
        "  prefer: [fake/text-model]\n"
        "  discover: false\n"
        "  rotate: true\n"
        "decider:\n"
        "  prefer: [fake/decider-model]\n"
        "  discover: false\n"
        "  rotate: false\n",
        encoding="utf-8")
    return path


# ----------------------------------------------------------------------- the tests


def test_dead_provider_is_skipped(tmp: Path, port: int) -> None:
    """An unreachable provider in front of a working one must not fail the run."""
    workdir = tmp / "dead"
    workdir.mkdir(parents=True, exist_ok=True)
    yml = workdir / "providers.yml"
    yml.write_text(
        "version: 1\n"
        "judge:\n"
        "  - id: dead_first\n"
        "    kind: openai\n"
        "    base_url: http://127.0.0.1:1/v1\n"     # nothing listens here
        "    model: whatever\n"
        "    extra_body: {}\n"
        f"  - id: fake_second\n"
        "    kind: openai\n"
        f"    base_url: http://127.0.0.1:{port}/v1\n"
        "    model: fake-judge-v1\n"
        "    extra_body: {}\n",
        encoding="utf-8")
    recipe = RECIPES[0]
    manifest = json.loads("{}")  # placeholder
    import yaml

    manifest = yaml.safe_load((recipe / "manifest.yml").read_text(encoding="utf-8"))
    provider, probes = choose_judge(manifest, _some_render(recipe, tmp), providers_path=yml)
    assert provider is not None, "chain failed to reach the second provider"
    assert provider.id == "fake_second", f"picked {provider.id}, expected the live one"
    assert probes[0]["id"] == "dead_first" and not probes[0]["ok"], "dead rung not recorded"
    print("  dead provider skipped, live rung selected")


def _png_bytes() -> bytes:
    """A minimal valid 1x1 RGBA PNG, built rather than pasted from hex."""
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\xff\xff\xff")
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def _some_render(recipe: Path, tmp: Path) -> Path:
    """Bytes to send the chain; the fake judge never inspects the image."""
    out = tmp / "fake-render.png"
    out.write_bytes(_png_bytes())
    return out


def test_no_provider_means_inconclusive(tmp: Path) -> None:
    """With no reachable provider the report says so instead of guessing."""
    workdir = tmp / "none"
    workdir.mkdir(parents=True, exist_ok=True)
    yml = workdir / "providers.yml"
    yml.write_text("version: 1\njudge:\n  - id: dead_only\n    kind: openai\n"
                   "    base_url: http://127.0.0.1:1/v1\n    model: x\n    extra_body: {}\n",
                   encoding="utf-8")
    result = run_improve.improve_recipe(
        "biped/v2", workdir / "run", rounds=1, max_variants=1, verbose=False,
        providers_path=yml)
    assert result.get("judge", {}).get("provider") is None, "expected no provider"
    assert "advisory" in (result.get("judge", {}).get("note") or ""), \
        result.get("judge", {}).get("note")
    assert "nothing judged" in (result.get("note") or ""), result.get("note")
    print("  no provider: loop returns advisory, no crash")


def test_sweep_expansion(tmp: Path) -> None:
    import yaml

    for recipe in RECIPES:
        axes = sweep.load_axes(recipe)
        assert axes, f"{recipe.name} declares no axes"
        manifest = yaml.safe_load((recipe / "manifest.yml").read_text(encoding="utf-8"))
        script = recipe / manifest.get("script", "")
        if not script.exists():
            for p in sorted(recipe.glob("*.bd")):
                script = p
                break
        expanded = sweep.expand_axes(script.read_text(encoding="utf-8"), axes)
        assert expanded, f"{recipe.name}/improve.yml matches nothing in {script.name}"
        names = [name for name, _, _ in expanded]
        assert len(set(names)) == len(names), "duplicate variant names"
        for name, text, changes in expanded:
            assert text != script.read_text(encoding="utf-8"), f"{name} changed nothing"
            assert changes, f"{name} records no change"
    print(f"  sweep expands {len(RECIPES)} recipes into distinct variants, "
          "every axis matches the shipped pack")


def test_loop_end_to_end(tmp: Path, port: int) -> None:
    yml = _fake_providers_yml(tmp / "providers.yml", port)
    workdir = tmp / "e2e"
    result = run_improve.improve_recipe(
        "biped/v2", workdir, rounds=2, max_variants=3, verbose=False,
        providers_path=yml, judge_timeout=60)
    publish = tmp / "published"
    run_improve.publish(result, publish, workdir)
    assert (publish / "report.json").exists(), "no report.json published"
    assert (publish / "report.md").exists(), "no report.md published"
    names = [v["name"] for v in result["variants"]]
    assert "base" in names, f"shipped pack missing from the report: {names}"
    assert result["judge"]["provider"], "loop never selected a provider"
    base = next(v for v in result["variants"] if v["name"] == "base")
    assert base.get("score") is not None, "shipped pack was not judged"
    assert base["score"] >= 5, f"fake judge answered poorly: {base['score']}/{base['total']}"
    rejected = [v for v in result["variants"] if v["status"] == "rejected"]
    judged = [v for v in result["variants"] if v["status"] == "judged"]
    assert rejected or judged, "no variant was run at all"
    for v in rejected:
        assert v.get("detail"), "rejected variant carries no reason"
    ranking = result.get("ranking") or []
    assert ranking and ranking[0] == result.get("winner"), "winner is not first in the ranking"
    best = publish / "best"
    assert best.exists() and (best / "variant.name").exists(), "no best/ published"
    md = (publish / "report.md").read_text(encoding="utf-8")
    assert "Improve loop" in md and "| variant |" in md, "markdown report is malformed"
    print(f"  end to end: {len(names)} variants, winner={result.get('winner')}, "
          f"promoted={result.get('promoted')}, {len(rejected)} rejected, "
          f"judge={result['judge']['provider']['id']}")


def test_castle_stage(tmp: Path, port: int) -> None:
    """The benchmark stage: author, gate, capture views, score, learn."""
    yml = _fake_providers_yml(tmp / "providers.yml", port)
    workdir = tmp / "castle-run"
    result = run_improve.run_castle(workdir, providers_path=yml,
                                    lessons="- no lessons yet", judge_timeout=60,
                                    verbose=False)
    assert result.get("status") in ("judged", "rejected"), result
    assert isinstance(result.get("lessons"), list), "no lessons recorded"
    attempt = workdir / "castle"
    assert (attempt / "castle.bd").exists(), "no castle script was written"
    assert (attempt / "manifest.yml").exists(), "no castle manifest was written"
    score, breakdown = castle.score(
        {"status": result.get("gate", {}).get("status"),
         "problems": result.get("gate", {}).get("problems"),
         "parts": (result.get("gate", {}).get("glb") or {}).get("meshes", 0)},
        result.get("godot") or {}, result.get("judge") or {})
    assert score == result.get("score"), f"reported {result['score']}, recomputed {score}"
    assert 0 <= score <= 100, score
    if result.get("status") == "judged":
        assert (attempt / "out").exists(), "gate produced no exports for the castle"
        assert result.get("views"), "no camera views captured for the judge"
    print(f"  castle stage: status={result.get('status')} score={score} "
          f"lessons={len(result['lessons'])}")


class DeadJudge(BaseHTTPRequestHandler):
    """Every request answers 404 with a non-JSON body, like an unprovisioned model."""

    def log_message(self, *_args):
        pass

    def do_POST(self):  # noqa: N802 — http.server's interface
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        body = b"404 page not found"
        self.send_response(404)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_unreachable_text_model_is_not_fatal(tmp: Path) -> None:
    """The tier lists models it does not provision; one must cost a rotation.

    Measured on the first CI run: the chat call answered a non-JSON 404 body,
    JudgeError escaped TextModel.complete, and the whole loop died instead of
    moving to the next model.
    """
    dead = HTTPServer(("127.0.0.1", 0), DeadJudge)
    port = dead.server_address[1]
    threading.Thread(target=dead.serve_forever, daemon=True).start()
    yml = _fake_providers_yml(tmp / "providers.yml", port)
    provider = providers_mod.load_providers(yml)["judge"][0]
    model = providers_mod.TextModel(provider, "nvidia/listed-but-not-provisioned")
    try:
        model.complete([{"role": "user", "content": "hi"}])
    except providers_mod.ProviderError as e:
        assert "unreachable" in str(e), str(e)
    except Exception as e:  # noqa: BLE001 — any other type is the original bug
        raise AssertionError(f"wrong exception escaped: {type(e).__name__}: {e}")
    else:
        raise AssertionError("a 404 body should have been an error")
    dead.shutdown()

    script, why = rewrite_mod.propose("assembly()\n" * 8, {"rig": "rig_from_parts"},
                                      [], model)
    assert script is None, "an unreachable model must produce no script"
    assert "unreachable" in why, why
    print("  404 text model: ProviderError, propose declines, loop continues")


# A slice of the shape this tier's list actually takes: the owner's models, a
# vision judge, and the two decoys that already cost a round each.
LISTED = [
    "stepfun-ai/step-5-preview",
    "stepfun-ai/step-3-reasoning",
    "minimaxai/minimax-text-01",
    "zai-org/glm-4.6",
    "moonshotai/kimi-k3.1-pro",
    "nvidia/nvidia-nemotron-nano-9b-v2",
    "nvidia/ising-calibration-1.5-31b",
    "nvidia/nv-embed-v1",
    "qwen/qwen2.5-vl-7b-instruct",
    "meta/llama-3.3-70b-instruct",
]


class ModelList(BaseHTTPRequestHandler):
    """`/v1/models` returns a fixed list; chat is never needed by these tests."""

    def log_message(self, *_args):
        pass

    def do_GET(self):  # noqa: N802 — http.server's interface
        payload = json.dumps({"data": [{"id": m} for m in LISTED]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_model_selection_prefers_the_owners_models(tmp: Path) -> None:
    """Patterns beat alphabetical order, and decoys are dropped by name."""
    srv = HTTPServer(("127.0.0.1", 0), ModelList)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    hub = providers_mod.Provider(
        id="hub", kind="openai", base_url=f"http://127.0.0.1:{port}/v1",
        model="whatever", api_key_env="FAKE_TEST_KEY", extra_body={})
    os.environ["FAKE_TEST_KEY"] = "fake-key"
    cfg = {"prefer": ["stepfun-ai/step-5-preview"],
          "patterns": prov_patterns(), "exclude": prov_excludes(), "discover": True}
    picked = providers_mod._candidates(hub, cfg)
    srv.shutdown()
    # An exact `prefer` id wins outright; within one pattern group the tier's own
    # (alphabetical) listing decides, so step-3 sorts ahead of step-5 on the
    # pattern alone — which is why prefer exists.
    assert picked[0] == "stepfun-ai/step-5-preview", picked[:3]
    assert picked[1] == "stepfun-ai/step-3-reasoning", picked[:3]
    assert "minimaxai/minimax-text-01" in picked[:4], picked[:6]
    assert "zai-org/glm-4.6" in picked[:5], picked[:6]
    assert not any("ising" in m or "nv-embed" in m for m in picked), picked
    assert not any("-vl" in m.lower() or "vision" in m.lower() for m in picked), \
        "vision models leaked into text candidates"
    print(f"  model selection: {picked[:4]} ... {len(picked)} candidates, decoys dropped")


def prov_patterns() -> list[str]:
    return ["step", "minimax", "glm", "kimi", "nemotron", "qwen", "llama", "mistral"]


def prov_excludes() -> list[str]:
    return ["calibration", "ising", "embed", "rerank", "nvclip", "guard", "safety"]


OVERLOAD_BODY = json.dumps({
    "message": "router policy class \"default\" queue max_wait_ms limit reached "
               "(current=15000, limit=15000)",
    "type": "Overloaded", "code": 503,
}).encode()

OK_BODY = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()


def _serve(handler_cls) -> tuple[HTTPServer, int]:
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def test_capacity_is_retried_not_rotated() -> None:
    """A 503 queue limit is the tier being full, so it costs seconds, not a round."""
    requests = {"n": 0}

    class BusyThenOk(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802 — http.server's interface
            requests["n"] += 1
            busy = requests["n"] == 1
            self.send_response(503 if busy else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(OVERLOAD_BODY if busy else OK_BODY)))
            self.end_headers()
            self.wfile.write(OVERLOAD_BODY if busy else OK_BODY)

    srv, port = _serve(BusyThenOk)
    model = providers_mod.TextModel(
        providers_mod.Provider(id="busy", kind="openai",
                               base_url=f"http://127.0.0.1:{port}/v1",
                               model="some/model", extra_body={}),
        "some/model")
    out = model.complete([{"role": "user", "content": "hi"}], timeout=30)
    srv.shutdown()
    assert requests["n"] == 2, f"expected one retry, got {requests['n']} requests"
    assert out == "ok", out
    print("  capacity: one 503 retried in-process and the answer came back")

    class AlwaysBusy(BusyThenOk):
        def do_POST(self):  # noqa: N802 — http.server's interface
            requests["n"] += 1
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(OVERLOAD_BODY)))
            self.end_headers()
            self.wfile.write(OVERLOAD_BODY)

    srv2, port2 = _serve(AlwaysBusy)
    model2 = providers_mod.TextModel(
        providers_mod.Provider(id="always", kind="openai",
                               base_url=f"http://127.0.0.1:{port2}/v1",
                               model="some/model", extra_body={}),
        "some/model")
    before = requests["n"]
    try:
        model2.complete([{"role": "user", "content": "hi"}], timeout=30)
    except providers_mod.ProviderError as e:
        assert "503" in str(e), str(e)
    else:
        raise AssertionError("a permanently full tier must raise")
    finally:
        srv2.shutdown()
    assert requests["n"] - before == 3, \
        f"expected 1 initial + 2 retries, got {requests['n'] - before} requests"
    print("  capacity: three tries then a clean error, never a crash")


def test_rewrite_variants_are_written(tmp: Path) -> None:
    """A rewrite must be the script the model wrote, not a grid variant.

    Measured on a live run: build_variants expanded the declared axes even when
    called for a rewrite, so a one-variant request wrote the first grid variant
    instead, and the rewrite path spent its first week producing duplicates.
    """
    recipe = RECIPES[0]
    marker = "// rewritten by a model\n"
    script = (recipe / "biped_pack.bd").read_text(encoding="utf-8")
    written = sweep.build_variants(
        recipe, tmp / "variants", max_variants=1, include_axes=False,
        rewrites=[("llm_test_0", marker + script, ["rewrite by a test model"])])
    assert len(written) == 1, f"expected one variant, got {[v.name for v in written]}"
    variant = written[0]
    assert variant.name == "llm_test_0", variant.name
    assert variant.origin == "llm", variant.origin
    body = (variant.recipe_dir / "biped_pack.bd").read_text(encoding="utf-8")
    assert body.startswith(marker), "the model's script was not the one written"
    assert body != script, "the shipped script was copied over the rewrite"
    print("  rewrite variant written verbatim, grid expansion skipped")


def _minimal_glb(path: Path, metallic: float = 0.35) -> None:
    """A glb with one material and a one-byte BIN chunk."""
    import struct as _s

    doc = {
        "asset": {"version": "2.0"},
        "meshes": [{"primitives": [{"attributes": {}, "mode": 4}]}],
        "materials": [{
            "name": "default_alloy",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.6, 0.5, 1.0],
                "metallicFactor": metallic,
                "roughnessFactor": 0.45,
            },
        }],
        "buffers": [{"byteLength": 4}],
    }
    body = json.dumps(doc, separators=(",", ":")).encode()
    body += b" " * ((4 - len(body) % 4) % 4)
    binchunk = b"\x00\x00\x00\x00"
    out = bytearray()
    out += b"glTF"
    out += _s.pack("<II", 2, 12 + 8 + len(body) + 8 + len(binchunk))
    out += _s.pack("<I", len(body)) + b"JSON" + body
    out += _s.pack("<I", len(binchunk)) + b"BIN\x00" + binchunk
    path.write_bytes(bytes(out))


def test_material_treatment_round_trips(tmp: Path) -> None:
    """The engine writes color= only, so our look has to be applied after it."""
    import glb_materials as gm

    glb = tmp / "pack.glb"
    _minimal_glb(glb)
    before_bytes = glb.read_bytes()
    json_len_old = struct.unpack("<I", before_bytes[12:16])[0]
    before = gm.read_glb(glb)[0]["materials"][0]["pbrMetallicRoughness"]
    summary = gm.treat(glb, "modern_flat")
    after = gm.read_glb(glb)[0]["materials"][0]["pbrMetallicRoughness"]
    assert before["metallicFactor"] == 0.35, before
    assert after["metallicFactor"] == 0.0, after
    assert after["roughnessFactor"] == 0.92, after
    assert after["baseColorFactor"][:3] != before["baseColorFactor"][:3], "palette untouched"
    assert summary["materials"] == 1 and summary["recoloured"] == 1, summary
    doc = gm.read_glb(glb)[0]
    assert len(doc["meshes"]) == 1 and len(doc["buffers"]) == 1, "structure changed"
    # The BIN chunk must survive whole — header included. An earlier version of
    # write_glb spliced only its data, which read fine as JSON and produced
    # "chunk of 3193375293 bytes overruns file" the moment anything imported it.
    after = glb.read_bytes()
    original_bin = before_bytes[20 + json_len_old:]      # BIN chunk, whole
    json_len_new = struct.unpack("<I", after[12:16])[0]
    assert after.count(b"BIN\x00") == 1, "BIN chunk header lost"
    assert after[20 + json_len_new:] == original_bin, "BIN chunk changed"
    assert struct.unpack("<I", after[8:12])[0] == len(after), "container length wrong"
    print("  material treatment: metallic 0.35 -> 0.0, roughness 0.92, "
          "BIN chunk preserved whole")


def main() -> int:
    server = HTTPServer(("127.0.0.1", 0), FakeJudge)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"fake judge on 127.0.0.1:{port}")
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name, fn, args in [
            ("sweep expansion", test_sweep_expansion, (tmp,)),
            ("dead provider skipped", test_dead_provider_is_skipped, (tmp, port)),
            ("no provider is inconclusive", test_no_provider_means_inconclusive, (tmp,)),
            ("loop end to end", test_loop_end_to_end, (tmp, port)),
            ("castle benchmark stage", test_castle_stage, (tmp, port)),
            ("unreachable text model is not fatal",
             test_unreachable_text_model_is_not_fatal, (tmp,)),
            ("model selection prefers the owner's models",
             test_model_selection_prefers_the_owners_models, (tmp,)),
            ("capacity is retried, not rotated",
             test_capacity_is_retried_not_rotated, ()),
            ("rewrite variants are written",
             test_rewrite_variants_are_written, (tmp,)),
            ("material treatment round-trips",
             test_material_treatment_round_trips, (tmp,)),
        ]:
            try:
                fn(*args)
            except AssertionError as e:
                print(f"FAIL {name}: {e}")
                failures += 1
            except Exception as e:  # noqa: BLE001
                print(f"ERROR {name}: {type(e).__name__}: {e}")
                failures += 1
    server.shutdown()
    print(f"\n{'FAILURE' if failures else 'PASS'}: {failures} failing check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())