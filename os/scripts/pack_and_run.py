#!/usr/bin/env python3
"""Pack a GGUF workload into an AGENTOS1 raw VirtIO block image and boot AgentOS in QEMU/KVM."""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

VOLUME_MAGIC = b"AGENTOS1"
VOLUME_HEADER_SIZE = 4096
MODES = {"selftest": 0, "gguf_infer": 1, "simd_bench": 2}
QEMU_EXIT_PASS = 33  # (0x10 << 1) | 1 via isa-debug-exit


def _f32_to_f16(x: float) -> int:
    # Pack via struct 'e' (IEEE-754 binary16)
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _quantize_q8_0(vals: list[float]) -> bytes:
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i:i + 32]
        amax = max((abs(v) for v in blk), default=0.0)
        d = amax / 127.0 if amax > 0.0 else 1.0
        out += struct.pack("<H", _f32_to_f16(d))
        for v in blk:
            q = max(-127, min(127, int(round(v / d))))
            out += struct.pack("<b", q)
    return bytes(out)


def _quantize_q4_0(vals: list[float]) -> bytes:
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i:i + 32]
        amax = max((abs(v) for v in blk), default=0.0)
        d = amax / 7.0 if amax > 0.0 else 1.0
        out += struct.pack("<H", _f32_to_f16(d))
        for j in range(16):
            lo = max(-8, min(7, int(round(blk[j] / d)))) + 8
            hi = max(-8, min(7, int(round(blk[j + 16] / d)))) + 8
            out.append((lo & 0x0F) | ((hi & 0x0F) << 4))
    return bytes(out)


def build_selftest_gguf(dim: int = 64, hidden: int = 128, vocab: int = 64, n_layers: int = 2) -> bytes:
    """Build a compact, spec-valid GGUF v3 quantized transformer (Q4_0 + Q8_0 + F32)."""
    def push_str(b: bytearray, s: str) -> None:
        raw = s.encode("utf-8")
        b += struct.pack("<Q", len(raw)) + raw

    def push_kv_u32(b: bytearray, k: str, v: int) -> None:
        push_str(b, k)
        b += struct.pack("<II", 4, v)

    def push_kv_str(b: bytearray, k: str, v: str) -> None:
        push_str(b, k)
        b += struct.pack("<I", 8)
        push_str(b, v)

    def weights(n: int, seed: int) -> list[float]:
        return [(((i * 37 + seed * 17) % 97) - 48) * 0.012 for i in range(n)]

    def f32_bytes(vs: list[float]) -> bytes:
        return struct.pack(f"<{len(vs)}f", *vs)

    # GGML type IDs: 0=F32, 2=Q4_0, 8=Q8_0
    tdefs: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [dim, vocab], 8, _quantize_q8_0(weights(vocab * dim, 1))),
        ("output_norm.weight", [dim], 0, f32_bytes([1.0] * dim)),
        ("output.weight", [dim, vocab], 2, _quantize_q4_0(weights(vocab * dim, 2))),
    ]
    for l in range(n_layers):
        tdefs.extend([
            (f"blk.{l}.attn_norm.weight", [dim], 0, f32_bytes([1.0] * dim)),
            (f"blk.{l}.attn_q.weight", [dim, dim], 2, _quantize_q4_0(weights(dim * dim, 3 + l))),
            (f"blk.{l}.attn_k.weight", [dim, dim], 2, _quantize_q4_0(weights(dim * dim, 4 + l))),
            (f"blk.{l}.attn_v.weight", [dim, dim], 2, _quantize_q4_0(weights(dim * dim, 5 + l))),
            (f"blk.{l}.attn_output.weight", [dim, dim], 8, _quantize_q8_0(weights(dim * dim, 6 + l))),
            (f"blk.{l}.ffn_norm.weight", [dim], 0, f32_bytes([1.0] * dim)),
            (f"blk.{l}.ffn_gate.weight", [dim, hidden], 2, _quantize_q4_0(weights(hidden * dim, 7 + l))),
            (f"blk.{l}.ffn_up.weight", [dim, hidden], 2, _quantize_q4_0(weights(hidden * dim, 8 + l))),
            (f"blk.{l}.ffn_down.weight", [hidden, dim], 8, _quantize_q8_0(weights(dim * hidden, 9 + l))),
        ])

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tdefs), 7)
    push_kv_str(buf, "general.architecture", "llama")
    push_kv_u32(buf, "llama.embedding_length", dim)
    push_kv_u32(buf, "llama.feed_forward_length", hidden)
    push_kv_u32(buf, "llama.block_count", n_layers)
    push_kv_u32(buf, "llama.attention.head_count", 4)
    push_kv_u32(buf, "llama.attention.head_count_kv", 4)
    push_kv_u32(buf, "llama.context_length", 64)

    data = bytearray()
    for name, dims, ty, raw in tdefs:
        while len(data) % 32 != 0:
            data.append(0)
        off = len(data)
        data += raw
        push_str(buf, name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ty, off)

    while len(buf) % 32 != 0:
        buf.append(0)
    buf += data
    return bytes(buf)


def pack_volume(payload: bytes, out_path: Path, *, mode: str = "selftest", max_tokens: int = 12, prompt: str = "agentrig") -> None:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    pbytes = prompt.encode("utf-8")[:512]
    hdr = bytearray(VOLUME_HEADER_SIZE)
    hdr[0:8] = VOLUME_MAGIC
    struct.pack_into(
        "<IIQIIII",
        hdr,
        8,
        1,
        MODES[mode],
        len(payload),
        crc,
        max_tokens,
        len(pbytes),
        0,
    )
    hdr[40:40 + len(pbytes)] = pbytes

    # Pad total image size to 1 MiB minimum (or 512-byte boundary) so VirtIO-Blk capacity >= 1 MiB
    pad_len = ((len(payload) + 511) // 512) * 512 - len(payload)
    total = VOLUME_HEADER_SIZE + len(payload) + pad_len
    min_img = 1024 * 1024
    extra_pad = max(0, min_img - total)
    out_path.write_bytes(bytes(hdr) + payload + bytes(pad_len + extra_pad))


def kvm_usable() -> bool:
    p = Path("/dev/kvm")
    return p.exists() and os.access(p, os.R_OK | os.W_OK)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Boot AgentOS bare-metal Rust kernel under QEMU/KVM")
    ap.add_argument("--kernel", required=True, help="Path to compiled agentos-kernel ELF64 binary")
    ap.add_argument("--gguf", default="", help="Optional path to a .gguf model file (auto-generates selftest GGUF if omitted)")
    ap.add_argument("--mode", choices=sorted(MODES.keys()), default="selftest")
    ap.add_argument("--ram", default="512M", help="Guest VM RAM allocation (e.g. 512M, 2G, 4G)")
    ap.add_argument("--cpus", type=int, default=2, help="Guest vCPU count")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument("--prompt", default="agentrig")
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--report", default="", help="Optional path to write parsed JSON telemetry report")
    args = ap.parse_args(argv)

    kernel = Path(args.kernel).resolve()
    if not kernel.is_file():
        print(f"ERROR: kernel ELF not found: {kernel}", file=sys.stderr)
        return 1

    if args.gguf:
        payload = Path(args.gguf).read_bytes()
    else:
        payload = build_selftest_gguf()

    use_kvm = kvm_usable()
    with tempfile.TemporaryDirectory() as td:
        disk_img = Path(td) / "agentos-volume.img"
        pack_volume(payload, disk_img, mode=args.mode, max_tokens=args.max_tokens, prompt=args.prompt)

        cmd = [
            "qemu-system-x86_64",
            "-machine", "pc,accel=kvm" if use_kvm else "pc,accel=tcg",
            "-cpu", "host" if use_kvm else "max",
            "-m", args.ram,
            "-smp", str(args.cpus),
            "-nographic",
            "-monitor", "none",
            "-no-reboot",
            "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
            "-drive", f"file={disk_img},if=none,format=raw,id=hd0",
            "-device", "virtio-blk-pci,drive=hd0,disable-modern=on",
            "-kernel", str(kernel),
        ]
        print(f"Booting AgentOS (accel={'kvm' if use_kvm else 'tcg'}, ram={args.ram}, cpus={args.cpus}, mode={args.mode}, payload={len(payload)} B)")
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)

    events: list[dict] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        print(f"  [COM1] {line}")
        jstart = line.find('{"event":')
        if jstart >= 0 and line.endswith("}"):
            try:
                events.append(json.loads(line[jstart:]))
            except json.JSONDecodeError:
                pass

    if proc.stderr.strip():
        print(f"  [QEMU stderr] {proc.stderr.strip()}", file=sys.stderr)

    by_event = {e.get("event"): e for e in events if isinstance(e, dict) and e.get("event")}
    ok = (
        proc.returncode == QEMU_EXIT_PASS
        and by_event.get("done", {}).get("status") == "pass"
        and "boot" in by_event
        and "cpu" in by_event
        and "memory" in by_event
        and by_event.get("virtio", {}).get("crc32_ok") is True
    )
    if args.mode in ("selftest", "gguf_infer"):
        ok = ok and (by_event.get("infer", {}).get("tokens_generated", 0) >= 1)
    elif args.mode == "simd_bench":
        ok = ok and (by_event.get("bench", {}).get("gflops", 0) > 0)

    report = {
        "ok": ok,
        "accel": "kvm" if use_kvm else "tcg",
        "ram": args.ram,
        "cpus": args.cpus,
        "mode": args.mode,
        "qemu_exit_code": proc.returncode,
        "events": events,
    }
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not ok:
        print(f"FAIL: AgentOS run failed (qemu_rc={proc.returncode}, events={list(by_event.keys())})", file=sys.stderr)
        return 1
    print(f"PASS: AgentOS booted, verified hardware SIMD ({by_event['cpu']['simd_tier']}), DMA-loaded GGUF via VirtIO-Blk, and completed cleanly!")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
