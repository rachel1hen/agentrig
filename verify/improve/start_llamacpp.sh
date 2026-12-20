#!/usr/bin/env bash
# Start (or attach to) a llama.cpp vision server on 127.0.0.1:8080.
#
# The judge chain's second rung. Idempotent: if something is already serving
# /health on the port, this attaches to it instead of starting a second server,
# so a self-hosted runner with a long-lived llama-server works unchanged.

set -euo pipefail

PREFIX="${1:-.llamacpp}"
PORT="${AGENTRIG_LLAMACPP_PORT:-8080}"
LOG="$PREFIX/server.log"

if curl -sSf --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  echo "llama-server already serving on 127.0.0.1:$PORT — attaching"
  curl -sS --max-time 5 "http://127.0.0.1:$PORT/v1/models" | head -c 300; echo
  exit 0
fi

BIN="$(cat "$PREFIX/server.bin" 2>/dev/null || true)"
if [ -z "$BIN" ] || [ ! -x "$BIN" ]; then
  if [ -x "${AGENTRIG_LLAMA_SERVER:-/opt/llamacpp/llama-server}" ]; then
    BIN="${AGENTRIG_LLAMA_SERVER:-/opt/llamacpp/llama-server}"
  else
    BIN="$PREFIX/build/bin/llama-server"
  fi
fi
MODEL="$(cat "$PREFIX/model.path" 2>/dev/null || ls "$PREFIX"/models/*.gguf | head -1)"
MMPROJ="$(cat "$PREFIX/mmproj.path" 2>/dev/null || true)"

THREADS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
ALIAS="${AGENTRIG_VLM_ALIAS:-qwen3-vl-local}"
# Context window sized for 16 GB CPU runners (24K text-only, 8K multimodal vision for 4B-8B VLMs; overridable via AGENTRIG_LLAMACPP_CTX).
if [ "${AGENTRIG_TEXT_ONLY:-0}" = "1" ]; then
  DEFAULT_CTX=24576
else
  DEFAULT_CTX=16384
fi
CTX_SIZE="${AGENTRIG_LLAMACPP_CTX:-$DEFAULT_CTX}"
# Explicit CPU-only execution (no GPU offloading, full CPU thread utilization, ample CPU timeout).
ARGS=(-m "$MODEL" --alias "$ALIAS" --host 127.0.0.1 --port "$PORT" -ngl 0 -c "$CTX_SIZE"
      --threads "$THREADS" --parallel 1 -b 512 -ub 256)
if [ "${AGENTRIG_TEXT_ONLY:-0}" != "1" ] && [ -n "$MMPROJ" ] && [ -f "$MMPROJ" ]; then
  ARGS+=(--mmproj "$MMPROJ")
fi
HELP_TXT="$("$BIN" --help 2>&1 || true)"
if printf '%s' "$HELP_TXT" | grep -q -- '--device'; then
  ARGS+=(--device none)
fi
if printf '%s' "$HELP_TXT" | grep -q -- '--no-mmproj-offload'; then
  ARGS+=(--no-mmproj-offload)
fi
if printf '%s' "$HELP_TXT" | grep -q -- '--threads-batch'; then
  ARGS+=(--threads-batch "$THREADS")
fi
if printf '%s' "$HELP_TXT" | grep -q -- '--timeout'; then
  ARGS+=(--timeout 600)
fi
if printf '%s' "$HELP_TXT" | grep -q -- '--cache-type-k'; then
  ARGS+=(--cache-type-k q8_0 --cache-type-v q8_0)
fi
if printf '%s' "$HELP_TXT" | grep -q -- '--cache-reuse'; then
  ARGS+=(--cache-reuse 256)
fi
if printf '%s' "$HELP_TXT" | grep -q -- '--flash-attn'; then
  ARGS+=(--flash-attn auto)
fi
if printf '%s' "$HELP_TXT" | grep -q -- '--reasoning-budget'; then
  ARGS+=(--reasoning-budget 0)
fi

echo "starting llama-server: ${ARGS[*]}"
"$BIN" "${ARGS[@]}" </dev/null > "$LOG" 2>&1 &
SERVER_PID=$!
printf '%s\n' "$SERVER_PID" > "$PREFIX/server.pid"
echo "pid $SERVER_PID"

# A cold CPU load of a 2B-4B VLM takes a while; poll rather than guess.
for i in $(seq 1 90); do
  if curl -sSf --max-time 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
    echo "llama-server ready after ~$((i * 5))s"
    curl -sS --max-time 5 "http://127.0.0.1:$PORT/v1/models" | head -c 300; echo
    exit 0
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "FAIL: llama-server exited; last 40 lines of $LOG:"
    tail -40 "$LOG"
    exit 1
  fi
  sleep 5
done

echo "FAIL: llama-server not ready within 450s; last 40 lines of $LOG:"
tail -40 "$LOG"
exit 1