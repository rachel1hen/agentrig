#!/usr/bin/env bash
# Start the local llama-server on CPU and poll /v1/models until ready.
# Uses physical core count (capped at 8) and --ctx-size 4096 by default so
# Qwen3-VL-4B-Instruct (Q4_K_M) + mmproj fit cleanly inside 16 GB RAM without
# hyperthread contention or KV-cache spikes.
set -euo pipefail

PREFIX="${1:-.llamacpp}"
PORT="${2:-8080}"
ALIAS="${3:-qwen3-vl-local}"

# Kill any previous instance we own cleanly.
if [ -f "$PREFIX/server.pid" ]; then
  OLD="$(cat "$PREFIX/server.pid" || true)"
  if [ -n "$OLD" ] && kill -0 "$OLD" 2>/dev/null; then
    kill "$OLD" 2>/dev/null || true
    sleep 1
  fi
fi

# Wait up to 2s if port is already serving (e.g. reused across invocations).
if curl -sSf --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
  echo "llama-server already listening on 127.0.0.1:$PORT"
  exit 0
fi

BIN="$(cat "$PREFIX/server.bin")"
MODEL="$(cat "$PREFIX/model.path")"
MMPROJ=""
[ -f "$PREFIX/mmproj.path" ] && MMPROJ="$(cat "$PREFIX/mmproj.path" || true)"

# Recover absolute/relative path if PREFIX moved after actions/cache restore.
if [ ! -f "$MODEL" ] && [ -f "$PREFIX/models/$(basename "$MODEL")" ]; then
  MODEL="$PREFIX/models/$(basename "$MODEL")"
fi
if [ -n "$MMPROJ" ] && [ ! -f "$MMPROJ" ] && [ -f "$PREFIX/models/$(basename "$MMPROJ")" ]; then
  MMPROJ="$PREFIX/models/$(basename "$MMPROJ")"
fi

detect_physical_cores() {
  local phys=""
  if command -v lscpu >/dev/null 2>&1; then
    phys="$(lscpu -p=Core,Socket 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d '[:space:]' || true)"
  fi
  if [ -z "$phys" ] || ! [ "$phys" -gt 0 ] 2>/dev/null; then
    if [ -r /proc/cpuinfo ]; then
      phys="$(python3 -c '
txt = open("/proc/cpuinfo", errors="ignore").read()
pairs = set()
pid = cid = None
for ln in txt.splitlines():
    if not ln.strip():
        if cid is not None:
            pairs.add((pid or "0", cid))
        pid = cid = None
    elif ln.startswith("physical id"):
        pid = ln.split(":", 1)[1].strip()
    elif ln.startswith("core id"):
        cid = ln.split(":", 1)[1].strip()
if cid is not None:
    pairs.add((pid or "0", cid))
print(len(pairs) if pairs else 0)
' 2>/dev/null || echo 0)"
    fi
  fi
  local logical
  logical="$(nproc 2>/dev/null || echo 4)"
  if [ -z "$phys" ] || ! [ "$phys" -gt 0 ] 2>/dev/null; then
    if [ "$logical" -ge 4 ]; then
      phys=$((logical / 2))
    else
      phys="$logical"
    fi
  fi
  local cap="${AGENTRIG_LLAMACPP_MAX_THREADS:-8}"
  if [ "$phys" -gt "$cap" ] 2>/dev/null; then
    phys="$cap"
  fi
  [ "$phys" -lt 1 ] && phys=1
  printf '%s\n' "$phys"
}

THREADS="${JOBS:-$(detect_physical_cores)}"
LOG="$PREFIX/server.log"

DEFAULT_CTX=4096
CTX_SIZE="${AGENTRIG_LLAMACPP_CTX:-$DEFAULT_CTX}"

REQ_REPO=""
[ -f "$PREFIX/repo.requested" ] && REQ_REPO="$(cat "$PREFIX/repo.requested" 2>/dev/null || true)"
[ -z "$REQ_REPO" ] && REQ_REPO="${AGENTRIG_VLM_REPO:-}"
THINKING_DEFAULT=0
if printf '%s\n%s\n' "$REQ_REPO" "$MODEL" | grep -qi 'thinking'; then
  THINKING_DEFAULT=1
fi
THINKING_MODE="${AGENTRIG_LLAMACPP_THINKING:-$THINKING_DEFAULT}"

# Explicit CPU-only execution (no GPU offloading, physical-core threads, flat 4096 ctx).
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
  ARGS+=(--timeout 900)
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
  if [ "$THINKING_MODE" = "1" ]; then
    ARGS+=(--reasoning-budget -1)
  else
    ARGS+=(--reasoning-budget 0)
  fi
fi

echo "starting llama-server (threads=$THREADS ctx=$CTX_SIZE thinking=$THINKING_MODE): ${ARGS[*]}"
"$BIN" "${ARGS[@]}" </dev/null > "$LOG" 2>&1 &
SERVER_PID=$!
printf '%s\n' "$SERVER_PID" > "$PREFIX/server.pid"
echo "pid $SERVER_PID"

# Poll /v1/models until ready (cold CPU load takes ~20-120s).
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
