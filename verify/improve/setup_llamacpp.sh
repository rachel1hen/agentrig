#!/usr/bin/env bash
# Ensure a CPU llama-server binary and fetch the GGUF VLM for the local rung.
#
# In CI (ghcr.io/rachel1hen/agentrig-ci), llama-server is pre-baked at
# /opt/llamacpp/llama-server so this script skips compiling llama.cpp and only
# ensures the GGUF weights exist in $PREFIX/models (cached via one shared
# actions/cache key across auto-scaffold, improve-loop, and skill-cycle).
#
# Key guarantees:
#   1. Zero-network cache-hit fast-path: if valid GGUF weights for $VLM_REPO are
#      already cached in $PREFIX/models, exit 0 immediately without calling HF.
#   2. Optional HF_TOKEN / HUGGING_FACE_HUB_TOKEN authentication for higher HF limits.
#   3. Exponential backoff retries on HTTP 429 + automatic mirror fallback across
#      ungated Gemma repos (google / ggml-org / unsloth).
#   4. Atomic downloads with GGUF magic-byte + minimum-size validation and low-speed
#      abort so a throttled connection or 429 body never hangs 30m or corrupts cache.

set -euo pipefail

PREFIX="${1:-.llamacpp}"
VLM_REPO="${AGENTRIG_VLM_REPO:-Qwen/Qwen3-VL-8B-Thinking-GGUF}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
PREBAKED="${AGENTRIG_LLAMA_SERVER:-/opt/llamacpp/llama-server}"
HF_AUTH_TOKEN="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"

mkdir -p "$PREFIX/models"

if [ -x "$PREBAKED" ]; then
  SERVER_BIN="$PREBAKED"
  echo "== reusing pre-baked llama-server at $SERVER_BIN =="
  "$SERVER_BIN" --version || true
else
  mkdir -p "$PREFIX/build"
  SERVER_BIN="$PREFIX/build/bin/llama-server"
  if [ ! -x "$SERVER_BIN" ]; then
    echo "== resolving llama.cpp release =="
    TAG="$(curl -sSf --max-time 30 https://api.github.com/repos/ggml-org/llama.cpp/releases/latest \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')"
    echo "llama.cpp $TAG"
    rm -rf "$PREFIX/llama.cpp"
    if ! git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$PREFIX/llama.cpp"; then
      echo "tag $TAG not clonable; falling back to main"
      rm -rf "$PREFIX/llama.cpp"
      git clone --depth 1 https://github.com/ggml-org/llama.cpp "$PREFIX/llama.cpp"
    fi
    echo "== building llama-server (CPU, $JOBS jobs) =="
    cmake -S "$PREFIX/llama.cpp" -B "$PREFIX/build" \
      -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON
    cmake --build "$PREFIX/build" --target llama-server -j "$JOBS"
    rm -rf "$PREFIX/llama.cpp"
  fi
fi

ls -l "$SERVER_BIN"
printf '%s\n' "$SERVER_BIN" > "$PREFIX/server.bin"

# Helper: validate a GGUF file exists, meets minimum byte size, and starts with "GGUF" magic.
is_valid_gguf() {
  local f="$1" min_bytes="$2"
  [ -f "$f" ] || return 1
  local sz
  sz="$(stat -c%s "$f" 2>/dev/null || wc -c < "$f" 2>/dev/null || echo 0)"
  [ "$sz" -ge "$min_bytes" ] || return 1
  local magic
  magic="$(head -c 4 "$f" 2>/dev/null | tr -d '\0' || true)"
  [ "$magic" = "GGUF" ]
}

# 1. Zero-network cache-hit fast-path: skip Hugging Face completely when valid cached weights match $VLM_REPO.
MIN_MODEL_BYTES="${AGENTRIG_MIN_MODEL_BYTES:-52428800}"   # 50 MiB default (overridable in unit tests)
MIN_MMPROJ_BYTES="${AGENTRIG_MIN_MMPROJ_BYTES:-1048576}"  # 1 MiB default
CACHED_REQ=""
[ -f "$PREFIX/repo.requested" ] && CACHED_REQ="$(cat "$PREFIX/repo.requested" 2>/dev/null || true)"
CACHED_ID=""
[ -f "$PREFIX/repo.id" ] && CACHED_ID="$(cat "$PREFIX/repo.id" 2>/dev/null || true)"

if { [ "$CACHED_REQ" = "$VLM_REPO" ] || [ "$CACHED_ID" = "$VLM_REPO" ]; } && [ -f "$PREFIX/model.path" ]; then
  CACHED_MODEL="$(cat "$PREFIX/model.path" 2>/dev/null || true)"
  if [ -n "$CACHED_MODEL" ] && [ ! -f "$CACHED_MODEL" ] && [ -f "$PREFIX/models/$(basename "$CACHED_MODEL")" ]; then
    CACHED_MODEL="$PREFIX/models/$(basename "$CACHED_MODEL")"
  fi
  CACHED_MMPROJ=""
  [ -f "$PREFIX/mmproj.path" ] && CACHED_MMPROJ="$(cat "$PREFIX/mmproj.path" 2>/dev/null || true)"
  if [ -n "$CACHED_MMPROJ" ] && [ ! -f "$CACHED_MMPROJ" ] && [ -f "$PREFIX/models/$(basename "$CACHED_MMPROJ")" ]; then
    CACHED_MMPROJ="$PREFIX/models/$(basename "$CACHED_MMPROJ")"
  fi
  MMPROJ_OK=1
  if [ "${AGENTRIG_TEXT_ONLY:-0}" != "1" ] && [ -n "$CACHED_MMPROJ" ]; then
    if ! is_valid_gguf "$CACHED_MMPROJ" "$MIN_MMPROJ_BYTES"; then
      MMPROJ_OK=0
    fi
  fi
  if [ "$MMPROJ_OK" = "1" ] && is_valid_gguf "$CACHED_MODEL" "$MIN_MODEL_BYTES"; then
    printf '%s\n' "$VLM_REPO" > "$PREFIX/repo.requested"
    printf '%s\n' "$CACHED_MODEL" > "$PREFIX/model.path"
    if [ -n "$CACHED_MMPROJ" ]; then
      printf '%s\n' "$CACHED_MMPROJ" > "$PREFIX/mmproj.path"
    fi
    echo "== cache hit: reusing cached GGUF weights for $VLM_REPO (0 Hugging Face requests) =="
    echo "model: $CACHED_MODEL"
    echo "mmproj: ${CACHED_MMPROJ:-none}"
    du -sh "$PREFIX" || true
    echo "llama.cpp + VLM ready at $PREFIX"
    exit 0
  else
    echo "== cached GGUF metadata incomplete/corrupt for $VLM_REPO; refreshing from Hugging Face =="
  fi
fi

# Clear stale weights only when switching to a genuinely different requested repo.
if [ -n "$CACHED_REQ" ] && [ "$CACHED_REQ" != "$VLM_REPO" ] && [ "$CACHED_ID" != "$VLM_REPO" ]; then
  echo "VLM repo changed (${CACHED_REQ:-$CACHED_ID} -> $VLM_REPO); clearing cached weights"
  rm -f "$PREFIX"/models/*.gguf "$PREFIX"/models/*.part "$PREFIX/model.path" "$PREFIX/mmproj.path"
fi

# 2. Build ordered list of candidate repos (requested repo first, then ungated Gemma family mirrors).
CANDIDATE_REPOS=("$VLM_REPO")
add_mirror() {
  local m="$1"
  local existing
  for existing in "${CANDIDATE_REPOS[@]}"; do
    [ "$existing" = "$m" ] && return 0
  done
  CANDIDATE_REPOS+=("$m")
}

case "$(printf '%s' "$VLM_REPO" | tr '[:upper:]' '[:lower:]')" in
  *qwen3-vl-8b*thinking*|*qwen3vl-8b*thinking*)
    add_mirror "Qwen/Qwen3-VL-8B-Thinking-GGUF"
    add_mirror "unsloth/Qwen3-VL-8B-Thinking-GGUF"
    add_mirror "bartowski/Qwen_Qwen3-VL-8B-Thinking-GGUF"
    ;;
  *qwen3-vl-8b*|*qwen3vl-8b*)
    add_mirror "Qwen/Qwen3-VL-8B-Instruct-GGUF"
    add_mirror "unsloth/Qwen3-VL-8B-Instruct-GGUF"
    add_mirror "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF"
    ;;
  *qwen3-vl-4b*|*qwen3vl-4b*)
    add_mirror "Qwen/Qwen3-VL-4B-Instruct-GGUF"
    add_mirror "unsloth/Qwen3-VL-4B-Instruct-GGUF"
    add_mirror "bartowski/Qwen_Qwen3-VL-4B-Instruct-GGUF"
    ;;
  *qwen3-vl-2b*|*qwen3vl-2b*)
    add_mirror "Qwen/Qwen3-VL-2B-Instruct-GGUF"
    add_mirror "unsloth/Qwen3-VL-2B-Instruct-GGUF"
    ;;
  *gemma-4-e4b*)
    add_mirror "google/gemma-4-E4B-it-qat-q4_0-gguf"
    add_mirror "ggml-org/gemma-4-E4B-it-GGUF"
    add_mirror "unsloth/gemma-4-E4B-it-GGUF"
    ;;
  *gemma-4-e2b*)
    add_mirror "ggml-org/gemma-4-E2B-it-GGUF"
    add_mirror "google/gemma-4-E2B-it-qat-q4_0-gguf"
    add_mirror "unsloth/gemma-4-E2B-it-GGUF"
    ;;
  *gemma-3-4b*)
    add_mirror "ggml-org/gemma-3-4b-it-GGUF"
    add_mirror "unsloth/gemma-3-4b-it-GGUF"
    add_mirror "bartowski/google_gemma-3-4b-it-GGUF"
    ;;
esac

CURL_AUTH_ARGS=()
if [ -n "$HF_AUTH_TOKEN" ]; then
  CURL_AUTH_ARGS=(-H "Authorization: Bearer $HF_AUTH_TOKEN")
fi

# Fetch sibling file list from HF API with retry + backoff on 429/5xx.
resolve_repo_files() {
  local repo="$1" attempt=1 tmp_json http_code delays_str delay max_attempts
  tmp_json="$(mktemp)"
  delays_str="${AGENTRIG_HF_RETRY_DELAYS:-5 15 30}"
  read -r -a _delays <<< "$delays_str"
  max_attempts="${#_delays[@]}"
  for delay in "${_delays[@]}"; do
    http_code="$(curl -sS --max-time 45 ${CURL_AUTH_ARGS[@]+"${CURL_AUTH_ARGS[@]}"} -w '%{http_code}' -o "$tmp_json" \
      "https://huggingface.co/api/models/$repo" 2>/dev/null || echo "000")"
    if [ "$http_code" = "200" ]; then
      if python3 - "$tmp_json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
sibs = data.get("siblings") or []
if not isinstance(sibs, list) or not sibs:
    sys.exit(1)
for f in sibs:
    name = f.get("rfilename") or f.get("filename") or ""
    if name:
        print(name)
PY
      then
        rm -f "$tmp_json"
        return 0
      fi
    fi
    if [ "$attempt" -lt "$max_attempts" ]; then
      echo "  HF API attempt $attempt/$max_attempts for $repo returned HTTP $http_code (backing off ${delay}s)..." >&2
      [ "$delay" -gt 0 ] 2>/dev/null && sleep "$delay"
    else
      echo "  HF API attempt $attempt/$max_attempts for $repo returned HTTP $http_code (giving up on repo)" >&2
    fi
    attempt=$((attempt + 1))
  done
  rm -f "$tmp_json"
  return 1
}

fetch_gguf() {
  local repo="$1" name="$2" min_bytes="$3"
  local safe_name dest tmp_part
  safe_name="$(basename "$name")"
  dest="$PREFIX/models/$safe_name"
  if is_valid_gguf "$dest" "$min_bytes"; then
    echo "cached $safe_name"
    return 0
  fi
  rm -f "$dest"
  tmp_part="$dest.part"
  echo "downloading $repo/$name -> $safe_name"
  if curl -fSL --connect-timeout 30 --speed-limit 65536 --speed-time 60 --max-time 900 \
      --retry 3 --retry-delay 10 --retry-all-errors ${CURL_AUTH_ARGS[@]+"${CURL_AUTH_ARGS[@]}"} \
      -o "$tmp_part" "https://huggingface.co/$repo/resolve/main/$name"; then
    if is_valid_gguf "$tmp_part" "$min_bytes"; then
      mv "$tmp_part" "$dest"
      return 0
    fi
    echo "  downloaded $safe_name failed GGUF header/size validation" >&2
  else
    echo "  download failed for $repo/$name" >&2
  fi
  rm -f "$tmp_part"
  return 1
}

RESOLVED_REPO=""
MODEL_FILE=""
MMPROJ_FILE=""

for cand in "${CANDIDATE_REPOS[@]}"; do
  echo "== resolving VLM from huggingface.co/$cand =="
  if ! FILES="$(resolve_repo_files "$cand")"; then
    echo "  could not resolve $cand; trying next mirror (if any)..." >&2
    continue
  fi

  MAIN_GGUFS="$(echo "$FILES" | grep -Ei '\.gguf$' | grep -Eiv '(mmproj|^mtp-|^dflash-|/mtp-|/dflash-)' || true)"
  M_CAND="$(echo "$MAIN_GGUFS" | grep -Ei 'Q4_K_M' | head -1 || true)"
  [ -z "$M_CAND" ] && M_CAND="$(echo "$MAIN_GGUFS" | grep -Ei 'Q4_0' | head -1 || true)"
  [ -z "$M_CAND" ] && M_CAND="$(echo "$MAIN_GGUFS" | grep -Ei 'Q8_0' | head -1 || true)"
  [ -z "$M_CAND" ] && M_CAND="$(echo "$MAIN_GGUFS" | head -1 || true)"

  MM_CANDS="$(echo "$FILES" | grep -Ei 'mmproj.*\.gguf$' || true)"
  MM_CAND="$(echo "$MM_CANDS" | grep -Ei 'Q8_0' | head -1 || true)"
  [ -z "$MM_CAND" ] && MM_CAND="$(echo "$MM_CANDS" | grep -Ei '(F16|BF16)' | head -1 || true)"
  [ -z "$MM_CAND" ] && MM_CAND="$(echo "$MM_CANDS" | head -1 || true)"

  if [ -z "$M_CAND" ]; then
    echo "  no main GGUF found in $cand; trying next mirror..." >&2
    continue
  fi

  echo "model: $M_CAND"
  echo "mmproj: ${MM_CAND:-none}"

  if ! fetch_gguf "$cand" "$M_CAND" "$MIN_MODEL_BYTES"; then
    continue
  fi
  if [ "${AGENTRIG_TEXT_ONLY:-0}" != "1" ] && [ -n "$MM_CAND" ]; then
    if ! fetch_gguf "$cand" "$MM_CAND" "$MIN_MMPROJ_BYTES"; then
      continue
    fi
  fi

  RESOLVED_REPO="$cand"
  MODEL_FILE="$(basename "$M_CAND")"
  MMPROJ_FILE="$( [ -n "$MM_CAND" ] && basename "$MM_CAND" || true )"
  break
done

if [ -z "$RESOLVED_REPO" ] || [ -z "$MODEL_FILE" ]; then
  echo "FAIL: unable to fetch GGUF weights from any candidate repo (${CANDIDATE_REPOS[*]})" >&2
  exit 1
fi

printf '%s\n' "$VLM_REPO" > "$PREFIX/repo.requested"
printf '%s\n' "$RESOLVED_REPO" > "$PREFIX/repo.id"
printf '%s\n' "$PREFIX/models/$MODEL_FILE" > "$PREFIX/model.path"
if [ -n "$MMPROJ_FILE" ] && [ -f "$PREFIX/models/$MMPROJ_FILE" ]; then
  printf '%s\n' "$PREFIX/models/$MMPROJ_FILE" > "$PREFIX/mmproj.path"
else
  rm -f "$PREFIX/mmproj.path"
fi

du -sh "$PREFIX" || true
echo "llama.cpp + VLM ready at $PREFIX (repo=$RESOLVED_REPO)"
