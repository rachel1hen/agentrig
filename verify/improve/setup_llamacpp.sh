#!/usr/bin/env bash
# Ensure a CPU llama-server binary and fetch the GGUF VLM for the local rung.
#
# In CI (ghcr.io/rachel1hen/agentrig-ci), llama-server is pre-baked at
# /opt/llamacpp/llama-server so this script skips compiling llama.cpp and only
# ensures the GGUF weights exist in $PREFIX/models (cached via actions/cache).
# Outside Docker (local dev laptops), it falls back to building llama-server
# from the latest ggml-org/llama.cpp release automatically.
set -euo pipefail

PREFIX="${1:-.llamacpp}"
VLM_REPO="${AGENTRIG_VLM_REPO:-Qwen/Qwen3-VL-4B-Instruct-GGUF}"
JOBS="${JOBS:-$(nproc)}"
PREBAKED="${AGENTRIG_LLAMA_SERVER:-/opt/llamacpp/llama-server}"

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

echo "== resolving VLM from huggingface.co/$VLM_REPO =="
if [ -f "$PREFIX/repo.id" ] && [ "$(cat "$PREFIX/repo.id")" != "$VLM_REPO" ]; then
  echo "VLM repo changed ($(cat "$PREFIX/repo.id") -> $VLM_REPO); clearing cached weights"
  rm -f "$PREFIX"/models/*.gguf
fi
printf '%s\n' "$VLM_REPO" > "$PREFIX/repo.id"

FILES="$(curl -sSf --max-time 60 "https://huggingface.co/api/models/$VLM_REPO" \
  | python3 -c 'import json,sys; [print(f.get("rfilename") or f.get("filename") or "") for f in json.load(sys.stdin).get("siblings", [])]')"
MODEL_FILE="$(echo "$FILES" | grep -Ei 'Q4_K_M' | grep -v mmproj | head -1 || true)"
MMPROJ_FILE="$(echo "$FILES" | grep -Ei 'mmproj.*Q8_0' | head -1 || echo "$FILES" | grep -Ei 'mmproj.*(F16|BF16)' | head -1 || echo "$FILES" | grep -Ei 'mmproj' | head -1 || true)"
if [ -z "$MODEL_FILE" ]; then
  echo "no Q4_K_M in $VLM_REPO; available:"; echo "$FILES"
  exit 1
fi
echo "model: $MODEL_FILE"
echo "mmproj: ${MMPROJ_FILE:-none}"

fetch() {
  local name="$1" dest="$PREFIX/models/$1"
  [ -s "$dest" ] && { echo "cached $name"; return 0; }
  echo "downloading $name"
  curl -sSL --max-time 1800 --retry 3 -o "$dest" \
    "https://huggingface.co/$VLM_REPO/resolve/main/$name"
}

fetch "$MODEL_FILE"
[ -n "$MMPROJ_FILE" ] && fetch "$MMPROJ_FILE"

printf '%s\n' "$SERVER_BIN" > "$PREFIX/server.bin"
printf '%s\n' "$PREFIX/models/$MODEL_FILE" > "$PREFIX/model.path"
[ -n "$MMPROJ_FILE" ] && printf '%s\n' "$PREFIX/models/$MMPROJ_FILE" > "$PREFIX/mmproj.path"
du -sh "$PREFIX" || true
echo "llama.cpp + VLM ready at $PREFIX"
