#!/usr/bin/env bash
# Reclaim ~30-35 GB of unused preinstalled SDKs on GitHub-hosted ubuntu-latest
# runners so local GGUF weights (Qwen3-VL 4B/8B+) and caches never hit ENOSPC.
set -euo pipefail

echo "== disk before debloat =="
df -h /

TARGETS=(
  /usr/share/dotnet
  /usr/local/lib/android
  /opt/ghc
  /opt/hostedtoolcache/CodeQL
  /usr/local/share/boost
  /usr/share/swift
  /usr/local/julia*
)

for dir in "${TARGETS[@]}"; do
  if [ -e "$dir" ]; then
    sudo rm -rf "$dir" 2>/dev/null || rm -rf "$dir" 2>/dev/null || true
  fi
done

sudo apt-get clean 2>/dev/null || true

echo "== disk after debloat =="
df -h /
