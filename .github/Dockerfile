# AgentRig verification image.
#
# Every runner that verifies or improves a pack pays the same setup: Python
# deps, Node 22, verify/web npm modules, Playwright Chromium, Godot 4.4,
# Blender 4.5, and a portable AVX2+FMA CPU llama-server binary. Baking all of
# them here (published to ghcr.io/rachel1hen/agentrig-ci by docker-publish)
# eliminates minutes of repeated compilation and browser/package setup across
# every parallel job.
#
# What is deliberately NOT in here:
# - The BoneDry & agentrig-kit binaries (built from the commit under test).
# - The multi-GB GGUF VLM weights (cached via actions/cache so docker pull
#   stays fast across Blender/Godot/three.js/recipe-gate jobs).
# - The Rust toolchain (native builds target Linux/Windows/musl on stock runners).
#
# Layer order matters for BuildKit cache reuse: system packages -> Python/Node
# -> Godot/Blender -> llama-server -> verify/web + Playwright Chromium.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8

# --- system ---------------------------------------------------------------
# The distro's python3 is 3.12 on noble; the verifier's deps are all that
# matters here.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git cmake build-essential pkg-config unzip \
        python3 python3-pip python3-venv \
        libxi6 libxkbcommon0 libxrender1 libxrandr2 libxinerama1 libxcursor1 \
        libgl1 libglib2.0-0 libsm6 libxext6 libfontconfig1 libdbus-1-3 \
        ffmpeg xvfb \
    && rm -rf /var/lib/apt/lists/*

# --- python verifier deps -------------------------------------------------
RUN python3 -m pip install --break-system-packages --no-cache-dir \
        numpy==2.2.6 pyyaml==6.0.2 pillow trimesh

# --- node 22 --------------------------------------------------------------
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# --- Godot 4.4 (the import lane's version; pinned in the workflow too) ----
RUN curl -fsSL -o /tmp/godot.zip \
      "https://github.com/godotengine/godot/releases/download/4.4-stable/Godot_v4.4-stable_linux.x86_64.zip" \
    && unzip -q /tmp/godot.zip -d /opt/godot && rm /tmp/godot.zip \
    && mv /opt/godot/Godot_v4.4-stable_linux.x86_64 /opt/godot/godot \
    && /opt/godot/godot --headless --version
ENV AGENTRIG_GODOT=/opt/godot/godot
ENV PATH=/opt/godot:$PATH

# --- Blender 4.5, the official tarball ------------------------------------
# Not apt: Debian's Blender bundles a Python whose site-packages has no numpy,
# so its glTF addon raises ModuleNotFoundError. The official build bundles numpy.
RUN curl -fsSL -o /tmp/blender.tar.xz \
      "https://download.blender.org/release/Blender4.5/blender-4.5.5-linux-x64.tar.xz" \
    && tar -xf /tmp/blender.tar.xz -C /opt && rm /tmp/blender.tar.xz \
    && mv /opt/blender-4.5.5-linux-x64 /opt/blender \
    && /opt/blender/blender -b --factory-startup \
        --python-expr "import numpy; print('blender numpy', numpy.__version__)"
ENV BONEDRY_BLENDER=/opt/blender/blender
ENV PATH=/opt/blender:$PATH

# --- portable CPU llama-server binary (GGUF weights stay in actions/cache) -
# Built statically with portable AVX2+FMA+F16C (-DGGML_NATIVE=OFF so a build on
# an AVX-512 runner never SIGILLs on a non-AVX-512 runner) and stripped cleanly
# so the image only grows by ~15 MB while saving 2-4 minutes of C++ builds.
RUN set -eu \
    && TAG="$(curl -sSf --max-time 30 https://api.github.com/repos/ggml-org/llama.cpp/releases/latest \
         | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')" \
    && echo "Building llama-server $TAG" \
    && (git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp /tmp/llama.cpp \
        || git clone --depth 1 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp) \
    && cmake -S /tmp/llama.cpp -B /tmp/llama-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_SERVER=ON \
    && cmake --build /tmp/llama-build --target llama-server -j "$(nproc)" \
    && mkdir -p /opt/llamacpp \
    && cp /tmp/llama-build/bin/llama-server /opt/llamacpp/llama-server \
    && (strip /opt/llamacpp/llama-server || true) \
    && /opt/llamacpp/llama-server --version \
    && rm -rf /tmp/llama.cpp /tmp/llama-build
ENV AGENTRIG_HAS_LLAMACPP_TOOLCHAIN=1
ENV AGENTRIG_LLAMA_SERVER=/opt/llamacpp/llama-server
ENV PATH=/opt/llamacpp:$PATH

# --- verify/web npm modules + Playwright Chromium browser -----------------
# Uses the repo's exact verify/web/package-lock.json so every containerized job
# links /opt/verify-web/node_modules and reuses /opt/pw-browsers in ~0.1s with
# zero npm ci or Chromium downloads.
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/pw-browsers
ENV AGENTRIG_WEB_MODULES=/opt/verify-web/node_modules
COPY verify/web/package.json verify/web/package-lock.json /opt/verify-web/
RUN apt-get update \
    && cd /opt/verify-web \
    && npm ci --no-audit --no-fund \
    && npx playwright install-deps chromium \
    && npx playwright install chromium \
    && rm -rf /var/lib/apt/lists/* /root/.npm

WORKDIR /workspace
CMD ["bash"]
