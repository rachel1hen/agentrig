# AgentRig verification image.
#
# Every runner that verifies a pack pays the same setup: python deps, node,
# Chromium, Godot, Blender, and a llama.cpp build for the local judge rung.
# That was most of the wall-clock before any real work started. This image
# carries all of it, published to ghcr.io/rachel1hen/agentrig-ci by the
# docker-publish job on any change to this file.
#
# What is deliberately NOT in here: the engine binary, which is built from the
# commit under test; the VLM weights, which are cached rather than baked so the
# image stays pullable; and the Rust toolchain, because the native builds also
# target Windows and musl and stay on stock runners.
#
# Layer order matters for cache reuse: system packages, then toolchains, then
# the browsers and DCC apps that change most often.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8

# --- system ---------------------------------------------------------------
# The distro's python3 is 3.12 on noble; there is no python3.11 package in its
# repos, and the verifier's deps are the only thing that matters here.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git cmake build-essential pkg-config unzip \
        python3 python3-pip python3-venv \
        libxi6 libxkbcommon0 libxrender1 libxrandr2 libxinerama1 libxcursor1 \
        libgl1 libglib2.0-0 libsm6 libxext6 libfontconfig1 libdbus-1-3 \
        ffmpeg xvfb \
    && rm -rf /var/lib/apt/lists/*

# --- python verifier deps (numpy-only by design: trimesh/scipy are broken
#     locally against numpy 1.x, and CI's 3.11 carries them fine) ----------
RUN python3 -m pip install --break-system-packages --no-cache-dir \
        numpy==2.2.6 pyyaml==6.0.2

# --- node ------------------------------------------------------------------
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# --- Godot 4.4 (the import lane's version; pinned in the workflow too) ----
RUN curl -sSL -o /tmp/godot.zip \
      "https://github.com/godotengine/godot/releases/download/4.4-stable/Godot_v4.4-stable_linux.x86_64.zip" \
    && unzip -q /tmp/godot.zip -d /opt/godot && rm /tmp/godot.zip \
    && mv /opt/godot/Godot_v4.4-stable_linux.x86_64 /opt/godot/godot \
    && /opt/godot/godot --headless --version
ENV AGENTRIG_GODOT=/opt/godot/godot
ENV PATH=/opt/godot:$PATH

# --- Blender, the official tarball ---------------------------------------
# Not apt: Debian's Blender bundles a Python whose site-packages has no numpy,
# so its glTF addon raises ModuleNotFoundError and every import fails for a
# reason unrelated to the export. The official build bundles numpy.
RUN curl -sSL -o /tmp/blender.tar.xz \
      "https://download.blender.org/release/Blender4.5/blender-4.5.5-linux-x64.tar.xz" \
    && tar -xf /tmp/blender.tar.xz -C /opt && rm /tmp/blender.tar.xz \
    && mv /opt/blender-4.5.5-linux-x64 /opt/blender \
    && /opt/blender/blender -b --factory-startup \
        --python-expr "import numpy; print('blender numpy', numpy.__version__)"
ENV BONEDRY_BLENDER=/opt/blender/blender
ENV PATH=/opt/blender:$PATH

# --- chromium for playwright ---------------------------------------------
# The oracle and the pack-asset capture both drive headless Chromium. Playwright
# is installed per checkout (its browser revision is pinned by the lockfile),
# but the system libraries it links against are not. apt-get update is needed
# because the layer above purges the package lists.
RUN apt-get update \
    && npx --yes playwright@1.49.0 install-deps chromium \
    && rm -rf /var/lib/apt/lists/*

# --- llama.cpp toolchain (build is cached, not baked) --------------------
# The local judge rung builds llama.cpp from source. cmake and build-essential
# above cover it; verify/improve/setup_llamacpp.sh does the rest per run,
# cached by actions/cache so the compile is paid once, not once per run.
ENV AGENTRIG_HAS_LLAMACPP_TOOLCHAIN=1

WORKDIR /workspace
CMD ["bash"]