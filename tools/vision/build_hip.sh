#!/usr/bin/env bash
# tools/vision/build_hip.sh - strata-vision on an AMD GPU (ggml-hip) for the models setup leaves text-only on HIP
# (A39 fork, 2026-12-09).  Two builds, because no single llama.cpp reads both projectors:
#
#   build-vision-hip-glm  llama.cpp at setup.py's LLAMA_CPP_COMMIT + glm5next_patch.py + hy4v_patch.py (GLM-5.3-Flash;
#                         the patches do not apply to newer clip.cpp)
#   build-vision-hip-v41  llama.cpp b11870 (DeepSeek V4.1's "deepseek41v" projector; the pinned commit knows only
#                         V4's "deepseek4v")
#
# Run inside the ROCm container from the source root (idempotent: fetches what is missing, rebuilds only when the
# sources or the GPU target changed):
#   docker compose --profile abyss run --rm --no-deps -T --entrypoint bash abyss -lc tools/vision/build_hip.sh
#   (GPU_TARGETS=gfx1201 by default; FORCE=1 rebuilds anyway)
# Config: "vision": {"exe": "/opt/abyss/build-vision-hip-<glm|v41>/bin/strata-vision", ..., "gpu": true} and, on a
# 16 GB card, env STRATA_GLM_VISION_MARGIN=0 so the engine lends the encoder its pool tail on demand.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
TP=$ROOT/third_party
GPU_TARGETS=${GPU_TARGETS:-gfx1201}
V41_TAG=b11870
PIN=$(sed -n 's/^LLAMA_CPP_COMMIT = "\([0-9a-f]*\)"/\1/p' setup.py)
[ -n "$PIN" ] || { echo "LLAMA_CPP_COMMIT not found in setup.py" >&2; exit 1; }
export HIPCXX=${HIPCXX:-/opt/rocm/llvm/bin/clang} ROCM_PATH=${ROCM_PATH:-/opt/rocm}

fetch() {   # fetch <dir> <zip url>: unpack a GitHub archive into <dir> unless it is there
    local dir=$1 url=$2
    [ -f "$dir/ggml/CMakeLists.txt" ] && return 0
    echo "== fetching $url"
    local tmp; tmp=$(mktemp -d "$TP/_fetch.XXXX")
    curl -L --fail -sS -o "$tmp/src.zip" "$url"
    unzip -q "$tmp/src.zip" -d "$tmp/x"
    rm -rf "$dir"; mv "$tmp/x"/* "$dir"; rm -rf "$tmp"
}

build() {   # build <name> <llama dir> <projector that must be in the binary>
    local name=$1 llama=$2 proj=$3 b=$ROOT/build-vision-hip-$1
    local stamp
    stamp=$( { echo "$GPU_TARGETS $llama"; cat tools/vision/CMakeLists.txt tools/vision/strata_vision.cpp \
               tools/vision/glm5next_patch.py tools/vision/hy4v_patch.py tools/vision/glm5next/* \
               "$llama/tools/mtmd/clip.cpp"; } | sha256sum | cut -c1-16)
    if [ -z "${FORCE:-}" ] && [ -x "$b/bin/strata-vision" ] && [ "$(cat "$b/.stamp" 2>/dev/null)" = "$stamp" ]; then
        echo "== $name: up to date ($b/bin/strata-vision)"; return 0
    fi
    echo "== $name: building ($llama, $GPU_TARGETS)"
    mkdir -p "$b"
    cmake -S tools/vision -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$llama" \
          -DGGML_HIP=ON -DGPU_TARGETS="$GPU_TARGETS" -DAMDGPU_TARGETS="$GPU_TARGETS" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
          > "$b/configure.log" 2>&1 || { tail -30 "$b/configure.log"; return 1; }
    cmake --build "$b" --target strata-vision -j "$(nproc)" > "$b/build.log" 2>&1 || { tail -30 "$b/build.log"; return 1; }
    grep -aq "$proj" "$b/bin/strata-vision" || { echo "$name: $proj is not in the binary" >&2; return 1; }
    echo "$stamp" > "$b/.stamp"
    echo "== $name: ok ($b/bin/strata-vision, $proj)"
}

mkdir -p "$TP"
fetch "$TP/llama.cpp" "https://github.com/ggml-org/llama.cpp/archive/$PIN.zip"
fetch "$TP/llama.cpp-$V41_TAG" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$V41_TAG.zip"
PY=$ROOT/.venv/bin/python; [ -x "$PY" ] || PY=python3
"$PY" tools/vision/glm5next_patch.py "$TP/llama.cpp"   # (both patches are idempotent)
"$PY" tools/vision/hy4v_patch.py "$TP/llama.cpp"
build glm "$TP/llama.cpp" glm5next
build v41 "$TP/llama.cpp-$V41_TAG" deepseek41v
