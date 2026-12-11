#!/usr/bin/env bash
# tools/vision/build_hip.sh - strata-vision on an AMD GPU (ggml-hip) for the models setup leaves text-only on HIP
# (A39 fork, 2026-12-09; one build since 2026-12-11, llama.cpp b12977 since the same evening for Inkling 2).
#
#   build-vision-hip  llama.cpp b12977, unpatched: DeepSeek V4.1 ("deepseek41v"), GLM-5.3-Flash ("glm5v", llama.cpp's
#                     own GLM-5.3 tower), Gemma 4 ("gemma4v"), Ornith-1.5 ("qwen3vl_merger") and Inkling 2 ("inkling2v",
#                     not in b11870 - with "gpu": false the CPU encoder of Inkling 2 Small, A-43).  setup's pinned commit stays
#                     the engine's ggml only.  A model file llama.cpp cannot open: vocab_gguf.py (its tokenizer, n_embd).
#
# GLM-5.3-Flash needs the mmproj with llama.cpp's header: setup's "glm5next" file (glm5next_mmproj.py, made for
# glm5next_patch.py on the pinned commit) goes through glm5next_to_glm5v.py once - same tensors, three keys renamed.
# llama.cpp places a GLM-5.3 picture on a ceil-aligned canvas with padding where the patch resized it (GLM-4V's way),
# so the same picture gives a few more tokens; the encoder itself matches (cosine per row, mean 0.9997, on 28-aligned
# pictures).  notes/bench/a39-vision-1build-2026-12-11 (all questions right on GLM and Gemma 4).
#
# Run inside the ROCm container from the source root (idempotent: fetches what is missing, rebuilds only when the
# sources or the GPU target changed):
#   docker compose --profile abyss run --rm --no-deps -T --entrypoint bash abyss -lc tools/vision/build_hip.sh
#   (GPU_TARGETS=gfx1201 by default; FORCE=1 rebuilds anyway)
# Config: "vision": {"exe": "/opt/abyss/build-vision-hip/bin/strata-vision", ..., "gpu": true} and, on a 16 GB card,
# env STRATA_GLM_VISION_MARGIN=0 so the engine lends the encoder its pool tail on demand.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
TP=$ROOT/third_party
GPU_TARGETS=${GPU_TARGETS:-gfx1201}
TAG=b12977
LLAMA=$TP/llama.cpp-$TAG
B=$ROOT/build-vision-hip
export HIPCXX=${HIPCXX:-/opt/rocm/llvm/bin/clang} ROCM_PATH=${ROCM_PATH:-/opt/rocm}

if [ ! -f "$LLAMA/ggml/CMakeLists.txt" ]; then
    echo "== fetching llama.cpp $TAG"
    mkdir -p "$TP"
    tmp=$(mktemp -d "$TP/_fetch.XXXX")
    curl -L --fail -sS -o "$tmp/src.zip" "https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.zip"
    unzip -q "$tmp/src.zip" -d "$tmp/x"
    rm -rf "$LLAMA"; mv "$tmp/x"/* "$LLAMA"; rm -rf "$tmp"
fi

stamp=$( { echo "$GPU_TARGETS $LLAMA"; cat tools/vision/CMakeLists.txt tools/vision/strata_vision.cpp \
           $(ls "$LLAMA"/tools/mtmd/clip.cpp "$LLAMA"/src/models/clip.cpp 2>/dev/null); } | sha256sum | cut -c1-16)
# (clip.cpp is in tools/mtmd/ up to b11870 and in src/models/ in b12977)
if [ -z "${FORCE:-}" ] && [ -x "$B/bin/strata-vision" ] && [ "$(cat "$B/.stamp" 2>/dev/null)" = "$stamp" ]; then
    echo "== up to date ($B/bin/strata-vision)"; exit 0
fi
echo "== building ($LLAMA, $GPU_TARGETS)"
mkdir -p "$B"
cmake -S tools/vision -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR="$LLAMA" \
      -DGGML_HIP=ON -DGPU_TARGETS="$GPU_TARGETS" -DAMDGPU_TARGETS="$GPU_TARGETS" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
      > "$B/configure.log" 2>&1 || { tail -30 "$B/configure.log"; exit 1; }
cmake --build "$B" --target strata-vision -j "$(nproc)" > "$B/build.log" 2>&1 || { tail -30 "$B/build.log"; exit 1; }
for p in deepseek41v glm5v gemma4v qwen3vl_merger inkling2v; do
    grep -aq "$p" "$B/bin/strata-vision" || { echo "$p is not in the binary" >&2; exit 1; }
done
echo "$stamp" > "$B/.stamp"
echo "== ok ($B/bin/strata-vision: deepseek41v glm5v gemma4v qwen3vl_merger inkling2v)"
