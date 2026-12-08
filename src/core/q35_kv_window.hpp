// src/core/q35_kv_window.hpp - A39 KV window (STRATA_KV_WINDOW=W cells, default off) on qwen4exp's QSA attention
// layers: kv_window_cache.hpp's part wired to a layer's flat K / V rows (Ly.kc / Ly.vc, which these keep on the cache's
// cur_k / cur_v - the ring, or the prompt's staging while a prompt layer runs on it).  See kv_window_cache.hpp.
#pragma once

#include "glm_fast_state.hpp"
#include "kv_window_cache.hpp"
#include "strata/core/glm_model.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::core::kvw {

using FastState = Glm5Model::FastState;
using Layer = Glm5Model::FastState::Layer;

inline bool on(const FastState* F, const Layer& Ly) { return F->kvw.W > 0 && Ly.kvw.on(); }

inline void bind(Layer& Ly) {
    Ly.kc = (uint16_t*) Ly.kvw.cur_k;
    Ly.vc = (uint16_t*) Ly.kvw.cur_v;
}

inline bool sync(FastState* F, Layer& Ly, int64_t ps, cudaStream_t s) {
    const bool ok = sync(F->kvw, Ly.kvw, ps, s);
    bind(Ly);
    return ok;
}

/// The cache pointers a write of cells from p0 gets (attn_prep / attn_prep_rows index them by cell).
inline uint16_t* wk(const FastState* F, const Layer& Ly, int64_t p0) { return (uint16_t*) wk(F->kvw, Ly.kvw, p0); }
inline uint16_t* wv(const FastState* F, const Layer& Ly, int64_t p0) { return (uint16_t*) wv(F->kvw, Ly.kvw, p0); }

inline void after_append(FastState* F, Layer& Ly, int64_t p0, int T, cudaStream_t s) {
    after_append(F->kvw, Ly.kvw, p0, T, s);
}

/// A QSA selection (ids[r * ld + j], j < steps[r * 4 + 3], rows <= the verify window) as VRAM rows.
inline const int32_t* remap(FastState* F, const Layer& Ly, const int32_t* ids, int ld, const int32_t* steps, int rows,
                            cudaStream_t s) {
    return remap(F->kvw, Ly.kvw, ids, ld, steps + 3, 4, rows, ld, 0, s);
}

inline bool prompt_begin(FastState* F, Layer& Ly, int64_t p0, int64_t T, cudaStream_t s) {
    const bool ok = prompt_begin(F->kvw, Ly.kvw, p0, T, s);
    bind(Ly);
    return ok;
}

inline bool prompt_end(FastState* F, Layer& Ly, int64_t p0, int64_t T, cudaStream_t s) {
    const bool ok = prompt_end(F->kvw, Ly.kvw, p0, T, s);
    bind(Ly);
    return ok;
}

inline bool after_load(FastState* F, Layer& Ly, int64_t n, cudaStream_t s) { return after_load(F->kvw, Ly.kvw, n, s); }

}  // namespace strata::core::kvw
