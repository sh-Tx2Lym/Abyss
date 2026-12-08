// src/core/glm_kv_window.hpp - A39 KV window (STRATA_KV_WINDOW=W cells, default off) on the DSA layers' MLA latents
// (GLM-5.3's trunk and NextN block): kv_window_cache.hpp's part with the latent as the K rows (a record a cell: FP16
// kv_lora, or lat8_rec_bytes with --kv int8) and no V.  The DSA kernels take the latent's base and cell ids: a write
// gets wk(p0), a read the cache's cur_k (the ring, or the prompt's staging) with the selection remapped.
// See kv_window_cache.hpp; the setup is Glm5Model::glm_kvw_setup (glm_fast_path.cu).
#pragma once

#include "glm_fast_state.hpp"
#include "kv_window_cache.hpp"
#include "strata/core/glm_model.hpp"

#include <cstdint>

namespace strata::core::kvw {

/// A DSA layer whose latent is windowed.
inline bool dsa_on(const Glm5Model::FastState* F, const Glm5Model::FastState::Layer& Ly) {
    return F->kvw.W > 0 && Ly.kvw.on();
}

/// The latent's base the DSA kernels read (cell ids: remapped ones when windowed); `whole`: the unwindowed cache.
inline uint16_t* lat_read(const Glm5Model::FastState* F, const Glm5Model::FastState::Layer& Ly, float* whole) {
    return dsa_on(F, Ly) ? (uint16_t*) Ly.kvw.cur_k : (uint16_t*) whole;
}

/// ... the base a write of cells from p0 gets (a token / verify window: the ring so that cell p0 + t lands at row
/// p0 % W + t; a prompt layer writes through lat_read, its flat cache).
inline uint16_t* lat_write(const Glm5Model::FastState* F, const Glm5Model::FastState::Layer& Ly, float* whole,
                           int64_t p0) {
    return dsa_on(F, Ly) ? (uint16_t*) wk(F->kvw, Ly.kvw, p0) : (uint16_t*) whole;
}

}  // namespace strata::core::kvw
