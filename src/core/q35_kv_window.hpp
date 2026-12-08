// src/core/q35_kv_window.hpp - A39 KV window (STRATA_Q35_KV_WINDOW=W cells, default off): the host side of
// strata/kernels/kv_window.hpp for a layer whose cache is the flat rows kc / vc ([cell][row of rk / rv bytes]).
//
// A windowed layer keeps every cell in RAM (Ly.kvw_hk / kvw_hv, pinned and device-mapped) and in VRAM a ring of the
// last W cells (Ly.kvw_ring_k / kvw_ring_v, which kc / vc are), the spill rows after it and the far rows (F->kvw_far0).
//   - a token / verify window: sync, the rows written through wk / wv (they land at ring row cell % W), after_append
//     (each row to RAM, a row past W to the ring's start), the selection through remap (older cells copied into the far
//     rows) - every attention kernel reads kc / vc with the remapped ids as before.  Below 2,052 cells (dense: every
//     cell) the ring is the identity (sync keeps it so).
//   - a prompt layer: prompt_begin - the ring itself when the context fits it as the identity, else the cells before
//     the prompt copied from RAM into the staging (one layer's whole context in VRAM) that kc / vc then name;
//     prompt_end - the prompt's rows to RAM and the ring's window to the ring.
//   - Ly.kvw_hi: the highest cell written for.  The ring holds cells (hi - W, hi]; after a rewind of no more than a
//     verify window (rejected drafts) the slots of cells past the new end belong to older cells, which `remap` reads
//     from RAM (id <= hi - W); a longer rewind (another conversation, a cached prefix, a slot) refills the ring (sync).
// Not with the elastic KV (glm_elastic.cu): a windowed layer's cache is fixed (the window is the point).
#pragma once

#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/kv_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core::kvw {

using FastState = Glm5Model::FastState;
using Layer = Glm5Model::FastState::Layer;

/// STRATA_Q35_KV_WINDOW: the window's cells (0: off).  Under 4,096 -> 4,096 (the dense rows below 2,052 cells read
/// the ring as the identity, and a verify window's rows must not wrap onto them).
inline int64_t env_cells() {
    const char* v = std::getenv("STRATA_Q35_KV_WINDOW");
    const long long n = v != nullptr ? std::atoll(v) : 0;
    return n <= 0 ? 0 : std::max<long long>(n, 4096);
}

inline bool on(const FastState* F, const Layer& Ly) { return F->kvw_W > 0 && Ly.kvw_hk != nullptr; }

inline bool cp(void* d, const void* s, size_t n, cudaStream_t st) {
    return n == 0 || cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st) == cudaSuccess;
}

/// Ring rows of cells [c0, c1) from `src_k` / `src_v` (flat, cell c at row c: RAM or the staging); the last W only.
inline bool fill_ring(const FastState* F, const Layer& Ly, const uint8_t* src_k, const uint8_t* src_v, int64_t c0,
                      int64_t c1, cudaStream_t s) {
    const int64_t W = F->kvw_W;
    const size_t rk = F->kvw_rowk, rv = F->kvw_rowv;
    bool ok = true;
    for (int64_t c = std::max(c0, c1 - W); c < c1;) {
        const int64_t r = c % W, n = std::min(c1 - c, W - r);
        ok = ok && cp((uint8_t*) Ly.kvw_ring_k + (size_t) r * rk, src_k + (size_t) c * rk, (size_t) n * rk, s);
        if (Ly.kvw_ring_v != nullptr)
            ok = ok && cp((uint8_t*) Ly.kvw_ring_v + (size_t) r * rv, src_v + (size_t) c * rv, (size_t) n * rv, s);
        c += n;
    }
    return ok;
}

/// Before writing from cell ps: a rewind longer than a verify window refills the ring for the W cells before ps.
inline bool sync(FastState* F, Layer& Ly, int64_t ps, cudaStream_t s) {
    if (Ly.kvw_staged) {   // (a prompt that stopped inside a layer)
        Ly.kc = Ly.kvw_ring_k;
        Ly.vc = Ly.kvw_ring_v;
        Ly.kvw_staged = false;
    }
    if (Ly.kvw_hi - ps + 1 <= F->kvw_far0 - F->kvw_W) return true;
    if (!fill_ring(F, Ly, Ly.kvw_hk, Ly.kvw_hv, 0, ps, s)) return false;
    Ly.kvw_hi = ps - 1;
    return true;
}

/// The cache pointers a write of cells from p0 gets (attn_prep / attn_prep_rows index them by cell) so that cell
/// p0 + t lands at VRAM row p0 % W + t.
inline uint16_t* wk(const FastState* F, const Layer& Ly, int64_t p0) {
    return (uint16_t*) ((uint8_t*) Ly.kvw_ring_k + (ptrdiff_t) (p0 % F->kvw_W - p0) * (ptrdiff_t) F->kvw_rowk);
}
inline uint16_t* wv(const FastState* F, const Layer& Ly, int64_t p0) {
    return Ly.kvw_ring_v == nullptr
               ? nullptr
               : (uint16_t*) ((uint8_t*) Ly.kvw_ring_v + (ptrdiff_t) (p0 % F->kvw_W - p0) * (ptrdiff_t) F->kvw_rowv);
}

/// After cells p0 .. p0 + T - 1 were written through wk / wv.
inline void after_append(FastState* F, Layer& Ly, int64_t p0, int T, cudaStream_t s) {
    strata::kernels::kvw::after_append(Ly.kvw_ring_k, Ly.kvw_ring_v, Ly.kvw_hk, Ly.kvw_hv, F->kvw_rowk, F->kvw_rowv, p0,
                                       T, F->kvw_W, s);
    Ly.kvw_hi = std::max<int64_t>(Ly.kvw_hi, p0 + T - 1);
}

/// A selection (ids[r * ld + j], j < steps[r * 4 + 3], rows <= the verify window) as VRAM rows: F->kvw_ids.
inline const int32_t* remap(FastState* F, const Layer& Ly, const int32_t* ids, int ld, const int32_t* steps, int rows,
                            cudaStream_t s) {
    strata::kernels::kvw::remap(ids, ld, steps, rows, ld, Ly.kvw_hi - F->kvw_W, F->kvw_W, F->kvw_far0, Ly.kvw_ring_k,
                                Ly.kvw_ring_v, Ly.kvw_hk, Ly.kvw_hv, F->kvw_rowk, F->kvw_rowv, F->kvw_ids, s);
    return F->kvw_ids;
}

/// A prompt layer's cells p0 .. p0 + T - 1: kc / vc made a flat cache that holds every cell before p0.
inline bool prompt_begin(FastState* F, Layer& Ly, int64_t p0, int64_t T, cudaStream_t s) {
    if (!sync(F, Ly, p0, s)) return false;
    if (p0 + T <= F->kvw_W && Ly.kvw_hi < F->kvw_W) return true;   // (the ring is the identity: itself)
    if (!cp(F->kvw_sk, Ly.kvw_hk, (size_t) p0 * F->kvw_rowk, s) ||
        (Ly.kvw_ring_v != nullptr && !cp(F->kvw_sv, Ly.kvw_hv, (size_t) p0 * F->kvw_rowv, s)))
        return false;
    Ly.kc = F->kvw_sk;
    Ly.vc = Ly.kvw_ring_v != nullptr ? F->kvw_sv : nullptr;
    Ly.kvw_staged = true;
    return true;
}

/// ... after its rows were written (flat, at their cells): to RAM, the ring's window to the ring, kc / vc the ring.
inline bool prompt_end(FastState* F, Layer& Ly, int64_t p0, int64_t T, cudaStream_t s) {
    const size_t rk = F->kvw_rowk, rv = F->kvw_rowv;
    const uint8_t* k = (const uint8_t*) Ly.kc;
    const uint8_t* v = (const uint8_t*) Ly.vc;
    bool ok = cp(Ly.kvw_hk + (size_t) p0 * rk, k + (size_t) p0 * rk, (size_t) T * rk, s) &&
              (v == nullptr || cp(Ly.kvw_hv + (size_t) p0 * rv, v + (size_t) p0 * rv, (size_t) T * rv, s));
    if (Ly.kvw_staged) {
        ok = ok && fill_ring(F, Ly, k, v, p0, p0 + T, s);
        Ly.kc = Ly.kvw_ring_k;
        Ly.vc = Ly.kvw_ring_v;
        Ly.kvw_staged = false;
    }
    Ly.kvw_hi = std::max<int64_t>(Ly.kvw_hi, p0 + T - 1);
    return ok;
}

/// A slot's n cells were loaded into RAM: the ring refilled from it.
inline bool after_load(FastState* F, Layer& Ly, int64_t n, cudaStream_t s) {
    Ly.kvw_hi = n - 1;
    return fill_ring(F, Ly, Ly.kvw_hk, Ly.kvw_hv, 0, n, s);
}

}  // namespace strata::core::kvw
