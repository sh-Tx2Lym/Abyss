// src/core/kv_window_cache.hpp - A39 KV window (STRATA_KV_WINDOW=W cells, default off): the host side of
// strata/kernels/kv_window.hpp for one cache of flat rows ([cell][row of rk bytes] K, and V of rv bytes when the
// attention has one - an MLA latent has none).  A part: the attention kinds wire it in (q35_kv_window.hpp: qwen4exp's
// QSA layers; glm_kv_window.hpp: GLM-5.3's DSA latents), nothing here knows a model.
//
// A windowed cache keeps every cell in RAM (hk / hv, pinned and device-mapped) and in VRAM a ring of the last W cells
// (ring_k / ring_v), the spill rows after it and the far rows (Shared::far0); `cur_k` / `cur_v` are what the
// attention kernels read and write - the ring, or the prompt's staging while a prompt layer runs on it.
//   - a token / verify window: sync, the rows written through wk / wv (they land at ring row cell % W), after_append
//     (each row to RAM, a row past W to the ring's start), the selection through remap (older cells copied into the far
//     rows) - the attention kernels read cur_k / cur_v with the remapped ids as before.  Below W cells the ring is the
//     identity (sync keeps it so), so a dense read of every cell sees each at its own row.
//   - a prompt layer: prompt_begin - the ring itself when the context fits it as the identity, else the cells before
//     the prompt copied from RAM into the staging (one layer's whole context in VRAM) that cur_k / cur_v then name;
//     prompt_end - the prompt's rows to RAM and the ring's window to the ring.
//   - hi: the highest cell written for.  The ring holds cells (hi - W, hi]; after a rewind of no more than a verify
//     window (rejected drafts) the slots of cells past the new end belong to older cells, which `remap` reads from RAM
//     (id <= hi - W); a longer rewind (another conversation, a cached prefix, a slot) refills the ring (sync).
//   - ids: the cache's own remapped selection (kVerify rows of `cap`), so layers on different streams never share one.
// Not with the elastic KV (glm_elastic.cu): a windowed cache is fixed (the window is the point).
#pragma once

#include "strata/kernels/kv_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>

namespace strata::core::kvw {

/// STRATA_KV_WINDOW: the window's cells (0: off).  Under 4,096 -> 4,096 (dense reads below ~2,052 cells read the ring
/// as the identity, and a verify window's rows must not wrap onto them).
inline int64_t env_cells() {
    const char* v = std::getenv("STRATA_KV_WINDOW");
    const long long n = v != nullptr ? std::atoll(v) : 0;
    return n <= 0 ? 0 : std::max<long long>(n, 4096);
}

/// What every windowed cache of a model shares: W, the rows a cache's VRAM part has (the ring, `spill` rows a write
/// window can run past it, the far rows: `verify` rows of `cap`), the row sizes, the prompt's staging.
struct Shared {
    int64_t W = 0, far0 = 0;
    int verify = 0, cap = 0;
    size_t rk = 0, rv = 0;
    uint8_t *sk = nullptr, *sv = nullptr;
    size_t rows() const { return (size_t) far0 + (size_t) verify * (size_t) cap; }
};

struct Cache {
    uint8_t *ring_k = nullptr, *ring_v = nullptr;   // VRAM: rows() rows each
    uint8_t *hk = nullptr, *hv = nullptr;           // RAM: every cell (device-mapped pointers)
    uint8_t *cur_k = nullptr, *cur_v = nullptr;     // what the kernels read / write now (the ring or the staging)
    int32_t* ids = nullptr;                         // the remapped selection (verify x cap)
    int64_t hi = -1;
    bool staged = false;
    bool on() const { return hk != nullptr; }
};

/// W and the VRAM rows: `verify` the longest write / selection window (rows), `cap` a selection row's widest.
inline void shared_init(Shared& S, int64_t W, int verify, int cap, size_t rk, size_t rv) {
    S.W = W;
    S.verify = verify;
    S.cap = cap;
    S.far0 = W + verify;
    S.rk = rk;
    S.rv = rv;
}

/// A cache's RAM copy (pinned, device-mapped) for ctx cells and its ids; ring_k / ring_v already carved (VRAM).
inline bool alloc_ram(const Shared& S, Cache& C, int64_t ctx, std::string& err) {
    const auto mapped = [&](size_t b, uint8_t** dev) {
        void* h = nullptr;
        void* d = nullptr;
        if (b == 0) return true;
        if (cudaHostAlloc(&h, b, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess)
            return false;
        *dev = (uint8_t*) d;
        return true;
    };
    if (!mapped((size_t) ctx * S.rk, &C.hk) || !mapped((size_t) ctx * S.rv, &C.hv) ||
        cudaMalloc((void**) &C.ids, (size_t) S.verify * (size_t) S.cap * 4) != cudaSuccess) {
        cudaGetLastError();
        err = "the KV window's RAM copies (STRATA_KV_WINDOW) did not allocate";
        return false;
    }
    C.cur_k = C.ring_k;
    C.cur_v = C.ring_v;
    C.hi = -1;
    C.staged = false;
    return true;
}

inline bool cp(void* d, const void* s, size_t n, cudaStream_t st) {
    return n == 0 || cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, st) == cudaSuccess;
}

/// Ring rows of cells [c0, c1) from `src_k` / `src_v` (flat, cell c at row c: RAM or the staging); the last W only.
inline bool fill_ring(const Shared& S, const Cache& C, const uint8_t* src_k, const uint8_t* src_v, int64_t c0,
                      int64_t c1, cudaStream_t s) {
    const int64_t W = S.W;
    bool ok = true;
    for (int64_t c = std::max(c0, c1 - W); c < c1;) {
        const int64_t r = c % W, n = std::min(c1 - c, W - r);
        ok = ok && cp(C.ring_k + (size_t) r * S.rk, src_k + (size_t) c * S.rk, (size_t) n * S.rk, s);
        if (C.ring_v != nullptr) ok = ok && cp(C.ring_v + (size_t) r * S.rv, src_v + (size_t) c * S.rv, (size_t) n * S.rv, s);
        c += n;
    }
    return ok;
}

/// Before writing from cell ps: a rewind longer than a verify window refills the ring for the W cells before ps.
inline bool sync(const Shared& S, Cache& C, int64_t ps, cudaStream_t s) {
    if (C.staged) {   // (a prompt that stopped inside a layer)
        C.cur_k = C.ring_k;
        C.cur_v = C.ring_v;
        C.staged = false;
    }
    if (C.hi - ps + 1 <= S.far0 - S.W) return true;
    if (!fill_ring(S, C, C.hk, C.hv, 0, ps, s)) return false;
    C.hi = ps - 1;
    return true;
}

/// The cache base a write of cells from p0 gets (the kernels index it by cell) so that cell p0 + t lands at VRAM row
/// p0 % W + t.
inline uint8_t* wk(const Shared& S, const Cache& C, int64_t p0) {
    return C.ring_k + (ptrdiff_t) (p0 % S.W - p0) * (ptrdiff_t) S.rk;
}
inline uint8_t* wv(const Shared& S, const Cache& C, int64_t p0) {
    return C.ring_v == nullptr ? nullptr : C.ring_v + (ptrdiff_t) (p0 % S.W - p0) * (ptrdiff_t) S.rv;
}

/// After cells p0 .. p0 + T - 1 were written through wk / wv.
inline void after_append(const Shared& S, Cache& C, int64_t p0, int T, cudaStream_t s) {
    strata::kernels::kvw::after_append(C.ring_k, C.ring_v, C.hk, C.hv, S.rk, S.rv, p0, T, S.W, s);
    C.hi = std::max<int64_t>(C.hi, p0 + T - 1);
}

/// A selection (rows <= verify of ids[r * ld + j], j < widths[r * wstride] - device, or max_w when null) as VRAM rows,
/// starting at selection row `row0` of the cache's ids / far rows: C.ids + row0 * ld (ld <= cap).
inline const int32_t* remap(const Shared& S, const Cache& C, const int32_t* ids, int ld, const int32_t* widths,
                            int wstride, int rows, int max_w, int row0, cudaStream_t s) {
    int32_t* out = C.ids + (size_t) row0 * ld;
    strata::kernels::kvw::remap(ids, ld, widths, wstride, rows, max_w, C.hi - S.W, S.W, S.far0 + (int64_t) row0 * ld,
                                C.ring_k, C.ring_v, C.hk, C.hv, S.rk, S.rv, out, s);
    return out;
}

/// A prompt layer's cells p0 .. p0 + T - 1: cur_k / cur_v made a flat cache that holds every cell before p0
/// (read_before false: rows that are only written - the cells before p0 are not copied in).
inline bool prompt_begin(const Shared& S, Cache& C, int64_t p0, int64_t T, cudaStream_t s, bool read_before = true) {
    if (!sync(S, C, p0, s)) return false;
    if (p0 + T <= S.W && C.hi < S.W) return true;   // (the ring is the identity: itself)
    if (read_before && (!cp(S.sk, C.hk, (size_t) p0 * S.rk, s) ||
                        (C.ring_v != nullptr && !cp(S.sv, C.hv, (size_t) p0 * S.rv, s))))
        return false;
    C.cur_k = S.sk;
    C.cur_v = C.ring_v != nullptr ? S.sv : nullptr;
    C.staged = true;
    return true;
}

/// ... after its rows were written (flat, at their cells): to RAM, the ring's window to the ring, cur the ring.
inline bool prompt_end(const Shared& S, Cache& C, int64_t p0, int64_t T, cudaStream_t s) {
    const uint8_t* k = C.cur_k;
    const uint8_t* v = C.cur_v;
    bool ok = cp(C.hk + (size_t) p0 * S.rk, k + (size_t) p0 * S.rk, (size_t) T * S.rk, s) &&
              (v == nullptr || cp(C.hv + (size_t) p0 * S.rv, v + (size_t) p0 * S.rv, (size_t) T * S.rv, s));
    if (C.staged) {
        ok = ok && fill_ring(S, C, k, v, p0, p0 + T, s);
        C.cur_k = C.ring_k;
        C.cur_v = C.ring_v;
        C.staged = false;
    }
    C.hi = std::max<int64_t>(C.hi, p0 + T - 1);
    return ok;
}

/// A slot's n cells were loaded into RAM: the ring refilled from it.
inline bool after_load(const Shared& S, Cache& C, int64_t n, cudaStream_t s) {
    C.hi = n - 1;
    return fill_ring(S, C, C.hk, C.hv, 0, n, s);
}

}  // namespace strata::core::kvw
