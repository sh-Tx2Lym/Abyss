// include/strata/kernels/head_prep_rows.hpp - A40: the attention's head prep over rows, as a part (any model whose
// heads take an RMS norm then NEOX RoPE from a frequency table and whose K / V go FP16 into a ring of cache rows).
//
// Row t is position p = p0 + t (T rows; T 1 is a token's decode).  For each row:
//   q_out[t][h] = rope(rms(q[t][h]) * q_norm)          h < n_head      (q_norm null: no weight)
//   kc[p % ring][g] = rope(rms(k[t][g]) * k_norm)      g < n_kv        (k_norm null: no weight)
//   vc[p % ring][g] = rms(v[t][g]) * v_norm            g < n_kv        (v_norm null: no weight - Gemma 4's)
// v may be k (a layer whose V is K's projection, read before its norm: Gemma 4's full layers).  RoPE: NEOX pairs (j,
// j + hd / 2) over every pair, the angle of pair j at row t from cs[t][j] (rope_rows: (cos, sin)(p freq[j]) - a pair
// of frequency 0 turns nowhere, so a partial or proportional RoPE is its frequency table).  The cache rows: FP16
// [row][n_kv][hd].  The norm's sum over a head is a block's in a fixed order (the same bits every run; gemma4_fast's
// order, so its decode gives the same rows through here).  hd 128, 256 or 512.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::kernels::hprep {

/// cs[t][j] = (cos, sin)((p0 + t) * freq[j]) - the angle in double, then rounded to float; j < n_pairs, t < T
void rope_rows(const double* freq, int n_pairs, int64_t p0, int T, float2* cs, cudaStream_t s);

struct Rows {
    const float* q;         // [T][qs]: row t's q heads at q + t qs
    int64_t qs;
    const float* k;         // [T][ks]
    int64_t ks;
    const float* v;         // [T][vs] (may be k with vs = ks)
    int64_t vs;
    const float* q_norm;    // [hd] or null
    const float* k_norm;    // [hd] or null
    const float* v_norm;    // [hd] or null
    float eps;
    int n_head, n_kv, hd;
    const float2* cs;       // [T][hd / 2]
    int64_t p0;
    int T;
    int64_t ring;           // the cache's rows (a window layer's ring; the context for a full layer)
    uint16_t* kc;           // FP16 [ring][n_kv][hd]
    uint16_t* vc;
    float* q_out;           // [T][qos]
    int64_t qos;
    int kv = 0;             // the cache rows: 0 FP16 [ring][n_kv][hd], 2 int8 (kv8_rows.cuh: [ring][n_kv] rows of hd + hd / 16 bytes)
};

/// The head prep of r's T rows (false: hd not served or a launch failed - also counted in launch_errors)
bool head_prep_rows(const Rows& r, cudaStream_t s);

/// Kernel launches of this part that failed since the process started
int launch_errors();

}  // namespace strata::kernels::hprep
