// include/strata/kernels/gemma4_fast.hpp - Google Gemma 4 26B-A4B's (GGUF arch gemma4) one-token decode kernels.
//
// The pieces the shared kernels do not cover (src/core/gemma4_fast_path.cu runs them in order; the projections are
// glm_fast's mv, the dense FFN and the experts glm_fast's GELU GLU at kGeluLimit):
//   (the attention's head prep - q / k RMS norms with their weights, v one without, NEOX RoPE from a (cos, sin)
//   table, the K / V rows FP16 into the layer's cache - is the part head_prep_rows.hpp's, A40)
//   * the decode attention, scale 1, GQA (q head h on KV head h / (n_head / n_head_kv)): the scores of every cached
//     row, a softmax a head, the probabilities times V - a fixed order everywhere (the same bits every run)
//   * the sandwich norms' residual steps: R = (R + rms(y [+ y2]) * w) [* scale[0]], and out = rms(x) [* w] * a
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::gem4 {

constexpr int kMaxGroup = 16;   // q heads a KV head
constexpr int kMaxHeads = 64;

/// Scratch floats attend() takes for n rows (scores + split partials)
size_t attend_floats(int n_head, int hd, int64_t n);
/// out [n_head][hd] = softmax_rows(q . K^T * scale) V over the cache's first n rows (FP16 [row][n_kv][hd])
void attend(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t n, int n_head, int n_kv, int hd, float scale,
            float* scratch, float* out, cudaStream_t s);

/// R = (R + rms(y + y2) * w) * (scale ? scale[0] : 1); y2 may be null.  n <= 4096
void add_norm(float* R, const float* y, const float* y2, const float* w, float eps, int n, const float* scale,
              cudaStream_t s);
/// out = rms(x) * (w ? w : 1) * a.  n <= 4096; out may be x
void norm(const float* x, const float* w, float a, float eps, int n, float* out, cudaStream_t s);

// ---- the prompt path (A40): the same over T rows (a block a row: the decode's are row 0 of these)
/// row t: R[t ldr] = (R + rms(y[t ldy] + y2[t ldy]) * w) * (scale ? scale[0] : 1)
void add_norm_rows(float* R, int64_t ldr, const float* y, const float* y2, int64_t ldy, const float* w, float eps, int n,
                   const float* scale, int T, cudaStream_t s);
/// row t: out[t ldo] = rms(x[t ldx]) * (w ? w : 1) * a
void norm_rows(const float* x, int64_t ldx, const float* w, float a, float eps, int n, float* out, int64_t ldo, int T,
               cudaStream_t s);
/// Whether prompt_attn serves this head dim here (HIP gfx12: 256 - the window layers - and 512 - the full ones)
bool prompt_attn_ok(int hd);
/// The rows a block of prompt_attn takes (its splits' rule: the caller sizes part with it)
int prompt_attn_rows(int hd, int n_head, int n_kv);
/// The rows p0 .. p0 + T - 1's attention (causal, the last `window` positions or 0 = every one, scale, GQA): q
/// [T][n_head][hd]; keys / values at positions >= new_from from k_new / v_new (FP16 [t - (new_from - p0)][n_kv][hd]),
/// older ones from the cache (row j % ring: a window layer's ring holds the window before p0); out [T][n_head][hd];
/// part: prompt_attn_part_floats.  The parts w12::gqa_prompt_d (hd 256) / w12::gqa_prompt_dsplit (hd 512).  kv 2: the
/// cache's rows int8 (kv8_rows.cuh; hd 512 only - the new rows stay FP16).  false: not served (the caller has another way)
/// qhi (A40, hd 256 only): nullptr causal, else [T] on the device - row t's last visible key position (w12::GpArgs::qhi:
/// Gemma 4's image runs on the window layers)
bool prompt_attn(const float* q, const uint16_t* k_ring, const uint16_t* v_ring, int ring, const uint16_t* k_new,
                 const uint16_t* v_new, int64_t new_from, int64_t p0, int T, int n_head, int n_kv, int hd, int window,
                 float scale, float* part, int max_splits, int ncu, float* out, cudaStream_t s, int kv = 0,
                 const int* qhi = nullptr);
size_t prompt_attn_part_floats(int T, int n_head, int hd, int max_splits);
/// The new rows (FP16 [t][row_elems]) into the ring at (p0 + t) % ring, the last `ring` of them
void ring_put(const uint16_t* k_new, const uint16_t* v_new, int64_t p0, int T, int ring, int row_elems, uint16_t* k_ring,
              uint16_t* v_ring, cudaStream_t s);
/// x[i] *= a
void scale(float* x, float a, int n, cudaStream_t s);

/// Kernel launches of this family that failed since the process started
int launch_errors();

}  // namespace strata::kernels::gem4
