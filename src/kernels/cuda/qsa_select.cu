// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ dead,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float* key = (b == n_bid) ? dead : pooled + b * IDX_DIM;
    const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    __shared__ int s_seg[8];
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}


// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the warp kernel (below)
#define STRATA_SEL_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_SEL_SM80 1
#else
#define STRATA_SEL_SM80 0
#endif
__device__ __forceinline__ uint32_t tf32_hi(float x) {
#if STRATA_SEL_SM80
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x);
#endif
}
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_SEL_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__global__ void __launch_bounds__(128) block_scores_tc_kernel(const float* __restrict__ pooled,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int64_t nq,
                                                              int64_t max_blocks, int64_t reach,
                                                              float* __restrict__ out) {
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    for (int it = 0; it < TC_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.x * TC_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;      // blocks >= every query's n_bid: nothing to score
        __syncthreads();                              // the previous tile's reads are done
        for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
            const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
        }
        __syncthreads();
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
        const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sQ + h * IDX_DIM + k0 + tig;
                const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        // relu per head, heads added in order (as the warp kernel), written where the block completed for the query
        const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int qr = gid + half * 8;
            const int64_t qi = q0 + qr;
            if (qi >= nq) continue;
            const int nb = s_nbid[qr];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int64_t b = bc + j;
                if (b >= nb || b >= max_blocks) continue;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc[h][half * 2 + j];
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) block_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;

__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = s_warp[lane];
        int z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    __syncthreads();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    __syncthreads();
    return r;
}

template <bool PAR>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    __shared__ int s_seg[8];
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= TK_PER (the caller checks)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[TK_PER];
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < TK_PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if (PAR) {
            // the digit thread 0's loop below finds, with 256 threads: S(d) = the weight at digits >= d (a suffix scan),
            // the loop stops at the largest d >= 1 with above + S(d) >= width (the condition only weakens as d grows),
            // s_above = above + S(d + 1); none: d = 0, above + S(1).  Integer sums: the same digit and count exactly
            int v = 0, x = 0;
            if (t < 256) {
                v = hist[0][t];
                x = v;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_down_sync(0xffffffffu, x, o);
                    if (lane + o < 32) x += y;
                }
                if (lane == 0) s_seg[warp] = x;
            }
            __syncthreads();
            if (t < 256) {
                int S = x;
                for (int w2 = warp + 1; w2 < 8; ++w2) S += s_seg[w2];
                const int S1 = S - v;   // S(t + 1)
                const bool c = (int64_t) (above + S) >= width;
                const bool cn = t < 255 && (int64_t) (above + S1) >= width;
                if (t >= 1 && c && !cn) {
                    s_digit = t;
                    s_above = above + S1;
                }
                if (t == 1 && !c) {
                    s_digit = 0;
                    s_above = above + S;
                }
            }
        } else if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[0][d] >= width) break;
                cum += hist[0][d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < TK_PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// ---- A39 (Tartarus): the top-k past the register kernel's reach (qsa_block_topk_wide in the header).  The ref kernel
// gives each of its 256 threads a run of consecutive blocks (strided reads) and walks the 256 digits on thread 0 - at
// 505K cells ~0.5 ms a query on gfx1201.  Here: 1,024 threads, every pass reads the row coalesced, each thread adds its
// weights to its warp's histogram through a one-entry run cache (the top digits of similar scores repeat: one atomic
// per run, not per block), the digit by a suffix scan of 256 threads (block_topk_reg_kernel<true>'s), then the count
// and the emit over warp-owned spans of consecutive blocks (rows of 32), so the cells come out ascending.
constexpr int TW_T = 1024, TW_W = TW_T / 32, TW_U = 8;   // TW_U: the loads a thread keeps in flight

__global__ void __launch_bounds__(TW_T) block_topk_wide_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TW_W][256];
    __shared__ int s_seg[8];
    __shared__ int s_digit, s_above;
    __shared__ int s_gt[TW_W], s_eq[TW_W], s_sel0[TW_W], s_eq0[TW_W];
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TW_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int tail_w = (int) (n_kv - n_bid * R);   // block n_bid's cells (0 when n_kv is a multiple of R)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        int run_d = -1, run_w = 0;
        for (int64_t b0 = t; b0 < nb; b0 += (int64_t) TW_T * TW_U) {
            float f[TW_U];                             // the loads first: TW_U in flight, not one at a time
#pragma unroll
            for (int u = 0; u < TW_U; ++u) {
                const int64_t b = b0 + (int64_t) u * TW_T;
                f[u] = b < nb ? sc[b] : 0.f;
            }
#pragma unroll
            for (int u = 0; u < TW_U; ++u) {
                const int64_t b = b0 + (int64_t) u * TW_T;
                const int w = b < n_bid ? R : (b == n_bid ? tail_w : 0);
                const uint32_t k = order_key(f[u]);
                if (w == 0 || (k & hi_mask) != (prefix & hi_mask)) continue;
                const int d = (int) ((k >> shift) & 255u);
                if (d == run_d) {
                    run_w += w;
                } else {
                    if (run_w) atomicAdd(&hist[warp][run_d], run_w);
                    run_d = d;
                    run_w = w;
                }
            }
        }
        if (run_w) atomicAdd(&hist[warp][run_d], run_w);
        __syncthreads();
        int v = 0, x = 0;
        if (t < 256) {                                 // fold the warps' histograms; digit t's weight
#pragma unroll 8
            for (int w2 = 0; w2 < TW_W; ++w2) v += hist[w2][t];
            x = v;                                     // the suffix sum S(t) = weight at digits >= t
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, x, o);
                if (lane + o < 32) x += y;
            }
            if (lane == 0) s_seg[warp] = x;
        }
        __syncthreads();
        if (t < 256) {                                 // the largest d >= 1 with above + S(d) >= width (else 0)
            int S = x;
            for (int w2 = warp + 1; w2 < 8; ++w2) S += s_seg[w2];
            const int S1 = S - v;
            const bool c = (int64_t) (above + S) >= width;
            const bool cn = t < 255 && (int64_t) (above + S1) >= width;
            if (t >= 1 && c && !cn) {
                s_digit = t;
                s_above = above + S1;
            }
            if (t == 1 && !c) {
                s_digit = 0;
                s_above = above + S;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);       // cells at thr that fit, lowest index first
    // the warp's span: rows of 32 consecutive blocks
    const int64_t rows = (nb + TW_T - 1) / TW_T;
    const int64_t w0 = (int64_t) warp * 32 * rows, w1 = w0 + 32 * rows < nb ? w0 + 32 * rows : nb;
    int gt = 0, eq = 0;
    for (int64_t b0 = w0 + lane; b0 < w1; b0 += 32 * TW_U) {
        float f[TW_U];
#pragma unroll
        for (int u = 0; u < TW_U; ++u) {
            const int64_t b = b0 + 32 * u;
            f[u] = b < w1 ? sc[b] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < TW_U; ++u) {
            const int64_t b = b0 + 32 * u;
            const int w = b < w1 ? (b < n_bid ? R : tail_w) : 0;
            const uint32_t k = order_key(f[u]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) {
        s_gt[warp] = gt;
        s_eq[warp] = eq;
    }
    __syncthreads();
    if (t == 0) {                                      // per warp: the cells before its span, the ties before it
        int sel = 0, eb = 0;
        for (int w2 = 0; w2 < TW_W; ++w2) {
            const int e2 = s_eq[w2];
            const int take = eq_budget - eb <= 0 ? 0 : (eq_budget - eb < e2 ? eq_budget - eb : e2);
            s_sel0[w2] = sel;
            s_eq0[w2] = eb;
            sel += s_gt[w2] + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_sel0[warp], run_eq = s_eq0[warp];
    for (int64_t r0 = w0; r0 < w1; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < w1 ? (b < n_bid ? R : tail_w) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        int pe = my_eq;                                // ties up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int my_sel = my_gt + (left <= 0 ? 0 : (left < my_eq ? left : my_eq));
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}


#if defined(__HIPCC__)
// ---- A39 (Tartarus, HIP only; STRATA_HIP_QSA_SCORES): two prompt-side block scorers for AMD, both blocks < n_bid only
// (the tail block n_bid is block_scores_tail_kernel's, the warp kernel's arithmetic).
//
// exact4: the warp kernel's bits.  A lane of the warp kernel holds float4 #lane of the key and of each query head; its
// xor-shuffle sum (o = 16, 8, 4, 2, 1) reaches lane 0 as (X0 + X2) + (X1 + X3) with
//   Xj = ((dj + d(j+16)) + (d(j+8) + d(j+24))) + ((d(j+4) + d(j+20)) + (d(j+12) + d(j+28))).
// Here four lanes share a query: lane j builds Xj for all four heads from LDS keys (a key read feeds four heads and
// eight queries of the wave), then two shuffles finish the same tree.  Additions are commutative, so the same pairs in
// the same tree are the same bits.  64 queries a CTA (q in registers), key tiles of 32 blocks, 512 blocks a CTA.
constexpr int EX_Q = 64, EX_KB = 32, EX_BR = 64;
__device__ __forceinline__ float ex_dot4(const float4 k4, const float4 q4) {
    return k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;   // block_scores_kernel's per-lane expression
}
__global__ void __launch_bounds__(256) block_scores_exact4_kernel(const float* __restrict__ pooled,
                                                                  const float* __restrict__ q_idx,
                                                                  const int32_t* __restrict__ steps, int64_t nq,
                                                                  int64_t max_blocks, int64_t reach,
                                                                  float* __restrict__ out) {
    __shared__ float4 ks[EX_KB][IDX_DIM / 4];
    __shared__ float so[EX_Q][EX_KB + 1];
    __shared__ int s_nbid[EX_Q];
    const int t = threadIdx.x, lane = t & 31, j4 = lane & 3;
    const int ql = (t >> 5) * 8 + (lane >> 2);
    const int64_t q0 = (int64_t) blockIdx.y * EX_Q, qi = q0 + ql;
    if (t < EX_Q) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : -1;
    constexpr int OFS[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    float4 qv[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (qi < nq ? qi : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = src[h * (IDX_DIM / 4) + j4 + OFS[m]];
    }
    __syncthreads();
    int top = 0;
    for (int i = 0; i < EX_Q; ++i) top = max(top, s_nbid[i]);
    const int64_t lo = (int64_t) blockIdx.x * EX_BR;
    int64_t hi = lo + EX_BR;
    hi = min(hi, reach);
    hi = min(hi, (int64_t) top);
    hi = min(hi, max_blocks);
    for (int64_t b0 = lo; b0 < hi; b0 += EX_KB) {
        const int nb = (int) min((int64_t) EX_KB, hi - b0);
        __syncthreads();
        for (int i = t; i < nb * (IDX_DIM / 4); i += 256)
            ks[i / (IDX_DIM / 4)][i % (IDX_DIM / 4)] =
                reinterpret_cast<const float4*>(pooled + (b0 + i / (IDX_DIM / 4)) * IDX_DIM)[i % (IDX_DIM / 4)];
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + OFS[m]];
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float x = ((ex_dot4(kk[0], qv[h][0]) + ex_dot4(kk[1], qv[h][1])) +
                                 (ex_dot4(kk[2], qv[h][2]) + ex_dot4(kk[3], qv[h][3]))) +
                                ((ex_dot4(kk[4], qv[h][4]) + ex_dot4(kk[5], qv[h][5])) +
                                 (ex_dot4(kk[6], qv[h][6]) + ex_dot4(kk[7], qv[h][7])));
                const float y = x + __shfl_xor_sync(0xffffffffu, x, 2);   // lane j: Xj + X(j^2)
                const float d = y + __shfl_xor_sync(0xffffffffu, y, 1);   // lane 0: (X0 + X2) + (X1 + X3)
                score += d > 0.0f ? d : 0.0f;
            }
            if (j4 == 0) so[ql][j] = score;
        }
        __syncthreads();
        for (int i = t; i < EX_Q * nb; i += 256) {
            const int q = i / nb, j = i % nb;
            if (b0 + j < s_nbid[q]) out[(q0 + q) * max_blocks + b0 + j] = so[q][j];
        }
    }
}

// wmma: gfx12 (RDNA4) v_wmma_f32_16x16x16_f16.  The scores are a GEMM, A = 16 key blocks (rows) x K 128, B = 16 queries
// (columns), one per indexer head, relu per head, heads summed in order.  FP32-level accuracy from an fp16 hi / lo split
// of both operands, lo scaled by 2^11 into fp16's normal range: hi.hi + (hi.lo' + lo'.hi) 2^-11 (the dropped lo.lo is
// ~2^-22 of a product).  Not bitwise: another summation order than the warp kernel.  gfx12 fragments: an operand lane l
// holds k 8 (l / 16) .. + 7 of row l % 16, D lane l holds D[8 (l / 16) + e][l % 16] - 8 consecutive blocks of ONE
// query, written as one run.  The CTA's 16 queries are split once into LDS; the keys are read and split in registers.
typedef _Float16 a39_h8 __attribute__((ext_vector_type(8)));
typedef float a39_f8 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
#define A39_W12 1
#else
#define A39_W12 0
#endif
constexpr int WM_Q = 16, WM_IT = 4, WM_S = IDX_DIM + 8;   // queries a CTA, 16-block tiles a wave, LDS row stride
__device__ __forceinline__ a39_f8 a39_wmma(const a39_h8& a, const a39_h8& b, const a39_f8& c) {
#if A39_W12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}
__global__ void __launch_bounds__(128) block_scores_wmma_f16_kernel(const float* __restrict__ pooled,
                                                                    const float* __restrict__ q_idx,
                                                                    const int32_t* __restrict__ steps, int64_t nq,
                                                                    int64_t max_blocks, int64_t reach,
                                                                    float* __restrict__ out) {
    __shared__ __align__(16) _Float16 sqh[IDX_HEADS][WM_Q][WM_S];
    __shared__ __align__(16) _Float16 sql[IDX_HEADS][WM_Q][WM_S];
    __shared__ int s_nbid[WM_Q];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, r = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.y * WM_Q;
    if (t < WM_Q) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    for (int i = t; i < WM_Q * IDX_HEADS * IDX_DIM; i += 128) {
        const int q = i / (IDX_HEADS * IDX_DIM), h = (i / IDX_DIM) % IDX_HEADS, k = i % IDX_DIM;
        const float x = q0 + q < nq ? q_idx[(q0 + q) * IDX_HEADS * IDX_DIM + h * IDX_DIM + k] : 0.0f;
        const _Float16 xh = (_Float16) x;
        sqh[h][q][k] = xh;
        sql[h][q][k] = (_Float16) ((x - (float) xh) * 2048.0f);
    }
    __syncthreads();
    int top = 0;
    for (int i = 0; i < WM_Q; ++i) top = max(top, s_nbid[i]);
    const int my_nbid = s_nbid[r];
    for (int it = 0; it < WM_IT; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.x * 4 + warp) * WM_IT + it) * 16;
        if (b0 >= reach || b0 >= top) break;
        const int64_t kb = b0 + r;   // this lane's A row (key block)
        const bool live = kb < top && kb < max_blocks;
        a39_f8 acc0[IDX_HEADS], acc1[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc0[h] = (a39_f8) {0, 0, 0, 0, 0, 0, 0, 0};
            acc1[h] = acc0[h];
        }
#pragma unroll 2
        for (int k0 = 0; k0 < IDX_DIM; k0 += 16) {
            const int kk = k0 + g * 8;
            float4 x0 = make_float4(0.f, 0.f, 0.f, 0.f), x1 = x0;
            if (live) {
                const float4* p = reinterpret_cast<const float4*>(pooled + kb * IDX_DIM + kk);
                x0 = p[0];
                x1 = p[1];
            }
            const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            a39_h8 ah, al;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const _Float16 hh = (_Float16) xs[e];
                ah[e] = hh;
                al[e] = (_Float16) ((xs[e] - (float) hh) * 2048.0f);
            }
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const a39_h8 bh = *reinterpret_cast<const a39_h8*>(&sqh[h][r][kk]);
                const a39_h8 bl = *reinterpret_cast<const a39_h8*>(&sql[h][r][kk]);
                acc0[h] = a39_wmma(ah, bh, acc0[h]);
                acc1[h] = a39_wmma(ah, bl, acc1[h]);
                acc1[h] = a39_wmma(al, bh, acc1[h]);
            }
        }
        // lane: query q0 + r, blocks b0 + 8 g + e
        const int64_t qi = q0 + r;
        if (qi >= nq) continue;
        float* o = out + qi * max_blocks;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t b = b0 + 8 * g + e;
            if (b >= my_nbid || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float d = acc0[h][e] + acc1[h][e] * (1.0f / 2048.0f);
                score += d > 0.0f ? d : 0.0f;
            }
            o[b] = score;
        }
    }
}
#endif  // __HIPCC__
}  // namespace

bool qsa_block_scores_hip(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                          int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                          int kind) {
#if defined(__HIPCC__)
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const cudaStream_t st = (cudaStream_t) stream;
    static int arch_of[64] = {};   // 0 unknown, 1 gfx12, 2 other
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    if (arch_of[dev] == 0) {
        hipDeviceProp_t p{};
        arch_of[dev] = hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 1 : 2;
    }
    static bool said[3] = {};
    if (kind == 1) {
        if ((nq + EX_Q - 1) / EX_Q > 65535) return false;
        const dim3 grid((unsigned) ((reach + EX_BR - 1) / EX_BR), (unsigned) ((nq + EX_Q - 1) / EX_Q));
        block_scores_exact4_kernel<<<grid, 256, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    } else if (kind == 2) {
        if (arch_of[dev] != 1 || (nq + WM_Q - 1) / WM_Q > 65535) return false;
        const int64_t per = (int64_t) 4 * WM_IT * 16;
        const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WM_Q - 1) / WM_Q));
        block_scores_wmma_f16_kernel<<<grid, 128, 0, st>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
    } else {
        return false;
    }
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    if (!said[kind]) {
        said[kind] = true;
        std::fprintf(stderr, "qsa scores (A39, STRATA_HIP_QSA_SCORES): prompt block scores on the %s scorer\n",
                     kind == 1 ? "exact4 (the warp kernel's bits)" : "gfx12 WMMA f16 hi/lo (not bitwise)");
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_hip: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#else
    (void) pooled; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) s; (void) scores;
    (void) stream; (void) active_blocks; (void) kind;
    return false;
#endif
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
#if defined(__HIPCC__)
    // A39: prompt calls (an active-block count) take STRATA_HIP_QSA_SCORES's scorer (exact = the same bits, wmma = gfx12)
    if (active_blocks > 0) {
        static const int kind = [] {
            const char* v = std::getenv("STRATA_HIP_QSA_SCORES");
            if (v == nullptr) return 0;
            if (std::strcmp(v, "exact") == 0) return 1;
            if (std::strcmp(v, "wmma") == 0) return 2;
            return 0;
        }();
        if (kind != 0 && qsa_block_scores_hip(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream,
                                              active_blocks, kind))
            return;
    }
#endif
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    {   // sm_80 or newer (TF32 MMA); an older card keeps the warp kernel
        static int cc_major[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc_major[dev] == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            cc_major[dev] = major;
        }
        if (cc_major[dev] < 8) return false;
    }
#if defined(__HIPCC__)
    return false;   // the tensor-core kernel is compiled out on AMD (its major version is not a CUDA sm)
#endif
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    int adev = 0;
    cudaGetDevice(&adev);
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    if (!attr[adev]) {
        if (cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[adev] = true;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells); the same ids. STRATA_TOPK_OLD=1:
    // the kernel that reads them from memory on every pass
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq <= 0) return;
    // A39 STRATA_QSA_TOPK_WIDE=1: past the register kernel's reach, the wide kernel instead of the ref (the same ids)
    static const bool wide = [] { const char* v = std::getenv("STRATA_QSA_TOPK_WIDE"); return v != nullptr && std::atoi(v) != 0; }();
    if (!old && wide && max_blocks > (int64_t) TK_T * TK_PER) {
        qsa_block_topk_wide(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (old || max_blocks > (int64_t) TK_T * TK_PER) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    // STRATA_QSA_TOPK_PAR (CUDA default on; HIP off until measured there): each pass's digit found by 256 threads
    // (a suffix scan) instead of thread 0's walk over 256 digits - 4 walks were most of the kernel's ~16 us a token
#if defined(__HIPCC__)
    static const bool par = [] { const char* v = std::getenv("STRATA_QSA_TOPK_PAR"); return v != nullptr && std::atoi(v) != 0; }();
#else
    static const bool par = [] { const char* v = std::getenv("STRATA_QSA_TOPK_PAR"); return v == nullptr || std::atoi(v) != 0; }();
#endif
    qsa_block_topk_variant(scores, steps, nq, max_blocks, cap, s, ids, stream, par);
}

void qsa_block_topk_wide(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk_wide: unsupported geometry or cap\n");
        std::exit(1);
    }
    block_topk_wide_kernel<<<(unsigned) nq, TW_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk_wide: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_topk_variant(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream, bool par) {
    if (nq <= 0) return;
    if (max_blocks > (int64_t) TK_T * TK_PER || s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (par)
        block_topk_reg_kernel<true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<false><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace strata::kernels
