// src/kernels/cuda/gemma4_fast.cu - see include/strata/kernels/gemma4_fast.hpp.
#include "strata/kernels/gemma4_fast.hpp"
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include "strata/kernels/gqa_prompt_w12.cuh"
#endif
#include "strata/kernels/kv8_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

namespace strata::kernels::gem4 {
namespace {

std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "gemma4_fast %s: %s\n", what, cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum / max (blockDim.x a multiple of 32, <= 1024); every thread gets it.  A fixed order: the same bits
// every run
__device__ __forceinline__ float block_sum(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = lane < nw ? sred[lane] : 0.0f;
    t = warp_sum(t);
    return t;
}
__device__ __forceinline__ float block_max(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = lane < nw ? sred[lane] : -INFINITY;
    t = warp_max(t);
    return t;
}

constexpr int kScoreWarps = 8, kKeysPerWarp = 8, kKeysPerBlock = kScoreWarps * kKeysPerWarp;

// grid (n_kv, key blocks): the scores of a KV head's q heads (G) for the block's keys; sc [n_head][n]
template <int HD>
__global__ void __launch_bounds__(kScoreWarps * 32) score_kernel(const float* __restrict__ q,
                                                                 const uint16_t* __restrict__ kc, int64_t n, int n_kv,
                                                                 int G, float scale, float* __restrict__ sc) {
    extern __shared__ float qs[];   // [G][HD]
    const int g = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i] = q[(size_t) g * G * HD + i];
    __syncthreads();
    constexpr int C = HD / 256;   // (uint4 chunks a lane: 8 halves each)
    const int64_t r0 = (int64_t) blockIdx.y * kKeysPerBlock + warp * kKeysPerWarp;
    for (int kk = 0; kk < kKeysPerWarp; ++kk) {
        const int64_t r = r0 + kk;
        if (r >= n) break;
        const uint16_t* row = kc + ((size_t) r * n_kv + g) * HD;
        float kf[C * 8];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const uint4 u = *reinterpret_cast<const uint4*>(row + c * 256 + lane * 8);
            const __half2* hp = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(hp[i]);
                kf[c * 8 + 2 * i] = f.x;
                kf[c * 8 + 2 * i + 1] = f.y;
            }
        }
        for (int gi = 0; gi < G; ++gi) {
            const float* qq = qs + gi * HD;
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c)
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += qq[c * 256 + lane * 8 + i] * kf[c * 8 + i];
            dot = warp_sum(dot);
            if (lane == 0) sc[(size_t) (g * G + gi) * n + r] = dot * scale;
        }
    }
}

// a head's softmax over its n scores, in place
__global__ void __launch_bounds__(1024) softmax_kernel(float* __restrict__ sc, int64_t n) {
    __shared__ float sred[32];
    float* row = sc + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, sred);
    float l = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(row[i] - m);
        row[i] = e;
        l += e;
    }
    l = block_sum(l, sred);
    const float il = 1.0f / l;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) row[i] *= il;
}

constexpr int kPvTile = 32;

// grid (n_kv, splits), HD threads: part[split][g G + gi][d] = sum over the split's keys of p[g G + gi][r] v[r][g][d]
template <int HD>
__global__ void __launch_bounds__(HD) pv_kernel(const float* __restrict__ p, const uint16_t* __restrict__ vc, int64_t n,
                                                int n_kv, int G, int64_t per, float* __restrict__ part, int n_head) {
    __shared__ float ps[kMaxGroup][kPvTile];
    const int g = blockIdx.x, d = threadIdx.x;
    const int64_t r0 = (int64_t) blockIdx.y * per, r1 = n < r0 + per ? n : r0 + per;
    float acc[kMaxGroup];
#pragma unroll
    for (int gi = 0; gi < kMaxGroup; ++gi) acc[gi] = 0.0f;
    for (int64_t t0 = r0; t0 < r1; t0 += kPvTile) {
        const int nt = (int) (r1 - t0 < kPvTile ? r1 - t0 : kPvTile);
        __syncthreads();
        for (int i = threadIdx.x; i < G * kPvTile; i += blockDim.x) {
            const int gi = i / kPvTile, t = i % kPvTile;
            ps[gi][t] = t < nt ? p[(size_t) (g * G + gi) * n + t0 + t] : 0.0f;
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const float vv = __half2float(__ushort_as_half(vc[((size_t) (t0 + t) * n_kv + g) * HD + d]));
#pragma unroll
            for (int gi = 0; gi < kMaxGroup; ++gi)
                if (gi < G) acc[gi] += ps[gi][t] * vv;
        }
    }
#pragma unroll
    for (int gi = 0; gi < kMaxGroup; ++gi)
        if (gi < G) part[((size_t) blockIdx.y * n_head + g * G + gi) * HD + d] = acc[gi];
}

__global__ void combine_kernel(const float* __restrict__ part, int splits, int n_head, int hd, float* __restrict__ out) {
    const int h = blockIdx.x;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < splits; ++s) a += part[((size_t) s * n_head + h) * hd + d];
        out[(size_t) h * hd + d] = a;
    }
}

int64_t pv_per(int64_t n) {   // (keys a split: at least 128, at most 512 splits)
    return std::max<int64_t>(128, (n + 511) / 512);
}

constexpr int kNormThreads = 1024, kNormPer = 4;   // (n <= 4096)

// a block a row (blockIdx.x; the decode: one block, row 0)
__global__ void __launch_bounds__(kNormThreads) add_norm_kernel(float* __restrict__ R, int64_t ldr, const float* __restrict__ y,
                                                                const float* __restrict__ y2, int64_t ldy,
                                                                const float* __restrict__ w, float eps, int n,
                                                                const float* __restrict__ scale) {
    __shared__ float sred[32];
    R += (int64_t) blockIdx.x * ldr;
    y += (int64_t) blockIdx.x * ldy;
    if (y2 != nullptr) y2 += (int64_t) blockIdx.x * ldy;
    float t[kNormPer];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        t[k] = i < n ? y[i] + (y2 != nullptr ? y2[i] : 0.0f) : 0.0f;
        ss += t[k] * t[k];
    }
    ss = block_sum(ss, sred);
    const float inv = 1.0f / sqrtf(ss / (float) n + eps);
    const float sc = scale != nullptr ? scale[0] : 1.0f;
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        if (i < n) R[i] = (R[i] + t[k] * inv * w[i]) * sc;
    }
}

__global__ void __launch_bounds__(kNormThreads) norm_kernel(const float* x, int64_t ldx, const float* __restrict__ w,
                                                            float a, float eps, int n, float* out, int64_t ldo) {
    __shared__ float sred[32];
    x += (int64_t) blockIdx.x * ldx;
    out += (int64_t) blockIdx.x * ldo;
    float t[kNormPer];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        t[k] = i < n ? x[i] : 0.0f;
        ss += t[k] * t[k];
    }
    ss = block_sum(ss, sred);
    const float inv = 1.0f / sqrtf(ss / (float) n + eps);
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        if (i < n) out[i] = (w != nullptr ? t[k] * inv * w[i] : t[k] * inv) * a;
    }
}

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
// the prompt path's attention on gfx12 WMMA (A40): a window layer the part w12::gqa_prompt_d (head dim 256), a full
// layer w12::gqa_prompt_dsplit (head dim 512: a wave pair a head's rows).  Keys at positions >= new_from from the
// chunk's new rows (FP16 [t][n_kv][HD], written there by the head prep), older ones from the cache (row j % ring) - a
// window layer's ring keeps exactly the window, so its new rows go into it only after this; a full layer's rows are
// in its cache already (new_from past every position)
// K8: the cache's rows int8 (kv8_rows.cuh; the new rows stay FP16), decoded to FP16 a 16-byte piece at a time
template <int HD, bool K8 = false>
struct RingNewKv {
    const uint16_t *kr, *vr, *kn, *vn;
    int64_t p0;   // (new_from)
    int ring, n_kv, kvh;
    __device__ __forceinline__ uint4 row8(const uint16_t* ring_c, const uint16_t* new_c, int j, int c) const {
        if (j >= p0) return *reinterpret_cast<const uint4*>(new_c + ((size_t) (j - p0) * n_kv + kvh) * HD + c * 8);
        if constexpr (K8) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(ring_c) +
                               ((size_t) (j % ring) * n_kv + kvh) * strata::kernels::kv8::row_bytes(HD);
            uint2 w;
            __half s;
            strata::kernels::kv8::kv8_piece<HD>(b, c, w, s);
            return strata::kernels::kv8::kv8_h8(w, s);
        } else {
            return *reinterpret_cast<const uint4*>(ring_c + ((size_t) (j % ring) * n_kv + kvh) * HD + c * 8);
        }
    }
    __device__ __forceinline__ uint4 k8(int j, int c) const { return row8(kr, kn, j, c); }
    __device__ __forceinline__ uint4 v8(int j, int c) const { return row8(vr, vn, j, c); }
};
template <int HD, int G, int MT>
__global__ void __launch_bounds__(G * MT * 32) prompt_attn_kernel(strata::kernels::w12::GpArgs a, RingNewKv<HD> kv) {
    namespace w12 = strata::kernels::w12;
    constexpr int BK = w12::gp_bk<HD>();
    using Sh = w12::GpShape<HD, BK>;
    __shared__ __align__(16) _Float16 sK[BK * Sh::kKs];
    __shared__ __align__(16) _Float16 sV[HD * Sh::kVs];
    RingNewKv<HD> k = kv;
    k.kvh = (int) blockIdx.y;
    w12::gqa_prompt_d<HD, BK, G, MT, RingNewKv<HD>, w12::GpNoBias, false, false>(a, k, w12::GpNoBias{}, sK, sV);
}
template <int HD, int G, int MT, bool K8 = false>
__global__ void __launch_bounds__(2 * G * MT * 32) prompt_attn_ds_kernel(strata::kernels::w12::GpArgs a, RingNewKv<HD, K8> kv) {
    namespace w12 = strata::kernels::w12;
    constexpr int BK = 16;
    using Sh = w12::GpShape<HD, BK>;
    __shared__ __align__(16) _Float16 sK[BK * Sh::kKs];
    __shared__ __align__(16) _Float16 sV[HD * Sh::kVs];
    __shared__ __align__(16) float sX[2 * G * MT * (BK / 16) * 256];
    RingNewKv<HD, K8> k = kv;
    k.kvh = (int) blockIdx.y;
    w12::gqa_prompt_dsplit<HD, BK, G, MT, RingNewKv<HD, K8>, w12::GpNoBias, false>(a, k, w12::GpNoBias{}, sK, sV, sX);
}
// the new rows into the ring (the last `ring` of them: earlier ones would be overwritten anyway)
__global__ void ring_put_kernel(const uint16_t* __restrict__ kn, const uint16_t* __restrict__ vn, int64_t p0, int T,
                                int ring, int row_elems, uint16_t* __restrict__ kr, uint16_t* __restrict__ vr) {
    const int t = (T > ring ? T - ring : 0) + (int) blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || i >= row_elems) return;
    const size_t dst = (size_t) ((p0 + t) % ring) * row_elems + i, src = (size_t) t * row_elems + i;
    kr[dst] = kn[src];
    vr[dst] = vn[src];
}
#endif

__global__ void scale_kernel(float* x, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= a;
}

}  // namespace

size_t attend_floats(int n_head, int hd, int64_t n) {
    const int64_t splits = (n + pv_per(n) - 1) / pv_per(n);
    return (size_t) n_head * (size_t) n + (size_t) splits * n_head * hd + 64;
}

void attend(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t n, int n_head, int n_kv, int hd, float scale,
            float* scratch, float* out, cudaStream_t s) {
    const int G = n_head / n_kv;
    if (n < 1 || G < 1 || G > kMaxGroup || G * n_kv != n_head || (hd != 256 && hd != 512)) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "gemma4_fast attend: n %lld, heads %d / %d, head_dim %d not served\n", (long long) n, n_head,
                     n_kv, hd);
        return;
    }
    float* sc = scratch;
    float* part = scratch + (size_t) n_head * (size_t) n;
    const dim3 sg((unsigned) n_kv, (unsigned) ((n + kKeysPerBlock - 1) / kKeysPerBlock));
    const size_t shq = (size_t) G * hd * sizeof(float);
    if (hd == 256)
        score_kernel<256><<<sg, kScoreWarps * 32, shq, s>>>(q, kc, n, n_kv, G, scale, sc);
    else
        score_kernel<512><<<sg, kScoreWarps * 32, shq, s>>>(q, kc, n, n_kv, G, scale, sc);
    check("attend scores");
    softmax_kernel<<<n_head, 1024, 0, s>>>(sc, n);
    check("attend softmax");
    const int64_t per = pv_per(n), splits = (n + per - 1) / per;
    const dim3 pg((unsigned) n_kv, (unsigned) splits);
    if (hd == 256)
        pv_kernel<256><<<pg, 256, 0, s>>>(sc, vc, n, n_kv, G, per, part, n_head);
    else
        pv_kernel<512><<<pg, 512, 0, s>>>(sc, vc, n, n_kv, G, per, part, n_head);
    check("attend pv");
    combine_kernel<<<n_head, 256, 0, s>>>(part, (int) splits, n_head, hd, out);
    check("attend combine");
}

void add_norm(float* R, const float* y, const float* y2, const float* w, float eps, int n, const float* scale,
              cudaStream_t s) {
    add_norm_rows(R, 0, y, y2, 0, w, eps, n, scale, 1, s);
}

void norm(const float* x, const float* w, float a, float eps, int n, float* out, cudaStream_t s) {
    norm_rows(x, 0, w, a, eps, n, out, 0, 1, s);
}

void add_norm_rows(float* R, int64_t ldr, const float* y, const float* y2, int64_t ldy, const float* w, float eps, int n,
                   const float* scale, int T, cudaStream_t s) {
    if (T <= 0) return;
    if (n > kNormThreads * kNormPer) { g_errors.fetch_add(1); return; }
    add_norm_kernel<<<T, kNormThreads, 0, s>>>(R, ldr, y, y2, ldy, w, eps, n, scale);
    check("add_norm");
}

void norm_rows(const float* x, int64_t ldx, const float* w, float a, float eps, int n, float* out, int64_t ldo, int T,
               cudaStream_t s) {
    if (T <= 0) return;
    if (n > kNormThreads * kNormPer) { g_errors.fetch_add(1); return; }
    norm_kernel<<<T, kNormThreads, 0, s>>>(x, ldx, w, a, eps, n, out, ldo);
    check("norm");
}

bool prompt_attn_ok(int hd) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    return hd == 256 || hd == 512;
#else
    (void) hd;
    return false;
#endif
}

int prompt_attn_rows(int hd, int n_head, int n_kv) {
    const int G = n_kv > 0 ? n_head / n_kv : 1;
    return 16 * (hd == 512 ? std::max(1, 8 / std::max(G, 1)) : (G <= 2 ? 4 : G <= 4 ? 2 : 1));
}

bool prompt_attn(const float* q, const uint16_t* k_ring, const uint16_t* v_ring, int ring, const uint16_t* k_new,
                 const uint16_t* v_new, int64_t new_from, int64_t p0, int T, int n_head, int n_kv, int hd, int window,
                 float scale, float* part, int max_splits, int ncu, float* out, cudaStream_t s, int kv, const int* qhi) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    if (kv == 2 && hd != 512) return false;   // (int8 rows: the full layers' caches only)
    if (qhi != nullptr && hd != 256) return false;   // (image runs: the window layers' part only)
    namespace w12 = strata::kernels::w12;
    if (T <= 0) return true;
    const int G = n_kv > 0 ? n_head / n_kv : 0;
    if ((hd != 256 && hd != 512) || G * n_kv != n_head) return false;
    const int BK = hd == 512 ? 16 : w12::gp_bk<256>();
    const int BQ = prompt_attn_rows(hd, n_head, n_kv), MT = BQ / 16, nb = (T + BQ - 1) / BQ;
    // the key splits as Inkling's attn_prompt picks them: the blocks fill the GPU twice, a split 4 tiles at the least
    const int64_t span = window > 0 ? std::min<int64_t>(p0 + T, (int64_t) window + BQ) : p0 + T;
    const int64_t tiles = (span + BK - 1) / BK;
    const int64_t want = ((int64_t) 2 * std::max(ncu, 1) + (int64_t) nb * n_kv - 1) / ((int64_t) nb * n_kv);
    const int ns = (int) std::max<int64_t>(1, std::min<int64_t>({(int64_t) max_splits, want, tiles / 4}));
    const dim3 grid((unsigned) nb, (unsigned) n_kv, (unsigned) ns);
    const w12::GpArgs a{q, (int64_t) n_head * hd, nullptr, 0, n_head, n_kv, p0, T, window, scale, part, max_splits, out,
                        (int64_t) n_head * hd, qhi};
    if (hd == 256) {
        const RingNewKv<256> kv{k_ring, v_ring, k_new, v_new, new_from, ring, n_kv, 0};
        switch (G) {
            case 1: prompt_attn_kernel<256, 1, 4><<<grid, 1 * 4 * 32, 0, s>>>(a, kv); break;
            case 2: prompt_attn_kernel<256, 2, 4><<<grid, 2 * 4 * 32, 0, s>>>(a, kv); break;
            case 4: prompt_attn_kernel<256, 4, 2><<<grid, 4 * 2 * 32, 0, s>>>(a, kv); break;
            case 8: prompt_attn_kernel<256, 8, 1><<<grid, 8 * 1 * 32, 0, s>>>(a, kv); break;
            default: return false;
        }
    } else if (kv == 2) {
        const RingNewKv<512, true> k8{k_ring, v_ring, k_new, v_new, new_from, ring, n_kv, 0};
        switch (G) {
            case 1: prompt_attn_ds_kernel<512, 1, 8, true><<<grid, 2 * 1 * 8 * 32, 0, s>>>(a, k8); break;
            case 2: prompt_attn_ds_kernel<512, 2, 4, true><<<grid, 2 * 2 * 4 * 32, 0, s>>>(a, k8); break;
            case 4: prompt_attn_ds_kernel<512, 4, 2, true><<<grid, 2 * 4 * 2 * 32, 0, s>>>(a, k8); break;
            case 8: prompt_attn_ds_kernel<512, 8, 1, true><<<grid, 2 * 8 * 1 * 32, 0, s>>>(a, k8); break;
            default: return false;
        }
    } else {
        const RingNewKv<512> k16{k_ring, v_ring, k_new, v_new, new_from, ring, n_kv, 0};
        switch (G) {   // (MT 8 / G: 16 waves a block)
            case 1: prompt_attn_ds_kernel<512, 1, 8><<<grid, 2 * 1 * 8 * 32, 0, s>>>(a, k16); break;
            case 2: prompt_attn_ds_kernel<512, 2, 4><<<grid, 2 * 2 * 4 * 32, 0, s>>>(a, k16); break;
            case 4: prompt_attn_ds_kernel<512, 4, 2><<<grid, 2 * 4 * 2 * 32, 0, s>>>(a, k16); break;
            case 8: prompt_attn_ds_kernel<512, 8, 1><<<grid, 2 * 8 * 1 * 32, 0, s>>>(a, k16); break;
            default: return false;
        }
    }
    check("prompt_attn");
    if (ns > 1) {
        if (hd == 256)
            w12::gqa_combine_kernel<256><<<dim3((unsigned) n_head, (unsigned) T), 256, 0, s>>>(part, ns, max_splits, nullptr, 0,
                                                                                            n_head, out, (int64_t) n_head * hd);
        else
            w12::gqa_combine_kernel<512><<<dim3((unsigned) n_head, (unsigned) T), 512, 0, s>>>(part, ns, max_splits, nullptr, 0,
                                                                                            n_head, out, (int64_t) n_head * hd);
        check("prompt_attn combine");
    }
    return true;
#else
    (void) q, (void) k_ring, (void) v_ring, (void) ring, (void) k_new, (void) v_new, (void) new_from, (void) p0, (void) T, (void) n_head;
    (void) n_kv, (void) hd, (void) window, (void) scale, (void) part, (void) max_splits, (void) ncu, (void) out, (void) s;
    (void) kv, (void) qhi;
    return false;
#endif
}

size_t prompt_attn_part_floats(int T, int n_head, int hd, int max_splits) {
    return (size_t) T * n_head * max_splits * (size_t) (hd + 2);
}

void ring_put(const uint16_t* k_new, const uint16_t* v_new, int64_t p0, int T, int ring, int row_elems, uint16_t* k_ring,
              uint16_t* v_ring, cudaStream_t s) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    if (T <= 0) return;
    const int rows = std::min(T, ring);
    ring_put_kernel<<<dim3((unsigned) ((row_elems + 255) / 256), (unsigned) rows), 256, 0, s>>>(k_new, v_new, p0, T, ring,
                                                                                                row_elems, k_ring, v_ring);
    check("ring_put");
#else
    (void) k_new, (void) v_new, (void) p0, (void) T, (void) ring, (void) row_elems, (void) k_ring, (void) v_ring, (void) s;
#endif
}

void scale(float* x, float a, int n, cudaStream_t s) {
    scale_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, a, n);
    check("scale");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::gem4
