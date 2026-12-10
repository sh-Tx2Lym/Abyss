// src/kernels/cuda/gqa_decode.cu - see include/strata/kernels/gqa_decode.hpp.
#include "strata/kernels/gqa_decode.hpp"
#include "strata/kernels/kv8_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

namespace strata::kernels::gqad {
namespace {

std::atomic<int> g_errors{0};
bool check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    g_errors.fetch_add(1);
    std::fprintf(stderr, "gqa_decode %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kMaxSplitKeys = 256;   // (the scores in LDS: G x 256 floats; 512 a split was slower - 50K keys 0.96 against 0.84 ms)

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
__device__ __forceinline__ void h8_to_f(const uint4& u, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 x = __half22float2(h[i]);
        f[2 * i] = x.x;
        f[2 * i + 1] = x.y;
    }
}

// grid (n_kv, splits), kThreads threads; split s: positions lo + s * per .. + per - 1 (to p)
// (K8: int8 rows - a 16-byte piece of the FP16 row is 8 codes and their group's scale)
template <int HD, int G, bool K8>
__device__ __forceinline__ void piece_f8(const uint16_t* c, int64_t row, int n_kv, int kvh, int pc, float* f) {
    if constexpr (K8) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(c) + ((size_t) row * n_kv + kvh) * kv8::row_bytes(HD);
        uint2 w;
        __half s;
        kv8::kv8_piece<HD>(b, pc, w, s);
        kv8::kv8_f8(w, s, f);
    } else {
        h8_to_f(reinterpret_cast<const uint4*>(c + ((size_t) row * n_kv + kvh) * HD)[pc], f);
    }
}

template <int HD, int G, bool K8>
__global__ void __launch_bounds__(kThreads) decode_kernel(Args a, int64_t lo, int per, int nsplit) {
    __shared__ __align__(16) float sq[G * HD];
    __shared__ float sp[G * kMaxSplitKeys];
    __shared__ float sm[G], sl[G];
    const int kvh = blockIdx.x, split = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t j0 = lo + (int64_t) split * per;
    const int nk = (int) (a.p - j0 + 1 < per ? a.p - j0 + 1 : per);
    for (int i = tid; i < G * HD; i += kThreads) sq[i] = a.q[(size_t) kvh * G * HD + i] * a.scale;
    __syncthreads();
    // 1. the scores: 8 threads a key (thread sub its 16-byte pieces sub, sub + 8, ...: each step the 8 read 128 contiguous
    //    bytes of the row, and their q pieces sit in different LDS banks), the G heads' q from LDS, the 8 partial dots
    //    summed over the lane group (xor 1, 2, 4: the same order for every key)
    {
        constexpr int TK = 8, DK = HD / TK, CK = DK / 8;   // (threads a key, dims a thread, 16-byte pieces a thread)
        const int sub = tid & (TK - 1), kq = tid / TK;
        for (int k0 = 0; k0 < nk; k0 += kThreads / TK) {
            const int k = k0 + kq;
            const int kk = k < nk ? k : nk - 1;   // (past the split: a valid row, not written)
            const int64_t krow = (j0 + kk) % a.ring;
            float acc[G];
#pragma unroll
            for (int g = 0; g < G; ++g) acc[g] = 0.0f;
#pragma unroll 2   // (all CK at once spilled at G 8: 1196 bytes a lane)
            for (int c = 0; c < CK; ++c) {
                float kf[8];
                piece_f8<HD, G, K8>(a.kc, krow, a.n_kv, kvh, c * TK + sub, kf);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float* qg = sq + g * HD + 8 * (c * TK + sub);
                    const float4 q0 = *reinterpret_cast<const float4*>(qg);
                    const float4 q1 = *reinterpret_cast<const float4*>(qg + 4);
                    acc[g] += q0.x * kf[0] + q0.y * kf[1] + q0.z * kf[2] + q0.w * kf[3] + q1.x * kf[4] + q1.y * kf[5] +
                              q1.z * kf[6] + q1.w * kf[7];
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float v = acc[g];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                if (sub == 0 && k < nk) sp[g * kMaxSplitKeys + k] = v;
            }
        }
    }
    __syncthreads();
    // 2. a warp a head: the split's max and sum, the probabilities in place
    for (int g = warp; g < G; g += kWarps) {
        float* row = sp + g * kMaxSplitKeys;
        float m = -INFINITY;
        for (int k = lane; k < nk; k += 32) m = fmaxf(m, row[k]);
        m = warp_max(m);
        float l = 0.0f;
        for (int k = lane; k < nk; k += 32) {
            const float e = __expf(row[k] - m);
            row[k] = e;
            l += e;
        }
        l = warp_sum(l);
        if (lane == 0) {
            sm[g] = m;
            sl[g] = l;
        }
    }
    __syncthreads();
    // 3. P V: a thread 8 contiguous dims (a 16-byte load), TPR threads a row, KG key groups (key k on group k % KG);
    //    the groups' sums then added in group order through LDS (sq's room: q is read by now)
    constexpr int TPR = HD / 8, KG = kThreads / TPR;
    const int kg = tid / TPR, c8 = tid % TPR;
    float acc[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][e] = 0.0f;
    constexpr int UK = 4;   // (keys a step: their V pieces loaded before any is used - the loads in flight together)
    for (int k0 = kg; k0 < nk; k0 += UK * KG) {
        float vfs[UK][8];
#pragma unroll
        for (int x = 0; x < UK; ++x) {
            const int k = k0 + x * KG;
            if (k < nk) piece_f8<HD, G, K8>(a.vc, (j0 + k) % a.ring, a.n_kv, kvh, c8, vfs[x]);
        }
#pragma unroll
        for (int x = 0; x < UK; ++x) {
            const int k = k0 + x * KG;
            if (k >= nk) break;
            const float* vf = vfs[x];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float pk = sp[g * kMaxSplitKeys + k];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[g][e] += pk * vf[e];
            }
        }
    }
    for (int r = 1; r < KG; ++r) {
        __syncthreads();
        if (kg == r)
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int e = 0; e < 8; ++e) sq[g * HD + 8 * c8 + e] = acc[g][e];
        __syncthreads();
        if (kg == 0)
#pragma unroll
            for (int g = 0; g < G; ++g)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[g][e] += sq[g * HD + 8 * c8 + e];
    }
    if (kg != 0) return;
    if (nsplit == 1) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float inv = 1.0f / sl[g];
            float* o = a.out + (size_t) (kvh * G + g) * HD + 8 * c8;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = acc[g][e] * inv;
        }
        return;
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        float* pr = a.part + ((size_t) (kvh * G + g) * a.max_splits + split) * (HD + 2);
        if (c8 == 0) {
            pr[0] = sm[g];
            pr[1] = sl[g];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) pr[2 + 8 * c8 + e] = acc[g][e];
    }
}

// grid n_head, min(hd, 512) threads: out[h] = sum_s e^(m_s - M) acc_s / sum_s e^(m_s - M) l_s
template <int HD>
__global__ void combine_kernel(const float* __restrict__ part, int nsplit, int max_splits, float* __restrict__ out) {
    const int h = blockIdx.x;
    const float* pr = part + (size_t) h * max_splits * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, pr[(size_t) s * (HD + 2)]);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float L = 0.0f, A = 0.0f;
        for (int s = 0; s < nsplit; ++s) {
            const float* r = pr + (size_t) s * (HD + 2);
            const float f = __expf(r[0] - M);
            L += r[1] * f;
            A += r[2 + d] * f;
        }
        out[(size_t) h * HD + d] = A / L;
    }
}

template <int HD, int G>
bool launch(const Args& a, int64_t lo, int per, int ns, cudaStream_t s) {
    if constexpr (HD * G > 4096) {   // (q and the scores in LDS: 32 KB each at the most)
        (void) a, (void) lo, (void) per, (void) ns, (void) s;
        return false;
    } else {
        if (a.kv == 2) decode_kernel<HD, G, true><<<dim3((unsigned) a.n_kv, (unsigned) ns), kThreads, 0, s>>>(a, lo, per, ns);
        else decode_kernel<HD, G, false><<<dim3((unsigned) a.n_kv, (unsigned) ns), kThreads, 0, s>>>(a, lo, per, ns);
        return true;
    }
}
template <int HD>
bool launch_g(const Args& a, int G, int64_t lo, int per, int ns, cudaStream_t s) {
    switch (G) {
        case 1: return launch<HD, 1>(a, lo, per, ns, s);
        case 2: return launch<HD, 2>(a, lo, per, ns, s);
        case 4: return launch<HD, 4>(a, lo, per, ns, s);
        case 8: return launch<HD, 8>(a, lo, per, ns, s);
        case 16: return launch<HD, 16>(a, lo, per, ns, s);
        default: return false;
    }
}

}  // namespace

size_t part_floats(int n_head, int hd, int max_splits) { return (size_t) n_head * std::max(max_splits, 1) * (size_t) (hd + 2); }

bool attend(const Args& a, int ncu, cudaStream_t s) {
    const int G = a.n_kv > 0 ? a.n_head / a.n_kv : 0;
    if (G * a.n_kv != a.n_head || a.p < 0) { g_errors.fetch_add(1); return false; }
    const int64_t lo = a.window > 0 ? std::max<int64_t>(0, a.p - a.window + 1) : 0;
    const int64_t n = a.p - lo + 1;
    // the splits: the blocks fill the GPU twice over, a split up to kMaxSplitKeys keys, no more than max_splits
    const int64_t want = std::max<int64_t>(1, (2 * (int64_t) std::max(ncu, 1) + a.n_kv - 1) / a.n_kv);
    int per = (int) std::min<int64_t>(kMaxSplitKeys, std::max<int64_t>(32, (n + want - 1) / want));
    per = (per + 31) / 32 * 32;
    if (per > kMaxSplitKeys) per = kMaxSplitKeys;
    int ns = (int) ((n + per - 1) / per);
    if (ns > a.max_splits) {   // (a small part buffer: longer splits do not fit LDS)
        g_errors.fetch_add(1);
        std::fprintf(stderr, "gqa_decode: %lld keys need %d splits (%d allowed)\n", (long long) n, ns, a.max_splits);
        return false;
    }
    bool ok = false;
    switch (a.hd) {
        case 128: ok = launch_g<128>(a, G, lo, per, ns, s); break;
        case 256: ok = launch_g<256>(a, G, lo, per, ns, s); break;
        case 512: ok = launch_g<512>(a, G, lo, per, ns, s); break;
        default: break;
    }
    if (!ok) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "gqa_decode: head_dim %d / G %d not served\n", a.hd, G);
        return false;
    }
    if (!check("decode")) return false;
    if (ns > 1) {
        const unsigned th = (unsigned) std::min(a.hd, 512);
        if (a.hd == 128) combine_kernel<128><<<a.n_head, th, 0, s>>>(a.part, ns, a.max_splits, a.out);
        else if (a.hd == 256) combine_kernel<256><<<a.n_head, th, 0, s>>>(a.part, ns, a.max_splits, a.out);
        else combine_kernel<512><<<a.n_head, th, 0, s>>>(a.part, ns, a.max_splits, a.out);
        if (!check("combine")) return false;
    }
    return true;
}

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }

}  // namespace strata::kernels::gqad
