// include/strata/kernels/gqa_prompt_w12.cuh - A39 / A27: a prompt's GQA attention on gfx12 WMMA, as a part (device
// code; include from a .cu).  Head dim 128, a ring KV cache read through the model's Kv policy, the model's score
// term through its Bias policy, a causal mask with an optional window, a per-query sink logit, and key splits whose
// part rows (m, l, acc[128]) a combine kernel merges.
//
// Block (b, KV head, split): G MT waves, tokens 16 MT b .. + 16 MT - 1 of the KV head's G q heads; wave w: q head
// w % G, tokens 16 (w / G) .. + 15.  64-key tiles: K row-major and V transposed (dims x keys) in LDS, both read as
// WMMA A operands at the lane's 16-byte offset.
//   S^T = K Q^T     (4 key blocks x 8 dim steps): lane pair (l, l ^ 16) holds token l % 16's 64 scores, 32 each
//   bias, mask, an online softmax over the lane pair (the max a shuffle with l ^ 16, the sums kept per lane)
//   O^T += V^T P^T  (8 dim blocks x 4 key blocks): P^T straight from the scores' registers (FP16); lane l holds
//                   token l % 16's dims 16 db + 8 (l / 16) .. + 7, so the online step's rescale is one scalar a lane
// q is scaled then rounded to FP16 and P is rounded to FP16 (the sums of the rounded P are the row's sum), F32 sums -
// the CUDA tensor-core kernel's precision; the order of the sums is another.
//
// Kv policy:   uint4 k8(int j, int c) const / v8(int j, int c) const - key j's dims 8 c .. + 7 as 8 FP16
// Bias policy: void init(int t, int h)  - the lane's token row t (clamped to the block), q head h
//              bool tile(int dmin) const - any bias for a distance >= dmin (the tile's least, over the wave's tokens)
//              float at(int d) const     - the bias at distance d (0 <= d; the policy checks its own extent)
#pragma once

#include "strata/kernels/hip_wmma12.hpp"

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)

#include <cstdint>

namespace strata::kernels::w12 {

constexpr int kGpD = 128;           // head dim
constexpr int kGpBK = 64;           // keys a tile
constexpr int kGpKs = kGpD + 8;     // K's LDS row (halves): 272 bytes
constexpr int kGpVs = kGpBK + 8;    // V^T's LDS row (halves): 144 bytes
constexpr int kGpPart = kGpD + 2;   // a part row: m, l, acc[128]
constexpr int kGpLds = (kGpBK * kGpKs + kGpD * kGpVs) * 2;   // bytes

struct GpArgs {
    const float* q;
    int64_t qs;
    const float* sink;   // [T][ss] (q head h at sink[t ss + h])
    int64_t ss;
    int H, Hkv;
    int64_t p0;
    int T, window;
    float scale;
    float* part;   // splits > 1: [T][H][max_splits][kGpPart]
    int max_splits;
    float* out;
    int64_t os;
};

template <int G, int MT, class Kv, class Bias, bool QS = false>
__device__ __forceinline__ void gqa_prompt(const GpArgs& a, const Kv& kv, Bias bias, _Float16* sK, _Float16* sV) {
    constexpr int NW = G * MT, BQ = 16 * MT, NT = NW * 32;
    const int kvh = blockIdx.y, split = blockIdx.z, nsplit = gridDim.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, hi = lane >> 4, n = lane & 15;
    const int g = warp % G, mt = warp / G, h = kvh * G + g;
    const int tf = blockIdx.x * BQ, tl = min(a.T, tf + BQ) - 1;
    const int pf = (int) a.p0 + tf, pl = (int) a.p0 + tl;
    const int window = a.window;
    const int lo = window > 0 ? max(pf - window + 1, 0) : 0;
    const int ntile = (pl - lo + kGpBK) / kGpBK;
    const int per = (ntile + nsplit - 1) / nsplit;
    const int i0 = split * per, i1 = min(ntile, i0 + per);
    const int wt = tf + mt * 16;
    const bool wact = wt <= tl;
    const int wp0 = (int) a.p0 + wt, wp1 = (int) a.p0 + min(wt + 15, tl);
    const int t = wt + n, tc = min(t, tl);   // the lane's token (tc: clamped for the loads)
    const int pt = (int) a.p0 + t;
    // QS: q as FP16 + its remainder (x 2^11 into FP16's normal range), a second WMMA a step - about F32's q
    h8 qf[8], ql[8];
    {
        const float* qr = a.q + (int64_t) tc * a.qs + (size_t) h * kGpD + 8 * hi;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const float4 x0 = *reinterpret_cast<const float4*>(qr + 16 * ks);
            const float4 x1 = *reinterpret_cast<const float4*>(qr + 16 * ks + 4);
            const float x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = x[e] * a.scale;
                qf[ks][e] = (_Float16) v;
                ql[ks][e] = QS ? (_Float16) ((v - (float) qf[ks][e]) * 2048.0f) : (_Float16) 0.0f;
            }
        }
    }
    bias.init(tc, h);
    f8 o[8], ol[QS ? 8 : 1];   // (QS: ol, P's remainders' products x 2^11)
#pragma unroll
    for (int db = 0; db < 8; ++db) o[db] = zero8();
#pragma unroll
    for (int db = 0; db < (QS ? 8 : 1); ++db) ol[db] = zero8();
    float m = -INFINITY, l = 0.0f;
    for (int it = i0; it < i1; ++it) {
        const int j0 = lo + it * kGpBK, j1 = j0 + kGpBK - 1;
        __syncthreads();   // the last tile's reads done
        for (int i = threadIdx.x; i < kGpBK * 16; i += NT) {
            const int key = i >> 4, c = i & 15, j = j0 + key;
            const uint4 v = j <= pl ? kv.k8(j, c) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sK + key * kGpKs + c * 8) = v;
        }
        for (int i = threadIdx.x; i < kGpBK / 2 * 16; i += NT) {   // a key pair's 8 dims, transposed as half pairs
            const int k2 = 2 * (i >> 4), c = i & 15, j = j0 + k2;
            const uint4 v0 = j <= pl ? kv.v8(j, c) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v1 = j + 1 <= pl ? kv.v8(j + 1, c) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w}, w1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                *reinterpret_cast<uint32_t*>(sV + (c * 8 + 2 * e) * kGpVs + k2) = (w0[e] & 0xffffu) | (w1[e] << 16);
                *reinterpret_cast<uint32_t*>(sV + (c * 8 + 2 * e + 1) * kGpVs + k2) = (w0[e] >> 16) | (w1[e] & 0xffff0000u);
            }
        }
        __syncthreads();
        // the wave's keys: wp1 at the most, wp0 - window + 1 at the least
        if (!(wact && j0 <= wp1 && (window <= 0 || j1 >= wp0 - window + 1))) continue;
        f8 s[4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            s[kb] = zero8();
            const _Float16* kr = sK + (16 * kb + n) * kGpKs + 8 * hi;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) s[kb] = mma(*reinterpret_cast<const h8*>(kr + 16 * ks), qf[ks], s[kb]);
            if (QS) {
                f8 sl = zero8();
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) sl = mma(*reinterpret_cast<const h8*>(kr + 16 * ks), ql[ks], sl);
                s[kb] += sl * (1.0f / 2048.0f);
            }
        }
        // the bias, the mask (causal, the window) unless every key is visible to every token of the wave
        const bool all = j1 <= wp0 && (window <= 0 || j0 >= wp1 - window + 1);
        const bool bt = bias.tile(wp0 - j1);
        float x = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = j0 + 16 * kb + 8 * hi + i;
                float v = s[kb][i];
                if (!all && (j > pt || (window > 0 && j <= pt - window))) v = -INFINITY;
                else if (bt) v += bias.at(pt - j);
                s[kb][i] = v;
                x = fmaxf(x, v);
            }
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
        const float nm = fmaxf(m, x);
        const float u = nm == -INFINITY ? 0.0f : nm;
        const float f = QS ? expf(m - u) : __expf(m - u);   // (QS: the accurate exp, as attn_part_kernel)
        m = nm;
        // QS: P as FP16 + its remainder too (a second P V), the row's sum of the F32 weights - about F32 throughout
        h8 p[4], pl[QS ? 4 : 1];
        float ls = 0.0f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float ef = QS ? expf(s[kb][i] - u) : __expf(s[kb][i] - u);
                const _Float16 e = (_Float16) ef;
                p[kb][i] = e;
                if (QS) {
                    pl[kb][i] = (_Float16) ((ef - (float) e) * 2048.0f);
                    ls += ef;
                } else {
                    ls += (float) e;   // (the sums of the FP16 weights P V multiplies)
                }
            }
        l = l * f + ls;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            o[db] *= f;
            const _Float16* vr = sV + (16 * db + n) * kGpVs + 8 * hi;
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) o[db] = mma(*reinterpret_cast<const h8*>(vr + 16 * kb), p[kb], o[db]);
            if (QS) {
                ol[db] *= f;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) ol[db] = mma(*reinterpret_cast<const h8*>(vr + 16 * kb), pl[kb], ol[db]);
            }
        }
    }
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    if (QS)
#pragma unroll
        for (int db = 0; db < 8; ++db) o[db] += ol[db] * (1.0f / 2048.0f);
    if (!wact || t > tl) return;
    if (nsplit == 1) {
        const float sk = a.sink[(int64_t) t * a.ss + h];
        const float M = fmaxf(m, sk);
        const float f = m == -INFINITY ? 0.0f : expf(m - M);
        const float inv = f / (l * f + expf(sk - M));
        float* orow = a.out + (int64_t) t * a.os + (size_t) h * kGpD + 8 * hi;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            *reinterpret_cast<float4*>(orow + 16 * db) =
                make_float4(o[db][0] * inv, o[db][1] * inv, o[db][2] * inv, o[db][3] * inv);
            *reinterpret_cast<float4*>(orow + 16 * db + 4) =
                make_float4(o[db][4] * inv, o[db][5] * inv, o[db][6] * inv, o[db][7] * inv);
        }
    } else {
        float* pr = a.part + (((size_t) t * a.H + h) * a.max_splits + split) * kGpPart;
        if (hi == 0) {
            pr[0] = m;
            pr[1] = l;
        }
#pragma unroll
        for (int db = 0; db < 8; ++db)
#pragma unroll
            for (int i = 0; i < 8; ++i) pr[2 + 16 * db + 8 * hi + i] = o[db][i];
    }
}

}  // namespace strata::kernels::w12

#endif
