// include/strata/kernels/gqa_prompt_w12.cuh - A39 / A27 / A40: a prompt's GQA attention on gfx12 WMMA, as a part
// (device code; include from a .cu).  Head dim D (128 or 256: gqa_prompt_d<D, BK, ...>; gqa_prompt<...> is D 128 with
// 64-key tiles, Inkling's), a ring KV cache read through the model's Kv policy, the model's score term through its
// Bias policy (GpNoBias: none), a causal mask with an optional window, an optional per-query sink logit (SINK), and
// key splits whose part rows (m, l, acc[D]) gqa_combine_kernel<D> merges.
//
// Block (b, KV head, split): G MT waves, tokens 16 MT b .. + 16 MT - 1 of the KV head's G q heads; wave w: q head
// w % G, tokens 16 (w / G) .. + 15.  BK-key tiles (64 at D 128; 32 at D 256 keeps LDS at 37 KB): K row-major and V
// transposed (dims x keys) in LDS, both read as WMMA A operands at the lane's 16-byte offset.
//   S^T = K Q^T     (BK / 16 key blocks x D / 16 dim steps): lane pair (l, l ^ 16) holds token l % 16's BK scores
//   bias, mask, an online softmax over the lane pair (the max a shuffle with l ^ 16, the sums kept per lane)
//   O^T += V^T P^T  (D / 16 dim blocks x BK / 16 key blocks): P^T straight from the scores' registers (FP16); lane l
//                   holds token l % 16's dims 16 db + 8 (l / 16) .. + 7, so the online step's rescale is one scalar a lane
// q is scaled then rounded to FP16 and P is rounded to FP16 (the sums of the rounded P are the row's sum), F32 sums -
// the CUDA tensor-core kernel's precision; the order of the sums is another.
//
// Kv policy:   uint4 k8(int j, int c) const / v8(int j, int c) const - key j's dims 8 c .. + 7 as 8 FP16 (c < D / 8)
// Bias policy: void init(int t, int h)  - the lane's token row t (clamped to the block), q head h
//              bool tile(int dmin) const - any bias for a distance >= dmin (the tile's least, over the wave's tokens)
//              float at(int d) const     - the bias at distance d (0 <= d; the policy checks its own extent)
#pragma once

#include "strata/kernels/hip_wmma12.hpp"

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)

#include <cstdint>

namespace strata::kernels::w12 {

// a head dim and key tile's LDS layout
template <int D, int BK>
struct GpShape {
    static_assert(D % 16 == 0 && BK % 16 == 0, "D and BK: multiples of 16");
    static constexpr int kD = D;            // head dim
    static constexpr int kBK = BK;          // keys a tile
    static constexpr int kKs = D + 8;       // K's LDS row (halves; D 128: 272 bytes)
    static constexpr int kVs = BK + 8;      // V^T's LDS row (halves; BK 64: 144 bytes)
    static constexpr int kPart = D + 2;     // a part row: m, l, acc[D]
    static constexpr int kLds = (BK * kKs + D * kVs) * 2;   // bytes
    static constexpr int kDS = D / 16;      // dim steps (S) / dim blocks (O)
    static constexpr int kKB = BK / 16;     // key blocks
    static constexpr int kC = D / 8;        // 16-byte chunks a row
};
// the key tile a head dim takes by default: 64 keys at D 128 (A27's), 32 above (LDS under 64 KB)
template <int D> constexpr int gp_bk() { return D <= 128 ? 64 : 32; }

using Gp128 = GpShape<128, 64>;     // Inkling's (the names below)
constexpr int kGpD = Gp128::kD;
constexpr int kGpBK = Gp128::kBK;
constexpr int kGpKs = Gp128::kKs;
constexpr int kGpVs = Gp128::kVs;
constexpr int kGpPart = Gp128::kPart;
constexpr int kGpLds = Gp128::kLds;

// no score term
struct GpNoBias {
    __device__ __forceinline__ void init(int, int) {}
    __device__ __forceinline__ bool tile(int) const { return false; }
    __device__ __forceinline__ float at(int) const { return 0.0f; }
};

struct GpArgs {
    const float* q;
    int64_t qs;
    const float* sink;   // [T][ss] (q head h at sink[t ss + h]); gqa_prompt_d<..., SINK false> does not read it
    int64_t ss;
    int H, Hkv;
    int64_t p0;
    int T, window;
    float scale;
    float* part;   // splits > 1: [T][H][max_splits][kGpPart]
    int max_splits;
    float* out;
    int64_t os;
    // A40 (gqa_prompt_d only): nullptr = causal; else [T] - row t's last visible key position (>= p0 + t, never
    // decreasing in t, < p0 + T): Gemma 4's image runs see their whole run on the window layers.  The window's
    // lower end stays the row's own (pt - window + 1)
    const int* qhi = nullptr;
};

// SINK false: no sink logit (a.sink not read; Gemma 4's), true: a.sink's (Inkling's)
template <int D, int BK, int G, int MT, class Kv, class Bias, bool QS = false, bool SINK = true>
__device__ __forceinline__ void gqa_prompt_d(const GpArgs& a, const Kv& kv, Bias bias, _Float16* sK, _Float16* sV) {
    using Sh = GpShape<D, BK>;
    constexpr int NW = G * MT, BQ = 16 * MT, NT = NW * 32;
    constexpr int DS = Sh::kDS, KB = Sh::kKB, C = Sh::kC, Ks = Sh::kKs, Vs = Sh::kVs;
    const int kvh = blockIdx.y, split = blockIdx.z, nsplit = gridDim.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, hi = lane >> 4, n = lane & 15;
    const int g = warp % G, mt = warp / G, h = kvh * G + g;
    const int tf = blockIdx.x * BQ, tl = min(a.T, tf + BQ) - 1;
    const int pf = (int) a.p0 + tf;
    // pl: the block's last key (causal: its last token; qhi: that token's bound - qhi never decreases)
    const int pl = a.qhi != nullptr ? a.qhi[tl] : (int) a.p0 + tl;
    const int window = a.window;
    const int lo = window > 0 ? max(pf - window + 1, 0) : 0;
    const int ntile = (pl - lo + BK) / BK;
    const int per = (ntile + nsplit - 1) / nsplit;
    const int i0 = split * per, i1 = min(ntile, i0 + per);
    const int wt = tf + mt * 16;
    const bool wact = wt <= tl;
    const int wp0 = (int) a.p0 + wt, wp1 = (int) a.p0 + min(wt + 15, tl);
    // the wave's keys' upper ends: kh0 its first token's bound (the least), kh1 its last token's (the most)
    const int kh0 = a.qhi != nullptr ? a.qhi[min(wt, tl)] : wp0, kh1 = a.qhi != nullptr ? a.qhi[min(wt + 15, tl)] : wp1;
    const int t = wt + n, tc = min(t, tl);   // the lane's token (tc: clamped for the loads)
    const int pt = (int) a.p0 + t;
    const int ph = a.qhi != nullptr ? (t <= tl ? a.qhi[t] : pt) : pt;   // the lane's last visible key
    // QS: q as FP16 + its remainder (x 2^11 into FP16's normal range), a second WMMA a step - about F32's q
    h8 qf[DS], ql[QS ? DS : 1];
    {
        const float* qr = a.q + (int64_t) tc * a.qs + (size_t) h * D + 8 * hi;
#pragma unroll
        for (int ks = 0; ks < DS; ++ks) {
            const float4 x0 = *reinterpret_cast<const float4*>(qr + 16 * ks);
            const float4 x1 = *reinterpret_cast<const float4*>(qr + 16 * ks + 4);
            const float x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = x[e] * a.scale;
                qf[ks][e] = (_Float16) v;
                if (QS) ql[ks][e] = (_Float16) ((v - (float) qf[ks][e]) * 2048.0f);
            }
        }
    }
    bias.init(tc, h);
    f8 o[DS], ol[QS ? DS : 1];   // (QS: ol, P's remainders' products x 2^11)
#pragma unroll
    for (int db = 0; db < DS; ++db) o[db] = zero8();
#pragma unroll
    for (int db = 0; db < (QS ? DS : 1); ++db) ol[db] = zero8();
    float m = -INFINITY, l = 0.0f;
    for (int it = i0; it < i1; ++it) {
        const int j0 = lo + it * BK, j1 = j0 + BK - 1;
        __syncthreads();   // the last tile's reads done
        for (int i = threadIdx.x; i < BK * C; i += NT) {
            const int key = i / C, c = i % C, j = j0 + key;
            const uint4 v = j <= pl ? kv.k8(j, c) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sK + key * Ks + c * 8) = v;
        }
        for (int i = threadIdx.x; i < BK / 2 * C; i += NT) {   // a key pair's 8 dims, transposed as half pairs
            const int k2 = 2 * (i / C), c = i % C, j = j0 + k2;
            const uint4 v0 = j <= pl ? kv.v8(j, c) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v1 = j + 1 <= pl ? kv.v8(j + 1, c) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w}, w1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                *reinterpret_cast<uint32_t*>(sV + (c * 8 + 2 * e) * Vs + k2) = (w0[e] & 0xffffu) | (w1[e] << 16);
                *reinterpret_cast<uint32_t*>(sV + (c * 8 + 2 * e + 1) * Vs + k2) = (w0[e] >> 16) | (w1[e] & 0xffff0000u);
            }
        }
        __syncthreads();
        // the wave's keys: kh1 at the most (causal: wp1), wp0 - window + 1 at the least
        if (!(wact && j0 <= kh1 && (window <= 0 || j1 >= wp0 - window + 1))) continue;
        f8 s[KB];
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            s[kb] = zero8();
            const _Float16* kr = sK + (16 * kb + n) * Ks + 8 * hi;
#pragma unroll
            for (int ks = 0; ks < DS; ++ks) s[kb] = mma(*reinterpret_cast<const h8*>(kr + 16 * ks), qf[ks], s[kb]);
            if (QS) {
                f8 sl = zero8();
#pragma unroll
                for (int ks = 0; ks < DS; ++ks) sl = mma(*reinterpret_cast<const h8*>(kr + 16 * ks), ql[ks], sl);
                s[kb] += sl * (1.0f / 2048.0f);
            }
        }
        // the bias, the mask (causal, the window) unless every key is visible to every token of the wave
        // (qhi: a key past the row is an image run's - no bias there, the policies take distances >= 0)
        const bool all = j1 <= kh0 && (window <= 0 || j0 >= wp1 - window + 1);
        const bool bt = bias.tile(wp0 - j1);
        float x = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = j0 + 16 * kb + 8 * hi + i;
                float v = s[kb][i];
                if (!all && (j > ph || (window > 0 && j <= pt - window))) v = -INFINITY;
                else if (bt && j <= pt) v += bias.at(pt - j);
                s[kb][i] = v;
                x = fmaxf(x, v);
            }
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
        const float nm = fmaxf(m, x);
        const float u = nm == -INFINITY ? 0.0f : nm;
        const float f = QS ? expf(m - u) : __expf(m - u);   // (QS: the accurate exp, as attn_part_kernel)
        m = nm;
        // QS: P as FP16 + its remainder too (a second P V), the row's sum of the F32 weights - about F32 throughout
        h8 p[KB], pl[QS ? KB : 1];
        float ls = 0.0f;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb)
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
        for (int db = 0; db < DS; ++db) {
            o[db] *= f;
            const _Float16* vr = sV + (16 * db + n) * Vs + 8 * hi;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) o[db] = mma(*reinterpret_cast<const h8*>(vr + 16 * kb), p[kb], o[db]);
            if (QS) {
                ol[db] *= f;
#pragma unroll
                for (int kb = 0; kb < KB; ++kb) ol[db] = mma(*reinterpret_cast<const h8*>(vr + 16 * kb), pl[kb], ol[db]);
            }
        }
    }
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    if (QS)
#pragma unroll
        for (int db = 0; db < DS; ++db) o[db] += ol[db] * (1.0f / 2048.0f);
    if (!wact || t > tl) return;
    if (nsplit == 1) {
        float inv;
        if (SINK) {
            const float sk = a.sink[(int64_t) t * a.ss + h];
            const float M = fmaxf(m, sk);
            const float f = m == -INFINITY ? 0.0f : expf(m - M);
            inv = f / (l * f + expf(sk - M));
        } else {
            inv = 1.0f / l;   // (causal: a token sees itself, l > 0)
        }
        float* orow = a.out + (int64_t) t * a.os + (size_t) h * D + 8 * hi;
#pragma unroll
        for (int db = 0; db < DS; ++db) {
            *reinterpret_cast<float4*>(orow + 16 * db) =
                make_float4(o[db][0] * inv, o[db][1] * inv, o[db][2] * inv, o[db][3] * inv);
            *reinterpret_cast<float4*>(orow + 16 * db + 4) =
                make_float4(o[db][4] * inv, o[db][5] * inv, o[db][6] * inv, o[db][7] * inv);
        }
    } else {
        float* pr = a.part + (((size_t) t * a.H + h) * a.max_splits + split) * Sh::kPart;
        if (hi == 0) {
            pr[0] = m;
            pr[1] = l;
        }
#pragma unroll
        for (int db = 0; db < DS; ++db)
#pragma unroll
            for (int i = 0; i < 8; ++i) pr[2 + 16 * db + 8 * hi + i] = o[db][i];
    }
}

// The dim-split form (A40): a head's rows taken by a wave pair, each wave half the head dim (D 512 - Gemma 4's full
// layers - does not fit one wave's registers: q 128 + O 256 VGPRs).  Block (b, KV head, split): 2 G MT waves; wave w:
// dim half w & 1, q head (w >> 1) % G, tokens 16 ((w >> 1) / G) .. + 15.  A key tile: each wave its half's S^T = K Q^T
// into LDS (sX), then both read the pair's two halves and add them in one order (the same scores, the same bits on
// both), the mask and the online softmax as gqa_prompt_d on both, and each wave O^T += V^T P^T over its half's dims.
// LDS: sK [BK][D + 8], sV [D][BK + 8] halves, sX [2 G MT][BK / 16][256] floats (gp_dsplit_lds).
template <int D, int BK, int NW>
constexpr int gp_dsplit_lds() { return (BK * (D + 8) + D * (BK + 8)) * 2 + NW * (BK / 16) * 256 * 4; }

template <int D, int BK, int G, int MT, class Kv, class Bias, bool SINK = true>
__device__ __forceinline__ void gqa_prompt_dsplit(const GpArgs& a, const Kv& kv, Bias bias, _Float16* sK, _Float16* sV,
                                                  float* sX) {
    using Sh = GpShape<D, BK>;
    constexpr int DH = D / 2, DSH = DH / 16;
    constexpr int NW = 2 * G * MT, BQ = 16 * MT, NT = NW * 32;
    constexpr int KB = Sh::kKB, C = Sh::kC, Ks = Sh::kKs, Vs = Sh::kVs;
    const int kvh = blockIdx.y, split = blockIdx.z, nsplit = gridDim.z;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, hi = lane >> 4, n = lane & 15;
    const int hf = warp & 1, pw = warp >> 1, g = pw % G, mt = pw / G, h = kvh * G + g, d0 = hf * DH;
    const int tf = blockIdx.x * BQ, tl = min(a.T, tf + BQ) - 1;
    const int pf = (int) a.p0 + tf, pl = (int) a.p0 + tl;
    const int window = a.window;
    const int lo = window > 0 ? max(pf - window + 1, 0) : 0;
    const int ntile = (pl - lo + BK) / BK;
    const int per = (ntile + nsplit - 1) / nsplit;
    const int i0 = split * per, i1 = min(ntile, i0 + per);
    const int wt = tf + mt * 16;
    const bool wact = wt <= tl;
    const int wp0 = (int) a.p0 + wt, wp1 = (int) a.p0 + min(wt + 15, tl);
    const int t = wt + n, tc = min(t, tl);
    const int pt = (int) a.p0 + t;
    h8 qf[DSH];
    {
        const float* qr = a.q + (int64_t) tc * a.qs + (size_t) h * D + d0 + 8 * hi;
#pragma unroll
        for (int ks = 0; ks < DSH; ++ks) {
            const float4 x0 = *reinterpret_cast<const float4*>(qr + 16 * ks);
            const float4 x1 = *reinterpret_cast<const float4*>(qr + 16 * ks + 4);
            const float x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) qf[ks][e] = (_Float16) (x[e] * a.scale);
        }
    }
    bias.init(tc, h);
    f8 o[DSH];
#pragma unroll
    for (int db = 0; db < DSH; ++db) o[db] = zero8();
    float m = -INFINITY, l = 0.0f;
    float* xo = sX + (size_t) warp * KB * 256;            // this wave's half of the scores
    const float* x0p = sX + (size_t) (pw * 2) * KB * 256;  // the pair's dims 0 .. DH - 1, then DH .. D - 1
    const float* x1p = x0p + (size_t) KB * 256;
    for (int it = i0; it < i1; ++it) {
        const int j0 = lo + it * BK, j1 = j0 + BK - 1;
        __syncthreads();   // the last tile's reads done (sK, sV, sX)
        for (int i = threadIdx.x; i < BK * C; i += NT) {
            const int key = i / C, c = i % C, j = j0 + key;
            const uint4 v = j <= pl ? kv.k8(j, c) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sK + key * Ks + c * 8) = v;
        }
        for (int i = threadIdx.x; i < BK / 2 * C; i += NT) {
            const int k2 = 2 * (i / C), c = i % C, j = j0 + k2;
            const uint4 v0 = j <= pl ? kv.v8(j, c) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 v1 = j + 1 <= pl ? kv.v8(j + 1, c) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w}, w1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                *reinterpret_cast<uint32_t*>(sV + (c * 8 + 2 * e) * Vs + k2) = (w0[e] & 0xffffu) | (w1[e] << 16);
                *reinterpret_cast<uint32_t*>(sV + (c * 8 + 2 * e + 1) * Vs + k2) = (w0[e] >> 16) | (w1[e] & 0xffff0000u);
            }
        }
        __syncthreads();
        // (a pair's waves share wact and their tokens: both run the tile or both skip it - the barrier below is everyone's)
        const bool act = wact && j0 <= wp1 && (window <= 0 || j1 >= wp0 - window + 1);
        if (act) {
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                f8 sp = zero8();
                const _Float16* kr = sK + (16 * kb + n) * Ks + d0 + 8 * hi;
#pragma unroll
                for (int ks = 0; ks < DSH; ++ks) sp = mma(*reinterpret_cast<const h8*>(kr + 16 * ks), qf[ks], sp);
#pragma unroll
                for (int i = 0; i < 8; ++i) xo[kb * 256 + lane * 8 + i] = sp[i];
            }
        }
        __syncthreads();   // the pair's halves in sX
        if (!act) continue;
        f8 s[KB];
#pragma unroll
        for (int kb = 0; kb < KB; ++kb)
#pragma unroll
            for (int i = 0; i < 8; ++i) s[kb][i] = x0p[kb * 256 + lane * 8 + i] + x1p[kb * 256 + lane * 8 + i];
        const bool all = j1 <= wp0 && (window <= 0 || j0 >= wp1 - window + 1);
        const bool bt = bias.tile(wp0 - j1);
        float x = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb)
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
        const float f = __expf(m - u);
        m = nm;
        h8 p[KB];
        float ls = 0.0f;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const _Float16 e = (_Float16) __expf(s[kb][i] - u);
                p[kb][i] = e;
                ls += (float) e;
            }
        l = l * f + ls;
#pragma unroll
        for (int db = 0; db < DSH; ++db) {
            o[db] *= f;
            const _Float16* vr = sV + (d0 + 16 * db + n) * Vs + 8 * hi;
#pragma unroll
            for (int kb = 0; kb < KB; ++kb) o[db] = mma(*reinterpret_cast<const h8*>(vr + 16 * kb), p[kb], o[db]);
        }
    }
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    if (!wact || t > tl) return;
    if (nsplit == 1) {
        float inv;
        if (SINK) {
            const float sk = a.sink[(int64_t) t * a.ss + h];
            const float M = fmaxf(m, sk);
            const float ff = m == -INFINITY ? 0.0f : expf(m - M);
            inv = ff / (l * ff + expf(sk - M));
        } else {
            inv = 1.0f / l;
        }
        float* orow = a.out + (int64_t) t * a.os + (size_t) h * D + d0 + 8 * hi;
#pragma unroll
        for (int db = 0; db < DSH; ++db) {
            *reinterpret_cast<float4*>(orow + 16 * db) =
                make_float4(o[db][0] * inv, o[db][1] * inv, o[db][2] * inv, o[db][3] * inv);
            *reinterpret_cast<float4*>(orow + 16 * db + 4) =
                make_float4(o[db][4] * inv, o[db][5] * inv, o[db][6] * inv, o[db][7] * inv);
        }
    } else {
        float* pr = a.part + (((size_t) t * a.H + h) * a.max_splits + split) * Sh::kPart;
        if (hf == 0 && hi == 0) {
            pr[0] = m;
            pr[1] = l;
        }
#pragma unroll
        for (int db = 0; db < DSH; ++db)
#pragma unroll
            for (int i = 0; i < 8; ++i) pr[2 + d0 + 16 * db + 8 * hi + i] = o[db][i];
    }
}

// Inkling's (A27): head dim 128, 64-key tiles
template <int G, int MT, class Kv, class Bias, bool QS = false>
__device__ __forceinline__ void gqa_prompt(const GpArgs& a, const Kv& kv, Bias bias, _Float16* sK, _Float16* sV) {
    gqa_prompt_d<128, 64, G, MT, Kv, Bias, QS>(a, kv, bias, sK, sV);
}

// the key splits' part rows merged: grid (H, T), D threads; out[t][h] = sum_s e^(m_s - M) acc_s / (e^(sink - M) +
// sum_s e^(m_s - M) l_s), M the max over the splits and the sink (sink null: none)
template <int D>
__global__ void __launch_bounds__(D) gqa_combine_kernel(const float* __restrict__ part, int nsplit, int max_splits,
                                                         const float* __restrict__ sink, int64_t ss, int H,
                                                         float* __restrict__ out, int64_t os) {
    constexpr int P = D + 2;
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const float* pr = part + ((size_t) t * H + h) * max_splits * P;
    const float sk = sink != nullptr ? sink[(int64_t) t * ss + h] : -INFINITY;
    float M = sk;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, pr[(size_t) s * P]);
    float L = sink != nullptr ? expf(sk - M) : 0.0f, A = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const float ms = pr[(size_t) s * P];
        if (ms == -INFINITY) continue;
        const float f = expf(ms - M);
        L += pr[(size_t) s * P + 1] * f;
        A += pr[(size_t) s * P + 2 + d] * f;
    }
    out[(int64_t) t * os + (size_t) h * D + d] = A / L;
}

}  // namespace strata::kernels::w12

#endif
