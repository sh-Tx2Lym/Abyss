// A40: the parts w12::gqa_prompt_d / gqa_prompt_dsplit (a prompt's GQA attention on gfx12 WMMA) at head dim 128, 256
// and 512 (the dim-split form: Gemma 4's full layers), against a
// double-precision CPU reference on a few tokens, and its time.  Synthetic FP16 ring caches, no model, no score term
// (GpNoBias), no sink.  Cases: D 128 G 3 (Inkling's shape), D 256 G 2 window 1024 (Gemma 4's window layers), D 256
// G 8 no window (a full-attention layer of head dim 256).  The ring wraps: a window case's ring is window + T rows.
// A40: the window cases also with an image run (GpArgs::qhi: its rows see the whole run).
// Usage: hip_gqa_prompt_w12_bench [reps=20] [p0=3000] [T=512]
#include <hip/hip_runtime.h>

#include "strata/kernels/gqa_prompt_w12.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace w12 = strata::kernels::w12;

#define CK(call)                                                                                                     \
    do {                                                                                                             \
        const hipError_t e_ = (call);                                                                                \
        if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); }      \
    } while (0)

static uint16_t f2h(float f) {   // round to nearest even FP16 (normal values; tiny ones flush to zero)
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    const uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) sign;
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rest = m & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
static float h2f(uint16_t u) {
    const uint32_t e = (u >> 10) & 0x1f, m = u & 0x3ff;
    const uint32_t x = ((uint32_t) (u & 0x8000u) << 16) | (e == 0 ? 0u : ((e - 15 + 127) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

template <int D>
struct RingKv {
    const uint16_t* kc;
    const uint16_t* vc;
    int ring, Hkv, kvh;
    __device__ __forceinline__ uint4 row8(const uint16_t* c, int j, int ci) const {
        return *reinterpret_cast<const uint4*>(c + ((size_t) (j % ring) * Hkv + kvh) * D + ci * 8);
    }
    __device__ __forceinline__ uint4 k8(int j, int c) const { return row8(kc, j, c); }
    __device__ __forceinline__ uint4 v8(int j, int c) const { return row8(vc, j, c); }
};

template <int D, int BK, int G, int MT>
__global__ void __launch_bounds__(G * MT * 32) bench_kernel(w12::GpArgs a, RingKv<D> kv) {
    using Sh = w12::GpShape<D, BK>;
    __shared__ __align__(16) _Float16 sK[BK * Sh::kKs];
    __shared__ __align__(16) _Float16 sV[D * Sh::kVs];
    RingKv<D> k = kv;
    k.kvh = (int) blockIdx.y;
    w12::gqa_prompt_d<D, BK, G, MT, RingKv<D>, w12::GpNoBias, false, false>(a, k, w12::GpNoBias{}, sK, sV);
}

// the dim-split form (A40): a wave pair a head's rows, 16-key tiles
template <int D, int G, int MT>
__global__ void __launch_bounds__(2 * G * MT * 32) bench_kernel_ds(w12::GpArgs a, RingKv<D> kv) {
    constexpr int BK = 16;
    using Sh = w12::GpShape<D, BK>;
    __shared__ __align__(16) _Float16 sK[BK * Sh::kKs];
    __shared__ __align__(16) _Float16 sV[D * Sh::kVs];
    __shared__ __align__(16) float sX[2 * G * MT * (BK / 16) * 256];
    RingKv<D> k = kv;
    k.kvh = (int) blockIdx.y;
    w12::gqa_prompt_dsplit<D, BK, G, MT, RingKv<D>, w12::GpNoBias, false>(a, k, w12::GpNoBias{}, sK, sV, sX);
}

template <int D, int G, int MT, bool DS = false>
static void run(const char* name, int Hkv, int64_t p0, int T, int window, int reps, int ncu, int ia = -1, int ib = -1) {
    constexpr int BK = DS ? 16 : w12::gp_bk<D>();
    using Sh = w12::GpShape<D, BK>;
    const int H = G * Hkv;
    const int64_t n = p0 + T;
    const int ring = window > 0 ? window + T : (int) n;
    std::mt19937 rng(1234 + D + G);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // K and V for every position (the ring keeps the last `ring`), q for the T new tokens
    std::vector<uint16_t> kh((size_t) n * Hkv * D), vh(kh.size());
    for (auto& x : kh) x = f2h(nd(rng));
    for (auto& x : vh) x = f2h(nd(rng));
    std::vector<uint16_t> kr((size_t) ring * Hkv * D), vr(kr.size());
    for (int64_t j = 0; j < n; ++j)
        for (int i = 0; i < Hkv * D; ++i) {
            kr[(size_t) (j % ring) * Hkv * D + i] = kh[(size_t) j * Hkv * D + i];
            vr[(size_t) (j % ring) * Hkv * D + i] = vh[(size_t) j * Hkv * D + i];
        }
    std::vector<float> qh((size_t) T * H * D);
    for (auto& x : qh) x = nd(rng);
    const float scale = 1.0f / std::sqrt((float) D);

    uint16_t *dk, *dv;
    float *dq, *dout, *dpart;
    const int max_splits = 16;
    CK(hipMalloc(&dk, kr.size() * 2));
    CK(hipMalloc(&dv, vr.size() * 2));
    CK(hipMalloc(&dq, qh.size() * 4));
    CK(hipMalloc(&dout, qh.size() * 4));
    CK(hipMalloc(&dpart, (size_t) T * H * max_splits * Sh::kPart * 4));
    CK(hipMemcpy(dk, kr.data(), kr.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dv, vr.data(), vr.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dq, qh.data(), qh.size() * 4, hipMemcpyHostToDevice));
    // A40: an image run [ia, ib) of the T rows sees the whole run (GpArgs::qhi), the other rows themselves
    std::vector<int> qhi((size_t) T);
    for (int t = 0; t < T; ++t) qhi[(size_t) t] = (int) p0 + ((t >= ia && t < ib) ? ib - 1 : t);
    int* dqhi = nullptr;
    if (ia >= 0) {
        CK(hipMalloc(&dqhi, (size_t) T * 4));
        CK(hipMemcpy(dqhi, qhi.data(), (size_t) T * 4, hipMemcpyHostToDevice));
    }

    // the splits as Inkling's attn_prompt picks them: the blocks fill the GPU twice, a split 4 tiles at the least
    const int BQ = 16 * MT, nb = (T + BQ - 1) / BQ;
    const int64_t span = window > 0 ? std::min<int64_t>(n, (int64_t) window + BQ) : n;
    const int64_t tiles = (span + BK - 1) / BK;
    const int64_t want = ((int64_t) 2 * ncu + (int64_t) nb * Hkv - 1) / ((int64_t) nb * Hkv);
    const int ns = (int) std::max<int64_t>(1, std::min<int64_t>({(int64_t) max_splits, want, tiles / 4}));
    const dim3 grid((unsigned) nb, (unsigned) Hkv, (unsigned) ns);
    const w12::GpArgs a{dq, (int64_t) H * D, nullptr, 0, H, Hkv, p0, T, window, scale, dpart, max_splits, dout,
                        (int64_t) H * D, dqhi};
    const RingKv<D> kv{dk, dv, ring, Hkv, 0};
    auto launch = [&] {
        if constexpr (DS) bench_kernel_ds<D, G, MT><<<grid, 2 * G * MT * 32>>>(a, kv);
        else bench_kernel<D, BK, G, MT><<<grid, G * MT * 32>>>(a, kv);
        if (ns > 1) w12::gqa_combine_kernel<D><<<dim3((unsigned) H, (unsigned) T), D>>>(dpart, ns, max_splits, nullptr, 0, H, dout, (int64_t) H * D);
    };
    launch();
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    std::vector<float> out(qh.size());
    CK(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost));

    // the reference: a few tokens (the first, the last, some between), every head
    double max_err = 0.0, max_ref = 0.0;
    std::vector<int> picks = {0, 1, 15, 16, T / 3, T / 2, T - 17, T - 1};
    if (ia >= 0) for (int t : {ia - 1, ia, ia + 1, ia + 17, (ia + ib) / 2, ib - 2, ib - 1, ib, ib + 1}) picks.push_back(t);
    for (int t : picks) {
        if (t < 0 || t >= T) continue;
        const int64_t pt = p0 + t, ph = qhi[(size_t) t];
        const int64_t lo = window > 0 ? std::max<int64_t>(0, pt - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kvh = h / G;
            std::vector<double> sc((size_t) (ph - lo + 1));
            double mx = -1e300;
            for (int64_t j = lo; j <= ph; ++j) {
                double s = 0.0;
                for (int d = 0; d < D; ++d)
                    s += (double) qh[((size_t) t * H + h) * D + d] * scale * h2f(kh[((size_t) j * Hkv + kvh) * D + d]);
                sc[(size_t) (j - lo)] = s;
                mx = std::max(mx, s);
            }
            double l = 0.0;
            for (auto& s : sc) l += (s = std::exp(s - mx));
            for (int d = 0; d < D; ++d) {
                double o = 0.0;
                for (int64_t j = lo; j <= ph; ++j) o += sc[(size_t) (j - lo)] * h2f(vh[((size_t) j * Hkv + kvh) * D + d]);
                o /= l;
                max_ref = std::max(max_ref, std::fabs(o));
                max_err = std::max(max_err, std::fabs(o - (double) out[((size_t) t * H + h) * D + d]));
            }
        }
    }
    bool finite = true;
    for (float x : out) finite = finite && std::isfinite(x);

    for (int i = 0; i < 3; ++i) launch();
    CK(hipDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) launch();
    CK(hipDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    std::printf("%-28s D %3d BK %2d G %d MT %d H %2d Hkv %d p0 %lld T %d window %4d splits %2d | max err %.2e (max |o| %.2f)%s"
                " | %.3f ms  %.0f tok/s a layer\n",
                name, D, BK, G, MT, H, Hkv, (long long) p0, T, window, ns, max_err, max_ref, finite ? "" : " NON-FINITE",
                ms, T / (ms / 1000.0));
    CK(hipFree(dk));
    CK(hipFree(dv));
    CK(hipFree(dq));
    CK(hipFree(dout));
    CK(hipFree(dpart));
    if (dqhi != nullptr) CK(hipFree(dqhi));
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    const int64_t p0 = argc > 2 ? std::atoll(argv[2]) : 3000;
    const int T = argc > 3 ? std::atoi(argv[3]) : 512;
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s (%s), %d CUs\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    run<128, 3, 8>("Inkling shape", 2, p0, T, 0, reps, prop.multiProcessorCount);
    run<256, 2, 4>("Gemma 4 window layer", 8, p0, T, 1024, reps, prop.multiProcessorCount);
    // A40: an image run's rows see the whole run (in the middle, from row 0, to the last row; a long one)
    run<256, 2, 4>("Gemma 4 window, image mid", 8, p0, T, 1024, reps, prop.multiProcessorCount, T / 4 + 3, T / 4 + 3 + 280);
    run<256, 2, 4>("Gemma 4 window, image at 0", 8, p0, T, 1024, reps, prop.multiProcessorCount, 0, std::min(T, 70));
    run<256, 2, 4>("Gemma 4 window, image to end", 8, p0, T, 1024, reps, prop.multiProcessorCount, T - 141, T);
    run<256, 2, 4>("Gemma 4 window, image 1120", 8, p0, 2048, 1024, reps, prop.multiProcessorCount, 500, 1620);
    run<256, 8, 1>("full layer, head dim 256", 2, p0, T, 0, reps, prop.multiProcessorCount);
    run<256, 2, 4, true>("dim-split, Gemma window", 8, p0, T, 1024, reps, prop.multiProcessorCount);
    run<512, 8, 1, true>("dim-split, Gemma 4 full layer", 2, p0, T, 0, reps, prop.multiProcessorCount);
    return 0;
}
