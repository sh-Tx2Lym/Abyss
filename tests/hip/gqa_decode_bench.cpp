// A40: the part gqad::attend (a token's GQA attention, flash-decode) against a double-precision CPU reference and
// gemma4_fast's attend (the token path's before), at Gemma 4's shapes: a window layer (head dim 256, 16 q / 8 KV heads,
// a ring of 1024 rows) and a full layer (head dim 512, 16 / 2) at a few positions.  Synthetic FP16 caches, no model.
// Usage: hip_gqa_decode_bench [reps=50]
#include <hip/hip_runtime.h>

#include "strata/kernels/gemma4_fast.hpp"
#include "strata/kernels/gqa_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gq = strata::kernels::gqad;
namespace gk = strata::kernels::gem4;

#define CK(call)                                                                                                     \
    do {                                                                                                             \
        const hipError_t e_ = (call);                                                                                \
        if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); }      \
    } while (0)

static uint16_t f2h(float f) {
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

static void run(const char* name, int H, int KV, int HD, int64_t p, int window, int reps, int ncu) {
    const int64_t n = window > 0 ? std::min<int64_t>(p + 1, window) : p + 1;
    const int64_t ring = window > 0 ? window : p + 1;
    const int G = H / KV;
    std::mt19937 rng(77 + HD + (int) p);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> kc((size_t) ring * KV * HD), vc(kc.size());
    for (auto& x : kc) x = f2h(nd(rng));
    for (auto& x : vc) x = f2h(nd(rng));
    std::vector<float> q((size_t) H * HD);
    for (auto& x : q) x = nd(rng);
    const float scale = 1.0f / std::sqrt((float) HD);
    uint16_t *dk, *dv;
    float *dq, *dout, *dold, *dpart, *datt;
    const int max_splits = 256;
    const size_t att_floats = gk::attend_floats(H, HD, n);
    CK(hipMalloc(&dk, kc.size() * 2));
    CK(hipMalloc(&dv, vc.size() * 2));
    CK(hipMalloc(&dq, q.size() * 4));
    CK(hipMalloc(&dout, q.size() * 4));
    CK(hipMalloc(&dold, q.size() * 4));
    CK(hipMalloc(&dpart, gq::part_floats(H, HD, max_splits) * 4));
    CK(hipMalloc(&datt, att_floats * 4));
    CK(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dv, vc.data(), vc.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    const gq::Args a{dq, dk, dv, ring, H, KV, HD, p, window, scale, dpart, max_splits, dout};
    if (!gq::attend(a, ncu, nullptr)) { std::printf("%s: not served\n", name); std::exit(1); }
    // the old kernel reads the first n rows (a full ring holds the window's positions in another order)
    gk::attend(dq, dk, dv, n, H, KV, HD, scale, datt, dold, nullptr);
    CK(hipDeviceSynchronize());
    std::vector<float> out(q.size()), old(q.size());
    CK(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(old.data(), dold, old.size() * 4, hipMemcpyDeviceToHost));
    double err = 0.0, err_old = 0.0, mx = 0.0;
    for (int h = 0; h < H; ++h) {
        const int g = h / G;
        std::vector<double> sc((size_t) n);
        double m = -1e300;
        for (int64_t r = 0; r < n; ++r) {
            double s = 0.0;
            for (int d = 0; d < HD; ++d) s += (double) q[(size_t) h * HD + d] * scale * h2f(kc[((size_t) r * KV + g) * HD + d]);
            sc[(size_t) r] = s;
            m = std::max(m, s);
        }
        double l = 0.0;
        for (auto& s : sc) l += (s = std::exp(s - m));
        for (int d = 0; d < HD; ++d) {
            double o = 0.0;
            for (int64_t r = 0; r < n; ++r) o += sc[(size_t) r] * h2f(vc[((size_t) r * KV + g) * HD + d]);
            o /= l;
            mx = std::max(mx, std::fabs(o));
            err = std::max(err, std::fabs(o - out[(size_t) h * HD + d]));
            err_old = std::max(err_old, std::fabs(o - old[(size_t) h * HD + d]));
        }
    }
    const auto time = [&](auto f) {
        for (int i = 0; i < 3; ++i) f();
        CK(hipDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        CK(hipDeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const double t_new = time([&] { gq::attend(a, ncu, nullptr); });
    const double t_old = time([&] { gk::attend(dq, dk, dv, n, H, KV, HD, scale, datt, dold, nullptr); });
    const double mb = 2.0 * (double) n * KV * HD * 2 / 1e6;
    std::printf("%-22s HD %3d H %2d KV %d keys %6lld | err %.1e (old %.1e, max |o| %.2f) | part %.4f ms (%.0f GB/s)  "
                "old %.4f ms (%.0f GB/s)\n",
                name, HD, H, KV, (long long) n, err, err_old, mx, t_new, mb / t_new, t_old, mb / t_old);
    CK(hipFree(dk));
    CK(hipFree(dv));
    CK(hipFree(dq));
    CK(hipFree(dout));
    CK(hipFree(dold));
    CK(hipFree(dpart));
    CK(hipFree(datt));
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 50;
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s (%s), %d CUs\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    const int ncu = prop.multiProcessorCount;
    run("window layer", 16, 8, 256, 5000, 1024, reps, ncu);
    run("full layer 1.3K", 16, 2, 512, 1300, 0, reps, ncu);
    run("full layer 8K", 16, 2, 512, 8000, 0, reps, ncu);
    run("full layer 50K", 16, 2, 512, 50000, 0, reps, ncu);
    return 0;
}
