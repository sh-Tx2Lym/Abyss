// A39: q35::gdn_scan (the prompt recurrence) on synthetic rows - prints an FNV-1a hash of the output rows and the final
// state, and the time.  Run it once per STRATA_HIP_GDN_SB / STRATA_HIP_GDN_ILP setting (they are read once a process)
// and compare the hashes: the same hash = the same bits.
// Usage: hip_gdn_scan_bench [T=8192] [h_k=16] [h_v=32] [reps=5]
#include <hip/hip_runtime.h>

#include "strata/kernels/qwen35_fast.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(call)                                                                                                     \
    do {                                                                                                             \
        const hipError_t e_ = (call);                                                                                \
        if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); }      \
    } while (0)

static uint64_t fnv(const std::vector<float>& v) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 8192;
    const int hk = argc > 2 ? std::atoi(argv[2]) : 16;
    const int hv = argc > 3 ? std::atoi(argv[3]) : 32;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    constexpr int S = 128;
    const int C = 2 * hk * S + hv * S;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> h((size_t) T * C), gate((size_t) T * hv), beta((size_t) T * hv), st0((size_t) S * hv * S);
    for (int t = 0; t < T; ++t)   // q / k rows L2-normalised (as after gdn_prep_gates), v plain
        for (int part = 0; part < 2 * hk + hv; ++part) {
            float* r = h.data() + (size_t) t * C + (size_t) part * S;
            double n2 = 0;
            for (int i = 0; i < S; ++i) { r[i] = nd(rng); n2 += (double) r[i] * r[i]; }
            if (part < 2 * hk) { const float sc = (float) (1.0 / std::sqrt(n2)); for (int i = 0; i < S; ++i) r[i] *= sc; }
        }
    for (auto& x : gate) x = -0.05f * ud(rng) - 0.001f;   // log decay
    for (auto& x : beta) x = 0.2f + 0.6f * ud(rng);
    for (auto& x : st0) x = 0.01f * nd(rng);
    float *dh, *dg, *db, *ds, *dout;
    CK(hipMalloc(&dh, h.size() * 4)); CK(hipMemcpy(dh, h.data(), h.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&dg, gate.size() * 4)); CK(hipMemcpy(dg, gate.data(), gate.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&db, beta.size() * 4)); CK(hipMemcpy(db, beta.data(), beta.size() * 4, hipMemcpyHostToDevice));
    CK(hipMalloc(&ds, st0.size() * 4));
    CK(hipMalloc(&dout, (size_t) T * hv * S * 4));
    auto run = [&] {
        CK(hipMemcpy(ds, st0.data(), st0.size() * 4, hipMemcpyHostToDevice));
        strata::kernels::q35::gdn_scan(ds, dh, T, C, dg, db, S, hk, hv, dout, nullptr);
    };
    run();
    CK(hipDeviceSynchronize());
    std::vector<float> o((size_t) T * hv * S), st(st0.size());
    CK(hipMemcpy(o.data(), dout, o.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(st.data(), ds, st.size() * 4, hipMemcpyDeviceToHost));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        CK(hipMemcpy(ds, st0.data(), st0.size() * 4, hipMemcpyHostToDevice));
        CK(hipEventRecord(e0, nullptr));
        strata::kernels::q35::gdn_scan(ds, dh, T, C, dg, db, S, hk, hv, dout, nullptr);
        CK(hipEventRecord(e1, nullptr));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (ms < best) best = ms;
    }
    double oabs = 0;
    for (float x : o) oabs += std::fabs(x);
    std::printf("T %d h_k %d h_v %d  out %016llx  state %016llx  mean|o| %.6g  %.3f ms (%.5f ms a token)\n", T, hk, hv,
                (unsigned long long) fnv(o), (unsigned long long) fnv(st), oabs / o.size(), best, best / T);
    return 0;
}
