// A39 (Tartarus): the QSA prompt block scorers on HIP timed and compared - the warp kernel (qsa_block_scores), exact4
// and gfx12 WMMA (qsa_block_scores_hip) - plus the top-k after them, for a call of nq consecutive queries ending at a
// context (synthetic keys, no model).  exact4 must equal the warp kernel bit for bit; WMMA: score error and how many
// selected cells move.
// Usage: hip_qsa_scores_bench [nq=64] [reps=20] [ctx ...]   (default contexts 4096 16384 32768 65536 131072)
#include <hip/hip_runtime.h>

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

namespace k = strata::kernels;

#define CK(call)                                                                                                     \
    do {                                                                                                             \
        const hipError_t e_ = (call);                                                                                \
        if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); }      \
    } while (0)

template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    CK(hipMalloc(&d, h.size() * sizeof(T) + 64));
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

static int run(int64_t ctx, int64_t nq, int reps, bool& ok) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = 262144 / 4 + 1;   // the engines' 256K allocation
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng((unsigned) ctx);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> dir(128), pooled((size_t) (max_blocks * 128)), dead(128), q((size_t) (nq * 512));
    for (auto& x : dir) x = nd(rng);
    const int64_t nb_live = ctx / 4 + 1;
    for (int64_t b = 0; b < nb_live; ++b) {
        const float a = nd(rng);
        for (int d = 0; d < 128; ++d) pooled[(size_t) (b * 128 + d)] = 0.5f * a * dir[d] + nd(rng);
    }
    for (auto& x : dead) x = nd(rng);
    for (int64_t i = 0; i < nq; ++i)
        for (int d = 0; d < 512; ++d) q[(size_t) (i * 512 + d)] = 0.2f * dir[d % 128] + 0.1f * nd(rng);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    float* d_pooled = up(pooled);
    float* d_dead = up(dead);
    float* d_q = up(q);
    int32_t* d_steps = up(steps);
    const int64_t active = steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1;
    float* sc[3];
    int32_t* ids[3];
    for (int i = 0; i < 3; ++i) {
        CK(hipMalloc(&sc[i], (size_t) (nq * max_blocks) * 4));
        CK(hipMemset(sc[i], 0, (size_t) (nq * max_blocks) * 4));
        CK(hipMalloc(&ids[i], (size_t) (nq * cap) * 4));
    }
    auto warp = [&] { k::qsa_block_scores(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc[0], nullptr, active); };
    bool have[3] = {true, false, false};
    auto alt = [&](int kind) {
        return k::qsa_block_scores_hip(d_pooled, d_dead, d_q, d_steps, nq, max_blocks, s, sc[kind], nullptr, active, kind);
    };
    warp();
    have[1] = alt(1);
    have[2] = alt(2);
    for (int i = 0; i < 3; ++i)
        if (have[i]) k::qsa_block_topk(sc[i], d_steps, nq, max_blocks, cap, s, ids[i], nullptr);
    CK(hipDeviceSynchronize());
    // compare
    std::vector<float> a((size_t) (nq * max_blocks)), b(a.size());
    std::vector<int32_t> ia((size_t) (nq * cap)), ib(ia.size());
    CK(hipMemcpy(a.data(), sc[0], a.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ia.data(), ids[0], ia.size() * 4, hipMemcpyDeviceToHost));
    std::printf("ctx %7lld nq %lld:", (long long) ctx, (long long) nq);
    for (int kind = 1; kind <= 2; ++kind) {
        if (!have[kind]) { std::printf("  [%s refused]", kind == 1 ? "exact" : "wmma"); continue; }
        CK(hipMemcpy(b.data(), sc[kind], b.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(ib.data(), ids[kind], ib.size() * 4, hipMemcpyDeviceToHost));
        int64_t bit_diff = 0, same_sel = 0, cells_diff = 0, cells_all = 0;
        double max_rel = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int32_t* st = steps.data() + i * k::kStepCount;
            for (int64_t j = 0; j <= st[k::kStepNBid]; ++j) {
                const float x = a[(size_t) (i * max_blocks + j)], y = b[(size_t) (i * max_blocks + j)];
                bit_diff += std::memcmp(&x, &y, 4) != 0;
                if (x < 1e8f) max_rel = std::max(max_rel, (double) std::fabs(x - y) / std::max(1e-3, (double) std::fabs(x)));
            }
            const int64_t w = st[k::kStepWidth];
            std::vector<int32_t> x(ia.begin() + i * cap, ia.begin() + i * cap + w), y(ib.begin() + i * cap, ib.begin() + i * cap + w);
            same_sel += x == y;
            std::vector<int32_t> d;
            std::set_symmetric_difference(x.begin(), x.end(), y.begin(), y.end(), std::back_inserter(d));
            cells_diff += (int64_t) d.size() / 2;
            cells_all += w;
        }
        if (kind == 1 && bit_diff != 0) ok = false;
        std::printf("  [%s: %lld scores differ in bits, max rel %.2e, same selection %lld/%lld, cells moved %lld/%lld]",
                    kind == 1 ? "exact" : "wmma", (long long) bit_diff, max_rel, (long long) same_sel, (long long) nq,
                    (long long) cells_diff, (long long) cells_all);
    }
    std::printf("\n");
    // time
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    auto timed = [&](auto f) {
        f();
        CK(hipEventRecord(e0, nullptr));
        for (int r = 0; r < reps; ++r) f();
        CK(hipEventRecord(e1, nullptr));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };
    const float t_warp = timed(warp);
    const float t_ex = have[1] ? timed([&] { alt(1); }) : -1.f;
    const float t_wm = have[2] ? timed([&] { alt(2); }) : -1.f;
    const float t_topk = timed([&] { k::qsa_block_topk(sc[0], d_steps, nq, max_blocks, cap, s, ids[0], nullptr); });
    std::printf("   ms/call: warp %.3f  exact4 %.3f  wmma %.3f  topk %.3f   (per token: warp %.4f exact4 %.4f wmma %.4f topk %.4f)\n",
                t_warp, t_ex, t_wm, t_topk, t_warp / nq, t_ex / nq, t_wm / nq, t_topk / nq);
    for (int i = 0; i < 3; ++i) { hipFree(sc[i]); hipFree(ids[i]); }
    hipFree(d_pooled); hipFree(d_dead); hipFree(d_q); hipFree(d_steps);
    hipEventDestroy(e0); hipEventDestroy(e1);
    return 0;
}

int main(int argc, char** argv) {
    const int64_t nq = argc > 1 ? std::atoll(argv[1]) : 64;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    std::vector<int64_t> ctxs;
    for (int i = 3; i < argc; ++i) ctxs.push_back(std::atoll(argv[i]));
    if (ctxs.empty()) ctxs = {4096, 16384, 32768, 65536, 131072};
    bool ok = true;
    for (const int64_t c : ctxs) run(c, nq, reps, ok);
    std::printf(ok ? "exact4: bitwise equal to the warp kernel everywhere\n" : "exact4: BIT MISMATCH\n");
    return ok ? 0 : 1;
}
