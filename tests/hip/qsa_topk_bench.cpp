// A39 (Tartarus): the QSA decode top-k on HIP - the ref kernel (what qsa_block_topk runs past the register kernel's
// reach, i.e. every --max-context above ~135K cells) against qsa_block_topk_wide: the ids must be equal entry for
// entry; both timed.  Synthetic score rows (no model): relu-like positive scores of a few magnitudes, a share of them
// rounded so that ties at the threshold happen, the tail block n_bid +1e9 as block_scores writes it.
// Usage: hip_qsa_topk_bench [nq=1] [reps=50] [ctx ...]   (default contexts 8192 32768 79000 140000 250000 505000 1040000)
#include <hip/hip_runtime.h>

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;

#define CK(call)                                                                                                     \
    do {                                                                                                             \
        const hipError_t e_ = (call);                                                                                \
        if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); }      \
    } while (0)

static bool run(int64_t ctx, int64_t nq, int reps, int64_t max_blocks, bool ties) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng((unsigned) (ctx * 7 + nq + (ties ? 1 : 0)));
    std::lognormal_distribution<float> ln(0.f, 1.5f);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    std::vector<float> sc((size_t) (nq * max_blocks), 0.f);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, n_kv = pos + 1, n_bid = n_kv / s.idx_block;
        int32_t* st = steps.data() + i * k::kStepCount;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) n_kv;
        st[k::kStepNBid] = (int32_t) n_bid;
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
        float* row = sc.data() + i * max_blocks;
        for (int64_t b = 0; b < n_bid; ++b) {
            float v = u(rng) < 0.3f ? 0.f : ln(rng);
            if (ties) v = std::round(v * 4.f) / 4.f;   // coarse values: many blocks share the threshold's key
            row[b] = v;
        }
        row[n_bid] = (n_kv % s.idx_block != 0 ? 1e9f : 0.f) + ln(rng);
    }
    float* d_sc = nullptr;
    int32_t *d_st = nullptr, *d_a = nullptr, *d_b = nullptr;
    CK(hipMalloc(&d_sc, sc.size() * 4));
    CK(hipMalloc(&d_st, steps.size() * 4));
    CK(hipMalloc(&d_a, (size_t) (nq * cap) * 4));
    CK(hipMalloc(&d_b, (size_t) (nq * cap) * 4));
    CK(hipMemcpy(d_sc, sc.data(), sc.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_st, steps.data(), steps.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemset(d_a, 0xff, (size_t) (nq * cap) * 4));
    CK(hipMemset(d_b, 0xee, (size_t) (nq * cap) * 4));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    float ms_ref = 0.f, ms_wide = 0.f;
    for (int pass = 0; pass < 2; ++pass) {   // pass 0 warms up
        CK(hipEventRecord(e0, nullptr));
        for (int r = 0; r < reps; ++r) k::qsa_block_topk_ref(d_sc, d_st, nq, max_blocks, cap, s, d_a, nullptr);
        CK(hipEventRecord(e1, nullptr));
        CK(hipEventSynchronize(e1));
        CK(hipEventElapsedTime(&ms_ref, e0, e1));
        CK(hipEventRecord(e0, nullptr));
        for (int r = 0; r < reps; ++r) k::qsa_block_topk_wide(d_sc, d_st, nq, max_blocks, cap, s, d_b, nullptr);
        CK(hipEventRecord(e1, nullptr));
        CK(hipEventSynchronize(e1));
        CK(hipEventElapsedTime(&ms_wide, e0, e1));
    }
    std::vector<int32_t> a((size_t) (nq * cap)), b((size_t) (nq * cap));
    CK(hipMemcpy(a.data(), d_a, a.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(b.data(), d_b, b.size() * 4, hipMemcpyDeviceToHost));
    int64_t bad = 0, first = -1;
    bool asc = true;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
        for (int64_t j = 0; j < w; ++j) {
            const size_t at = (size_t) (i * cap + j);
            if (a[at] != b[at]) {
                if (first < 0) first = (int64_t) at;
                ++bad;
            }
            if (j > 0 && b[at] <= b[at - 1]) asc = false;
        }
    }
    std::printf("ctx %8lld nq %lld max_blocks %7lld %s: ref %8.4f ms  wide %8.4f ms  (x%.1f)  ids %s%s\n",
                (long long) ctx, (long long) nq, (long long) max_blocks, ties ? "ties " : "plain",
                ms_ref / (float) reps / (float) nq, ms_wide / (float) reps / (float) nq, ms_ref / ms_wide,
                bad == 0 ? "equal" : "DIFFER", asc ? "" : " (not ascending)");
    if (bad) std::printf("  %lld differ, first at %lld: ref %d wide %d\n", (long long) bad, (long long) first,
                         a[(size_t) first], b[(size_t) first]);
    CK(hipFree(d_sc));
    CK(hipFree(d_st));
    CK(hipFree(d_a));
    CK(hipFree(d_b));
    CK(hipEventDestroy(e0));
    CK(hipEventDestroy(e1));
    return bad == 0 && asc;
}

int main(int argc, char** argv) {
    const int64_t nq = argc > 1 ? std::atoll(argv[1]) : 1;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 50;
    std::vector<int64_t> ctxs;
    for (int i = 3; i < argc; ++i) ctxs.push_back(std::atoll(argv[i]));
    if (ctxs.empty()) ctxs = {8192, 32768, 79000, 140000, 250000, 505000, 1040000};
    bool ok = true;
    for (const int64_t ctx : ctxs) {
        const int64_t mb = ctx <= 262144 ? 262144 / 4 + 2 : 1048576 / 4 + 2;   // the 256K / 1M allocations
        ok = run(ctx, nq, reps, mb, false) && ok;
        ok = run(ctx, nq, reps, mb, true) && ok;
    }
    std::printf("%s\n", ok ? "ALL EQUAL" : "MISMATCH");
    return ok ? 0 : 1;
}
