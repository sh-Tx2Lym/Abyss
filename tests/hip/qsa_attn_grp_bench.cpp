// A39 (Tartarus): the QSA prompt attention for a group of rows - attn_decode_rows' per-head kernel (hpw heads a block,
// STRATA_Q35_ATTN=1 so G = 8 is taken) against the grouped kernel (attn_decode_rows_grp: all the group's heads a
// block), and a double-precision CPU reference for a few rows.  Synthetic caches, no model.  The selection as QSA
// makes it: 512 blocks of 4 cells (+ the row's open block), each row of the group redraws `drift` of the group's
// blocks.  kv 0 FP16, 2 int8 (qwen35_fast's 272-byte rows: 8 FP16 scales, then 256 codes).
// Usage: hip_qsa_attn_grp_bench [reps=20] [ctx=78000] [kv=2] [drift=0.2]
#include <hip/hip_runtime.h>

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qwen35_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace q35 = strata::kernels::q35;

#define CK(call)                                                                                                     \
    do {                                                                                                             \
        const hipError_t e_ = (call);                                                                                \
        if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); }      \
    } while (0)

template <typename T> static T* up(const std::vector<T>& h) {
    T* d = nullptr;
    CK(hipMalloc(&d, h.size() * sizeof(T) + 64));
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}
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
static float h2f(uint16_t u) {   // normal values and zero (as f2h writes)
    const uint32_t e = (u >> 10) & 0x1f, m = u & 0x3ff;
    const uint32_t x = ((uint32_t) (u & 0x8000u) << 16) | (e == 0 ? 0u : ((e - 15 + 127) << 23) | (m << 13));
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

static void run(int G, int ctx, int rows, int reps, int kvf, double drift) {
    const k::QsaShapes sh = k::qsa_real_shapes();
    const int NKV = 2, NH = G * NKV, D = 256, HD = NH * D;
    const int cap = (int) k::qsa_selection_width(k::kTopkMaxCells, sh);
    const float scale = 1.0f / std::sqrt((float) D);
    std::mt19937 rng(1234u + G);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // the values as the kernels read them (kf / vf: FP16-exact floats) and the cache bytes (FP16 or int8 rows)
    const size_t nch = (size_t) ctx * NKV, rowb = kvf == 2 ? 272 : 512;
    std::vector<float> kf(nch * D), vf(nch * D);
    for (auto& x : kf) x = h2f(f2h(nd(rng) * 0.5f));
    for (auto& x : vf) x = h2f(f2h(nd(rng)));
    std::vector<uint16_t> kc(nch * rowb / 2), vc(nch * rowb / 2);
    const auto enc = [&](std::vector<float>& f, std::vector<uint16_t>& c) {
        for (size_t ch = 0; ch < nch; ++ch) {
            float* x = f.data() + ch * D;
            uint8_t* b = reinterpret_cast<uint8_t*>(c.data()) + ch * rowb;
            if (kvf != 2) {
                for (int e = 0; e < D; ++e) reinterpret_cast<uint16_t*>(b)[e] = f2h(x[e]);
                continue;
            }
            for (int gq = 0; gq < 8; ++gq) {
                float am = 0;
                for (int e = 0; e < 32; ++e) am = std::max(am, std::fabs(x[gq * 32 + e]));
                const uint16_t s16 = f2h(am / 127.0f);
                const float sc = h2f(s16), id = am != 0 ? 127.0f / am : 0.0f;
                reinterpret_cast<uint16_t*>(b)[gq] = s16;
                for (int e = 0; e < 32; ++e) {
                    const int qv = std::max(-127, std::min(127, (int) std::lrint(x[gq * 32 + e] * id)));
                    reinterpret_cast<int8_t*>(b + 16)[gq * 32 + e] = (int8_t) qv;
                    x[gq * 32 + e] = h2f(f2h((float) qv * sc));   // q8_ld8's value, then kv_ld8h's FP16
                }
            }
        }
    };
    enc(kf, kc);
    enc(vf, vc);
    std::vector<float> q((size_t) rows * HD);
    for (auto& x : q) x = nd(rng) * 1.5f;
    std::vector<int32_t> ids((size_t) rows * cap, 0), steps((size_t) rows * 4);
    const int nblk = (ctx - rows) / 4, kb = (int) (sh.idx_top_k / 4);
    std::vector<int32_t> blocks(nblk);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::shuffle(blocks.begin(), blocks.end(), rng);
    const std::vector<int32_t> pick(blocks.begin(), blocks.begin() + kb);   // the group's blocks
    std::uniform_int_distribution<int> ub(0, nblk - 1);
    std::uniform_real_distribution<double> u01(0, 1);
    std::vector<int> width(rows);
    for (int r = 0; r < rows; ++r) {
        const int64_t pos = ctx - rows + r;
        k::qsa_step_fill(steps.data() + (size_t) r * 4, pos, sh);
        const int w = steps[(size_t) r * 4 + k::kStepWidth];
        width[r] = w;
        std::vector<int32_t> bl(pick);
        for (auto& b : bl)
            if (u01(rng) < drift) b = ub(rng);
        const auto uniq = [&] {
            std::sort(bl.begin(), bl.end());
            bl.erase(std::unique(bl.begin(), bl.end()), bl.end());
        };
        uniq();
        while ((int) bl.size() < kb) { bl.push_back(ub(rng)); uniq(); }
        std::vector<int32_t> sel;
        for (int32_t b : bl)
            for (int e = 0; e < 4; ++e) sel.push_back(b * 4 + e);
        for (int64_t c = pos - (pos % 4); c <= pos; ++c) sel.push_back((int32_t) c);   // the open block
        sel.resize(w);
        std::sort(sel.begin(), sel.end());
        std::copy(sel.begin(), sel.end(), ids.begin() + (size_t) r * cap);
    }
    uint16_t *dkc = up(kc), *dvc = up(vc);
    float* dq = up(q);
    int32_t *dids = up(ids), *dst = up(steps);
    float *oa, *ob, *pa, *pb;
    const size_t pf = q35::attn_rows_part_floats(rows, NH, D, cap);
    CK(hipMalloc(&oa, (size_t) rows * HD * 4));
    CK(hipMalloc(&ob, (size_t) rows * HD * 4));
    CK(hipMalloc(&pa, pf * 4));
    CK(hipMalloc(&pb, pf * 4));
    hipStream_t s = nullptr;
    bool la = true, lb = true;
    const auto A = [&] { la = q35::attn_decode_rows(dq, dkc, dvc, dids, cap, dst, rows, cap, NH, NKV, D, scale, pa, oa, s, 0, kvf); };
    const auto B = [&] { lb = q35::attn_decode_rows_grp(dq, dkc, dvc, dids, cap, dst, rows, cap, NH, NKV, D, scale, pb, ob, s, kvf); };
    A();
    B();
    CK(hipDeviceSynchronize());
    if (!la || !lb) { std::printf("G %d: not taken (per-head %d, grouped %d)\n", G, la, lb); return; }
    std::vector<float> ha((size_t) rows * HD), hb((size_t) rows * HD);
    CK(hipMemcpy(ha.data(), oa, ha.size() * 4, hipMemcpyDeviceToHost));
    CK(hipMemcpy(hb.data(), ob, hb.size() * 4, hipMemcpyDeviceToHost));
    double dab = 0, ea = 0, eb = 0;
    for (size_t i = 0; i < ha.size(); ++i) dab = std::max(dab, (double) std::fabs(ha[i] - hb[i]));
    // CPU reference (double) for rows 0, rows/2, rows-1, every head
    for (int r : {0, rows / 2, rows - 1}) {
        const int w = width[r];
        for (int h = 0; h < NH; ++h) {
            const int gk = h / G;
            std::vector<double> sc(w);
            double M = -1e300;
            for (int j = 0; j < w; ++j) {
                const size_t ch = (size_t) ids[(size_t) r * cap + j] * NKV + gk;
                double d = 0;
                for (int e = 0; e < D; ++e) d += (double) (q[(size_t) r * HD + h * D + e] * scale) * kf[ch * D + e];
                sc[j] = d;
                M = std::max(M, d);
            }
            double L = 0;
            for (int j = 0; j < w; ++j) L += (sc[j] = std::exp(sc[j] - M));
            for (int e = 0; e < D; ++e) {
                double o = 0;
                for (int j = 0; j < w; ++j) o += sc[j] * vf[((size_t) ids[(size_t) r * cap + j] * NKV + gk) * D + e];
                o /= L;
                const size_t i = (size_t) r * HD + h * D + e;
                ea = std::max(ea, std::fabs(o - ha[i]));
                eb = std::max(eb, std::fabs(o - hb[i]));
            }
        }
    }
    const auto time = [&](auto&& f) {
        f();
        CK(hipDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        CK(hipDeviceSynchronize());
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const double ta = time(A), tb = time(B);
    std::printf("kv %d, G %2d, %d heads, ctx %d, rows %2d, width %d: per-head %7.1f us (%.4f ms/row), grouped %7.1f us (%.4f ms/row) = %.2fx\n",
                kvf, G, NH, ctx, rows, width.back(), ta, ta / 1000 / rows, tb, tb / 1000 / rows, ta / tb);
    std::printf("  max |d| per-head vs grouped %.3g; vs double: per-head %.3g, grouped %.3g\n", dab, ea, eb);
    hipFree(dkc); hipFree(dvc); hipFree(dq); hipFree(dids); hipFree(dst); hipFree(oa); hipFree(ob); hipFree(pa); hipFree(pb);
}

int main(int argc, char** argv) {
    setenv("STRATA_Q35_ATTN", "1", 1);   // the per-head kernel takes G = 8 (attn_decode_rows' refusal otherwise)
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    const int ctx = argc > 2 ? std::atoi(argv[2]) : 78000;
    const int kvf = argc > 3 ? std::atoi(argv[3]) : 2;
    const double drift = argc > 4 ? std::atof(argv[4]) : 0.2;
    for (int r : {64, 16, 1})
        for (int G : {8, 12}) run(G, ctx, r, reps, kvf, drift);
    return 0;
}
