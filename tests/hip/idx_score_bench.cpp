// A39: DeepSeek V4.1's decode indexer scores (dsv4::indexer_scores -> idx_score_wmma_kernel<32> on gfx12) at a few
// lengths: time after a warm-up, output hash (gfx1201 only, like the other A39 benches here)
#include <hip/hip_runtime.h>
#include "strata/kernels/dsv4_fast.hpp"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
int main() {
    const int H = 32, D = 128;
    for (int n_vis : {16384, 65536, 131072}) {
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> iq((size_t) H * D), w(H);
        for (auto& v : iq) v = nd(rng) * 0.2f;
        for (auto& v : w) v = nd(rng) * 0.1f;
        std::vector<uint16_t> K((size_t) n_vis * D);
        for (auto& v : K) { _Float16 h = (_Float16) (nd(rng) * 0.5f); std::memcpy(&v, &h, 2); }
        float *diq, *dw, *ds; uint16_t* dk;
        hipMalloc(&diq, iq.size() * 4); hipMalloc(&dw, w.size() * 4); hipMalloc(&ds, (size_t) n_vis * 4); hipMalloc(&dk, K.size() * 2);
        hipMemcpy(diq, iq.data(), iq.size() * 4, hipMemcpyHostToDevice);
        hipMemcpy(dw, w.data(), w.size() * 4, hipMemcpyHostToDevice);
        hipMemcpy(dk, K.data(), K.size() * 2, hipMemcpyHostToDevice);
        for (int i = 0; i < 200; ++i) strata::kernels::dsv4::indexer_scores(diq, dk, dw, H, n_vis, ds, nullptr);
        hipDeviceSynchronize();
        hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
        const int R = 200;
        hipEventRecord(a);
        for (int i = 0; i < R; ++i) strata::kernels::dsv4::indexer_scores(diq, dk, dw, H, n_vis, ds, nullptr);
        hipEventRecord(b); hipEventSynchronize(b);
        float ms = 0; hipEventElapsedTime(&ms, a, b);
        std::vector<float> out(n_vis);
        hipMemcpy(out.data(), ds, (size_t) n_vis * 4, hipMemcpyDeviceToHost);
        uint64_t hsh = 1469598103934665603ull;
        for (float v : out) { uint32_t u; std::memcpy(&u, &v, 4); hsh = (hsh ^ u) * 1099511628211ull; }
        std::printf("n_vis %6d: %7.1f us a call, hash %016llx\n", n_vis, 1000.0f * ms / R, (unsigned long long) hsh);
        hipFree(diq); hipFree(dw); hipFree(ds); hipFree(dk);
    }
    return 0;
}
