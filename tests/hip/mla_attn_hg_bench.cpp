// A39: mla_attn_wmma2 at GLM-5.3's shape (64 heads, kv_lora 512, 2048 + 3 cells a token), time and output hash.
// Run once per STRATA_MLA_HG (1 / 2 / 4): the hashes must match (the same bits), the times compare.
#include <hip/hip_runtime.h>
#include "strata/kernels/glm_batch.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
int main(int argc, char** argv) {
    const int T = 1024, H = 64, KV = 512, NS = 2051, ROWS = argc > 1 ? std::atoi(argv[1]) : 66000;
    const bool q8 = argc > 2 && std::atoi(argv[2]) != 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) T * H * KV);
    for (auto& v : q) v = nd(rng) * 0.3f;
    const size_t lat_bytes = q8 ? (size_t) ROWS * (KV + KV / 16) : (size_t) ROWS * KV * 2;
    std::vector<uint8_t> lat(lat_bytes);
    if (q8) { for (size_t r = 0; r < (size_t) ROWS; ++r) { for (int k = 0; k < KV; ++k) lat[r * (KV + KV / 16) + k] = (uint8_t) (rng() % 255); for (int g = 0; g < KV / 32; ++g) { _Float16 s = (_Float16) 0.01f; std::memcpy(&lat[r * (KV + KV / 16) + KV + 2 * g], &s, 2); } } }
    else { auto* h = (_Float16*) lat.data(); for (size_t i = 0; i < (size_t) ROWS * KV; ++i) h[i] = (_Float16) (nd(rng) * 0.5f); }
    // each token's cells: pools of 4 drawn near-sorted from the visible part (as dsa_select's top pools), then a tail
    std::vector<int> cells((size_t) T * NS), ns(T);
    const int p0 = ROWS - T;
    for (int t = 0; t < T; ++t) {
        const int vis = p0 + t + 1, np = vis / 4;
        std::vector<int> pick(np);
        for (int i = 0; i < np; ++i) pick[i] = i;
        std::shuffle(pick.begin(), pick.end(), rng);
        int n = 0;
        for (int i = 0; i < 512 && i < np; ++i) for (int k = 0; k < 4; ++k) cells[(size_t) t * NS + n++] = pick[i] * 4 + k;
        for (int c = np * 4; c < vis && n < NS; ++c) cells[(size_t) t * NS + n++] = c;
        ns[t] = n;
    }
    float *dq, *dc; uint16_t* dl; int *dcl, *dn;
    hipMalloc(&dq, q.size() * 4); hipMalloc(&dc, q.size() * 4); hipMalloc(&dl, lat_bytes); hipMalloc(&dcl, cells.size() * 4); hipMalloc(&dn, T * 4);
    hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dl, lat.data(), lat_bytes, hipMemcpyHostToDevice);
    hipMemcpy(dcl, cells.data(), cells.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dn, ns.data(), T * 4, hipMemcpyHostToDevice);
    const float scale = 0.0721f;
    strata::kernels::glmb::mla_attn_wmma2(dq, dl, dcl, dn, NS, H, KV, scale, T, dc, nullptr, q8);
    hipDeviceSynchronize();
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    const int R = 10;
    hipEventRecord(a);
    for (int i = 0; i < R; ++i) strata::kernels::glmb::mla_attn_wmma2(dq, dl, dcl, dn, NS, H, KV, scale, T, dc, nullptr, q8);
    hipEventRecord(b); hipEventSynchronize(b);
    float ms = 0; hipEventElapsedTime(&ms, a, b);
    std::vector<float> out(q.size());
    hipMemcpy(out.data(), dc, out.size() * 4, hipMemcpyDeviceToHost);
    uint64_t hsh = 1469598103934665603ull;
    for (float v : out) { uint32_t u; std::memcpy(&u, &v, 4); hsh = (hsh ^ u) * 1099511628211ull; }
    std::printf("HG=%s q8=%d rows=%d: %.3f ms per 1024-token call (%.2f us a token), hash %016llx\n",
                getenv("STRATA_MLA_HG") ? getenv("STRATA_MLA_HG") : "1", (int) q8, ROWS, ms / R, 1000.0f * ms / R / T, (unsigned long long) hsh);
    return 0;
}
