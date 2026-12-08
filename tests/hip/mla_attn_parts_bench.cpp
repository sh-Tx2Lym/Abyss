// A39: where mla_attn_wmma2_kernel's time goes (GLM-5.3 shape) - a copy of the kernel with parts switched off by a
// mask (timing only, the outputs are not the kernel's): 1 the latent gather, 2 QK, 4 the softmax, 8 P.V, 16 the
// P.V's B gather from LDS (16 scalar reads) replaced by one vector read of the wrong layout, 32 the lo halves (q, P)
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using h16 = _Float16 __attribute__((ext_vector_type(16)));
using h8 = _Float16 __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));
// gfx12 only (gfx1200 / gfx1201); a build for other targets as well compiles a trap there
#if defined(__gfx1200__) || defined(__gfx1201__)
#define WMMA12(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c)
#else
#define WMMA12(a, b, c) (__builtin_trap(), (c))
#endif
__device__ __forceinline__ f8 wmma(h16 a, h16 b, f8 c) {
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return WMMA12(aa, bb, c);
}
__device__ __forceinline__ f8 wmma_half(h16 a, h16 b, f8 c) {
    const bool up = (threadIdx.x & 31) >= 16;
    const h8 alo = __builtin_shufflevector(a, a, 0, 1, 2, 3, 4, 5, 6, 7), ahi = __builtin_shufflevector(a, a, 8, 9, 10, 11, 12, 13, 14, 15);
    const h8 blo = __builtin_shufflevector(b, b, 0, 1, 2, 3, 4, 5, 6, 7), bhi = __builtin_shufflevector(b, b, 8, 9, 10, 11, 12, 13, 14, 15);
    return WMMA12(up ? ahi : alo, up ? bhi : blo, c);
}
__device__ __forceinline__ f8 wmma8(h8 a, h8 b, f8 c) { return WMMA12(a, b, c); }
__device__ __forceinline__ int wrow(int i, int hi) { return 8 * hi + i; }
template <int OFF, int PAD = 0>
__global__ void __launch_bounds__(256) k_parts(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr, int n_sel_max, int n_head, float scale,
        float* __restrict__ ctx) {
    __shared__ __align__(16) _Float16 sl[16][512 + PAD];
    __shared__ __align__(16) _Float16 ph[16][16], pl[16][16];
    __shared__ float scores[8][16][16], qi[8][16];
    __shared__ float sm[16], denom[16], rescale[16];
    __shared__ int cells[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 16, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t)t * n_sel_max;
    const float* qr = q_abs + ((size_t)t * n_head + h0 + l16) * 512 + wave * 64;
    float mx = 0;
    #pragma unroll
    for (int k = 0; k < 64; ++k) mx = fmaxf(mx, fabsf(qr[k]));
    int ex = 0;
    if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
    const float f = ldexpf(1.0f, ex);
    if (hi == 0) qi[wave][l16] = ldexpf(1.0f, -ex);
    h16 qh[4], ql[4];
    h8 qh8[4], ql8[4];   // (OFF & 64: the lane's half of each, k0 = 8 hi)
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = qr[16 * k + j] * f;
            qh[k][j] = (_Float16)v;
            ql[k][j] = (_Float16)(v - (float)qh[k][j]);
        }
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = qr[16 * k + 8 * hi + j] * f;
            qh8[k][j] = (_Float16)v;
            ql8[k][j] = (_Float16)(v - (float)qh8[k][j]);
        }
    f8 acc[4] = {};
    if (tid < 16) { sm[tid] = -INFINITY; denom[tid] = 0; }
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
        if (tid < 16) cells[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        if (!(OFF & 1))
            for (int i = tid; i < 16 * 512 / 8; i += 256) {
                const int r = i / 64, col = (i % 64) * 8, cell = cells[r];
                *(uint4*)(&sl[r][col]) = cell < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4*)(lat + (size_t)cell * 512 + col);
            }
        __syncthreads();
        f8 dot = {};
        if (!(OFF & 2))
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (OFF & 64) {
                    const h8 b = *(const h8*)(&sl[l16][wave * 64 + 16 * k + 8 * hi]);
                    dot = wmma8(qh8[k], b, dot);
                    if (!(OFF & 32)) dot = wmma8(ql8[k], b, dot);
                } else {
                    const h16 b = *(const h16*)(&sl[l16][wave * 64 + 16 * k]);
                    dot = (OFF & 128) ? wmma_half(qh[k], b, dot) : wmma(qh[k], b, dot);
                    if (!(OFF & 32)) dot = (OFF & 128) ? wmma_half(ql[k], b, dot) : wmma(ql[k], b, dot);
                }
            }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = wrow(i, hi);
            scores[wave][row][l16] = dot[i] * qi[wave][row];
        }
        __syncthreads();
        const int r = tid >> 4, col = tid & 15;
        if (!(OFF & 4)) {
            float v = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) v += scores[w][r][col];
            v = cells[col] < 0 ? -INFINITY : v * scale;
            float m = v;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            const float old_m = sm[r], new_m = fmaxf(old_m, m);
            const float p = v == -INFINITY ? 0 : expf(v - new_m);
            float sum = p;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            ph[r][col] = (_Float16)p;
            pl[r][col] = (_Float16)(p - (float)ph[r][col]);
            if (col == 0) {
                const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
                rescale[r] = sc; denom[r] = denom[r] * sc + sum; sm[r] = new_m;
            }
        } else {
            ph[r][col] = (_Float16)scores[0][r][col];
            if (col == 0) rescale[r] = 1.0f;
        }
        __syncthreads();
        if (!(OFF & 8)) {
            const h16 a_hi = *(const h16*)ph[l16], a_lo = *(const h16*)pl[l16];
            const h8 a8_hi = *(const h8*)(&ph[l16][8 * hi]), a8_lo = *(const h8*)(&pl[l16][8 * hi]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[nt][i] *= rescale[wrow(i, hi)];
                if (OFF & 64) {
                    h8 b8;
#pragma unroll
                    for (int k = 0; k < 8; ++k) b8[k] = sl[8 * hi + k][wave * 64 + nt * 16 + l16];
                    acc[nt] = wmma8(a8_hi, b8, acc[nt]);
                    if (!(OFF & 32)) acc[nt] = wmma8(a8_lo, b8, acc[nt]);
                    continue;
                }
                h16 b;
                if (OFF & 16) b = *(const h16*)(&sl[l16][wave * 64 + nt * 16]);
                else
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) b[k] = sl[k][wave * 64 + nt * 16 + l16];
                acc[nt] = (OFF & 128) ? wmma_half(a_hi, b, acc[nt]) : wmma(a_hi, b, acc[nt]);
                if (!(OFF & 32)) acc[nt] = (OFF & 128) ? wmma_half(a_lo, b, acc[nt]) : wmma(a_lo, b, acc[nt]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm volatile("" :: "v"(acc[nt][i]));
            const int r = wrow(i, hi);
            const float inv = denom[r] > 0 ? 1 / denom[r] : 1;
            ctx[((size_t)t * n_head + h0 + r) * 512 + wave * 64 + nt * 16 + l16] = acc[nt][i] * inv;
        }
}
template <int OFF, int PAD = 0>
static void run(const char* name, const float* dq, const uint16_t* dl, const int* dcl, const int* dn, int NS, int H, int T, float* dc) {
    const dim3 grid(T, H / 16);
    for (int i = 0; i < 30; ++i) k_parts<OFF, PAD><<<grid, 256>>>(dq, dl, dcl, dn, NS, H, 0.07f, dc);   // (warm-up: clocks)
    hipDeviceSynchronize();
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a);
    for (int i = 0; i < 10; ++i) k_parts<OFF, PAD><<<grid, 256>>>(dq, dl, dcl, dn, NS, H, 0.07f, dc);
    hipEventRecord(b); hipEventSynchronize(b);
    float ms = 0; hipEventElapsedTime(&ms, a, b);
    std::vector<float> out((size_t) T * H * 512);
    hipMemcpy(out.data(), dc, out.size() * 4, hipMemcpyDeviceToHost);
    uint64_t hsh = 1469598103934665603ull;
    for (float v : out) { uint32_t u; std::memcpy(&u, &v, 4); hsh = (hsh ^ u) * 1099511628211ull; }
    std::printf("%-34s %6.2f us a token  hash %016llx\n", name, 1000.0f * ms / 10 / T, (unsigned long long) hsh);
}
int main(int argc, char** argv) {
    const int T = 1024, H = 64, KV = 512, NS = 2051, ROWS = 66000;
    const bool local = argc > 1 && std::atoi(argv[1]) == 1;   // 1: neighbouring tokens pick mostly the same cells
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) T * H * KV);
    for (auto& v : q) v = nd(rng) * 0.3f;
    std::vector<uint16_t> lat((size_t) ROWS * KV);
    for (auto& v : lat) { _Float16 h = (_Float16) (nd(rng) * 0.5f); std::memcpy(&v, &h, 2); }
    std::vector<int> cells((size_t) T * NS), ns(T);
    const int p0 = ROWS - T;
    std::vector<int> base(p0 / 4);
    for (size_t i = 0; i < base.size(); ++i) base[i] = (int) i;
    std::shuffle(base.begin(), base.end(), rng);
    for (int t = 0; t < T; ++t) {
        const int vis = p0 + t + 1, np = vis / 4;
        std::vector<int> pick;
        if (local) { pick.assign(base.begin(), base.begin() + 512); std::sort(pick.begin(), pick.end()); if (t % 8 == 0) std::shuffle(base.begin(), base.end(), rng); }
        else { pick.resize(np); for (int i = 0; i < np; ++i) pick[i] = i; std::shuffle(pick.begin(), pick.end(), rng); pick.resize(512); }
        int n = 0;
        for (int i = 0; i < 512; ++i) for (int k = 0; k < 4; ++k) cells[(size_t) t * NS + n++] = pick[i] * 4 + k;
        for (int c = np * 4; c < vis && n < NS; ++c) cells[(size_t) t * NS + n++] = c;
        ns[t] = n;
    }
    float *dq, *dc; uint16_t* dl; int *dcl, *dn;
    hipMalloc(&dq, q.size() * 4); hipMalloc(&dc, q.size() * 4); hipMalloc(&dl, lat.size() * 2); hipMalloc(&dcl, cells.size() * 4); hipMalloc(&dn, T * 4);
    hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dl, lat.data(), lat.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dcl, cells.data(), cells.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dn, ns.data(), T * 4, hipMemcpyHostToDevice);
    std::printf("cells %s\n", local ? "local (8 tokens share a pick, sorted)" : "random");
    run<0>("full", dq, dl, dcl, dn, NS, H, T, dc);
    run<0>("full (again)", dq, dl, dcl, dn, NS, H, T, dc);
    run<64>("full, h8 operands (no select)", dq, dl, dcl, dn, NS, H, T, dc);
    run<128>("wrapper picks a half (vector)", dq, dl, dcl, dn, NS, H, T, dc);
    run<128, 8>("wrapper half + padded 8", dq, dl, dcl, dn, NS, H, T, dc);
    run<64, 8>("h8 operands + rows padded 8", dq, dl, dcl, dn, NS, H, T, dc);
    run<64 | 32, 8>("h8 + padded 8 - lo halves", dq, dl, dcl, dn, NS, H, T, dc);
    run<1>("- gather", dq, dl, dcl, dn, NS, H, T, dc);
    run<2>("- QK", dq, dl, dcl, dn, NS, H, T, dc);
    run<4>("- softmax", dq, dl, dcl, dn, NS, H, T, dc);
    run<8>("- PV", dq, dl, dcl, dn, NS, H, T, dc);
    run<16>("PV B as one vector read", dq, dl, dcl, dn, NS, H, T, dc);
    run<32>("- lo halves (q, P)", dq, dl, dcl, dn, NS, H, T, dc);
    run<0, 8>("full, rows padded 8 halves", dq, dl, dcl, dn, NS, H, T, dc);
    run<0, 16>("full, rows padded 16 halves", dq, dl, dcl, dn, NS, H, T, dc);
    run<0, 32>("full, rows padded 32 halves", dq, dl, dcl, dn, NS, H, T, dc);
    run<32, 16>("padded 16, - lo halves", dq, dl, dcl, dn, NS, H, T, dc);
    run<0>("full (at the end)", dq, dl, dcl, dn, NS, H, T, dc);
    run<0, 8>("padded 8 (at the end)", dq, dl, dcl, dn, NS, H, T, dc);
    run<1 | 2 | 4 | 8>("loop only (barriers, cells)", dq, dl, dcl, dn, NS, H, T, dc);
    return 0;
}
