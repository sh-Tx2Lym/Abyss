// src/kernels/cuda/head_prep_rows.cu - see include/strata/kernels/head_prep_rows.hpp.
#include "strata/kernels/head_prep_rows.hpp"
#include "strata/kernels/kv8_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>

namespace strata::kernels::hprep {
namespace {

std::atomic<int> g_errors{0};
bool check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    g_errors.fetch_add(1);
    std::fprintf(stderr, "head_prep_rows %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// a block's sum (blockDim.x a multiple of 32, <= 1024), every thread gets it; gemma4_fast's block_sum (the same order)
__device__ __forceinline__ float block_sum(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = lane < nw ? sred[lane] : 0.0f;
    t = warp_sum(t);
    return t;
}

// grid (ceil(n_pairs / 256), T)
__global__ void rope_rows_kernel(const double* __restrict__ freq, int n_pairs, int64_t p0, float2* __restrict__ cs) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (j >= n_pairs) return;
    const double a = (double) (p0 + t) * freq[j];
    cs[(size_t) t * n_pairs + j] = make_float2((float) cos(a), (float) sin(a));
}

// grid (n_head + 2 n_kv, T), HD threads (a dim each): block b < n_head q head b, < n_head + n_kv KV head b - n_head's
// key, else its value
template <int HD>
__global__ void __launch_bounds__(HD) head_prep_rows_kernel(Rows r) {
    __shared__ float sv[HD];
    __shared__ float sred[32];
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int kind = b < r.n_head ? 0 : b < r.n_head + r.n_kv ? 1 : 2;
    const int h = kind == 0 ? b : kind == 1 ? b - r.n_head : b - r.n_head - r.n_kv;
    const float* src = kind == 0 ? r.q + (int64_t) t * r.qs : kind == 1 ? r.k + (int64_t) t * r.ks : r.v + (int64_t) t * r.vs;
    const float x = src[(size_t) h * HD + d];
    const float ss = block_sum(x * x, sred);
    const float inv = 1.0f / sqrtf(ss / (float) HD + r.eps);
    const float* w = kind == 0 ? r.q_norm : kind == 1 ? r.k_norm : r.v_norm;
    const float y = w != nullptr ? x * inv * w[d] : x * inv;
    const size_t row = ((size_t) ((r.p0 + t) % r.ring) * r.n_kv + h) * HD;
    const size_t row8 = ((size_t) ((r.p0 + t) % r.ring) * r.n_kv + h) * kv8::row_bytes(HD);
    if (kind == 2) {
        if (r.kv == 2) kv8::kv8_put<HD>(reinterpret_cast<uint8_t*>(r.vc) + row8, d, y);   // (a block is one kind: every lane)
        else r.vc[row + d] = __half_as_ushort(__float2half(y));
        return;
    }
    sv[d] = y;
    __syncthreads();
    constexpr int H2 = HD / 2;
    const float2 c = r.cs[(size_t) t * H2 + (d < H2 ? d : d - H2)];
    const float o = d < H2 ? y * c.x - sv[d + H2] * c.y : y * c.x + sv[d - H2] * c.y;
    if (kind == 0)
        r.q_out[(int64_t) t * r.qos + (size_t) h * HD + d] = o;
    else if (r.kv == 2)
        kv8::kv8_put<HD>(reinterpret_cast<uint8_t*>(r.kc) + row8, d, o);
    else
        r.kc[row + d] = __half_as_ushort(__float2half(o));
}

}  // namespace

void rope_rows(const double* freq, int n_pairs, int64_t p0, int T, float2* cs, cudaStream_t s) {
    if (T <= 0 || n_pairs <= 0) return;
    rope_rows_kernel<<<dim3((unsigned) ((n_pairs + 255) / 256), (unsigned) T), 256, 0, s>>>(freq, n_pairs, p0, cs);
    check("rope_rows");
}

bool head_prep_rows(const Rows& r, cudaStream_t s) {
    if (r.T <= 0) return true;
    const dim3 grid((unsigned) (r.n_head + 2 * r.n_kv), (unsigned) r.T);
    switch (r.hd) {
        case 128: head_prep_rows_kernel<128><<<grid, 128, 0, s>>>(r); break;
        case 256: head_prep_rows_kernel<256><<<grid, 256, 0, s>>>(r); break;
        case 512: head_prep_rows_kernel<512><<<grid, 512, 0, s>>>(r); break;
        default:
            g_errors.fetch_add(1);
            std::fprintf(stderr, "head_prep_rows: head_dim %d (128 / 256 / 512 only)\n", r.hd);
            return false;
    }
    return check("head_prep_rows");
}

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }

}  // namespace strata::kernels::hprep
