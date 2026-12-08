// src/kernels/cuda/kv_window.cu - see include/strata/kernels/kv_window.hpp.
#include "strata/kernels/kv_window.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::kernels::kvw {
namespace {

constexpr int kCellsPerBlock = 8;   // a warp a cell

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_window: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ void copy_row(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t n, int lane) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (size_t i = (size_t) lane; i < n / 16; i += 32) d[i] = s[i];
}

__global__ void remap_kernel(const int32_t* __restrict__ ids, int ld, const int32_t* __restrict__ widths, int wstride,
                             int max_w, int64_t lo, int64_t W, int64_t far0, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                             const uint8_t* __restrict__ hk, const uint8_t* __restrict__ hv, size_t rk, size_t rv,
                             int32_t* __restrict__ out) {
    const int r = blockIdx.y, lane = threadIdx.x & 31;
    const int j = blockIdx.x * kCellsPerBlock + (threadIdx.x >> 5);
    if (j >= (widths != nullptr ? widths[(size_t) r * wstride] : max_w)) return;
    const size_t at = (size_t) r * ld + j;
    const int64_t id = ids[at];
    if (id < 0) {   // (an empty entry - DSA's tail past the position: the kernels skip it)
        if (lane == 0) out[at] = (int32_t) id;
        return;
    }
    if (id > lo) {
        if (lane == 0) out[at] = (int32_t) (id % W);
        return;
    }
    const int64_t row = far0 + (int64_t) at;
    copy_row(kc + (size_t) row * rk, hk + (size_t) id * rk, rk, lane);
    if (vc != nullptr) copy_row(vc + (size_t) row * rv, hv + (size_t) id * rv, rv, lane);
    if (lane == 0) out[at] = (int32_t) row;
}

__global__ void after_append_kernel(uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, uint8_t* __restrict__ hk,
                                    uint8_t* __restrict__ hv, size_t rk, size_t rv, int64_t p0, int64_t W) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const int64_t row = p0 % W + t, cell = p0 + t;
    copy_row(hk + (size_t) cell * rk, kc + (size_t) row * rk, rk, lane);
    if (vc != nullptr) copy_row(hv + (size_t) cell * rv, vc + (size_t) row * rv, rv, lane);
    if (row >= W) {
        copy_row(kc + (size_t) (row - W) * rk, kc + (size_t) row * rk, rk, lane);
        if (vc != nullptr) copy_row(vc + (size_t) (row - W) * rv, vc + (size_t) row * rv, rv, lane);
    }
}

}  // namespace

void remap(const int32_t* ids, int ld, const int32_t* widths, int wstride, int rows, int max_w, int64_t lo, int64_t W,
           int64_t far0, void* kc, void* vc, const void* hk, const void* hv, size_t rk, size_t rv, int32_t* out,
           cudaStream_t s) {
    if (rows <= 0 || max_w <= 0) return;
    if (rk % 16 != 0 || rv % 16 != 0) {
        std::fprintf(stderr, "kv_window: rows of %zu / %zu bytes (a multiple of 16 is needed)\n", rk, rv);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((max_w + kCellsPerBlock - 1) / kCellsPerBlock), (unsigned) rows);
    remap_kernel<<<grid, kCellsPerBlock * 32, 0, s>>>(ids, ld, widths, wstride, max_w, lo, W, far0, (uint8_t*) kc, (uint8_t*) vc,
                                                       (const uint8_t*) hk, (const uint8_t*) hv, rk, rv, out);
    check("remap");
}

void after_append(void* kc, void* vc, void* hk, void* hv, size_t rk, size_t rv, int64_t p0, int T, int64_t W,
                  cudaStream_t s) {
    if (T <= 0) return;
    after_append_kernel<<<(unsigned) T, 32, 0, s>>>((uint8_t*) kc, (uint8_t*) vc, (uint8_t*) hk, (uint8_t*) hv, rk, rv,
                                                    p0, W);
    check("after_append");
}

}  // namespace strata::kernels::kvw
