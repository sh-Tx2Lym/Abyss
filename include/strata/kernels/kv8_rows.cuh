// include/strata/kernels/kv8_rows.cuh - A40: the int8 KV cache row at any head dim D, as a part (device code; include
// from a .cu).  The --kv int8 row of laguna_fast / inkling_fast (D 128: kRow8 136) generalised: D / 32 groups of 32
// dims, scale = max |x| / 127 (FP16), code = round(x / scale) - the D / 32 FP16 scales first, then the D codes in dim
// order: D + D / 16 bytes (D 512: 544 against FP16's 1024).
//   kv8_put    a thread a dim (a warp's 32 lanes one group, lane = d % 32): the group's scale and the thread's code
//   kv8_h8     8 codes and their scale as 8 FP16 (inkling_fast's: the bits of (half) (code * scale), no I2F)
//   kv8_f8     8 codes and their scale as 8 floats (code * scale in F32)
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::kernels::kv8 {

__host__ __device__ constexpr int row_bytes(int D) { return D + D / 16; }

/// thread d's value x into the row at b (D dims; d's warp holds dims 32 (d / 32) .. + 31, lane d % 32)
template <int D>
__device__ __forceinline__ void kv8_put(uint8_t* b, int d, float x) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
    reinterpret_cast<int8_t*>(b + D / 16)[d] = (int8_t) max(-127, min(127, __float2int_rn(x * id)));
    if ((d & 31) == 0) reinterpret_cast<__half*>(b)[d >> 5] = __float2half(sc);
}

/// the row's 16-byte piece c (dims 8 c .. 8 c + 7): its 8 codes and their group's scale
template <int D>
__device__ __forceinline__ void kv8_piece(const uint8_t* b, int c, uint2& w, __half& s) {
    w = reinterpret_cast<const uint2*>(b + D / 16)[c];
    s = reinterpret_cast<const __half*>(b)[c >> 2];
}

/// 8 int8 codes (w) times their FP16 scale as 8 FP16 values: each code ^ 0x80 under FP16's 1024 is 1152 + code
/// exactly, the subtraction exact, the product rounded once
__device__ __forceinline__ uint4 kv8_h8(uint2 w, __half s) {
    const __half2 s2 = __half2half2(s), k = __float2half2_rn(1152.0f);
    const uint32_t a = w.x ^ 0x80808080u, b = w.y ^ 0x80808080u;
    const auto h = [&](uint32_t x, uint32_t sel) {
        const uint32_t r = __byte_perm(x, 0x64646464u, sel);
        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&r), k), s2);
        return *reinterpret_cast<const uint32_t*>(&v);
    };
    return make_uint4(h(a, 0x4140), h(a, 0x4342), h(b, 0x4140), h(b, 0x4342));
}

/// 8 int8 codes times their scale as 8 floats (code * scale in F32)
__device__ __forceinline__ void kv8_f8(uint2 w, __half s, float* f) {
    const float sc = __half2float(s);
    const int8_t* c = reinterpret_cast<const int8_t*>(&w);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = (float) c[i] * sc;
}

}  // namespace strata::kernels::kv8
