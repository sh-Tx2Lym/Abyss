// include/strata/kernels/hip_wmma12.hpp - A39: the gfx12 (RDNA4) WMMA as a part, for the kernels that are written
// for it (device code only; include from a .cu).  v_wmma_f32_16x16x16_f16, wave32, D = A B + C with F32 sums:
//   A (16 x 16, M x K): lane l holds row l % 16, k 8 (l / 16) .. + 7  (8 FP16 in a lane, one 16-byte read when rows
//                       are contiguous in k)
//   B (16 x 16, K x N): lane l holds column l % 16, k 8 (l / 16) .. + 7
//   D (16 x 16, M x N): lane l holds column l % 16, rows 8 (l / 16) .. + 7
// So a D's column (one lane pair: l, l ^ 16) is a B column of the next product with no shuffle: S^T = K Q^T leaves a
// query's scores in its lane pair, which is P^T's B operand of O^T = V^T P^T.
// Kernels give each lane its own 8 values (loaded at the lane's k offset), never an element-wise pick of a 16-wide
// vector by l / 16 (a select chain per element: ~2,200 v_cndmask in mla_attn_wmma2_kernel, glm_batch.cu's note).
// LDS: rows read 16 at a time at one k offset conflict when their stride is a multiple of 256 bytes - pad by 16 bytes.
#pragma once

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)

namespace strata::kernels::w12 {

typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_W12 1
#else
#define STRATA_W12 0
#endif

__device__ __forceinline__ f8 mma(const h8& a, const h8& b, const f8& c) {
#if STRATA_W12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ f8 zero8() { return (f8){0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }

}  // namespace strata::kernels::w12

#endif
