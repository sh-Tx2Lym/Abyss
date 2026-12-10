// include/strata/kernels/gqa_decode.hpp - A40: a token's GQA attention over an FP16 cache, as a part (flash-decode).
//
// One query row (position p) of n_head heads, q head h on KV head h / G (G = n_head / n_kv), the keys at positions
// lo .. p (lo = p - window + 1 with a window, else 0), position j's K / V at cache row j % ring (FP16 [row][n_kv][hd]).
// out[h] = softmax_j(scale q[h] . K[j]) V[j].
//
// Block (KV head, split): the split's keys (a contiguous run of positions); its G q heads share every K / V row read.
//   1. the scores of the split's keys for the G heads into LDS (8 threads a key, q from LDS)
//   2. a warp a head: the split's max, exp, sum (the probabilities in place)
//   3. 8 dims a thread: the probabilities times V (a row read once for the G heads, 16-byte loads), key groups summed
// One split: out directly; more: the part rows (m, l, acc[hd]) and gqa_decode's combine (a block a head).  Fixed order
// everywhere: the same bits every run.  hd 128 / 256 / 512, G 1 / 2 / 4 / 8 / 16.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::kernels::gqad {

struct Args {
    const float* q;         // [n_head][hd]
    const uint16_t* kc;     // FP16 [ring][n_kv][hd]
    const uint16_t* vc;
    int64_t ring;
    int n_head, n_kv, hd;
    int64_t p;              // the query's position (it sees itself)
    int window;             // 0: every position
    float scale;
    float* part;            // gqa_decode_part_floats(n_head, hd, max_splits)
    int max_splits;
    float* out;             // [n_head][hd]
    int kv = 0;             // the cache rows: 0 FP16, 2 int8 (kv8_rows.cuh: hd + hd / 16 bytes a row)
};

/// The part rows' floats for up to max_splits splits
size_t part_floats(int n_head, int hd, int max_splits);
/// The attention of a's query (false: a shape not served or a launch failed - also counted in launch_errors).  ncu:
/// the device's compute units (the splits fill it twice over)
bool attend(const Args& a, int ncu, cudaStream_t s);
/// Kernel launches of this part that failed since the process started
int launch_errors();

}  // namespace strata::kernels::gqad
