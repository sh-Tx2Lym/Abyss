// include/strata/kernels/kv_window.hpp - A39 KV window: a layer's K / V cache whose authoritative copy is in pinned,
// device-mapped RAM (every cell, the VRAM cache's layout) and whose VRAM part is a ring of the last W cells plus a
// "far" area the selected older cells are read into, a token (or a verify window) at a time.
//
// The attention kernels stay as they are: they read rows `ids[j]` of a flat cache.  `remap` rewrites a selection's ids
// so they name VRAM rows - a cell inside the ring's window -> its ring row (cell % W), an older one -> a far row it is
// copied to from RAM (zero-copy reads over the link) - into another ids array the kernels get instead.
//
// VRAM rows of a windowed layer: [0, W) the ring (cell c at c % W), [W, W + spill) the rows a write window that crosses
// W's end lands in before `after_append` mirrors them to the ring's start, [far0, far0 + rows * ld) the far rows (row r
// of a selection, entry j -> far0 + r * ld + j).
//
// A part, not a model's: K and V are rows of `rk` / `rv` bytes a cell (any format, a multiple of 16 bytes; no V - an
// MLA latent: vc / hv null, rv 0); a selection is rows of cell ids (ids[r * ld + j], j < the row's width: QSA's
// steps[r * 4 + 3], DSA's n_sel).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::kvw {

/// For each row r < rows and entry j < its width (widths[r * wstride], device memory; widths null: max_w for every
/// row): id = ids[r * ld + j]; id > lo (in the ring's window) -> out = id % W; else out = far0 + r * ld + j and that
/// cell's K / V rows are copied from hk / hv (RAM, device-mapped) into kc / vc's row out.  max_w: an upper bound of the
/// widths (the grid).
void remap(const int32_t* ids, int ld, const int32_t* widths, int wstride, int rows, int max_w, int64_t lo, int64_t W,
           int64_t far0, void* kc, void* vc, const void* hk, const void* hv, size_t rk, size_t rv, int32_t* out,
           cudaStream_t s);

/// After a write of cells p0 .. p0 + T - 1 at VRAM rows (p0 % W) + t: each row to RAM (hk / hv row p0 + t), and a row
/// at W or past it also to its ring row (row - W).
void after_append(void* kc, void* vc, void* hk, void* hv, size_t rk, size_t rv, int64_t p0, int T, int64_t W,
                  cudaStream_t s);

}  // namespace strata::kernels::kvw
