// Device building blocks shared by the kernels.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>

#include "params.h"

namespace tck::detail {

template <class T> __host__ __device__ constexpr T ceil_div(T a, T b) { return (a + b - 1) / b; }

__device__ __forceinline__ uint32_t pack_half2(__half lo, __half hi) {
  return uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
}

// ---------------------------------------------------------------------------------------------
// Epilogue: out = alpha * acc + beta * C_old, rounded to FP16 once. C is read only when beta != 0.

__device__ __forceinline__ void store_one(const GemmParams &p, __half *c, float acc) {
  float out = p.alpha * acc;
  if (p.beta != 0.f) out = fmaf(p.beta, __half2float(*c), out);
  *c = __float2half_rn(out);
}

// Stores columns col and col + 1 of one row, skipping what lies outside the matrix.
__device__ __forceinline__ void store_pair(const GemmParams &p, int64_t row, int64_t col, float v0, float v1) {
  if (row >= p.m || col >= p.n) return;
  __half *c = p.C + row * p.ldc + col;
  const bool second = col + 1 < p.n;
  if (second && p.c_pair_stores) {
    float o0 = p.alpha * v0;
    float o1 = p.alpha * v1;
    if (p.beta != 0.f) {
      const __half2 old = *reinterpret_cast<const __half2 *>(c);
      o0 = fmaf(p.beta, __low2float(old), o0);
      o1 = fmaf(p.beta, __high2float(old), o1);
    }
    *reinterpret_cast<__half2 *>(c) = __floats2half2_rn(o0, o1);
  } else {
    store_one(p, c, v0);
    if (second) store_one(p, c + 1, v1);
  }
}

// ---------------------------------------------------------------------------------------------
// Grouped tile order: `group` tile rows are walked column by column, so the blocks that run at
// the same time share columns of B (and rows of A) in L2.

__device__ __forceinline__ void raster(int pid, int tiles_m, int tiles_n, int group, int &tile_m, int &tile_n) {
  const int per_group = group * tiles_n;
  const int group_id = pid / per_group;
  const int first = group_id * group;
  const int size = min(tiles_m - first, group);
  const int local = pid - group_id * per_group;
  tile_m = first + local % size;
  tile_n = local / size;
}

// ---------------------------------------------------------------------------------------------
// Global -> register -> shared memory tile copy.
//
// A ROWS x COLS tile of a row-major matrix is split into 16-byte chunks (8 halves). Thread t
// owns chunks t, t + NT, t + 2*NT, ...; consecutive threads take consecutive chunks of a row, so
// a warp reads whole 64- or 128-byte row segments. Elements outside the matrix are read as 0.
//
// kVec: one 128-bit load per chunk. Legal only when vector_loads_ok() holds (each chunk is fully
// in or fully out, 16-byte aligned). Otherwise every element is loaded and bounds-checked
// on its own, which handles any shape, leading dimension and 2-byte alignment.

template <int ROWS, int COLS, int NT, bool kVec> struct TileLoader {
  static_assert(COLS % 8 == 0, "tile width must be a multiple of 8 halves");
  static constexpr int kChunksPerRow = COLS / 8;
  static constexpr int kChunks = ROWS * kChunksPerRow;
  static_assert(kChunks % NT == 0, "tile chunks must divide evenly among the threads");
  static constexpr int kPerThread = kChunks / NT;

  uint4 regs[kPerThread];

  // g: the tile's top-left element. rows_left / cols_left: valid rows / columns from there.
  __device__ __forceinline__ void
  load(const __half *__restrict__ g, int64_t ld, int rows_left, int cols_left, int tid) {
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int id = tid + i * NT;
      const int r = id / kChunksPerRow;
      const int c = (id % kChunksPerRow) * 8;
      if constexpr (kVec) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < rows_left && c < cols_left) { v = __ldg(reinterpret_cast<const uint4 *>(g + int64_t(r) * ld + c)); }
        regs[i] = v;
      } else {
        const bool row_ok = r < rows_left;
        const __half *src = g + int64_t(row_ok ? r : 0) * ld;
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c0 = c + 2 * e;
          const __half lo = (row_ok && c0 < cols_left) ? src[c0] : __ushort_as_half(0);
          const __half hi = (row_ok && c0 + 1 < cols_left) ? src[c0 + 1] : __ushort_as_half(0);
          w[e] = pack_half2(lo, hi);
        }
        regs[i] = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  }

  // offset(row, chunk) -> element offset of that chunk in shared memory.
  template <class Offset> __device__ __forceinline__ void store(__half *smem, Offset offset, int tid) const {
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      const int id = tid + i * NT;
      *reinterpret_cast<uint4 *>(smem + offset(id / kChunksPerRow, id % kChunksPerRow)) = regs[i];
    }
  }
};

} // namespace tck::detail
