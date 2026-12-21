// Tensor-core building blocks for sm_75: ldmatrix, mma.sync.m16n8k8 and the swizzled
// shared-memory layout both read from. Shared by the GEMM and the attention kernels.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>

namespace tck::detail {

__device__ __forceinline__ uint32_t smem_addr(const void *p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Four 8x8 b16 matrices; lanes 8i..8i+7 give the row addresses of matrix i.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const __half *p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const __half *p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p)));
#endif
}

// The same with a shared-memory address (bytes), so that constant offsets fold into the instruction.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
#endif
}

// D = A(16x8, row) * B(8x8, col) + D, FP16 inputs, FP32 accumulators.
//
// Fragment maps (PTX ISA, mma.m16n8k8 .f16): with g = lane / 4 and t = lane % 4,
//   A regs {a0, a1} hold rows g and g + 8, columns 2t, 2t + 1;
//   B reg  {b0}     holds k rows 2t, 2t + 1 of column g;
//   C      {c0c1, c2c3} rows g and g + 8, columns 2t, 2t + 1.
// The C fragment of one 16x8 tile has the layout of the A fragment of one 16x8 (k8) tile, so a
// product can feed the next mma from registers once it is packed to FP16.
__device__ __forceinline__ void mma_m16n8k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// ---------------------------------------------------------------------------------------------
// Shared-memory layouts, in units of 16-byte chunks (8 halves).
//
// ldmatrix reads 8 rows of one chunk column per 8x8 matrix; a 128-bit store from a warp writes
// 8 consecutive chunks per phase. Both are conflict-free when the 8 chunks land in 8 different
// 16-byte slots of a 128-byte line. The XOR swizzle permutes slots by the row so that this holds:
//   - 8 or more chunks per row: slot' = slot ^ (row % 8)
//   - 4 chunks per row (BK = 32): two rows share a 128-byte line, slot' = slot ^ (line % 8)
// Without the swizzle (the GEMM ablation), ldmatrix on a 64-byte-wide A tile is a 4-way bank
// conflict and on a 256-byte-wide B tile an 8-way one.

template <int COLS, bool kSwizzle> struct SmemLayout {
  static constexpr int kChunksPerRow = COLS / 8;
  static_assert(kChunksPerRow == 4 || kChunksPerRow % 8 == 0, "unsupported tile width");

  __device__ __forceinline__ static int offset(int row, int chunk) {
    if constexpr (!kSwizzle) {
      return row * COLS + chunk * 8;
    } else if constexpr (kChunksPerRow == 4) {
      const int line = row >> 1;
      const int slot = ((row & 1) << 2) | chunk;
      return (line * 8 + (slot ^ (line & 7))) * 8;
    } else {
      return (row * kChunksPerRow + ((chunk & ~7) | ((chunk & 7) ^ (row & 7)))) * 8;
    }
  }
};

} // namespace tck::detail
