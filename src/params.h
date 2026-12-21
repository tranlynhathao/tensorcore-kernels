// Internal interface between the validated API and the kernels.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "tck/tck.h"

namespace tck::detail {

// A problem that already passed validation in api.cu: m, n, k > 0 and fit in int32, the operand
// extents do not overflow int64, and the tile grid fits in a 1-D launch.
struct GemmParams {
  const __half *A;
  const __half *B;
  __half *C;
  int64_t lda;
  int64_t ldb;
  int64_t ldc;
  int m;
  int n;
  int k;
  float alpha;
  float beta;
  int raster_group;
  bool c_pair_stores; // C rows are 4-byte aligned, so two adjacent columns can be stored as half2
};

// True when every 8-element chunk of A and B that a tile loads is either fully inside the matrix
// or fully outside it, and 16-byte aligned: the vector (128-bit) load path is then legal.
bool vector_loads_ok(const GemmParams &p) noexcept;

// Tiles of the given algorithm, for grid-size checks.
void tile_shape(Algo algo, int *bm, int *bn) noexcept;

cudaError_t launch_scale(const GemmParams &p, cudaStream_t stream) noexcept;
cudaError_t launch_naive(const GemmParams &p, cudaStream_t stream) noexcept;
cudaError_t launch_wmma(const GemmParams &p, cudaStream_t stream) noexcept;
cudaError_t launch_mma(const GemmParams &p, Algo algo, cudaStream_t stream) noexcept;

// Device memory of `device` at ptr and at ptr + bytes - 1 (or managed memory).
Status check_device_memory(const void *ptr, int64_t bytes, int device) noexcept;

} // namespace tck::detail
