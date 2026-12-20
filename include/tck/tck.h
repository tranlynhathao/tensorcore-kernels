// tck: hand-written tensor-core kernels.
//
// First target: NVIDIA Tesla T4 (Turing, sm_75). All matrices are row-major FP16 in device memory;
// products are accumulated in FP32 and rounded to FP16 once, on store.
#pragma once

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace tck {

enum class Status : int {
  kSuccess = 0,
  kInvalidValue = 1,       // bad dimension, leading dimension, option, or a null or misaligned pointer
  kAliasing = 2,           // the output overlaps an input
  kNotDeviceMemory = 3,    // a pointer is not device or managed memory of the current device
  kUnsupportedDevice = 4,  // the algorithm needs a newer GPU
  kCudaError = 5,          // the CUDA runtime reported an error
};

// Kernel implementations. kAuto picks one from the problem shape.
enum class Algo : int {
  kAuto = 0,
  kNaive = 1,                   // one thread per output element, CUDA cores
  kWmma = 2,                    // WMMA API, 128x128x32 tile, padded shared memory, no pipelining
  kMma128x128 = 3,              // mma.sync + ldmatrix + XOR-swizzled shared memory + 2-stage pipeline
  kMma128x256 = 4,
  kMma256x128 = 5,
  kMma64x64 = 6,
  kMma128x128W8 = 7,            // 128x128 tile with 8 warps of 64x32
  // Ablations of kMma128x128, kept so that docs/optimization-log.md can be reproduced.
  kMma128x128NoSwizzle = 8,     // plain row-major shared memory (ldmatrix bank conflicts)
  kMma128x128SingleStage = 9,   // load, wait, compute: no overlap of global loads with math
};

struct HgemmOptions {
  Algo algo = Algo::kAuto;
  // Output tile rows launched next to each other, so that consecutive blocks reuse the same
  // columns of B from L2. 1 launches tiles in plain row order.
  int raster_group = 8;
};

const char* status_string(Status status) noexcept;
const char* algo_name(Algo algo) noexcept;

// The algorithm kAuto selects for an m x n x k problem on the current device.
Algo auto_algo(int64_t m, int64_t n, int64_t k) noexcept;

// C = alpha * A * B + beta * C
//
//   A: m x k, leading dimension lda >= max(1, k)
//   B: k x n, leading dimension ldb >= max(1, n)
//   C: m x n, leading dimension ldc >= max(1, n)
//
// Dimensions must fit in int32; offsets are computed in 64 bits. When beta == 0, C is only
// written, so it may hold anything (NaN included). When k == 0 or alpha == 0, A and B are not
// read and C = beta * C. When m == 0 or n == 0 the call does nothing and returns kSuccess.
//
// Every argument is checked before any work is queued: pointers must be 2-byte aligned device
// (or managed) memory of the current device, and C must not overlap A or B. A rejected call
// returns a status and leaves the CUDA context and C untouched. The call is asynchronous with
// respect to the host, ordered on `stream`.
Status hgemm(int64_t m, int64_t n, int64_t k, float alpha, const __half* A, int64_t lda,
             const __half* B, int64_t ldb, float beta, __half* C, int64_t ldc,
             cudaStream_t stream = nullptr, const HgemmOptions& options = {}) noexcept;

}  // namespace tck
