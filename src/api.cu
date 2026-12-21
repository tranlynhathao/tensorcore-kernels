// Argument validation and dispatch. Nothing reaches a kernel until every check below has passed.

#include <algorithm>
#include <climits>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "params.h"
#include "tck/tck.h"

namespace tck {
namespace {

using detail::GemmParams;

constexpr int64_t kMaxDim = INT32_MAX;

// Bytes from the first to one past the last element of a rows x cols row-major matrix with
// leading dimension ld. rows, cols >= 1. False on int64 overflow.
bool span_bytes(int64_t rows, int64_t cols, int64_t ld, int64_t *bytes) {
  int64_t elems = 0;
  if (__builtin_mul_overflow(rows - 1, ld, &elems)) return false;
  if (__builtin_add_overflow(elems, cols, &elems)) return false;
  return !__builtin_mul_overflow(elems, int64_t(sizeof(__half)), bytes);
}

bool overlaps(const void *a, int64_t a_bytes, const void *b, int64_t b_bytes) {
  const auto a0 = reinterpret_cast<uintptr_t>(a);
  const auto b0 = reinterpret_cast<uintptr_t>(b);
  return a0 < b0 + uintptr_t(b_bytes) && b0 < a0 + uintptr_t(a_bytes);
}

bool is_valid_algo(Algo algo) {
  const int v = static_cast<int>(algo);
  return v >= static_cast<int>(Algo::kAuto) && v <= static_cast<int>(Algo::kMma128x128SingleStage);
}

bool is_mma(Algo algo) { return static_cast<int>(algo) >= static_cast<int>(Algo::kMma128x128); }

Algo pick_auto(int64_t m, int64_t n, int sm_count) {
  // The 128x128 tile reuses the most data per load; the 64x64 tile wastes less of a block when m
  // is small and runs 4x as many blocks when 128x128 tiles would leave SMs idle. Thresholds from
  // the T4 runs in results/ (square and decoder-layer shapes).
  const int64_t tiles128 = ((m + 127) / 128) * ((n + 127) / 128);
  if (m <= 64) return Algo::kMma64x64;
  return tiles128 >= int64_t(sm_count) ? Algo::kMma128x128 : Algo::kMma64x64;
}

} // namespace

namespace detail {

Status check_device_memory(const void *ptr, int64_t bytes, int device) noexcept {
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
    (void)cudaGetLastError(); // the failed query left a (non-sticky) error behind
    return Status::kNotDeviceMemory;
  }
  if (attr.type == cudaMemoryTypeManaged) return Status::kSuccess;
  if (attr.type != cudaMemoryTypeDevice || attr.device != device) return Status::kNotDeviceMemory;
  // The last byte must belong to device memory too. This catches the common slicing mistakes;
  // it cannot prove the whole span lies in one allocation.
  const auto *last = static_cast<const unsigned char *>(ptr) + (bytes - 1);
  cudaPointerAttributes last_attr{};
  if (cudaPointerGetAttributes(&last_attr, last) != cudaSuccess) {
    (void)cudaGetLastError();
    return Status::kNotDeviceMemory;
  }
  if (last_attr.type != cudaMemoryTypeDevice || last_attr.device != device) return Status::kNotDeviceMemory;
  return Status::kSuccess;
}

bool vector_loads_ok(const GemmParams &p) noexcept {
  const auto a = reinterpret_cast<uintptr_t>(p.A);
  const auto b = reinterpret_cast<uintptr_t>(p.B);
  return a % 16 == 0 && b % 16 == 0 && p.lda % 8 == 0 && p.ldb % 8 == 0 && p.k % 8 == 0 && p.n % 8 == 0;
}

} // namespace detail

const char *status_string(Status status) noexcept {
  switch (status) {
  case Status::kSuccess: return "success";
  case Status::kInvalidValue: return "invalid value";
  case Status::kAliasing: return "output overlaps an input";
  case Status::kNotDeviceMemory: return "pointer is not device memory of the current device";
  case Status::kUnsupportedDevice: return "algorithm not supported on this device";
  case Status::kCudaError: return "CUDA runtime error";
  }
  return "unknown status";
}

const char *algo_name(Algo algo) noexcept {
  switch (algo) {
  case Algo::kAuto: return "auto";
  case Algo::kNaive: return "naive";
  case Algo::kWmma: return "wmma";
  case Algo::kMma128x128: return "mma128x128";
  case Algo::kMma128x256: return "mma128x256";
  case Algo::kMma256x128: return "mma256x128";
  case Algo::kMma64x64: return "mma64x64";
  case Algo::kMma128x128W8: return "mma128x128w8";
  case Algo::kMma128x128NoSwizzle: return "mma128x128-noswizzle";
  case Algo::kMma128x128SingleStage: return "mma128x128-1stage";
  }
  return "unknown";
}

Algo auto_algo(int64_t m, int64_t n, int64_t /*k*/) noexcept {
  int device = 0;
  int sms = 40;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    (void)cudaGetLastError();
    sms = 40;
  }
  return pick_auto(m, n, sms);
}

Status hgemm(
    int64_t m, int64_t n, int64_t k, float alpha, const __half *A, int64_t lda, const __half *B, int64_t ldb,
    float beta, __half *C, int64_t ldc, cudaStream_t stream, const HgemmOptions &options
) noexcept {
  // Shape and options.
  if (m < 0 || n < 0 || k < 0 || m > kMaxDim || n > kMaxDim || k > kMaxDim) return Status::kInvalidValue;
  if (lda < std::max<int64_t>(1, k) || ldb < std::max<int64_t>(1, n) || ldc < std::max<int64_t>(1, n))
    return Status::kInvalidValue;
  if (!is_valid_algo(options.algo) || options.raster_group < 1) return Status::kInvalidValue;
  if (m == 0 || n == 0) return Status::kSuccess;

  const bool reads_ab = k > 0 && alpha != 0.f; // NaN alpha also reads A and B

  // Pointers: non-null, 2-byte aligned, extents representable.
  auto aligned2 = [](const void *p) { return reinterpret_cast<uintptr_t>(p) % alignof(__half) == 0; };
  int64_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
  if (C == nullptr || !aligned2(C) || !span_bytes(m, n, ldc, &c_bytes)) return Status::kInvalidValue;
  if (reads_ab) {
    if (A == nullptr || B == nullptr || !aligned2(A) || !aligned2(B)) return Status::kInvalidValue;
    if (!span_bytes(m, k, lda, &a_bytes) || !span_bytes(k, n, ldb, &b_bytes)) return Status::kInvalidValue;
    if (overlaps(C, c_bytes, A, a_bytes) || overlaps(C, c_bytes, B, b_bytes)) return Status::kAliasing;
  }

  // Device, memory and capability.
  int device = 0, major = 0, minor = 0, sms = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return Status::kCudaError;
  }
  if (Status s = detail::check_device_memory(C, c_bytes, device); s != Status::kSuccess) return s;
  if (reads_ab) {
    if (Status s = detail::check_device_memory(A, a_bytes, device); s != Status::kSuccess) return s;
    if (Status s = detail::check_device_memory(B, b_bytes, device); s != Status::kSuccess) return s;
  }

  Algo algo = options.algo == Algo::kAuto ? pick_auto(m, n, sms) : options.algo;
  const int cc = major * 10 + minor;
  if ((is_mma(algo) && cc < 75) || (algo == Algo::kWmma && cc < 70)) return Status::kUnsupportedDevice;

  GemmParams p{};
  p.A = A;
  p.B = B;
  p.C = C;
  p.lda = lda;
  p.ldb = ldb;
  p.ldc = ldc;
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.alpha = alpha;
  p.beta = beta;
  p.c_pair_stores = reinterpret_cast<uintptr_t>(C) % 4 == 0 && ldc % 2 == 0;

  cudaError_t err = cudaSuccess;
  if (!reads_ab) {
    err = detail::launch_scale(p, stream);
  } else {
    // The tile grid is launched in 1-D: its size must fit gridDim.x, and the raster group times
    // the tile columns must fit int (see detail::raster).
    int bm = 0, bn = 0;
    detail::tile_shape(algo, &bm, &bn);
    const int64_t tiles_m = (m + bm - 1) / bm;
    const int64_t tiles_n = (n + bn - 1) / bn;
    if (tiles_m * tiles_n > INT32_MAX) return Status::kInvalidValue;
    const int64_t group = std::min<int64_t>(options.raster_group, tiles_m);
    p.raster_group = static_cast<int>(std::min<int64_t>(group, INT32_MAX / tiles_n));
    switch (algo) {
    case Algo::kNaive: err = detail::launch_naive(p, stream); break;
    case Algo::kWmma: err = detail::launch_wmma(p, stream); break;
    default: err = detail::launch_mma(p, algo, stream); break;
    }
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return Status::kCudaError;
  }
  return Status::kSuccess;
}

} // namespace tck
