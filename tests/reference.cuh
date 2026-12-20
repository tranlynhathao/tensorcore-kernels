// Test data, reference GEMMs and comparisons, shared by the test driver and the benchmark.
//
// Exact mode: A, B (and C when beta != 0) hold small integers, so every product and every partial
// sum is an integer far below 2^24 and FP32 accumulation is exact in any order. The reference sums
// in int64 and applies the library's epilogue, so a correct kernel must match it bit for bit
// (+0 and -0 are treated as equal). Any indexing, tiling or predication bug shows up as a mismatch.
//
// Numeric mode: normal random inputs. The reference sums in FP64 and also returns
// S = |alpha| * sum |a*b| + |beta * c|, from which a worst-case error bound follows:
//   pre-rounding error   E <= 2 (k + 3) 2^-23 S     (FP32 accumulation, any order; the factor 2
//                                                    covers hardware that truncates rather than
//                                                    rounds inside the tensor-core adder)
//   FP16 rounding        <= 2^-11 (|r| + E) + 2^-25
// The bound is loose on purpose: it must never fail for a correct kernel. The tight check is
// statistical: RMS(error) / RMS(reference) <= 2^-10, where FP16 output rounding alone gives
// about 2^-11 / sqrt(3).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#define CUDA_CHECK(expr)                                                                                               \
  do {                                                                                                                 \
    cudaError_t err_ = (expr);                                                                                         \
    if (err_ != cudaSuccess) {                                                                                         \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(err_));             \
      std::exit(2);                                                                                                    \
    }                                                                                                                  \
  } while (0)

namespace ref {

inline int grid_for(int64_t n, int threads = 256) {
  const int64_t blocks = (n + threads - 1) / threads;
  return static_cast<int>(blocks < (int64_t(1) << 20) ? (blocks > 0 ? blocks : 1) : (int64_t(1) << 20));
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

enum class Fill : int { kInt = 0, kNormal = 1, kConst = 2 };

// Fills the logical rows x cols region only; padding between rows stays untouched (and, for
// fresh allocations, uninitialized, so compute-sanitizer --tool initcheck flags any read of it).
// Values depend on (seed, row, col) only, not on the leading dimension or offset.
__global__ void
fill_kernel(__half *p, int64_t rows, int64_t cols, int64_t ld, uint64_t seed, Fill kind, float x, float y) {
  const int64_t total = rows * cols;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t r = i / cols, c = i % cols;
    const uint64_t h = splitmix64(seed * 0x2545F4914F6CDD1Dull ^ uint64_t(i));
    float v;
    if (kind == Fill::kInt) { // uniform integer in [x, y]
      const int lo = int(x), span = int(y) - int(x) + 1;
      v = float(lo + int(h % uint64_t(span)));
    } else if (kind == Fill::kNormal) { // x * N(0, 1)
      const double u1 = (double((h >> 11) & ((1ull << 52) - 1)) + 1.0) / 4503599627370497.0;
      const double u2 = double(splitmix64(h) >> 11) / 9007199254740992.0;
      v = float(x * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
    } else {
      v = x;
    }
    p[r * ld + c] = __float2half_rn(v);
  }
}

__global__ void fill_raw_kernel(__half *p, int64_t n, unsigned short bits) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) p[i] = __ushort_as_half(bits);
}

inline void fill(__half *p, int64_t rows, int64_t cols, int64_t ld, uint64_t seed, Fill kind, float x, float y = 0.f) {
  if (rows <= 0 || cols <= 0) return;
  fill_kernel<<<grid_for(rows * cols), 256>>>(p, rows, cols, ld, seed, kind, x, y);
  CUDA_CHECK(cudaGetLastError());
}

inline void fill_raw(__half *p, int64_t n, unsigned short bits) {
  if (n <= 0) return;
  fill_raw_kernel<<<grid_for(n), 256>>>(p, n, bits);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// References. One thread per output element of rows [row0, row0 + rows); outputs are compact
// (leading dimension n).

__global__ void ref_exact_kernel(
    const __half *A, int64_t lda, const __half *B, int64_t ldb, const __half *C0, int64_t ldc, int64_t row0,
    int64_t rows, int64_t n, int64_t k, float alpha, float beta, __half *R
) {
  const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= n) return;
  for (int64_t lr = int64_t(blockIdx.y) * blockDim.y + threadIdx.y; lr < rows; lr += int64_t(gridDim.y) * blockDim.y) {
    const int64_t row = row0 + lr;
    long long s = 0;
    if (k > 0 && alpha != 0.f) {
      for (int64_t kk = 0; kk < k; ++kk)
        s += (long long)__half2float(A[row * lda + kk]) * (long long)__half2float(B[kk * ldb + col]);
    }
    float out = (k > 0 && alpha != 0.f) ? alpha * float(s) : 0.f;
    if (beta != 0.f) out = fmaf(beta, __half2float(C0[row * ldc + col]), out);
    R[lr * n + col] = __float2half_rn(out);
  }
}

__global__ void ref_f64_kernel(
    const __half *A, int64_t lda, const __half *B, int64_t ldb, const __half *C0, int64_t ldc, int64_t m, int64_t n,
    int64_t k, float alpha, float beta, double *R, double *S
) {
  const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= n) return;
  for (int64_t row = int64_t(blockIdx.y) * blockDim.y + threadIdx.y; row < m; row += int64_t(gridDim.y) * blockDim.y) {
    double r = 0.0, s = 0.0;
    for (int64_t kk = 0; kk < k; ++kk) {
      const double ab = double(__half2float(A[row * lda + kk])) * double(__half2float(B[kk * ldb + col]));
      r += ab;
      s += fabs(ab);
    }
    r *= double(alpha);
    s *= fabs(double(alpha));
    if (beta != 0.f) {
      const double bc = double(beta) * double(__half2float(C0[row * ldc + col]));
      r += bc;
      s += fabs(bc);
    }
    R[row * n + col] = r;
    S[row * n + col] = s;
  }
}

inline void reference_exact(
    const __half *A, int64_t lda, const __half *B, int64_t ldb, const __half *C0, int64_t ldc, int64_t row0,
    int64_t rows, int64_t n, int64_t k, float alpha, float beta, __half *R
) {
  const dim3 block(32, 8);
  const int64_t gy = (rows + 7) / 8;
  const dim3 grid(static_cast<unsigned>((n + 31) / 32), static_cast<unsigned>(gy < 65535 ? gy : 65535));
  ref_exact_kernel<<<grid, block>>>(A, lda, B, ldb, C0, ldc, row0, rows, n, k, alpha, beta, R);
  CUDA_CHECK(cudaGetLastError());
}

inline void reference_f64(
    const __half *A, int64_t lda, const __half *B, int64_t ldb, const __half *C0, int64_t ldc, int64_t m, int64_t n,
    int64_t k, float alpha, float beta, double *R, double *S
) {
  const dim3 block(32, 8);
  const int64_t gy = (m + 7) / 8;
  const dim3 grid(static_cast<unsigned>((n + 31) / 32), static_cast<unsigned>(gy < 65535 ? gy : 65535));
  ref_f64_kernel<<<grid, block>>>(A, lda, B, ldb, C0, ldc, m, n, k, alpha, beta, R, S);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// Comparisons.

struct ExactStats {
  unsigned long long mismatches;
  unsigned long long first; // linear index (row * n + col, relative to row0) of the first one
};

__global__ void compare_exact_kernel(
    const __half *C, int64_t ldc, int64_t row0, int64_t rows, int64_t n, const __half *R, ExactStats *st
) {
  const int64_t total = rows * n;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const unsigned short got = __half_as_ushort(C[(row0 + i / n) * ldc + i % n]);
    const unsigned short want = __half_as_ushort(R[i]);
    const bool equal = got == want || ((got & 0x7fff) == 0 && (want & 0x7fff) == 0);
    if (!equal) {
      atomicAdd(&st->mismatches, 1ull);
      atomicMin(&st->first, static_cast<unsigned long long>(i));
    }
  }
}

struct NumericStats {
  unsigned long long violations; // elements outside the worst-case bound (or NaN)
  double sum_err2;
  double sum_ref2;
  float max_ratio; // max error / bound
  float max_abs_err;
};

__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ double warp_sum(double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Non-negative floats order like their bit patterns, so atomicMax on int works.
__device__ __forceinline__ void atomic_max_pos(float *addr, float v) {
  atomicMax(reinterpret_cast<int *>(addr), __float_as_int(v));
}

__global__ void compare_numeric_kernel(
    const __half *C, int64_t ldc, int64_t m, int64_t n, int64_t k, const double *R, const double *S, NumericStats *st
) {
  const int64_t total = m * n;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  double e2 = 0.0, r2 = 0.0;
  float max_ratio = 0.f, max_err = 0.f;
  unsigned long long bad = 0;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const double got = double(__half2float(C[(i / n) * ldc + i % n]));
    const double r = R[i];
    const double e_pre = 2.0 * double(k + 3) * 0x1p-23 * S[i];
    const double tol = e_pre + 0x1p-11 * (fabs(r) + e_pre) + 0x1p-25;
    const double err = fabs(got - r);
    if (!(err <= tol)) ++bad; // also true for NaN
    if (err == err) {
      e2 += err * err;
      max_ratio = fmaxf(max_ratio, float(err / tol));
      max_err = fmaxf(max_err, float(err));
    }
    r2 += r * r;
  }
  e2 = warp_sum(e2);
  r2 = warp_sum(r2);
  max_ratio = warp_max(max_ratio);
  max_err = warp_max(max_err);
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&st->sum_err2, e2);
    atomicAdd(&st->sum_ref2, r2);
    atomic_max_pos(&st->max_ratio, max_ratio);
    atomic_max_pos(&st->max_abs_err, max_err);
  }
  if (bad) atomicAdd(&st->violations, bad);
}

} // namespace ref
