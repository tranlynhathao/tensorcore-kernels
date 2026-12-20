// Correctness tests for tck::hgemm.
//
//   tck_test            all cases, every algorithm
//   tck_test --quick    small cases only (for compute-sanitizer, which is 10-100x slower)
//   tck_test --big      also the >2^31-element operand test (needs ~4.5 GB of device memory)
//   tck_test --filter S only cases whose name contains S
//
// Exit status 0 when every check passed, 1 otherwise.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "params.h"
#include "reference.cuh"
#include "tck/tck.h"

namespace {

using tck::Algo;
using tck::Status;

const Algo kAlgos[] = {
  Algo::kAuto,       Algo::kNaive,    Algo::kWmma,         Algo::kMma128x128,          Algo::kMma128x256,
  Algo::kMma256x128, Algo::kMma64x64, Algo::kMma128x128W8, Algo::kMma128x128NoSwizzle, Algo::kMma128x128SingleStage
};

constexpr unsigned short kSentinel = 0x7E5A; // a NaN payload no kernel produces
constexpr unsigned short kHalfNaN = 0x7FFF;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char *fmt, ...) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("%s  ", ok ? "PASS" : "FAIL");
  va_list args;
  va_start(args, fmt);
  std::vprintf(fmt, args);
  va_end(args);
  std::printf("\n");
  std::fflush(stdout);
}

template <class T> struct DevBuf {
  T *p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) { CUDA_CHECK(cudaMalloc(&p, (count ? count : 1) * sizeof(T))); }
  ~DevBuf() { cudaFree(p); }
  DevBuf(const DevBuf &) = delete;
  DevBuf &operator=(const DevBuf &) = delete;
  size_t bytes() const { return n * sizeof(T); }
};

// Elements a rows x cols matrix spans from the allocation start, including a leading offset.
size_t span(int64_t rows, int64_t cols, int64_t ld, int64_t offset) {
  if (rows <= 0 || cols <= 0) return size_t(offset) + 1;
  return size_t(offset + (rows - 1) * ld + cols);
}

// Counts elements of the C allocation outside the logical matrix that no longer hold the sentinel.
__global__ void stray_write_kernel(
    const __half *base, int64_t elems, int64_t offset, int64_t rows, int64_t cols, int64_t ld, unsigned long long *count
) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elems; i += stride) {
    const int64_t rel = i - offset;
    const bool inside = rel >= 0 && rel / ld < rows && rel % ld < cols;
    if (!inside && __half_as_ushort(base[i]) != kSentinel) atomicAdd(count, 1ull);
  }
}

unsigned long long
count_stray_writes(const __half *base, size_t elems, int64_t offset, int64_t rows, int64_t cols, int64_t ld) {
  DevBuf<unsigned long long> d(1);
  CUDA_CHECK(cudaMemset(d.p, 0, sizeof(unsigned long long)));
  stray_write_kernel<<<ref::grid_for(int64_t(elems)), 256>>>(base, int64_t(elems), offset, rows, cols, ld, d.p);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long h = 0;
  CUDA_CHECK(cudaMemcpy(&h, d.p, sizeof(h), cudaMemcpyDeviceToHost));
  return h;
}

ref::ExactStats compare_exact(const __half *C, int64_t ldc, int64_t row0, int64_t rows, int64_t n, const __half *R) {
  DevBuf<ref::ExactStats> d(1);
  ref::ExactStats init{ 0, ULLONG_MAX };
  CUDA_CHECK(cudaMemcpy(d.p, &init, sizeof(init), cudaMemcpyHostToDevice));
  ref::compare_exact_kernel<<<ref::grid_for(rows * n), 256>>>(C, ldc, row0, rows, n, R, d.p);
  CUDA_CHECK(cudaGetLastError());
  ref::ExactStats h{};
  CUDA_CHECK(cudaMemcpy(&h, d.p, sizeof(h), cudaMemcpyDeviceToHost));
  return h;
}

ref::NumericStats
compare_numeric(const __half *C, int64_t ldc, int64_t m, int64_t n, int64_t k, const double *R, const double *S) {
  DevBuf<ref::NumericStats> d(1);
  CUDA_CHECK(cudaMemset(d.p, 0, sizeof(ref::NumericStats)));
  ref::compare_numeric_kernel<<<ref::grid_for(m * n), 256>>>(C, ldc, m, n, k, R, S, d.p);
  CUDA_CHECK(cudaGetLastError());
  ref::NumericStats h{};
  CUDA_CHECK(cudaMemcpy(&h, d.p, sizeof(h), cudaMemcpyDeviceToHost));
  return h;
}

// ---------------------------------------------------------------------------------------------

struct Case {
  const char *name;
  int64_t m, n, k;
  bool exact = true;
  float alpha = 1.f, beta = 0.f;
  int lo = -2, hi = 2; // integer range of exact-mode inputs
  int64_t lda_extra = 0, ldb_extra = 0, ldc_extra = 0;
  int64_t a_off = 0, b_off = 0, c_off = 0; // element offsets from a 256-byte aligned allocation
  bool nan_ab = false;                     // A and B hold NaN: they must not be read (alpha == 0 or k == 0)
  int expect_vec = -1;                     // load path the case must exercise: 1 vector, 0 scalar, -1 either
  bool quick = true;                       // part of the --quick (sanitizer) subset
  // Fill the padding between rows of A and B with NaN instead of leaving it uninitialized: a
  // read past the end of a row then turns the result into NaN even when the extra value is
  // multiplied by a zero from the other operand.
  bool poison_pad = false;
};

std::vector<Case> make_cases() {
  std::vector<Case> cs;
  auto add = [&](Case c) { cs.push_back(c); };
  // Exact mode, vector load path.
  add({ "tile-sized 128x128x32", 128, 128, 32, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "square 256", 256, 256, 256, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "square 1024, wide range (FP16 rounding on store)", 1024, 1024, 1024, true, 1, 0, -8, 8, 0, 0, 0, 0, 0, 0,
        false, 1, false });
  add({ "square 2048", 2048, 2048, 2048, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1, false });
  add({ "ragged edges 129x136x72", 129, 136, 72, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "llm-like 77x4096x1024", 77, 4096, 1024, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1, false });
  add({ "gemv-like 1x512x512", 1, 512, 512, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "gemv-like 1x4096x4096", 1, 4096, 4096, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1, false });
  add({ "tall-skinny 4096x8x8", 4096, 8, 8, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "single k chunk 200x64x8", 200, 64, 8, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "padded lda/ldb, odd ldc 200x192x96", 200, 192, 96, true, 1, 0, -2, 2, 8, 16, 3, 0, 0, 0, false, 1 });
  add({ "alpha 0.5 beta -2", 256, 256, 256, true, 0.5f, -2.f, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "alpha -1 beta 1, ragged", 130, 136, 88, true, -1.f, 1.f, -2, 2, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "misaligned C (+1 element)", 160, 160, 64, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 1, false, 1 });
  // Exact mode, scalar load path.
  add({ "1x1x1", 1, 1, 1, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 0 });
  add({ "7x5x3", 7, 5, 3, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 0 });
  add({ "17x33x65", 17, 33, 65, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 0 });
  add({ "129x129x129", 129, 129, 129, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 0 });
  add({ "255x257x259", 255, 257, 259, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 0 });
  add({ "1000x1001x999", 1000, 1001, 999, true, 1, 0, -2, 2, 0, 0, 0, 0, 0, 0, false, 0, false });
  add({ "misaligned A (+1 element)", 256, 256, 256, true, 1, 0, -2, 2, 0, 0, 0, 1, 0, 0, false, 0 });
  add({ "misaligned B (+3 elements)", 192, 200, 136, true, 1, 0, -2, 2, 0, 0, 0, 0, 3, 0, false, 0 });
  add({ "odd lda", 96, 64, 64, true, 1, 0, -2, 2, 1, 0, 0, 0, 0, 0, false, 0 });
  add({ "poisoned padding, scalar path 100x72x37", 100, 72, 37, true, 1, 0, -2, 2, 3, 5, 0, 0, 0, 0, false, 0, true,
        true });
  add({ "poisoned padding, vector path 100x72x64", 100, 72, 64, true, 1, 0, -2, 2, 8, 8, 0, 0, 0, 0, false, 1, true,
        true });
  // Degenerate scaling: A and B hold NaN and must not be read.
  add({ "k=0, beta 2", 64, 64, 0, true, 1, 2.f, -2, 2, 0, 0, 0, 0, 0, 0, true, -1 });
  add({ "alpha 0, beta -1", 96, 80, 64, true, 0.f, -1.f, -2, 2, 0, 0, 0, 0, 0, 0, true, -1 });
  add({ "alpha 0, beta 0", 96, 80, 64, true, 0.f, 0.f, -2, 2, 0, 0, 0, 0, 0, 0, true, -1 });
  // Numeric mode.
  add({ "random 512", 512, 512, 512, false, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "random 1000", 1000, 1000, 1000, false, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, 1, false });
  add({ "random k=8192", 512, 512, 8192, false, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, 1, false });
  add({ "random ragged 333x777x1111", 333, 777, 1111, false, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, 0, false });
  add({ "random alpha 1.5 beta 0.75", 384, 384, 384, false, 1.5f, 0.75f, 0, 0, 0, 0, 0, 0, 0, 0, false, 1 });
  add({ "random small 96x80x40", 96, 80, 40, false, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, 1 });
  return cs;
}

void run_case(const Case &c, bool quick) {
  if (quick && !c.quick) return;
  const int64_t m = c.m, n = c.n, k = c.k;
  const int64_t lda = std::max<int64_t>(1, k) + c.lda_extra;
  const int64_t ldb = n + c.ldb_extra;
  const int64_t ldc = n + c.ldc_extra;
  const size_t a_elems = span(m, k, lda, c.a_off);
  const size_t b_elems = span(k, n, ldb, c.b_off);
  // C gets a guard band after its last row: an out-of-bounds store lands there (and is counted)
  // instead of in another allocation.
  const size_t c_elems = span(m, n, ldc, c.c_off) + size_t(2 * ldc + 64);
  DevBuf<__half> A(a_elems), B(b_elems), C(c_elems), C0(c_elems);
  __half *const a = A.p + c.a_off;
  __half *const b = B.p + c.b_off;
  __half *const cp = C.p + c.c_off;
  const __half *const c0 = C0.p + c.c_off;
  const uint64_t seed = std::hash<std::string>{}(c.name);

  if (c.poison_pad) {
    ref::fill_raw(A.p, int64_t(a_elems), kHalfNaN);
    ref::fill_raw(B.p, int64_t(b_elems), kHalfNaN);
  }
  if (c.nan_ab) {
    ref::fill(a, m, k, lda, 0, ref::Fill::kConst, NAN);
    ref::fill(b, k, n, ldb, 0, ref::Fill::kConst, NAN);
  } else if (c.exact) {
    ref::fill(a, m, k, lda, seed + 1, ref::Fill::kInt, float(c.lo), float(c.hi));
    ref::fill(b, k, n, ldb, seed + 2, ref::Fill::kInt, float(c.lo), float(c.hi));
  } else {
    ref::fill(a, m, k, lda, seed + 1, ref::Fill::kNormal, 1.f);
    ref::fill(b, k, n, ldb, seed + 2, ref::Fill::kNormal, 1.f);
  }
  ref::fill_raw(C.p, int64_t(c_elems), kSentinel);
  if (c.beta != 0.f) {
    ref::fill(cp, m, n, ldc, seed + 3, c.exact ? ref::Fill::kInt : ref::Fill::kNormal, c.exact ? -4.f : 1.f, 4.f);
  } else {
    ref::fill(cp, m, n, ldc, 0, ref::Fill::kConst, NAN); // must not be read
  }
  CUDA_CHECK(cudaMemcpy(C0.p, C.p, C.bytes(), cudaMemcpyDeviceToDevice));

  DevBuf<__half> R(c.exact ? size_t(m * n) : 1);
  DevBuf<double> RD(c.exact ? 1 : size_t(m * n)), SD(c.exact ? 1 : size_t(m * n));
  if (c.exact) {
    ref::reference_exact(a, lda, b, ldb, c0, ldc, 0, m, n, k, c.alpha, c.beta, R.p);
  } else {
    ref::reference_f64(a, lda, b, ldb, c0, ldc, m, n, k, c.alpha, c.beta, RD.p, SD.p);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  if (c.expect_vec >= 0) {
    tck::detail::GemmParams p{};
    p.A = a;
    p.B = b;
    p.lda = lda;
    p.ldb = ldb;
    p.k = int(k);
    p.n = int(n);
    const bool vec = tck::detail::vector_loads_ok(p);
    check(vec == bool(c.expect_vec), "%-44s exercises the %s load path", c.name, c.expect_vec ? "vector" : "scalar");
  }

  const double flops = 2.0 * double(m) * double(n) * double(k);
  for (Algo algo : kAlgos) {
    if (algo == Algo::kNaive && flops > 1.1e10) continue; // minutes on CUDA cores
    CUDA_CHECK(cudaMemcpy(C.p, C0.p, C.bytes(), cudaMemcpyDeviceToDevice));
    tck::HgemmOptions opt;
    opt.algo = algo;
    const Status st = tck::hgemm(m, n, k, c.alpha, a, lda, b, ldb, c.beta, cp, ldc, nullptr, opt);
    const cudaError_t sync = cudaDeviceSynchronize();
    if (st != Status::kSuccess || sync != cudaSuccess) {
      check(
          false, "%-44s %-22s status '%s', cuda '%s'", c.name, tck::algo_name(algo), tck::status_string(st),
          cudaGetErrorString(sync)
      );
      if (sync != cudaSuccess) std::exit(2); // the context is gone; later results mean nothing
      continue;
    }
    const unsigned long long stray = count_stray_writes(C.p, c_elems, c.c_off, m, n, ldc);
    if (c.exact) {
      const ref::ExactStats s = compare_exact(cp, ldc, 0, m, n, R.p);
      if (s.mismatches == 0 && stray == 0) {
        check(true, "%-44s %-22s bit-exact", c.name, tck::algo_name(algo));
      } else {
        check(
            false, "%-44s %-22s %llu mismatches (first at row %lld col %lld), %llu stray writes", c.name,
            tck::algo_name(algo), s.mismatches, s.mismatches ? (long long)(s.first / n) : -1LL,
            s.mismatches ? (long long)(s.first % n) : -1LL, stray
        );
      }
    } else {
      const ref::NumericStats s = compare_numeric(cp, ldc, m, n, k, RD.p, SD.p);
      const double rms = s.sum_ref2 > 0 ? std::sqrt(s.sum_err2 / s.sum_ref2) : 0.0;
      const bool ok = s.violations == 0 && rms <= 0x1p-10 && stray == 0;
      check(
          ok, "%-44s %-22s rms rel err %.2e, max err/bound %.3f, %llu over bound, %llu stray", c.name,
          tck::algo_name(algo), rms, s.max_ratio, s.violations, stray
      );
    }
  }
}

// ---------------------------------------------------------------------------------------------
// NaN and Inf propagation, against a host reference with IEEE semantics.

void run_special_values() {
  struct Shape {
    int m, n, k;
  };
  for (Shape sh : { Shape{ 64, 64, 64 }, Shape{ 65, 63, 61 } }) {
    const int m = sh.m, n = sh.n, k = sh.k;
    std::vector<__half> ha(size_t(m) * k), hb(size_t(k) * n);
    std::vector<float> fa(ha.size()), fb(hb.size());
    for (int i = 0; i < m * k; ++i) fa[i] = float((i * 7 + 3) % 3);     // 0..2
    for (int i = 0; i < k * n; ++i) fb[i] = float(1 + (i * 5 + 1) % 2); // 1..2
    fa[5 * k + 7] = NAN;                                                // row 5 -> NaN
    fa[9 * k + 3] = INFINITY;                                           // row 9 -> +Inf (B is positive)
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = __float2half_rn(fa[i]);
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = __float2half_rn(fb[i]);
    std::vector<unsigned short> want(size_t(m) * n);
    for (int r = 0; r < m; ++r)
      for (int col = 0; col < n; ++col) {
        double s = 0.0;
        for (int kk = 0; kk < k; ++kk) s += double(fa[r * k + kk]) * double(fb[kk * n + col]);
        want[r * n + col] = __half_as_ushort(__float2half_rn(float(s)));
      }
    DevBuf<__half> A(ha.size()), B(hb.size()), C(size_t(m) * n);
    CUDA_CHECK(cudaMemcpy(A.p, ha.data(), A.bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.p, hb.data(), B.bytes(), cudaMemcpyHostToDevice));
    for (Algo algo : kAlgos) {
      ref::fill_raw(C.p, int64_t(C.n), kHalfNaN);
      tck::HgemmOptions opt;
      opt.algo = algo;
      const Status st = tck::hgemm(m, n, k, 1.f, A.p, k, B.p, n, 0.f, C.p, n, nullptr, opt);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__half> got(C.n);
      CUDA_CHECK(cudaMemcpy(got.data(), C.p, C.bytes(), cudaMemcpyDeviceToHost));
      int bad = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        const unsigned short g = __half_as_ushort(got[i]), w = want[i];
        const bool g_nan = (g & 0x7c00) == 0x7c00 && (g & 0x03ff);
        const bool w_nan = (w & 0x7c00) == 0x7c00 && (w & 0x03ff);
        if (!(g == w || (g_nan && w_nan) || ((g & 0x7fff) == 0 && (w & 0x7fff) == 0))) ++bad;
      }
      check(
          st == Status::kSuccess && bad == 0, "NaN/Inf propagation %dx%dx%d %-22s %d wrong", m, n, k,
          tck::algo_name(algo), bad
      );
    }
  }
}

// ---------------------------------------------------------------------------------------------
// Argument validation: every bad call returns a status, leaves no CUDA error behind and keeps the
// context usable.

void run_validation() {
  const int64_t s = 64;
  DevBuf<__half> a(s * s), b(s * s), c(s * s);
  ref::fill(a.p, s, s, s, 11, ref::Fill::kInt, -2, 2);
  ref::fill(b.p, s, s, s, 12, ref::Fill::kInt, -2, 2);
  ref::fill(c.p, s, s, s, 13, ref::Fill::kInt, -2, 2);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__half> host(s * s);
  const __half *misaligned = reinterpret_cast<const __half *>(reinterpret_cast<const char *>(a.p) + 1);

  auto expect = [&](const char *what, Status want, Status got) {
    const cudaError_t pending = cudaGetLastError();
    check(
        got == want && pending == cudaSuccess, "validation: %-40s -> %s%s", what, tck::status_string(got),
        pending == cudaSuccess ? "" : " (left a CUDA error)"
    );
  };
  auto gemm = [&](int64_t m, int64_t n, int64_t k, const __half *A, int64_t lda, const __half *B, int64_t ldb,
                  __half *C, int64_t ldc, float alpha = 1.f, float beta = 0.f, tck::HgemmOptions opt = {}) {
    return tck::hgemm(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr, opt);
  };

  expect("negative m", Status::kInvalidValue, gemm(-1, s, s, a.p, s, b.p, s, c.p, s));
  expect(
      "k above INT32_MAX", Status::kInvalidValue,
      gemm(s, s, int64_t(INT32_MAX) + 1, a.p, int64_t(INT32_MAX) + 1, b.p, s, c.p, s)
  );
  expect("lda < k", Status::kInvalidValue, gemm(s, s, s, a.p, s - 1, b.p, s, c.p, s));
  expect("ldb < n", Status::kInvalidValue, gemm(s, s, s, a.p, s, b.p, s - 1, c.p, s));
  expect("ldc < n", Status::kInvalidValue, gemm(s, s, s, a.p, s, b.p, s, c.p, s - 1));
  expect("null A", Status::kInvalidValue, gemm(s, s, s, nullptr, s, b.p, s, c.p, s));
  expect("null C", Status::kInvalidValue, gemm(s, s, s, a.p, s, b.p, s, nullptr, s));
  expect("A not 2-byte aligned", Status::kInvalidValue, gemm(s, s, s, misaligned, s, b.p, s, c.p, s));
  expect("A in host memory", Status::kNotDeviceMemory, gemm(s, s, s, host.data(), s, b.p, s, c.p, s));
  expect("C in host memory", Status::kNotDeviceMemory, gemm(s, s, s, a.p, s, b.p, s, host.data(), s));
  expect("C == A", Status::kAliasing, gemm(s, s, s, a.p, s, b.p, s, a.p, s));
  expect("C overlaps the tail of B", Status::kAliasing, gemm(8, 8, s, a.p, s, b.p, s, b.p + (s - 1) * s, 8));
  expect("lda overflows the extent", Status::kInvalidValue, gemm(4, s, s, a.p, INT64_MAX / 2, b.p, s, c.p, s));
  // alpha = 0: only C is checked, so a C span that happens to cover A or B cannot turn this into
  // an aliasing result.
  expect(
      "C extent past the allocation end", Status::kNotDeviceMemory,
      gemm(s, s, s, a.p, s, b.p, s, c.p, int64_t(1) << 40, 0.f, 0.f)
  );
  {
    tck::HgemmOptions bad;
    bad.algo = static_cast<Algo>(99);
    expect("unknown algorithm", Status::kInvalidValue, gemm(s, s, s, a.p, s, b.p, s, c.p, s, 1, 0, bad));
    tck::HgemmOptions bad_group;
    bad_group.raster_group = 0;
    expect("raster_group 0", Status::kInvalidValue, gemm(s, s, s, a.p, s, b.p, s, c.p, s, 1, 0, bad_group));
  }
  expect("m = 0 with null pointers", Status::kSuccess, gemm(0, s, s, nullptr, s, nullptr, s, nullptr, s));
  expect("n = 0 with null pointers", Status::kSuccess, gemm(s, 0, s, nullptr, s, nullptr, 1, nullptr, 1));
  expect("alpha = 0 with null A and B", Status::kSuccess, gemm(s, s, s, nullptr, s, nullptr, s, c.p, s, 0.f, 1.f));
  expect("k = 0 with null A and B", Status::kSuccess, gemm(s, s, 0, nullptr, 1, nullptr, s, c.p, s));
  CUDA_CHECK(cudaDeviceSynchronize());

  // The context still works, and managed memory is accepted.
  __half *ma = nullptr, *mb = nullptr, *mc = nullptr;
  CUDA_CHECK(cudaMallocManaged(&ma, s * s * sizeof(__half)));
  CUDA_CHECK(cudaMallocManaged(&mb, s * s * sizeof(__half)));
  CUDA_CHECK(cudaMallocManaged(&mc, s * s * sizeof(__half)));
  for (int64_t i = 0; i < s * s; ++i) {
    ma[i] = __float2half_rn(float(i % 3 - 1));
    mb[i] = __float2half_rn(float(i % 5 - 2));
  }
  const Status st = gemm(s, s, s, ma, s, mb, s, mc, s);
  CUDA_CHECK(cudaDeviceSynchronize());
  int bad = 0;
  for (int64_t r = 0; r < s; ++r)
    for (int64_t col = 0; col < s; ++col) {
      double acc = 0;
      for (int64_t kk = 0; kk < s; ++kk) acc += double(__half2float(ma[r * s + kk])) * __half2float(mb[kk * s + col]);
      if (__half2float(mc[r * s + col]) != float(acc)) ++bad;
    }
  check(
      st == Status::kSuccess && bad == 0, "validation: %-40s -> %s, %d wrong", "managed memory after rejected calls",
      tck::status_string(st), bad
  );
  cudaFree(ma);
  cudaFree(mb);
  cudaFree(mc);
}

// ---------------------------------------------------------------------------------------------
// An A operand with more than 2^31 elements: offsets past INT32_MAX must be computed in 64 bits.

void run_big() {
  const int64_t m = (int64_t(1) << 19) + 64, n = 64, k = 4096; // m * k = 2^31 + 262144
  const int64_t check_rows = 256;
  std::printf(
      "big: A is %lld x %lld = %lld elements (%.2f GB)\n", (long long)m, (long long)k, (long long)(m * k),
      double(m * k) * 2 / 1e9
  );
  DevBuf<__half> A(size_t(m * k)), B(size_t(k * n)), C(size_t(m * n)), R(size_t(check_rows * n));
  ref::fill(A.p, m, k, k, 21, ref::Fill::kInt, -2, 2);
  ref::fill(B.p, k, n, n, 22, ref::Fill::kInt, -2, 2);
  for (Algo algo : { Algo::kAuto, Algo::kMma128x128, Algo::kMma64x64, Algo::kMma256x128, Algo::kWmma, Algo::kNaive }) {
    ref::fill_raw(C.p, m * n, kHalfNaN);
    tck::HgemmOptions opt;
    opt.algo = algo;
    const Status st = tck::hgemm(m, n, k, 1.f, A.p, k, B.p, n, 0.f, C.p, n, nullptr, opt);
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long mismatches = 0;
    for (int64_t row0 : { int64_t(0), m - check_rows }) {
      ref::reference_exact(A.p, k, B.p, n, nullptr, n, row0, check_rows, n, k, 1.f, 0.f, R.p);
      mismatches += compare_exact(C.p, n, row0, check_rows, n, R.p).mismatches;
    }
    check(
        st == Status::kSuccess && mismatches == 0, "big %lldx%lldx%lld %-22s first and last %lld rows: %llu mismatches",
        (long long)m, (long long)n, (long long)k, tck::algo_name(algo), (long long)check_rows, mismatches
    );
  }
}

} // namespace

int main(int argc, char **argv) {
  bool quick = false, big = false;
  std::string filter;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--quick"))
      quick = true;
    else if (!std::strcmp(argv[i], "--big"))
      big = true;
    else if (!std::strcmp(argv[i], "--filter") && i + 1 < argc)
      filter = argv[++i];
    else {
      std::fprintf(stderr, "usage: %s [--quick] [--big] [--filter SUBSTRING]\n", argv[0]);
      return 2;
    }
  }
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int runtime = 0, driver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  std::printf(
      "device: %s (sm_%d%d, %d SMs), runtime %d, driver %d%s\n", prop.name, prop.major, prop.minor,
      prop.multiProcessorCount, runtime, driver, quick ? ", quick" : ""
  );

  if (filter.empty()) {
    run_validation();
    run_special_values();
  }
  for (const Case &c : make_cases())
    if (filter.empty() || std::strstr(c.name, filter.c_str())) run_case(c, quick);
  if (big) run_big();

  std::printf("\n%d checks, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
