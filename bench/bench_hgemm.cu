// tck::hgemm against cuBLAS on the same GPU.
//
//   tck_bench --suite square|llm|ablation|all [--reps N] [--warmup N] [--out DIR]
//   tck_bench --accuracy [--out DIR]
//   tck_bench --once M N K [--once-reps N]   runs cuBLAS and each kernel N times (default 1),
//                                             for Nsight Compute; see below
//   tck_bench --list-shapes square|llm       prints "tag m n k" per line, for scripts
//
// Method: inputs ~ N(0, 1); every implementation is first checked against cuBLAS (relative L2
// difference <= 2^-9, no NaN) and is not timed if it fails. Then, for each repetition, each
// implementation runs once in turn, each run preceded by a 64 MiB memset that evicts the 4 MiB L2
// and timed alone with CUDA events. The T4 runs at its 70 W power cap under tensor-core load, so
// its clock moves with power and temperature, and a locked clock is overridden by the cap (see
// scripts/clock_probe.py). Two things keep the comparison fair anyway: the order of the
// implementations is shuffled every repetition (fixed seed), so no kernel always follows the same
// one and inherits the clock that kernel left behind; and the speed against cuBLAS is the median
// over repetitions of t_cuBLAS / t_kernel measured within the same repetition (paired), which
// cancels drift that is slower than one repetition. Reported: median, min and 90th percentile
// time; TFLOPS = 2mnk / median time. cuBLAS runs cublasGemmEx with FP16 inputs and output and
// FP32 compute (CUBLAS_COMPUTE_32F), the same arithmetic as tck.
//
// --once prints "impl NAME" and launches the empty kernel tck_bench_marker before each
// implementation, and once more at the end. A profiler then sees every kernel an implementation
// launches (cuBLAS may launch more than one) between two markers, in the printed order; the
// kernels before the first marker fill the inputs. scripts/summarize.py relies on this.

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "reference.cuh"
#include "tck/tck.h"

namespace {

using tck::Algo;

#define CUBLAS_CHECK(expr)                                                                 \
  do {                                                                                     \
    cublasStatus_t st_ = (expr);                                                           \
    if (st_ != CUBLAS_STATUS_SUCCESS) {                                                    \
      std::fprintf(stderr, "%s:%d: %s failed: %d\n", __FILE__, __LINE__, #expr, int(st_)); \
      std::exit(2);                                                                        \
    }                                                                                      \
  } while (0)

struct Shape {
  int64_t m, n, k;
  std::string tag;
};

std::vector<Shape> square_shapes() {
  std::vector<Shape> v;
  for (int64_t s : {256, 512, 1024, 2048, 3072, 4096, 6144, 8192}) v.push_back({s, s, s, "square"});
  return v;
}

// Linear layers of an 8B-parameter decoder (hidden 4096, 8 KV heads of 128, MLP 14336) at 16, 256
// and 2048 tokens: Y[tokens x out] = X[tokens x in] * W[in x out].
std::vector<Shape> llm_shapes() {
  std::vector<Shape> v;
  for (int64_t t : {16, 256, 2048}) {
    v.push_back({t, 6144, 4096, "qkv_proj"});
    v.push_back({t, 4096, 4096, "o_proj"});
    v.push_back({t, 28672, 4096, "gate_up_proj"});
    v.push_back({t, 4096, 14336, "down_proj"});
  }
  return v;
}

std::vector<Shape> ablation_shapes() {
  return {{2048, 2048, 2048, "square"}, {4096, 4096, 4096, "square"}};
}

__global__ void tck_bench_marker() {}

struct Impl {
  std::string name;
  std::function<void(const __half*, const __half*, __half*, int64_t, int64_t, int64_t)> run;
};

__global__ void diff_kernel(const __half* c, const __half* r, int64_t total, double* sums,
                            unsigned long long* nans) {
  double d2 = 0, r2 = 0;
  unsigned long long bad = 0;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const double x = __half2float(c[i]), y = __half2float(r[i]);
    if (!(x == x) || isinf(x)) ++bad;
    else d2 += (x - y) * (x - y);
    r2 += y * y;
  }
  d2 = ref::warp_sum(d2);
  r2 = ref::warp_sum(r2);
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&sums[0], d2);
    atomicAdd(&sums[1], r2);
  }
  if (bad) atomicAdd(nans, bad);
}

// Relative L2 difference, or +inf when c holds NaN or Inf.
double rel_diff(const __half* c, const __half* r, int64_t total) {
  double* sums = nullptr;
  unsigned long long* nans = nullptr;
  CUDA_CHECK(cudaMalloc(&sums, 2 * sizeof(double)));
  CUDA_CHECK(cudaMalloc(&nans, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(sums, 0, 2 * sizeof(double)));
  CUDA_CHECK(cudaMemset(nans, 0, sizeof(unsigned long long)));
  diff_kernel<<<ref::grid_for(total), 256>>>(c, r, total, sums, nans);
  CUDA_CHECK(cudaGetLastError());
  double h[2];
  unsigned long long hn = 0;
  CUDA_CHECK(cudaMemcpy(h, sums, sizeof(h), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&hn, nans, sizeof(hn), cudaMemcpyDeviceToHost));
  cudaFree(sums);
  cudaFree(nans);
  if (hn) return INFINITY;
  return h[1] > 0 ? std::sqrt(h[0] / h[1]) : 0.0;
}

double percentile(std::vector<float> v, double q) {
  std::sort(v.begin(), v.end());
  const double pos = q * double(v.size() - 1);
  const size_t lo = size_t(pos);
  const size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - double(lo));
}

std::string json_escape(const char* s) {
  std::string out;
  for (; *s; ++s) {
    if (*s == '"' || *s == '\\') out += '\\';
    out += *s;
  }
  return out;
}

struct Bench {
  cublasHandle_t handle{};
  std::vector<Algo> algos;
  int reps = 30;
  int warmup = 5;
  FILE* csv = nullptr;
  __half* flush = nullptr;
  size_t flush_bytes = size_t(64) << 20;

  std::vector<Impl> impls(const Shape& s) const {
    std::vector<Impl> v;
    cublasHandle_t h = handle;
    v.push_back({"cublas", [h](const __half* A, const __half* B, __half* C, int64_t m, int64_t n,
                               int64_t k) {
                   const float one = 1.f, zero = 0.f;
                   // Row-major C = A B is column-major C^T = B^T A^T.
                   CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k),
                                             &one, B, CUDA_R_16F, int(n), A, CUDA_R_16F, int(k),
                                             &zero, C, CUDA_R_16F, int(n), CUBLAS_COMPUTE_32F,
                                             CUBLAS_GEMM_DEFAULT));
                 }});
    const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
    for (Algo a : algos) {
      if (a == Algo::kNaive && flops > 1.8e10) continue;
      v.push_back({tck::algo_name(a), [a](const __half* A, const __half* B, __half* C, int64_t m,
                                          int64_t n, int64_t k) {
                     tck::HgemmOptions opt;
                     opt.algo = a;
                     const tck::Status st = tck::hgemm(m, n, k, 1.f, A, k, B, n, 0.f, C, n, nullptr, opt);
                     if (st != tck::Status::kSuccess) {
                       std::fprintf(stderr, "tck::hgemm failed: %s\n", tck::status_string(st));
                       std::exit(2);
                     }
                   }});
    }
    return v;
  }

  // Each implementation `reps` times between markers, nothing timed: for Nsight Compute.
  void run_once(const Shape& s, int reps) {
    __half *A = nullptr, *B = nullptr, *C = nullptr;
    CUDA_CHECK(cudaMalloc(&A, size_t(s.m * s.k) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&B, size_t(s.k * s.n) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&C, size_t(s.m * s.n) * sizeof(__half)));
    ref::fill(A, s.m, s.k, s.k, 1, ref::Fill::kNormal, 1.f);
    ref::fill(B, s.k, s.n, s.n, 2, ref::Fill::kNormal, 1.f);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const Impl& impl : impls(s)) {
      std::printf("impl %s\n", impl.name.c_str());
      std::fflush(stdout);
      tck_bench_marker<<<1, 1>>>();
      for (int r = 0; r < reps; ++r) impl.run(A, B, C, s.m, s.n, s.k);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    tck_bench_marker<<<1, 1>>>();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
  }

  void run_shape(const std::string& suite, const Shape& s) {
    const int64_t m = s.m, n = s.n, k = s.k;
    __half *A = nullptr, *B = nullptr, *C = nullptr, *R = nullptr;
    CUDA_CHECK(cudaMalloc(&A, size_t(m * k) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&B, size_t(k * n) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&C, size_t(m * n) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&R, size_t(m * n) * sizeof(__half)));
    ref::fill(A, m, k, k, 1, ref::Fill::kNormal, 1.f);
    ref::fill(B, k, n, n, 2, ref::Fill::kNormal, 1.f);

    std::vector<Impl> list = impls(s);
    list[0].run(A, B, R, m, n, k);  // the cuBLAS result is the reference for the check below
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<bool> ok(list.size(), true);
    std::vector<double> diff(list.size(), 0.0);
    for (size_t i = 1; i < list.size(); ++i) {
      CUDA_CHECK(cudaMemset(C, 0xff, size_t(m * n) * sizeof(__half)));  // NaN
      list[i].run(A, B, C, m, n, k);
      CUDA_CHECK(cudaDeviceSynchronize());
      diff[i] = rel_diff(C, R, m * n);
      ok[i] = diff[i] <= 0x1p-9;
    }

    const int total = warmup + reps;
    std::vector<std::vector<cudaEvent_t>> start(list.size()), stop(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
      start[i].resize(total);
      stop[i].resize(total);
      for (int r = 0; r < total; ++r) {
        CUDA_CHECK(cudaEventCreate(&start[i][r]));
        CUDA_CHECK(cudaEventCreate(&stop[i][r]));
      }
    }
    std::vector<size_t> order(list.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::mt19937 rng(20261220u);
    for (int r = 0; r < total; ++r) {
      std::shuffle(order.begin(), order.end(), rng);
      for (const size_t i : order) {
        if (!ok[i]) continue;
        CUDA_CHECK(cudaMemsetAsync(flush, r & 0xff, flush_bytes));
        CUDA_CHECK(cudaEventRecord(start[i][r]));
        list[i].run(A, B, C, m, n, k);
        CUDA_CHECK(cudaEventRecord(stop[i][r]));
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const double flops = 2.0 * double(m) * double(n) * double(k);
    std::vector<float> cublas_ms;
    std::printf("%s %-12s m=%-5lld n=%-5lld k=%-5lld\n", suite.c_str(), s.tag.c_str(), (long long)m,
                (long long)n, (long long)k);
    for (size_t i = 0; i < list.size(); ++i) {
      if (!ok[i]) {
        std::printf("    %-22s MISMATCH vs cuBLAS (rel L2 %.3e), not timed\n", list[i].name.c_str(), diff[i]);
        if (csv)
          std::fprintf(csv, "%s,%s,%lld,%lld,%lld,%s,,,,,,%.3e,mismatch\n", suite.c_str(), s.tag.c_str(),
                       (long long)m, (long long)n, (long long)k, list[i].name.c_str(), diff[i]);
        continue;
      }
      std::vector<float> ms;
      for (int r = warmup; r < total; ++r) {
        float t = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&t, start[i][r], stop[i][r]));
        ms.push_back(t);
      }
      if (i == 0) cublas_ms = ms;
      std::vector<float> paired(ms.size());
      for (size_t r = 0; r < ms.size(); ++r) paired[r] = cublas_ms[r] / ms[r];
      const double med = percentile(ms, 0.5), lo = percentile(ms, 0.0), p90 = percentile(ms, 0.9);
      const double tflops = flops / (med * 1e-3) / 1e12;
      const double vs = percentile(paired, 0.5);
      std::printf("    %-22s %9.4f ms  %7.2f TFLOPS  %6.1f%% of cuBLAS  (min %.4f, p90 %.4f)\n",
                  list[i].name.c_str(), med, tflops, 100.0 * vs, lo, p90);
      if (csv)
        std::fprintf(csv, "%s,%s,%lld,%lld,%lld,%s,%.5f,%.5f,%.5f,%.3f,%.4f,%.3e,ok\n", suite.c_str(),
                     s.tag.c_str(), (long long)m, (long long)n, (long long)k, list[i].name.c_str(),
                     med, lo, p90, tflops, vs, diff[i]);
    }
    std::fflush(stdout);
    if (csv) std::fflush(csv);
    for (size_t i = 0; i < list.size(); ++i)
      for (int r = 0; r < total; ++r) {
        cudaEventDestroy(start[i][r]);
        cudaEventDestroy(stop[i][r]);
      }
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    cudaFree(R);
  }
};

// Error against an FP64 reference, for cuBLAS and tck, on the same inputs.
void run_accuracy(cublasHandle_t handle, FILE* out) {
  const Shape shapes[] = {{1024, 1024, 1024, "square"}, {2048, 2048, 8192, "long-k"},
                          {4096, 4096, 4096, "square"}};
  if (out) std::fprintf(out, "m,n,k,impl,rms_rel_err,max_abs_err,max_err_over_bound,over_bound\n");
  for (const Shape& s : shapes) {
    const int64_t m = s.m, n = s.n, k = s.k;
    __half *A, *B, *C;
    double *R, *S;
    CUDA_CHECK(cudaMalloc(&A, size_t(m * k) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&B, size_t(k * n) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&C, size_t(m * n) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&R, size_t(m * n) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&S, size_t(m * n) * sizeof(double)));
    ref::fill(A, m, k, k, 31, ref::Fill::kNormal, 1.f);
    ref::fill(B, k, n, n, 32, ref::Fill::kNormal, 1.f);
    ref::reference_f64(A, k, B, n, nullptr, n, m, n, k, 1.f, 0.f, R, S);
    for (const char* impl : {"cublas", "tck-auto"}) {
      if (!std::strcmp(impl, "cublas")) {
        const float one = 1.f, zero = 0.f;
        CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &one, B,
                                  CUDA_R_16F, int(n), A, CUDA_R_16F, int(k), &zero, C, CUDA_R_16F,
                                  int(n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      } else if (tck::hgemm(m, n, k, 1.f, A, k, B, n, 0.f, C, n) != tck::Status::kSuccess) {
        std::fprintf(stderr, "tck::hgemm failed\n");
        std::exit(2);
      }
      ref::NumericStats* d = nullptr;
      CUDA_CHECK(cudaMalloc(&d, sizeof(*d)));
      CUDA_CHECK(cudaMemset(d, 0, sizeof(*d)));
      ref::compare_numeric_kernel<<<ref::grid_for(m * n), 256>>>(C, n, m, n, k, R, S, d);
      CUDA_CHECK(cudaGetLastError());
      ref::NumericStats h{};
      CUDA_CHECK(cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost));
      cudaFree(d);
      const double rms = std::sqrt(h.sum_err2 / h.sum_ref2);
      std::printf("accuracy %5lldx%5lldx%5lld %-9s rms rel err %.3e  max abs err %.3e  max err/bound %.4f  over bound %llu\n",
                  (long long)m, (long long)n, (long long)k, impl, rms, h.max_abs_err, h.max_ratio,
                  h.violations);
      if (out)
        std::fprintf(out, "%lld,%lld,%lld,%s,%.4e,%.4e,%.5f,%llu\n", (long long)m, (long long)n,
                     (long long)k, impl, rms, h.max_abs_err, h.max_ratio, h.violations);
    }
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    cudaFree(R);
    cudaFree(S);
  }
}

void write_env(const std::string& path, cublasHandle_t handle) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  int device = 0, runtime = 0, driver = 0, cublas = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  CUBLAS_CHECK(cublasGetVersion(handle, &cublas));
  std::fprintf(f,
               "{\n  \"device\": \"%s\",\n  \"compute_capability\": \"%d.%d\",\n  \"sms\": %d,\n"
               "  \"memory_gib\": %.2f,\n  \"l2_bytes\": %d,\n  \"cuda_runtime\": %d,\n"
               "  \"cuda_driver\": %d,\n  \"cublas\": %d\n}\n",
               json_escape(prop.name).c_str(), prop.major, prop.minor, prop.multiProcessorCount,
               double(prop.totalGlobalMem) / (1 << 30), prop.l2CacheSize, runtime, driver, cublas);
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  std::string suite = "square", out_dir;
  bool accuracy = false;
  Shape once{0, 0, 0, "once"};
  int once_reps = 1;
  std::string list_shapes;
  Bench bench;
  bench.algos = {Algo::kAuto, Algo::kNaive, Algo::kWmma, Algo::kMma128x128, Algo::kMma128x256,
                 Algo::kMma256x128, Algo::kMma64x64, Algo::kMma128x128W8};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--suite" && i + 1 < argc) suite = argv[++i];
    else if (a == "--reps" && i + 1 < argc) bench.reps = std::max(1, std::atoi(argv[++i]));
    else if (a == "--warmup" && i + 1 < argc) bench.warmup = std::max(0, std::atoi(argv[++i]));
    else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
    else if (a == "--accuracy") accuracy = true;
    else if (a == "--once-reps" && i + 1 < argc) once_reps = std::max(1, std::atoi(argv[++i]));
    else if (a == "--list-shapes" && i + 1 < argc) list_shapes = argv[++i];
    else if (a == "--once" && i + 3 < argc) {
      once.m = std::atoll(argv[++i]);
      once.n = std::atoll(argv[++i]);
      once.k = std::atoll(argv[++i]);
    }
    else {
      std::fprintf(stderr, "usage: %s [--suite square|llm|ablation|all] [--reps N] [--warmup N] "
                           "[--accuracy] [--once M N K [--once-reps N]] [--list-shapes square|llm] [--out DIR]\n",
                   argv[0]);
      return 2;
    }
  }
  if (!list_shapes.empty()) {
    if (list_shapes != "square" && list_shapes != "llm") {
      std::fprintf(stderr, "--list-shapes takes square or llm\n");
      return 2;
    }
    for (const Shape& s : list_shapes == "square" ? square_shapes() : llm_shapes())
      std::printf("%s %lld %lld %lld\n", s.tag.c_str(), (long long)s.m, (long long)s.n, (long long)s.k);
    return 0;
  }
  CUBLAS_CHECK(cublasCreate(&bench.handle));
  if (!out_dir.empty()) {
    mkdir(out_dir.c_str(), 0755);
    write_env(out_dir + "/env.json", bench.handle);
  }

  if (once.m > 0 && once.n > 0 && once.k > 0) {
    bench.algos = {Algo::kAuto,      Algo::kWmma,       Algo::kMma128x128NoSwizzle,
                   Algo::kMma128x128SingleStage, Algo::kMma128x128, Algo::kMma128x256,
                   Algo::kMma256x128, Algo::kMma64x64, Algo::kMma128x128W8};
    bench.run_once(once, once_reps);
    cublasDestroy(bench.handle);
    return 0;
  }
  if (accuracy) {
    FILE* f = out_dir.empty() ? nullptr : std::fopen((out_dir + "/accuracy.csv").c_str(), "w");
    run_accuracy(bench.handle, f);
    if (f) std::fclose(f);
    cublasDestroy(bench.handle);
    return 0;
  }

  CUDA_CHECK(cudaMalloc(&bench.flush, bench.flush_bytes));
  if (!out_dir.empty()) {
    bench.csv = std::fopen((out_dir + "/bench-" + suite + ".csv").c_str(), "w");
    if (bench.csv)
      std::fprintf(bench.csv, "suite,tag,m,n,k,impl,median_ms,min_ms,p90_ms,tflops,vs_cublas,rel_l2_vs_cublas,status\n");
  }
  auto run = [&](const std::string& name, const std::vector<Shape>& shapes) {
    for (const Shape& s : shapes) bench.run_shape(name, s);
  };
  if (suite == "square" || suite == "all") run("square", square_shapes());
  if (suite == "llm" || suite == "all") run("llm", llm_shapes());
  if (suite == "ablation" || suite == "all") {
    std::vector<Algo> saved = bench.algos;
    bench.algos = {Algo::kNaive, Algo::kWmma, Algo::kMma128x128NoSwizzle,
                   Algo::kMma128x128SingleStage, Algo::kMma128x128};
    run("ablation", ablation_shapes());
    bench.algos = saved;
  }
  if (bench.csv) std::fclose(bench.csv);
  cudaFree(bench.flush);
  cublasDestroy(bench.handle);
  return 0;
}
