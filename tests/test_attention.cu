// Correctness tests for tck::attention.
//
//   tck_test_attention            all cases, every kernel configuration and split mode
//   tck_test_attention --quick    small cases only (for compute-sanitizer)
//   tck_test_attention --filter S only cases whose name contains S
//
// Three kinds of checks, each run for every configuration, head_dim, causal flag and split mode:
//
//   lookup   Q row i holds a*code(target_i), K row j holds code(j), with code(x) the 16 bits of x
//            as +-1. The target scores 16a and every other key at most 14a; with a = 1024 the
//            others get exp2(-300) = 0, so O_i = V_target bit for bit (or 0 when row i sees no key).
//            Catches any row, key, head, batch or tile indexing error and any wrong rescale.
//   uniform  K = 0, so every visible key gets weight 1 and O_i is the mean of the visible V rows.
//            V holds small integers: sums are exact and the expected value is fl16(fl32(sum)/n).
//            Any mask that is off by one key changes the mean.
//   numeric  Normal inputs against an FP64 reference with a worst-case bound per element and a
//            tight statistical check (RMS error / RMS reference).
//
// Plus: NaN in one key row reaches exactly the rows that see that key; argument validation; no
// write outside the logical output (padding keeps a sentinel).

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "reference.cuh"
#include "tck/tck.h"

namespace {

using tck::AttnAlgo;
using tck::Status;

constexpr unsigned short kSentinel = 0x7E5A; // a NaN payload no kernel produces
const AttnAlgo kAlgos[] = { AttnAlgo::kAuto, AttnAlgo::kM64N64, AttnAlgo::kM128N64, AttnAlgo::kM16N64 };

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
};

// ---------------------------------------------------------------------------------------------
// Strided 4-D tensors [n0, n1, n2, d].

enum class Layout { kBHSD, kBSHD, kPadded, kBroadcast };
const char *layout_name(Layout l) {
  switch (l) {
  case Layout::kBHSD: return "bhsd";
  case Layout::kBSHD: return "bshd";
  case Layout::kPadded: return "padded";
  case Layout::kBroadcast: return "bcast";
  }
  return "?";
}

struct Tensor4 {
  int64_t n[3] = {};
  int64_t d = 0;
  int64_t s[3] = {};
  int64_t elems = 0; // allocation size
};

// kBroadcast applies to K and V only: one batch entry shared through a batch stride of 0.
Tensor4 make_tensor(int64_t n0, int64_t n1, int64_t n2, int64_t d, Layout layout, bool kv) {
  Tensor4 t;
  t.n[0] = n0;
  t.n[1] = n1;
  t.n[2] = n2;
  t.d = d;
  switch (layout) {
  case Layout::kBSHD:
    t.s[1] = d;
    t.s[2] = n1 * d;
    t.s[0] = n2 * n1 * d;
    break;
  case Layout::kPadded:
    t.s[2] = d + 24;
    t.s[1] = n2 * t.s[2] + 40;
    t.s[0] = n1 * t.s[1] + 16;
    break;
  case Layout::kBroadcast:
  case Layout::kBHSD:
    t.s[2] = d;
    t.s[1] = n2 * d;
    t.s[0] = n1 * n2 * d;
    if (layout == Layout::kBroadcast && kv) t.s[0] = 0;
    break;
  }
  int64_t last = d;
  for (int i = 0; i < 3; ++i) last += (std::max<int64_t>(t.n[i], 1) - 1) * t.s[i];
  t.elems = last;
  return t;
}

enum class Gen : int { kNormal, kInt, kZero, kCodeQ, kCodeK, kRaw };

struct GenArgs {
  Gen kind;
  uint64_t seed;
  float x, y;           // normal: sigma; int: [x, y]; codeQ: amplitude; raw: bits in x
  const int *targets;   // codeQ: target key per (b, h, row), -1 for none
};

__device__ float gen_value(const GenArgs &g, int64_t b, int64_t h, int64_t r, int64_t c, int64_t n1, int64_t n2,
                           int64_t d) {
  const uint64_t lin = ((uint64_t(b) * uint64_t(n1) + uint64_t(h)) * uint64_t(n2) + uint64_t(r)) * uint64_t(d) + uint64_t(c);
  const uint64_t hsh = ref::splitmix64(g.seed * 0x2545F4914F6CDD1Dull ^ lin);
  switch (g.kind) {
  case Gen::kNormal: {
    const double u1 = (double((hsh >> 11) & ((1ull << 52) - 1)) + 1.0) / 4503599627370497.0;
    const double u2 = double(ref::splitmix64(hsh) >> 11) / 9007199254740992.0;
    return float(g.x * sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
  }
  case Gen::kInt: {
    const int lo = int(g.x), span = int(g.y) - int(g.x) + 1;
    return float(lo + int(hsh % uint64_t(span)));
  }
  case Gen::kZero: return 0.f;
  case Gen::kCodeQ: {
    const int target = g.targets[(b * n1 + h) * n2 + r];
    if (target < 0 || c >= 16) return 0.f;
    return ((target >> c) & 1) ? g.x : -g.x;
  }
  case Gen::kCodeK:
    if (c >= 16) return 0.f;
    return ((r >> c) & 1) ? 1.f : -1.f;
  case Gen::kRaw: return 0.f;
  }
  return 0.f;
}

__global__ void fill4_kernel(__half *base, Tensor4 t, GenArgs g) {
  const int64_t total = t.n[0] * t.n[1] * t.n[2] * t.d;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int64_t c = i % t.d;
    const int64_t r = (i / t.d) % t.n[2];
    const int64_t h = (i / (t.d * t.n[2])) % t.n[1];
    const int64_t b = i / (t.d * t.n[2] * t.n[1]);
    base[b * t.s[0] + h * t.s[1] + r * t.s[2] + c] = __float2half_rn(gen_value(g, b, h, r, c, t.n[1], t.n[2], t.d));
  }
}

void fill4(__half *base, const Tensor4 &t, const GenArgs &g) {
  // Broadcast tensors (stride 0) are filled through their first entry only.
  Tensor4 u = t;
  if (u.s[0] == 0) u.n[0] = 1;
  const int64_t total = u.n[0] * u.n[1] * u.n[2] * u.d;
  if (total <= 0) return;
  fill4_kernel<<<ref::grid_for(total), 256>>>(base, u, g);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------------------------
// References. One thread per query row (b, hq, i).

struct Problem {
  int64_t batch, heads_q, heads_kv, seq_q, seq_k, d;
  bool causal;
  float scale;
};

__host__ __device__ inline int64_t visible_limit(const Problem &pr, int64_t i) {
  int64_t lim = pr.seq_k - 1;
  if (pr.causal) {
    const int64_t diag = i + pr.seq_k - pr.seq_q;
    lim = diag < lim ? diag : lim;
  }
  return lim < -1 ? -1 : lim;
}

struct RefOut {
  double *o;   // [rows][d]
  double *tol; // [rows][d], worst-case bound
  double *lse; // [rows]
  double *lse_tol;
};

__global__ void ref_numeric_kernel(Problem pr, const __half *q, Tensor4 tq, const __half *k, Tensor4 tk,
                                   const __half *v, Tensor4 tv, RefOut out) {
  const int64_t rows = pr.batch * pr.heads_q * pr.seq_q;
  const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const int64_t i = row % pr.seq_q;
  const int64_t hq = (row / pr.seq_q) % pr.heads_q;
  const int64_t b = row / (pr.seq_q * pr.heads_q);
  const int64_t hk = hq / (pr.heads_q / pr.heads_kv);
  const __half *qr = q + b * tq.s[0] + hq * tq.s[1] + i * tq.s[2];
  const __half *kb = k + b * tk.s[0] + hk * tk.s[1];
  const __half *vb = v + b * tv.s[0] + hk * tv.s[1];
  const int64_t lim = visible_limit(pr, i);
  double o[128], a[128];
  for (int c = 0; c < pr.d; ++c) o[c] = a[c] = 0.0;
  if (lim < 0) {
    for (int c = 0; c < pr.d; ++c) {
      out.o[row * pr.d + c] = 0.0;
      out.tol[row * pr.d + c] = 0.0;
    }
    out.lse[row] = -INFINITY;
    out.lse_tol[row] = 0.0;
    return;
  }
  double mx = -INFINITY, sqk = 0.0;
  for (int64_t j = 0; j <= lim; ++j) {
    double sdot = 0.0, sabs = 0.0;
    for (int c = 0; c < pr.d; ++c) {
      const double qk = double(__half2float(qr[c])) * double(__half2float(kb[j * tk.s[2] + c]));
      sdot += qk;
      sabs += fabs(qk);
    }
    mx = fmax(mx, sdot * pr.scale);
    sqk = fmax(sqk, sabs);
  }
  double l = 0.0;
  for (int64_t j = 0; j <= lim; ++j) {
    double sdot = 0.0;
    for (int c = 0; c < pr.d; ++c)
      sdot += double(__half2float(qr[c])) * double(__half2float(kb[j * tk.s[2] + c]));
    const double w = exp(sdot * pr.scale - mx);
    l += w;
    for (int c = 0; c < pr.d; ++c) {
      const double x = double(__half2float(vb[j * tv.s[2] + c]));
      o[c] += w * x;
      a[c] += w * fabs(x);
    }
  }
  // Worst-case error of a correct kernel, relative to sum_j w_j |v_j| (the weighted absolute V):
  //   P rounded to FP16 (2^-11), exp2 and argument rounding (< 2^-16), scores in FP32 with
  //   error <= 2 (d + 3) 2^-23 sum |q k| (times the scale, twice: numerator and l), the FP32 sums
  //   of P V and l (2 (n + 3) 2^-23), the rescale products (< n 2^-24); then O to FP16 (2^-11).
  const double n = double(lim + 1);
  const double gamma_d = 2.0 * double(pr.d + 3) * 0x1p-23;
  const double rel = 0x1p-11 + 0x1p-15 + 2.0 * double(pr.scale) * gamma_d * sqk + 4.0 * (n + 3.0) * 0x1p-23;
  for (int c = 0; c < pr.d; ++c) {
    const double ref = o[c] / l;
    out.o[row * pr.d + c] = ref;
    out.tol[row * pr.d + c] = (a[c] / l) * rel + 0x1p-11 * fabs(ref) * (1.0 + rel) + 0x1p-24;
  }
  out.lse[row] = mx + log(l);
  out.lse_tol[row] = 0x1p-15 * (1.0 + fabs(mx + log(l))) + double(pr.scale) * gamma_d * sqk;
}

struct NumStats {
  unsigned long long violations;
  unsigned long long nan;
  double sum_err2;
  double sum_ref2;
  float max_ratio;
  unsigned long long lse_violations;
  float lse_max_err;
};

__device__ __forceinline__ void atomic_max_pos(float *addr, float v) {
  atomicMax(reinterpret_cast<int *>(addr), __float_as_int(v));
}

__global__ void compare_numeric_kernel(Problem pr, const __half *o, Tensor4 to, const float *lse, RefOut ref,
                                       NumStats *st) {
  const int64_t total = pr.batch * pr.heads_q * pr.seq_q * pr.d;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int64_t c = idx % pr.d;
    const int64_t row = idx / pr.d;
    const int64_t i = row % pr.seq_q;
    const int64_t hq = (row / pr.seq_q) % pr.heads_q;
    const int64_t b = row / (pr.seq_q * pr.heads_q);
    const double got = double(__half2float(o[b * to.s[0] + hq * to.s[1] + i * to.s[2] + c]));
    const double r = ref.o[idx];
    const double err = fabs(got - r);
    if (got != got) atomicAdd(&st->nan, 1ull);
    if (!(err <= ref.tol[idx])) atomicAdd(&st->violations, 1ull);
    if (err == err) {
      atomicAdd(&st->sum_err2, err * err);
      if (ref.tol[idx] > 0) atomic_max_pos(&st->max_ratio, float(err / ref.tol[idx]));
    }
    atomicAdd(&st->sum_ref2, r * r);
    if (c == 0 && lse != nullptr) {
      const double gl = double(lse[row]), rl = ref.lse[row];
      const bool both_inf = isinf(gl) && isinf(rl) && gl < 0 && rl < 0;
      const double e = both_inf ? 0.0 : fabs(gl - rl);
      if (!(e <= ref.lse_tol[row])) atomicAdd(&st->lse_violations, 1ull);
      if (e == e) atomic_max_pos(&st->lse_max_err, float(e));
    }
  }
}

// Expected outputs of the exact tests, FP16 [rows][d] and FP32 lse [rows].
__global__ void ref_uniform_kernel(Problem pr, const __half *v, Tensor4 tv, __half *want, float *want_lse) {
  const int64_t rows = pr.batch * pr.heads_q * pr.seq_q;
  const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const int64_t i = row % pr.seq_q;
  const int64_t hq = (row / pr.seq_q) % pr.heads_q;
  const int64_t b = row / (pr.seq_q * pr.heads_q);
  const int64_t hk = hq / (pr.heads_q / pr.heads_kv);
  const __half *vb = v + b * tv.s[0] + hk * tv.s[1];
  const int64_t lim = visible_limit(pr, i);
  for (int c = 0; c < pr.d; ++c) {
    long long sum = 0;
    for (int64_t j = 0; j <= lim; ++j) sum += (long long)__half2float(vb[j * tv.s[2] + c]);
    const float o = lim < 0 ? 0.f : __fdiv_rn(float(sum), float(lim + 1));
    want[row * pr.d + c] = __float2half_rn(o);
  }
  want_lse[row] = lim < 0 ? -INFINITY : logf(float(lim + 1));
}

__global__ void ref_lookup_kernel(Problem pr, const int *targets, const __half *v, Tensor4 tv, float amp,
                                  __half *want, float *want_lse) {
  const int64_t rows = pr.batch * pr.heads_q * pr.seq_q;
  const int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const int64_t hq = (row / pr.seq_q) % pr.heads_q;
  const int64_t b = row / (pr.seq_q * pr.heads_q);
  const int64_t hk = hq / (pr.heads_q / pr.heads_kv);
  const int target = targets[row];
  for (int c = 0; c < pr.d; ++c)
    want[row * pr.d + c] = target < 0 ? __float2half_rn(0.f) : v[b * tv.s[0] + hk * tv.s[1] + target * tv.s[2] + c];
  want_lse[row] = target < 0 ? -INFINITY : 16.f * amp * pr.scale;
}

struct ExactStats {
  unsigned long long mismatches;
  unsigned long long first;
  unsigned long long lse_bad;
};

__global__ void compare_exact_kernel(Problem pr, const __half *o, Tensor4 to, const float *lse, const __half *want,
                                     const float *want_lse, double lse_rel, ExactStats *st) {
  const int64_t total = pr.batch * pr.heads_q * pr.seq_q * pr.d;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int64_t c = idx % pr.d;
    const int64_t row = idx / pr.d;
    const int64_t i = row % pr.seq_q;
    const int64_t hq = (row / pr.seq_q) % pr.heads_q;
    const int64_t b = row / (pr.seq_q * pr.heads_q);
    const unsigned short got = __half_as_ushort(o[b * to.s[0] + hq * to.s[1] + i * to.s[2] + c]);
    const unsigned short exp = __half_as_ushort(want[idx]);
    const bool equal = got == exp || ((got & 0x7fff) == 0 && (exp & 0x7fff) == 0);
    if (!equal) {
      atomicAdd(&st->mismatches, 1ull);
      atomicMin(&st->first, (unsigned long long)idx);
    }
    if (c == 0 && lse != nullptr) {
      const float gl = lse[row], wl = want_lse[row];
      const bool ok = (isinf(gl) && isinf(wl) && gl < 0 && wl < 0) ||
                      fabs(double(gl) - double(wl)) <= lse_rel * (1.0 + fabs(double(wl)));
      if (!ok) atomicAdd(&st->lse_bad, 1ull);
    }
  }
}

// Rows that see key `bad`: output all NaN; others: no NaN at all.
__global__ void check_nan_kernel(Problem pr, const __half *o, Tensor4 to, int64_t bad, unsigned long long *wrong) {
  const int64_t total = pr.batch * pr.heads_q * pr.seq_q * pr.d;
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const int64_t c = idx % pr.d;
    const int64_t row = idx / pr.d;
    const int64_t i = row % pr.seq_q;
    const int64_t hq = (row / pr.seq_q) % pr.heads_q;
    const int64_t b = row / (pr.seq_q * pr.heads_q);
    const float x = __half2float(o[b * to.s[0] + hq * to.s[1] + i * to.s[2] + c]);
    const bool sees = visible_limit(pr, i) >= bad;
    if (sees != (x != x)) atomicAdd(wrong, 1ull);
  }
}

// Elements of an allocation outside the logical tensor that lost the sentinel.
__global__ void stray_kernel(const __half *base, int64_t elems, Tensor4 t, unsigned long long *count) {
  const int64_t stride = int64_t(gridDim.x) * blockDim.x;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elems; i += stride) {
    // Decompose by the strides, largest first (all layouts here are nested).
    int64_t rem = i;
    bool inside = true;
    int order[3] = { 0, 1, 2 };
    for (int a = 0; a < 3; ++a)
      for (int bb = a + 1; bb < 3; ++bb)
        if (t.s[order[bb]] > t.s[order[a]]) {
          const int tmp = order[a];
          order[a] = order[bb];
          order[bb] = tmp;
        }
    for (int a = 0; a < 3; ++a) {
      const int dim = order[a];
      if (t.n[dim] <= 1) continue; // its stride is arbitrary; the index is 0
      const int64_t idx = t.s[dim] > 0 ? rem / t.s[dim] : 0;
      if (idx >= t.n[dim]) inside = false;
      rem -= idx * t.s[dim];
    }
    if (rem >= t.d) inside = false;
    if (!inside && __half_as_ushort(base[i]) != kSentinel) atomicAdd(count, 1ull);
  }
}

// ---------------------------------------------------------------------------------------------

struct Case {
  const char *name;
  int64_t batch, heads_q, heads_kv, seq_q, seq_k;
  bool quick;
};

const Case kCases[] = {
  { "single", 1, 1, 1, 1, 1, true },
  { "decode-gqa", 2, 8, 2, 1, 777, true },
  { "small-mixed", 2, 4, 2, 37, 200, true },
  { "square-128", 1, 4, 4, 128, 128, true },
  { "q-gt-k", 1, 2, 1, 150, 70, true },
  { "mqa-odd", 2, 6, 1, 129, 1000, false },
  { "prefill-300", 1, 2, 2, 300, 300, false },
  { "square-1000", 1, 1, 1, 1000, 1000, false },
  { "chunk-64x4096", 1, 4, 4, 64, 4096, false },
  { "decode-32x8", 1, 32, 8, 1, 4100, false },
  { "decode-batch", 16, 8, 8, 1, 513, false },
  { "spec-decode", 2, 16, 4, 5, 2000, false },
};

struct Mode {
  AttnAlgo algo;
  int splits; // 1, 0 (auto with workspace), or a fixed count
};

std::string mode_name(const Mode &m) {
  std::string s = tck::attn_algo_name(m.algo);
  s += m.splits == 0 ? "/auto-split" : (m.splits == 1 ? "/1-pass" : "/split" + std::to_string(m.splits));
  return s;
}

struct Run {
  Tensor4 tq, tk, tv, to;
  DevBuf<__half> *q, *k, *v, *o;
  DevBuf<float> *lse;
};

Status call(const Problem &pr, const Run &r, const Mode &m, DevBuf<char> **ws_holder) {
  tck::AttentionArgs a;
  a.batch = pr.batch;
  a.heads_q = pr.heads_q;
  a.heads_kv = pr.heads_kv;
  a.seq_q = pr.seq_q;
  a.seq_k = pr.seq_k;
  a.head_dim = pr.d;
  a.q = r.q->p;
  a.k = r.k->p;
  a.v = r.v->p;
  a.o = r.o->p;
  a.lse = r.lse->p;
  for (int i = 0; i < 3; ++i) {
    a.q_strides[i] = r.tq.s[i];
    a.k_strides[i] = r.tk.s[i];
    a.v_strides[i] = r.tv.s[i];
    a.o_strides[i] = r.to.s[i];
  }
  a.scale = pr.scale;
  a.causal = pr.causal;
  tck::AttentionOptions opt;
  opt.algo = m.algo;
  opt.num_splits = m.splits;
  tck::AttentionPlan plan;
  Status st = tck::attention_plan(a, opt, &plan);
  if (st != Status::kSuccess) return st;
  delete *ws_holder;
  *ws_holder = new DevBuf<char>(plan.workspace_bytes);
  opt.workspace = (*ws_holder)->p;
  opt.workspace_bytes = plan.workspace_bytes;
  st = tck::attention(a, nullptr, opt);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  return st;
}

void run_case(const Case &cs, int64_t d, bool causal, Layout layout, bool quick) {
  const Problem pr{ cs.batch, cs.heads_q, cs.heads_kv, cs.seq_q, cs.seq_k, d, causal, float(1.0 / std::sqrt(double(d))) };
  Run r;
  r.tq = make_tensor(pr.batch, pr.heads_q, pr.seq_q, d, layout, false);
  r.tk = make_tensor(pr.batch, pr.heads_kv, pr.seq_k, d, layout, true);
  r.tv = make_tensor(pr.batch, pr.heads_kv, pr.seq_k, d, layout, true);
  r.to = make_tensor(pr.batch, pr.heads_q, pr.seq_q, d, layout == Layout::kBroadcast ? Layout::kBHSD : layout, false);
  DevBuf<__half> q(r.tq.elems), k(r.tk.elems), v(r.tv.elems), o(r.to.elems);
  const int64_t rows = pr.batch * pr.heads_q * pr.seq_q;
  DevBuf<float> lse(rows);
  r.q = &q;
  r.k = &k;
  r.v = &v;
  r.o = &o;
  r.lse = &lse;
  DevBuf<char> *ws = nullptr;
  char label[160];
  std::snprintf(label, sizeof label, "%s d%lld %s %s", cs.name, (long long)d, causal ? "causal" : "full",
                layout_name(layout));

  std::vector<Mode> modes;
  for (AttnAlgo algo : kAlgos)
    for (int splits : { 1, 0, 3 }) modes.push_back({ algo, splits });
  if (quick) modes = { { AttnAlgo::kAuto, 0 }, { AttnAlgo::kM64N64, 3 }, { AttnAlgo::kM128N64, 1 }, { AttnAlgo::kM16N64, 2 } };

  DevBuf<__half> want(rows * d);
  DevBuf<float> want_lse(rows);
  DevBuf<ExactStats> est(1);
  DevBuf<NumStats> nst(1);
  DevBuf<unsigned long long> cnt(1);
  const int rgrid = ref::grid_for(rows, 128);

  auto reset_out = [&]() {
    ref::fill_raw(o.p, r.to.elems, kSentinel);
    CUDA_CHECK(cudaMemset(lse.p, 0xff, rows * sizeof(float)));
  };
  auto strays = [&]() {
    CUDA_CHECK(cudaMemset(cnt.p, 0, sizeof(unsigned long long)));
    stray_kernel<<<ref::grid_for(r.to.elems), 256>>>(o.p, r.to.elems, r.to, cnt.p);
    CUDA_CHECK(cudaGetLastError());
    unsigned long long n = 0;
    CUDA_CHECK(cudaMemcpy(&n, cnt.p, sizeof n, cudaMemcpyDeviceToHost));
    return n;
  };

  // ---- lookup
  {
    std::vector<int> targets(rows);
    for (int64_t row = 0; row < rows; ++row) {
      const int64_t i = row % pr.seq_q;
      const int64_t lim = visible_limit(pr, i);
      const uint64_t h = (uint64_t(row) * 0x9E3779B97F4A7C15ull) >> 17;
      targets[row] = lim < 0 ? -1 : int(h % uint64_t(lim + 1));
    }
    DevBuf<int> tgt(rows);
    CUDA_CHECK(cudaMemcpy(tgt.p, targets.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    const float amp = 1024.f;
    fill4(q.p, r.tq, { Gen::kCodeQ, 1, amp, 0.f, tgt.p });
    fill4(k.p, r.tk, { Gen::kCodeK, 2, 0.f, 0.f, nullptr });
    fill4(v.p, r.tv, { Gen::kNormal, 3, 1.f, 0.f, nullptr });
    ref_lookup_kernel<<<rgrid, 128>>>(pr, tgt.p, v.p, r.tv, amp, want.p, want_lse.p);
    CUDA_CHECK(cudaGetLastError());
    for (const Mode &m : modes) {
      reset_out();
      const Status st = call(pr, r, m, &ws);
      ExactStats zero{ 0, ~0ull, 0 };
      CUDA_CHECK(cudaMemcpy(est.p, &zero, sizeof zero, cudaMemcpyHostToDevice));
      compare_exact_kernel<<<ref::grid_for(rows * d), 256>>>(pr, o.p, r.to, lse.p, want.p, want_lse.p, 1e-5, est.p);
      CUDA_CHECK(cudaGetLastError());
      ExactStats s{};
      CUDA_CHECK(cudaMemcpy(&s, est.p, sizeof s, cudaMemcpyDeviceToHost));
      const unsigned long long stray = strays();
      check(st == Status::kSuccess && s.mismatches == 0 && s.lse_bad == 0 && stray == 0,
            "lookup  %-40s %-22s mismatches %llu (first %lld), lse %llu, stray %llu, status %s", label,
            mode_name(m).c_str(), s.mismatches, s.mismatches ? (long long)s.first : -1LL, s.lse_bad, stray,
            tck::status_string(st));
    }
  }

  // ---- uniform
  {
    fill4(q.p, r.tq, { Gen::kNormal, 4, 1.f, 0.f, nullptr });
    fill4(k.p, r.tk, { Gen::kZero, 0, 0.f, 0.f, nullptr });
    fill4(v.p, r.tv, { Gen::kInt, 5, -8.f, 8.f, nullptr });
    ref_uniform_kernel<<<rgrid, 128>>>(pr, v.p, r.tv, want.p, want_lse.p);
    CUDA_CHECK(cudaGetLastError());
    for (const Mode &m : modes) {
      reset_out();
      const Status st = call(pr, r, m, &ws);
      ExactStats zero{ 0, ~0ull, 0 };
      CUDA_CHECK(cudaMemcpy(est.p, &zero, sizeof zero, cudaMemcpyHostToDevice));
      compare_exact_kernel<<<ref::grid_for(rows * d), 256>>>(pr, o.p, r.to, lse.p, want.p, want_lse.p, 1e-6, est.p);
      CUDA_CHECK(cudaGetLastError());
      ExactStats s{};
      CUDA_CHECK(cudaMemcpy(&s, est.p, sizeof s, cudaMemcpyDeviceToHost));
      check(st == Status::kSuccess && s.mismatches == 0 && s.lse_bad == 0,
            "uniform %-40s %-22s mismatches %llu (first %lld), lse %llu, status %s", label, mode_name(m).c_str(),
            s.mismatches, s.mismatches ? (long long)s.first : -1LL, s.lse_bad, tck::status_string(st));
    }
  }

  // ---- numeric (normal inputs; sigma 2 makes the softmax peaked)
  for (float sigma : { 1.f, 2.f }) {
    fill4(q.p, r.tq, { Gen::kNormal, 6, sigma, 0.f, nullptr });
    fill4(k.p, r.tk, { Gen::kNormal, 7, sigma, 0.f, nullptr });
    fill4(v.p, r.tv, { Gen::kNormal, 8, 1.f, 0.f, nullptr });
    DevBuf<double> ro(rows * d), rtol(rows * d), rl(rows), rltol(rows);
    const RefOut ref{ ro.p, rtol.p, rl.p, rltol.p };
    ref_numeric_kernel<<<ref::grid_for(rows, 64), 64>>>(pr, q.p, r.tq, k.p, r.tk, v.p, r.tv, ref);
    CUDA_CHECK(cudaGetLastError());
    for (const Mode &m : modes) {
      reset_out();
      const Status st = call(pr, r, m, &ws);
      CUDA_CHECK(cudaMemset(nst.p, 0, sizeof(NumStats)));
      compare_numeric_kernel<<<ref::grid_for(rows * d), 256>>>(pr, o.p, r.to, lse.p, ref, nst.p);
      CUDA_CHECK(cudaGetLastError());
      NumStats s{};
      CUDA_CHECK(cudaMemcpy(&s, nst.p, sizeof s, cudaMemcpyDeviceToHost));
      const double rel_rms = s.sum_ref2 > 0 ? std::sqrt(s.sum_err2 / s.sum_ref2) : std::sqrt(s.sum_err2);
      // FP16 output rounding alone gives about 2^-11 / sqrt(3) ~ 2^-11.8 of RMS(O).
      const bool ok = st == Status::kSuccess && s.violations == 0 && s.nan == 0 && s.lse_violations == 0 &&
                      rel_rms <= 0x1p-10;
      check(ok,
            "numeric %-40s %-22s sigma %.0f  rms 2^%.2f  max err/bound %.3f  violations %llu  nan %llu  lse max "
            "err %.2e (%llu bad)",
            label, mode_name(m).c_str(), sigma, std::log2(rel_rms > 0 ? rel_rms : 1e-30), s.max_ratio, s.violations,
            s.nan, s.lse_max_err, s.lse_violations);
    }
  }

  // ---- NaN in one key row: exactly the rows that see it turn NaN.
  if (pr.seq_k > 0) {
    fill4(q.p, r.tq, { Gen::kNormal, 9, 1.f, 0.f, nullptr });
    fill4(k.p, r.tk, { Gen::kNormal, 10, 1.f, 0.f, nullptr });
    fill4(v.p, r.tv, { Gen::kNormal, 11, 1.f, 0.f, nullptr });
    const int64_t bad = pr.seq_k / 2;
    // Every batch and key/value head of K gets NaN at key `bad`.
    for (int64_t b = 0; b < (r.tk.s[0] == 0 ? 1 : pr.batch); ++b)
      for (int64_t h = 0; h < pr.heads_kv; ++h)
        ref::fill_raw(k.p + b * r.tk.s[0] + h * r.tk.s[1] + bad * r.tk.s[2], d, 0x7E00);
    for (const Mode &m : modes) {
      reset_out();
      const Status st = call(pr, r, m, &ws);
      CUDA_CHECK(cudaMemset(cnt.p, 0, sizeof(unsigned long long)));
      check_nan_kernel<<<ref::grid_for(rows * d), 256>>>(pr, o.p, r.to, bad, cnt.p);
      CUDA_CHECK(cudaGetLastError());
      unsigned long long wrong = 0;
      CUDA_CHECK(cudaMemcpy(&wrong, cnt.p, sizeof wrong, cudaMemcpyDeviceToHost));
      check(st == Status::kSuccess && wrong == 0, "nan-key %-40s %-22s wrong elements %llu", label,
            mode_name(m).c_str(), wrong);
    }
  }
  delete ws;
}

// ---------------------------------------------------------------------------------------------

void run_empty_and_zero_keys() {
  // seq_k == 0: O = 0 and lse = -inf, K and V never read (null).
  const int64_t d = 64, rows = 2 * 3 * 5;
  DevBuf<__half> q(rows * d), o(rows * d);
  DevBuf<float> lse(rows);
  ref::fill_raw(o.p, rows * d, kSentinel);
  ref::fill_raw(q.p, rows * d, 0x3C00);
  tck::AttentionArgs a;
  a.batch = 2;
  a.heads_q = 3;
  a.heads_kv = 3;
  a.seq_q = 5;
  a.seq_k = 0;
  a.head_dim = d;
  a.q = q.p;
  a.o = o.p;
  a.lse = lse.p;
  const int64_t s[3] = { 3 * 5 * d, 5 * d, d };
  for (int i = 0; i < 3; ++i) a.q_strides[i] = a.o_strides[i] = s[i];
  a.scale = 0.125f;
  for (AttnAlgo algo : kAlgos) {
    tck::AttentionOptions opt;
    opt.algo = algo;
    const Status st = tck::attention(a, nullptr, opt);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> h(rows * d);
    std::vector<float> hl(rows);
    CUDA_CHECK(cudaMemcpy(h.data(), o.p, h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hl.data(), lse.p, hl.size() * 4, cudaMemcpyDeviceToHost));
    bool zeros = true, inf = true;
    for (auto x : h) zeros = zeros && __half2float(x) == 0.f;
    for (float x : hl) inf = inf && std::isinf(x) && x < 0;
    check(st == Status::kSuccess && zeros && inf, "seq_k = 0 gives O = 0 and lse = -inf (%s)", tck::attn_algo_name(algo));
  }
  // Empty problems succeed without touching anything.
  for (int which = 0; which < 3; ++which) {
    tck::AttentionArgs e = a;
    e.seq_k = 4;
    e.k = e.v = q.p;
    for (int i = 0; i < 3; ++i) e.k_strides[i] = e.v_strides[i] = s[i];
    if (which == 0) e.batch = 0;
    if (which == 1) e.heads_q = 0;
    if (which == 2) e.seq_q = 0;
    e.o = nullptr;
    const Status st = tck::attention(e);
    check(st == Status::kSuccess, "empty problem (%s = 0) succeeds", which == 0 ? "batch" : which == 1 ? "heads_q" : "seq_q");
  }
}

// One query row against 256 keys (4 key tiles) inside the validation buffers, for split cases.
void multi_tile(tck::AttentionArgs &a) {
  a.batch = 1;
  a.heads_q = 1;
  a.heads_kv = 1;
  a.seq_q = 1;
  a.seq_k = 256;
}

void run_validation() {
  const int64_t d = 64, B = 2, H = 4, S = 32;
  const int64_t n = B * H * S * d;
  DevBuf<__half> q(n + 64), k(n + 64), v(n + 64), o(n + 64);
  DevBuf<float> lse(B * H * S + 4);
  ref::fill_raw(q.p, n, 0x3C00);
  ref::fill_raw(k.p, n, 0x3C00);
  ref::fill_raw(v.p, n, 0x3C00);
  auto base = [&]() {
    tck::AttentionArgs a;
    a.batch = B;
    a.heads_q = H;
    a.heads_kv = H;
    a.seq_q = S;
    a.seq_k = S;
    a.head_dim = d;
    a.q = q.p;
    a.k = k.p;
    a.v = v.p;
    a.o = o.p;
    const int64_t s[3] = { H * S * d, S * d, d };
    for (int i = 0; i < 3; ++i) a.q_strides[i] = a.k_strides[i] = a.v_strides[i] = a.o_strides[i] = s[i];
    a.scale = 0.125f;
    return a;
  };
  __half *host_buf = nullptr;
  CUDA_CHECK(cudaMallocHost(&host_buf, n * sizeof(__half)));
  struct Bad {
    const char *what;
    Status want;
    void (*edit)(tck::AttentionArgs &, tck::AttentionOptions &, __half *, __half *, __half *, float *);
  };
  // Edits get the q, k and o device pointers and the pinned host buffer.
  static __half *s_host;
  s_host = host_buf;
  const Bad bad[] = {
    { "head_dim 96", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.head_dim = 96; } },
    { "negative seq_k", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.seq_k = -1; } },
    { "heads_q not a multiple of heads_kv", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) { a.heads_kv = 3; } },
    { "heads_kv 0", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.heads_kv = 0; } },
    { "scale 0", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.scale = 0.f; } },
    { "scale NaN", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.scale = NAN; } },
    { "scale negative", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.scale = -1.f; } },
    { "seq_q above 2^31 - 257", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) { a.seq_q = int64_t(1) << 31; } },
    { "rows (seq_q * group) overflow int", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) {
        a.heads_kv = 1;
        a.heads_q = 4;
        a.seq_q = int64_t(1) << 30;
      } },
    { "q null", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.q = nullptr; } },
    { "k null", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.k = nullptr; } },
    { "o null", Status::kInvalidValue, [](auto &a, auto &, auto, auto, auto, auto) { a.o = nullptr; } },
    { "q misaligned (8 bytes)", Status::kInvalidValue,
      [](auto &a, auto &, auto q, auto, auto, auto) { a.q = q + 4; } },
    { "row stride not a multiple of 8", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) { a.k_strides[2] = 68; } },
    { "negative stride", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) { a.v_strides[1] = -8; } },
    { "stride overflow", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) { a.q_strides[0] = int64_t(1) << 62; } },
    { "output rows overlap each other", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) { a.o_strides[2] = 32; } },
    { "output heads overlap (stride 0)", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto) { a.o_strides[1] = 0; } },
    { "o overlaps q", Status::kAliasing, [](auto &a, auto &, auto q, auto, auto, auto) { a.o = q + 64; } },
    { "o is k", Status::kAliasing, [](auto &a, auto &, auto, auto k, auto, auto) { a.o = k; } },
    { "lse overlaps o", Status::kAliasing,
      [](auto &a, auto &, auto, auto, auto o, auto) { a.lse = reinterpret_cast<float *>(o + 128); } },
    { "lse misaligned", Status::kInvalidValue,
      [](auto &a, auto &, auto, auto, auto, auto lse) {
        a.lse = reinterpret_cast<float *>(reinterpret_cast<char *>(lse) + 2);
      } },
    { "q in host memory", Status::kNotDeviceMemory, [](auto &a, auto &, auto, auto, auto, auto) { a.q = s_host; } },
    { "k extends past its allocation", Status::kNotDeviceMemory,
      [](auto &a, auto &, auto, auto, auto, auto) { a.k_strides[0] = int64_t(1) << 33; } },
    { "unknown algo", Status::kInvalidValue,
      [](auto &, auto &o, auto, auto, auto, auto) { o.algo = static_cast<AttnAlgo>(99); } },
    { "negative num_splits", Status::kInvalidValue,
      [](auto &, auto &o, auto, auto, auto, auto) { o.num_splits = -1; } },
    { "explicit split without workspace", Status::kInvalidValue,
      [](auto &a, auto &o, auto, auto, auto, auto) {
        multi_tile(a);
        o.num_splits = 2;
        o.workspace = nullptr;
      } },
    { "workspace overlaps the output", Status::kAliasing,
      [](auto &a, auto &o, auto, auto, auto out, auto) {
        multi_tile(a);
        o.num_splits = 2;
        o.workspace = out;
        o.workspace_bytes = size_t(1) << 16;
      } },
  };
  for (const Bad &c : bad) {
    tck::AttentionArgs a = base();
    tck::AttentionOptions opt;
    c.edit(a, opt, q.p, k.p, o.p, lse.p);
    ref::fill_raw(o.p, n + 64, kSentinel);
    const Status st = tck::attention(a, nullptr, opt);
    const cudaError_t sticky = cudaDeviceSynchronize();
    std::vector<__half> h(n + 64);
    CUDA_CHECK(cudaMemcpy(h.data(), o.p, h.size() * 2, cudaMemcpyDeviceToHost));
    bool untouched = true;
    for (auto x : h) untouched = untouched && __half_as_ushort(x) == kSentinel;
    check(st == c.want && sticky == cudaSuccess && untouched, "rejects %-40s -> %s (want %s), output untouched: %s",
          c.what, tck::status_string(st), tck::status_string(c.want), untouched ? "yes" : "no");
  }
  // The same arguments without the defect succeed (the base case is valid).
  {
    tck::AttentionArgs a = base();
    const Status st = tck::attention(a);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(st == Status::kSuccess, "base case of the validation tests succeeds");
  }
  // The multi-tile variant runs with a real workspace (the split tests above need several tiles).
  {
    tck::AttentionArgs a = base();
    multi_tile(a);
    tck::AttentionOptions opt;
    opt.num_splits = 2;
    tck::AttentionPlan plan;
    Status st = tck::attention_plan(a, opt, &plan);
    DevBuf<char> ws(plan.workspace_bytes);
    opt.workspace = ws.p;
    opt.workspace_bytes = plan.workspace_bytes;
    if (st == Status::kSuccess) st = tck::attention(a, nullptr, opt);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(st == Status::kSuccess && plan.num_splits == 2 && plan.workspace_bytes > 0,
          "two-split call with its workspace succeeds (%zu bytes)", plan.workspace_bytes);
  }
  CUDA_CHECK(cudaFreeHost(host_buf));
}

} // namespace

int main(int argc, char **argv) {
  bool quick = false;
  std::string filter;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--quick")) quick = true;
    else if (!std::strcmp(argv[i], "--filter") && i + 1 < argc) filter = argv[++i];
    else {
      std::fprintf(stderr, "usage: %s [--quick] [--filter S]\n", argv[0]);
      return 2;
    }
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

  if (filter.empty() || std::string("validation").find(filter) != std::string::npos) {
    run_empty_and_zero_keys();
    run_validation();
  }
  const Layout layouts[] = { Layout::kBHSD, Layout::kBSHD, Layout::kPadded, Layout::kBroadcast };
  for (const Case &cs : kCases) {
    if (quick && !cs.quick) continue;
    if (!filter.empty() && std::string(cs.name).find(filter) == std::string::npos) continue;
    int li = 0;
    for (int64_t d : { int64_t(64), int64_t(128) })
      for (bool causal : { false, true }) {
        // Rotate the layout so that every case meets every layout across its variants.
        const Layout layout = layouts[li++ % 4];
        run_case(cs, d, causal, layout, quick);
      }
  }
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
