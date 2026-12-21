// PyTorch binding for tck::hgemm and tck::attention. Runs on the current CUDA stream of the tensors' device.

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "tck/tck.h"

namespace {

const std::vector<std::pair<std::string, tck::Algo>> &algos() {
  static const std::vector<std::pair<std::string, tck::Algo>> table = [] {
    std::vector<std::pair<std::string, tck::Algo>> t;
    for (int i = static_cast<int>(tck::Algo::kAuto); i <= static_cast<int>(tck::Algo::kMma128x128SingleStage); ++i) {
      const auto a = static_cast<tck::Algo>(i);
      t.emplace_back(tck::algo_name(a), a);
    }
    return t;
  }();
  return table;
}

tck::Algo parse_algo(const std::string &name) {
  for (const auto &[n, a] : algos())
    if (n == name) return a;
  TORCH_CHECK(false, "tck.hgemm: unknown algo '", name, "'");
}

void check_matrix(const torch::Tensor &t, const char *name) {
  TORCH_CHECK(t.is_cuda(), "tck.hgemm: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kHalf, "tck.hgemm: ", name, " must be float16, got ", t.scalar_type());
  TORCH_CHECK(t.dim() == 2, "tck.hgemm: ", name, " must be 2-D, got ", t.dim(), "-D");
  TORCH_CHECK(
      t.size(1) <= 1 || t.stride(1) == 1, "tck.hgemm: ", name,
      " needs unit stride along dim 1 (row-major); call .contiguous()"
  );
}

// Row stride as a BLAS leading dimension. PyTorch gives a size-1 dimension, or a matrix without
// columns, an arbitrary row stride; it is never used then. A broadcast row stride (0) is passed
// through and rejected by tck::hgemm, since such rows overlap.
int64_t leading_dim(const torch::Tensor &t) {
  const int64_t cols = std::max<int64_t>(1, t.size(1));
  return (t.size(0) <= 1 || t.size(1) == 0) ? cols : t.stride(0);
}

template <class T> T *half_ptr(const torch::Tensor &t) { return reinterpret_cast<T *>(t.data_ptr<at::Half>()); }

torch::Tensor hgemm(
    const torch::Tensor &a, const torch::Tensor &b, c10::optional<torch::Tensor> out, double alpha, double beta,
    const std::string &algo
) {
  check_matrix(a, "a");
  check_matrix(b, "b");
  TORCH_CHECK(a.device() == b.device(), "tck.hgemm: a and b are on different devices");
  TORCH_CHECK(a.size(1) == b.size(0), "tck.hgemm: inner dimensions differ: a is ", a.sizes(), ", b is ", b.sizes());
  const int64_t m = a.size(0), k = a.size(1), n = b.size(1);
  torch::Tensor c;
  if (out.has_value()) {
    c = *out;
    check_matrix(c, "out");
    TORCH_CHECK(c.device() == a.device(), "tck.hgemm: out is on another device");
    TORCH_CHECK(c.size(0) == m && c.size(1) == n, "tck.hgemm: out must be ", m, "x", n, ", got ", c.sizes());
  } else {
    TORCH_CHECK(beta == 0.0, "tck.hgemm: beta != 0 needs an out tensor");
    c = torch::empty({ m, n }, a.options());
  }
  const c10::cuda::CUDAGuard guard(a.device());
  tck::HgemmOptions options;
  options.algo = parse_algo(algo);
  const tck::Status status = tck::hgemm(
      m, n, k, static_cast<float>(alpha), half_ptr<const __half>(a), leading_dim(a), half_ptr<const __half>(b),
      leading_dim(b), static_cast<float>(beta), half_ptr<__half>(c), leading_dim(c),
      c10::cuda::getCurrentCUDAStream(a.get_device()).stream(), options
  );
  TORCH_CHECK(status == tck::Status::kSuccess, "tck.hgemm: ", tck::status_string(status));
  return c;
}

std::vector<std::string> algo_names() {
  std::vector<std::string> names;
  for (const auto &entry : algos()) names.push_back(entry.first);
  return names;
}

std::string auto_algo(int64_t m, int64_t n, int64_t k) { return tck::algo_name(tck::auto_algo(m, n, k)); }

// ---------------------------------------------------------------------------------------------
// Attention

tck::AttnAlgo parse_attn_algo(const std::string &name) {
  for (int i = static_cast<int>(tck::AttnAlgo::kAuto); i <= static_cast<int>(tck::AttnAlgo::kM16N64); ++i) {
    const auto a = static_cast<tck::AttnAlgo>(i);
    if (name == tck::attn_algo_name(a)) return a;
  }
  TORCH_CHECK(false, "tck.attention: unknown algo '", name, "'");
}

std::vector<std::string> attn_algo_names() {
  std::vector<std::string> names;
  for (int i = static_cast<int>(tck::AttnAlgo::kAuto); i <= static_cast<int>(tck::AttnAlgo::kM16N64); ++i)
    names.emplace_back(tck::attn_algo_name(static_cast<tck::AttnAlgo>(i)));
  return names;
}

void check_attn_operand(const torch::Tensor &t, const char *name) {
  TORCH_CHECK(t.is_cuda(), "tck.attention: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.scalar_type() == torch::kHalf, "tck.attention: ", name, " must be float16, got ", t.scalar_type());
  TORCH_CHECK(t.dim() == 4, "tck.attention: ", name, " must be 4-D [batch, heads, seq, head_dim], got ", t.dim(), "-D");
}

// The kernel reads 16-byte chunks: head_dim contiguous, the other strides multiples of 8
// elements, 16-byte aligned data. Anything else is copied once. A dimension of size 1 is never
// stepped over, so its stride is passed as 0.
torch::Tensor kernel_ready(const torch::Tensor &t) {
  bool ok = reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 && (t.size(3) <= 1 || t.stride(3) == 1);
  for (int i = 0; i < 3 && ok; ++i) ok = t.size(i) <= 1 || t.stride(i) % 8 == 0;
  // contiguous() would return an already contiguous but misaligned tensor unchanged.
  return ok ? t : t.clone(at::MemoryFormat::Contiguous);
}

void strides3(const torch::Tensor &t, int64_t (&s)[3]) {
  for (int i = 0; i < 3; ++i) s[i] = t.size(i) <= 1 ? 0 : t.stride(i);
}

tck::AttentionArgs attn_args(const torch::Tensor &q, const torch::Tensor &k, const torch::Tensor &v, bool causal,
                             double scale) {
  check_attn_operand(q, "q");
  check_attn_operand(k, "k");
  check_attn_operand(v, "v");
  TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "tck.attention: q, k and v are on different devices");
  TORCH_CHECK(k.sizes() == v.sizes(), "tck.attention: k and v differ in shape: ", k.sizes(), " vs ", v.sizes());
  TORCH_CHECK(q.size(0) == k.size(0), "tck.attention: q and k differ in batch size");
  TORCH_CHECK(q.size(3) == k.size(3), "tck.attention: q and k differ in head_dim");
  TORCH_CHECK(q.size(3) == 64 || q.size(3) == 128, "tck.attention: head_dim must be 64 or 128, got ", q.size(3));
  TORCH_CHECK(k.size(1) > 0 && q.size(1) % k.size(1) == 0, "tck.attention: the ", q.size(1),
              " query heads must be a multiple of the ", k.size(1), " key/value heads");
  TORCH_CHECK(std::isfinite(scale) && scale > 0.0, "tck.attention: scale must be finite and > 0, got ", scale);
  tck::AttentionArgs a;
  a.batch = q.size(0);
  a.heads_q = q.size(1);
  a.heads_kv = k.size(1);
  a.seq_q = q.size(2);
  a.seq_k = k.size(2);
  a.head_dim = q.size(3);
  a.scale = static_cast<float>(scale);
  a.causal = causal;
  return a;
}

std::vector<torch::Tensor> attention(const torch::Tensor &q_in, const torch::Tensor &k_in, const torch::Tensor &v_in,
                                     bool causal, double scale, bool return_lse, int64_t num_splits,
                                     const std::string &algo) {
  tck::AttentionArgs a = attn_args(q_in, k_in, v_in, causal, scale);
  TORCH_CHECK(num_splits >= 0 && num_splits <= 256, "tck.attention: num_splits must be in [0, 256]");
  const torch::Tensor q = kernel_ready(q_in), k = kernel_ready(k_in), v = kernel_ready(v_in);
  torch::Tensor o = torch::empty({ a.batch, a.heads_q, a.seq_q, a.head_dim }, q.options());
  torch::Tensor lse;
  if (return_lse) lse = torch::empty({ a.batch, a.heads_q, a.seq_q }, q.options().dtype(torch::kFloat));
  if (o.numel() == 0) return return_lse ? std::vector<torch::Tensor>{ o, lse } : std::vector<torch::Tensor>{ o };

  const c10::cuda::CUDAGuard guard(q.device());
  a.q = half_ptr<const __half>(q);
  a.k = half_ptr<const __half>(k);
  a.v = half_ptr<const __half>(v);
  a.o = half_ptr<__half>(o);
  a.lse = return_lse ? lse.data_ptr<float>() : nullptr;
  strides3(q, a.q_strides);
  strides3(k, a.k_strides);
  strides3(v, a.v_strides);
  strides3(o, a.o_strides);

  tck::AttentionOptions opt;
  opt.algo = parse_attn_algo(algo);
  opt.num_splits = static_cast<int>(num_splits);
  tck::AttentionPlan plan;
  tck::Status status = tck::attention_plan(a, opt, &plan);
  TORCH_CHECK(status == tck::Status::kSuccess, "tck.attention: ", tck::status_string(status));
  torch::Tensor workspace;
  if (plan.workspace_bytes > 0) {
    workspace = torch::empty({ static_cast<int64_t>(plan.workspace_bytes) }, q.options().dtype(torch::kUInt8));
    opt.workspace = workspace.data_ptr();
    opt.workspace_bytes = plan.workspace_bytes;
  }
  status = tck::attention(a, c10::cuda::getCurrentCUDAStream(q.get_device()).stream(), opt);
  TORCH_CHECK(status == tck::Status::kSuccess, "tck.attention: ", tck::status_string(status));
  // The workspace goes back to the caching allocator, which orders reuse on this stream.
  return return_lse ? std::vector<torch::Tensor>{ o, lse } : std::vector<torch::Tensor>{ o };
}

std::tuple<std::string, int64_t, int64_t> attention_plan(const torch::Tensor &q, const torch::Tensor &k,
                                                         const torch::Tensor &v, bool causal, double scale,
                                                         int64_t num_splits, const std::string &algo) {
  tck::AttentionArgs a = attn_args(q, k, v, causal, scale);
  tck::AttentionOptions opt;
  opt.algo = parse_attn_algo(algo);
  opt.num_splits = static_cast<int>(num_splits);
  const c10::cuda::CUDAGuard guard(q.device());
  tck::AttentionPlan plan;
  const tck::Status status = tck::attention_plan(a, opt, &plan);
  TORCH_CHECK(status == tck::Status::kSuccess, "tck.attention: ", tck::status_string(status));
  return { tck::attn_algo_name(plan.algo), plan.num_splits, static_cast<int64_t>(plan.workspace_bytes) };
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
  mod.doc() = "Hand-written tensor-core kernels";
  mod.def(
      "hgemm", &hgemm, "alpha * a @ b + beta * out (float16, FP32 accumulation)", pybind11::arg("a"),
      pybind11::arg("b"), pybind11::arg("out") = pybind11::none(), pybind11::arg("alpha") = 1.0,
      pybind11::arg("beta") = 0.0, pybind11::arg("algo") = "auto"
  );
  mod.def("algo_names", &algo_names, "Names accepted by hgemm(algo=...)");
  mod.def(
      "auto_algo", &auto_algo, "The algorithm 'auto' picks for an m x n x k problem", pybind11::arg("m"),
      pybind11::arg("n"), pybind11::arg("k")
  );
  mod.def(
      "attention", &attention, "softmax(scale * q k^T [+ causal mask]) v", pybind11::arg("q"), pybind11::arg("k"),
      pybind11::arg("v"), pybind11::arg("causal"), pybind11::arg("scale"), pybind11::arg("return_lse"),
      pybind11::arg("num_splits"), pybind11::arg("algo")
  );
  mod.def(
      "attention_plan", &attention_plan, "(kernel, splits, workspace bytes) attention would use", pybind11::arg("q"),
      pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("causal"), pybind11::arg("scale"),
      pybind11::arg("num_splits"), pybind11::arg("algo")
  );
  mod.def("attention_algo_names", &attn_algo_names, "Names accepted by attention(algo=...)");
}
