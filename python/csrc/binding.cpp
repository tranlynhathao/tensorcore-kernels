// PyTorch binding for tck::hgemm. Runs on the current CUDA stream of the tensors' device.

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <string>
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
}
