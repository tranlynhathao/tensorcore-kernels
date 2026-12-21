"""Hand-written tensor-core kernels (CUDA C++) for PyTorch."""

from typing import Optional

import torch

from . import _C

__all__ = ["hgemm", "algo_names", "auto_algo", "attention", "attention_plan", "attention_algo_names"]


def hgemm(
    a: torch.Tensor,
    b: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    algo: str = "auto",
) -> torch.Tensor:
    """Return ``alpha * a @ b + beta * out`` for 2-D float16 CUDA tensors.

    Products are accumulated in FP32 and rounded to float16 once. ``a`` and ``b`` (and ``out``)
    must be row-major with unit stride along dim 1; any row stride is accepted, so row slices and
    padded buffers work without a copy. With ``beta == 0`` the old contents of ``out`` are ignored.
    Runs on the current CUDA stream. Raises RuntimeError on bad input, including an ``out`` that
    overlaps ``a`` or ``b``.
    """
    return _C.hgemm(a, b, out, float(alpha), float(beta), algo)


def algo_names() -> list:
    """Names accepted by ``hgemm(algo=...)``."""
    return _C.algo_names()


def auto_algo(m: int, n: int, k: int) -> str:
    """The kernel ``algo="auto"`` picks for an m x n x k problem on the current device."""
    return _C.auto_algo(m, n, k)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    scale: Optional[float] = None,
    return_lse: bool = False,
    num_splits: int = 0,
    algo: str = "auto",
):
    """Return ``softmax(scale * q @ k^T [+ mask]) @ v`` for float16 CUDA tensors.

    ``q`` is ``[batch, heads_q, seq_q, head_dim]`` and ``k``, ``v`` are ``[batch, heads_kv, seq_k,
    head_dim]``, the layout of ``torch.nn.functional.scaled_dot_product_attention``. ``heads_q``
    must be a multiple of ``heads_kv`` (grouped-query attention); head_dim is 64 or 128. Strided
    views work without a copy when head_dim is contiguous, the other strides are multiples of 8
    and the data is 16-byte aligned, so a ``[b, s, h, d]`` tensor passed as ``x.transpose(1, 2)``
    is read in place; anything else is copied once.

    ``causal``: query i sees key j when ``j <= i + seq_k - seq_q`` (bottom-right aligned, as in
    decoding with a KV cache; the usual lower triangle when seq_q == seq_k). This differs from
    ``scaled_dot_product_attention(is_causal=True)`` when seq_q != seq_k, which aligns top-left.
    A query that sees no key returns zeros (and lse = -inf).

    ``scale`` defaults to ``head_dim ** -0.5``. With ``return_lse`` the result is ``(out, lse)``,
    lse being the float32 ``[batch, heads_q, seq_q]`` log-sum-exp of the scaled scores.
    ``num_splits`` = 0 splits the keys over several blocks when batch and heads alone would leave
    SMs idle (decoding); 1 forces one pass. Runs on the current CUDA stream.
    """
    if scale is None:
        scale = q.shape[-1] ** -0.5
    result = _C.attention(q, k, v, bool(causal), float(scale), bool(return_lse), int(num_splits), algo)
    return (result[0], result[1]) if return_lse else result[0]


def attention_plan(q, k, v, *, causal=False, scale=None, num_splits=0, algo="auto"):
    """``(kernel, splits, workspace_bytes)`` that ``attention`` would use for these tensors."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return _C.attention_plan(q, k, v, bool(causal), float(scale), int(num_splits), algo)


def attention_algo_names() -> list:
    """Names accepted by ``attention(algo=...)``."""
    return _C.attention_algo_names()
