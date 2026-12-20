"""Hand-written tensor-core kernels (CUDA C++) for PyTorch."""

from typing import Optional

import torch

from . import _C

__all__ = ["hgemm", "algo_names", "auto_algo"]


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
