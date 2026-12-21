"""Builds the PyTorch extension tck._C from the CUDA sources in ../src.

    pip install --no-build-isolation ./python

The target GPU comes from TORCH_CUDA_ARCH_LIST, or from the visible GPU when it is unset.
"""

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
kernels = [
    "api.cu",
    "hgemm_simple.cu",
    "hgemm_wmma.cu",
    "hgemm_mma.cu",
    "attention.cu",
    "attention_api.cu",
]

setup(
    name="tck",
    version="0.1.0",
    description="Hand-written tensor-core kernels (CUDA C++) for PyTorch",
    license="MIT",
    packages=["tck"],
    ext_modules=[
        CUDAExtension(
            name="tck._C",
            sources=[os.path.join(here, "csrc", "binding.cpp")]
            + [os.path.join(root, "src", f) for f in kernels],
            include_dirs=[os.path.join(root, "include"), os.path.join(root, "src")],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},  # PyTorch picks the C++ standard
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
