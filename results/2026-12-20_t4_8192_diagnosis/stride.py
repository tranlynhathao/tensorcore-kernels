"""One launch per kernel of an n x n x n FP16 GEMM, with the row stride ld = n or padded.

Run under Nsight Compute (see README.md): it records time, DRAM bytes, L2 hit rate and the SM clock
of every launch. Inputs are random, as in tck_bench.
"""
import torch

import tck

for n, pad in [(6144, 0), (7168, 0), (8064, 0), (8192, 0), (8192, 64), (8192, 128)]:
    ld = n + pad
    a, b, c = (torch.randn(n, ld, device="cuda", dtype=torch.float16)[:, :n] for _ in range(3))
    torch.mm(a, b)
    for algo in ("mma128x128", "mma128x256", "mma256x128"):
        tck.hgemm(a, b, c, algo=algo)
    torch.cuda.synchronize()
    print(f"n {n} ld {ld}: cublas, mma128x128, mma128x256, mma256x128", flush=True)
    del a, b, c
