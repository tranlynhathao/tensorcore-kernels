"""Decode time against the number of key splits (tck.attention num_splits), on the wall clock.

    python3 results/2026-12-21_t4_attention/splits_sweep.py results/2026-12-21_t4_attention/splits.csv

Each round runs every split count once, in a new random order, with a 16 MiB write before each
call to flush L2, timed by CUDA events. Reported: median K+V GB/s over the rounds, and the median
over rounds of t(1 split) / t(s splits), so above 1 means splitting helped.
"""

import csv
import random
import statistics
import sys

import torch

import tck

SHAPES = [  # batch, heads_q, heads_kv, seq_q, seq_k, head_dim
    (1, 32, 32, 1, 4096, 128),
    (1, 32, 32, 1, 16384, 128),
    (8, 16, 16, 1, 4096, 64),
    (8, 32, 8, 1, 4096, 128),
    (4, 32, 8, 4, 4096, 128),
    (1, 32, 8, 1, 4096, 128),
    (1, 32, 8, 1, 16384, 128),
]
SPLITS = [1, 2, 3, 4, 5, 6, 8, 16, 32]
ROUNDS = 25


def main(out):
    random.seed(0)
    torch.manual_seed(0)
    flush = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    rows = []
    for shape in SHAPES:
        b, hq, hk, sq, sk, d = shape
        q = torch.randn(b, hq, sq, d, device="cuda", dtype=torch.half)
        k = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.half)
        v = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.half)
        gb = 2 * k.numel() * 2 / 1e9
        auto = tck.attention_plan(q, k, v)[1]
        real = {s: tck.attention_plan(q, k, v, num_splits=s)[1] for s in SPLITS}
        for s in SPLITS:
            tck.attention(q, k, v, num_splits=s)
        times = {s: [] for s in SPLITS}
        for _ in range(ROUNDS):
            order = SPLITS[:]
            random.shuffle(order)
            for s in order:
                flush.zero_()
                a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                tck.attention(q, k, v, num_splits=s)
                z.record()
                torch.cuda.synchronize()
                times[s].append(a.elapsed_time(z))
        for s in SPLITS:
            ratio = statistics.median(t1 / ts for t1, ts in zip(times[1], times[s]))
            ms = statistics.median(times[s])
            rows.append([*shape, s, real[s], auto, f"{ms:.4f}", f"{gb / ms * 1e3:.1f}", f"{ratio:.3f}"])
        line = " ".join(f"{s}:{gb / statistics.median(times[s]) * 1e3:.0f}" for s in SPLITS)
        print(shape, "auto", auto, "GB/s by requested splits:", line, flush=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "heads_q", "heads_kv", "seq_q", "seq_k", "head_dim", "requested_splits", "splits",
                    "auto_splits", "median_ms", "kv_gbs", "speedup_vs_1"])
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
