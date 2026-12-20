"""Five-minute tour of tck on one NVIDIA GPU (written for the Colab T4).

    pip install --no-build-isolation ./python     # once, about 2 minutes
    python demo/demo.py                           # add --quick for a shorter run

1. Correctness: tck.hgemm against an FP32 reference, next to torch.matmul (cuBLAS).
2. Input validation: bad calls raise a clear error instead of touching memory.
3. Optimization ladder: each step from a naive kernel to the tuned one, timed at one shape.
4. Speed against cuBLAS on square and LLM-like shapes.

Timings are wall-clock on a T4 that a 70 W power cap throttles, so they move from run to run;
each kernel is timed next to cuBLAS in the same round and the ratio is the median of those pairs.
"""

import argparse
import statistics

import torch

import tck


def timed(fn, reps):
    """Median milliseconds of fn() over reps calls, each timed with CUDA events."""
    for _ in range(3):
        fn()
    times = []
    for _ in range(reps):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    return statistics.median(times)


def paired(fns, rounds, reps):
    """Times every fn once per round, in the same order, and returns the per-round medians."""
    out = [[] for _ in fns]
    for _ in range(rounds):
        for i, fn in enumerate(fns):
            out[i].append(timed(fn, reps))
    return out


def tflops(m, n, k, ms):
    return 2.0 * m * n * k / (ms * 1e-3) / 1e12


def section(title):
    print(f"\n== {title} ==")


def correctness():
    section("1. Correctness against an FP32 reference")
    torch.manual_seed(0)
    print(f"{'shape':>20}  {'tck algo':>12}  {'tck max err':>12}  {'cuBLAS max err':>14}  same as cuBLAS")
    for m, n, k in [(1, 1, 1), (129, 136, 72), (1000, 1000, 1000), (4096, 4096, 4096), (16, 4096, 4096)]:
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)
        ref = a.float() @ b.float()
        ours = tck.hgemm(a, b)
        theirs = a @ b
        e_ours = (ours.float() - ref).abs().max().item()
        e_theirs = (theirs.float() - ref).abs().max().item()
        same = "bit-exact" if torch.equal(ours, theirs) else f"max diff {(ours - theirs).abs().max().item():.3g}"
        print(f"{m:>6} x{n:>5} x{k:>5}  {tck.auto_algo(m, n, k):>12}  {e_ours:>12.4g}  {e_theirs:>14.4g}  {same}")


def validation():
    section("2. Input validation")
    a = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    cases = [
        ("float32 input", lambda: tck.hgemm(a.float(), a.float())),
        ("CPU tensor", lambda: tck.hgemm(a.cpu(), a.cpu())),
        ("shapes 64x64 @ 32x64", lambda: tck.hgemm(a, a[:32])),
        ("column-major view", lambda: tck.hgemm(a.t(), a)),
        ("out overlaps an input", lambda: tck.hgemm(a, a, out=a)),
        ("unknown algo", lambda: tck.hgemm(a, a, algo="fastest")),
    ]
    for name, call in cases:
        try:
            call()
            print(f"  {name:<24} NOT rejected")
        except RuntimeError as err:
            print(f"  {name:<24} rejected: {str(err).splitlines()[0]}")


def ladder(quick):
    m = n = k = 2048
    section(f"3. Optimization ladder at {m} x {n} x {k}")
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    c = torch.empty(m, n, device="cuda", dtype=torch.float16)
    steps = [
        ("naive", "one thread per output, FP32 FMA"),
        ("wmma", "tensor cores through the WMMA API"),
        ("mma128x128-noswizzle", "mma.sync + ldmatrix, plain shared-memory layout"),
        ("mma128x128-1stage", "+ XOR-swizzled shared memory (no bank conflicts)"),
        ("mma128x128", "+ 2-stage register prefetch pipeline"),
    ]
    fns = [lambda: torch.matmul(a, b, out=c)] + [lambda s=s: tck.hgemm(a, b, out=c, algo=s) for s, _ in steps]
    rounds, reps = (3, 5) if quick else (7, 10)
    times = paired(fns, rounds, reps)
    print(f"  {'kernel':<22} {'TFLOPS':>7} {'vs cuBLAS':>10}  what changed")
    for (name, what), t in zip(steps, times[1:]):
        ratio = statistics.median(cb / x for cb, x in zip(times[0], t))
        print(f"  {name:<22} {tflops(m, n, k, statistics.median(t)):>7.1f} {ratio:>9.0%}  {what}")
    print(f"  {'cuBLAS':<22} {tflops(m, n, k, statistics.median(times[0])):>7.1f} {'100%':>9}")


def speed(quick):
    section("4. Speed against cuBLAS (algo='auto')")
    shapes = [
        ("square", 1024, 1024, 1024),
        ("square", 4096, 4096, 4096),
        ("decode, 16 tokens", 16, 4096, 4096),
        ("decode, 16 tokens", 16, 11008, 4096),
        ("prefill, 2048 tokens", 2048, 4096, 4096),
    ]
    if quick:
        shapes = shapes[1:3]
    rounds, reps = (3, 5) if quick else (7, 10)
    print(f"  {'shape':<22} {'m x n x k':>20} {'kernel':>12} {'cuBLAS TFLOPS':>14} {'tck TFLOPS':>11} {'tck vs cuBLAS':>14}")
    for tag, m, n, k in shapes:
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)
        c = torch.empty(m, n, device="cuda", dtype=torch.float16)
        cb, ours = paired([lambda: torch.matmul(a, b, out=c), lambda: tck.hgemm(a, b, out=c)], rounds, reps)
        ratio = statistics.median(x / y for x, y in zip(cb, ours))
        print(
            f"  {tag:<22} {m:>6} x{n:>6} x{k:>5} {tck.auto_algo(m, n, k):>12}"
            f" {tflops(m, n, k, statistics.median(cb)):>14.1f} {tflops(m, n, k, statistics.median(ours)):>11.1f} {ratio:>14.0%}"
        )


def main():
    parser = argparse.ArgumentParser(description="Five-minute tour of tck on one NVIDIA GPU.")
    parser.add_argument("--quick", action="store_true", help="fewer shapes and repetitions")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs an NVIDIA GPU (on Colab: Runtime > Change runtime type > T4 GPU)")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU {props.name}, {props.multi_processor_count} SMs, sm_{props.major}{props.minor}; torch {torch.__version__}")
    correctness()
    validation()
    ladder(args.quick)
    speed(args.quick)


if __name__ == "__main__":
    main()
