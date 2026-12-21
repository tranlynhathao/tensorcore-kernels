"""Attention forward: tck.attention against what runs on the same GPU.

    python bench/bench_attention.py --suite prefill|decode|all [--rounds N] [--out DIR]
    python bench/bench_attention.py --once IMPL SHAPE [--once-reps N]   (one implementation, for ncu)
    python bench/bench_attention.py --list-shapes SUITE

Implementations (each skipped where it cannot run, with the reason in the output):
    tck              tck.attention, kernel and split chosen automatically
    tck-1pass        tck.attention with num_splits=1 (no split over the keys)
    tck:CONFIG       tck.attention with one kernel configuration (m64n64, m128n64, m16n64)
    sdpa-efficient   torch scaled_dot_product_attention, memory-efficient backend (CUTLASS kernel)
    sdpa-math        torch scaled_dot_product_attention, math backend (matmul, softmax, matmul)
    sdpa-flash       torch scaled_dot_product_attention, flash backend (FlashAttention-2; needs sm_80)
    flash-attn-1     FlashAttention 1.x (the last release with Turing support), if installed

Grouped-query shapes give torch K and V already expanded to every query head (outside the timed
region): the most favourable input for it. Decode shapes are not causal (one new query sees the
whole cache) and the others use the usual causal mask when "causal" is set; seq_q == seq_k there,
so torch's top-left and tck's bottom-right alignment coincide.

Wall-clock timing: the implementations run in a shuffled order every round (fixed seed), each
call after a 16 MiB write that evicts L2, so no input is cache-resident; CUDA events time one
call. The reported speedup is the median over rounds of the paired ratio t(other) / t(tck), which
cancels the slow clock drift of the T4's 70 W power cap.
"""

import argparse
import csv
import os
import random
import statistics
import sys

import torch
import torch.nn.functional as F

import tck

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # older torch
    SDPBackend = sdpa_kernel = None

try:
    import flash_attn

    FLASH_ATTN_VERSION = getattr(flash_attn, "__version__", "?")
except ImportError:
    flash_attn = None
    FLASH_ATTN_VERSION = None

# name: (batch, heads_q, heads_kv, seq_q, seq_k, head_dim, causal)
SUITES = {
    "prefill": {
        "d64-s1k": (8, 16, 16, 1024, 1024, 64, False),
        "d64-s1k-causal": (8, 16, 16, 1024, 1024, 64, True),
        "d64-s4k": (2, 16, 16, 4096, 4096, 64, False),
        "d64-s4k-causal": (2, 16, 16, 4096, 4096, 64, True),
        "d64-s16k-causal": (1, 8, 8, 16384, 16384, 64, True),
        "d128-s1k": (8, 16, 16, 1024, 1024, 128, False),
        "d128-s1k-causal": (8, 16, 16, 1024, 1024, 128, True),
        "d128-s4k": (2, 16, 16, 4096, 4096, 128, False),
        "d128-s4k-causal": (2, 16, 16, 4096, 4096, 128, True),
        "d128-s16k-causal": (1, 8, 8, 16384, 16384, 128, True),
        "gqa32x8-s4k-causal": (1, 32, 8, 4096, 4096, 128, True),
    },
    "decode": {
        "gqa32x8-b1-k1k": (1, 32, 8, 1, 1024, 128, False),
        "gqa32x8-b1-k4k": (1, 32, 8, 1, 4096, 128, False),
        "gqa32x8-b1-k16k": (1, 32, 8, 1, 16384, 128, False),
        "gqa32x8-b1-k64k": (1, 32, 8, 1, 65536, 128, False),
        "gqa32x8-b8-k4k": (8, 32, 8, 1, 4096, 128, False),
        "gqa32x8-b8-k16k": (8, 32, 8, 1, 16384, 128, False),
        "gqa32x8-b32-k4k": (32, 32, 8, 1, 4096, 128, False),
        "mha32-b1-k4k": (1, 32, 32, 1, 4096, 128, False),
        "mha32-b1-k16k": (1, 32, 32, 1, 16384, 128, False),
        "mha16-d64-b8-k4k": (8, 16, 16, 1, 4096, 64, False),
        "gqa32x8-b4-q4-k4k": (4, 32, 8, 4, 4096, 128, False),
    },
}
IMPLS = ["tck", "tck-1pass", "sdpa-efficient", "sdpa-math", "sdpa-flash", "flash-attn-1"]
MATH_LIMIT_BYTES = 4 << 30  # the math backend materializes the [b, h, sq, sk] score matrix


def all_shapes():
    out = {}
    for suite in SUITES.values():
        out.update(suite)
    return out


def flops(shape):
    b, hq, _, sq, sk, d, causal = shape
    if causal:
        # Query i sees min(sk, i + 1 + sk - sq) keys.
        seen = sum(min(sk, i + 1 + sk - sq) for i in range(sq)) if sq <= 65536 else sq * sk / 2
    else:
        seen = sq * sk
    return 4.0 * b * hq * d * seen


def kv_bytes(shape):
    b, _, hk, _, sk, d, _ = shape
    return 2 * b * hk * sk * d * 2


class Problem:
    def __init__(self, shape, seed=0):
        b, hq, hk, sq, sk, d, causal = shape
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.shape = shape
        self.causal = causal
        self.q = torch.randn(b, hq, sq, d, device="cuda", dtype=torch.half, generator=g)
        self.k = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.half, generator=g)
        self.v = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.half, generator=g)
        self._expanded = None
        self._fa1 = None

    def expanded(self):
        """K and V repeated to every query head, for implementations without grouped heads."""
        if self._expanded is None:
            group = self.q.shape[1] // self.k.shape[1]
            if group == 1:
                self._expanded = (self.k, self.v)
            else:
                self._expanded = (
                    self.k.repeat_interleave(group, dim=1),
                    self.v.repeat_interleave(group, dim=1),
                )
        return self._expanded

    def fa1_inputs(self):
        """[total, heads, d] tensors and cumulative lengths for flash_attn_unpadded_func."""
        if self._fa1 is None:
            b, hq, _, sq, sk, d, _ = self.shape
            k, v = self.expanded()
            qf = self.q.transpose(1, 2).reshape(b * sq, hq, d).contiguous()
            kf = k.transpose(1, 2).reshape(b * sk, hq, d).contiguous()
            vf = v.transpose(1, 2).reshape(b * sk, hq, d).contiguous()
            cq = torch.arange(0, (b + 1) * sq, sq, device="cuda", dtype=torch.int32)
            ck = torch.arange(0, (b + 1) * sk, sk, device="cuda", dtype=torch.int32)
            self._fa1 = (qf, kf, vf, cq, ck)
        return self._fa1


def sdpa_call(backend_name):
    def run(p):
        k, v = p.expanded()
        backend = getattr(SDPBackend, backend_name)
        with sdpa_kernel([backend]):
            return F.scaled_dot_product_attention(p.q, k, v, is_causal=p.causal)

    return run


def fa1_call(p):
    from flash_attn.flash_attn_interface import flash_attn_unpadded_func

    _, _, _, sq, sk, d, causal = p.shape
    qf, kf, vf, cq, ck = p.fa1_inputs()
    return flash_attn_unpadded_func(qf, kf, vf, cq, ck, sq, sk, 0.0, softmax_scale=d**-0.5, causal=causal)


def make_impl(name, shape):
    """(callable, None) or (None, reason it cannot run)."""
    b, hq, _, sq, sk, d, _ = shape
    if name == "tck":
        return (lambda p: tck.attention(p.q, p.k, p.v, causal=p.causal)), None
    if name == "tck-1pass":
        return (lambda p: tck.attention(p.q, p.k, p.v, causal=p.causal, num_splits=1)), None
    if name.startswith("tck:"):  # one kernel configuration, e.g. tck:m64n64
        algo = name[4:]
        return (lambda p: tck.attention(p.q, p.k, p.v, causal=p.causal, algo=algo)), None
    if name.startswith("sdpa-"):
        if sdpa_kernel is None:
            return None, "torch.nn.attention.sdpa_kernel missing"
        backend = {"sdpa-efficient": "EFFICIENT_ATTENTION", "sdpa-math": "MATH", "sdpa-flash": "FLASH_ATTENTION"}[name]
        if name == "sdpa-math" and b * hq * sq * sk * 4 > MATH_LIMIT_BYTES:
            return None, "score matrix above 4 GiB"
        return sdpa_call(backend), None
    if name == "flash-attn-1":
        if flash_attn is None:
            return None, "flash-attn not installed"
        if not FLASH_ATTN_VERSION.startswith("1."):
            return None, f"flash-attn {FLASH_ATTN_VERSION} is not 1.x"
        return fa1_call, None
    raise ValueError(name)


def check_runs(fn, p):
    try:
        out = fn(p)
        torch.cuda.synchronize()
        return out, None
    except (RuntimeError, torch.cuda.OutOfMemoryError) as e:  # backend refused or out of memory
        torch.cuda.synchronize()
        msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        return None, msg[:120]


def bench_shape(tag, shape, impls, rounds, writer):
    p = Problem(shape)
    flush = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    ready, skipped = {}, {}
    ref = None
    for name in impls:
        fn, why = make_impl(name, shape)
        if fn is None:
            skipped[name] = why
            continue
        out, why = check_runs(fn, p)
        if out is None:
            skipped[name] = why
            continue
        if name == "flash-attn-1":
            b, hq, _, sq, _, d, _ = shape
            out = out.reshape(b, sq, hq, d).transpose(1, 2)
        if ref is None:
            ref = out.float()
        else:  # every implementation must agree before its time counts
            err = ((out.float() - ref).norm() / ref.norm()).item()
            if not err < 2**-8:
                skipped[name] = f"disagrees with {impls[0]}: relative error {err:.2e}"
                continue
        ready[name] = fn
    for _ in range(3):  # warm-up
        for fn in ready.values():
            fn(p)
    torch.cuda.synchronize()

    rng = random.Random(1234)
    times = {name: [] for name in ready}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        order = list(ready)
        rng.shuffle(order)
        for name in order:
            flush.zero_()
            start.record()
            ready[name](p)
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end))
    del p, flush
    torch.cuda.empty_cache()

    rows = []
    base = times.get("tck")
    for name in impls:
        if name in skipped:
            rows.append((tag, name, "", "", "", "", skipped[name]))
            continue
        t = statistics.median(times[name])
        tflops = flops(shape) / (t * 1e-3) / 1e12
        gbs = kv_bytes(shape) / (t * 1e-3) / 1e9
        ratio = statistics.median(o / s for o, s in zip(times[name], base)) if base else float("nan")
        rows.append((tag, name, f"{t:.4f}", f"{tflops:.2f}", f"{gbs:.1f}", f"{ratio:.3f}", ""))
    for r in rows:
        writer.writerow(r)
        print(
            f"{r[0]:<22} {r[1]:<15} "
            + (f"{r[2]:>9} ms {r[3]:>7} TFLOPS {r[4]:>7} GB/s  t/t(tck) {r[5]}" if r[2] else f"skipped: {r[6]}"),
            flush=True,
        )


def run_once(impl, tag, reps):
    shape = all_shapes()[tag]
    fn, why = make_impl(impl, shape)
    if fn is None:
        print(f"skipped: {why}")
        return
    p = Problem(shape)
    if impl.startswith("sdpa") or impl == "flash-attn-1":
        p.expanded()
        if impl == "flash-attn-1":
            p.fa1_inputs()
    out, why = check_runs(fn, p)  # also builds any lazy state outside the profiled range
    if out is None:
        print(f"skipped: {why}")
        return
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("measure")
    for _ in range(reps):
        fn(p)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description="Attention forward benchmark")
    ap.add_argument("--suite", default="all", choices=["all", *SUITES])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--impls", default=",".join(IMPLS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--once", nargs=2, metavar=("IMPL", "SHAPE"))
    ap.add_argument("--once-reps", type=int, default=3)
    ap.add_argument("--list-shapes", metavar="SUITE")
    args = ap.parse_args()

    if args.list_shapes:
        for tag in (all_shapes() if args.list_shapes == "all" else SUITES[args.list_shapes]):
            print(tag)
        return
    if args.once:
        run_once(args.once[0], args.once[1], args.once_reps)
        return

    props = torch.cuda.get_device_properties(0)
    print(f"device: {props.name}, torch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"flash-attn {FLASH_ATTN_VERSION}")
    impls = args.impls.split(",")
    suites = list(SUITES) if args.suite == "all" else [args.suite]
    out_path = os.path.join(args.out, "bench-attention.csv") if args.out else None
    if args.out:
        os.makedirs(args.out, exist_ok=True)
    with open(out_path, "w", newline="") if out_path else open(os.devnull, "w") as f:
        writer = csv.writer(f)
        writer.writerow(["shape", "impl", "median_ms", "tflops", "kv_gbs", "t_over_t_tck", "note"])
        for suite in suites:
            print(f"--- {suite}")
            for tag, shape in SUITES[suite].items():
                bench_shape(tag, shape, impls, args.rounds, writer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
