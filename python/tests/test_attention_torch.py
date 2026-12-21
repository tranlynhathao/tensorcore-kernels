"""tck.attention through PyTorch: results, layouts, grouped heads, masks, streams and errors."""

import math

import pytest
import torch

import tck

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

ALGOS = tck.attention_algo_names()


def reference(q, k, v, causal, scale=None):
    """FP32 attention with the bottom-right causal mask and grouped heads expanded."""
    b, hq, sq, d = q.shape
    hk, sk = k.shape[1], k.shape[2]
    scale = d**-0.5 if scale is None else scale
    kf = k.float().repeat_interleave(hq // hk, dim=1)
    vf = v.float().repeat_interleave(hq // hk, dim=1)
    s = (q.float() @ kf.transpose(-1, -2)) * scale
    if causal:
        i = torch.arange(sq, device=q.device)[:, None]
        j = torch.arange(sk, device=q.device)[None, :]
        s = s.masked_fill(j > i + (sk - sq), float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.softmax(s, dim=-1).nan_to_num(0.0)  # rows without a visible key -> 0
    return p @ vf, lse


def rel_err(x, ref):
    return ((x.float() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def make(b, hq, hk, sq, sk, d, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(b, hq, sq, d, device="cuda", dtype=torch.half, generator=g)
    k = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.half, generator=g)
    v = torch.randn(b, hk, sk, d, device="cuda", dtype=torch.half, generator=g)
    return q, k, v


SHAPES = [
    (1, 1, 1, 1, 1),
    (2, 4, 4, 37, 200),
    (1, 8, 2, 128, 128),
    (2, 6, 1, 129, 1000),
    (1, 32, 8, 1, 4097),
    (3, 8, 8, 5, 300),
    (1, 4, 4, 300, 100),
]


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("b,hq,hk,sq,sk", SHAPES)
def test_matches_fp32_reference(algo, d, causal, b, hq, hk, sq, sk):
    q, k, v = make(b, hq, hk, sq, sk, d, seed=sq * 31 + sk)
    out, lse = tck.attention(q, k, v, causal=causal, return_lse=True, algo=algo)
    ref, ref_lse = reference(q, k, v, causal)
    assert out.shape == q.shape and out.dtype == torch.half
    assert rel_err(out, ref) < 2**-10
    finite = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), finite)
    assert torch.allclose(lse[finite], ref_lse[finite], rtol=1e-5, atol=1e-5)
    assert torch.all(out[~finite] == 0)


def test_no_less_accurate_than_torch_sdpa():
    q, k, v = make(2, 16, 16, 1024, 1024, 128, seed=1)
    ref, _ = reference(q, k, v, causal=True)
    ours = rel_err(tck.attention(q, k, v, causal=True), ref)
    torch_err = rel_err(torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True), ref)
    assert ours <= 1.5 * torch_err + 1e-5, (ours, torch_err)


@pytest.mark.parametrize("num_splits", [1, 2, 7, 0])
def test_split_counts_agree(num_splits):
    q, k, v = make(1, 8, 2, 3, 5000, 128, seed=2)
    ref, _ = reference(q, k, v, causal=False)
    out = tck.attention(q, k, v, num_splits=num_splits)
    assert rel_err(out, ref) < 2**-10


def test_reads_bshd_views_in_place():
    # [b, s, h, d] storage, as FlashAttention and many model codes keep it.
    g = torch.Generator(device="cuda").manual_seed(3)
    qs = torch.randn(2, 77, 8, 64, device="cuda", dtype=torch.half, generator=g)
    ks = torch.randn(2, 300, 2, 64, device="cuda", dtype=torch.half, generator=g)
    vs = torch.randn(2, 300, 2, 64, device="cuda", dtype=torch.half, generator=g)
    q, k, v = qs.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2)
    ref, _ = reference(q, k, v, causal=True)
    assert rel_err(tck.attention(q, k, v, causal=True), ref) < 2**-10


def test_packed_qkv_and_broadcast_kv():
    g = torch.Generator(device="cuda").manual_seed(4)
    qkv = torch.randn(2, 100, 3, 4, 128, device="cuda", dtype=torch.half, generator=g)  # [b, s, 3, h, d]
    q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
    ref, _ = reference(q, k, v, causal=False)
    assert rel_err(tck.attention(q, k, v), ref) < 2**-10
    # K and V shared by every batch entry through a stride-0 view.
    k1, v1 = k[:1].expand(2, -1, -1, -1), v[:1].expand(2, -1, -1, -1)
    ref, _ = reference(q, k1, v1, causal=False)
    assert rel_err(tck.attention(q, k1, v1), ref) < 2**-10


def test_copies_unaligned_input():
    q, k, v = make(1, 2, 2, 50, 60, 64, seed=5)
    buf = torch.empty(q.numel() + 1, device="cuda", dtype=torch.half)
    q_odd = buf[1:].view_as(q).copy_(q)  # data 2 bytes past 16-byte alignment
    ref, _ = reference(q, k, v, causal=False)
    assert rel_err(tck.attention(q_odd, k, v), ref) < 2**-10


def test_causal_is_bottom_right_aligned():
    # Decoding: one new query sees the whole cache, like is_causal=False in torch.
    q, k, v = make(1, 4, 4, 1, 333, 64, seed=6)
    ours = tck.attention(q, k, v, causal=True)
    full = tck.attention(q, k, v, causal=False)
    assert torch.equal(ours, full)
    # More queries than keys: the first seq_q - seq_k queries see nothing.
    q, k, v = make(1, 2, 2, 10, 4, 64, seed=7)
    out, lse = tck.attention(q, k, v, causal=True, return_lse=True)
    assert torch.all(out[:, :, :6] == 0) and torch.all(torch.isneginf(lse[:, :, :6]))
    assert torch.all(torch.isfinite(lse[:, :, 6:]))


def test_custom_scale_and_zero_keys():
    q, k, v = make(1, 2, 2, 20, 30, 128, seed=8)
    ref, _ = reference(q, k, v, causal=False, scale=0.3)
    assert rel_err(tck.attention(q, k, v, scale=0.3), ref) < 2**-10
    out, lse = tck.attention(q, k[:, :, :0], v[:, :, :0], return_lse=True)
    assert torch.all(out == 0) and torch.all(torch.isneginf(lse))


def test_runs_on_the_current_stream():
    q, k, v = make(2, 16, 16, 512, 512, 64, seed=9)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = tck.attention(q, k, v, causal=True)
        expected = tck.attention(q, k, v, causal=True, num_splits=1, algo="m64n64")
    stream.synchronize()
    ref, _ = reference(q, k, v, causal=True)
    assert rel_err(out, ref) < 2**-10 and rel_err(expected, ref) < 2**-10


def test_deterministic():
    q, k, v = make(1, 32, 8, 1, 8000, 128, seed=10)
    first = tck.attention(q, k, v)
    for _ in range(3):
        assert torch.equal(tck.attention(q, k, v), first)


def test_plan_names_a_kernel():
    q, k, v = make(1, 32, 8, 1, 8192, 128)
    kernel, splits, workspace = tck.attention_plan(q, k, v)
    assert kernel in ALGOS and kernel != "auto"
    assert splits > 1 and workspace > 0  # 8 key/value heads alone fill few of the SMs
    kernel, splits, workspace = tck.attention_plan(q, k, v, num_splits=1)
    assert splits == 1 and workspace == 0


@pytest.mark.parametrize(
    "make_args, message",
    [
        (lambda q, k, v: (q.float(), k, v), "float16"),
        (lambda q, k, v: (q.cpu(), k, v), "CUDA tensor"),
        (lambda q, k, v: (q[0], k, v), "4-D"),
        (lambda q, k, v: (q, k, v[:, :, :-1]), "differ in shape"),
        (lambda q, k, v: (q[:1], k, v), "batch"),
        (lambda q, k, v: (q[..., :32], k[..., :32], v[..., :32]), "head_dim must be 64 or 128"),
        (lambda q, k, v: (q[:, :3], k[:, :2], v[:, :2]), "multiple"),
    ],
)
def test_rejects_bad_operands(make_args, message):
    q, k, v = make(2, 4, 4, 16, 16, 64)
    with pytest.raises(RuntimeError, match=message):
        tck.attention(*make_args(q, k, v))


def test_rejects_bad_options():
    q, k, v = make(1, 2, 2, 16, 16, 64)
    with pytest.raises(RuntimeError, match="scale"):
        tck.attention(q, k, v, scale=-1.0)
    with pytest.raises(RuntimeError, match="scale"):
        tck.attention(q, k, v, scale=math.nan)
    with pytest.raises(RuntimeError, match="unknown algo"):
        tck.attention(q, k, v, algo="fastest")
    with pytest.raises(RuntimeError, match="num_splits"):
        tck.attention(q, k, v, num_splits=-1)
