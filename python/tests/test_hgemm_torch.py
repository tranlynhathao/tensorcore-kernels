"""tck.hgemm through PyTorch: results, strides, streams and error handling."""

import pytest
import torch

import tck

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

ALGOS = tck.algo_names()
SHAPES = [(1, 1, 1), (7, 5, 3), (128, 128, 32), (129, 136, 72), (255, 257, 259), (64, 4096, 512)]


def integer_matrix(rows, cols, lo=-2, hi=2, gen=None):
    return torch.randint(lo, hi + 1, (rows, cols), generator=gen, device="cuda").half()


def exact_reference(a, b):
    # Integer inputs: FP32 sums are exact, so one rounding to float16 gives the only right answer.
    return (a.float() @ b.float()).half()


@pytest.mark.parametrize("algo", ALGOS)
@pytest.mark.parametrize("m,n,k", SHAPES)
def test_bit_exact_on_integer_inputs(algo, m, n, k):
    gen = torch.Generator(device="cuda").manual_seed(m * 7919 + n * 31 + k)
    a, b = integer_matrix(m, k, gen=gen), integer_matrix(k, n, gen=gen)
    assert torch.equal(tck.hgemm(a, b, algo=algo), exact_reference(a, b))


@pytest.mark.parametrize("algo", ["auto", "wmma", "mma128x128", "mma64x64"])
def test_close_to_cublas_on_random_inputs(algo):
    torch.manual_seed(0)
    a = torch.randn(512, 1024, device="cuda", dtype=torch.half)
    b = torch.randn(1024, 768, device="cuda", dtype=torch.half)
    ref = a.float() @ b.float()
    ours, cublas = tck.hgemm(a, b, algo=algo).float(), (a @ b).float()
    err_ours = (ours - ref).norm() / ref.norm()
    err_cublas = (cublas - ref).norm() / ref.norm()
    assert err_ours < 2 * err_cublas + 1e-4, (err_ours.item(), err_cublas.item())


def test_alpha_beta_and_out():
    gen = torch.Generator(device="cuda").manual_seed(1)
    a, b = integer_matrix(96, 64, gen=gen), integer_matrix(64, 80, gen=gen)
    c = integer_matrix(96, 80, gen=gen)
    expected = (0.5 * (a.float() @ b.float()) - 2.0 * c.float()).half()
    result = tck.hgemm(a, b, c, alpha=0.5, beta=-2.0)
    assert result.data_ptr() == c.data_ptr()
    assert torch.equal(c, expected)


def test_beta_zero_ignores_nan_in_out():
    a = integer_matrix(64, 64)
    b = integer_matrix(64, 64)
    out = torch.full((64, 64), float("nan"), device="cuda", dtype=torch.half)
    tck.hgemm(a, b, out)
    assert torch.equal(out, exact_reference(a, b))


def test_strided_and_misaligned_views():
    gen = torch.Generator(device="cuda").manual_seed(2)
    big_a = integer_matrix(200, 300, gen=gen)
    big_b = integer_matrix(300, 300, gen=gen)
    a = big_a[3:131, 1:97]   # row stride 300, data pointer 2 bytes past alignment
    b = big_b[5:101, 7:207]
    out_buf = torch.zeros(128, 256, device="cuda", dtype=torch.half)
    out = out_buf[:, 3:203]  # odd offset: scalar stores
    tck.hgemm(a, b, out)
    assert torch.equal(out, exact_reference(a, b))
    assert torch.count_nonzero(out_buf[:, :3]) == 0 and torch.count_nonzero(out_buf[:, 203:]) == 0


def test_runs_on_the_current_stream():
    a, b = integer_matrix(1024, 1024), integer_matrix(1024, 1024)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = tck.hgemm(a, b)
        expected = exact_reference(a, b)
    stream.synchronize()
    assert torch.equal(out, expected)


def test_empty_problems():
    assert tck.hgemm(torch.empty(0, 8, device="cuda", dtype=torch.half),
                     torch.empty(8, 4, device="cuda", dtype=torch.half)).shape == (0, 4)
    zero_k = tck.hgemm(torch.empty(3, 0, device="cuda", dtype=torch.half),
                       torch.empty(0, 5, device="cuda", dtype=torch.half))
    assert torch.equal(zero_k, torch.zeros(3, 5, device="cuda", dtype=torch.half))


def test_auto_algo_names_a_kernel():
    assert tck.auto_algo(4096, 4096, 4096) in ALGOS
    assert tck.auto_algo(4096, 4096, 4096) != "auto"


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda a, b: (a.float(), b), "float16"),
        (lambda a, b: (a.cpu(), b), "CUDA tensor"),
        (lambda a, b: (a[None], b), "2-D"),
        (lambda a, b: (a, b[:-1]), "inner dimensions"),
        (lambda a, b: (a.t(), b), "row-major"),
    ],
)
def test_rejects_bad_operands(make, message):
    a = integer_matrix(64, 64)
    b = integer_matrix(64, 64)
    x, y = make(a, b)
    with pytest.raises(RuntimeError, match=message):
        tck.hgemm(x, y)


def test_rejects_bad_out_and_options():
    a, b = integer_matrix(64, 64), integer_matrix(64, 64)
    with pytest.raises(RuntimeError, match="must be 64x64"):
        tck.hgemm(a, b, torch.empty(64, 63, device="cuda", dtype=torch.half))
    with pytest.raises(RuntimeError, match="overlaps"):
        tck.hgemm(a, b, a)
    with pytest.raises(RuntimeError, match="unknown algo"):
        tck.hgemm(a, b, algo="fastest")
    with pytest.raises(RuntimeError, match="needs an out"):
        tck.hgemm(a, b, beta=1.0)
