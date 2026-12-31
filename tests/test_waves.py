import numpy as np
import pytest
import torch

from iwaves.model import head
from iwaves.waves import aligned, disjoint_pairs, learn, match, project, temporal_counts


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("channels", [1, 5])
def test_signed_cosine_exhaustive(device, channels):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(12)
    x = torch.randn(12, channels, 19)
    atoms = project(torch.randn(4, channels, 9))
    x[0, :, 0:9] = atoms[2] * 7
    x[1, :, -9:] = atoms[1] * 4
    x[-1].zero_()
    patches = x.unfold(2, 9, 1).permute(0, 2, 1, 3).flatten(2)
    oracle = torch.einsum(
        "blp,kp->bkl", torch.nn.functional.normalize(patches, dim=-1), atoms.flatten(1)
    )
    scores, indices = oracle[:-1].flatten(1).max(1)
    k, shift, sim = (v.cpu() for v in match(x.to(device), atoms.to(device)))
    assert (k[0], shift[0]) == (2, 0) and (k[1], shift[1]) == (1, 10)
    assert k[-1] == -1 and torch.isneginf(sim[-1])
    torch.testing.assert_close(sim[:-1], scores, atol=2e-5, rtol=2e-5)
    assert torch.equal(k[:-1] * 11 + shift[:-1], indices)
    torch.testing.assert_close(aligned(x, shift, 9)[1], x[1, :, -9:])


def test_rank_one_and_batching():
    rng = torch.Generator().manual_seed(17)
    x = torch.randn(26, 4, 20, generator=rng)
    weights = torch.linspace(0.5, 1.5, 26)
    a, delta = learn(x, 10, 4, 3, 5, 12, weights, True)
    b, _ = learn(x, 10, 4, 3, 26, 12, weights, True)
    assert np.isfinite(delta).all()
    torch.testing.assert_close(a, b)
    assert torch.all(torch.linalg.matrix_rank(a) == 1)
    torch.testing.assert_close(a.flatten(1).norm(dim=1), torch.ones(4))


def test_coincidence_excludes_shared_sources_and_large_delays():
    pairs = disjoint_pairs(["A-B", "B-C", "D-E"])
    ids = np.array([[0, 0, 0], [1, 1, 1], [-1, 0, -1]])
    shifts = np.array([[0, 0, 10], [0, 20, 25], [0, 0, 0]])
    local, sync = temporal_counts(ids, shifts, 2, pairs, 10)
    np.testing.assert_array_equal(sync, [2, 1])
    np.testing.assert_array_equal(local.sum(0), [4, 3])


@pytest.mark.parametrize("scale", ["counts", "standard"])
def test_training_statistics_ignore_held_out_rows(scale):
    x = np.random.default_rng(2).integers(0, 4, (10, 6))
    y = np.arange(9) % 3
    x[:9, 0] = 0
    _, state = head(x, y, scale)
    x[9] = 1000
    _, other = head(x, y, scale)
    for k in (
        ("coef", "intercept", "idf0")
        if scale == "counts"
        else ("coef", "intercept", "scale", "center")
    ):
        np.testing.assert_array_equal(state[k], other[k])


def test_shifted_control_preserves_counts_and_breaks_coincidence():
    from types import SimpleNamespace

    from iwaves.model import encode

    torch.manual_seed(123)
    atoms = project(torch.randn(3, 1, 100))
    banks = {
        "shared": atoms,
        "class0": atoms[:1],
        "class1": atoms[1:2],
        "class2": atoms[2:],
    }
    # Identical patterns at different offsets across time, shared by two derivations.
    x = torch.zeros(30, 2, 200)
    for i in range(len(x)):
        shift = i * 3
        x[i, :, shift : shift + 100] = atoms[i % 3, 0]
    pairs = disjoint_pairs(["A-B", "C-D"])
    result, ids, lags = encode(x, banks, pairs, SimpleNamespace(batch=8, k=3), seed=8)
    assert (ids[:, 0] == ids[:, 1]).all() and (lags[:, 0] == lags[:, 1]).all()
    np.testing.assert_array_equal(result["pooled"], result["shifted"][:3])
    assert result["coincidence"][3:].sum() == 30
    assert result["shifted"][3:].sum() < 30
