"""Scientific checks for the single-job analysis, using synthetic data only."""

import numpy as np
import pytest

from scripts.analyze_benchmark import bootstrap, repeat_consistency
from scripts.analyze_fold import factorize, metric_rows, pair_atoms
from scripts.fold_replay import assignments, load_windows, residual


def test_signed_fft_matches_exhaustive_neighbors():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(19, 4, 28))
    atoms = rng.normal(size=(6, 4, 14))
    atoms /= np.linalg.norm(atoms, axis=(1, 2), keepdims=True)
    x[0, :, :14] = 2 * atoms[3]
    x[1, :, 14:] = 3 * atoms[1]
    x[-1] = 0
    patches = np.lib.stride_tricks.sliding_window_view(x[:-1], 14, axis=-1)
    gram = np.einsum("bclw,kcw->bkl", patches, atoms)
    score = gram / np.sqrt((patches**2).sum((1, 3)))[:, None, :]
    winners, lags = np.divmod(score.reshape(len(score), -1).argmax(1), 15)
    ids, chosen = assignments(x, atoms)
    np.testing.assert_array_equal(ids[:-1], winners)
    np.testing.assert_allclose(
        chosen[:-1], np.stack([p[:, t] for p, t in zip(patches, lags)])
    )
    assert (lags[0], lags[1], ids[-1]) == (0, 14, -1)


def test_pairing_preserves_polarity_and_reports_lag():
    a = np.zeros((2, 2, 15))
    a[0, 0, 7] = 1
    a[1, 1, 5] = -1
    b = np.zeros_like(a)
    b[1, 0, 3] = 1
    b[0, 1, 6] = -1
    pairs = pair_atoms(a, b)
    assert [(i, j, lag) for i, j, _, lag in pairs] == [(0, 1, 4), (1, 0, -1)]
    np.testing.assert_allclose([p[2] for p in pairs], 1)
    assert pair_atoms(a[:1], -a[:1])[0][2] < 1e-10


def test_rank_one_approximation_and_empty_update():
    a = np.zeros((2, 2, 4))
    a[0, 0, 1], a[0, 1, 3] = -4, 3
    a[1, 0, 0] = 2
    u, t, e = factorize(a)
    assert u[0, 0] > 0 and t[0, 1] < 0
    np.testing.assert_allclose(e[:, 0], [0.64, 1])
    target = u[:, :, None] * t[:, None, :]
    np.testing.assert_allclose(np.sum((a - target) ** 2, axis=(1, 2)), [9, 0])
    updated = target / np.linalg.norm(target, axis=(1, 2), keepdims=True)
    a[1] = 0
    np.testing.assert_allclose(residual(updated, a, True), 0, atol=1e-12)
    np.testing.assert_allclose(residual(updated, a, False), [0.4, 0])


def test_metric_rows_use_class_recall():
    y = np.array([0, 0, 0, 1, 2])
    p = np.eye(3)[[0, 0, 0, 2, 2]][:, None, :]
    rows, matrices = metric_rows(y, p, ["raw"], ["a", "b", "c"])
    assert rows[0]["balanced_accuracy"] == pytest.approx(2 / 3)
    assert rows[0]["accuracy"] == 0.8
    assert matrices["raw"][1, 2] == 1


def test_replay_only_accepts_adjacent_tiles(tmp_path):
    x = np.broadcast_to(np.arange(4, dtype="f")[:, None, None], (4, 24, 1000))
    np.savez(tmp_path / "case.npz", x=x, start_s=np.array([0, 5, 15, 20]))
    cfg = {"channels": 24, "atom_ms": 1000, "window_zscore": False}
    a = load_windows(tmp_path, "case", np.array([0, 15]), cfg)
    assert a.shape == (10, 24, 400)
    np.testing.assert_equal(a[2, 0], np.repeat([0, 1], 200))
    with pytest.raises(ValueError, match="missing"):
        load_windows(tmp_path, "case", np.array([5]), cfg)


def test_bootstrap_keeps_groups_repeats_and_methods_together():
    y = np.array([0, 0, 1, 1, 2, 2])
    # Each group has one recording per class. The second repeat swaps successes.
    a = np.array([True, False, True, False, True, False])
    b = np.array([True, False, False, True, True, False])
    correct = np.stack([np.column_stack([a, b, ~b]), np.column_stack([~a, b, ~b])])
    samples = bootstrap(correct, y, [0, 1] * 3, seed=4, draws=200)
    np.testing.assert_allclose(samples[:, 0], 0.5)
    np.testing.assert_allclose(samples[:, 1] + samples[:, 2], 1)
    np.testing.assert_allclose(np.unique(samples[:, 1]), [1 / 3, 0.5, 2 / 3])


def test_consistency_counts_unique_recordings():
    info = {"y": [0, 0, 1], "methods": ["m"], "classes": ["a", "b"]}
    scores = np.eye(2)[np.array([[0, 1, 0], [0, 0, 0]])][:, :, None, :]
    rows = repeat_consistency(info, scores)
    assert rows[0]["correct_in_2"] == rows[0]["correct_in_1"] == 1
    assert rows[1]["correct_in_0"] == 1


def test_paired_step_changes_keep_opposing_repeats_together():
    from scripts.analyze_benchmark import PAIRS, score_runs
    from scripts.compare_steps import paired_scores

    methods = sorted({m for pair in PAIRS for m in pair})
    y = np.repeat(np.arange(3), 4)
    info = {
        "methods": methods,
        "y": y.tolist(),
        "classes": ["a", "b", "c"],
        "groups": list(range(len(y))),
        "config": {"seed": 10},
    }
    a = np.broadcast_to(y[None, :, None], (2, len(y), len(methods))).copy()
    b = a.copy()
    i = methods.index("coincidence")
    a[0, :, i] = (y + 1) % 3
    b[1, :, i] = (y + 1) % 3
    a[:, :, methods.index("pooled")] = (y[None, :] + 1) % 3
    scores = [np.eye(3)[p] for p in (a, b)]
    models, contrasts = paired_scores(
        info, *scores, [score_runs(info, p) for p in scores]
    )
    rows = {r["method"]: r for r in models}
    timing = rows["coincidence"]
    assert timing["repeat_1_delta"] == 1 and timing["repeat_2_delta"] == -1
    assert timing["low"] == timing["high"] == timing["balanced_accuracy_delta"] == 0
    assert timing["lost"] == timing["gained"] == len(y)
    assert rows["pooled"]["balanced_accuracy_delta"] == 1
    assert contrasts[0]["delta"] == contrasts[0]["low"] == contrasts[0]["high"] == -1
