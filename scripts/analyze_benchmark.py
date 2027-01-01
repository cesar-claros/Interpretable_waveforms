"""Audit repeated out-of-fold predictions and a longer rerun of job zero.

Uses saved outputs only unless --data supplies the original 200 Hz export
to reassign held-out windows at both endpoints. No model is fitted.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

if __package__:
    from .analyze_fold import load_job, metric_rows, require, write_csv
    from .fold_replay import assignments, load_windows
else:
    from analyze_fold import load_job, metric_rows, require, write_csv
    from fold_replay import assignments, load_windows


PAIRS = (
    ("coincidence", "pooled"),
    ("coincidence", "shifted"),
    ("coincidence", "spectrum"),
    ("localized", "pooled"),
    ("rank1", "spatial"),
    ("pooled", "class_banks"),
)


def check_job(path, base, number, extended=False):
    info, fits, metrics, _ = load_job(path)
    cfg = info["config"]
    expected = base["config"].copy()
    if extended:
        require(cfg["steps"] > expected["steps"], "Expected longer dictionary training")
        expected["steps"] = cfg["steps"]
    require(
        cfg == expected and info["job"] == number, f"Inconsistent settings in {path}"
    )
    for key in ("ids", "classes", "groups", "y", "methods"):
        require(info[key] == base[key], f"{key} differs in {path}")
    with np.load(path / "times.npz", allow_pickle=False) as z:
        starts = z["block_start_s"]
        require(
            z["ids"].tolist() == info["ids"]
            and hashlib.sha256(starts.tobytes()).hexdigest() == cfg["starts"],
            "Timing mismatch",
        )
    with np.load(path / "predictions.npz", allow_pickle=False) as z:
        return info, fits, metrics, z["indices"], z["proba"]


def collect_runs(run, info):
    cfg = info["config"]
    n, c, m = len(info["ids"]), len(info["classes"]), len(info["methods"])
    scores = np.full((cfg["repeats"], n, m, c), np.nan)
    history, spatial, folds = [], [], []
    for job in range(cfg["repeats"] * cfg["folds"]):
        meta, fits, metrics, test, p = check_job(run / f"job-{job:03}", info, job)
        repeat, fold = divmod(job, cfg["folds"])
        require(
            np.isnan(scores[repeat, test]).all(),
            "Repeated test recording within a repeat",
        )
        scores[repeat, test] = p
        folds.extend(
            dict(
                job=job, repeat=repeat + 1, fold=fold + 1, seconds=meta["total_s"], **r
            )
            for r in metrics
        )
        for fi, fit in enumerate(fits):
            for key, d in fit["delta"].items():
                history.append(
                    dict(
                        job=job,
                        fit=fi,
                        bank=key,
                        first=d[0],
                        last=d[-1],
                        last5_mean=d[-5:].mean(),
                        best_pass=d.argmin() + 1,
                        **{f"pass_{i + 1}": v for i, v in enumerate(d)},
                    )
                )
            for key, (_, _, energy) in fit["factors"].items():
                count = fit["usage"][key]
                for i, e in enumerate(energy):
                    spatial.append(
                        {
                            "job": job,
                            "fit": fi,
                            "bank": key,
                            "atom": i + 1,
                            "leading_energy": e[0],
                            "readout_count": count[: len(fit["readout"]), i].sum(),
                            "test_count": count[-len(test) :, i].sum(),
                        }
                    )
    require(np.isfinite(scores).all(), "Incomplete out-of-fold coverage")
    return scores, folds, history, spatial


def bootstrap(correct, y, groups, seed, draws=5000):
    """Resample units once for all arms and repeats, keeping predictions paired."""
    ng = int(max(groups)) + 1
    require(set(groups) == set(range(ng)), "Expected sequential split-unit indices")
    weights = np.random.default_rng(seed).multinomial(ng, np.full(ng, 1 / ng), draws)[
        :, groups
    ]
    valid = np.logical_and.reduce([weights[:, y == j].sum(1) > 0 for j in np.unique(y)])
    by_unit = correct.mean(0)
    samples = []
    for j in np.unique(y):
        w = weights[valid][:, y == j]
        samples.append(w @ by_unit[y == j] / w.sum(1, keepdims=True))
    return np.mean(samples, axis=0)


def score_runs(info, scores):
    y = np.array(info["y"])
    methods, classes = info["methods"], info["classes"]
    pred = scores.argmax(-1)
    boot = bootstrap(
        pred == y[None, :, None], y, info["groups"], info["config"]["seed"]
    )
    repeats, confusion = [], []
    for i, p in enumerate(scores):
        rows, cm = metric_rows(y, p, methods, classes)
        repeats.extend(dict(repeat=i + 1, **r) for r in rows)
        for method, table in cm.items():
            for label, counts in zip(classes, table):
                confusion.append(
                    dict(
                        repeat=i + 1,
                        method=method,
                        actual=label,
                        **{f"pred_{c}": v for c, v in zip(classes, counts)},
                    )
                )
    results = {}
    for i, key in enumerate(methods):
        rows = [r for r in repeats if r["method"] == key]
        first = list(rows[0])
        means = {
            k: np.mean([r[k] for r in rows])
            for k in first
            if k in ("balanced_accuracy", "accuracy", "macro_f1")
            or k.startswith("recall_")
        }
        lo, hi = np.quantile(boot[:, i], [0.025, 0.975])
        identical = np.all(pred[:, :, i] == pred[:1, :, i], axis=0)
        results[key] = dict(
            method=key,
            **means,
            low=lo,
            high=hi,
            stable_predictions=int(identical.sum()),
            **{f"repeat_{j + 1}": r["balanced_accuracy"] for j, r in enumerate(rows)},
        )
    contrasts = []
    for a, b in PAIRS:
        diff = boot[:, methods.index(a)] - boot[:, methods.index(b)]
        lo, hi = np.quantile(diff, [0.025, 0.975])
        contrasts.append(
            dict(
                contrast=f"{a} - {b}",
                delta=results[a]["balanced_accuracy"] - results[b]["balanced_accuracy"],
                low=lo,
                high=hi,
                **{
                    k: results[a][k] - results[b][k]
                    for k in results[a]
                    if k.startswith("repeat_")
                },
            )
        )
    return (
        sorted(results.values(), key=lambda d: -d["balanced_accuracy"]),
        repeats,
        contrasts,
        confusion,
    )


def repeat_consistency(info, scores):
    """Count how often each actual recording was correctly classified."""
    y = np.array(info["y"])
    correct = (scores.argmax(-1) == y[None, :, None]).sum(0)
    return [
        dict(
            method=key,
            actual=label,
            n=int((y == j).sum()),
            **{
                f"correct_in_{k}": count
                for k, count in enumerate(
                    np.bincount(correct[y == j, i], minlength=len(scores) + 1)
                )
            },
        )
        for i, key in enumerate(info["methods"])
        for j, label in enumerate(info["classes"])
    ]


def heldout_windows(job, info, data, test):
    """Recreate the original signal fingerprint and retain only the test windows."""
    cfg = info["config"]
    sig = hashlib.sha256()
    subset = {}
    with np.load(job / "times.npz", allow_pickle=False) as z:
        starts = z["block_start_s"]
    for key, t in zip(info["ids"], starts):
        x = load_windows(data, key, t, cfg)
        sig.update(memoryview(x))
        if key in test:
            subset[key] = x
    require(sig.hexdigest() == cfg["signals"], "Original signal fingerprint mismatch")
    return [subset[key] for key in test]


def labels_at(job, fi, fit, key, windows, matcher=None):
    n = len(fit["test"])
    if key == "shared":
        with np.load(job / f"fit-{fi}" / "index.npz", allow_pickle=False) as z:
            result = z["tokens"][-n:]
    elif matcher is not None:
        result = matcher(windows, fit["banks"][key])
    else:
        result = np.stack(
            [assignments(x.astype(float), fit["banks"][key])[0] for x in windows]
        )
    counts = fit["usage"][key][-n:]
    actual = np.stack(
        [np.bincount(row[row >= 0], minlength=counts.shape[1]) for row in result]
    )
    return result, int(np.abs(counts - actual).sum())


def compare(run, extended, base, data, *, job=0, strict_prefix=True, matcher=None):
    """Match one fold, omitting index-based measures if early updates diverge."""
    paths = [root / f"job-{job:03}" for root in (run, extended)]
    _, f0, m0, idx, p0 = check_job(paths[0], base, job)
    meta, f1, m1, ix, p1 = check_job(paths[1], base, job, extended=True)
    require(np.array_equal(ix, idx), "Test order changed")
    changes = []
    for i, key in enumerate(base["methods"]):
        a, b = [next(r for r in metrics if r["method"] == key) for metrics in (m0, m1)]
        changes.append(
            {
                "method": key,
                "correct_short": a["correct"],
                "correct_long": b["correct"],
                "ba_short": a["balanced_accuracy"],
                "ba_long": b["balanced_accuracy"],
                "f1_short": a["macro_f1"],
                "f1_long": b["macro_f1"],
                **{
                    f"recall_{c}_{which}": row[f"recall_{c}"]
                    for c in base["classes"]
                    for which, row in (("short", a), ("long", b))
                },
                "changed_predictions": np.count_nonzero(
                    p0[:, i].argmax(1) != p1[:, i].argmax(1)
                ),
            }
        )
    test = f0[0]["test"]
    if isinstance(data, dict):  # Already fingerprinted once for all folds.
        x = [data[key] for key in test]
    else:
        x = heldout_windows(paths[0], base, data, test) if data else None
    drift = []
    for fi, (a, b) in enumerate(zip(f0, f1)):
        require(
            all(a[k] == b[k] for k in ("dictionary", "readout", "test")),
            "Training roles differ",
        )
        for key, d in a["delta"].items():
            e = b["delta"][key]
            matches = np.allclose(d, e[: len(d)], rtol=1e-5, atol=1e-7)
            require(
                matches or not strict_prefix,
                "Early trajectory differs. Check seeds, splits and numerical environment.",
            )
            cos = (a["banks"][key] * b["banks"][key]).sum((1, 2))
            usage = [fit["usage"][key][-len(test) :] for fit in (a, b)]
            freq = [u / np.maximum(u.sum(1, keepdims=True), 1) for u in usage]
            switched, total, error = None, None, None
            if matches and (
                key == "shared" or (key in ("spatial", "rank1") and x is not None)
            ):
                (u, ea), (v, eb) = [
                    labels_at(path, fi, fit, key, x, matcher)
                    for path, fit in zip(paths, [a, b])
                ]
                error = ea + eb
                require(
                    error == 0 or (not strict_prefix and key != "shared"),
                    f"Replayed counts differ for fit {fi} {key}. Check tokens or near-ties.",
                )
                if error == 0:
                    switched, total = np.count_nonzero(u != v), u.size
            drift.append(
                dict(
                    fit=fi,
                    bank=key,
                    prefix_matches=matches,
                    prefix_max_abs=np.abs(d - e[: len(d)]).max(),
                    mean_short=d[-5:].mean(),
                    mean_long=e[-5:].mean(),
                    reduction=1 - e[-5:].mean() / d[-5:].mean()
                    if d[-5:].mean()
                    else None,
                    final_short=d[-1],
                    final_long=e[-1],
                    min_long_pass=e.argmin() + 1,
                    median_direct_cosine=np.median(cos) if matches else None,
                    min_direct_cosine=cos.min() if matches else None,
                    mean_histogram_tv=0.5 * np.abs(freq[0] - freq[1]).sum(1).mean()
                    if matches
                    else None,
                    changed=switched,
                    assignments=total,
                    assignment_rate=switched / total if total else None,
                    count_check_L1=error,
                    **{f"pass_{i + 1}": v for i, v in enumerate(e)},
                )
            )
    return meta, changes, drift


def verify_summary(run, base, results, diffs):
    if (run / "summary.json").exists():
        saved = json.loads((run / "summary.json").read_text())
        for row in results:
            avg = saved["metrics"][row["method"]]["mean"]
            for k in ("balanced_accuracy", "macro_f1"):
                require(np.isclose(row[k], avg[k]), "Aggregate metric changed")
            require(
                np.allclose(
                    [row[f"recall_{k}"] for k in base["classes"]], avg["recall"]
                ),
                "Recall changed",
            )
        for row in diffs:
            recorded = saved["differences"][row["contrast"]]
            require(
                np.allclose(
                    [row["low"], row["high"]], recorded["conditional_95_interval"]
                ),
                "Paired interval changed",
            )


def analyze(run, extended, out, data=None):
    require(
        not out.exists()
        and not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "Use a new private output directory outside the checkout",
    )
    base = json.loads((run / "job-000" / "complete.json").read_text())
    scores, folds, history, atoms = collect_runs(run, base)
    results, repeats, diffs, cm = score_runs(base, scores)
    long, changes, drift = compare(run, extended, base, data)
    verify_summary(run, base, results, diffs)
    out.mkdir(mode=0o700, parents=True)
    for name, rows in (
        ("models", results),
        ("repeats", repeats),
        ("contrasts", diffs),
        ("confusion", cm),
        ("consistency", repeat_consistency(base, scores)),
        ("folds", folds),
        ("update_history", history),
        ("spatial_atoms", atoms),
        ("job0_predictions", changes),
        ("job0_convergence", drift),
    ):
        write_csv(out / f"{name}.csv", rows)
    if __package__:
        from .benchmark_plots import render
    else:
        from benchmark_plots import render
    render(out, base, long, results, diffs, history, drift)
    print("Verified repeats, recordings, models and classes", scores.shape)
    print(
        "Comparison includes job 0 only. Largest early update discrepancy",
        max(r["prefix_max_abs"] for r in drift),
    )
    print("Tables and figures", out)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "extended", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--data",
        type=Path,
        help="Full private export for multichannel assignment comparisons",
    )
    args = parser.parse_args()
    analyze(**vars(args))
