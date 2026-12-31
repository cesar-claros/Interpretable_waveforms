"""Inspect a single completed bag-of-waves job without fitting a classifier."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

if __package__:
    from .fold_replay import replay
else:
    from fold_replay import replay


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metric_rows(y, probabilities, methods, classes):
    results, matrices = [], {}
    for name, pred in zip(methods, probabilities.argmax(2).T):
        cm = np.zeros((len(classes), len(classes)), dtype=int)
        np.add.at(cm, (y, pred), 1)
        support = cm.sum(1)
        require(np.all(support > 0), "Every class must be represented in the test fold")
        recall = cm.diagonal() / support
        f1 = 2 * cm.diagonal() / (support + cm.sum(0))
        results.append(
            dict(
                method=name,
                correct=int(cm.trace()),
                n=len(y),
                accuracy=cm.trace() / len(y),
                balanced_accuracy=recall.mean(),
                macro_f1=f1.mean(),
                **{f"recall_{c}": r for c, r in zip(classes, recall)},
            )
        )
        matrices[name] = cm
    return sorted(results, key=lambda row: -row["balanced_accuracy"]), matrices


def factorize(a):
    """Orient the leading spatial vector by its largest loading. Keep the product signed."""
    u, s, v = np.linalg.svd(a, full_matrices=False)
    space = u[..., 0]
    sign = np.where(
        np.take_along_axis(space, np.abs(space).argmax(1)[:, None], axis=1) < 0,
        -1.0,
        1.0,
    )
    return (
        space * sign,
        (s[:, :1] * v[:, 0]) * sign,
        s**2 / (s**2).sum(1, keepdims=True),
    )


def pair_atoms(a, b):
    """Globally match by maximum signed zero-padded cross-correlation.

    Positive lag means moving b later. The denominator uses both complete
    arrays, so very short overlaps cannot gain from local renormalization.
    """
    width = a.shape[-1]
    n = next_fast_len(2 * width - 1)
    x = a / np.linalg.norm(a, axis=(1, 2), keepdims=True)
    y = b / np.linalg.norm(b, axis=(1, 2), keepdims=True)
    cross = np.einsum("acf,bcf->abf", rfft(x, n=n), rfft(y, n=n).conj())
    corr = irfft(cross, n=n)
    lags = np.arange(1 - width, width)
    valid = corr[..., lags]
    best = valid.max(2)
    ii, jj = linear_sum_assignment(best, maximize=True)
    return [
        (int(i), int(j), float(best[i, j]), int(lags[valid[i, j].argmax()]))
        for i, j in zip(ii, jj)
    ]


def load_job(root):
    info = json.loads((root / "complete.json").read_text())
    ids, classes, methods, cfg = (
        info[k] for k in ("ids", "classes", "methods", "config")
    )
    require(
        len(set(ids)) == len(ids) == len(info["groups"]) == len(info["y"]),
        "Invalid recording index",
    )
    require(
        all(m.isidentifier() for m in methods) and len(set(methods)) == len(methods),
        "Invalid model names",
    )
    k, steps = cfg["k"], cfg["steps"]
    channels = cfg["channels_used"]
    require(
        len(channels) == cfg["channels"] and len(set(channels)) == len(channels),
        "Montage mismatch",
    )
    with np.load(root / "predictions.npz", allow_pickle=False) as z:
        idx, p = z["indices"], z["proba"]
    require(
        idx.ndim == 1
        and idx.dtype.kind in "iu"
        and len(idx) == len(set(idx))
        and np.all((idx >= 0) & (idx < len(ids))),
        "Invalid test indices",
    )
    require(
        p.shape == (len(idx), len(methods), len(classes))
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(2), 1),
        "Invalid prediction probabilities",
    )
    test = np.asarray(ids)[idx]
    y = np.array(info["y"])[idx]
    metrics, matrices = metric_rows(y, p, methods, classes)
    by_id = dict(zip(ids, info["groups"]))
    fits = []
    expected = [
        "shared",
        *[f"class{i}" for i in range(len(classes))],
        "spatial",
        "rank1",
    ]
    reconstructed = np.zeros_like(p, dtype=float)
    for fi in range(2):
        src = root / f"fit-{fi}"
        with np.load(src / "index.npz", allow_pickle=False) as z:
            require(
                z["classes"].tolist() == classes and np.array_equal(z["test"], test),
                "Class or test order mismatch",
            )
            fit = {key: z[key].tolist() for key in ("dictionary", "readout", "test")}
        parts = list(fit.values())
        union = [key for part in parts for key in part]
        require(sorted(union) == sorted(ids), "Split overlap or missing keys")
        groups = [{by_id[key] for key in part} for part in parts]
        require(sum(map(len, groups)) == len(set(info["groups"])), "Group overlap")
        if fi:
            require(
                set(fit["dictionary"]) == set(fits[0]["readout"])
                and set(fit["readout"]) == set(fits[0]["dictionary"]),
                "Unswapped roles",
            )
        n = len(fit["readout"]) + len(test)
        fit.update(
            banks={},
            delta={},
            usage={},
            factors={},
            residual={},
            support={},
            count_difference={},
        )
        for mi, name in enumerate(methods):
            with np.load(src / f"{name}.npz", allow_pickle=False) as z:
                require(
                    z["classes"].tolist() == classes and len(z["transformed"]) == n,
                    "Misaligned model rows",
                )
                logits = z["transformed"][-len(test) :] @ z["coef"].T + z["intercept"]
                reconstructed[:, mi] += 0.5 * softmax(logits, axis=1)
                if name in ("spatial", "rank1", "pooled", "class_banks"):
                    counts = z["raw"]
                    require(
                        counts.shape == (n, k)
                        and np.isfinite(counts).all()
                        and (counts >= 0).all(),
                        "Invalid counts",
                    )
                    if name == "class_banks":
                        for ci, block in enumerate(
                            np.split(counts, len(classes), axis=1)
                        ):
                            fit["usage"][f"class{ci}"] = block
                    else:
                        fit["usage"]["shared" if name == "pooled" else name] = counts
        with np.load(src / "atoms.npz", allow_pickle=False) as z:
            for key in expected:
                a, d = z[key].astype(float), z[key + "_delta"].astype(float)
                multichannel = key in ("spatial", "rank1")
                width = cfg["atom_ms"] * 200 // 1000
                shape = (
                    fit["usage"][key].shape[1],
                    len(channels) if multichannel else 1,
                    width,
                )
                require(
                    a.shape == shape
                    and np.allclose(np.linalg.norm(a, axis=(1, 2)), 1, atol=1e-5),
                    f"Invalid atom shapes or norms in {key}",
                )
                require(
                    d.shape == (steps,) and np.isfinite(d).all() and np.all(d >= 0),
                    "Invalid update history",
                )
                if multichannel:
                    fit["factors"][key] = factorize(a)
                    if key == "rank1":
                        require(
                            np.min(fit["factors"][key][2][:, 0]) > 1 - 1e-6,
                            "Rank-one constraint failed",
                        )
                fit["banks"][key], fit["delta"][key] = a, d
        fit["pairs"] = pair_atoms(fit["banks"]["spatial"], fit["banks"]["rank1"])
        fits.append(fit)
    require(
        np.allclose(reconstructed, p, atol=1e-6, rtol=1e-5),
        "Readout reconstruction differs from predictions",
    )
    return info, fits, metrics, matrices


def tables(info, fits):
    conv, rows, matches = [], [], []
    channels = info["config"]["channels_used"]
    mid = [i for i, c in enumerate(channels) if c.upper() in ("FZ-CZ", "CZ-PZ")]
    for fi, fit in enumerate(fits):
        nr = len(fit["readout"])
        for key, atoms in fit["banks"].items():
            d = fit["delta"][key]
            raw = fit["usage"][key]
            res = fit["residual"].get(key)
            support = fit["support"].get(key)
            conv.append(
                dict(
                    fit=fi,
                    bank=key,
                    first=d[0],
                    last=d[-1],
                    reduction_pct=100 * (1 - d[-1] / d[0]) if d[0] else None,
                    min_step=int(d.argmin() + 1),
                    minimum=d.min(),
                    last_three_mean=d[-3:].mean(),
                    next_estimate=None if res is None else res.mean(),
                    check_readout_L1=fit["count_difference"].get(key),
                    **{f"pass_{i + 1}": v for i, v in enumerate(d)},
                )
            )
            for i, a in enumerate(atoms):
                energy = (a**2).sum(1)
                spatial = key in fit["factors"]
                s = fit["factors"][key][2][i] if spatial else None
                rows.append(
                    {
                        "fit": fi,
                        "bank": key,
                        "atom": i + 1,
                        "array_index": i,
                        "leading_energy": s[0] if spatial else None,
                        "top_channel": channels[energy.argmax()] if spatial else None,
                        "midline_energy": energy[mid].sum() / energy.sum()
                        if spatial and mid
                        else None,
                        "readout_count": int(raw[:nr, i].sum()),
                        "test_count": int(raw[nr:, i].sum()),
                        "test_recordings": int(np.count_nonzero(raw[nr:, i])),
                        "dictionary_count": None
                        if support is None
                        else int(support[i]),
                        "next_squared_change": None if res is None else res[i],
                        "next_share": None
                        if res is None or not res.sum()
                        else res[i] / res.sum(),
                    }
                )
        for i, j, score, lag in fit["pairs"]:
            matches.append(
                {
                    "fit": fi,
                    "spatial": i + 1,
                    "rank1": j + 1,
                    "cosine": score,
                    "rank1_delay_ms": 5 * lag,
                }
            )
    return conv, rows, matches


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(job: Path, out: Path, data: Path | None = None):
    if (
        out.exists()
        or out.resolve().is_relative_to(job.resolve())
        or out.resolve().is_relative_to(Path(__file__).resolve().parents[1])
    ):
        raise ValueError(
            "Use a fresh private output directory outside the job and source checkout"
        )
    info, fits, metrics, matrices = load_job(job)
    if data is not None:
        replay(job, data, info, fits)
    convergence, atoms, pairs = tables(info, fits)
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    classes = info["classes"]
    confusion = [
        {
            "method": name,
            "true_class": c,
            **{f"pred_{k}": v for k, v in zip(classes, counts)},
        }
        for name, cm in matrices.items()
        for c, counts in zip(classes, cm)
    ]
    for stem, rows in (
        ("metrics", metrics),
        ("confusion", confusion),
        ("convergence", convergence),
        ("atoms", atoms),
        ("pairs", pairs),
    ):
        write_csv(out / f"{stem}.csv", rows)
    if __package__:
        from .fold_figures import render
    else:
        from fold_figures import render
    render(out, info, fits, metrics, matrices, convergence)
    with (out / "provenance.json").open("w") as f:
        json.dump(
            {
                "job": info["job"],
                "config": info["config"],
                "classes": classes,
                "input_sha256": hashlib.sha256(
                    (job / "complete.json").read_bytes()
                ).hexdigest(),
                "replay": data is not None,
                "device": info["device"],
                "total_s": info["total_s"],
                "peak_gpu_bytes": info["peak_gpu_bytes"],
            },
            f,
            indent=2,
        )
    print(
        f"Job {info['job']} | {len(metrics)} models | {len(atoms)} atoms | {out / 'index.html'}"
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="Run directory containing job-NNN"
    )
    parser.add_argument("--job", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, help="Optional full export for the endpoint check"
    )
    args = parser.parse_args()
    analyze(args.run / f"job-{args.job:03}", args.out, args.data)
