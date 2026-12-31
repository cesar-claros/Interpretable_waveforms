"""Aggregate complete out-of-fold repeats. Never treat folds as independent draws."""

import json

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def collect(root):
    base = json.loads((root / "job-000" / "complete.json").read_text())
    config = base["config"]
    n, repeats, folds = len(base["ids"]), config["repeats"], config["folds"]
    y = np.asarray(base["y"])
    methods = base["methods"]
    scores = np.full((repeats, n, len(methods), len(base["classes"])), np.nan)
    for job in range(repeats * folds):
        path = root / f"job-{job:03}"
        info = json.loads((path / "complete.json").read_text())
        if info["job"] != job or any(
            info[field] != base[field]
            for field in ("config", "ids", "classes", "y", "groups", "methods")
        ):
            raise ValueError("Mixed run configurations or reordered outputs")
        r = job // folds
        with np.load(path / "predictions.npz", allow_pickle=False) as file:
            test, proba = file["indices"], file["proba"]
        if (
            len(set(test)) != len(test)
            or np.any((test < 0) | (test >= n))
            or not np.isnan(scores[r, test]).all()
            or proba.shape != scores[r, test].shape
            or not np.isfinite(proba).all()
            or (proba < 0).any()
            or not np.allclose(proba.sum(-1), 1)
        ):
            raise ValueError("Invalid or overlapping out-of-fold predictions")
        scores[r, test] = proba
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete out-of-fold coverage")
    return base, y, scores


def report(root):
    info, y, scores = collect(root)
    methods = info["methods"]
    pred = scores.argmax(-1)
    summary = {
        "classes": info["classes"],
        "config": info["config"],
        "metrics": {},
        "differences": {},
    }
    for i, name in enumerate(methods):
        repeats = []
        for guess in pred[:, :, i]:
            matrix = confusion_matrix(y, guess, labels=np.arange(len(info["classes"])))
            recall = matrix.diagonal() / matrix.sum(1)
            repeats.append(
                {
                    "balanced_accuracy": float(recall.mean()),
                    "macro_f1": float(
                        f1_score(y, guess, average="macro", zero_division=0)
                    ),
                    "recall": recall.tolist(),
                    "confusion": matrix.tolist(),
                }
            )
        avg = {
            k: np.mean([r[k] for r in repeats], axis=0).tolist()
            for k in ("balanced_accuracy", "macro_f1", "recall")
        }
        summary["metrics"][name] = {"mean": avg, "repeats": repeats}
    # Conditional paired bootstrap. Keep every repeat of each sampled group together.
    groups = np.asarray(info["groups"])
    ng = len(set(groups))
    rng = np.random.default_rng(info["config"]["seed"])
    counts = rng.multinomial(ng, np.full(ng, 1 / ng), 5000)[:, groups]
    correct = (pred == y[None, :, None]).mean(0)
    valid = np.logical_and.reduce([counts[:, y == c].sum(1) > 0 for c in np.unique(y)])
    boot = []
    for c in np.unique(y):
        w = counts[valid][:, y == c]
        boot.append((w @ correct[y == c]) / w.sum(1, keepdims=True))
    ba = np.mean(boot, axis=0)
    summary["valid_bootstrap_draws"] = int(valid.sum())
    for left, right in [
        ("coincidence", "pooled"),
        ("coincidence", "shifted"),
        ("coincidence", "spectrum"),
        ("localized", "pooled"),
        ("rank1", "spatial"),
        ("pooled", "class_banks"),
    ]:
        diff = ba[:, methods.index(left)] - ba[:, methods.index(right)]
        means = summary["metrics"]
        summary["differences"][f"{left} - {right}"] = {
            "balanced_accuracy": means[left]["mean"]["balanced_accuracy"]
            - means[right]["mean"]["balanced_accuracy"],
            "conditional_95_interval": np.quantile(diff, [0.025, 0.975]).tolist(),
        }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
