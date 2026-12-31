"""Validate inputs, form intact blocks and split before fitting anything."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


@dataclass
class Cohort:
    root: Path
    ids: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    channels: list[str]
    covariates: np.ndarray
    names: list[str]
    fingerprint: str


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def cohort(root, group_path=None, recording_only=False):
    if (group_path is None and not recording_only) or (
        group_path is not None and recording_only
    ):
        raise ValueError(
            "Choose verified groups or explicitly request recording-only splits"
        )
    digest = hashlib.sha256()
    for path in [root / "schema.json", root / "manifest.csv", group_path]:
        if path:
            digest.update(path.read_bytes())
    schema = json.loads((root / "schema.json").read_text())
    channels = schema["channels"]
    if schema["rate_hz"] != 200 or len(channels) != 24 or len(set(channels)) != 24:
        raise ValueError("Expected a 24-channel bipolar montage at 200 Hz")
    manifest = sorted(rows(root / "manifest.csv"), key=lambda r: r["id"])
    ids = np.asarray([r["id"] for r in manifest])
    labels = np.asarray([r["label"].strip() for r in manifest])
    if len(set(labels)) != 3 or "" in labels:
        raise ValueError("Expected three nonempty recording classes")
    if len(set(ids)) != len(ids) or not all(
        re.fullmatch(r"[a-zA-Z0-9_-]+", i) for i in ids
    ):
        raise ValueError("Invalid or duplicate recording key")
    groups = ids.copy()
    if group_path is not None:
        links = rows(group_path)
        by_id = {r["id"]: r["group"].strip() for r in links}
        if len(links) != len(ids) or set(by_id) != set(ids) or not all(by_id.values()):
            raise ValueError("Require exactly one verified group per recording")
        groups = np.asarray([by_id[i] for i in ids])
    names = [c for c in manifest[0] if c.startswith("cov_")]
    cov = np.asarray([[float(r[c]) for c in names] for r in manifest])
    if not np.isfinite(cov).all():
        raise ValueError("Invalid nuisance covariate")
    return Cohort(root, ids, labels, groups, channels, cov, names, digest.hexdigest())


def split(indices, data, folds, seed):
    y, g = data.labels[indices], data.groups[indices]
    classes = set(data.labels)
    if any(len(set(g[y == c])) < folds for c in classes):
        raise ValueError("Too few independent groups per class for this split")
    grouped = len(set(g)) != len(g)
    # Grouped stratification is approximate. Retry only for missing classes.
    for attempt in range(64 if grouped else 1):
        cls = StratifiedGroupKFold if grouped else StratifiedKFold
        algo = cls(n_splits=folds, shuffle=True, random_state=seed + attempt)
        parts = list(algo.split(indices, y, g if grouped else None))
        if all(set(y[b]) == classes and set(g[a]).isdisjoint(g[b]) for a, b in parts):
            return [(indices[a], indices[b]) for a, b in parts]
    raise ValueError(
        "Cannot stratify with these group constraints. Revisit the design."
    )


def schedule(data, folds, repeat, seed):
    outer = split(np.arange(len(data.ids)), data, folds, seed + repeat * 10000)
    for fold, (train, test) in enumerate(outer):
        a, b = split(train, data, 2, seed + repeat * 10000 + 100 * (fold + 1))[0]
        yield a, b, test


def blocks(start_s, eligible):
    """Pair adjacent 5-second tiles greedily in each run, never across a gap."""
    if (
        start_s.ndim != 1
        or start_s.dtype.kind not in "iu"
        or eligible.shape != start_s.shape
        or np.any(start_s < 0)
        or np.any(start_s % 5)
        or np.any(np.diff(start_s.astype(np.int64)) < 5)
    ):
        raise ValueError("Expected unique sorted times on the 5 s grid")
    valid = np.flatnonzero(eligible)
    runs = np.split(valid, np.flatnonzero(np.diff(start_s[valid]) != 5) + 1)
    return np.concatenate([run[: len(run) // 2 * 2].reshape(-1, 2) for run in runs])


def selection(data, idx, minutes, mask, seed):
    key = data.ids[idx]
    with np.load(data.root / f"{key}.npz", allow_pickle=False) as f:
        start = f["start_s"]
        eligible = np.ones(start.shape, dtype=bool)
        if mask != "reviewed":
            flag = f[mask]
            if flag.shape != start.shape or flag.dtype != bool:
                raise ValueError("Bad sensitivity flag")
            eligible &= ~flag
    available = blocks(start, eligible)
    n = minutes * 6
    if len(available) < n:
        raise ValueError(f"Only {len(available)} complete blocks for {key}, need {n}")
    # One random disjoint block per equal-sized stratum of eligible block indices.
    entropy = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    rng = np.random.default_rng([seed, entropy])
    edges = np.arange(n + 1) * len(available) // n
    chosen = available[rng.integers(edges[:-1], edges[1:])]
    return chosen, start[chosen[:, 0]], len(start), len(available)


def windows(data, idx, selected, channels, width):
    key = data.ids[idx]
    pairs, _, count, _ = selected
    with np.load(data.root / f"{key}.npz", allow_pickle=False) as f:
        x = f["x"]
    if x.shape != (count, 24, 1000) or x.dtype != np.float32:
        raise ValueError(f"Bad EEG shape or dtype for {key}")
    joined = (
        x[pairs, :channels].transpose(0, 2, 1, 3).reshape(len(pairs), channels, 2000)
    )
    if not np.isfinite(joined).all():
        raise ValueError("Nonfinite EEG input")
    return np.ascontiguousarray(
        joined.reshape(len(pairs), channels, -1, width).transpose(0, 2, 1, 3)
    ).reshape(-1, channels, width)
