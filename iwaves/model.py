"""Fit independent dictionary and classifier stages within one outer split."""

from time import perf_counter

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize

from .waves import disjoint_pairs, hist, learn, spectrum, temporal_counts, tokenize


def head(features, y, scale="counts", blocks=1):
    """First len(y) rows are classifier-training recordings, the rest are test."""
    n = len(y)
    state = {}
    if scale == "counts":
        parts = []
        for j, x in enumerate(np.split(features, blocks, axis=1)):
            tf = TfidfTransformer().fit(x[:n])
            parts.append(tf.transform(x).toarray())
            state[f"idf{j}"] = tf.idf_
        z = normalize(np.hstack(parts))
    else:
        scaler = StandardScaler().fit(features[:n])
        state.update(center=scaler.mean_, scale=scaler.scale_)
        z = scaler.transform(features)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(
        z[:n], y
    )
    state.update(
        classes=clf.classes_,
        coef=clf.coef_,
        intercept=clf.intercept_,
        raw=features,
        transformed=z,
    )
    return clf.predict_proba(z[n:]), state


def learn_banks(data, x, train, cfg, seed):
    """x has shape [dictionary recordings, windows, channels, samples]."""
    device = x.device
    y = data.labels[train]
    classes, inv, size = np.unique(y, return_inverse=True, return_counts=True)
    weight = (
        np.ones(len(y))
        if cfg.uniform_dictionary
        else len(y) / (len(classes) * size[inv])
    )
    weight = torch.as_tensor(weight, dtype=x.dtype, device=device)
    width = x.size(-1) // 2
    atoms, saved, timing = {}, {}, {}

    def fit(name, values, weights, k, offset=0, rank_one=False):
        before = perf_counter()
        a, changes = learn(
            values, width, k, cfg.steps, cfg.batch, seed + offset, weights, rank_one
        )
        atoms[name] = a
        saved[name] = a.cpu().numpy()
        saved[name + "_delta"] = changes
        timing[name] = perf_counter() - before

    # Every channel contributes the same number of windows per recording.
    temporal = x.view(-1, 1, x.size(-1))
    fit("shared", temporal, weight.repeat_interleave(x.size(1) * x.size(2)), cfg.k)
    for j in range(len(classes)):
        subset = x[torch.as_tensor(inv == j, device=device)].view(-1, 1, x.size(-1))
        fit(
            f"class{j}",
            subset,
            subset.new_ones(len(subset)),
            cfg.k // len(classes),
            j + 1,
        )
        del subset
    spatial = x.flatten(0, 1)
    weights = weight.repeat_interleave(x.size(1))
    # Identical starting patches isolate the rank constraint.
    fit("spatial", spatial, weights, cfg.k, 10)
    fit("rank1", spatial, weights, cfg.k, 10, rank_one=True)
    return atoms, saved, timing


def encode(x, banks, pairs, cfg, seed):
    """Encode one recording, including a temporal misalignment control."""
    temporal = x.view(-1, 1, x.size(-1))
    ids, lags = tokenize(temporal, banks["shared"], cfg.batch).reshape(2, *x.shape[:2])
    local, sync = temporal_counts(ids, lags, cfg.k, pairs, 10)
    # Independent circular shifts preserve channel counts and within-window offsets.
    rng = np.random.default_rng(seed)
    shift = rng.choice(len(ids), size=ids.shape[1], replace=False)
    ix = (np.arange(len(ids))[:, None] + shift) % len(ids), np.arange(ids.shape[1])
    _, control = temporal_counts(ids[ix], lags[ix], cfg.k, pairs, 10)
    pooled = local.sum(0)
    result = {
        "pooled": pooled,
        "localized": local.ravel(),
        "coincidence": np.r_[pooled, sync],
        "shifted": np.r_[pooled, control],
        "spectrum": spectrum(x, 200),
    }
    # A vote in each class-specific dictionary, irrespective of the input label.
    counts = []
    for name, atoms in banks.items():
        if name.startswith("class"):
            counts.append(hist(tokenize(temporal, atoms, cfg.batch)[0], len(atoms)))
        elif name in ("spatial", "rank1"):
            result[name] = hist(tokenize(x, atoms, cfg.batch)[0], len(atoms))
    result["class_banks"] = np.concatenate(counts)
    return result, ids, lags


@torch.no_grad()
def direction(data, signals, train, readout, test, cfg, seed, out):
    """One direction of the split, swapped and refit by the caller."""
    out.mkdir()
    device = torch.device(cfg.device)
    x = torch.from_numpy(signals[train]).to(device)
    banks, saved, timing = learn_banks(data, x, train, cfg, seed)
    del x
    np.savez(out / "atoms.npz", **saved)
    samples = np.r_[readout, test]
    pairs = disjoint_pairs(data.channels[: cfg.channels])
    features, tokens, offsets = [], [], []
    before = perf_counter()
    for i in samples:
        x = torch.from_numpy(signals[i]).to(device)
        feats, ids, shifts = encode(x, banks, pairs, cfg, cfg.seed + int(i))
        features.append(feats)
        tokens.append(ids)
        offsets.append(shifts)
    timing["encode"] = perf_counter() - before
    np.savez(
        out / "index.npz",
        dictionary=data.ids[train],
        readout=data.ids[readout],
        test=data.ids[test],
        classes=np.unique(data.labels[train]),
        tokens=np.asarray(tokens, dtype=np.int32),
        offsets=np.asarray(offsets, dtype=np.int32),
    )
    design = {name: np.stack([f[name] for f in features]) for name in features[0]}
    if data.names:
        design["nuisance"] = data.covariates[samples]
    pred = {}
    for name, matrix in design.items():
        scale = "standard" if name in ("spectrum", "nuisance") else "counts"
        blocks = 2 if name in ("coincidence", "shifted") else 1
        pred[name], state = head(matrix, data.labels[readout], scale, blocks)
        np.savez(out / f"{name}.npz", **state)
    return pred, timing
