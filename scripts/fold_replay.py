"""Optional fixed-point check at the saved multichannel dictionaries, CPU only."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft


def assignments(x, atoms):
    """Exhaustive signed cosine via FFT, valid lags only, in float64.

    x is [windows, channels, samples]. Return winners and aligned raw patches.
    A value of -1 marks an entirely silent window.
    """
    length = x.shape[-1]
    width = atoms.shape[-1]
    valid = length - width + 1
    energy = np.cumsum(np.sum(x**2, axis=1), axis=-1)
    energy = np.pad(energy, ((0, 0), (1, 0)))
    norm2 = energy[:, width:] - energy[:, :-width]
    # Correlation at lags 0..L-P has no circular wraparound.
    xf = rfft(x).transpose(2, 0, 1)
    af = rfft(atoms, n=length).conj().transpose(2, 1, 0)
    sim = irfft((xf @ af).transpose(1, 2, 0), n=length)[..., :valid]
    sim /= np.sqrt(np.maximum(norm2, 1e-16))[:, None, :]
    np.copyto(sim, -np.inf, where=(norm2 <= 1e-16)[:, None, :])
    atom, lag = np.divmod(sim.reshape(len(x), -1).argmax(1), valid)
    atom[np.all(norm2 <= 1e-16, axis=1)] = -1
    return atom, np.take_along_axis(x, lag[:, None, None] + np.arange(width), axis=2)


def residual(atoms, sums, rank_one):
    """Per-atom squared displacement implied by one further weighted mean."""
    if rank_one:
        u, s, v = np.linalg.svd(sums, full_matrices=False)
        sums = (u[:, :, :1] * s[:, None, :1]) @ v[:, :1]
    norms = np.linalg.norm(sums, axis=(1, 2))
    candidate = atoms.copy()
    used = norms > 1e-8
    candidate[used] = sums[used] / norms[used, None, None]
    return np.sum((candidate - atoms) ** 2, axis=(1, 2))


def load_windows(data: Path, key, times, config):
    """Restore the exact time grid from times.npz, without a new random draw."""
    if not re.fullmatch("[A-Za-z0-9_-]+", key):
        raise ValueError("Invalid recording key")
    width = config["atom_ms"] * 200 // 1000 * 2
    channels = config["channels"]
    with np.load(data / f"{key}.npz", allow_pickle=False) as f:
        starts = f["start_s"]
        wanted = times[:, None] + np.array([0, 5])
        i = np.searchsorted(starts, wanted)
        if np.any(i >= len(starts)) or not np.array_equal(starts[i], wanted):
            raise ValueError("Sampled blocks missing from export")
        x = f["x"][i, :channels]
    x = x.transpose(0, 2, 1, 3).reshape(len(i), channels, -1, width)
    x = np.ascontiguousarray(x.transpose(0, 2, 1, 3)).reshape(-1, channels, width)
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected finite float32 export")
    if config["window_zscore"]:
        x -= x.mean(-1, keepdims=True)
        x /= x.std(-1, keepdims=True).clip(min=1e-6)
    return x


def replay(job: Path, data: Path, info, fits):
    """Assess a hypothetical next update. No change to models or predictions."""
    cfg = info["config"]
    schema = json.loads((data / "schema.json").read_text())
    if (
        schema.get("preview")
        or schema["rate_hz"] != 200
        or schema["channels"][: cfg["channels"]] != cfg["channels_used"]
    ):
        raise ValueError("Expected matching full export at 200 Hz")
    with np.load(job / "times.npz", allow_pickle=False) as t:
        starts = t["block_start_s"]
        if (
            t["ids"].tolist() != info["ids"]
            or hashlib.sha256(starts.tobytes()).hexdigest() != cfg["starts"]
        ):
            raise ValueError("Sampled time fingerprint mismatch")

    names = ["spatial", "rank1"]
    atoms = [np.concatenate([fit["banks"][name] for name in names]) for fit in fits]
    stats = [np.zeros_like(a) for a in atoms]
    counts = [np.zeros(len(a), dtype=int) for a in atoms]
    weights = []
    labels = dict(zip(info["ids"], info["y"]))
    for fit in fits:
        keys = fit["dictionary"]
        y = [labels[key] for key in keys]
        n = np.bincount(y)
        w = np.ones(len(y)) if cfg["uniform_dictionary"] else len(y) / (len(n) * n[y])
        weights.append(dict(zip(keys, w)))

    fingerprint = hashlib.sha256()
    k = cfg["k"]
    for key, times in zip(info["ids"], starts):
        x = load_windows(data, key, times, cfg)
        fingerprint.update(memoryview(x))
        # Test inputs only enter the fingerprint. No evaluation rows enter any update.
        for fi, fit in enumerate(fits):
            train = key in weights[fi]
            check = key == fit["readout"][0]
            if not train and not check:
                continue
            for j, name in enumerate(names):
                sl = slice(j * k, (j + 1) * k)
                ids, patches = assignments(x.astype(float), atoms[fi][sl])
                active = ids >= 0
                occ = np.bincount(ids[active], minlength=k)
                if check:
                    # Different float precision may change assignments at near-ties.
                    fit["count_difference"][name] = int(
                        np.abs(occ - fit["usage"][name][0]).sum()
                    )
                if train:
                    counts[fi][sl] += occ
                    np.add.at(
                        stats[fi][sl], ids[active], patches[active] * weights[fi][key]
                    )
    if fingerprint.hexdigest() != cfg["signals"]:
        raise ValueError(
            "Signal fingerprint mismatch. Check the input export and normalization."
        )
    for fi, fit in enumerate(fits):
        for j, name in enumerate(names):
            sl = slice(j * k, (j + 1) * k)
            fit["residual"][name] = residual(
                atoms[fi][sl], stats[fi][sl], name == "rank1"
            )
            fit["support"][name] = counts[fi][sl]
