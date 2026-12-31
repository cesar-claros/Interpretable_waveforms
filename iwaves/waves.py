"""Signed shift-invariant clustering and recording-level features."""

import numpy as np
import torch
import torch.nn.functional as F


def project(a, rank_one=False):
    """Unit Frobenius norm per atom, optionally after a rank-one projection."""
    if rank_one:
        u, s, v = torch.linalg.svd(a, full_matrices=False)
        a = (u[:, :, :1] * s[:, None, :1]) @ v[:, :1]
    return F.normalize(a.flatten(1), dim=1).view_as(a)


@torch.no_grad()
def match(x, atoms):
    """Match [batch, channels, L] against unit [K, channels, P] over all valid shifts."""
    width = atoms.shape[-1]
    energy = F.avg_pool1d(x.square().sum(1, keepdim=True), width, 1) * width
    scores = F.conv1d(x, atoms)
    scores.mul_(energy.clamp_min(1e-16).rsqrt_())
    scores.masked_fill_(energy <= 1e-16, -torch.inf)
    score, winner = scores.flatten(1).max(dim=1)
    # Invalid (silent) examples never update an atom or increment a histogram.
    atom = winner // scores.size(2)
    return atom.masked_fill(~score.isfinite(), -1), winner % scores.size(2), score


def aligned(x, shift, width):
    idx = shift[:, None, None] + torch.arange(width, device=x.device)
    return x.gather(2, idx.expand(-1, x.size(1), -1))


@torch.no_grad()
def learn(x, width, k, steps, batch, seed, weights, rank_one=False):
    """Full Lloyd passes with bounded score tensors. x and weights are on device."""
    n, _channels, length = x.shape
    if not 0 < width < length or not 0 < k <= n or weights.shape != (n,):
        raise ValueError("Bad atom width, dictionary size or sample weights")
    gen = torch.Generator(device=x.device).manual_seed(seed)
    order = torch.multinomial(weights, min(n, 8 * k), replacement=False, generator=gen)
    starts = torch.randint(
        length - width + 1, order.shape, generator=gen, device=x.device
    )
    initial = aligned(x[order], starts, width)
    initial = initial[initial.flatten(1).norm(dim=1) > 1e-8][:k]
    if len(initial) < k:
        raise ValueError(
            "Insufficient non-silent waveforms to initialize the dictionary"
        )
    atoms = project(initial, rank_one)
    changes = []
    for _ in range(steps):
        sums = torch.zeros_like(atoms)
        for i in range(0, n, batch):
            part = x[i : i + batch]
            idx, shift, _ = match(part, atoms)
            patches = aligned(part, shift, width)
            patches.mul_((weights[i : i + batch] * (idx >= 0))[:, None, None])
            sums.index_add_(0, idx.clamp_min(0), patches)
        # Normalizing each weighted sum removes the cluster mass. Retain empty atoms.
        updated = project(sums, rank_one)
        empty = sums.flatten(1).norm(dim=1) <= 1e-8
        updated[empty] = atoms[empty]
        changes.append((updated - atoms).square().sum() / k)
        atoms = updated
    return atoms, torch.stack(changes).cpu().numpy()


def tokenize(x, atoms, batch):
    winners = [match(part, atoms)[:2] for part in x.split(batch)]
    return torch.stack([torch.cat(items) for items in zip(*winners)]).cpu().numpy()


def disjoint_pairs(channels):
    """Avoid counting a shared source electrode directly as spatial evidence."""
    sources = [name.split("-") for name in channels]
    if any(len(s) != 2 or s[0] == s[1] for s in sources):
        raise ValueError("Use unique bipolar channel names of the form A-B")
    a, b = np.triu_indices(len(channels), k=1)
    ok = [set(sources[i]).isdisjoint(sources[j]) for i, j in zip(a, b)]
    if not any(ok):
        raise ValueError("No electrode-disjoint bipolar pairs")
    return a[ok], b[ok]


def hist(tokens, k):
    return np.bincount(tokens[tokens >= 0], minlength=k)


def temporal_counts(tokens, shifts, k, pairs, tolerance):
    """Input order is [time, channel]. Each unordered, eligible pair counts once."""
    a, b = pairs
    local = np.stack([hist(ids, k) for ids in tokens.T])
    together = (tokens[:, a] == tokens[:, b]) & (
        np.abs(shifts[:, a] - shifts[:, b]) <= tolerance
    )
    coincident = hist(tokens[:, a][together], k)
    return local, coincident


def spectrum(x, hz):
    """Channel-wise log relative power, averaged over the same analysis windows."""
    x = x - x.mean(-1, keepdim=True)
    taper = torch.hann_window(x.size(-1), device=x.device)
    power = torch.fft.rfft(x * taper).abs().square().mean(0)
    freq = torch.fft.rfftfreq(x.size(-1), 1 / hz, device=x.device)
    bands = [(1, 4), (4, 8), (8, 13), (13, 30.01)]
    sums = torch.stack([power[:, (freq >= a) & (freq < b)].sum(1) for a, b in bands], 1)
    return (
        (sums.clamp_min(1e-12) / sums.sum(1, keepdim=True).clamp_min(1e-12))
        .log()
        .flatten()
        .cpu()
        .numpy()
    )
