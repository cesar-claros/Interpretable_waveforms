"""Headless figures and local, self-contained navigation for one saved fold."""

from html import escape
from math import ceil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import LogLocator, NullFormatter

INK, MUTED, GRID = "#132b41", "#435e72", "#dbe5ec"
BLUE, TEAL, AMBER = "#1b51a2", "#007e73", "#b54e13"
MULTI = ("spatial", "rank1")
COLORS = [BLUE, TEAL, "#746591", "#ad5962", "#638535", "#627280"]
BANKS = {
    "spatial": "Full multichannel",
    "rank1": "Rank one",
    "shared": "Shared temporal",
}
MODEL = {
    "class_banks": "Class-specific",
    "coincidence": "Coincidence",
    "localized": "Channel counts",
    "nuisance": "Nuisance",
    "pooled": "Pooled counts",
    "shifted": "Shifted control",
    "spectrum": "Bandpower",
    **BANKS,
}
DIVERGE = LinearSegmentedColormap.from_list(
    "wave", ["#8c300f", "#df8251", "#f9fafb", "#42949e", "#124d66"]
)


def heading(fig, title, subtitle):
    fig.text(0.035, 0.968, title, fontsize=18, weight="bold", va="top", color=INK)
    fig.text(0.035, 0.924, subtitle, fontsize=10.5, va="top", color=MUTED)


def save(fig, dest):
    fig.savefig(dest, dpi=125, facecolor="white")
    plt.close(fig)


def names(info):
    return {
        **BANKS,
        **{f"class{i}": str(c).capitalize() for i, c in enumerate(info["classes"])},
    }


def convergence_plot(dest, info, fits):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), width_ratios=[1.6, 1])
    fig.subplots_adjust(
        left=0.085, right=0.97, top=0.78, bottom=0.10, hspace=0.43, wspace=0.19
    )
    heading(
        fig,
        "Dictionary movement after each pass",
        "Mean squared change per unit-norm atom  ·  Log scale  ·  Right panels enlarge the final passes",
    )
    n = info["config"]["steps"]
    labels = names(info)
    lower = max(1, n - 5)
    all_values = np.concatenate([d for fit in fits for d in fit["delta"].values()])
    floor = min(all_values[all_values > 0], default=1e-6) * 0.5
    for fi, fit in enumerate(fits):
        for col, ax in enumerate(axes[fi]):
            start = 1 if not col else lower
            for i, (key, label) in enumerate(labels.items()):
                d = fit["delta"][key]
                emphasize = key in MULTI
                ax.plot(
                    np.arange(1, n + 1),
                    np.maximum(d, floor),
                    label=label,
                    color=COLORS[i],
                    lw=2.2 if emphasize else 1.1,
                    marker=("o" if i == 0 else "s") if emphasize else None,
                    ms=4,
                    ls="-" if emphasize else "--",
                    alpha=1 if emphasize else 0.85,
                )
                if col and key in fit["residual"]:
                    y = fit["residual"][key].mean()
                    ax.scatter(
                        n + 1,
                        max(floor, y),
                        s=60,
                        marker="D",
                        facecolor="white",
                        edgecolor=COLORS[i],
                        linewidth=1.6,
                        zorder=5,
                    )
            extra = int(col and bool(fit["residual"]))
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xlim(start - 0.25, n + 0.28 + extra)
            step = max(1, ceil((n - start) / 8))
            ticks = sorted({*range(start, n + 1, step), n})
            ax.set_xticks(
                ticks + ([n + 1] if extra else []),
                [str(t) for t in ticks] + (["est."] if extra else []),
            )
            ax.set_title(
                f"Fit {fi}   /   " + ("All passes" if col == 0 else "Final passes"),
                loc="left",
                color=INK,
                weight="bold",
                fontsize=11,
                pad=8,
            )
            ax.grid(True, which="major", alpha=0.9)
            if col:
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=[1, 2, 5]))
                ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.2g}")
            if fi:
                ax.set_xlabel("Pass")
    for col in range(2):
        vals = np.concatenate(
            [d[(lower - 1 if col else 0) :] for f in fits for d in f["delta"].values()]
        )
        if col and fits[0]["residual"]:
            vals = np.r_[vals, [v.mean() for f in fits for v in f["residual"].values()]]
        for ax in axes[:, col]:
            ax.set_ylim(max(floor, vals.min()) * 0.74, max(floor, vals.max()) * 1.3)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=len(labels),
        loc="upper left",
        bbox_to_anchor=(0.027, 0.892),
        frameon=False,
        fontsize=9.7,
    )
    if fits[0]["residual"]:
        fig.text(
            0.97,
            0.016,
            "Open diamonds show a hypothetical next update on the dictionary half only.",
            ha="right",
            fontsize=9,
            color=MUTED,
        )
    save(fig, dest)


def confusion_plot(dest, info, metrics, matrices):
    fig, axes = plt.subplots(
        ceil(len(metrics) / 3), 3, squeeze=False, figsize=(12.6, 9.1)
    )
    fig.subplots_adjust(
        left=0.11, right=0.976, top=0.815, bottom=0.068, hspace=0.69, wspace=0.58
    )
    heading(
        fig,
        "Recording predictions on the held-out fold",
        f"{metrics[0]['n']} recordings  ·  True classes down rows, predicted classes across columns  ·  Counts shown, shading reflects row share",
    )
    labels = [str(x).capitalize() for x in info["classes"]]
    cmap = LinearSegmentedColormap.from_list("votes", ["#f3f7f9", "#126b79"])
    for ax in axes.flat:
        ax.set_visible(False)
    for ax, row in zip(axes.flat, metrics):
        ax.set_visible(True)
        m = row["method"]
        cm = matrices[m]
        p = cm / cm.sum(1, keepdims=True)
        ax.imshow(p, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                weight="bold" if i == j else "normal",
                fontsize=12,
                color="white" if p[i, j] > 0.55 else INK,
            )
        ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
        ax.set_title(
            MODEL.get(m, m), loc="left", weight="bold", color=INK, fontsize=10.5, pad=8
        )
        ax.set_title(
            f"{row['balanced_accuracy']:.1%} BA",
            loc="right",
            fontsize=9.5,
            color=TEAL,
            pad=8,
        )
        ax.spines[:].set_visible(False)
    save(fig, dest)


def temporal_plot(dest, info, fit, fi):
    labels = names(info)
    keys = [key for key in fit["banks"] if key not in MULTI]
    count = sum(ceil(len(fit["banks"][k]) / 8) for k in keys)
    fig, axes = plt.subplots(
        count, 8, figsize=(13, max(7, 1.2 * count + 1)), squeeze=False
    )
    heading(
        fig,
        f"Temporal dictionaries   /   Fit {fi}",
        "Single-channel unit-norm waveforms  ·  Common scale  ·  Each line spans one atom in milliseconds",
    )
    fig.subplots_adjust(
        left=0.135, right=0.975, bottom=0.055, top=0.833, hspace=0.72, wspace=0.19
    )
    lim = max(np.abs(fit["banks"][k]).max() for k in keys) * 1.05
    pos = 0
    for ib, key in enumerate(keys):
        for i, atom in enumerate(fit["banks"][key]):
            ax = axes[pos + i // 8, i % 8]
            if i % 8 == 0:
                ax.set_ylabel(
                    labels[key],
                    color=INK,
                    weight="bold",
                    fontsize=10,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                )
            width = atom.shape[1]
            ax.axhline(0, color=GRID, lw=0.8)
            ax.plot(
                np.arange(width) * 5,
                atom[0],
                lw=1.2,
                color=COLORS[(ib + 2) % len(COLORS)],
            )
            ax.set_title(f"{i + 1:02d}", loc="left", fontsize=8, pad=2, color=MUTED)
            ax.set(ylim=(-lim, lim), xlim=(0, width * 5), xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if pos + i // 8 == count - 1:
                ax.set_xticks([0, width * 5], [0, f"{width * 5}"], fontsize=8)
        for ax in axes[pos + (i // 8), i % 8 + 1 :]:
            ax.set_visible(False)
        pos += ceil((i + 1) / 8)
    save(fig, dest)


def atlas(dest, info, fit, fi, key, lim):
    data = fit["banks"][key]
    names = info["config"]["channels_used"]
    nrows = ceil(len(data) / 4)
    fig, axes = plt.subplots(
        nrows, 4, figsize=(14, max(8, 2.12 * nrows + 1.4)), squeeze=False
    )
    top = 1 - 1.25 / fig.get_figheight()
    fig.subplots_adjust(
        left=0.085, right=0.97, bottom=0.085, top=top, wspace=0.1, hspace=0.36
    )
    fig.text(
        0.035,
        1 - 0.33 / fig.get_figheight(),
        f"{BANKS[key]} dictionary   /   Fit {fi}",
        fontsize=19,
        weight="bold",
        va="top",
        color=INK,
    )
    fig.text(
        0.035,
        1 - 0.80 / fig.get_figheight(),
        "All channels in montage order  ·  R1 is the energy in the first singular component  ·  Last two rows are midline in the 24-channel montage",
        fontsize=10,
        color=MUTED,
    )
    for i, ax in enumerate(axes.flat):
        if i >= len(data):
            ax.set_visible(False)
            continue
        a = data[i]
        img = ax.imshow(
            a,
            aspect="auto",
            vmin=-lim,
            vmax=lim,
            cmap=DIVERGE,
            interpolation="nearest",
            extent=[0, a.shape[1] * 5, len(a) - 0.5, -0.5],
        )
        ax.set_title(
            f"Atom {i + 1:02}",
            loc="left",
            fontsize=10,
            fontweight="bold",
            color=INK,
            pad=4,
        )
        ax.set_title(
            f"R1  {fit['factors'][key][2][i, 0]:.1%}",
            loc="right",
            fontsize=9,
            color=MUTED,
            pad=4,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        if i % 4 == 0:
            ticks = [0, 4, 8, 14, 18] + ([22, 23] if len(names) == 24 else [])
            ax.set_yticks(ticks, [names[t] for t in ticks], fontsize=7)
        if len(names) == 24:
            ax.axhline(21.5, color=INK, lw=0.6, alpha=0.65, ls=":")
        if i // 4 == nrows - 1:
            ax.set_xticks(
                [0, a.shape[1] * 2.5, a.shape[1] * 5],
                ["0", f"{a.shape[1] * 2.5:g} ms", f"{a.shape[1] * 5}"],
                fontsize=8,
            )
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(
        img,
        cax=fig.add_axes([0.33, 0.032, 0.34, 0.011]),
        orientation="horizontal",
        extend="both",
    )
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_visible(False)
    fig.text(0.303, 0.034, "Normalized amplitude", ha="right", color=MUTED, fontsize=9)
    fig.text(
        0.704,
        0.034,
        "Shared limits at the 99th percentile of |amplitude|",
        fontsize=8,
        color=MUTED,
    )
    save(fig, dest)


def detail(dest, info, fit, fi, pair):
    i, j, score, lag = pair
    names = info["config"]["channels_used"]
    full = fit["banks"]["spatial"][i]
    rank = fit["banks"]["rank1"][j]
    u, t, e = fit["factors"]["spatial"]
    svd = np.outer(u[i], t[i])
    v, w, _ = fit["factors"]["rank1"]
    # The leading weights are oriented for display only. The matrix stays signed.
    weights = v[j]
    n, length = full.shape
    ms = np.arange(length) * 5
    base = np.arange(n)
    # Use one gain for the pair. Leave space between adjacent derivations.
    lo, hi = np.minimum(full, svd), np.maximum(full, svd)
    spread = max(np.max(hi[1:] - lo[:-1]), np.max(np.diff(rank, axis=0)))
    scale = 0.84 / max(spread, *(np.max(np.abs(m)) for m in [full, svd, rank]))
    fig = plt.figure(figsize=(13, 9.7))
    heading(
        fig,
        f"Fit {fi}    /    Full atom {i + 1:02} and learned rank-one atom {j + 1:02}",
        f"Matched signed cosine {score:.2f} at a rank-one delay of {lag * 5:+d} ms  ·  Original times in ms  ·  Midline channels shaded",
    )
    grid = fig.add_gridspec(
        2,
        3,
        width_ratios=[1, 1, 0.34],
        height_ratios=[6.4, 1.0],
        left=0.097,
        right=0.97,
        top=0.83,
        bottom=0.095,
        hspace=0.35,
        wspace=0.14,
    )
    ax, bx, cx = [fig.add_subplot(grid[0, k]) for k in range(3)]
    ax.set_title(
        "Full multichannel waveform",
        loc="left",
        color=BLUE,
        fontsize=12,
        weight="bold",
        pad=25,
    )
    bx.set_title(
        "Learned rank-one waveform",
        loc="left",
        color=TEAL,
        fontsize=12,
        weight="bold",
        pad=25,
    )
    cx.set_title(
        "Channel weights", loc="left", color=INK, fontsize=10.5, weight="bold", pad=25
    )
    ax.text(
        0,
        1.017,
        f"Dashed curve = best rank-one approximation  ·  {e[i, 0]:.1%} energy",
        color=AMBER,
        transform=ax.transAxes,
        fontsize=9,
    )
    bx.text(
        0,
        1.017,
        "Each row is the same time course × its signed channel weight",
        color=MUTED,
        transform=bx.transAxes,
        fontsize=8.9,
    )
    cx.text(0, 1.017, "Signed loading", color=MUTED, transform=cx.transAxes, fontsize=9)
    for panel in (ax, bx, cx):
        panel.set_ylim(n - 0.05, -0.95)
        panel.set_yticks([])
        for index, label in enumerate(names):
            if label.upper() in ("FZ-CZ", "CZ-PZ"):
                panel.axhspan(index - 0.5, index + 0.5, color="#fcf0d8", zorder=-3)
        panel.spines[:].set_visible(False)
        if panel is not cx:
            panel.set_xticks(np.linspace(0, 5 * length, 5))
            panel.set_xlim(0, length * 5)
            panel.grid(axis="x", color=GRID, lw=0.6)
            panel.hlines(base, 0, length * 5, colors=GRID, lw=0.6)
            panel.xaxis.set_major_formatter(lambda v, k: f"{v:g}")
    ax.set_yticks(base, names, fontsize=9)
    ax.plot(ms, base - scale * full.T, color=BLUE, lw=1.17)
    ax.plot(ms, base - scale * svd.T, color=AMBER, lw=0.92, dashes=(3, 2))
    bx.plot(ms, base - scale * rank.T, color=TEAL, lw=1.15)
    cx.barh(
        base,
        weights,
        height=0.57,
        color=[TEAL if a >= 0 else "#795aa0" for a in weights],
    )
    cx.set_xlim(-1, 1)
    cx.set_xticks([-1, 0, 1])
    cx.axvline(0, color=INK, lw=0.8)
    y_range = max(abs(t[i]).max(), abs(w[j]).max()) * 1.2
    for idx, (trace, title, color) in enumerate(
        [
            (t[i], "Leading time course of the full atom", BLUE),
            (w[j], "Time course of the learned rank-one atom", TEAL),
        ]
    ):
        q = fig.add_subplot(grid[1, idx])
        q.set_title(title, fontsize=10.5, weight="bold", loc="left", color=color, pad=5)
        q.set(xlim=(0, 5 * length), ylim=(-y_range, y_range), yticks=[])
        q.set_xticks(np.linspace(0, 5 * length, 5))
        q.xaxis.set_major_formatter(lambda v, k: f"{v:g}")
        q.axhline(0, color=GRID)
        q.plot(ms, trace, color=color, lw=1.5)
        q.spines[:].set_visible(False)
    note = fig.add_subplot(grid[1, 2])
    note.axis("off")
    note.text(0, 0.97, "Test votes", weight="bold", color=INK, va="top", size=10.5)
    for y, key, idx, col in [(0.51, "spatial", i, BLUE), (0.18, "rank1", j, TEAL)]:
        count = fit["usage"][key][len(fit["readout"]) :, idx].sum()
        note.text(
            0,
            y,
            f"{'Full' if key == 'spatial' else 'Rank one'}   {int(count):,}",
            color=col,
            fontsize=10,
        )
    fig.text(
        0.036,
        0.022,
        f"Unit-norm templates  ·  Positive up  ·  One channel spacing = {1 / scale:.3f} normalized units in both panels  ·  Time course sign chosen for a positive largest-magnitude weight",
        color=MUTED,
        fontsize=9,
    )
    save(fig, dest)


def picture(src, description):
    return f'<a href="{src}"><img loading="lazy" src="{src}" alt="{escape(description)}"></a>'


def table(headers, rows):
    hs = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{hs}</tr></thead><tbody>{body}</tbody></table></div>'


def page(out, info, fits, metrics, matrices, conv):
    cfg = info["config"]
    classes = info["classes"]
    labels = names(info)
    paired = []
    atlases = []
    for fi, fit in enumerate(fits):
        for i, j, score, lag in fit["pairs"]:
            share = fit["factors"]["spatial"][2][i, 0]
            path = f"pairs/fit-{fi}-full-{i + 1:02}-rank1-{j + 1:02}.png"
            label = f"Fit {fi}   ·   Full {i + 1:02}   /   Rank one {j + 1:02}   ·   {share:.1%} energy"
            paired.append((path, label, share))
        for key in (*MULTI, "temporal"):
            label = f"Fit {fi}  ·  {labels.get(key, 'Temporal banks')}"
            atlases.append(
                f"<details><summary>{label}</summary>{picture(f'fit-{fi}-{key}.png', label)}</details>"
            )
    # Start with the full atom least well approximated by a single component.
    first = min(paired, key=lambda item: item[2])[0]
    options = "".join(
        f'<option value="{p}" {"selected" if p == first else ""}>{s}</option>'
        for p, s, _ in paired
    )
    links = " ".join(
        f'<a href="{p}">{label.split("   ·   ")[0]} / {label.split("   ·   ")[1]}</a>'
        for p, label, _ in paired
    )
    results = table(
        [
            "Method",
            "Correct",
            "Balanced acc.",
            "Macro F1",
            *[str(c).capitalize() for c in classes],
        ],
        [
            [
                MODEL.get(m, m),
                f"{r['correct']} / {r['n']}",
                f"{r['balanced_accuracy']:.1%}",
                f"{r['macro_f1']:.3f}",
                *[
                    f"{v} / {w}"
                    for v, w in zip(matrices[m].diagonal(), matrices[m].sum(1))
                ],
            ]
            for r in metrics
            for m in [r["method"]]
        ],
    )
    history = table(
        ["Fit", "Bank", "First", "Final", "Lowest at pass", "Last 3 mean", "Est. next"],
        [
            [
                r["fit"],
                labels[r["bank"]],
                f"{r['first']:.5f}",
                f"{r['last']:.5f}",
                r["min_step"],
                f"{r['last_three_mean']:.5f}",
                f"{r['next_estimate']:.5f}" if r["next_estimate"] is not None else "—",
            ]
            for r in conv
        ],
    )
    diag = ""
    if fits[0]["residual"]:
        rows = []
        for fi, f in enumerate(fits):
            for key in MULTI:
                r = f["residual"][key]
                k = r.argmax()
                count = f["support"][key]
                rows.append(
                    [
                        fi,
                        labels[key],
                        f"{np.count_nonzero(count)} / {len(count)}",
                        f"{k + 1:02}",
                        f"{r[k] / r.sum():.1%}" if r.sum() else "—",
                        int(count[k]),
                        f["count_difference"][key],
                    ]
                )
        diag = """<p>Open diamonds estimate one more mean update on the original dictionary subset.
        An independent CPU calculation recomputed assignments at the saved atoms after checking the signal fingerprint.
        These estimates do not alter the saved fits. The largest mover refers only to this hypothetical step.
        The last column checks the absolute count differences summed over atoms on one readout recording per fit.</p>"""
        diag += table(
            [
                "Fit",
                "Bank",
                "Active",
                "Largest mover",
                "Share of change",
                "Votes for mover",
                "Check difference",
            ],
            rows,
        )
    split = (
        "Recording split. Patient independence is unverified."
        if cfg["recording_only"]
        else "Grouped split using the supplied mapping."
    )
    delta = next(
        r["balanced_accuracy"] for r in metrics if r["method"] == "coincidence"
    ) - next(r["balanced_accuracy"] for r in metrics if r["method"] == "pooled")
    energy = [fit["factors"]["spatial"][2][:, 0] for fit in fits]
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waveforms · Job {info["job"]}</title>
<style>
body{{margin:auto;padding:26px 4vw 60px;max-width:1140px;color:#173249;background:#f7f9fb;font:16px/1.48 system-ui,sans-serif}}
h1,h2{{line-height:1.2;letter-spacing:-.025em}}h1{{font-size:2.15rem;margin:10px 0}}
section{{margin-top:36px;border-top:1px solid #b8c8d3}}img{{width:100%;display:block;background:white}}
a{{color:#00685f;text-underline-offset:3px}}p{{max-width:94ch}}
nav,.controls,.links{{display:flex;align-items:center;gap:14px;flex-wrap:wrap}}nav{{font-weight:600}}
.controls{{margin:16px 0}}select,button{{font:inherit;border:1px solid #8fa6b4;background:#fff;color:inherit;
border-radius:6px;padding:8px;max-width:100%}}button,summary{{cursor:pointer}}summary{{padding:10px 0;font-weight:600}}
details{{border-bottom:1px solid #d5e0e7}}.links{{font-size:.89rem;padding-bottom:14px}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;background:white}}
td,th{{padding:9px 12px;text-align:right;border-bottom:1px solid #dce6ee;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}
th{{background:#e5eef4}}small{{color:#456278;font-size:14px}}:focus-visible{{outline:3px solid #cb650d}}
</style></head><body>
<small>BAG OF WAVES &nbsp; / &nbsp; JOB {info["job"]:03} &nbsp; / &nbsp; {cfg["channels"]} CHANNELS AT 200 Hz</small>
<h1>Learned waveforms and fold diagnostics</h1>
<p>{metrics[0]["n"]} held-out recordings · {cfg["minutes"]} minutes each · {cfg["steps"]} passes · {info["total_s"]:.1f} s on {escape(info["device"])} · {info["peak_gpu_bytes"] / 2**30:.2f} GiB peak GPU allocation</p>
<nav><a href="#pairs">Waveforms</a><a href="#atlas">Dictionaries</a><a href="#changes">Convergence</a><a href="#scores">Predictions</a><a href="#files">Tables</a></nav>
<section id="pairs"><h2>Full and rank-one templates</h2>
<p>Blue traces show the full atom. The orange dashed lines show its best rank-one approximation by singular value decomposition.
Teal traces show an independently learned rank-one atom. The right-hand bars weight a single time course across derivations.</p>
<div class="controls"><button id="back" type="button">← Previous</button><select aria-label="Waveform pair" id="select">{options}</select>
<button id="next" type="button">Next →</button><small id="position" aria-live="polite"></small></div>
<a href="{first}" id="open"><img id="view" src="{first}" alt="Full and rank-one template comparison"></a>
<p>Start with the full atom that loses the most energy under a rank-one approximation. The median retained energy is
{np.median(energy[0]):.1%} in fit 0 and {np.median(energy[1]):.1%} in fit 1.
These percentages describe template energy. They do not measure explained variance in EEG recordings.</p>
<p>Matching maximizes total signed cosine across one-to-one pairs within each fit, searching all lags with zero padding.
Positive delay moves the learned rank-one template later. The figure preserves original timing. A low score can indicate a forced pairing.
Each image uses one gain across channels and both templates. Units are normalized. Test votes count winning windows.</p>
<details><summary>Open individual figures</summary><div class="links">{links}</div></details></section>
<section id="atlas"><h2>All dictionaries</h2>
<p>The two fits exchange the recordings used for learning dictionaries and training readouts. Atom numbers start at 1 and are local to each bank and fit.</p>
{"".join(atlases)}</section>
<section id="changes"><h2>How much did the templates move?</h2>
<p>Each value averages the squared Frobenius change of the atoms over one pass. Smaller values indicate less movement.
The training run used a fixed pass count. This measure alone cannot establish convergence or show which individual atom moved in an earlier pass.</p>
{picture("convergence.png", "Per-pass dictionary changes for both fits")}{history}{diag}</section>
<section id="scores"><h2>Held-out predictions</h2><p>{split} Both readouts score the same recordings. Their class probabilities are averaged before prediction.
The primary comparison, coincidence minus pooled counts, is {delta * 100:+.1f} percentage points of balanced accuracy on this fold.
Use the complete repeated evaluation for model comparisons.</p>
{results}<p>Class columns give correct predictions over the true class count. Balanced accuracy (BA) averages those recalls.
Saved probabilities were verified from the two sets of readout features and coefficients.</p>
{picture("confusion.png", "Held-out confusion matrices")}</section>
<section id="files"><h2>Tables and provenance</h2><nav>
{"".join(f'<a href="{stem}.csv">{stem}.csv</a>' for stem in ("metrics", "confusion", "convergence", "atoms", "pairs"))}
<a href="provenance.json">Run settings</a></nav></section>
<script>
const list=document.getElementById('select'), photo=document.getElementById('view');
function change(step) {{
 list.selectedIndex=(list.selectedIndex+step+list.length)%list.length;
 document.getElementById('open').href=photo.src=list.value;
 photo.alt=list.selectedOptions[0].textContent;
 document.getElementById('position').textContent=(list.selectedIndex+1)+' of '+list.length;
}}
document.getElementById('back').onclick=()=>change(-1);
document.getElementById('next').onclick=()=>change(1);
list.onchange=()=>change(0);
change(0);
</script></body></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")


def render(out, info, fits, metrics, matrices, convergence):
    style = {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "grid.color": GRID,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "ytick.color": MUTED,
        "xtick.color": MUTED,
        "font.size": 9,
    }
    with matplotlib.rc_context(style):
        (out / "pairs").mkdir()
        convergence_plot(out / "convergence.png", info, fits)
        confusion_plot(out / "confusion.png", info, metrics, matrices)
        lim = np.percentile(
            np.abs([fit["banks"][kind] for fit in fits for kind in MULTI]), 99
        )
        for fi, fit in enumerate(fits):
            temporal_plot(out / f"fit-{fi}-temporal.png", info, fit, fi)
            for key in MULTI:
                atlas(out / f"fit-{fi}-{key}.png", info, fit, fi, key, lim)
            for pair in fit["pairs"]:
                i, j = pair[:2]
                detail(
                    out / f"pairs/fit-{fi}-full-{i + 1:02}-rank1-{j + 1:02}.png",
                    info,
                    fit,
                    fi,
                    pair,
                )
        page(out, info, fits, metrics, matrices, convergence)
