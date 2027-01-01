"""Static figures for a completed repeated study and its paired first-job rerun."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

if __package__:
    from .fold_figures import AMBER, BLUE, GRID, INK, MODEL, MUTED, TEAL, heading, save
else:
    from fold_figures import AMBER, BLUE, GRID, INK, MODEL, MUTED, TEAL, heading, save

LABELS = {**MODEL, "nuisance": "Metadata only", "rank1": "Rank-one"}


def style(ax, grid="x"):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=MUTED, pad=7)
    ax.grid(axis=grid, color=GRID, lw=0.75)


def scores_plot(dest, base, rows):
    n, cfg = len(base["ids"]), base["config"]
    repeats = cfg["repeats"]
    fig, (ax, mat) = plt.subplots(1, 2, figsize=(12, 7), width_ratios=[1.42, 1])
    fig.subplots_adjust(left=0.18, right=0.97, top=0.775, bottom=0.16, wspace=0.20)
    heading(
        fig,
        "Recording classification across all folds",
        f"{n} recordings   /   {cfg['folds']} folds × {repeats} repeats   /   {cfg['steps']} dictionary passes   /   Each repeat pools held-out predictions across its folds.",
    )
    ax.set_title("Balanced accuracy (%)", loc="left", pad=17, color=INK, weight="bold")
    style(ax)
    ax.set_yticks(range(len(rows)), [LABELS[r["method"]] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.axvline(100 / len(base["classes"]), color=MUTED, ls="--", lw=1)
    offsets = np.linspace(-0.18, 0.18, repeats) if repeats > 1 else [0]
    for i, row in enumerate(rows):
        for j, dy in enumerate(offsets):
            ax.scatter(
                100 * row[f"repeat_{j + 1}"], i + dy, s=30, color="#80b6b5", zorder=3
            )
        ax.scatter(
            100 * row["balanced_accuracy"],
            i,
            marker="D",
            s=55,
            color=BLUE,
            ec="white",
            lw=0.7,
            zorder=4,
        )
        ax.text(
            1.015,
            i,
            f"{row['balanced_accuracy'] * 100:.2f}",
            va="center",
            transform=ax.get_yaxis_transform(),
            color=BLUE,
            weight="bold",
            size=10,
        )
    ax.margins(x=0.085)
    ax.legend(
        [
            Line2D([], [], marker="D", color=BLUE, ls=""),
            Line2D([], [], marker="o", color="#80b6b5", ls=""),
            Line2D([], [], color=MUTED, ls="--", lw=1),
        ],
        ["Mean", "Each repeat", "Chance"],
        frameon=False,
        ncol=3,
        bbox_to_anchor=(-0.02, -0.115),
        loc="upper left",
        labelcolor=MUTED,
    )
    recall = np.array([[r[f"recall_{c}"] * 100 for c in base["classes"]] for r in rows])
    cmap = LinearSegmentedColormap.from_list(
        "recall", ["#f5f9fa", "#d8ede9", "#7fc9bb", "#006459", "#004438"]
    )
    mat.imshow(recall, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for (i, j), value in np.ndenumerate(recall):
        mat.text(
            j,
            i,
            f"{value:.1f}",
            ha="center",
            va="center",
            weight="bold",
            color=("white" if value >= 62 else INK),
            size=11,
        )
    mat.set_title("Mean recall (%)", loc="left", pad=17, color=INK, weight="bold")
    mat.set_xticks(
        range(len(base["classes"])),
        [
            f"{c.capitalize()}\n(n = {base['y'].count(j)})"
            for j, c in enumerate(base["classes"])
        ],
    )
    mat.set_yticks([])
    mat.set_xticks(np.arange(0.5, recall.shape[1]), minor=True)
    mat.set_yticks(np.arange(0.5, recall.shape[0]), minor=True)
    mat.grid(which="minor", color="white", lw=2)
    mat.tick_params(which="both", length=0, pad=9, labelcolor=MUTED)
    mat.spines[:].set_visible(False)
    save(fig, dest)


def paired_plot(dest, diffs):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    fig.subplots_adjust(left=0.32, right=0.74, top=0.75, bottom=0.17)
    heading(
        fig,
        "Paired differences in balanced accuracy",
        "Positive values favor the first model. Resampling keeps all predictions for a split unit together across repeats and models.",
    )
    style(ax)
    ax.axvline(0, color=MUTED, lw=1.15, ls="--")
    labels = []
    for i, row in enumerate(diffs):
        left, right = row["contrast"].split(" - ")
        labels.append(f"{LABELS[left]} − {LABELS[right]}")
        color = BLUE if i == 0 else TEAL
        mean, low, high = [100 * row[k] for k in ("delta", "low", "high")]
        ax.plot([low, high], [i, i], color=color, lw=2.5, solid_capstyle="round")
        ax.scatter(mean, i, color=color, s=72, ec="white", lw=0.8, zorder=5)
        ax.text(
            1.05,
            i,
            f"{mean:+.2f}    [{low:+.2f}, {high:+.2f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            weight="bold" if i == 0 else "normal",
            size=11,
        )
    ax.set_ylim(len(diffs) - 0.5, -0.5)
    ax.set_yticks(range(len(diffs)), labels, color=INK)
    ax.get_yticklabels()[0].set_weight("bold")
    ax.get_yticklabels()[0].set_color(BLUE)
    ax.set_xlabel("Difference (percentage points)", labelpad=9, color=MUTED)
    ax.text(
        1.05,
        1.04,
        "Mean   [conditional 95% interval]",
        transform=ax.transAxes,
        color=INK,
        weight="bold",
    )
    save(fig, dest)


def trajectory(rows, n):
    return np.array([[r[f"pass_{i + 1}"] for i in range(n)] for r in rows])


def movement_plot(dest, base, long, history, drift):
    n, m = [d["config"]["steps"] for d in (base, long)]
    banks = ["shared", "spatial", "rank1"]
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True, figsize=(12.6, 8.2))
    fig.subplots_adjust(
        left=0.10, right=0.966, top=0.78, bottom=0.17, wspace=0.12, hspace=0.14
    )
    heading(
        fig,
        f"Dictionary updates through {m} passes on job 0",
        f"Mean squared change per atom on a log scale. Each row uses a different training half. The shaded band covers the middle 50% of all {sum(r['bank'] == 'shared' for r in history)} original fits.",
    )
    for j, (key, color) in enumerate(zip(banks, [AMBER, BLUE, TEAL])):
        group = [r for r in history if r["bank"] == key]
        low, high = np.quantile(trajectory(group, n), [0.25, 0.75], axis=0)
        axes[0, j].set_title(LABELS[key], color=color, weight="bold", pad=12)
        for fi, ax in enumerate(axes[:, j]):
            style(ax, "y")
            paired = next(r for r in drift if r["bank"] == key and r["fit"] == fi)
            values = trajectory([paired], m)[0]
            ax.set_yscale("log")
            ax.yaxis.set_minor_locator(NullLocator())
            ax.fill_between(np.arange(1, n + 1), low, high, color="#d2dce6", alpha=0.95)
            ax.axvline(n, color=MUTED, ls="--", lw=1)
            ax.plot(np.arange(1, m + 1), values, color=color, lw=1.8)
            ax.scatter(
                [n, m],
                values[[n - 1, m - 1]],
                s=42,
                color=color,
                ec="white",
                lw=0.75,
                zorder=4,
            )
            ticks = {t for t in range(10, m, 10) if min(abs(n - t), m - t) >= 5}
            ax.set_xticks(sorted(ticks | {1, n, m}))
            ax.set_xlim(0, m + 1.5)
            if not j:
                ax.set_ylabel(
                    f"Fit {fi}", labelpad=13, color=INK, weight="bold", fontsize=12
                )
            if paired["reduction"] is not None:
                ax.text(
                    0.97,
                    0.92,
                    f"{-paired['reduction']:+.1%}",
                    transform=ax.transAxes,
                    color=color,
                    ha="right",
                    va="top",
                    weight="bold",
                    size=12,
                )
    fig.text(0.53, 0.093, "Dictionary pass", color=MUTED, ha="center", fontsize=11)
    fig.text(
        0.056,
        0.032,
        f"Dots mark passes {n} and {m}. Percentages compare mean update size over the last {min(5, m)} passes of the longer run with the last {min(5, n)} of the original.",
        color=MUTED,
        size=10.5,
    )
    save(fig, dest)


def render(out, base, long, results, diffs, history, drift):
    scores_plot(out / "scores.png", base, results)
    paired_plot(out / "paired.png", diffs)
    movement_plot(out / "convergence.png", base, long, history, drift)


def step_comparison(dest, steps, models, history):
    """Paired changes for all models and extended trajectories for the main banks."""
    s, t = steps
    fig, (ax, curves) = plt.subplots(1, 2, figsize=(13, 6.9))
    fig.subplots_adjust(left=0.17, right=0.96, top=0.76, bottom=0.17, wspace=0.32)
    heading(
        fig,
        f"Across all folds   /   {s} versus {t} dictionary passes",
        f"Positive changes favor {t} passes. Bars show paired conditional 95% intervals. Shading shows the middle 50% of fits at each pass.",
    )
    style(ax)
    ax.set_title("Balanced accuracy", loc="left", pad=17, color=INK, weight="bold")
    ax.axvline(0, color=MUTED, ls="--", lw=1.15)
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.set_yticks(range(len(models)), [LABELS[r["method"]] for r in models], color=INK)
    for i, row in enumerate(models):
        mean, low, high = [
            100 * row[k] for k in ("balanced_accuracy_delta", "low", "high")
        ]
        color = {"spatial": BLUE, "rank1": TEAL}.get(row["method"], MUTED)
        ax.plot([low, high], [i, i], color=color, lw=2.4, solid_capstyle="round")
        ax.scatter(mean, i, color=color, s=56, ec="white", lw=0.7, zorder=3)
    ax.set_xlabel(f"{t} minus {s} (percentage points)", color=MUTED, labelpad=12)
    curves.set_title(
        "Mean squared change per atom", loc="left", pad=17, color=INK, weight="bold"
    )
    style(curves, "y")
    curves.axvline(s, color=MUTED, ls="--", lw=1.15)
    curves.set_yscale("log")
    curves.yaxis.set_minor_locator(NullLocator())
    curves.set_xlim(1, t)
    curves.set_xticks(
        sorted({1, s, t} | {v for v in range(10, t, 10) if min(abs(s - v), t - v) >= 5})
    )
    x = np.arange(1, t + 1)
    for key, color in (("shared", AMBER), ("spatial", BLUE), ("rank1", TEAL)):
        values = trajectory([r for r in history if r["bank"] == key], t)
        q1, med, q3 = np.quantile(np.maximum(values, 1e-10), [0.25, 0.5, 0.75], axis=0)
        curves.fill_between(x, q1, q3, color=color, alpha=0.12)
        curves.plot(x, med, label=LABELS[key], color=color, lw=2.1)
    curves.set_xlabel(f"Pass in the {t}-pass run", color=MUTED, labelpad=12)
    curves.legend(frameon=False, loc="upper right", labelcolor=INK, fontsize=9)
    fig.text(
        0.56,
        0.033,
        "Lines show medians. Values below 10⁻¹⁰ are plotted at 10⁻¹⁰.",
        color=MUTED,
        size=9,
    )
    save(fig, dest)
