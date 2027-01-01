"""Compare two complete matched studies without training or modifying the baseline."""

import argparse
import json
import os
import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from scripts.analyze_benchmark import (
    PAIRS,
    bootstrap,
    collect_runs,
    compare,
    heldout_windows,
    score_runs,
    verify_summary,
)
from scripts.analyze_fold import require, write_csv


def training_matcher(cfg):
    """Reproduce the training implementation's per-recording batches and precision."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from iwaves.waves import tokenize

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    def match(windows, atoms):
        bank = torch.as_tensor(atoms, dtype=torch.float32, device=cfg["device"])
        return np.stack(
            [
                tokenize(torch.from_numpy(x).to(cfg["device"]), bank, cfg["batch"])[0]
                for x in windows
            ]
        )

    return match


def paired_scores(info, short, long, summaries):
    """Use identical whole-unit draws across models, durations and repeats."""
    methods = info["methods"]
    y = np.asarray(info["y"])
    a, b = short.argmax(-1), long.argmax(-1)
    ca, cb = a == y[None, :, None], b == y[None, :, None]
    draws = bootstrap(cb.astype(float) - ca, y, info["groups"], info["config"]["seed"])
    by_method = [{r["method"]: r for r in s[0]} for s in summaries]
    models = []
    for i, name in enumerate(methods):
        x, z = [rows[name] for rows in by_method]
        lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
        row = {
            "method": name,
            "low": lo,
            "high": hi,
            "changed": int((a[:, :, i] != b[:, :, i]).sum()),
            "gained": int((cb[:, :, i] & ~ca[:, :, i]).sum()),
            "lost": int((ca[:, :, i] & ~cb[:, :, i]).sum()),
        }
        for key in (
            "balanced_accuracy",
            "macro_f1",
            "accuracy",
            *(f"recall_{c}" for c in info["classes"]),
            *(f"repeat_{j + 1}" for j in range(len(a))),
        ):
            row[f"{key}_short"] = x[key]
            row[f"{key}_long"] = z[key]
            row[f"{key}_delta"] = z[key] - x[key]
        models.append(row)

    contrasts = []
    for (left, right), x, z in zip(PAIRS, summaries[0][2], summaries[1][2]):
        delta = draws[:, methods.index(left)] - draws[:, methods.index(right)]
        lo, hi = np.quantile(delta, [0.025, 0.975])
        contrasts.append(
            {
                "contrast": x["contrast"],
                "short": x["delta"],
                "short_low": x["low"],
                "short_high": x["high"],
                "long": z["delta"],
                "long_low": z["low"],
                "long_high": z["high"],
                "delta": z["delta"] - x["delta"],
                "low": lo,
                "high": hi,
            }
        )
    return sorted(models, key=lambda r: -r["balanced_accuracy_long"]), contrasts


def summarize_banks(history):
    rows = []
    for key in dict.fromkeys(r["bank"] for r in history):
        bank = [r for r in history if r["bank"] == key]
        reductions = [r["reduction"] for r in bank if r["reduction"] is not None]
        verified = [r for r in bank if r["assignments"]]
        total = sum(r["assignments"] for r in verified)
        changed = sum(r["changed"] for r in verified)
        row = {
            "bank": key,
            "fits": len(bank),
            "prefix_matches": sum(r["prefix_matches"] for r in bank),
            "smaller_updates": sum(r["mean_long"] < r["mean_short"] for r in bank),
            "median_reduction": np.median(reductions) if reductions else None,
            "verified_fits": len(verified),
            "assignments": total or None,
            "changed": changed if total else None,
            "assignment_rate": changed / total if total else None,
        }
        for endpoint in ("short", "long"):
            values = [r[f"mean_{endpoint}"] for r in bank]
            for label, v in zip(
                ("q25", "median", "q75"), np.quantile(values, [0.25, 0.5, 0.75])
            ):
                row[f"{label}_{endpoint}"] = v
        rows.append(row)
    return rows


def report_text(info, steps, models, contrasts, banks, timing, warnings):
    cfg = info["config"]
    s, t = steps
    n = len(info["ids"])
    scope = "Recording-only splits" if cfg["recording_only"] else "Grouped splits"
    lines = [
        f"# {s} versus {t} dictionary passes",
        "",
        (
            f"{scope} · {n} recordings · {cfg['folds']} folds per repeat · {cfg['repeats']} total repeats · "
            f"{cfg['channels']} channels at 200 Hz"
        ),
        "",
        *(line for msg in warnings for line in (f"**Warning.** {msg}", "")),
        "## Recording classification",
        "",
        (
            "Balanced accuracy pools all held-out predictions within each repeat and averages the repeat scores. "
            f"Changes are {t} minus {s} in percentage points. Intervals use 5,000 paired bootstrap draws of whole split units, "
            "keeping all repeats and methods together. They exclude retraining variability."
        ),
        "",
        f"| Model | {s} | {t} | Change | Conditional 95% interval | Labels changed / {n * cfg['repeats']} |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in models:
        lines.append(
            f"| {r['method']} | {r['balanced_accuracy_short']:.2%} | {r['balanced_accuracy_long']:.2%} | "
            f"{100 * r['balanced_accuracy_delta']:+.2f} | [{100 * r['low']:+.2f}, {100 * r['high']:+.2f}] | {r['changed']} |"
        )
    primary = contrasts[0]
    lines.extend(
        [
            "",
            (
                f"The primary contrast, coincidence minus pooled counts, was {100 * primary['short']:+.2f} points at {s} passes "
                f"and {100 * primary['long']:+.2f} at {t}. The change was {100 * primary['delta']:+.2f} points "
                f"(conditional 95% interval {100 * primary['low']:+.2f} to {100 * primary['high']:+.2f})."
            ),
            "",
            f"## Macro F1 and recall at {s} → {t} passes",
            "",
            "| Model | Macro F1 | "
            + " | ".join(c.capitalize() for c in info["classes"])
            + " |",
            "|---|" + "---:|" * (len(info["classes"]) + 1),
        ]
    )
    for r in models:
        keys = ["macro_f1", *(f"recall_{c}" for c in info["classes"])]
        lines.append(
            f"| {r['method']} | "
            + " | ".join(f"{r[k + '_short']:.2%} → {r[k + '_long']:.2%}" for k in keys)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Dictionary movement",
            "",
            (
                f"Mean squared change per atom is averaged over passes {max(1, s - 4)}–{s} and {max(1, t - 4)}–{t} for each fit. "
                "The table gives medians across fits and the median within-fit reduction where the original mean is positive. "
                "Small updates alone cannot establish convergence."
            ),
            "",
            f"| Dictionary | Median at {s} | Median at {t} | Reduction | Smaller updates | Matching histories through {s} |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    names = {f"class{i}": c for i, c in enumerate(info["classes"])}
    for r in banks:
        reduction = r["median_reduction"]
        label = f"{reduction:.1%}" if reduction is not None else "–"
        lines.append(
            f"| {names.get(r['bank'], r['bank'])} | {r['median_short']:.3g} | {r['median_long']:.3g} | "
            f"{label} | {r['smaller_updates']}/{r['fits']} | {r['prefix_matches']}/{r['fits']} |"
        )
    lines.extend(
        [
            "",
            "## Held-out assignments",
            "",
            (
                "A switch means a different atom won for the same window, ignoring lag. "
                "Shared tokens count each channel separately. Spatial and rank-one tokens count whole windows. "
                "Counts include both fits and all repeats. Only verified assignments are included."
            ),
            "",
        ]
    )
    for row in banks:
        if row["assignments"]:
            lines.append(
                f"- {row['bank']} changed {row['changed']:,} of {row['assignments']:,} "
                f"assignments ({row['assignment_rate']:.2%}) across {row['verified_fits']}/{row['fits']} fits."
            )
    times = [sum(r[k] for r in timing) for k in ("seconds_short", "seconds_long")]
    lines += [
        "",
        f"Total recorded job time was {times[0]:.1f} s at {s} passes and {times[1]:.1f} s at {t}, excluding queue time.",
        "",
        "[Models](models.csv) · [Contrasts](contrasts.csv) · [By repeat](repeats.csv) · [By fold](folds.csv) · [Confusion](confusion.csv) · [Banks](banks.csv) · [Fit histories](convergence.csv) · [Timing](timing.csv)",
        "",
    ]
    return "\n".join(lines)


def compare_runs(run, extended, data=None, *, native=False):
    require(not native or data is not None, "Provide --data for native replay")
    run, extended = run.resolve(), extended.resolve()
    dest = extended / "comparison"
    require(
        run != extended
        and not dest.is_symlink()
        and not dest.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
        "Use distinct studies and a private comparison directory outside the checkout",
    )
    roots = (run, extended)
    base, long = [
        json.loads((p / "job-000" / "complete.json").read_text()) for p in roots
    ]
    cfg = base["config"]
    steps = cfg["steps"], long["config"]["steps"]
    require(
        steps[1] > steps[0] and long["config"] == dict(cfg, steps=steps[1]),
        "Only the pass count may change between studies",
    )
    total = cfg["folds"] * cfg["repeats"]
    missing = [
        str(root / f"job-{j:03}")
        for root in roots
        for j in range(total)
        if not (root / f"job-{j:03}" / "complete.json").is_file()
    ]
    require(
        not missing,
        f"Cannot compare incomplete studies. Missing jobs: {', '.join(missing)}",
    )
    scores, summaries = [], []
    for path, info in zip(roots, [base, long]):
        p = collect_runs(path, info)[0]
        result = score_runs(info, p)
        verify_summary(path, info, result[0], result[2])
        scores.append(p)
        summaries.append(result)

    signals, matcher = None, None
    if data is not None:
        print(
            "Verifying sampled signals for held-out assignment comparisons", flush=True
        )
        ids = base["ids"]
        signals = dict(zip(ids, heldout_windows(run / "job-000", base, data, ids)))
        if native:
            matcher = training_matcher(cfg)
    folds, drift, timing = [], [], []
    for j in range(total):
        repeat, fold = divmod(j, cfg["folds"])
        key = {"job": j, "repeat": repeat + 1, "fold": fold + 1}
        meta, changes, history = compare(
            run, extended, base, signals, job=j, strict_prefix=False, matcher=matcher
        )
        original = json.loads((run / f"job-{j:03}" / "complete.json").read_text())
        timing.append(
            dict(
                **key,
                seconds_short=original["total_s"],
                seconds_long=meta["total_s"],
                device_short=original["device"],
                device_long=meta["device"],
            )
        )
        folds.extend(
            dict(
                **key,
                **row,
                ba_delta=row["ba_long"] - row["ba_short"],
                f1_delta=row["f1_long"] - row["f1_short"],
            )
            for row in changes
        )
        drift.extend(dict(**key, **row) for row in history)

    models, contrasts = paired_scores(base, *scores, summaries)
    banks = summarize_banks(drift)
    warnings = []
    failed_counts = sum(bool(r["count_check_L1"]) for r in drift)
    if failed_counts:
        warnings.append(
            f"{failed_counts} replayed banks differed from saved held-out counts. "
            "Their assignment changes are omitted. Check count_check_L1 in convergence.csv."
        )
    unmatched = sum(not r["prefix_matches"] for r in drift)
    if unmatched:
        warnings.append(
            f"{unmatched} of {len(drift)} histories differed before the original stopping point. "
            "Inspect convergence.csv before attributing differences to extra passes. "
            "Index-based comparisons are omitted for those banks."
        )
    if any(r["device_short"] != r["device_long"] for r in timing):
        warnings.append(
            "The device changed for at least one job. Check timing.csv before comparing runtimes."
        )
    controls = [
        r["method"]
        for r in models
        if r["method"] in ("spectrum", "nuisance") and r["changed"]
    ]
    if controls:
        warnings.append(
            f"Predictions changed for pass-independent controls ({', '.join(controls)}). Check reproducibility."
        )
    text = report_text(base, steps, models, contrasts, banks, timing, warnings)
    dest.mkdir(mode=0o700, exist_ok=True)
    # Replace only generated files, with the report published last.
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for name, rows in (
            ("models", models),
            ("contrasts", contrasts),
            ("banks", banks),
            ("folds", folds),
            ("convergence", drift),
            ("timing", timing),
        ):
            write_csv(stage / f"{name}.csv", rows)
        for name, idx in (("repeats", 1), ("confusion", 3)):
            write_csv(
                stage / f"{name}.csv",
                [
                    dict(steps=count, **row)
                    for count, result in zip(steps, summaries)
                    for row in result[idx]
                ],
            )
        if find_spec("matplotlib") is not None:
            from scripts.benchmark_plots import step_comparison

            step_comparison(stage / "comparison.png", steps, models, drift)
            text += "\n![Paired performance and dictionary updates](comparison.png)\n"
        for path in stage.iterdir():
            path.replace(dest / path.name)
        (stage / "summary.md").write_text(text, encoding="utf-8")
        (stage / "summary.md").replace(dest / "summary.md")
    print(text)
    print("Paired report", dest / "summary.md")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="Completed original study"
    )
    parser.add_argument(
        "--extended", type=Path, required=True, help="Completed longer study"
    )
    parser.add_argument(
        "--data", type=Path, help="Optionally replay multichannel assignments on CPU"
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="With --data, use the training matcher on the original device instead of CPU FFT",
    )
    compare_runs(**vars(parser.parse_args()))
