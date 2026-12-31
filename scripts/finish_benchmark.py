"""Finish the original folds, then repeat job zero from scratch for 50 passes."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version

from iwaves.data import cohort, schedule, selection, windows
from iwaves.report import report
from scripts.analyze_fold import load_job, require

REPO = Path(__file__).resolve().parents[1]
LONG_STEPS = 50
SCALARS = (
    "seed",
    "folds",
    "repeats",
    "minutes",
    "mask",
    "channels",
    "atom_ms",
    "k",
    "batch",
    "device",
)
FLAGS = ("recording_only", "uniform_dictionary", "window_zscore")


def job_args(cfg, groups, steps, job):
    """Forward every training option from the original job, including split mode."""
    args = ["--job", str(job), "--steps", str(steps)]
    for key in SCALARS:
        args.extend(["--" + key.replace("_", "-"), str(cfg[key])])
    args.extend("--" + key.replace("_", "-") for key in FLAGS if cfg[key])
    if groups is not None:
        args.extend(["--groups", str(groups)])
    return args


def check_inputs(data, base, *, dry_run):
    cfg = base["config"]
    source = hashlib.sha256(
        b"".join(p.read_bytes() for p in sorted((REPO / "iwaves").glob("*.py")))
    )
    require(source.hexdigest() == cfg["source"], "Training source differs from job 0")
    require(
        data.fingerprint == cfg["manifest"] and data.ids.tolist() == base["ids"],
        "Manifest, schema or grouping changed since job 0",
    )
    require(
        all((data.root / f"{key}.npz").is_file() for key in data.ids),
        "Missing input archive",
    )
    if dry_run:
        return
    import torch

    versions = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "sklearn": sklearn_version,
    }
    for key, version in versions.items():
        require(
            version == cfg[key],
            f"Use the job 0 environment. Expected {key} {cfg[key]}, found {version}",
        )
    if cfg["device"] == "cuda":
        require(
            torch.cuda.is_available(),
            "No CUDA device. Check the allocation and container --nv.",
        )
        print("Allocated GPU", torch.cuda.get_device_name(0))
    # Rebuild the input hashes in recording order while keeping one file in RAM.
    times, signal = [], hashlib.sha256()
    for i in range(len(data.ids)):
        chosen = selection(data, i, cfg["minutes"], cfg["mask"], cfg["seed"])
        times.append(chosen[1])
        x = windows(data, i, chosen, cfg["channels"], cfg["atom_ms"] * 200 // 1000 * 2)
        if cfg["window_zscore"]:
            x -= x.mean(-1, keepdims=True)
            x /= x.std(-1, keepdims=True).clip(min=1e-6)
        signal.update(memoryview(x))
    require(
        hashlib.sha256(np.stack(times).tobytes()).hexdigest() == cfg["starts"]
        and signal.hexdigest() == cfg["signals"],
        "Input signals or selected times differ from job 0",
    )


def checked_job(path, base, job, steps, split):
    """Require matching metadata, probabilities, role ordering and dictionary histories."""
    meta, fits, _, _ = load_job(path)
    require(
        meta["job"] == job and meta["config"] == dict(base["config"], steps=steps),
        f"Configuration mismatch in {path}",
    )
    require(
        all(meta[k] == base[k] for k in ("ids", "classes", "y", "groups", "methods")),
        f"Cohort or model order mismatch in {path}",
    )
    if split is not None:
        a, b, t = split
        ids = np.asarray(base["ids"])
        for fit, (left, right) in zip(fits, ((a, b), (b, a))):
            for key, indexes in [("dictionary", left), ("readout", right), ("test", t)]:
                require(
                    fit[key] == ids[indexes].tolist(),
                    f"Unexpected {key} split in {path}",
                )
    return fits


def run_one(data, root, groups, base, job, steps, split):
    """Stage privately so an interrupted run cannot become a completed fold."""
    name = f"job-{job:03}"
    dest = root / name
    if dest.exists():
        print(f"Reusing verified {name} in {root.name}")
        return checked_job(dest, base, job, steps, split)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    logs = root / "logs"
    logs.mkdir(mode=0o700, exist_ok=True)
    log = logs / f"{name}.log"
    args = job_args(base["config"], groups, steps, job)
    print(f"Running {name} for {steps} passes. Log: {log}", flush=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as tmp:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "iwaves",
            "run",
            "--data",
            str(data.root),
            "--out",
            tmp,
            *args,
        ]
        with log.open("a") as f:
            result = subprocess.run(
                cmd, check=False, cwd=REPO, stdout=f, stderr=subprocess.STDOUT
            )
        if result.returncode:
            raise RuntimeError(f"{name} exited with {result.returncode}. See {log}")
        staged = Path(tmp) / name
        fits = checked_job(staged, base, job, steps, split)
        staged.rename(dest)
    print(f"Validated {dest.name} in {root.name}")
    return fits


def compare_histories(short, long, output):
    """Compare recorded update sizes and flag divergence in the common prefix."""
    rows = []
    for fi, (a, b) in enumerate(zip(short, long)):
        for key, x in a["delta"].items():
            y = b["delta"][key]
            prefix = y[: len(x)]
            rows.append(
                dict(
                    fit=fi,
                    bank=key,
                    baseline_steps=len(x),
                    repeat_steps=len(y),
                    prefix_matches=bool(np.allclose(prefix, x, rtol=1e-5, atol=1e-7)),
                    max_prefix_abs_diff=float(np.abs(prefix - x).max()),
                    original_final=float(x[-1]),
                    repeat_at_baseline=float(prefix[-1]),
                    repeat_final=float(y[-1]),
                    baseline_last5_mean=float(x[-5:].mean()),
                    repeat_last5_mean=float(y[-5:].mean()),
                    repeat_min_pass=int(y.argmin() + 1),
                    **{f"pass_{i + 1}": float(v) for i, v in enumerate(y)},
                )
            )
    with (output / "convergence.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not all(r["prefix_matches"] for r in rows):
        print(
            "WARNING: some early updates differ. Inspect prefix_matches before attributing changes to extra passes.",
            file=sys.stderr,
        )
    else:
        print(
            "All fits and banks reproduced the original update curves within tolerance."
        )
    for row in rows:
        if row["bank"] in ("spatial", "rank1"):
            print(
                f"Fit {row['fit']} {row['bank']} | mean of final five updates "
                f"{row['baseline_last5_mean']:.6g} -> {row['repeat_last5_mean']:.6g}"
            )
    return rows


def finish(data_dir, root, groups=None, dry_run=False):
    root = root.resolve()
    long = root.with_name(root.name + "-50steps")
    require(
        not root.is_relative_to(REPO) and not long.resolve().is_relative_to(REPO),
        "Keep run directories outside the checkout",
    )
    require(long.resolve() != root, "The long and original runs must be separate")
    initial = root / "job-000"
    base = json.loads((initial / "complete.json").read_text())
    cfg = base["config"]
    steps = cfg["steps"]
    require(0 < steps < LONG_STEPS, "Expected job 0 with fewer than 50 passes")
    groups = groups.resolve() if groups is not None else None
    data = cohort(data_dir.resolve(), groups, cfg["recording_only"])
    total = cfg["folds"] * cfg["repeats"]
    print(
        f"Original jobs 0–{total - 1} | {steps} passes | {cfg['channels']} channels | seed {cfg['seed']}"
    )
    print(f"Separate job 0 | {LONG_STEPS} passes | {long}")
    check_inputs(data, base, dry_run=dry_run)
    splits = (
        [None] * total
        if dry_run
        else [
            split
            for repeat in range(cfg["repeats"])
            for split in schedule(data, cfg["folds"], repeat, cfg["seed"])
        ]
    )
    short = checked_job(initial, base, 0, steps, splits[0])
    plan = [(root, j, steps) for j in range(1, total)] + [(long, 0, LONG_STEPS)]
    for dest, j, count in plan:
        path = dest / f"job-{j:03}"
        if path.exists():
            require(
                (path / "complete.json").is_file(),
                f"Incomplete {path}. Preserve it elsewhere before retrying.",
            )
            checked_job(path, base, j, count, splits[j])
        if dry_run:
            print("Reuse" if path.exists() else "Run", path.name, "passes", count)
    if dry_run:
        print(
            "Plan only. Runtime, split regeneration and signal checks run inside the training container."
        )
        return
    for dest, j, count in plan[:-1]:
        run_one(data, dest, groups, base, j, count, splits[j])
    report(root)
    print("Original benchmark summary", root / "summary.json")
    extended = run_one(data, long, groups, base, 0, LONG_STEPS, splits[0])
    compare_histories(short, extended, long)
    print("Convergence comparison", long / "convergence.csv")
    if find_spec("matplotlib") is not None:
        from scripts.fold_figures import convergence_plot

        meta = json.loads((long / "job-000" / "complete.json").read_text())
        convergence_plot(long / "convergence.png", meta, extended)
        print("Extended histories", long / "convergence.png")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Existing original run containing job-000",
    )
    parser.add_argument(
        "--groups", type=Path, help="Only for an original patient-grouped run"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check saved inputs and list jobs without computing fits",
    )
    args = parser.parse_args()
    finish(args.data, args.out, args.groups, args.dry_run)
