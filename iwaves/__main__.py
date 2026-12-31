"""One job per repeat and outer fold. All artifacts are private."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn

from .data import cohort, schedule, selection, windows


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("report").add_argument("--out", type=Path, required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True)
    mode = common.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--recording-only", action="store_true", help="Exploratory splits"
    )
    mode.add_argument("--groups", type=Path, help="Verified id,group CSV")
    common.add_argument("--seed", type=int, default=421)
    common.add_argument("--folds", type=int, default=5)
    common.add_argument("--repeats", type=int, default=3)
    common.add_argument("--minutes", type=int, default=10)
    common.add_argument(
        "--mask", choices=["reviewed", "loud", "procedure"], default="reviewed"
    )
    commands.add_parser("plan", parents=[common])
    run = commands.add_parser("run", parents=[common])
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--job", type=int, required=True)
    run.add_argument("--channels", type=int, default=24, choices=[22, 24])
    run.add_argument("--atom-ms", type=int, default=1000, choices=[500, 1000])
    run.add_argument("--k", type=int, default=24, help="Total atoms, divisible by 3")
    run.add_argument("--steps", type=int, default=15)
    run.add_argument("--batch", type=int, default=512)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run.add_argument(
        "--uniform-dictionary", action="store_true", help="Label-blind shared banks"
    )
    run.add_argument(
        "--window-zscore", action="store_true", help="Gain-stripping sensitivity"
    )
    cfg = parser.parse_args(argv)
    if (
        cfg.cmd != "report"
        and min(cfg.minutes, cfg.folds - 1, cfg.repeats, cfg.seed + 1) < 1
    ):
        parser.error("Invalid split or sampling settings")
    if cfg.cmd == "run":
        if not 0 <= cfg.job < cfg.folds * cfg.repeats:
            parser.error("Job outside array")
        if min(cfg.k, cfg.steps, cfg.batch) < 1 or cfg.k % 3:
            parser.error("Require positive parameters and K divisible by three")
    return cfg


def run(cfg, data, choices, splits):
    import torch

    from .model import direction

    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a small smoke test.")
    if json.loads((cfg.data / "schema.json").read_text()).get("preview"):
        raise ValueError(
            "A preview contains no signals. Use a full export for training."
        )
    if cfg.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Keep results outside the source checkout")
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.cuda.get_device_name() if cfg.device == "cuda" else "cpu"
    path = cfg.out / f"job-{cfg.job:03}"
    path.mkdir(parents=True, exist_ok=False)
    begin = perf_counter()
    width = cfg.atom_ms * 200 // 1000 * 2
    signals = np.empty(
        (len(data.ids), cfg.minutes * 60 * 200 // width, cfg.channels, width),
        np.float32,
    )
    for i, choice in enumerate(choices):
        signals[i] = windows(data, i, choice, cfg.channels, width)
    if cfg.window_zscore:
        signals -= signals.mean(-1, keepdims=True)
        signals /= signals.std(-1, keepdims=True).clip(min=1e-6)
    starts = np.stack([c[1] for c in choices])
    config = {
        k: v
        for k, v in vars(cfg).items()
        if k not in ("job", "data", "groups", "out", "cmd")
    }
    config.update(
        manifest=data.fingerprint,
        starts=hashlib.sha256(starts.tobytes()).hexdigest(),
        signals=hashlib.sha256(memoryview(signals)).hexdigest(),
        channels_used=data.channels[: cfg.channels],
        covariates=data.names,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        source=hashlib.sha256(
            b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
        ).hexdigest(),
    )
    np.savez(path / "times.npz", ids=data.ids, block_start_s=starts)
    a, b, test = splits[cfg.job]
    estimates, timings = [], []
    for j, (train, readout) in enumerate(((a, b), (b, a))):
        probabilities, timing = direction(
            data,
            signals,
            train,
            readout,
            test,
            cfg,
            cfg.seed + cfg.job * 100 + j * 30,
            path / f"fit-{j}",
        )
        estimates.append(probabilities)
        timings.append(timing)
    names = sorted(estimates[0])
    proba = np.stack(
        [(estimates[0][name] + estimates[1][name]) / 2 for name in names], axis=1
    )
    np.savez(path / "predictions.npz", indices=test, proba=proba)
    classes, y = np.unique(data.labels, return_inverse=True)
    group_idx = np.unique(data.groups, return_inverse=True)[1]
    meta = {
        "config": config,
        "job": cfg.job,
        "device": device,
        "ids": data.ids.tolist(),
        "classes": classes.tolist(),
        "groups": group_idx.tolist(),
        "y": y.tolist(),
        "methods": names,
        "time_s": timings,
        "total_s": perf_counter() - begin,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated()
        if cfg.device == "cuda"
        else 0,
    }
    (path / "complete.json").write_text(json.dumps(meta, indent=2))
    print(f"Job {cfg.job} complete on {device} in {meta['total_s']:.1f} s")


def main(argv=None):
    cfg = arguments(argv)
    if cfg.cmd == "report":
        from .report import report

        results = report(cfg.out)
        print("Class order", results["classes"])
        for name, metrics in results["metrics"].items():
            print(name, metrics["mean"])
        print(results["differences"])
        return
    data = cohort(cfg.data, cfg.groups, cfg.recording_only)
    if cfg.recording_only:
        print(
            "Exploratory recording splits. Patient independence is unverified.",
            file=sys.stderr,
        )
    splits = [
        s for r in range(cfg.repeats) for s in schedule(data, cfg.folds, r, cfg.seed)
    ]
    choices = [
        selection(data, i, cfg.minutes, cfg.mask, cfg.seed)
        for i in range(len(data.ids))
    ]
    if cfg.cmd == "plan":
        print(
            "Recordings",
            dict(Counter(data.labels)),
            "split units",
            len(set(data.groups)),
        )
        print(
            "Available 10 s blocks, minimum per recording",
            min(c[3] for c in choices),
            "selected per recording",
            cfg.minutes * 6,
        )
        for job, (a, b, t) in enumerate(splits):
            print(
                f"Job {job} | A {len(a)} | B {len(b)} | test {dict(Counter(data.labels[t]))}"
            )
    else:
        run(cfg, data, choices, splits)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
