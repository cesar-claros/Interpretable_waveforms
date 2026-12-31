"""Check fold selection, matching settings, recovery and update diagnostics."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from iwaves.__main__ import arguments
from scripts import finish_benchmark as launcher


def settings():
    return vars(
        arguments(
            [
                "run",
                "--data",
                "input",
                "--out",
                "output",
                "--job",
                "0",
                "--recording-only",
                "--uniform-dictionary",
                "--window-zscore",
                "--channels",
                "22",
                "--mask",
                "loud",
                "--seed",
                "820",
                "--atom-ms",
                "500",
                "--batch",
                "128",
            ]
        )
    )


def test_inherit_parameters():
    cfg = settings()
    for job, steps in ((1, 15), (14, 15), (0, 50)):
        argv = launcher.job_args(cfg, None, steps, job)
        actual = arguments(["run", "--data", "input", "--out", "output", *argv])
        assert vars(actual) == dict(cfg, job=job, steps=steps)


def test_schedule_keeps_long_run_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "find_spec", lambda name: None)
    root = tmp_path / "baseline"
    (root / "job-000").mkdir(parents=True)
    cfg = settings()
    for k in ["data", "out"]:
        cfg.pop(k)
    (root / "job-000" / "complete.json").write_text(json.dumps({"config": cfg}))
    calls = []
    monkeypatch.setattr(launcher, "cohort", lambda *a: object())
    monkeypatch.setattr(launcher, "check_inputs", lambda *a, **k: None)
    monkeypatch.setattr(launcher, "checked_job", lambda *a: [])
    monkeypatch.setattr(
        launcher,
        "schedule",
        lambda data, folds, repeat, seed: range(repeat * folds, (repeat + 1) * folds),
    )
    monkeypatch.setattr(
        launcher,
        "run_one",
        lambda data, dest, groups, base, j, s, split: calls.append((dest, j, s, split)),
    )
    monkeypatch.setattr(
        launcher, "report", lambda path: calls.append(("summary", path))
    )
    monkeypatch.setattr(
        launcher,
        "compare_histories",
        lambda short, long, path: calls.append(("comparison", path)),
    )
    launcher.finish(tmp_path, root, dry_run=True)
    assert calls == []
    launcher.finish(tmp_path, root)
    extended = tmp_path / "baseline-50steps"
    assert calls == [(root, j, 15, j) for j in range(1, 15)] + [
        ("summary", root),
        (extended, 0, 50, 0),
        ("comparison", extended),
    ]
    (root / "job-003").mkdir()
    calls.clear()
    with pytest.raises(ValueError, match="Incomplete"):
        launcher.finish(tmp_path, root)
    assert calls == []


def test_staging_and_resume(tmp_path, monkeypatch):
    cfg = settings()
    data = SimpleNamespace(root=tmp_path)
    root = tmp_path / "out"
    args = (data, root, None, {"config": cfg}, 1, 15, None)
    attempts = []

    def worker(cmd, **kwargs):
        attempts.append(cmd)
        stage = Path(cmd[cmd.index("--out") + 1]) / "job-001"
        stage.mkdir()
        (stage / "sample").write_text("example")
        return subprocess.CompletedProcess(cmd, 1 if len(attempts) == 1 else 0)

    monkeypatch.setattr(launcher.subprocess, "run", worker)
    monkeypatch.setattr(
        launcher, "checked_job", lambda path, *a: (path / "sample").read_text()
    )
    with pytest.raises(RuntimeError, match="job-001"):
        launcher.run_one(*args)
    assert not (root / "job-001").exists()
    assert launcher.run_one(*args) == "example"
    assert launcher.run_one(*args) == "example"
    assert len(attempts) == 2


def test_history_prefix_mismatch(tmp_path, capsys):
    x = np.arange(1.0, 16)
    y = np.arange(1.0, 51)
    y[4] += 1
    rows = launcher.compare_histories(
        [{"delta": {"spatial": x, "rank1": x}}],
        [{"delta": {"spatial": y, "rank1": np.arange(1.0, 51)}}],
        tmp_path,
    )
    assert not rows[0]["prefix_matches"] and rows[1]["prefix_matches"]
    assert rows[0]["max_prefix_abs_diff"] == 1
    assert rows[0]["repeat_last5_mean"] == 48
    assert "WARNING" in capsys.readouterr().err
