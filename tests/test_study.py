import csv
import json

import numpy as np
import pytest

from iwaves.__main__ import main
from iwaves.data import blocks, cohort, schedule, selection, windows
from iwaves.report import collect, report
from scripts.analyze_benchmark import collect_runs, compare, score_runs
from scripts.analyze_fold import load_job, tables
from scripts.compare_steps import compare_runs
from scripts.fold_replay import replay


def synthetic(path, per_class=6):
    path.mkdir()
    channels = [f"E{i}-E{i + 1}" for i in range(24)]
    (path / "schema.json").write_text(
        json.dumps({"rate_hz": 200, "channels": channels})
    )
    lines = ["id,label,cov_example"]
    for i in range(3 * per_class):
        lines.append(f"r{i},{i % 3},{i % 2}")
    (path / "manifest.csv").write_text("\n".join(lines) + "\n")


def test_group_isolation(tmp_path):
    root = tmp_path / "signals"
    synthetic(root, 16)
    mapping = tmp_path / "groups.csv"
    mapping.write_text(
        "id,group\n" + "".join(f"r{i},person{i // 6}-{i % 3}\n" for i in range(48))
    )
    data = cohort(root, mapping)
    for r in range(2):
        test_groups = []
        for a, b, t in schedule(data, 4, r, 13):
            assert not set(data.groups[a]) & set(data.groups[b])
            assert not set(data.groups[t]) & set(data.groups[np.r_[a, b]])
            test_groups.extend(t)
        assert sorted(test_groups) == list(range(len(data.ids)))
    mapping.write_text("id,group\nr0,s1\n")
    with pytest.raises(ValueError):
        cohort(root, mapping)
    with pytest.raises(ValueError):
        cohort(root)


def test_no_stitching_across_gaps(tmp_path):
    start = np.array([0, 5, 10, 20, 25, 30, 35, 40, 45])
    eligible = np.ones(len(start), bool)
    eligible[4] = False
    np.testing.assert_array_equal(blocks(start, eligible), [[0, 1], [5, 6], [7, 8]])
    root = tmp_path / "input"
    synthetic(root)
    data = cohort(root, recording_only=True)
    x = np.broadcast_to(np.arange(12, dtype="f")[:, None, None], (12, 24, 1000))
    np.savez(root / "r0.npz", x=x, start_s=np.arange(12) * 5)
    chosen = selection(data, 0, 1, "reviewed", 1)
    samples = windows(data, 0, chosen, 22, 400)
    assert samples.shape == (30, 22, 400)
    np.testing.assert_array_equal(samples[2, 0], np.repeat([0, 1], 200))
    with pytest.raises(ValueError):
        selection(data, 0, 2, "reviewed", 1)


def test_end_to_end(tmp_path):
    root, out = tmp_path / "signals", tmp_path / "output"
    synthetic(root)
    rng = np.random.default_rng(11)
    for i in range(18):
        x = rng.standard_normal((12, 24, 1000), dtype=np.float32)
        np.savez(root / f"r{i}.npz", start_s=np.arange(12) * 5, x=x)
    args = [
        "--data",
        str(root),
        "--out",
        str(out),
        "--recording-only",
        "--minutes",
        "1",
        "--folds",
        "2",
        "--repeats",
        "1",
        "--device",
        "cpu",
        "--steps",
        "1",
        "--k",
        "6",
        "--batch",
        "128",
    ]
    main(["run", *args, "--job", "0"])
    job = out / "job-000"
    info, fits, metrics, _ = load_job(job)
    assert len(metrics) == 9 and all(row["n"] == 9 for row in metrics)
    assert all(row["next_estimate"] is None for row in tables(info, fits)[0])
    replay(job, root, info, fits)
    convergence, atoms, pairs = tables(info, fits)
    assert (len(convergence), len(atoms), len(pairs)) == (12, 48, 12)
    for fit in fits:
        for key in ("spatial", "rank1"):
            assert fit["support"][key].sum() == 30 * len(fit["dictionary"])
            assert np.isfinite(fit["residual"][key]).all()
    info["config"]["signals"] = "invalid"
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        replay(job, root, info, fits)
    with pytest.raises(FileNotFoundError):
        report(out)
    main(["run", *args, "--job", "1"])
    _info, y, proba = collect(out)
    assert proba.shape == (1, 18, 9, 3)
    assert len(y) == 18
    result = report(out)
    assert "coincidence - pooled" in result["differences"]
    assert len(result["metrics"]) == 9
    for m in result["metrics"].values():
        assert np.sum(m["repeats"][0]["confusion"]) == 18
    scores, folds, history, spatial = collect_runs(out, _info)
    np.testing.assert_array_equal(scores, proba)
    assert (len(folds), len(history), len(spatial)) == (18, 24, 48)
    models, _, contrasts, _ = score_runs(_info, scores)
    for row in models:
        expected = result["metrics"][row["method"]]["mean"]
        assert row["balanced_accuracy"] == pytest.approx(expected["balanced_accuracy"])
    for row in contrasts:
        expected = result["differences"][row["contrast"]]
        np.testing.assert_allclose(
            [row["low"], row["high"]], expected["conditional_95_interval"]
        )
    with pytest.raises(ValueError, match="longer"):
        compare(out, out, _info, None)
    longer = tmp_path / "longer"
    args[args.index("--out") + 1] = str(longer)
    args[args.index("--steps") + 1] = "3"
    main(["run", *args, "--job", "0"])
    _, changes, drift = compare(out, longer, _info, root)
    assert len(changes) == 9 and len(drift) == 12
    assert max(r["prefix_max_abs"] for r in drift) < 1e-7
    assert all(r["count_check_L1"] == 0 for r in drift if r["assignments"])
    assert {r["assignments"] for r in drift} == {None, 9 * 30, 9 * 30 * 24}
    baseline = (out / "summary.json").read_bytes()
    with pytest.raises(ValueError, match="incomplete studies"):
        compare_runs(out, longer)
    assert not (longer / "comparison").exists()
    main(["run", *args, "--job", "1"])
    extended = report(longer)
    compare_runs(out, longer, root, native=True)
    directory = longer / "comparison"
    assert (directory / "summary.md").is_file()
    assert (out / "summary.json").read_bytes() == baseline

    def rows(name):
        with (directory / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    assert len(rows("folds")) == 2 * 9
    assert len(rows("convergence")) == 2 * 2 * 6
    assert all(r["prefix_matches"] == "4" for r in rows("banks"))
    assigned = {
        r["bank"]: int(r["assignments"]) for r in rows("banks") if r["assignments"]
    }
    assert assigned == {
        "shared": 2 * 18 * 30 * 24,
        "spatial": 2 * 18 * 30,
        "rank1": 2 * 18 * 30,
    }
    assert len(rows("models")) == 9
    for row in rows("models"):
        name = row["method"]
        short = result["metrics"][name]["mean"]
        long = extended["metrics"][name]["mean"]
        assert float(row["balanced_accuracy_delta"]) == pytest.approx(
            long["balanced_accuracy"] - short["balanced_accuracy"]
        )
        if name in ("spectrum", "nuisance"):
            assert int(row["changed"]) == 0
            assert float(row["low"]) == float(row["high"]) == 0
    # A different numerical trajectory still allows a score comparison. Do not
    # interpret atom indices as a matched continuation for the divergent bank.
    bank = longer / "job-001" / "fit-1" / "atoms.npz"
    with np.load(bank) as z:
        arrays = dict(z)
    arrays["rank1_delta"][0] += 1
    np.savez(bank, **arrays)
    with pytest.raises(ValueError, match="Early trajectory"):
        compare(out, longer, _info, None, job=1)
    compare_runs(out, longer)
    assert "1 of 24 histories differed" in (directory / "summary.md").read_text()
    [unmatched] = [r for r in rows("convergence") if r["prefix_matches"] == "False"]
    assert unmatched["bank"] == "rank1" and not unmatched["median_direct_cosine"]
    d = out / "job-000" / "fit-0"
    with np.load(d / "index.npz") as s:
        assert not set(s["dictionary"]) & set(s["readout"])
        assert s["tokens"].shape[1:] == (30, 24)
    for name, total in [
        ("pooled", 720),
        ("localized", 720),
        ("class_banks", 2160),
        ("spatial", 30),
        ("rank1", 30),
    ]:
        with np.load(d / f"{name}.npz") as f:
            assert (f["raw"].sum(1) == total).all()
    config = out / "job-001" / "complete.json"
    broken = json.loads(config.read_text())
    broken["config"]["seed"] += 1
    config.write_text(json.dumps(broken))
    with pytest.raises(ValueError):
        report(out)
    with pytest.raises(ValueError, match="settings"):
        collect_runs(out, _info)
