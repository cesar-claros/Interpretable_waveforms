"""Private bridge from the existing 24-channel preprocessing environment.

Run in the preprocessing environment with its modules on PYTHONPATH. A preview
only exports indices for the split/sampling checks. A full export rechecks the
source digests, preprocessing revision, labels and every accepted interval.
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np
import polars as pl

ID = "recording_id"
COLS = ["start_s", "technical", "reviewed_exclusion", "keep_window", "flag24"]


def table(path):
    rows = pl.read_csv(path, schema_overrides={ID: pl.String}).to_dicts()
    by_key = {r[ID]: r for r in rows}
    if len(by_key) != len(rows):
        raise ValueError("Repeated recording")
    return by_key


def index(raw, audit, rows):
    import preprocess as pp

    if (
        list(pp.PAIRS) != audit["channels"]
        or pp.RATE != 200
        or pp.GUARD != audit["guard_s"]
    ):
        raise ValueError("Montage, rate or guard mismatch")
    for name, expected in audit["code_sha256"].items():
        path = Path(pp.measures.__file__) if name == "measures.py" else pp.HERE / name
        if pp.file_hash(path) != expected:
            raise ValueError(f"Preprocessing changed since review in {name}")
    recordings, _, cohort = pp.inventory(raw)
    labels = dict(cohort.filter("primary").select(ID, "group").iter_rows())
    if labels != {key: row["group"] for key, row in rows.items()}:
        raise ValueError("Cohort changed since review")
    return {r.rid: r for r in recordings}


def signal(record, row, qc):
    import preprocess as pp

    if record.digest != row["sha256"]:
        raise ValueError("Recording digest mismatch")
    data = pp.prepare(record)
    if not data.qc.select(COLS).equals(qc.select(COLS)):
        raise ValueError("Reviewed exclusion or time grid mismatch")
    return data.kept_windows.astype(np.float32, copy=False)


def export(args):
    audit = json.loads((args.audit / "run.json").read_text())
    if (
        audit["rate_hz"] != 200
        or audit["resampled"]
        or audit["window_samples"] != 1000
        or len(audit["channels"]) != 24
        or audit["guard_s"] != 2
    ):
        raise ValueError("Expected native 200 Hz, 24 channels with reviewed 5 s tiles")
    rows = table(args.audit / "recordings.csv")
    qc = pl.read_parquet(args.audit / "windows.parquet")
    if set(rows) != set(qc[ID]) or qc["keep_window"].sum() != audit["retained_windows"]:
        raise ValueError("Coverage mismatch")
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Keep private artifacts outside the source checkout")
    if args.raw and args.out.resolve().is_relative_to(args.raw.resolve()):
        raise ValueError("Use an output directory outside the raw data")
    records = index(args.raw, audit, rows) if args.raw else None
    if args.eda:
        covars = table(args.eda / "recordings.csv")
        seconds = pl.read_parquet(
            args.eda / "seconds.parquet", columns=[ID, "start_s", "hv", "photo_proxy"]
        )
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    manifest = []
    for key, row in sorted(rows.items()):
        if not re.fullmatch("[a-zA-Z0-9_-]+", key):
            raise ValueError("Invalid key")
        q = qc.filter(pl.col(ID) == key).sort("start_s")
        kept = q.filter("keep_window")
        if (
            len(kept) != row["candidates"]
            or kept["technical"].any()
            or kept["reviewed_exclusion"].any()
        ):
            raise ValueError("Invalid review mask")
        start = kept["start_s"].to_numpy()
        payload = {"start_s": start, "loud": kept["flag24"].fill_null(False).to_numpy()}
        entry = {"id": key, "label": row["group"]}
        if args.eda:
            cov = covars[key]
            events = seconds.filter(pl.col(ID) == key).sort("start_s")
            if (
                cov["seconds"] != row["seconds"]
                or cov["group"] != row["group"]
                or not np.array_equal(
                    events["start_s"].to_numpy(), np.arange(row["seconds"])
                )
                or cov["sex"] not in ("Male", "Female")
            ):
                raise ValueError("Inconsistent EDA covariates")
            during = (events["hv"] | events["photo_proxy"]).to_numpy()
            payload["procedure"] = during[start[:, None] + np.arange(5)].any(1)
            entry.update(
                cov_female=int(cov["sex"] == "Female"),
                cov_duration=cov["seconds"],
                cov_hv=cov["hv_s"],
                cov_light_proxy=cov["photo_proxy_s"],
                cov_asleep_marker=int(cov["asleep"] > 0),
            )
        if records is not None:
            payload["x"] = signal(records[key], row, q)
        np.savez(args.out / f"{key}.npz", **payload)
        manifest.append(entry)
    schema = {k: audit[k] for k in ("channels", "rate_hz", "code_sha256")}
    schema["preview"] = records is None
    (args.out / "schema.json").write_text(json.dumps(schema, indent=2))
    with (args.out / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(
        f"Exported {len(rows)} recordings, {audit['retained_windows']} tiles, preview={records is None}"
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument(
        "--eda", type=Path, help="Optional marker and nuisance covariates"
    )
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path)
    source.add_argument("--preview", action="store_true", help="Indices only, for plan")
    export(parser.parse_args())
