"""PTB-XL 1.0.1: download, checksum check, the device cohorts and the three-site cohort of the paper.

The audited records are the 20,056 PTB-XL ECGs from the site-0 device pair
(CS100 3, CS-12 E) and the two external sites. The task label is "NORM present
in scp_codes"; outer folds are ``(strat_fold - 1) % 5``, so a patient never
spans two folds.

Usage:
    python paper_examples/ptbxl_data.py download DATA_DIR   # 1.8 GB zip from PhysioNet
    python paper_examples/ptbxl_data.py check DATA_DIR      # SHA-256 of every file the examples read
"""

from __future__ import annotations

import ast
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import CACHE, fetch, verify_sums

ZIP_URL = ("https://physionet.org/static/published-projects/ptb-xl/"
           "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1.zip")
SUMS_URL = "https://physionet.org/files/ptb-xl/1.0.1/SHA256SUMS.txt"

PRIMARY_SITE, PRIMARY_DEVICES, POSITIVE_DEVICE = 0, ("CS100 3", "CS-12 E"), "CS-12 E"
EXTERNAL_SITE_DEVICES = {1: ("AT-6 C 5.5", "AT-6 6", "AT-6 C 5.8"), 2: ("CS-12", "AT-60 3")}
WEAK_SITE, WEAK_DEVICES, WEAK_POSITIVE = 2, ("CS-12", "AT-60 3"), "AT-60 3"


def load_records(data_dir: Path) -> pd.DataFrame:
    """All 20,056 audited records, in the row order of the paper's embedding caches."""
    frame = pd.read_csv(Path(data_dir) / "ptbxl_database.csv")
    frame["device"] = frame["device"].map(lambda value: re.sub(r"\s+", " ", str(value)).strip())
    frame["target"] = frame["scp_codes"].map(lambda codes: int("NORM" in ast.literal_eval(codes))).astype(np.int8)
    frame["validated_by_human"] = frame["validated_by_human"].eq(True)
    frame["recording_year"] = pd.to_datetime(frame["recording_date"]).dt.year
    frame["outer_fold"] = (frame["strat_fold"].astype(int) - 1) % 5
    parts = [frame[frame.site.eq(PRIMARY_SITE) & frame.device.isin(PRIMARY_DEVICES)].assign(cohort="site0_primary")]
    for site, devices in EXTERNAL_SITE_DEVICES.items():
        parts.append(frame[frame.site.eq(site) & frame.device.isin(devices)].assign(cohort=f"site{site}_external"))
    records = pd.concat(parts).sort_values(["cohort", "ecg_id"]).reset_index(drop=True)
    records["embedding_index"] = np.arange(len(records))
    return records


def site_cohort(data_dir: Path) -> pd.DataFrame:
    """The three-site cohort of the LPI tables, in the row order of the paper's cache.

    Sites 0-2, official folds (1-8 train, 9 validation, 10 test), and at most
    2,500 / 500 / 500 ECGs per site and split, kept by a draw stratified on
    the NORM label (seed 42).
    """
    frame = pd.read_csv(Path(data_dir) / "ptbxl_database.csv")
    frame = frame[frame.site.isin([0, 1, 2])].copy()
    frame["target"] = frame["scp_codes"].str.contains("NORM").astype(np.int64)
    frame["split"] = np.select([frame.strat_fold.eq(10), frame.strat_fold.eq(9)], ["test", "val"], "train")
    kept = []
    for split, cap in {"train": 2500, "val": 500, "test": 500}.items():
        for _, group in frame[frame.split.eq(split)].groupby("site"):
            if len(group) > cap:
                keep, _ = train_test_split(group.index.to_numpy(), train_size=cap, random_state=42, stratify=group.target)
                group = group.loc[np.sort(keep)]
            kept.append(group)
    return pd.concat(kept).sort_values(["split", "site", "ecg_id"]).reset_index(drop=True)


def device_pair(records: pd.DataFrame, name: str) -> pd.DataFrame:
    """One audited device pair: rows with ``device_target`` and the original-train ``design`` flag."""
    site, devices, positive = PRIMARY_SITE, PRIMARY_DEVICES, POSITIVE_DEVICE
    frame = records[records.site.eq(site) & records.device.isin(devices)]
    if name == "common_calendar_1990_1999":
        frame = frame[frame.recording_year.between(1990, 1999)]
    elif name == "human_validated_only":
        frame = frame[frame.validated_by_human]
    elif name == "joint_calendar_1990_1999_human":
        frame = frame[frame.recording_year.between(1990, 1999) & frame.validated_by_human]
    elif name == "weak_association_site2_pair":
        site, devices, positive = WEAK_SITE, WEAK_DEVICES, WEAK_POSITIVE
        frame = records[records.site.eq(site) & records.device.isin(devices)]
    elif name != "primary_real_device_pair":
        raise ValueError(f"unknown device pair {name!r}")
    frame = frame.sort_values("ecg_id").reset_index(drop=True)
    frame["device_target"] = frame.device.eq(positive).astype(np.int8)
    frame["design"] = frame.strat_fold.le(8)
    if frame.groupby("patient_id").outer_fold.nunique().gt(1).any():
        raise ValueError(f"{name}: a patient spans two outer folds")
    return frame


def one_ecg_per_patient(data_dir: Path) -> pd.DataFrame:
    """Earliest ECG of every PTB-XL patient (ties by ECG ID), with official folds 1-8 / 9 / 10 (18,885 records)."""
    frame = pd.read_csv(Path(data_dir) / "ptbxl_database.csv")
    frame["target"] = frame["scp_codes"].map(lambda codes: int("NORM" in ast.literal_eval(codes)))
    frame["split"] = frame.strat_fold.astype(int).map(lambda f: "train" if f <= 8 else "val" if f == 9 else "test")
    frame["recording_date"] = pd.to_datetime(frame.recording_date)
    return (frame.sort_values(["recording_date", "ecg_id"]).drop_duplicates("patient_id", keep="first")
            .sort_values("ecg_id").reset_index(drop=True))


PAIRS = ("primary_real_device_pair", "common_calendar_1990_1999", "human_validated_only", "weak_association_site2_pair")


def main(command: str, data_dir: Path) -> None:
    if command == "download":
        archive = fetch(ZIP_URL, CACHE / "downloads" / Path(ZIP_URL).name)
        with zipfile.ZipFile(archive) as bundle:
            prefix = bundle.namelist()[0].split("/")[0] + "/"
            for member in bundle.infolist():
                target = data_dir / member.filename.removeprefix(prefix)
                if not member.is_dir() and not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(bundle.read(member))
        print(f"extracted to {data_dir}")
    elif command != "check":
        raise SystemExit(__doc__)
    records = load_records(data_dir)
    sums = fetch(SUMS_URL, CACHE / "downloads" / "ptb-xl-1.0.1-SHA256SUMS.txt")
    files = ["ptbxl_database.csv"] + [f"{name}{ext}" for name in records.filename_hr for ext in (".hea", ".dat")]
    verify_sums(data_dir, sums, files)
    print(f"{len(files)} files match the PhysioNet checksums; {len(records)} audited records")
    for name in PAIRS:
        pair = device_pair(records, name)
        print(f"  {name}: {len(pair)} records, {pair.patient_id.nunique()} patients")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]))
