"""Physiological positive control on the primary PTB-XL device pair (Table 40).

Heads are fitted on physiological ECG features alone: global heart rate, PR,
QRS, QT and Bazett-corrected QT intervals, P-wave duration and presence, and
the sine and cosine of the frontal P, R and T axes, from the GE 12SL algorithm
in PTB-XL+. Missing values (about 9% of PR and P-wave features) are filled
with training-fold medians. Cohort, folds, regimes and bootstrap draws are those
of the device audit, so differences from the embedding heads are paired.

Usage:
    python paper_examples/ptbxl_extract.py ecgfounder DATA_DIR    # and clef
    python paper_examples/ptbxl_positive_control.py DATA_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import physiotrace as pt
from common import CACHE, EXPECTED, compare, fetch, blas_threads
from ptbxl_data import device_pair, load_records
from ptbxl_extract import embeddings_path

FEATURES_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features/12sl_features.csv"
FEATURES_SHA256 = "cd805ec672c305d0d5079bb87c83d629b91cf3534ce18d3717a960998d5e8b29"
TIMING = ["HR_Ventr_Global", "PR_Int_Global", "QRS_Dur_Global", "QT_Int_Global", "QT_IntBazett_Global",
          "P_Dur_Global", "P_Found_Global"]
AXES = ["P_AxisFront_Global", "R_AxisFrontal_Global", "T_AxisFront_Global"]
EMBEDDINGS = {"ECGFounder": "ecgfounder", "CLEF-Small": "clef"}
TOLERANCE = 1e-6


def physiology(pair: pd.DataFrame, with_age_sex: bool) -> np.ndarray:
    table = pd.read_csv(fetch(FEATURES_URL, CACHE / "downloads" / "ptb-xl-plus-1.0.1-12sl_features.csv",
                              FEATURES_SHA256)).set_index("ecg_id").loc[pair.ecg_id]
    x = table[TIMING].copy()
    for column in AXES:  # angles on the circle, so that -90 and 270 coincide
        x[column + "_sin"], x[column + "_cos"] = np.sin(np.deg2rad(table[column])), np.cos(np.deg2rad(table[column]))
    if with_age_sex:
        x["age"], x["sex"] = pair.age.clip(upper=90).to_numpy(), pair.sex.to_numpy()  # PTB-XL codes age > 89 as 300
    return x.to_numpy(np.float64)


def main(data_dir: Path) -> int:
    blas_threads()
    records = load_records(data_dir)
    pair = device_pair(records, "primary_real_device_pair")
    heads = {"physiology_12SL": physiology(pair, False), "physiology_12SL_plus_age_sex": physiology(pair, True)}
    for name, model in EMBEDDINGS.items():
        cache = np.load(embeddings_path(model))
        if not np.array_equal(cache["ecg_id"], records.ecg_id.to_numpy()):
            raise ValueError("embedding rows are not in the order of load_records(); extract them again")
        heads[name] = cache["embeddings"][pair.embedding_index]

    reports = {}
    for index, (name, x) in enumerate(heads.items(), 1):
        reports[name] = pt.audit_observational_crossfit(
            x, pair.target, pair.device_target, folds=pair.outer_fold, clusters=pair.patient_id, design=pair.design,
            impute_missing=bool(np.isnan(x).any()), n_random=1,  # random controls do not enter G or its draws
            n_bootstrap=2000, seed=2026, y_levels=(0, 1), u_levels=(0, 1),
        )
        r = reports[name]
        print(f"[{index}/{len(heads)}] {name}: G = {r.G:.4f} [{r.G_ci[0]:.4f}, {r.G_ci[1]:.4f}]", flush=True)
    print("--- positive control finished\n")

    expected = pd.read_csv(EXPECTED / "ptbxl_positive_control.csv").set_index(["head", "quantity"]).value
    rows = []
    for name, r in reports.items():
        for quantity, value in (("G", r.G), ("G_ci_low", r.G_ci[0]), ("G_ci_high", r.G_ci[1])):
            rows.append({"head": name, "quantity": quantity, "ours": value, "paper": expected[(name, quantity)]})
    for arm in ("physiology_12SL", "physiology_12SL_plus_age_sex"):
        for model in EMBEDDINGS:  # shared bootstrap draws make the difference paired
            draws = reports[arm].details["bootstrap_draws"]["G"] - reports[model].details["bootstrap_draws"]["G"]
            low, high = np.quantile(draws, [0.025, 0.975])
            for quantity, value in (("difference", reports[arm].G - reports[model].G), ("ci_low", low), ("ci_high", high)):
                key = (f"{arm} - {model}", quantity)
                rows.append({"head": key[0], "quantity": quantity, "ours": value, "paper": expected[key]})
    return compare(rows, TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
