"""Metadata controls and the joint era-and-validation cohort of the PTB-XL device audit (Table 18, Appendix K.6).

Heads on age and sex alone (and with recording year) show how much of G a
population difference between the devices can produce. The cohort restricted
to 1990-1999 and to human-validated ECGs fails the support gates of the audit,
so its jointly adjusted verdict is not evaluable; the gate values are printed.

Usage:
    python paper_examples/ptbxl_sensitivity.py DATA_DIR
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import physiotrace as pt
from common import EXPECTED, compare, blas_threads
from ptbxl_data import device_pair, load_records

TOLERANCE = 1e-6


def audit(pair: pd.DataFrame, columns, n_bootstrap: int, **options) -> pt.AuditReport:
    return pt.audit_observational_crossfit(
        pair[columns].to_numpy(np.float64), pair.target, pair.device_target, folds=pair.outer_fold,
        clusters=pair.patient_id, design=pair.design, n_random=1, n_bootstrap=n_bootstrap, seed=2026,
        impute_missing=True, y_levels=(0, 1), u_levels=(0, 1), **options)  # a few ages are missing


def main(data_dir: Path) -> int:
    blas_threads()
    records = load_records(data_dir)
    expected = pd.read_csv(EXPECTED / "ptbxl_sensitivity.csv").set_index(["analysis", "head", "quantity"]).value
    rows = []
    arms = {"metadata_age_sex": ["age", "sex"], "metadata_age_sex_year": ["age", "sex", "recording_year"]}
    for analysis, n_bootstrap in (("primary_real_device_pair", 2000), ("common_calendar_1990_1999", 1000)):
        pair = device_pair(records, analysis)
        for head, columns in arms.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pt.PhysioTraceWarning)
                r = audit(pair, columns, n_bootstrap)
            print(f"{analysis}, {head}: G = {r.G:.4f} [{r.G_ci[0]:.4f}, {r.G_ci[1]:.4f}]", flush=True)
            for quantity, value in (("G", r.G), ("G_ci_low", r.G_ci[0]), ("G_ci_high", r.G_ci[1])):
                rows.append({"analysis": analysis, "head": head, "quantity": quantity, "ours": value,
                             "paper": expected[(analysis, head, quantity)]})

    joint = "joint_calendar_1990_1999_human"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pt.PhysioTraceWarning)
        r = audit(device_pair(records, joint), ["age", "sex"], 1000, gates=pt.Gates.paper())
    worst = lambda code, pick: pick(f.value for f in r.findings if f.code == code and "training" not in f.where)  # noqa: E731
    support = {"min_cell": worst("small_cell", min), "min_record_ESS": worst("low_ess", min),
               "min_patient_ESS": worst("low_cluster_ess", min), "max_mean_one_weight": worst("large_weight", max)}
    print(f"{joint}: fails the support gates {support} -> not evaluable", flush=True)
    rows += [{"analysis": joint, "head": "support", "quantity": q, "ours": v, "paper": expected[(joint, "support", q)]}
             for q, v in support.items()]
    print("--- sensitivity finished\n")
    return compare(rows, TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
