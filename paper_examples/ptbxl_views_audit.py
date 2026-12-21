"""Paired ECG audit with three acquisition views of each PTB-XL recording (Table 44).

Each view in turn co-occurs with the NORM label (P = 0.6); the patient and the
diagnosis are held fixed, so the audit isolates reliance on the acquisition
chain. The remedy removes the rank-2 subspace spanned by train-fold paired
view contrasts, and is certified against the paper's per-view head guardrail.

Usage:
    python paper_examples/ptbxl_views_extract.py MODEL DATA_DIR    # MODEL: ecgfounder or merl
    python paper_examples/ptbxl_views_audit.py MODEL DATA_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import EXPECTED, compare, blas_threads
from paired import C_GRID, paired_splits, paper_paired_audit
from ptbxl_data import one_ecg_per_patient
from ptbxl_views_extract import VIEWS, views_path

PAPER_NAMES = {"ecgfounder": "ECGFounder", "merl": "MERL"}
OPTIONS = dict(p_shortcut=0.6, c_grid=C_GRID, rank=2, n_random=100, epsilon=0.01, delta=0.01, n_bootstrap=2000,
               whitening="svd")
TOLERANCE = 1e-6


def main(model: str, data_dir: Path) -> int:
    blas_threads()
    cohort = one_ecg_per_patient(data_dir).rename(columns={"ecg_id": "record"})
    embeddings = np.load(views_path(model))
    if embeddings.shape[:2] != (len(cohort), len(VIEWS)):
        raise ValueError("embeddings do not match the cohort; extract them again")
    report, utility, decision = paper_paired_audit(paired_splits(embeddings, cohort, VIEWS), VIEWS, seed=20261107,
                                                   **OPTIONS)
    print(f"[1/1] {model}: {decision.verdict.value} | G = {report.G:.4f} -> {report.G_after:.4f}, "
          f"utility change {utility['change']:+.4f} [{utility['ci'][0]:+.4f}, {utility['ci'][1]:+.4f}]")
    print(f"--- {model} paired views audit finished\n")
    ours = {"G": report.G, "G_ci_low": report.G_ci[0], "G_ci_high": report.G_ci[1], "G_after": report.G_after,
            "G_after_ci_low": report.G_after_ci[0], "G_after_ci_high": report.G_after_ci[1],
            "utility_change": utility["change"], "utility_change_ci_low": utility["ci"][0],
            "utility_change_ci_high": utility["ci"][1], "utility_before": utility["before"],
            "utility_after": utility["after"], "library_utility_change": report.utility_change,
            "lpi_bits": report.recover["lpi_bits"], "lpi_ci_low": report.recover["lpi_ci"][0],
            "lpi_ci_high": report.recover["lpi_ci"][1], "random_controls_beaten": decision.random_controls_beaten}
    name = PAPER_NAMES[model]
    expected = pd.read_csv(EXPECTED / "ptbxl_paired_views.csv").query("model == @name").set_index("quantity").value
    return compare([{"quantity": q, "ours": v, "paper": expected[q]} for q, v in ours.items()], TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in PAPER_NAMES:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
