"""Paired ECG audit with three acquisition views on Chapman-Shaoxing-Ningbo (Table 45).

The PTB-XL design of Table 44 on an independent database: each recording is observed as distributed,
band-limited like a monitor, and decimated to 100 Hz; each view in turn co-occurs with sinus rhythm
(P = 0.6). An applicability gate checks the control head on validation first (AUROC at least 0.60).

Usage:
    python paper_examples/chapman_data.py cohort DATA_DIR
    python paper_examples/chapman_extract.py MODEL DATA_DIR
    python paper_examples/chapman_audit.py MODEL      # MODEL: ecgfounder or merl
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from chapman_data import VIEWS, cohort_path
from chapman_extract import embeddings_path
from common import EXPECTED, compare, blas_threads
from paired import C_GRID, control_head_validation_auroc, paired_splits, paper_paired_audit

PAPER_NAMES = {"ecgfounder": "ECGFounder", "merl": "MERL"}
OPTIONS = dict(p_shortcut=0.6, c_grid=C_GRID, rank=2, n_random=100, epsilon=0.01, delta=0.01, n_bootstrap=2000,
               whitening="svd")
SEED, TOLERANCE = 20261107, 1e-6


def main(model: str) -> int:
    blas_threads(4)  # the paper's Chapman audit ran on four BLAS threads (its protocol); LPI depends on it
    cohort = pd.read_csv(cohort_path()).rename(columns={"record": "record_name", "label_id": "target"})
    cohort["record"] = cohort.record_name.str.removeprefix("JS").astype(int)  # the paper's record ID
    splits = paired_splits(np.load(embeddings_path(model)), cohort, VIEWS)
    report, utility, decision = paper_paired_audit(splits, VIEWS, seed=SEED, **OPTIONS)
    gate = control_head_validation_auroc(splits, VIEWS, report.details["C"], SEED)
    strict = decision.verdict.value == "reliance_remedy_certified" and report.G_after_ci[1] < OPTIONS["epsilon"]
    print(f"[1/1] {model}: gate {gate:.4f}; {decision.verdict.value} | G = {report.G:.4f} -> {report.G_after:.4f}, "
          f"utility change {utility['change']:+.4f}; stricter residual rule {'passes' if strict else 'not passed'}")
    print(f"--- {model} Chapman audit finished\n")
    ours = {"G": report.G, "G_ci_low": report.G_ci[0], "G_ci_high": report.G_ci[1], "G_after": report.G_after,
            "G_after_ci_low": report.G_after_ci[0], "G_after_ci_high": report.G_after_ci[1],
            "utility_change": utility["change"], "utility_change_ci_low": utility["ci"][0],
            "utility_change_ci_high": utility["ci"][1], "utility_before": utility["before"],
            "utility_after": utility["after"], "library_utility_change": report.utility_change,
            "lpi_bits": report.recover["lpi_bits"], "lpi_ci_low": report.recover["lpi_ci"][0],
            "lpi_ci_high": report.recover["lpi_ci"][1], "probe_accuracy": report.details["lpi"].accuracy,
            "selected_C": report.details["C"], "gate_validation_auroc": gate,
            "random_controls_beaten": decision.random_controls_beaten}
    name = PAPER_NAMES[model]
    expected = pd.read_csv(EXPECTED / "chapman_paired.csv").query("model == @name").set_index("quantity").value
    return compare([{"quantity": q, "ours": float(v), "paper": expected[q]} for q, v in ours.items()
                    if q in expected.index], TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PAPER_NAMES:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
