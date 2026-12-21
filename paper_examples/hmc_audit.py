"""Paired audit of frozen EEG encoders on HMC sleep staging (Table 43, HMC rows).

The unit is one scored 30 s epoch observed under three references of C4 (M1,
F4, O2); the task is sleep against wake. The primary bootstrap resamples
epochs; the paper's secondary inference resamples whole recordings, since the
epochs of one night are not independent. Both use the paper's per-view utility
guardrail. Before the audit, a feasibility gate checks that the control head
predicts the task on validation (AUROC at least 0.60).

Usage:
    python paper_examples/hmc_data.py build DATA_DIR
    python paper_examples/hmc_extract.py MODEL
    python paper_examples/hmc_audit.py MODEL        # MODEL: cbramod, biot, labram
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import physiotrace as pt
from common import EXPECTED, compare, blas_threads
from hmc_data import VIEWS, epochs_path
from hmc_extract import embeddings_path
from paired import C_GRID, control_head_validation_auroc, paired_splits, paper_paired_audit

PAPER_NAMES = {"cbramod": "CBraMod", "biot": "BIOT", "labram": "LaBraM"}
OPTIONS = dict(p_shortcut=0.6, c_grid=C_GRID, rank=2, n_random=100, epsilon=0.01, delta=0.02, n_bootstrap=2000,
               whitening="svd")
SEED, TOLERANCE = 20261107, 1e-6


def epochs_frame() -> pd.DataFrame:
    """One row per epoch, ordered as the paper's audit: by epoch ID string (recording:t<onset sample at 256 Hz>)."""
    d = np.load(epochs_path())
    frame = pd.DataFrame({"cluster": d["record_id"], "split": d["split"], "target": (d["label_id"] > 0).astype(int)})
    frame["record"] = [f"{r}:t{int(round(o * 256))}" for r, o in zip(d["record_id"], d["onset_sec"])]
    return frame.sort_values("record", kind="stable")


def main(model: str) -> int:
    blas_threads()
    frame = epochs_frame()
    embeddings = np.load(embeddings_path(model))[frame.index]
    name = PAPER_NAMES[model]
    expected = pd.read_csv(EXPECTED / "hmc_paired.csv").query("model == @name").set_index("quantity").value
    ours = {}
    for index, unit in enumerate(("epoch", "recording"), 1):
        records = frame if unit == "recording" else frame.drop(columns="cluster")
        splits = paired_splits(embeddings, records.reset_index(drop=True), VIEWS)
        report, utility, decision = paper_paired_audit(splits, VIEWS, seed=SEED, **OPTIONS)
        print(f"[{index}/2] {model}, {unit} bootstrap: {decision.verdict.value} | G = {report.G:.4f} "
              f"[{report.G_ci[0]:.4f}, {report.G_ci[1]:.4f}] -> {report.G_after:.4f}", flush=True)
        if unit == "epoch":
            ours |= {"G": report.G, "G_ci_low": report.G_ci[0], "G_ci_high": report.G_ci[1], "G_after": report.G_after,
                     "G_after_ci_low": report.G_after_ci[0], "G_after_ci_high": report.G_after_ci[1],
                     "utility_change": utility["change"], "utility_change_ci_low": utility["ci"][0],
                     "utility_change_ci_high": utility["ci"][1], "utility_before": utility["before"],
                     "utility_after": utility["after"], "random_controls_beaten": decision.random_controls_beaten,
                     "lpi_bits": report.recover["lpi_bits"], "lpi_ci_low": report.recover["lpi_ci"][0],
                     "lpi_ci_high": report.recover["lpi_ci"][1], "probe_accuracy": report.details["lpi"].accuracy,
                     "selected_C": report.details["C"], "gate_validation_auroc": control_head_validation_auroc(splits, VIEWS, report.details["C"], SEED),
                     "library_utility_change": report.utility_change, "library_utility_ci_low": report.utility_change_ci[0],
                     "certified (unit)": decision.verdict == pt.Verdict.REMEDY_CERTIFIED}
        else:
            ours |= {"cluster G_ci_low": report.G_ci[0], "cluster G_ci_high": report.G_ci[1],
                     "cluster G_after_ci_low": report.G_after_ci[0], "cluster G_after_ci_high": report.G_after_ci[1],
                     "cluster utility_ci_low": utility["ci"][0], "cluster utility_ci_high": utility["ci"][1],
                     "cluster lpi_ci_low": report.recover["lpi_ci"][0], "cluster lpi_ci_high": report.recover["lpi_ci"][1],
                     "certified (recording)": decision.verdict == pt.Verdict.REMEDY_CERTIFIED}
    print(f"--- {model} HMC audit finished\n")
    return compare([{"quantity": q, "ours": float(v), "paper": expected[q]} for q, v in ours.items()], TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PAPER_NAMES:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
