"""Paired audit of frozen EEG encoders on motor imagery (Section "Additional paired-reference EEG datasets", motor).

The unit is one imagery trial observed under the common-average and the Cz
reference; the task is imagined right against left fist. The primary bootstrap
resamples trials; the paper's secondary inference resamples whole subjects.
Both use the paper's per-view utility guardrail. A feasibility gate asks the
control head to reach a validation AUROC of 0.60 before a verdict is
interpreted; on these frozen embeddings none of the three encoders does, so the
paper reports the audits but does not count them as evidence.

Usage:
    python paper_examples/motor_data.py build DATA_DIR
    python paper_examples/motor_extract.py MODEL
    python paper_examples/motor_audit.py MODEL      # MODEL: cbramod, biot, labram
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import physiotrace as pt
from common import EXPECTED, blas_threads, compare
from motor_data import VIEWS, trials_path
from motor_extract import embeddings_path
from paired import C_GRID, control_head_validation_auroc, paired_splits, paper_paired_audit

PAPER_NAMES = {"cbramod": "CBraMod", "biot": "BIOT", "labram": "LaBraM"}
OPTIONS = dict(p_shortcut=0.6, c_grid=C_GRID, rank=1, n_random=100, epsilon=0.01, delta=0.02, n_bootstrap=2000,
               whitening="svd")
SEED, GATE, TOLERANCE = 20261107, 0.60, 1e-6


def trials_frame() -> pd.DataFrame:
    """One row per trial, ordered as the paper's audit: by trial ID string (subject:run:trial)."""
    d = np.load(trials_path())
    frame = pd.DataFrame({"record": d["pair_id"], "cluster": d["subject"], "split": d["split"], "target": d["label_id"]})
    return frame.sort_values("record", kind="stable")


def main(model: str) -> int:
    blas_threads()
    frame = trials_frame()
    embeddings = np.load(embeddings_path(model))[frame.index]
    name = PAPER_NAMES[model]
    expected = pd.read_csv(EXPECTED / "motor_paired.csv").query("model == @name").set_index("quantity").value
    ours = {}
    for index, unit in enumerate(("trial", "subject"), 1):
        records = frame if unit == "subject" else frame.drop(columns="cluster")
        splits = paired_splits(embeddings, records.reset_index(drop=True), VIEWS)
        report, utility, decision = paper_paired_audit(splits, VIEWS, seed=SEED, **OPTIONS)
        print(f"[{index}/2] {model}, {unit} bootstrap: {decision.verdict.value} | G = {report.G:.4f} "
              f"[{report.G_ci[0]:.4f}, {report.G_ci[1]:.4f}] -> {report.G_after:.4f}", flush=True)
        if unit == "trial":
            gate = control_head_validation_auroc(splits, VIEWS, report.details["C"], SEED)
            print(f"feasibility gate: control-head validation AUROC {gate:.3f} "
                  f"({'passed' if gate >= GATE else 'task utility too low for a meaningful audit'})", flush=True)
            ours |= {"G": report.G, "G_ci_low": report.G_ci[0], "G_ci_high": report.G_ci[1], "G_after": report.G_after,
                     "G_after_ci_low": report.G_after_ci[0], "G_after_ci_high": report.G_after_ci[1],
                     "fraction_removed": 1 - report.G_after / report.G,
                     "utility_change": utility["change"], "utility_change_ci_low": utility["ci"][0],
                     "utility_change_ci_high": utility["ci"][1], "utility_before": utility["before"],
                     "utility_after": utility["after"], "random_controls_beaten": decision.random_controls_beaten,
                     "lpi_bits": report.recover["lpi_bits"], "lpi_ci_low": report.recover["lpi_ci"][0],
                     "lpi_ci_high": report.recover["lpi_ci"][1], "probe_accuracy": report.details["lpi"].accuracy,
                     "selected_C": report.details["C"], "gate_validation_auroc": gate,
                     "library_utility_change": report.utility_change, "library_utility_ci_low": report.utility_change_ci[0],
                     "certified (unit)": decision.verdict == pt.Verdict.REMEDY_CERTIFIED}
        else:
            ours |= {"cluster G_ci_low": report.G_ci[0], "cluster G_ci_high": report.G_ci[1],
                     "cluster G_after_ci_low": report.G_after_ci[0], "cluster G_after_ci_high": report.G_after_ci[1],
                     "cluster utility_ci_low": utility["ci"][0], "cluster utility_ci_high": utility["ci"][1],
                     "cluster lpi_ci_low": report.recover["lpi_ci"][0], "cluster lpi_ci_high": report.recover["lpi_ci"][1],
                     "certified (subject)": decision.verdict == pt.Verdict.REMEDY_CERTIFIED}
    print(f"--- {model} motor audit finished\n")
    return compare([{"quantity": q, "ours": float(v), "paper": expected[q]} for q, v in ours.items()], TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PAPER_NAMES:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1]))
