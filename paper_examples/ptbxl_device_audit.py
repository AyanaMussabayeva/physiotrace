"""PTB-XL device audit (Table 1 ECG rows; Tables 15 and 16) from frozen embeddings.

For each device pair, the audit asks whether a NORM-vs-rest head on frozen
embeddings relies on the recording device, and whether removing the
target-conditional device direction is a certified remedy. The weak site-2
pair is stressed at the association strength of the primary pair, fold by fold.

Usage:
    python paper_examples/ptbxl_extract.py MODEL DATA_DIR      # once per model
    python paper_examples/ptbxl_device_audit.py MODEL DATA_DIR

Compares every number with the paper and exits non-zero if one differs by more
than the tolerance.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import physiotrace as pt
from common import EXPECTED, compare, blas_threads
from ptbxl_data import PAIRS, device_pair, load_records
from ptbxl_extract import embeddings_path

PAPER_NAMES = {"ecgfounder": "ECGFounder", "clef": "CLEF-Small", "merl": "MERL"}
# The paper ran this audit with its original pipeline and prints the numbers to three decimals.
TOLERANCE = 5e-4


def main(model: str, data_dir: Path) -> int:
    blas_threads()
    cache = np.load(embeddings_path(model))
    records = load_records(data_dir)
    if not np.array_equal(cache["ecg_id"], records.ecg_id.to_numpy()):
        raise ValueError("embedding rows are not in the order of load_records(); extract them again")
    embeddings = cache["embeddings"]
    name = PAPER_NAMES[model]
    expected = pd.read_csv(EXPECTED / "ptbxl_device_audit.csv").query("model == @name")
    expected = expected.set_index(["analysis", "quantity"]).value
    random_expected = pd.read_csv(EXPECTED / "ptbxl_device_random_controls.csv").query("model == @name")
    curves = pd.read_csv(EXPECTED / "ptbxl_device_curves.csv").query("model == @name")
    curves = curves.set_index(["head", "representation", "regime"]).auroc

    rows, primary_strength, start = [], None, time.time()
    for index, analysis in enumerate(PAIRS, 1):
        pair = device_pair(records, analysis)
        weak = analysis.startswith("weak")
        report = pt.audit_observational_crossfit(
            embeddings[pair.embedding_index], pair.target, pair.device_target,
            folds=pair.outer_fold, clusters=pair.patient_id, design=pair.design,
            odds_ratio_magnitude=primary_strength if weak else None,
            n_bootstrap=2000 if analysis == "primary_real_device_pair" else 1000, seed=2026,
            y_levels=(0, 1), u_levels=(0, 1),
        )
        if analysis == "primary_real_device_pair":
            folds = report.details["folds"]
            primary_strength = dict(zip(folds.fold, folds.aligned_odds_ratio))
        print(f"[{index}/{len(PAIRS)}] {analysis}: {report.verdict.value} | G = {report.G:.4f} -> {report.G_after:.4f} "
              f"after removal, utility change {report.utility_change:+.4f}, {time.time() - start:.0f} s", flush=True)
        ours = {"G": report.G, "G_ci_low": report.G_ci[0], "G_ci_high": report.G_ci[1],
                "conditional_accessibility": report.recover["conditional_accessibility_auroc"],
                "G_after": report.G_after, "G_after_ci_low": report.G_after_ci[0], "G_after_ci_high": report.G_after_ci[1],
                "utility_change": report.utility_change, "utility_change_ci_low": report.utility_change_ci[0],
                "utility_change_ci_high": report.utility_change_ci[1]}
        if "bootstrap_draws" in report.details:
            draws = report.details["bootstrap_draws"]
            reduction = np.quantile(draws["G"] - draws["G_after"], [0.025, 0.975])
            curve = report.aurocs.set_index(["head", "representation", "regime"]).auroc
            ours.update({"G_reduction": report.G - report.G_after, "G_reduction_ci_low": reduction[0],
                         "G_reduction_ci_high": reduction[1],
                         "reversed_rescue": curve[("exposed", "targeted", "reversed")] - curve[("exposed", "full", "reversed")]})
        if analysis == "primary_real_device_pair":  # association-response curves (appendix table of both ECG models)
            for (head, representation, regime), value in report.aurocs.set_index(["head", "representation", "regime"]).auroc.items():
                key = (head, representation, regime)
                if key in curves.index:
                    rows.append({"analysis": analysis, "quantity": f"AUROC {head}/{representation}/{regime}",
                                 "ours": value, "paper": curves[key]})
        for quantity, value in ours.items():
            if (analysis, quantity) in expected.index:
                rows.append({"analysis": analysis, "quantity": quantity, "ours": value,
                             "paper": expected[(analysis, quantity)]})
        paper_random = random_expected.query("analysis == @analysis").sort_values("control_id").G.to_numpy()
        if len(paper_random):
            worst = int(np.argmax(np.abs(report.G_random - paper_random)))
            rows.append({"analysis": analysis, "quantity": f"G_random (worst of {len(paper_random)})",
                         "ours": report.G_random[worst], "paper": paper_random[worst]})
    print(f"--- {model} device audit finished\n")
    return compare(rows, TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
