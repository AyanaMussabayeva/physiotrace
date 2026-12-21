"""Paired NMT audit of frozen pretrained EEG encoders: CBraMod, BIOT, LaBraM (Table 1, Table 36).

Window embeddings are averaged within each recording and reference view, so
the audited unit is a recording observed under AVG, CZREF and LE. Splits are
the paper's: the NMT evaluation set is the test set, and 15% of the training
recordings (stratified by label, seed 7) are the validation set.

Usage:
    python paper_examples/nmt_data.py DATA_DIR
    python paper_examples/nmt_extract.py MODEL
    python paper_examples/nmt_pfm_audit.py MODEL DATA_DIR     # MODEL: cbramod, biot, labram
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from common import EXPECTED, compare, blas_threads
from nmt_data import VIEWS, windows_path
from nmt_extract import embeddings_path
from paired import C_GRID, paired_splits, paper_paired_audit

PAPER_NAMES = {"cbramod": "CBraMod", "biot": "BIOT", "labram": "LaBraM"}
OPTIONS = dict(p_shortcut=0.6, c_grid=C_GRID, rank=2, n_random=100, epsilon=0.01, delta=0.02, n_bootstrap=2000,
               whitening="svd")
TOLERANCE = 1e-6
# BIOT's re-extracted embeddings differ from the paper's by 9e-7 (relative); its guardrail heads and
# weakly regularized heads and LPI probe move by up to 3.6e-3. CBraMod and LaBraM match to 1e-9.
LOOSE = {"biot": 5e-3}


def nmt_splits(data_dir: Path) -> dict[str, str]:
    labels = pd.read_csv(data_dir / "Labels.csv")
    train = labels[labels["loc"].eq("train")]
    fit, val = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=7)
                    .split(train.recordname, train.label.eq("abnormal")))
    split = {**dict.fromkeys(train.recordname.iloc[fit], "train"), **dict.fromkeys(train.recordname.iloc[val], "val")}
    return {**split, **dict.fromkeys(labels.recordname[labels["loc"].eq("eval")], "test")}


def record_view_embeddings(model: str, data_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Mean window embedding per recording and view: (records, 3, dim), records sorted by name."""
    windows = np.load(windows_path())
    meta = pd.DataFrame({k: windows[k] for k in ("recordname", "group", "label_id")})
    h = np.load(embeddings_path(model)).astype(np.float64)
    records = meta.drop_duplicates("recordname").sort_values("recordname").reset_index(drop=True)
    row = meta.recordname.map(dict(zip(records.recordname, range(len(records))))).to_numpy()
    view = meta.group.map(dict(zip(VIEWS, range(3)))).to_numpy()
    sums = np.zeros((len(records), 3, h.shape[1]))
    np.add.at(sums, (row, view), h)
    counts = np.zeros((len(records), 3))
    np.add.at(counts, (row, view), 1)
    records["split"] = records.recordname.map(nmt_splits(data_dir))
    records = records.rename(columns={"recordname": "record", "label_id": "target"})
    return (sums / counts[..., None]).astype(np.float32), records


def main(model: str, data_dir: Path) -> int:
    blas_threads()
    embeddings, records = record_view_embeddings(model, data_dir)
    report, utility, decision = paper_paired_audit(paired_splits(embeddings, records, VIEWS), VIEWS, seed=20261107,
                                                   **OPTIONS)
    print(f"[1/1] {model}: {decision.verdict.value} | G = {report.G:.4f} -> {report.G_after:.4f}, "
          f"utility change {utility['change']:+.4f} [{utility['ci'][0]:+.4f}, {utility['ci'][1]:+.4f}]")
    print(f"--- {model} paired NMT audit finished\n")
    ours = {"G": report.G, "G_ci_low": report.G_ci[0], "G_ci_high": report.G_ci[1], "G_after": report.G_after,
            "G_after_ci_low": report.G_after_ci[0], "G_after_ci_high": report.G_after_ci[1],
            "utility_change": utility["change"], "utility_change_ci_low": utility["ci"][0],
            "utility_change_ci_high": utility["ci"][1], "utility_before": utility["before"],
            "utility_after": utility["after"], "library_utility_change": report.utility_change,
            "random_controls_beaten": decision.random_controls_beaten, "selected_C": report.details["C"],
            "lpi_bits": report.recover["lpi_bits"], "lpi_ci_low": report.recover["lpi_ci"][0],
            "lpi_ci_high": report.recover["lpi_ci"][1]}
    name = PAPER_NAMES[model]
    expected = pd.read_csv(EXPECTED / "nmt_pfm_paired.csv").query("model == @name").set_index("quantity").value
    return compare([{"quantity": q, "ours": v, "paper": expected[q]} for q, v in ours.items() if q in expected.index],
                   LOOSE.get(model, TOLERANCE))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in PAPER_NAMES:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
