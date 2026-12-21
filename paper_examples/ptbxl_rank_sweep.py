"""Rank of the removed device subspace on the primary PTB-XL pair (Table 39).

Rank p > 1 refits the target-conditional device probe p - 1 more times in the
orthogonal complement of the directions already found; everything else is the
protocol of the device audit.

Usage:
    python paper_examples/ptbxl_rank_sweep.py MODEL DATA_DIR    # MODEL: ecgfounder, clef or merl
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import physiotrace as pt
from common import EXPECTED, compare, blas_threads
from ptbxl_data import device_pair, load_records
from ptbxl_device_audit import PAPER_NAMES
from ptbxl_extract import embeddings_path

RANKS = (1, 2, 3, 5)
# Table 39 prints four decimals; its numbers came from physiotrace 0.1 in another NumPy/scikit-learn build.
TOLERANCE = 5e-5


def main(model: str, data_dir: Path) -> int:
    blas_threads()
    cache = np.load(embeddings_path(model))
    records = load_records(data_dir)
    if not np.array_equal(cache["ecg_id"], records.ecg_id.to_numpy()):
        raise ValueError("embedding rows are not in the order of load_records(); extract them again")
    pair = device_pair(records, "primary_real_device_pair")
    name = PAPER_NAMES[model]
    expected = pd.read_csv(EXPECTED / "ptbxl_rank_sweep.csv").query("model == @name").set_index("rank")
    rows, start = [], time.time()
    for index, rank in enumerate(RANKS, 1):
        report = pt.audit_observational_crossfit(
            cache["embeddings"][pair.embedding_index], pair.target, pair.device_target,
            folds=pair.outer_fold, clusters=pair.patient_id, design=pair.design, rank=rank,
            n_bootstrap=2000, seed=2026, y_levels=(0, 1), u_levels=(0, 1),
        )
        print(f"[{index}/{len(RANKS)}] rank {rank}: {report.verdict.value} | G = {report.G:.4f} -> {report.G_after:.4f}, "
              f"utility change {report.utility_change:+.4f}, {time.time() - start:.0f} s", flush=True)
        ours = {"G": report.G, "G_after": report.G_after, "G_after_ci_low": report.G_after_ci[0],
                "G_after_ci_high": report.G_after_ci[1], "random_G_min": float(report.G_random.min()),
                "utility_change": report.utility_change, "utility_ci_low": report.utility_change_ci[0],
                "utility_ci_high": report.utility_change_ci[1]}
        rows += [{"rank": rank, "quantity": q, "ours": v, "paper": expected.loc[rank, q]} for q, v in ours.items()]
    print(f"--- {model} rank sweep finished\n")
    return compare(rows, TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
