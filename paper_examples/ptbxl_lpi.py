"""Calibrated LPI of PTB-XL site provenance for seven encoders (Appendix "Calibrated accessibility", PTB rows).

Provenance is the site (0, 1, 2); each test ECG is a unit and patients are the
independent clusters. As in ``erp_lpi.py``, ``pt.lpi`` fits the calibrated
probe for every encoder seed, trained objectives average five seeds with an
interval that crosses patient and seed resampling, and frozen models use one
checkpoint. The script also prints the naive ECG-level intervals and the
probe diagnostics.

Usage:
    python paper_examples/ptbxl_site_extract.py resnet DATA_DIR   # and ecgfounder, merl
    python paper_examples/ptbxl_lpi.py DATA_DIR
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import physiotrace as pt
from common import EXPECTED, blas_threads, compare
from erp_extract import OBJECTIVES, SEEDS
from erp_lpi import N_BOOTSTRAP, NAIVE_DRAWS, NAIVE_SEED, SEED, TOLERANCE, seed_crossed_interval
from ptbxl_data import site_cohort
from ptbxl_site_extract import site_embeddings_path

FROZEN = ("ecgfounder", "merl")
# The paper drew the naive intervals in this model order, after the eight ERP rows (2,000 draws of 15,312 trials each).
NAIVE_ORDER = ("masked_reconstruction", "task_only", "augmentation_only", "supervised_contrastive", "invariance_first") + FROZEN
ERP_DRAWS, ERP_TRIALS = 8 * NAIVE_DRAWS, 15_312


def main(data_dir: Path) -> int:
    blas_threads()
    cohort = site_cohort(data_dir)
    split, sites = cohort.split.to_numpy(), cohort.site.to_numpy(np.int64)
    train, val, test = (split == s for s in ("train", "val", "test"))
    clusters = cohort.patient_id.astype(int).astype(str).to_numpy()[test]  # the paper sorted patients as text
    ours, models = [], {}
    for model, conditions in [(o, [f"{o}_seed{s}" for s in SEEDS]) for o in OBJECTIVES] + [(f, [f]) for f in FROZEN]:
        gains, diagnostics = [], []
        for name in conditions:
            h = np.load(site_embeddings_path(name))
            r = pt.lpi(h[train], sites[train], h[val], sites[val], h[test], sites[test], test_clusters=clusters,
                       n_bootstrap=N_BOOTSTRAP, bootstrap_seed=SEED)
            predicted = np.argmax(r.probe.log_proba(h[test].astype(np.float64)), axis=1)
            gains.append(r.per_unit_gain_bits)
            diagnostics.append((r.accuracy, r.balanced_accuracy, f1_score(sites[test], predicted, average="macro")))
            label = f"{name}_frozen" if name in FROZEN else name
            ours += [(label, "lpi_bits", r.bits), (label, "selected_c", r.probe.selected_c),
                     (label, "temperature", r.probe.temperature)]
        gains = np.stack(gains)
        interval = seed_crossed_interval(gains, clusters)
        models[model] = gains.mean(0)
        accuracy, balanced, macro_f1 = np.mean(diagnostics, axis=0)
        ours += [(model, "lpi_bits", gains.mean()), (model, "ci_low", interval[0]), (model, "ci_high", interval[1]),
                 (model, "accuracy", accuracy), (model, "balanced_accuracy", balanced), (model, "macro_f1", macro_f1)]
        print(f"[{len(models)}/7] {model}: LPI {gains.mean():.4f} [{interval[0]:.4f}, {interval[1]:.4f}] bits per ECG",
              flush=True)

    rng, reported, naive = np.random.default_rng(NAIVE_SEED), {}, {}
    for _ in range(ERP_DRAWS):
        rng.integers(0, ERP_TRIALS, ERP_TRIALS)
    table = {(m, q): v for m, q, v in ours}
    for model in NAIVE_ORDER:
        unit_gains = models[model]
        draws = [unit_gains[rng.integers(0, len(unit_gains), len(unit_gains))].mean() for _ in range(NAIVE_DRAWS)]
        naive[model] = tuple(np.percentile(draws, [2.5, 97.5]))
        reported[model] = (table[model, "ci_low"], table[model, "ci_high"])
        ours += [(model, "naive_ci_low", naive[model][0]), (model, "naive_ci_high", naive[model][1]),
                 (model, "width_ratio", np.subtract(*reported[model][::-1]) / np.subtract(*naive[model][::-1]))]
    separated = lambda a, b: a[1] < b[0] or b[1] < a[0]  # noqa: E731
    pairs = list(itertools.combinations(models, 2))
    ours += [("all", "pairs_separated_naive", sum(separated(naive[a], naive[b]) for a, b in pairs)),
             ("all", "pairs_separated_reported", sum(separated(reported[a], reported[b]) for a, b in pairs))]
    print("--- PTB-XL LPI finished\n")
    paper = pd.read_csv(EXPECTED / "ptbxl_lpi.csv").set_index(["model", "quantity"]).value
    return compare([{"model": m, "quantity": q, "ours": float(v), "paper": paper[m, q]} for m, q, v in ours], TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
