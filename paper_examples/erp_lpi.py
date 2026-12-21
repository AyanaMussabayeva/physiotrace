"""Calibrated LPI of ERP/P300 provenance for eight encoders (Appendix "Calibrated accessibility", ERP rows).

Provenance is the dataset (ALS P300, overt P300, covert GeoSpell); each test
trial is a unit and the four test participants are the independent clusters.
For every encoder seed `pt.lpi` fits the calibrated probe on training trials
(C and temperature chosen on validation) and scores the test trials. Trained
objectives average five encoder seeds, and their interval crosses cluster and
seed resampling; frozen models use one checkpoint. The script also prints the
leave-one-subject-out ranges, the naive trial-level intervals they are compared
with, and the probe diagnostics.

Usage:
    python paper_examples/erp_data.py build DATA_DIR
    python paper_examples/erp_extract.py resnet      # and cbramod, biot, labram
    python paper_examples/erp_lpi.py
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import physiotrace as pt
from physiotrace.bootstrap import percentile_interval
from physiotrace.recover import cluster_ratio_bootstrap
from common import EXPECTED, blas_threads, compare
from erp_data import GROUPS, trials_path
from erp_extract import OBJECTIVES, SEEDS, embeddings_path

FROZEN = ("labram", "biot", "cbramod")
N_BOOTSTRAP, SEED, NAIVE_DRAWS, NAIVE_SEED = 10_000, 20260908, 2_000, 20260925
TOLERANCE = 5e-5


def seed_crossed_interval(gains: np.ndarray, clusters: np.ndarray) -> tuple[float, float]:
    """Percentile interval when both test clusters and encoder seeds (rows of ``gains``) are resampled."""
    per_seed = np.stack([cluster_ratio_bootstrap(g, clusters, n_bootstrap=N_BOOTSTRAP, seed=SEED) for g in gains], 1)
    picks = np.random.default_rng(np.random.SeedSequence([SEED, 1])).integers(0, len(gains), size=per_seed.shape)
    return percentile_interval(np.take_along_axis(per_seed, picks, axis=1).mean(axis=1))


def main() -> int:
    blas_threads()
    d = np.load(trials_path())
    split, subjects = d["split"], d["subject"]
    groups = pd.Series(d["group"]).map({g: i for i, g in enumerate(GROUPS)}).to_numpy()  # the paper's class order
    train, val, test = (split == s for s in ("train", "val", "test"))
    clusters = subjects[test]
    expected = pd.read_csv(EXPECTED / "erp_lpi.csv")
    ours, models = [], {}
    for model, conditions in [(o, [f"{o}_seed{s}" for s in SEEDS]) for o in OBJECTIVES] + [(f, [f]) for f in FROZEN]:
        gains, diagnostics = [], []
        for name in conditions:
            h = np.load(embeddings_path(name))
            r = pt.lpi(h[train], groups[train], h[val], groups[val], h[test], groups[test], test_clusters=clusters,
                       n_bootstrap=N_BOOTSTRAP, bootstrap_seed=SEED)
            predicted = np.argmax(r.probe.log_proba(h[test].astype(np.float64)), axis=1)
            gains.append(r.per_unit_gain_bits)
            diagnostics.append((r.accuracy, r.balanced_accuracy, f1_score(groups[test], predicted, average="macro")))
            label = f"{name}_frozen" if name in FROZEN else name
            ours += [(label, "lpi_bits", r.bits), (label, "selected_c", r.probe.selected_c),
                     (label, "temperature", r.probe.temperature)]
        gains = np.stack(gains)
        interval = seed_crossed_interval(gains, clusters)
        sizes = pd.Series(clusters).value_counts()
        loso = [np.mean([(g.sum() - g[clusters == c].sum()) / (len(g) - sizes[c]) for g in gains]) for c in sorted(sizes.index)]
        models[model] = gains.mean(0)
        accuracy, balanced, macro_f1 = np.mean(diagnostics, axis=0)
        ours += [(model, "lpi_bits", gains.mean()), (model, "ci_low", interval[0]), (model, "ci_high", interval[1]),
                 (model, "loso_min", min(loso)), (model, "loso_max", max(loso)), (model, "accuracy", accuracy),
                 (model, "balanced_accuracy", balanced), (model, "macro_f1", macro_f1)]
        print(f"[{len(models)}/8] {model}: LPI {gains.mean():.4f} [{interval[0]:.4f}, {interval[1]:.4f}] bits per trial, "
              f"LOSO {min(loso):.4f}-{max(loso):.4f}", flush=True)

    # Naive intervals resample trials independently from the seed-averaged gains (one generator, models in order).
    rng, reported, naive = np.random.default_rng(NAIVE_SEED), {}, {}
    table = {(m, q): v for m, q, v in ours}
    for model, unit_gains in models.items():
        draws = [unit_gains[rng.integers(0, len(unit_gains), len(unit_gains))].mean() for _ in range(NAIVE_DRAWS)]
        naive[model] = tuple(np.percentile(draws, [2.5, 97.5]))
        reported[model] = (table[model, "ci_low"], table[model, "ci_high"])
        ours += [(model, "naive_ci_low", naive[model][0]), (model, "naive_ci_high", naive[model][1]),
                 (model, "width_ratio", np.subtract(*reported[model][::-1]) / np.subtract(*naive[model][::-1]))]
    separated = lambda a, b: a[1] < b[0] or b[1] < a[0]  # noqa: E731
    pairs = list(itertools.combinations(models, 2))
    ours += [("all", "pairs_separated_naive", sum(separated(naive[a], naive[b]) for a, b in pairs)),
             ("all", "pairs_separated_reported", sum(separated(reported[a], reported[b]) for a, b in pairs))]
    print("--- ERP LPI finished\n")
    paper = expected.set_index(["model", "quantity"]).value
    return compare([{"model": m, "quantity": q, "ours": float(v), "paper": paper[m, q]} for m, q, v in ours], TOLERANCE)


if __name__ == "__main__":
    sys.exit(main())
