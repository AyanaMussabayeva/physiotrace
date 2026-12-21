"""Paired NMT audit of the paper's own ResNet encoders, seed by seed (Table 1 NMT columns, seed-level table).

Each NMT recording is observed under three EEG references (AVG, CZREF, LE).
One reference in turn co-occurs with the abnormal label (P = 0.6); the audit
asks whether a head on the frozen d = 128 embedding relies on the reference,
and removes the rank-2 subspace of paired reference contrasts.

The encoders were trained for the paper (task-only and task-plus-reconstruction
objectives, seeds 13, 23, 31, 47) and their weights were not kept, so their
embeddings are downloaded from the library's GitHub release (27 MB, derived
from the NMT Scalp EEG Dataset, CC BY-SA 4.0). The fifth seed of the paper
(seed 7) survives only as saved predictions and is not part of this file.

Usage:
    python paper_examples/nmt_resnet_audit.py
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import physiotrace as pt
from common import CACHE, EXPECTED, compare, fetch, blas_threads
from paired import paper_paired_audit

ASSET_URL = ("https://github.com/AyanaMussabayeva/physiotrace/releases/download/paper-assets-1/"
             "nmt_resnet_d128_embeddings.npz")
ASSET_SHA256 = "91aa936ed6ab8ed1d346f571d5e6cefbca5e220ee702a258550dc214bb255a51"
SEEDS = (13, 23, 31, 47)
OBJECTIVES = ("task_only", "task_plus_reconstruction")
VIEWS = ("AVG", "CZREF", "LE")
TOLERANCE = 1e-6


def main() -> int:
    blas_threads()
    data = np.load(fetch(ASSET_URL, CACHE / "downloads" / "nmt_resnet_d128_embeddings.npz", ASSET_SHA256))
    expected = pd.read_csv(EXPECTED / "nmt_resnet_seeds.csv").set_index(["seed", "objective", "quantity"]).value
    random_expected = pd.read_csv(EXPECTED / "nmt_resnet_random_controls.csv")
    rows, start, units = [], time.time(), [(s, o) for s in SEEDS for o in OBJECTIVES]
    for index, (seed, objective) in enumerate(units, 1):
        splits = {split: pt.PairedSplit(data[f"seed{seed}_{objective}_{split}"], data[f"{split}_label_id"],
                                        data[f"{split}_group"], data[f"{split}_record_id"])
                  for split in ("train", "val", "test")}
        report, utility, decision = paper_paired_audit(splits, VIEWS, seed=seed + 10_000, p_shortcut=0.6, n_random=10,
                                                       n_bootstrap=2000, delta=0.02, whitening="svd")
        lpi = report.details["lpi"]
        ours = {"G_full": report.G, "G_target": report.G_after,
                "R_pair_full": report.details["paired_logit_contrast"]["full"],
                "R_pair_target": report.details["paired_logit_contrast"]["targeted"],
                "selected_C": report.details["C"], "lpi_bits": lpi.bits, "probe_accuracy": lpi.accuracy,
                "utility_before": utility["before"], "utility_after": utility["after"],
                "utility_change": utility["change"]}
        rows += [{"seed": seed, "objective": objective, "quantity": q, "ours": v,
                  "paper": expected[(seed, objective, q)]}
                 for q, v in ours.items()]
        paper_random = random_expected.query("seed == @seed and objective == @objective").sort_values("control_id").G
        worst = int(np.argmax(np.abs(report.G_random - paper_random.to_numpy())))
        rows.append({"seed": seed, "objective": objective, "quantity": "G_random (worst of 10)",
                     "ours": report.G_random[worst], "paper": paper_random.iloc[worst]})
        print(f"[{index}/{len(units)}] seed {seed} {objective}: {decision.verdict.value} | G = {report.G:.4f} -> "
              f"{report.G_after:.4f}, utility change {utility['change']:+.4f}, {time.time() - start:.0f} s", flush=True)
    print("--- NMT ResNet audit finished\n")
    return compare(rows, TOLERANCE)


if __name__ == "__main__":
    sys.exit(main())
