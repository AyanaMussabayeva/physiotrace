"""LEACE in place of our localization on the primary PTB-XL device pair (Table 38).

Only the per-fold removal changes; heads, stress regimes, random controls and
bootstrap draws are those of the device audit. Class-conditional LEACE erases
linear device information within each diagnostic class, in the whitening of
our localization; marginal LEACE erases all linear device information. For a
binary concept, empirical LEACE (Belrose et al., 2023) removes the whitened
cross-covariance direction, which is what ``leace`` computes.

Usage:
    python paper_examples/ptbxl_leace.py DATA_DIR

If the official implementation is installed (``pip install concept-erasure==0.2.4``),
every fitted eraser is also checked against it. Exits non-zero if a number
differs from the paper's run by more than the tolerance.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import physiotrace as pt
from physiotrace.intervene import Subspace, Whitening, class_means
from common import EXPECTED, compare, blas_threads
from ptbxl_data import device_pair, load_records
from ptbxl_device_audit import PAPER_NAMES
from ptbxl_extract import embeddings_path

TOLERANCE = 1e-6
OFFICIAL_TOLERANCE = 1e-9
gaps: list[float] = []


def leace(values, u, whitening):
    """Empirical LEACE for a binary concept, in the given whitening: remove the whitened cross-covariance direction."""
    w = whitening.transform(values)
    direction = (w - w.mean(0)).T @ (u - u.mean())
    subspace = Subspace(whitening, (direction / np.linalg.norm(direction))[:, None])
    check_official(values, u, subspace)
    return subspace


def check_official(values, u, subspace):
    try:
        import torch
        from concept_erasure import LeaceFitter
    except ImportError:
        return
    x = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64))
    eraser = LeaceFitter.fit(x, torch.from_numpy(u.astype(np.float64)[:, None]),
                             shrinkage=False, constrain_cov_trace=False, svd_tol=1e-12).eraser
    gaps.append(float(np.abs(subspace.remove(values) - eraser(x).numpy()).max()))


def conditional_leace(z, y, u, rank, C):
    residual = z - class_means(z, y)[y]
    return leace(residual, u, Whitening.fit(residual))  # the whitening of pt.intervene.conditional_direction


def marginal_leace(z, y, u, rank, C):
    return leace(z, u, Whitening.fit(z))


REMEDIES = {"ours": None, "conditional_leace": conditional_leace, "marginal_leace": marginal_leace}


def main(data_dir: Path) -> int:
    blas_threads()
    records = load_records(data_dir)
    pair = device_pair(records, "primary_real_device_pair")
    expected = pd.read_csv(EXPECTED / "ptbxl_leace.csv").set_index(["model", "remedy", "quantity"]).value
    models = [m for m, name in PAPER_NAMES.items() if name in expected.index.get_level_values("model")]
    rows, start, total, index = [], time.time(), len(models) * len(REMEDIES), 0
    for model in models:
        name = PAPER_NAMES[model]
        cache = np.load(embeddings_path(model))
        if not np.array_equal(cache["ecg_id"], records.ecg_id.to_numpy()):
            raise ValueError("embedding rows are not in the order of load_records(); extract them again")
        for remedy, localize in REMEDIES.items():
            index += 1
            report = pt.audit_observational_crossfit(
                cache["embeddings"][pair.embedding_index], pair.target, pair.device_target,
                folds=pair.outer_fold, clusters=pair.patient_id, design=pair.design, localize=localize,
                n_bootstrap=2000, seed=2026, y_levels=(0, 1), u_levels=(0, 1),
            )
            print(f"[{index}/{total}] {name} {remedy}: {report.verdict.value} | G = {report.G:.4f} -> {report.G_after:.4f} "
                  f"({report.G_reduction_fraction:.0%}), utility change {report.utility_change:+.4f} "
                  f"[{report.utility_change_ci[0]:+.4f}, {report.utility_change_ci[1]:+.4f}], {time.time() - start:.0f} s", flush=True)
            ours = {"G": report.G, "G_after": report.G_after, "G_after_ci_low": report.G_after_ci[0],
                    "G_after_ci_high": report.G_after_ci[1], "G_reduction_fraction": report.G_reduction_fraction,
                    "utility_change": report.utility_change, "utility_change_ci_low": report.utility_change_ci[0],
                    "utility_change_ci_high": report.utility_change_ci[1],
                    "random_controls_beaten": report.decision.random_controls_beaten,
                    "certified": float(report.verdict == pt.Verdict.REMEDY_CERTIFIED)}
            rows += [{"model": name, "remedy": remedy, "quantity": q, "ours": v, "paper": expected[(name, remedy, q)]}
                     for q, v in ours.items()]
    print("--- LEACE comparison finished\n")
    if gaps:
        print(f"official LEACE: largest difference {max(gaps):.1e} over {len(gaps)} fitted erasers")
        rows.append({"model": "both", "remedy": "LEACE", "quantity": "official max abs difference",
                     "ours": max(gaps), "paper": 0.0, "tolerance": OFFICIAL_TOLERANCE})
    else:
        print("concept-erasure is not installed; the check against the official LEACE is skipped")
    return compare(rows, TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
