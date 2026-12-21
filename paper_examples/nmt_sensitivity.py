"""Sensitivity of the paired NMT audits of CBraMod, BIOT and LaBraM (Table 37, Figure 9).

Parts (run one at a time or all):
  thresholds   verdicts of the primary audit over epsilon in [0, 0.3] and delta in [0, 0.05]
  head_C       the audit refitted at ten fixed task-head C in 1e-6..1e3 (utility heads unchanged)
  controls     a new, independently seeded set of 1,000 random controls, and its nested subsets
  recover      the reference probe on a wider C grid, 1e-4..1e4
  association  training association p in 0.35..0.65 at rank 1 and 2, stressed at p ("native")
               and at a fixed p = 0.6 (heads trained at p, the curves of Figure 9)
  bound        Monte Carlo error of the upper 95% bound of G after removal (Table 41 note)

Usage:
    python paper_examples/nmt_sensitivity.py MODEL DATA_DIR [PART]     # MODEL: cbramod, biot, labram
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import physiotrace as pt
from common import EXPECTED, compare, blas_threads
from nmt_data import VIEWS
from nmt_pfm_audit import LOOSE, PAPER_NAMES, TOLERANCE, record_view_embeddings
from paired import C_GRID, paired_splits, view_head_utility
from physiotrace.verify import decide

OPTIONS = dict(p_shortcut=0.6, c_grid=C_GRID, rank=2, n_random=100, epsilon=0.01, delta=0.02, n_bootstrap=2000,
               whitening="svd", seed=20261107, view_order=VIEWS, compute_lpi=False)
HEAD_C = tuple(10.0 ** x for x in range(-6, 4))
EPSILONS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.3)
DELTAS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05)
PREFIXES = (10, 25, 50, 100, 250, 500, 1000)
P_GRID, RANKS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65), (1, 2)
PARTS = ("thresholds", "head_C", "controls", "recover", "association", "bound")
START = time.time()


def audit(splits, **changes):
    options = OPTIONS | changes
    return pt.audit_paired(splits["train"], splits["test"], val=splits["val"], **options)


def verdict(report, utility, epsilon=0.01, delta=0.02, g_random=None):
    return decide(G=report.G, G_ci_low=report.G_ci[0], G_after=report.G_after,
                  G_random=report.G_random if g_random is None else g_random,
                  utility_change_ci_low=utility["ci"][0], epsilon=epsilon, delta=delta).verdict.value


def log(index, total, text):
    print(f"[{index}/{total}] {text}, {time.time() - START:.0f} s", flush=True)


def main(model: str, data_dir: Path, parts) -> int:
    blas_threads()
    name = PAPER_NAMES[model]
    embeddings, records = record_view_embeddings(model, data_dir)
    splits = paired_splits(embeddings, records, VIEWS)
    primary = audit(splits)
    utility = {2: view_head_utility(splits, primary.removal, primary.details["bootstrap_counts"], VIEWS, OPTIONS["seed"])}
    rows = []

    def add(part, key, ours, paper, tolerance=None):
        rows.append({"part": part, "quantity": key, "ours": float(ours), "paper": float(paper), "tolerance": tolerance})

    if "thresholds" in parts:
        expected = pd.read_csv(EXPECTED / "nmt_sens_thresholds.csv").query("model == @name")
        same = sum(verdict(primary, utility[2], e, d) == v for e, d, v in expected[["epsilon", "delta", "verdict"]].itertuples(index=False))
        add("thresholds", f"verdicts equal (of {len(expected)})", same, len(expected))
        log(1, 1, f"thresholds: {same}/{len(expected)} verdicts as in the paper")

    if "head_C" in parts:
        expected = pd.read_csv(EXPECTED / "nmt_sens_fixed_C.csv").query("model == @name").set_index("C")
        for index, c in enumerate(HEAD_C, 1):
            r = audit(splits, C=c)
            paper = expected.loc[min(expected.index, key=lambda value: abs(np.log10(value / c)))]
            for key, value in (("G", r.G), ("G_low", r.G_ci[0]), ("G_high", r.G_ci[1]), ("G_after", r.G_after),
                               ("G_after_low", r.G_after_ci[0]), ("G_after_high", r.G_after_ci[1])):
                add("head_C", f"C={c:g} {key}", value, paper[key])
            add("head_C", f"C={c:g} certified", verdict(r, utility[2]) == "reliance_remedy_certified",
                paper["verdict"] == "reliance_remedy_certified")
            log(index, len(HEAD_C), f"head C = {c:g}: G = {r.G:.4f} -> {r.G_after:.4f}")

    if "controls" in parts:
        r = audit(splits, n_random=1000, control_seed=20261108)
        paper = pd.read_csv(EXPECTED / "nmt_sens_random_pool.csv").query("model == @name").sort_values("control_id").G_random
        worst = int(np.argmax(np.abs(r.G_random - paper.to_numpy())))
        add("controls", "G_random (worst of 1000)", r.G_random[worst], paper.iloc[worst])
        for n in PREFIXES:
            add("controls", f"first {n} controls: certified", verdict(primary, utility[2], g_random=r.G_random[:n]) ==
                "reliance_remedy_certified", True)
        log(1, 1, f"1,000 new controls: smallest G {r.G_random.min():.4f} vs G after {primary.G_after:.4f}")

    if "recover" in parts:
        enc = {s: (np.asarray(splits[s].embeddings), np.array([VIEWS.index(v) for v in splits[s].views]))
               for s in ("train", "val", "test")}
        lpi = pt.lpi(*enc["train"], *enc["val"], *enc["test"], test_clusters=splits["test"].records,
                     c_grid=tuple(10.0 ** x for x in range(-4, 5)), n_bootstrap=2000)
        paper = pd.read_csv(EXPECTED / "nmt_recover_wide_grid.csv").query("model == @name").iloc[0]
        loose = LOOSE.get(model)
        for key, value in (("selected_C", lpi.probe.selected_c), ("lpi_bits", lpi.bits), ("lpi_low", lpi.ci_low),
                           ("lpi_high", lpi.ci_high), ("accuracy", lpi.accuracy)):
            add("recover", key, value, paper[key], loose)
        log(1, 1, f"recover on 1e-4..1e4: C = {lpi.probe.selected_c:g}, LPI {lpi.bits:.4f}")

    if "association" in parts:
        expected = pd.read_csv(EXPECTED / "nmt_association_rank.csv").query("model == @name")
        expected = expected.set_index(["rank", "p_train", "stress"])
        units = [(rank, p, stress) for rank in RANKS for p in P_GRID for stress in ("native", "fixed_p60")]
        for index, (rank, p, stress) in enumerate(units, 1):
            r = audit(splits, rank=rank, p_shortcut=p, stress_p_shortcut=0.6 if stress == "fixed_p60" else None)
            if rank not in utility:
                utility[rank] = view_head_utility(splits, r.removal, r.details["bootstrap_counts"], VIEWS, OPTIONS["seed"])
            paper = expected.loc[(rank, p, stress)]
            tag = f"rank {rank} p={p:.2f} {stress}"
            for key, value in (("G", r.G), ("G_low", r.G_ci[0]), ("G_high", r.G_ci[1]), ("G_after", r.G_after),
                               ("G_after_low", r.G_after_ci[0]), ("G_after_high", r.G_after_ci[1]),
                               ("utility_change", utility[rank]["change"]), ("utility_low", utility[rank]["ci"][0])):
                add("association", f"{tag} {key}", value, paper[key], LOOSE.get(model) if key.startswith("utility") else None)
            add("association", f"{tag} verdict matches", verdict(r, utility[rank]) == paper["verdict"], True)
            log(index, len(units), f"{tag}: {verdict(r, utility[rank])}, G = {r.G:.4f} -> {r.G_after:.4f}")

    if "bound" in parts:
        draws = primary.details["bootstrap_draws"]["G_after"]
        rng = np.random.default_rng(0)
        bounds = np.array([np.quantile(rng.choice(draws, len(draws)), 0.975) for _ in range(2000)])
        paper = pd.read_csv(EXPECTED / "nmt_bound_mc_error.csv").query("model == @name").iloc[0]
        add("bound", "upper bound", primary.G_after_ci[1], paper["upper_bound"])
        add("bound", "Monte Carlo SD of the bound", bounds.std(), paper["mc_sd"])
        add("bound", "share of resamples with bound >= epsilon", (bounds >= 0.01).mean(), paper["share_resamples_bound_ge_eps"])
        log(1, 1, f"bound {primary.G_after_ci[1]:.5f}, Monte Carlo SD {bounds.std():.5f}")

    print(f"--- {model} sensitivity finished\n")
    return compare(rows, TOLERANCE)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in PAPER_NAMES or (len(sys.argv) == 4 and sys.argv[3] not in PARTS):
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], Path(sys.argv[2]), PARTS if len(sys.argv) == 3 else (sys.argv[3],)))
