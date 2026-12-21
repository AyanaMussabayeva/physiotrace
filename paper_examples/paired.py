"""Shared pieces of the paper's paired audits (NMT, HMC, motor imagery, paired ECG).

The paper certifies a paired remedy against its own utility guardrail: the mean
in-distribution AUROC of one task head per view, each fitted on that view alone
(standardized, class-balanced logistic regression, C chosen on validation AUROC,
refitted on train + validation) and kept fixed when the subspace is removed. The
change is evaluated on the audit's own bootstrap draws.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import physiotrace as pt
from physiotrace.heads import fit_linear_head
from physiotrace.verify import decide

C_GRID = (0.01, 0.1, 1.0, 10.0)


def paired_splits(embeddings: np.ndarray, records: pd.DataFrame, views) -> dict[str, pt.PairedSplit]:
    """``embeddings`` (record, view, dim); one row per record with ``record``, ``target``, ``split`` (and ``cluster``)."""
    n, k, _ = embeddings.shape
    pooled = embeddings.reshape(n * k, -1)  # row k * i + v is view v of record i
    rows = pd.DataFrame({"record": np.repeat(records.record.to_numpy(), k), "y": np.repeat(records.target.to_numpy(), k),
                         "view": np.tile(np.asarray(views), n), "split": np.repeat(records.split.to_numpy(), k)})
    clusters = np.repeat(records.cluster.to_numpy(), k) if "cluster" in records else None  # optional bootstrap unit
    return {name: pt.PairedSplit(pooled[part.index], part.y.to_numpy(), part.view.to_numpy(), part.record.to_numpy(),
                                 clusters=None if clusters is None else clusters[part.index])
            for name, part in rows.groupby("split", sort=False)}


def view_head_utility(splits: dict, remedy, counts: np.ndarray, views, seed: int) -> dict:
    """Change in mean same-view AUROC of fixed per-view heads when ``remedy`` is applied to the test embeddings."""
    train, val, test = splits["train"], splits["val"], splits["test"]
    changed = remedy.apply(test.embeddings)
    deltas, before, after = [], [], []
    for view in views:
        a, b, c = train.views == view, val.views == view, test.views == view
        head = lambda C: make_pipeline(StandardScaler(), LogisticRegression(  # noqa: E731
            C=C, class_weight="balanced", max_iter=5000, random_state=seed))
        candidates = [head(C).fit(train.embeddings[a], train.y[a]) for C in C_GRID]
        scores = [pt.weighted_auroc(val.y[b], m.predict_proba(val.embeddings[b])[:, 1], np.ones(b.sum())) for m in candidates]
        both = np.r_[train.views, val.views] == view
        fit = head(C_GRID[int(np.argmax(scores))]).fit(
            np.concatenate([train.embeddings, val.embeddings])[both], np.r_[train.y, val.y][both])
        full = pt.weighted_auroc(test.y[c], fit.predict_proba(test.embeddings[c])[:, 1], counts[:, c])
        removed = pt.weighted_auroc(test.y[c], fit.predict_proba(changed[c])[:, 1], counts[:, c])
        before.append(float(full[0]))
        after.append(float(removed[0]))
        deltas.append(removed - full)
    draws = np.mean(deltas, axis=0)
    return {"before": float(np.mean(before)), "after": float(np.mean(after)), "change": float(draws[0]),
            "ci": tuple(np.quantile(draws[1:], [0.025, 0.975]))}


def control_head_validation_auroc(splits: dict, views, C: float, seed: int) -> float:
    """Applicability gate: AUROC of the control head on validation (independent coupling) at the selected C."""
    code = lambda split: np.array([list(views).index(v) for v in split.views])  # noqa: E731
    table = pt.designed_coupling_table(len(views), 0, (1 / len(views) + 2 / len(views)) / 2, "independent")
    train, val = splits["train"], splits["val"]
    head = fit_linear_head(train.embeddings, train.y, pt.cell_weights(train.y, code(train), table), C=C,
                           standardize=True, max_iter=5_000, random_state=seed)
    return float(pt.weighted_auroc(val.y, head.scores(val.embeddings), pt.cell_weights(val.y, code(val), table)))


def paper_paired_audit(splits: dict, views, *, seed: int, **options):
    """``audit_paired`` plus the paper's guardrail; returns (library report, guardrail, paper decision)."""
    report = pt.audit_paired(splits["train"], splits["test"], val=splits["val"], view_order=views, seed=seed, **options)
    utility = view_head_utility(splits, report.removal, report.details["bootstrap_counts"], views, seed)
    decision = decide(G=report.G, G_ci_low=report.G_ci[0], G_after=report.G_after, G_random=report.G_random,
                     utility_change_ci_low=utility["ci"][0], epsilon=report.epsilon, delta=report.delta)
    return report, utility, decision
