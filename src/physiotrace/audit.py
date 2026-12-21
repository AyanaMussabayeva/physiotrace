"""End-to-end PhysioTRACE audits of a frozen encoder.

Two designs are supported, matching the two modes of the paper:

* :func:`audit_observational` (one train/test split) and
  :func:`audit_observational_crossfit` (cross-fitting, paper Section 4.3) —
  collected data in which a binary provenance factor (device, site) is
  naturally associated with a binary target. The exposed head is fitted on
  the natural association, the control head with independence weights, and
  provenance is localized conditionally on the target.
* :func:`audit_paired` — every record is observed under ``K`` provenance views
  (for example EEG references). The association is induced by a designed
  coupling, each view serves in turn as the shortcut, and provenance is
  localized from within-record view contrasts without task labels (paper
  Section 4.2).

Both return an :class:`~physiotrace.report.AuditReport` with the verdict.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ._validation import as_embeddings, encode, same_length
from .bootstrap import cluster_bootstrap_counts, percentile_interval
from .diagnostics import (
    Gates,
    check_association,
    check_bootstrap,
    check_cells,
    check_class_counts,
    check_control_drop,
    check_clusters_given,
    check_convergence,
    check_grid_edge,
    check_reversed_weights,
    emit,
)
from .heads import fit_linear_head
from .intervene import Remedy, Subspace, class_means, conditional_direction, paired_subspace, random_subspaces
from .metrics import weighted_auroc
from .recover import lpi as _lpi
from .report import AuditReport
from .stress import flip_rate
from .verify import Verdict, decide
from .weights import (
    CORE_REGIMES,
    REGIMES,
    cell_weights,
    designed_coupling_table,
    independence_weights,
    observational_regimes,
    restored_weights,
)

EXPOSED, CONTROL = "exposed", "control"
FULL, TARGETED = "full", "targeted"


def _check_regimes(names) -> None:
    missing = set(CORE_REGIMES).difference(names)
    if missing:
        raise ValueError(f"Regimes must include {sorted(missing)}.")


# --------------------------------------------------------------------------- observational


@dataclass(frozen=True)
class Split:
    """Records of one split for an observational audit: one row per record.

    ``embeddings`` is the representation a task head reads, shape ``(n, d)``:
    for a network, the output of the layer just before the classification
    layer, computed with the encoder frozen. Not logits, probabilities, or raw
    inputs. ``y`` is the binary target and ``u`` the binary provenance label
    (any two values each). ``clusters`` identifies who each record belongs to
    (patient, subject); it is the bootstrap unit and must not be shared
    between train and test.
    """

    embeddings: np.ndarray
    y: np.ndarray
    u: np.ndarray
    clusters: np.ndarray | None = None

    def __repr__(self) -> str:
        clusters = "" if self.clusters is None else f", {len(np.unique(np.asarray(self.clusters)))} clusters"
        return f"Split({len(self.y)} records, embeddings {tuple(np.shape(self.embeddings))}{clusters})"


def _split_matrix(split, name: str, kind: type, *, allow_nan: bool = False) -> np.ndarray:
    """Check one split on its own, so that a mistake is reported with the split's name."""

    if not isinstance(split, kind):
        build = "pt.Split(embeddings, y, u, clusters=...)" if kind is Split else "pt.PairedSplit(embeddings, y, views, records)"
        raise TypeError(f"{name} must be a {kind.__name__}, got {type(split).__name__}; build it with {build}.")
    h = as_embeddings(split.embeddings, name=f"{name}.embeddings", allow_nan=allow_nan)
    columns = ("y", "u", "clusters") if kind is Split else ("y", "views", "records", "clusters")
    same_length(**{f"{name}.embeddings": h},
                **{f"{name}.{c}": np.asarray(getattr(split, c)) for c in columns if getattr(split, c) is not None})
    return h


def _same_columns(train: np.ndarray, test: np.ndarray) -> None:
    if train.shape[1] != test.shape[1]:
        raise ValueError(
            f"train.embeddings has {train.shape[1]} columns but test.embeddings has {test.shape[1]}; "
            "both splits must come from the same encoder layer."
        )


def _labels_seen_in_train(train, test, name: str) -> None:
    known = set(np.unique(np.asarray(train)).tolist())
    unseen = sorted(set(np.unique(np.asarray(test)).tolist()) - known, key=str)
    if unseen:
        raise ValueError(
            f"test.{name} has {unseen[:3]!r}, which never occurs in train.{name} {sorted(known, key=str)[:4]!r}; "
            "check the spelling and coding of the labels."
        )


def audit_observational(train: Split, test: Split, **options) -> AuditReport:
    """Audit reliance on a naturally associated binary provenance factor, on one train/test split.

    The audit fits its own linear heads on the embeddings; it does not read
    the head of your model. Heads, standardization, and the provenance
    localization are fitted on ``train``; the stress, intervention, and
    verification are evaluated on ``test``. Neither split should contain
    records the encoder was trained on, and no cluster (patient) may occur in
    both. The main options are ``epsilon`` (smallest ``G`` that counts as
    reliance, default 0.01), ``delta`` (tolerated utility loss, default
    0.01), ``rank`` (1), ``n_random`` (100 random controls), ``C`` (1.0),
    ``n_bootstrap`` (2,000) and ``gates``; all keyword options of
    :func:`audit_observational_crossfit` except the fold arguments are
    accepted. Returns an :class:`~physiotrace.report.AuditReport`;
    ``print(report)`` explains the verdict and ``report.remedy`` holds the
    certified removal.
    """

    for name in ("folds", "test_folds", "design"):
        if name in options:
            raise TypeError(f"audit_observational() got {name!r}; use audit_observational_crossfit for cross-fitting.")
    unknown = sorted(set(options) - set(inspect.signature(audit_observational_crossfit).parameters))
    if unknown:
        raise TypeError(f"audit_observational() got unexpected keyword argument(s) {unknown}; "
                        "see help(pt.audit_observational_crossfit) for the options.")
    allow_nan = bool(options.get("impute_missing", False))
    h_train = _split_matrix(train, "train", Split, allow_nan=allow_nan)
    h_test = _split_matrix(test, "test", Split, allow_nan=allow_nan)
    _same_columns(h_train, h_test)
    _labels_seen_in_train(train.y, test.y, "y")
    _labels_seen_in_train(train.u, test.u, "u")
    if (train.clusters is None) != (test.clusters is None):
        raise ValueError("Pass clusters for both train and test, or for neither.")
    clusters = None
    if train.clusters is not None:
        shared = np.intersect1d(np.asarray(train.clusters), np.asarray(test.clusters))
        if shared.size:
            raise ValueError(
                f"{shared.size} cluster(s) occur in both train and test (for example {_plain(shared[0])!r}); "
                "keep every patient or subject on one side of the split."
            )
        clusters = np.concatenate([np.asarray(train.clusters), np.asarray(test.clusters)])
    return audit_observational_crossfit(
        np.concatenate([h_train, h_test]),
        np.concatenate([np.asarray(train.y), np.asarray(test.y)]),
        np.concatenate([np.asarray(train.u), np.asarray(test.u)]),
        folds=np.repeat(["train", "test"], [len(h_train), len(h_test)]),
        clusters=clusters,
        test_folds=["test"],
        **options,
    )


def audit_observational_crossfit(
    embeddings,
    y,
    u,
    *,
    folds,
    clusters=None,
    design=None,
    test_folds: Sequence | None = None,
    epsilon: float = 0.01,
    delta: float = 0.01,
    C: float = 1.0,
    rank: int = 1,
    n_random: int = 100,
    regimes: Mapping[str, float] | None = None,
    odds_ratio_magnitude: float | Mapping | None = None,
    impute_missing: bool = False,
    localize: Callable[..., Subspace] | None = None,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 2026,
    y_levels: Sequence | None = None,
    u_levels: Sequence | None = None,
    gates: Gates | None = None,
) -> AuditReport:
    """Audit reliance on a naturally associated binary provenance factor with cross-fitting.

    This is the design of the paper's PTB-XL device audit.

    Parameters
    ----------
    embeddings : array (n, d)
        Frozen embeddings, one row per record.
    y, u : array (n,)
        Binary target and binary provenance labels (any two values each; the
        second of the sorted levels is coded 1, or pass ``y_levels``/``u_levels``).
    folds : array (n,)
        Cross-fitting fold of each record. Each evaluated fold is held out
        while heads, scaler, and localization are fitted on all other folds.
        Keep every identity (patient) inside one fold.
    clusters : array (n,), optional
        Identity of each record (for example patient); the bootstrap resamples
        clusters within each test fold. Defaults to one cluster per record.
    design : bool array (n,), optional
        Records whose association defines the regimes; within each fold only
        its training records are used. Defaults to all training records.
    test_folds : sequence, optional
        Folds to evaluate; defaults to all.
    epsilon, delta : float
        Declared effect size for reliance and tolerated utility loss.
    C : float
        Inverse regularization of the heads and of the provenance probe.
    rank : int
        Rank of the target-conditional localization (1 in the paper).
    n_random : int
        Number of rank-matched Haar random controls per fold.
    regimes : mapping, optional
        Regime name to log-odds-ratio multiplier; defaults to
        :data:`physiotrace.weights.REGIMES` (must include aligned,
        independent, reversed).
    odds_ratio_magnitude : float or mapping, optional
        Association strength to stress with instead of the one observed in
        the training records, either one value or one per fold. Use it to
        stress a weakly associated factor at the strength seen elsewhere.
    impute_missing : bool
        Accept missing values (NaN) in ``embeddings``, for example tabular
        features, and fill them with the median of each fold's training
        records, so the held-out fold never informs the imputation. A returned
        ``remedy`` expects inputs without missing values.
    localize : callable, optional
        Another removal to verify in place of the target-conditional
        localization (for example LEACE), under the same heads, stress,
        bootstrap draws and Recover number. Called in every fold as
        ``localize(z_train, y_train, u_train, rank=rank, C=C)`` with the
        standardized training embeddings and 0/1 codes; it must return a
        :class:`~physiotrace.intervene.Subspace` of rank ``rank``. The random
        controls are drawn in its whitening.
    gates : Gates, optional
        Thresholds of the validity checks reported in ``report.findings``.

    Returns
    -------
    AuditReport
        ``print(report)`` explains the verdict. ``report.remedy`` is
        ``None`` when several folds are evaluated (one removal per fold); fit
        the deployed one with :func:`physiotrace.observational_remedy`.
    """

    gates = Gates() if gates is None else gates
    h = as_embeddings(embeddings, name="embeddings", allow_nan=impute_missing)
    y_codes, y_found = encode(y, y_levels)
    u_codes, u_found = encode(u, u_levels)
    folds = np.asarray(folds)
    n = same_length(embeddings=h, y=y_codes, u=u_codes, folds=folds)
    if len(y_found) != 2:
        raise ValueError(
            f"The target must be binary; found {len(y_found)} classes {list(y_found)[:6]}. "
            "Multiclass targets are not supported yet; audit one class against the rest."
        )
    if len(u_found) != 2:
        raise ValueError(
            f"The provenance factor must have two groups; found {len(u_found)} {list(u_found)[:6]}. "
            "Audit one pair of groups at a time (for example two devices), or use audit_paired when every "
            "record is observed under all groups."
        )
    clusters_given = clusters is not None
    clusters = np.arange(n) if clusters is None else np.asarray(clusters)
    design = np.ones(n, dtype=bool) if design is None else np.asarray(design, dtype=bool)
    same_length(embeddings=h, clusters=clusters, design=design)
    crossing = pd.DataFrame({"cluster": clusters, "fold": folds}).groupby("cluster")["fold"].nunique()
    if crossing.gt(1).any():
        example = _plain(crossing[crossing.gt(1)].index[0])
        raise ValueError(
            f"{int(crossing.gt(1).sum())} cluster(s) occur in more than one fold (for example {example!r}); "
            "keep every patient or subject inside one fold."
        )
    multipliers = dict(REGIMES if regimes is None else regimes)
    _check_regimes(multipliers)
    fold_levels = tuple(np.unique(folds).tolist()) if test_folds is None else tuple(test_folds)

    def where(fold, role="test"):
        if isinstance(fold, str) and fold == "test":  # the single split of audit_observational
            return "test" if role == "test" else "training"
        return f"fold {fold}" if role == "test" else f"fold {fold} training"

    findings = check_clusters_given(clusters_given) + check_bootstrap(n_bootstrap, gates)
    arm_scores: dict[tuple, np.ndarray] = {}
    random_scores: dict[tuple, list[np.ndarray]] = {}
    tables_by_fold: dict = {}
    accessibility: list[float] = []
    remedies: list[Remedy] = []
    fold_rows = []
    for index, fold in enumerate(fold_levels):
        test = folds == fold
        train = ~test
        if not test.any():
            raise ValueError(f"Fold {fold!r} has no records.")
        y_train, u_train = y_codes[train], u_codes[train]
        y_test, u_test = y_codes[test], u_codes[test]
        for codes_y, codes_u, role in ((y_train, u_train, "training"), (y_test, u_test, "test")):
            counts = np.zeros((2, 2), dtype=np.int64)
            np.add.at(counts, (codes_y, codes_u), 1)
            if np.any(counts == 0):
                y_cell, u_cell = np.argwhere(counts == 0)[0]
                raise ValueError(
                    f"[{where(fold, role)}] no {role} record has y={y_found[y_cell]!r} and u={u_found[u_cell]!r}; "
                    "every (y, u) combination must be observed to define the regimes."
                )
            findings += check_cells(codes_y, codes_u, where=where(fold, role), role=role, gates=gates)
        h_train, h_test = _fill_missing(h[train], h[test], where(fold, "training")) if impute_missing else (h[train], h[test])
        scaler = StandardScaler().fit(h_train)
        z_train, z_test = scaler.transform(h_train), scaler.transform(h_test)
        heads = {
            EXPOSED: fit_linear_head(z_train, y_train, C=C, tol=1e-7),
            CONTROL: fit_linear_head(z_train, y_train, independence_weights(y_train, u_train), C=C, tol=1e-7),
        }
        findings += check_convergence(all(head.converged for head in heads.values()), where=where(fold, "training"))
        tables_by_fold[fold] = observational_regimes(
            y_codes[train & design], u_codes[train & design], multipliers=multipliers,
            odds_ratio_magnitude=(
                odds_ratio_magnitude[fold] if isinstance(odds_ratio_magnitude, Mapping) else odds_ratio_magnitude
            ),
        )
        findings += check_association(_odds(tables_by_fold[fold]["aligned"]), where=where(fold, "training"), gates=gates)
        findings += check_reversed_weights(
            y_test, u_test, clusters[test], tables_by_fold[fold]["reversed"], where=where(fold), gates=gates
        )

        subspace, probe = conditional_direction(z_train, y_train, u_train, rank=rank, C=C)
        residual_test = z_test - class_means(z_train, y_train)[y_test]
        device_score = probe.predict_proba(subspace.whitening.transform(residual_test))[:, 1]
        accessibility.append(_conditional_auroc(u_test, y_test, device_score))
        if localize is not None:
            subspace = localize(z_train, y_train, u_train, rank=rank, C=C)
            if not isinstance(subspace, Subspace) or subspace.rank != rank:
                raise ValueError(f"localize must return a Subspace of rank {rank}; got {subspace!r:.80}.")
        remedies.append(Remedy(subspace, scaler))

        z_targeted = subspace.remove(z_test)
        controls = random_subspaces(subspace.whitening, rank, n_random, seed=seed + 10_000 * (index + 1) + h.shape[1])
        for name, head in heads.items():
            arm_scores[(fold, name, FULL)] = head.scores(z_test)
            arm_scores[(fold, name, TARGETED)] = head.scores(z_targeted)
            random_scores[(fold, name)] = [head.scores(control.remove(z_test)) for control in controls]
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(train.sum()),
                "n_test": int(test.sum()),
                "heads_converged": all(head.converged for head in heads.values()),
                "aligned_odds_ratio": _odds(tables_by_fold[fold]["aligned"]),
                "conditional_accessibility_auroc": accessibility[-1],
            }
        )

    # Point estimates and bootstrap draws share one set of multiplicities.
    test_rows = np.isin(folds, np.asarray(fold_levels, dtype=folds.dtype))
    positions = np.flatnonzero(test_rows)
    counts = cluster_bootstrap_counts(
        clusters[positions], strata=folds[positions], support=2 * y_codes[positions] + u_codes[positions],
        n_bootstrap=n_bootstrap, seed=seed,
    )
    auc = {}  # (head, representation, regime) -> draws (point at index 0), fold-averaged
    for fold in fold_levels:
        local = folds[positions] == fold
        y_f, u_f = y_codes[folds == fold], u_codes[folds == fold]
        for regime, table in tables_by_fold[fold].items():
            weights = restored_weights(y_f, u_f, counts[:, local], table)
            for head in (EXPOSED, CONTROL):
                for representation in (FULL, TARGETED):
                    draws = weighted_auroc(y_f, arm_scores[(fold, head, representation)], weights)
                    key = (head, representation, regime)
                    auc[key] = auc.get(key, 0.0) + draws / len(fold_levels)

    def g_draws(representation: str) -> np.ndarray:
        shift = {head: auc[(head, representation, "aligned")] - auc[(head, representation, "reversed")] for head in (EXPOSED, CONTROL)}
        return shift[EXPOSED] - shift[CONTROL]

    g_full, g_targeted = g_draws(FULL), g_draws(TARGETED)
    utility = auc[(CONTROL, TARGETED, "independent")] - auc[(CONTROL, FULL, "independent")]
    control_drop = float(auc[(CONTROL, FULL, "aligned")][0] - auc[(CONTROL, FULL, "reversed")][0])
    findings += check_control_drop(control_drop, float(g_full[0]), epsilon=epsilon, gates=gates)

    g_random = np.zeros(n_random)
    for fold in fold_levels:
        y_f, u_f = y_codes[folds == fold], u_codes[folds == fold]
        tables = tables_by_fold[fold]
        for j in range(n_random):
            shift = {}
            for head in (EXPOSED, CONTROL):
                scores = random_scores[(fold, head)][j]
                shift[head] = weighted_auroc(y_f, scores, cell_weights(y_f, u_f, tables["aligned"])) - weighted_auroc(
                    y_f, scores, cell_weights(y_f, u_f, tables["reversed"])
                )
            g_random[j] += (shift[EXPOSED] - shift[CONTROL]) / len(fold_levels)

    aurocs = pd.DataFrame(
        [{"head": k[0], "representation": k[1], "regime": k[2], "auroc": float(v[0])} for k, v in auc.items()]
    )
    return _assemble(
        mode="observational",
        g_full=g_full,
        g_targeted=g_targeted,
        g_random=g_random,
        utility=utility,
        utility_before=float(auc[(CONTROL, FULL, "independent")][0]),
        utility_after=float(auc[(CONTROL, TARGETED, "independent")][0]),
        utility_metric="control-head AUROC, independent regime",
        recover={"conditional_accessibility_auroc": float(np.mean(accessibility))},
        aurocs=aurocs,
        details={"folds": pd.DataFrame(fold_rows), "levels": {"y": y_found, "u": u_found}, "control_drop": control_drop},
        removal=remedies[0] if len(remedies) == 1 else None,  # one removal per fold: nothing single to deploy
        rank=rank,
        epsilon=epsilon,
        delta=delta,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        findings=findings,
    )


def _fill_missing(train: np.ndarray, test: np.ndarray, where: str) -> tuple[np.ndarray, np.ndarray]:
    """Replace NaN in both blocks with the per-column median of the training block."""
    if np.isnan(train).all(axis=0).any():
        column = int(np.flatnonzero(np.isnan(train).all(axis=0))[0])
        raise ValueError(f"[{where}] column {column} has no observed value, so it cannot be imputed.")
    medians = np.nanmedian(train, axis=0)
    return np.where(np.isnan(train), medians, train), np.where(np.isnan(test), medians, test)


def _plain(value):
    """Python scalar for readable error messages (``0`` rather than ``np.int64(0)``)."""

    return value.item() if isinstance(value, np.generic) else value


def _odds(table) -> float:
    return float(table[0, 0] * table[1, 1] / (table[0, 1] * table[1, 0]))


def _conditional_auroc(u, y, score) -> float:
    """Provenance AUROC within each target stratum, averaged equally over strata."""

    values = []
    for label in np.unique(y):
        mask = y == label
        if len(np.unique(u[mask])) == 2:
            values.append(weighted_auroc(u[mask], score[mask], np.ones(mask.sum())))
    return float(np.mean(values)) if values else float("nan")


# --------------------------------------------------------------------------------- paired


@dataclass(frozen=True)
class PairedSplit:
    """Records of one split for a paired audit: one row per (record, view).

    Every record (an EEG recording, an ECG) is observed under every
    provenance view (for example three EEG references), and each observation
    is one row: ``embeddings`` ``(n_rows, d)`` as for :class:`Split`, ``y``
    the record's binary target repeated on each of its rows (any two
    values), ``views`` the view of the row (any labels, the same set for
    every record), and ``records`` the record identity that ties the rows of
    one record together. Records must not be shared between splits.
    ``clusters`` (optional, test split only) groups records that are not
    independent, such as epochs of one recording or trials of one subject; the
    bootstrap then resamples whole clusters instead of records.
    """

    embeddings: np.ndarray
    y: np.ndarray
    views: np.ndarray
    records: np.ndarray
    clusters: np.ndarray | None = None

    def __repr__(self) -> str:
        return (f"PairedSplit({len(np.unique(np.asarray(self.records)))} records x "
                f"{len(np.unique(np.asarray(self.views)))} views, embeddings {tuple(np.shape(self.embeddings))})")


def audit_paired(
    train: PairedSplit,
    test: PairedSplit,
    *,
    val: PairedSplit | None = None,
    p_shortcut: float = 0.6,
    stress_p_shortcut: float | None = None,
    C: float | None = None,
    c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0),
    rank: int | None = None,
    n_random: int = 100,
    epsilon: float = 0.01,
    delta: float = 0.02,
    n_bootstrap: int = 2_000,
    confidence_level: float = 0.95,
    seed: int = 0,
    control_seed: int | None = None,
    view_order: Sequence | None = None,
    y_levels: Sequence | None = None,
    compute_lpi: bool = True,
    whitening: str = "eigh",
    gates: Gates | None = None,
) -> AuditReport:
    """Audit reliance on a provenance factor observed as paired views of each record.

    This is the design of the paper's EEG reference audit. Because every
    record is seen under every view, the association between view and target
    is induced by design (a coupling at fixed marginals) instead of observed,
    and provenance is localized from within-record view contrasts without
    task labels.

    Parameters
    ----------
    train, test : PairedSplit
        Records to fit heads, localization and controls on, and to evaluate.
    val : PairedSplit, optional
        Records to select ``C`` on; required unless ``C`` is given.
    p_shortcut : float
        Strength of the designed association the exposed heads are trained
        under: ``P(view = g | y = 1)`` for shortcut view ``g`` (0.6 in the
        paper; ``1 / K`` would be no association).
    stress_p_shortcut : float, optional
        Association used for the stress regimes, if not ``p_shortcut``.
    C, c_grid : float, sequence
        Inverse regularization of the heads, fixed or selected on ``val`` from
        ``c_grid``.
    rank : int, optional
        Rank of the removed view subspace; defaults to ``K - 1`` for ``K``
        views.
    n_random : int
        Number of rank-matched random controls the removal must beat.
    epsilon, delta : float
        Smallest ``G`` that counts as reliance, and tolerated loss of the
        utility metric (control-head AUROC under the independent coupling).
    n_bootstrap, confidence_level, seed : int, float, int
        Record (or cluster) bootstrap of the test split.
    view_order, y_levels : sequence, optional
        Order of the views and of the two target labels (default: sorted).
    compute_lpi : bool
        Also report calibrated LPI of the views (Recover); needs ``val``.
    whitening : {"eigh", "svd"}
        Whitening used for the localization and the random controls.
    gates : Gates, optional
        Thresholds of the validity checks reported in ``report.findings``.

    Returns
    -------
    AuditReport
        ``print(report)`` explains the verdict; ``report.remedy`` is the
        certified removal.

    Notes
    -----
    Heads use a weighted standardization and logistic regression. ``C`` is
    selected on ``val`` by uniform-coupling AUROC unless given; heads are then
    refitted on train and validation together. The control head is fitted
    under the independent coupling and one exposed head per shortcut view
    under the aligned coupling with ``P(view = g | y = 1) = p_shortcut``;
    ``G`` averages over shortcut views. The rank-``K-1`` subspace and the
    random controls (seeded by ``seed``) are localized on ``train`` only.

    ``stress_p_shortcut`` stresses the heads at a different association than
    they were trained under (default: ``p_shortcut``), for example to trace
    ``G`` against the training association at a fixed stress.
    ``control_seed`` draws the random controls from their own seed (default:
    ``seed``), so a new set of controls leaves the bootstrap unchanged.
    """

    gates = Gates() if gates is None else gates
    findings = check_bootstrap(n_bootstrap, gates)
    splits = {"train": train, "test": test} | ({"val": val} if val is not None else {})
    matrices = {name: _split_matrix(split, name, PairedSplit) for name, split in splits.items()}
    _same_columns(matrices["train"], matrices["test"])
    _labels_seen_in_train(train.y, test.y, "y")
    _labels_seen_in_train(train.views, test.views, "views")
    view_levels = tuple(np.unique(np.asarray(train.views)).tolist()) if view_order is None else tuple(view_order)
    k = len(view_levels)
    rank = k - 1 if rank is None else int(rank)
    encoded = {name: _encode_paired(split, view_levels, y_levels) for name, split in splits.items()}
    for name in ("train", "val"):
        shared = np.intersect1d(encoded[name]["r"], encoded["test"]["r"]) if name in encoded else ()
        if len(shared):
            raise ValueError(
                f"{len(shared)} record(s) occur in both {name} and test (for example {_plain(shared[0])!r}); "
                "keep every record on one side of the split."
            )
    if C is None:
        if val is None:
            raise ValueError("Pass val= to select C, or fix C.")
        C = _select_c(encoded["train"], encoded["val"], k, c_grid, seed)
        findings += check_grid_edge(C, c_grid, name="C")
    fit_rows = _concat(encoded["train"], encoded["val"]) if val is not None else encoded["train"]
    h_fit, y_fit, v_fit = fit_rows["h"], fit_rows["y"], fit_rows["v"]

    def head(table):
        return fit_linear_head(
            h_fit, y_fit, cell_weights(y_fit, v_fit, table), C=C, standardize=True, max_iter=5_000, random_state=seed
        )

    control = head(designed_coupling_table(k, 0, p_shortcut, "independent"))
    exposed = [head(designed_coupling_table(k, g, p_shortcut, "aligned")) for g in range(k)]
    findings += check_convergence(control.converged and all(e.converged for e in exposed), where="heads")

    tr = encoded["train"]
    subspace = paired_subspace(tr["h"], tr["r"], tr["v"], rank=rank, view_order=range(k), whitening=whitening)
    controls = random_subspaces(subspace.whitening, rank, n_random, seed=seed if control_seed is None else control_seed)

    te = encoded["test"]
    representations = {FULL: te["h"], TARGETED: subspace.remove(te["h"])}
    representations.update({("random", j): c.remove(te["h"]) for j, c in enumerate(controls)})
    scores = {(name, rep): model.scores(values) for rep, values in representations.items()
              for name, model in [(CONTROL, control)] + [((EXPOSED, g), e) for g, e in enumerate(exposed)]}

    record_ids, record_codes = np.unique(te["r"], return_inverse=True)
    record_labels = np.zeros(len(record_ids), dtype=np.int64)
    record_labels[record_codes] = te["y"]
    findings += check_class_counts(record_labels, where="test records", gates=gates)
    if test.clusters is None:
        counts = cluster_bootstrap_counts(record_ids, strata=record_labels, n_bootstrap=n_bootstrap, seed=seed)[:, record_codes]
    else:  # whole clusters, keeping every (label, view) cell represented
        test_clusters = np.asarray(test.clusters)
        same_length(embeddings=te["h"], clusters=test_clusters)
        counts = cluster_bootstrap_counts(test_clusters, n_bootstrap=n_bootstrap, seed=seed, support=k * te["y"] + te["v"])

    p_stress = p_shortcut if stress_p_shortcut is None else stress_p_shortcut
    tables = {(g, regime): designed_coupling_table(k, g, p_stress, regime) for g in range(k) for regime in CORE_REGIMES}
    weights = {key: restored_weights(te["y"], te["v"], counts, table) for key, table in tables.items()}

    def auc(name, rep, g, regime, point_only=False):
        if point_only:
            return weighted_auroc(te["y"], scores[(name, rep)], weights[(g, regime)][0])
        return weighted_auroc(te["y"], scores[(name, rep)], weights[(g, regime)])

    def g_value(rep, point_only=False):
        total = 0.0
        for g in range(k):
            exposed_shift = auc((EXPOSED, g), rep, g, "aligned", point_only) - auc((EXPOSED, g), rep, g, "reversed", point_only)
            control_shift = auc(CONTROL, rep, g, "aligned", point_only) - auc(CONTROL, rep, g, "reversed", point_only)
            total = total + (exposed_shift - control_shift) / k
        return total

    g_full, g_targeted = g_value(FULL), g_value(TARGETED)
    g_random = np.array([g_value(("random", j), point_only=True) for j in range(n_random)])
    control_drop = float(np.mean([auc(CONTROL, FULL, g, "aligned", True) - auc(CONTROL, FULL, g, "reversed", True) for g in range(k)]))
    findings += check_control_drop(control_drop, float(np.atleast_1d(g_full)[0]), epsilon=epsilon, gates=gates)
    utility = auc(CONTROL, TARGETED, 0, "independent") - auc(CONTROL, FULL, 0, "independent")

    layout = _layout(te, k)
    details = {
        "C": float(C),
        "flip_rate_exposed": float(np.mean([flip_rate(scores[((EXPOSED, g), FULL)][layout], record_labels) for g in range(k)])),
        "flip_rate_control": flip_rate(scores[(CONTROL, FULL)][layout], record_labels),
        "paired_logit_contrast": {rep: _paired_contrast(control, exposed, representations[rep], layout, record_labels)
                                  for rep in (FULL, TARGETED)},
        "view_order": view_levels,
        "control_drop": control_drop,
        # how often each test row's record is drawn (row 0 is the point estimate), to score other heads on the same draws
        "bootstrap_counts": counts,
    }
    rows = []
    for g in range(k):
        for regime in CORE_REGIMES:
            for name, label in [((EXPOSED, g), EXPOSED), (CONTROL, CONTROL)]:
                for rep in (FULL, TARGETED):
                    rows.append({"shortcut_view": view_levels[g], "head": label, "representation": rep, "regime": regime,
                                 "auroc": auc(name, rep, g, regime, point_only=True)})
    recover = {}
    if compute_lpi and val is not None:
        va = encoded["val"]
        result = _lpi(tr["h"], tr["v"], va["h"], va["v"], te["h"], te["v"],
                      test_clusters=te["r"] if test.clusters is None else np.asarray(test.clusters),
                      n_bootstrap=max(n_bootstrap, 1), confidence_level=confidence_level)
        recover = {"lpi_bits": result.bits, "lpi_ci": (result.ci_low, result.ci_high), "lpi_max_bits": result.baseline_bits}
        details["lpi"] = result
    return _assemble(
        mode="paired",
        g_full=g_full,
        g_targeted=g_targeted,
        g_random=g_random,
        utility=utility,
        utility_before=float(auc(CONTROL, FULL, 0, "independent", True)),
        utility_after=float(auc(CONTROL, TARGETED, 0, "independent", True)),
        utility_metric="control-head AUROC, independent coupling",
        recover=recover,
        aurocs=pd.DataFrame(rows),
        details=details,
        findings=findings,
        removal=Remedy(subspace),
        rank=rank,
        epsilon=epsilon,
        delta=delta,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
    )


def _encode_paired(split: PairedSplit, view_levels, y_levels) -> dict:
    as_embeddings(split.embeddings, name="embeddings")
    h = np.asarray(split.embeddings)  # stored dtype sets the whitening rank threshold
    y, _ = encode(split.y, y_levels)
    v, _ = encode(split.views, view_levels)
    records = np.asarray(split.records)
    same_length(embeddings=h, y=y, views=v, records=records)
    frame = pd.DataFrame({"r": records, "y": y})
    if frame.groupby("r")["y"].nunique().gt(1).any():
        raise ValueError("Every view of a record must carry the same target.")
    return {"h": h, "y": y, "v": v, "r": records}


def _concat(a: dict, b: dict) -> dict:
    overlap = np.intersect1d(a["r"], b["r"])
    if overlap.size:
        raise ValueError(
            f"{overlap.size} record(s) occur in both train and val (for example {_plain(overlap[0])!r}); "
            "keep every record on one side of the split."
        )
    return {key: np.concatenate([a[key], b[key]]) for key in a}


def _select_c(train: dict, val: dict, k: int, c_grid, seed: int) -> float:
    table = designed_coupling_table(k, 0, (1.0 / k + 2.0 / k) / 2.0, "independent")
    train_w = cell_weights(train["y"], train["v"], table)
    val_w = cell_weights(val["y"], val["v"], table)
    aurocs = []
    for c in c_grid:
        model = fit_linear_head(train["h"], train["y"], train_w, C=c, standardize=True, max_iter=5_000, random_state=seed)
        aurocs.append(weighted_auroc(val["y"], model.scores(val["h"]), val_w))
    return float(c_grid[int(np.argmax(aurocs))])


def _layout(split: dict, k: int) -> np.ndarray:
    _, record_codes = np.unique(split["r"], return_inverse=True)
    position = np.empty((int(record_codes.max()) + 1, k), dtype=np.int64)
    position[record_codes, split["v"]] = np.arange(len(split["r"]))
    return position


def _paired_contrast(control, exposed, values, layout, record_labels) -> float:
    """Class-balanced same-record excess logit contrast (paper Eq. 9)."""

    k = layout.shape[1]
    control_logits = control.logits(values)[layout]
    counts = np.bincount(record_labels, minlength=2).astype(np.float64)
    weights = len(record_labels) / (2.0 * counts[record_labels])
    total = 0.0
    for g, model in enumerate(exposed):
        exposed_logits = model.logits(values)[layout]
        others = np.arange(k) != g
        contrast = (exposed_logits[:, g] - exposed_logits[:, others].mean(axis=1)) - (
            control_logits[:, g] - control_logits[:, others].mean(axis=1)
        )
        total += float(np.average(contrast, weights=weights)) / k
    return total


# ---------------------------------------------------------------------------------- shared


def _assemble(*, mode, g_full, g_targeted, g_random, utility, utility_before, utility_after, utility_metric,
              recover, aurocs, details, rank, epsilon, delta, confidence_level, n_bootstrap, findings,
              removal=None) -> AuditReport:
    emit(findings)
    g_full, g_targeted, utility = (np.atleast_1d(np.asarray(x, dtype=np.float64)) for x in (g_full, g_targeted, utility))
    has_draws = n_bootstrap > 0
    g_ci = percentile_interval(g_full[1:], confidence_level) if has_draws else (float("nan"),) * 2
    g_after_ci = percentile_interval(g_targeted[1:], confidence_level) if has_draws else (float("nan"),) * 2
    utility_ci = percentile_interval(utility[1:], confidence_level) if has_draws else (float("nan"),) * 2
    if has_draws:  # audits of one cohort with the same seed share their bootstrap, so these draws pair up
        details = {**details, "bootstrap_draws": {"G": g_full[1:], "G_after": g_targeted[1:], "utility_change": utility[1:]}}
    decision = decide(
        G=float(g_full[0]),
        G_ci_low=g_ci[0] if has_draws else None,
        G_after=float(g_targeted[0]),
        G_random=g_random,
        utility_change_ci_low=utility_ci[0] if has_draws else float(utility[0]),
        epsilon=epsilon,
        delta=delta,
    )
    return AuditReport(
        mode=mode,
        decision=decision,
        G=float(g_full[0]),
        G_ci=g_ci,
        G_after=float(g_targeted[0]),
        G_after_ci=g_after_ci,
        G_random=np.asarray(g_random, dtype=np.float64),
        utility_metric=utility_metric,
        utility_before=utility_before,
        utility_after=utility_after,
        utility_change=float(utility[0]),
        utility_change_ci=utility_ci,
        epsilon=epsilon,
        delta=delta,
        rank=rank,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap,
        recover=recover,
        aurocs=aurocs,
        details=details,
        findings=tuple(findings),
        remedy=removal if decision.verdict is Verdict.REMEDY_CERTIFIED else None,
        removal=removal,
    )


__all__ = ["PairedSplit", "Split", "audit_observational", "audit_observational_crossfit", "audit_paired"]
