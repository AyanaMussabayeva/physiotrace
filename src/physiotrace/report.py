"""The audit report returned by :func:`physiotrace.audit_observational` and :func:`physiotrace.audit_paired`."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .intervene import Remedy
from .verify import Decision, Verdict


@dataclass(frozen=True)
class AuditReport:
    """Result of an audit; ``print(report)`` gives the summary.

    The audit fits its own two linear heads on the embeddings: an exposed head
    on the association as it is in the training records, and a control head
    with weights that make provenance independent of the target. ``G`` is how
    much more AUROC the exposed head loses than the control head when only
    the association is reversed on the same test records.

    ``verdict`` is ``NO_RELIANCE`` unless ``G >= epsilon`` and the lower bound
    of ``G_ci`` is above zero. The remedy is certified when ``G_after`` is
    below every value in ``G_random`` and the lower bound of
    ``utility_change_ci`` is at least ``-delta``.

    ``recover`` holds the conditional provenance AUROC within each target
    class (observational), or the calibrated LPI of the views with its
    interval and ``lpi_max_bits``, the most LPI can be (paired).

    ``remedy`` is the certified removal: ``report.remedy.apply(new_embeddings)``
    applies it. It is ``None`` unless the verdict is ``REMEDY_CERTIFIED``, and
    for a cross-fitted audit with several folds, which fits one removal per
    fold (see :func:`physiotrace.observational_remedy`). ``removal`` is the
    evaluated removal whatever the verdict, for analysis only, for example to
    evaluate another utility metric; do not deploy it unless certified. ``aurocs`` holds every head's
    AUROC in every regime, ``findings`` the validity checks, ``details`` the
    label coding (``levels``), per-fold or paired extras, and the bootstrap
    draws of ``G``, ``G_after`` and ``utility_change`` (``bootstrap_draws``);
    audits of the same records with the same ``seed`` share their draws, so
    differences between them are paired. A paired audit also keeps
    ``bootstrap_counts``, the multiplicity of each test row in each draw (row
    0 is the point estimate), to evaluate other metrics on the same draws.
    """

    mode: str
    decision: Decision
    G: float
    G_ci: tuple[float, float]
    G_after: float
    G_after_ci: tuple[float, float]
    G_random: np.ndarray
    utility_metric: str
    utility_before: float
    utility_after: float
    utility_change: float
    utility_change_ci: tuple[float, float]
    epsilon: float
    delta: float
    rank: int
    confidence_level: float
    n_bootstrap: int
    recover: dict
    aurocs: pd.DataFrame
    details: dict = field(default_factory=dict)
    findings: tuple = ()
    remedy: Remedy | None = None
    removal: Remedy | None = None

    @property
    def verdict(self) -> Verdict:
        return self.decision.verdict

    def to_dict(self) -> dict:
        """Flat, JSON-serializable summary."""

        d = self.decision
        return {
            "mode": self.mode,
            "verdict": self.verdict.value,
            "reliance": d.reliance,
            "specific": d.specific,
            "safe": d.safe,
            "G": self.G,
            "G_ci": list(self.G_ci),
            "G_after": self.G_after,
            "G_after_ci": list(self.G_after_ci),
            "G_reduction_fraction": self.G_reduction_fraction,
            "random_controls_beaten": d.random_controls_beaten,
            "random_controls_total": d.random_controls_total,
            "specificity_p_value": d.specificity_p_value,
            "utility_metric": self.utility_metric,
            "utility_before": self.utility_before,
            "utility_after": self.utility_after,
            "utility_change": self.utility_change,
            "utility_change_ci": list(self.utility_change_ci),
            "epsilon": self.epsilon,
            "delta": self.delta,
            "rank": self.rank,
            "confidence_level": self.confidence_level,
            "n_bootstrap": self.n_bootstrap,
            "recover": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.recover.items()},
            "findings": [
                {"code": f.code, "severity": f.severity, "where": f.where, "message": f.message,
                 "value": f.value, "threshold": f.threshold}
                for f in self.findings
            ],
        }

    @property
    def G_reduction_fraction(self) -> float:
        return float((self.G - self.G_after) / self.G) if self.G != 0 else float("nan")

    def summary(self) -> str:
        d = self.decision
        level = int(round(100 * self.confidence_level))

        def ci(interval) -> str:
            low, high = interval
            return "" if not np.isfinite(low) else f" [{low:.4f}, {high:.4f}]"

        lines = [f"PhysioTRACE audit ({self.mode})", f"  verdict: {self.verdict}"]
        recover = ", ".join(
            f"{key} = {value:.4f}" for key, value in self.recover.items() if isinstance(value, float)
        )
        if recover:
            lines.append(f"  Recover   {recover}")
        lines.append(f"  Stress    G = {self.G:.4f}{ci(self.G_ci)}  (epsilon = {self.epsilon:g}; {level}% interval)")
        if not d.reliance:
            lines.append("  Intervene / Verify not reached: no reliance detected.")
            return "\n".join(lines + self._finding_lines())
        lines.append(
            f"  Intervene G after rank-{self.rank} removal = {self.G_after:.4f}{ci(self.G_after_ci)}"
            f"  ({100 * self.G_reduction_fraction:.0f}% reduction)"
        )
        lines.append(
            f"  Verify    specific: {'yes' if d.specific else 'no'}"
            f" (beats {d.random_controls_beaten}/{d.random_controls_total} random controls)"
        )
        lines.append(
            f"            safe: {'yes' if d.safe else 'no'}"
            f" (change in {self.utility_metric}: {self.utility_change:+.4f}{ci(self.utility_change_ci)};"
            f" lower bound must be >= -{self.delta:g})"
        )
        if self.remedy is not None:
            lines.append("  Apply     report.remedy.apply(new_embeddings)")
        elif d.specific and d.safe:  # certified, but one removal per fold
            lines.append(f"  Deploy    fit one removal on all records: pt.observational_remedy(embeddings, y, u, rank={self.rank})")
        else:
            lines.append("  Next      do not deploy this removal (report.removal is for analysis only); retrain the head "
                         "with independence weights, or reduce the association in the training data")
        return "\n".join(lines + self._finding_lines())

    def _finding_lines(self) -> list[str]:
        if not self.findings:
            return []
        ordered = sorted(self.findings, key=lambda f: f.severity != "warning")
        return ["  Checks"] + [f"    - {finding}" for finding in ordered]

    def __str__(self) -> str:
        return self.summary()

    __repr__ = __str__  # a notebook shows the summary, not every array


__all__ = ["AuditReport"]
