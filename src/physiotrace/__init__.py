"""PhysioTRACE: behavioral audit of provenance reliance in frozen-encoder task heads.

Recover how decodable provenance is, Stress fixed heads by reversing only the
provenance--target association, Intervene by removing a train-localized
provenance component, and Verify the remedy against matched random controls
within a declared utility margin.
"""

from . import bootstrap, intervene, metrics, recover, stress, synthetic, weights
from .audit import PairedSplit, Split, audit_observational, audit_observational_crossfit, audit_paired
from .diagnostics import Finding, Gates, PhysioTraceWarning
from .intervene import (
    Remedy,
    Subspace,
    Whitening,
    conditional_direction,
    observational_remedy,
    paired_subspace,
    random_subspaces,
)
from .metrics import weighted_auroc
from .recover import LPIResult, fit_calibrated_probe, lpi
from .report import AuditReport
from .stress import excess_vulnerability, regime_aurocs
from .verify import Verdict
from .weights import (
    cell_weights,
    designed_coupling_table,
    fixed_marginal_table,
    independence_weights,
    observational_regimes,
)

try:
    from importlib.metadata import PackageNotFoundError, version as _version

    __version__ = _version("physiotrace")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0+unknown"

__all__ = [
    "AuditReport",
    "Finding",
    "Gates",
    "PhysioTraceWarning",
    "Remedy",
    "Split",
    "audit_observational_crossfit",
    "LPIResult",
    "PairedSplit",
    "Subspace",
    "Verdict",
    "Whitening",
    "audit_observational",
    "audit_paired",
    "bootstrap",
    "cell_weights",
    "conditional_direction",
    "designed_coupling_table",
    "excess_vulnerability",
    "fit_calibrated_probe",
    "fixed_marginal_table",
    "independence_weights",
    "intervene",
    "lpi",
    "observational_remedy",
    "metrics",
    "observational_regimes",
    "paired_subspace",
    "random_subspaces",
    "recover",
    "regime_aurocs",
    "stress",
    "synthetic",
    "weighted_auroc",
    "weights",
]
