# Changelog

## 0.1.3

Changes for a first-time user with a trained model. Audit numbers are unchanged.

- `report.remedy` is the removal the audit evaluated, with its
  standardization: `report.remedy.apply(new_embeddings)` takes raw embeddings
  (a matrix or one vector) and returns them in the same coordinates. The
  summary of a certified audit points to it. `pt.observational_remedy(...)`
  fits the same removal on any records, for deployment after cross-fitting.
- New check `control_head_degrades` (threshold `Gates.max_control_drop`,
  default 0.05 AUROC): the control head itself loses AUROC from aligned to
  reversed, as when the encoder was trained on the associated data. It is a
  warning when the verdict is "no reliance". `report.details["control_drop"]`
  holds the value.
- Embeddings with a single column (logits, one score) are rejected with a
  message that says what to pass. PyTorch tensors are accepted, including
  tensors that require grad or live on a GPU.
- README and tutorial: what to pass as embeddings (with a PyTorch example),
  that the audit fits its own heads, how to apply a certified remedy, and the
  verdict rule. The tutorial no longer states the wrong positive label.
- Docstrings for `Split`, `AuditReport`, `Remedy`, and `Subspace.remove`.

## 0.1.2

Documentation only; same code as 0.1.0. Shorter Status section in the README.

## 0.1.1

Documentation only; same code as 0.1.0.

## 0.1.0

First release: `pip install physiotrace`. Same code as 0.1.0a1.

## 0.1.0a1

First public pre-release.

- `audit_observational(train, test)` and `audit_observational_crossfit(...)`
  for a binary provenance factor naturally associated with a binary target;
  `audit_paired(train, test, val=...)` for records observed under several
  provenance views.
- Recover (calibrated Linear Provenance Information, conditional
  accessibility), Stress (fixed-marginal regimes, excess vulnerability `G`
  with identity-aware bootstrap intervals), Intervene (paired or
  target-conditional localization of any rank), Verify (rank- and
  energy-matched random controls, declared utility margin) and the verdict.
- Validity checks reported as `report.findings` and `PhysioTraceWarning`,
  with thresholds in `pt.Gates`.
- Synthetic data with known shortcuts, a tutorial notebook, and scripts that
  reproduce the published numbers of the PhysioTRACE paper.
