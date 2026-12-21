# Changelog

## 0.1.3

Changes for a first-time user with a trained model. Audit numbers are unchanged,
except that `audit_paired` now draws 100 random controls by default (was 10).

- `report.remedy` is the certified removal, with its standardization:
  `report.remedy.apply(new_embeddings)` takes raw embeddings (a matrix or one
  vector) and returns them in the same coordinates. It is `None` unless the
  verdict is `REMEDY_CERTIFIED`; `report.removal` keeps the evaluated removal
  for analysis (for example a custom utility metric) whatever the verdict.
  `pt.observational_remedy(...)` fits the same removal on any records, for
  deployment after cross-fitting.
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
- `report.details["bootstrap_draws"]` holds the bootstrap draws of `G`,
  `G_after` and `utility_change`. Audits of the same records with the same
  seed share their draws, so the difference of two audits (two encoders, or
  embeddings against hand-crafted features) gets a paired interval. A
  paired audit also returns `bootstrap_counts`, so another metric (for
  example a different utility guardrail) can be evaluated on the same draws.
- `audit_paired(..., stress_p_shortcut=...)` stresses the heads at another
  association than they were trained under, and `control_seed=...` draws the
  random controls from their own seed. Defaults leave every number unchanged.
- `PairedSplit(..., clusters=...)` on the test split resamples whole clusters
  (recordings, subjects) in the bootstrap instead of single records.
- `audit_observational_crossfit(..., impute_missing=True)` accepts features
  with missing values and fills them with the median of each fold's training
  records.
- `audit_observational_crossfit(..., localize=...)` verifies another removal
  (for example LEACE) in place of the target-conditional localization, with
  the same heads, stress, bootstrap draws and Recover number.
- Works with scikit-learn 1.10 and later, which renamed `C` to `alpha = 1 / C`
  in `LogisticRegression` (same fits; no deprecation warnings).
- `audit_paired` draws 100 random controls by default, as the observational
  audit does, and rejects records that occur in both test and train or
  validation.
- Input mistakes name the split and the fix: inputs of different lengths,
  train and test with different numbers of columns, test labels that never
  occur in train, clusters given for only one split, a misspelled option, or
  a `Split` passed where a `PairedSplit` is expected. `audit_observational`
  with `impute_missing=True` accepts embeddings with missing values.
- `pt.conditional_direction` and `pt.observational_remedy` accept any labels,
  like the audits; the weight functions explain how to encode labels.
- The printed report says what to do next for every verdict (apply, fit one
  removal after cross-fitting, or do not deploy), states the utility rule in
  plain words, and the checks suggest a fix.
- Docstrings for `audit_paired`, `PairedSplit`, `Verdict`, `LPIResult`,
  `Finding` and `lpi`; short `repr` for reports, splits and removals; README
  sections on paired data, further options and reproducing the paper.
- `validation/` (checks against the paper's saved artifacts) moved to the
  paper's results repository, where those artifacts live; `paper_examples/`
  replaces it here.
- `paper_examples/` reruns the paper's experiments from the raw public
  datasets through the public API and compares every number with the paper.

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
