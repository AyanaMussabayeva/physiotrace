# physiotrace

**Does a task head on your embeddings rely on how the data were recorded?**

`physiotrace` takes the embeddings of a frozen encoder, fits a linear task
head on them, and tests whether that head relies on acquisition provenance:
which of two devices, sites, references, scanners, or batches a record came
from. It certifies a remedy only when the remedy is specific and safe. It
works on embeddings, so any frozen model (EEG, ECG, imaging, omics) can be
audited without retraining.

Two common measurements do not answer this question. Shifted-transfer
benchmarks can fail for unrelated reasons, and a provenance probe shows only
that provenance is decodable, not that a head uses it. PhysioTRACE tests the
head's behavior directly:

| Step | Question | Output |
|---|---|---|
| **Recover** | How decodable is provenance from the embedding? | calibrated Linear Provenance Information (bits per unit) or conditional accessibility AUROC |
| **Stress** | Does a head fitted under the provenance–target association degrade more than a control head when only that association is reversed on the same records? | excess vulnerability `G` with an identity-aware interval |
| **Intervene** | Does removing a train-localized provenance component remove the failure? | `G` after removal |
| **Verify** | Does the removal beat rank- and energy-matched random controls, and keep utility within a declared margin `δ`? | verdict |

Every audit ends in one of three verdicts: **no reliance**, **reliance – remedy
certified**, or **reliance – remedy not certified**.

**New here? Start with the [tutorial](https://github.com/AyanaMussabayeva/physiotrace/blob/main/docs/tutorial.ipynb)**: bring your own
embeddings, choose the settings, read the report, and avoid the mistakes that
make an audit misleading.

## Install

```bash
pip install physiotrace
pip install "physiotrace[plot]"   # with matplotlib, for the tutorial figures
```

Python 3.10–3.13. Tested on every push from the oldest supported dependencies
(numpy 1.24, scipy 1.10, scikit-learn 1.3, pandas 2.0) to the latest.

## What you need

Per record, in the same order:

| | |
|---|---|
| `embeddings` | The representation a task head reads, shape `(n, d)`. For a network this is the output of the layer just before the classification layer, computed with the encoder frozen. Not logits, probabilities, or raw inputs. |
| `y` | The binary target (any two labels). |
| `u` | The binary provenance label (any two labels, for example two devices). With more groups, audit one pair at a time. |
| `clusters` | Who the record belongs to (patient, subject). |

With PyTorch:

```python
model.eval()
rows = []
with torch.no_grad():
    for x, *_ in loader:                 # (x, label, ...) batches, unshuffled: same order as y, u, patient_id
        rows.append(model.encoder(x))    # what your classification layer takes as input
embeddings = torch.cat(rows)             # tensors and arrays both work
# no separate encoder? hook the input of the last layer instead:
# model.fc.register_forward_hook(lambda module, inputs, output: rows.append(inputs[0]))
```

Two things to know before you run it:

* **The audit fits its own heads.** It does not read the head of your model.
  It fits an *exposed* head on your records as they are and a *control* head
  with weights that make provenance independent of the target, and compares
  them. The verdict therefore describes what a linear head on these
  embeddings does.
* **Use records the encoder was not trained on.** If the encoder itself was
  trained or fine-tuned on data with the provenance–target association, the
  shortcut can already be built into the embeddings. The control head then
  degrades too, `G` stays small, and the report says so with the check
  `control_head_degrades`; read `report.aurocs` in that case.

## Quickstart

### Observational data (for example device or site)

```python
import physiotrace as pt

train = pt.Split(embeddings, y, u, clusters=patient_id)   # u: e.g. device A / device B
test = pt.Split(test_embeddings, test_y, test_u, clusters=test_patient_id)
# no data at hand? this gives the output below:
# train, test = pt.synthetic.make_observational(n=8_000, seed=1).train_test(test_fold=0)

report = pt.audit_observational(train, test, epsilon=0.01, delta=0.01)
print(report)
report.verdict        # pt.Verdict.REMEDY_CERTIFIED / REMEDY_NOT_CERTIFIED / NO_RELIANCE
report.to_dict()      # JSON-serializable summary
```

```text
PhysioTRACE audit (observational)
  verdict: reliance, remedy certified
  Recover   conditional_accessibility_auroc = 0.9946
  Stress    G = 0.1384 [0.1228, 0.1539]  (epsilon = 0.01; 95% interval)
  Intervene G after rank-1 removal = -0.0000 [-0.0013, 0.0012]  (100% reduction)
  Verify    specific: yes (beats 100/100 random controls)
            safe: yes (change in control-head AUROC, independent regime: -0.0000 [-0.0004, 0.0003]; lower bound must be >= -0.01)
  Apply     report.remedy.apply(new_embeddings)
```

(Output of [`examples/quickstart_synthetic.py`](https://github.com/AyanaMussabayeva/physiotrace/blob/main/examples/quickstart_synthetic.py), which also shows the other two
verdicts, a cross-fitted audit, and a paired audit. For the other verdicts the
report says what to do instead of `Apply`.)

`y` and `u` can hold any two labels each (strings or numbers). `clusters`
identifies who each record belongs to (patient, subject); it is the bootstrap
unit, and a cluster on both sides of the split is rejected. `epsilon` is the
smallest `G` that counts as reliance and `delta` the tolerated utility loss;
declare both, and the localization `rank`, before looking at test results.

The exposed head is fitted on the natural association and the control head
with independence weights. Provenance is localized conditionally on the
target, so removal does not by default discard population signal that sources
differ in.

To cross-fit over folds instead, as in the paper's PTB-XL audit, give each
record a fold (every patient inside one fold); each fold is evaluated once
with heads and removal fitted on the others:

```python
report = pt.audit_observational_crossfit(embeddings, y, u, folds=folds, clusters=patient_id)
```

### Applying a certified remedy

`report.remedy` is the certified removal, including its standardization. It
takes raw embeddings and returns them in the same coordinates, so the head
you already have reads them unchanged:

```python
import pickle

if report.remedy is not None:                             # set only when the verdict is REMEDY_CERTIFIED
    cleaned = report.remedy.apply(new_embeddings)       # a matrix, or one vector
    pickle.dump(report.remedy, open("remedy.pkl", "wb"))  # keep it next to the model
```

Without a certificate `report.remedy` is `None`; the evaluated removal is
still in `report.removal` for analysis, not for deployment. A cross-fitted
audit fits one removal per fold, so its `report.remedy` is `None` too; fit
the deployed one on all records with
`pt.observational_remedy(embeddings, y, u, rank=1)`, as the report says. The
certificate concerns the ranking (AUROC) of linear heads on these embeddings;
if your own head uses a fixed decision threshold, re-check it on cleaned
validation embeddings.

### Checks

Every report lists validity checks under `report.findings` and in
`print(report)`: too few records in a `(y, u)` cell, a small effective sample
or few effective clusters after reweighting, a very large weight, a stressed
association too weak to test, a head that did not converge, missing clusters,
and too few bootstrap draws. Checks never change the verdict; those of
severity `warning` are also raised as `pt.PhysioTraceWarning`. Thresholds live
in `pt.Gates`, and `pt.Gates.paper()` gives the stricter gates of the paper:

```python
report = pt.audit_observational(train, test, gates=pt.Gates.paper())
```

Common input mistakes fail early with a message that names the split and
the fix: inputs of different lengths, train and test from different layers,
a label in test that never occurs in train, a target with more than two
classes, a provenance factor with more than two groups, a patient (or a
paired record) in two folds or on both sides of the split, or a `(y, u)`
combination with no records.

### Paired views (for example EEG references of the same record)

When every record is observed under every provenance condition, for example
the same EEG under three references, give one row per (record, view): the
embedding, the record's target (repeated on each of its rows), the view, and
the record identity. Split by record into train, validation (to select `C`)
and test:

```python
rows = table[table.split == "train"]   # columns: record_id, view, target, split; embeddings row-aligned
train = pt.PairedSplit(embeddings[rows.index], rows.target, rows.view, rows.record_id)
# val and test the same way
report = pt.audit_paired(train, test, val=val, p_shortcut=0.6, delta=0.02)
```

No association is observed here, so it is induced by design: the exposed
heads are trained with `P(view = g | y = 1) = p_shortcut` for a shortcut view
`g` (`1 / K` would be none), each view serves in turn as the shortcut, and
`G` averages over them. Provenance is localized from within-record view
contrasts without task labels, at rank `K - 1` by default. `report.recover`
gives the calibrated LPI of the views (`lpi_max_bits` is the most it can be),
and `report.details` adds decision flip rates across views and the
same-record logit contrast. Pass `clusters=` on the test split when records
are not independent (epochs of one recording, trials of one subject).

### Building blocks

Every step is also available on its own:

```python
pt.lpi(train_h, train_u, val_h, val_u, test_h, test_u, test_clusters=subject)  # Recover
tables = pt.observational_regimes(y_train, u_train)                             # Stress regimes (0/1 codes)
w = pt.cell_weights(y_test, u_test, tables["reversed"])
pt.weighted_auroc(y_test, scores, w)
subspace, probe = pt.conditional_direction(z_train, y_train, u_train)           # Intervene
subspace.remove(z_test)
pt.random_subspaces(subspace.whitening, rank=1, n=100, seed=0)                  # Verify controls
```

`physiotrace.synthetic` generates embeddings with a known shortcut that
reproduce each of the three verdicts on purpose.

### More options

* `localize=` (`audit_observational_crossfit`, `audit_observational`):
  verify another removal, for example LEACE, in place of the built-in
  localization, with the same heads, stress, controls and bootstrap draws. It
  receives the standardized training embeddings and 0/1 codes and returns a
  `pt.Subspace` of the audited rank.
* `impute_missing=True`: features with missing values (NaN) are filled with
  each fold's training medians.
* `odds_ratio_magnitude=`: stress a weakly associated factor at a strength
  seen elsewhere.
* `stress_p_shortcut=` (`audit_paired`): stress at another association than
  the heads were trained under.
* `report.details["bootstrap_draws"]`: audits of the same records with the
  same `seed` share their bootstrap, so the difference between two encoders
  (or embeddings and hand-crafted features) gets a paired interval. A paired
  report also keeps `bootstrap_counts` to evaluate another metric on the same
  draws.

## Interpreting the result

* Reliance is declared when `G` is at least `epsilon` and the lower bound of
  its interval is above zero. The remedy is certified when `G` after removal
  is below every random control and the lower bound of the utility change is
  at least `-delta`.
* A certified remedy supports the evaluated association and the linear
  intervention, not safety under every deployment shift.
* LPI and accessibility never yield a verdict on their own: a head can ignore
  what a probe decodes.
* Declare `epsilon`, `delta`, the rank, and the number of random controls
  before looking at test results.
* Keep every identity (patient, subject, record) inside one fold and pass it
  as `clusters`; resampling windows or trials instead overstates precision.

## Reproducing the paper

[`paper_examples/`](https://github.com/AyanaMussabayeva/physiotrace/blob/main/paper_examples) reruns the
experiments of the PhysioTRACE paper through this API, from the raw public
datasets (PTB-XL, NMT, HMC, Chapman-Shaoxing-Ningbo, EEG Motor
Movement/Imagery, BNCI ERP/P300): each script downloads and checks the data,
extracts the embeddings, runs the audit, and compares every number with the
paper; the paper's results repository, linked from
https://physiotrace.github.io/, also checks the library against its saved
results without raw data. Each script prints its value
next to the expected one with the tolerance, and
`paper_examples/README.md` notes where and why they differ (for example,
calibrated LPI moves in the fourth decimal because the paper fitted its
probes on float32 embeddings and `physiotrace` fits them in float64).

## Scope

Binary targets, with binary provenance (observational audits,
target-conditional localization of any rank; rank 1 as in the paper) or `K`
paired views. Linear task heads; the certificate concerns their AUROC.

## License

MIT.
