# Reproducing the PhysioTRACE paper with `physiotrace`

These scripts rerun the experiments of *PhysioTRACE: Provenance-Aware Stress
Tests for Physiological Foundation Models* through the public `physiotrace`
API, starting from the raw public datasets. Each script downloads what it needs
(datasets from PhysioNet, checkpoints from their official sources, all checked
against SHA-256), extracts frozen embeddings, runs the audit, and compares
every number with the paper. It exits non-zero if a number differs by more than
the stated tolerance.

Nothing derived from the datasets is stored in this repository except the
numbers to compare against, in `expected/`.

The transfer benchmark (training the shared-backbone encoders and their
transfer AUROC), the audit of end-to-end fine-tuned CBraMod, and a few other
appendix analyses are not rerun here. Their code and outputs are in the
paper's results repository, linked from https://physiotrace.github.io/.

Two known differences from the printed numbers:

* Calibrated LPI (`erp_lpi.py`, `ptbxl_lpi.py`, the LPI rows of
  `nmt_resnet_audit.py`): the paper fitted its probes on the float32
  embeddings as stored, `physiotrace` converts them to float64 first. LPI
  then moves in the fourth decimal (validation occasionally selects another
  `C`), so `expected/` holds the library's values; with float32 kept, the
  paper's numbers are reproduced to 1e-8.
* CLEF-Small device audit (`ptbxl_device_audit.py clef`): one nearly
  degenerate embedding direction is dropped when whitening in float32 (the
  paper) and kept in float64, which moves the numbers by up to 4e-4; the
  verdicts are unchanged.

## Setup

```bash
pip install physiotrace
pip install -r paper_examples/requirements.txt    # torch, wfdb for the encoders
export PHYSIOTRACE_CACHE=~/.cache/physiotrace-paper   # checkpoints, downloads, embeddings (default)
```

Run the scripts from the repository root. Each audit sets the number of BLAS
threads its paper run used (one for most, four for Chapman): weakly regularized
probes move in the third decimal when BLAS splits sums differently. Datasets can be processed one at a
time: once a dataset's embeddings are extracted, its raw files are no longer
needed.

## PTB-XL (ECG)

PTB-XL 1.0.1 (1.8 GB zip, CC BY 4.0). Encoders: ECGFounder (12 leads),
CLEF-Small (lead II) and MERL (12 leads).

```bash
python paper_examples/ptbxl_data.py download data/ptbxl      # or `check` an existing copy
python paper_examples/ptbxl_extract.py ecgfounder data/ptbxl  # also clef, merl
python paper_examples/ptbxl_device_audit.py ecgfounder data/ptbxl
```

| Script | Paper | Needs |
|---|---|---|
| `ptbxl_device_audit.py MODEL` | Table 1 (ECG rows), Tables 15 and 16; MERL rows of Table 39 | `ptbxl_extract.py MODEL` |
| `ptbxl_sensitivity.py` | Table 18 (metadata controls), joint cohort of Appendix K.6 | PTB-XL only |
| `ptbxl_rank_sweep.py MODEL` | Table 39 | `ptbxl_extract.py MODEL` |
| `ptbxl_leace.py` | Table 38 (LEACE in place of our localization, `localize=`), its row in Table 41 | `ptbxl_extract.py ecgfounder` and `clef`; checks the official LEACE too if `concept-erasure==0.2.4` is installed |
| `ptbxl_positive_control.py` | Table 40 | `ptbxl_extract.py ecgfounder` and `clef`; downloads the PTB-XL+ 12SL features (93 MB) |
| `ptbxl_views_audit.py MODEL` | Table 44 | `ptbxl_views_extract.py MODEL` (`ecgfounder`, `merl`) |
| `ptbxl_lpi.py` | PTB rows of Tables 3, 5, 6 and 7 (calibrated site LPI, naive intervals, diagnostics) | `ptbxl_site_extract.py` for `resnet`, `ecgfounder` and `merl` |

The LPI rows use the paper's three-site cohort (`site_cohort()` in
`ptbxl_data.py`: 10,487 ECGs, 1,324 test patients) and its 25 trained
ResNets (five objectives, encoder seeds 7, 13, 23, 42, 52), read from
`$PHYSIOTRACE_CACHE/checkpoints/ptbxl_resnet/` with SHA-256 checks. The
paper computed the frozen ECGFounder and MERL embeddings of this cohort on
CPU, so `ptbxl_site_extract.py` does too (about 15 min each).

The paired audits use `paired.py`, which adds the paper's utility guardrail
(per-view task heads, evaluated on the audit's own bootstrap draws) to
`physiotrace.audit_paired`.

The paper's embeddings were computed on Apple silicon (MPS, the default when
available); there the extracted embeddings are bit-identical to them. On CPU
they differ by about 3e-6 (relative 3e-7).

## NMT (EEG)

The NMT Scalp EEG Dataset (about 14 GB of EDF files, CC BY-SA 4.0) is
distributed by its authors at https://dll.seecs.nust.edu.pk/downloads/;
download it there and pass the folder that holds `Labels.csv`.

```bash
python paper_examples/nmt_data.py data/nmt              # NumPy 2: windows under three references (about 10 min)
python paper_examples/nmt_extract.py labram             # braindecode 1.2.0
python paper_examples/nmt_extract.py cbramod            # braindecode 1.5.1, also biot
python paper_examples/nmt_pfm_audit.py cbramod data/nmt # also biot, labram
python paper_examples/nmt_resnet_audit.py               # the paper's own encoders
```

| Script | Paper | Needs |
|---|---|---|
| `nmt_pfm_audit.py MODEL` | Table 1 (CBraMod, BIOT, LaBraM), Table 36 | `nmt_data.py`, `nmt_extract.py MODEL` |
| `nmt_resnet_audit.py` | seed-level NMT table, Table 1 NMT columns | downloads `nmt_resnet_d128_embeddings.npz` (27 MB) |
| `nmt_sensitivity.py MODEL [PART]` | Table 37, Figure 9, Table 41 (residual bound) | as `nmt_pfm_audit.py` |

The windows match the paper's bit for bit when built with NumPy 2 (the paper
used 2.3); NumPy 1.26 rounds about 500 of 206 million samples one float32 step
differently. LaBraM was run with Braindecode 1.2.0 and CBraMod and BIOT with Braindecode
1.5.1, which changed the model interfaces; use one environment for each. The
paper's own ResNet encoders (task-only and task-plus-reconstruction, d = 128)
were not kept, so their embeddings for seeds 13, 23, 31 and 47 are attached
to this repository's GitHub release `paper-assets-1` (derived from NMT, CC
BY-SA 4.0). The paper's fifth seed (7) was trained in an earlier run that kept
only its head predictions; those are in the paper's artifact repository, and
the paper's five-seed means use them. Retraining seed 7 with the same code
gives a close but not identical encoder (G 0.2028 vs 0.2025 task-only, 0.2274
vs 0.2318 with reconstruction, where validation picks C = 1 instead of 10;
same verdicts), so it is not substituted.

## Chapman-Shaoxing-Ningbo (ECG)

PhysioNet ecg-arrhythmia 1.0.0 (2.5 GB zip, CC BY 4.0).

```bash
python paper_examples/chapman_data.py download data/chapman
python paper_examples/chapman_data.py cohort data/chapman    # quality control of 45,152 records, cohort of 20,000
python paper_examples/chapman_extract.py ecgfounder data/chapman   # also merl; CPU, about 30 min each
python paper_examples/chapman_audit.py ecgfounder
```

| Script | Paper | Needs |
|---|---|---|
| `chapman_audit.py MODEL` | Table 45 | `chapman_data.py cohort`, `chapman_extract.py MODEL` |

## HMC (EEG, sleep)

HMC Sleep Staging Database 1.1 (13.9 GB zip, CC BY 4.0).

```bash
python paper_examples/hmc_data.py download data/hmc     # or use an existing copy
python paper_examples/hmc_data.py build data/hmc        # NumPy 2: scored epochs under three references of C4
python paper_examples/hmc_extract.py cbramod            # Braindecode 1.5.1, also biot, labram
python paper_examples/hmc_audit.py cbramod
```

| Script | Paper | Needs |
|---|---|---|
| `hmc_audit.py MODEL` | Table 43, HMC rows: epoch and recording bootstrap | `hmc_data.py build`, `hmc_extract.py MODEL` |

Table 17 (frozen-encoder transfer between references, five probe fits) is a
transfer benchmark rather than a PhysioTRACE audit, so it is not rerun here.

## EEG Motor Movement/Imagery (EEG)

PhysioNet EEG Motor Movement/Imagery 1.0.0 (ODC-BY 1.0); only runs 4, 8 and 12
of the 109 subjects are used (327 EDF files, 0.8 GB).

```bash
python paper_examples/motor_data.py download data/motor  # or use an existing copy
python paper_examples/motor_data.py build data/motor     # NumPy 2: imagery trials under AVG and Cz references
python paper_examples/motor_extract.py cbramod           # Braindecode 1.5.1, also biot; labram: Braindecode 1.2.0
python paper_examples/motor_audit.py cbramod
```

| Script | Paper | Needs |
|---|---|---|
| `motor_audit.py MODEL` | Additional paired-reference EEG datasets, motor imagery: trial and subject bootstrap | `motor_data.py build`, `motor_extract.py MODEL` |

Each extraction takes about 25 minutes on CPU.

## ERP/P300 (EEG, BNCI Horizon)

BNCI 008-2014 (ALS P300 speller) and 009-2014 (overt P300 speller and covert
GeoSpell), 28 MAT files, 0.7 GB.

```bash
python paper_examples/erp_data.py download data/erp
python paper_examples/erp_data.py build data/erp
python paper_examples/erp_extract.py resnet             # the 25 trained shared-backbone checkpoints (MPS)
python paper_examples/erp_extract.py cbramod            # Braindecode 1.5.1, also biot; labram: Braindecode 1.2.0
python paper_examples/erp_lpi.py
```

| Script | Paper | Needs |
|---|---|---|
| `erp_lpi.py` | ERP rows of Tables 3, 5, 6 and 7 (calibrated LPI, naive intervals, diagnostics) and the leave-one-subject-out ranges | `erp_data.py build`, `erp_extract.py` for all four models |

`erp_extract.py resnet` reads the paper's trained checkpoints from
`$PHYSIOTRACE_CACHE/checkpoints/erp_resnet/` and checks their SHA-256. OOD and
worst-pair AUROC come from the transfer benchmark and are not rerun here.

## Third-party code

`encoders/` contains inference-only copies of the official model definitions:
ECGFounder (MIT), CLEF-Small (BSD 3-Clause Clear, see `encoders/CLEF_LICENSE.txt`)
and MERL (MIT, notice in `encoders/merl.py`). Checkpoints are not
redistributed; each is downloaded from its official source and used under its
published terms.
