"""Embeddings of three acquisition views of each PTB-XL recording, for the paired ECG audit (Table 44).

The same recording is observed as distributed (DIAG, 500 Hz), band-limited to
0.5-40 Hz like a monitor (MON, zero-phase Butterworth), and from PTB-XL's own
100 Hz release brought back to 500 Hz (LOW). Each view goes through the
encoder's unchanged PTB-XL preprocessing. One ECG per patient (18,885 records).

Usage:
    python paper_examples/ptbxl_views_extract.py MODEL DATA_DIR   # MODEL: ecgfounder or merl

On Apple MPS (the default when available, as in the paper) the result is
bit-identical to the paper's embeddings.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CACHE, fetch
from encoders import ecgfounder, merl
from ptbxl_data import one_ecg_per_patient
from ptbxl_extract import default_device

ENCODERS = {"ecgfounder": ecgfounder, "merl": merl}
VIEWS = ("DIAG", "MON", "LOW")
MONITOR_BAND = butter(2, [0.5, 40.0], btype="bandpass", fs=500, output="sos")
CHUNK, BATCH = 256, 8  # the paper's chunking and batch size


def views_path(model: str) -> Path:
    return CACHE / "embeddings" / f"ptbxl_views_{model}.npy"


def load_views(data_dir: Path, filename_hr: str, filename_lr: str):
    high, fields = wfdb.rdsamp(str(data_dir / filename_hr))
    low, low_fields = wfdb.rdsamp(str(data_dir / filename_lr))
    if high.shape != (5000, 12) or low.shape != (1000, 12) or fields["sig_name"] != low_fields["sig_name"]:
        raise ValueError(f"unexpected PTB-XL record layout: {filename_hr}")
    views = {"DIAG": high, "MON": sosfiltfilt(MONITOR_BAND, high, axis=0),
             "LOW": resample_poly(low, 5, 1, axis=0, padtype="line")}
    return views, fields


def main(model: str, data_dir: Path) -> None:
    device = default_device()
    encoder = ENCODERS[model]
    filename = getattr(encoder, "CHECKPOINT_FILE", encoder.CHECKPOINT_URL.split("?")[0].rsplit("/", 1)[-1])
    net = encoder.load(fetch(encoder.CHECKPOINT_URL, CACHE / "checkpoints" / filename, encoder.CHECKPOINT_SHA256), device)
    cohort = one_ecg_per_patient(data_dir)
    out, start = [], time.time()
    for first in range(0, len(cohort), CHUNK):
        rows = cohort.iloc[first:first + CHUNK]
        inputs = []
        for row in rows.itertuples():
            views, fields = load_views(data_dir, row.filename_hr, row.filename_lr)
            inputs += [encoder.preprocess(views[view], fields) for view in VIEWS]
        x = np.stack(inputs)
        h = np.concatenate([encoder.embed(net, x[i:i + BATCH], device) for i in range(0, len(x), BATCH)])
        out.append(h.reshape(len(rows), len(VIEWS), -1))
        print(f"[1/1] {model} views: records {first + len(rows)}/{len(cohort)}, {time.time() - start:.0f} s", flush=True)
    embeddings = np.concatenate(out)
    if not np.isfinite(embeddings).all():
        raise ValueError("non-finite embeddings")
    views_path(model).parent.mkdir(parents=True, exist_ok=True)
    np.save(views_path(model), embeddings)  # (record, view, dim), rows in one_ecg_per_patient() order
    print(f"--- {model} views finished: {embeddings.shape} -> {views_path(model)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ENCODERS:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]))
