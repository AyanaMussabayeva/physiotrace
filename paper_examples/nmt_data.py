"""NMT Scalp EEG Dataset: windows under three EEG references (AVG, CZREF, LE).

Each recording is band-passed 0.5-45 Hz (IIR), resampled to 100 Hz, and
re-referenced three ways over the 18 scalp channels: common average over the
18 channels plus Cz (AVG), Cz (CZREF), and linked ears A1/A2 (LE). Up to 8
evenly spaced 2 s windows (1 s stride) are kept per recording and view.

Usage:
    python paper_examples/nmt_data.py DATA_DIR     # writes $PHYSIOTRACE_CACHE/nmt_windows.npz

Build the windows with NumPy 2, as the paper did: NumPy 1.26 rounds a few
hundred samples one float32 step differently.

The dataset (about 14 GB of EDF files, CC BY-SA 4.0) is distributed by its
authors at https://dll.seecs.nust.edu.pk/downloads/ and must be downloaded
from there; DATA_DIR is the folder that holds Labels.csv.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from common import CACHE

VIEWS = ("AVG", "CZREF", "LE")
OUTPUT = ("FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "PZ")
REQUIRED = OUTPUT + ("CZ", "A1", "A2")
SFREQ, WINDOW, STRIDE, MAX_WINDOWS = 100.0, 200, 100, 8


def windows_path() -> Path:
    return CACHE / "nmt_windows.npz"


def _name(channel: str) -> str:
    return channel.upper().replace("EEG ", "").replace("-REF", "").replace("-LE", "").replace(" ", "").replace(".", "")


def _starts(n_times: int) -> np.ndarray:
    if n_times <= WINDOW:
        return np.array([0])
    starts = list(range(0, n_times - WINDOW + 1, STRIDE))
    if starts[-1] != n_times - WINDOW:
        starts.append(n_times - WINDOW)
    starts = np.asarray(starts)
    if len(starts) > MAX_WINDOWS:
        starts = starts[np.unique(np.round(np.linspace(0, len(starts) - 1, MAX_WINDOWS)).astype(int))]
    return starts


def record_views(path: Path) -> dict[str, np.ndarray]:
    """{view: (windows, 18, 200) float32} for one EDF recording."""
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    available = {_name(name): name for name in raw.ch_names}
    if any(name not in available for name in REQUIRED):
        return {}  # the paper skips recordings without all 21 channels
    selected = [available[name] for name in REQUIRED]
    raw.pick(selected)
    raw.reorder_channels(selected)
    raw.filter(l_freq=0.5, h_freq=45.0, method="iir", verbose="ERROR")
    raw.resample(SFREQ, verbose="ERROR")
    data = dict(zip(REQUIRED, raw.get_data().astype(np.float32)))
    scalp = np.stack([data[name] for name in OUTPUT])
    references = {"AVG": np.stack([data[name] for name in OUTPUT + ("CZ",)]).mean(axis=0, keepdims=True),
                  "CZREF": data["CZ"][None], "LE": ((data["A1"] + data["A2"]) / 2.0)[None]}
    out = {}
    for view in VIEWS:
        signal = (scalp - references[view]).astype(np.float32)
        windows = []
        for start in _starts(signal.shape[1]):
            window = signal[:, start:start + WINDOW]
            if window.shape[1] < WINDOW:  # short recording: repeat the last sample
                window = np.concatenate([window, np.repeat(window[:, -1:], WINDOW - window.shape[1], axis=1)], axis=1)
            windows.append(window)
        out[view] = np.stack(windows).astype(np.float32)
    return out


def main(data_dir: Path) -> None:
    labels = pd.read_csv(data_dir / "Labels.csv")
    x, rows, start = [], [], time.time()
    for index, row in enumerate(labels.itertuples(index=False), 1):
        path = data_dir / str(row.label) / str(row.loc) / str(row.recordname)
        views = record_views(path) if path.exists() else {}  # as in the paper, listed but missing files are skipped
        for view in views:
            x.append(views[view])
            rows += [{"recordname": row.recordname, "label_id": int(row.label == "abnormal"), "source_split": row.loc,
                      "group": view, "window_index": w} for w in range(len(views[view]))]
        if index % 100 == 0 or index == len(labels):
            print(f"[1/1] NMT windows: records {index}/{len(labels)}, {time.time() - start:.0f} s", flush=True)
    meta = pd.DataFrame(rows)
    windows_path().parent.mkdir(parents=True, exist_ok=True)
    columns = {k: meta[k].to_numpy().astype(str) if meta[k].dtype == object else meta[k].to_numpy() for k in meta}
    np.savez(windows_path(), X=np.concatenate(x), **columns)
    print(f"--- NMT windows finished: {sum(len(a) for a in x)} windows -> {windows_path()}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
