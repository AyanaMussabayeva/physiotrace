"""EEG Motor Movement/Imagery 1.0.0: imagined left- vs right-fist trials under two references.

Runs 4, 8 and 12 of all 109 subjects (imagined left or right fist). Each run is
resampled to 160 Hz where it was recorded at 128 Hz (subjects 88, 92, 100),
band-passed at 7-30 Hz, and cut into 0-3 s trials from cue onset (481 samples).
The 64 channels are then re-referenced to their common average (AVG) and to Cz
(CZREF). Subjects are split 76 / 16 / 17 into train / validation / test by a
seed-7 shuffle.

Usage:
    python paper_examples/motor_data.py download DATA_DIR   # the 327 EDF files used, about 0.8 GB
    python paper_examples/motor_data.py build DATA_DIR      # writes $PHYSIOTRACE_CACHE/motor_trials.npz
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from common import CACHE, fetch, verify_sums

BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0/"
RUNS = ("R04", "R08", "R12")
VIEWS = ("AVG", "CZREF")
LABELS = {"T1": 0, "T2": 1}  # imagined left fist, imagined right fist
SEED, N_TRAIN, N_VAL, SFREQ = 7, 76, 16, 160.0


def trials_path() -> Path:
    return CACHE / "motor_trials.npz"


def files(subjects) -> list[str]:
    return [f"{s}/{s}{run}.edf" for s in subjects for run in RUNS]


def splits(subjects: list[str]) -> dict[str, str]:
    order = list(sorted(subjects))
    np.random.default_rng(SEED).shuffle(order)
    return {s: "train" if i < N_TRAIN else "val" if i < N_TRAIN + N_VAL else "test" for i, s in enumerate(order)}


def run_views(edf: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(trials, 2 views, 64, 481) float32, labels, channel names; the operation order is the paper cache's."""
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    if raw.info["sfreq"] != SFREQ:
        raw.resample(SFREQ, verbose="ERROR")
    raw.filter(7.0, 30.0, verbose="ERROR")
    events, ids = mne.events_from_annotations(raw, verbose="ERROR")
    epochs = mne.Epochs(raw, events, event_id={k: ids[k] for k in LABELS}, tmin=0.0, tmax=3.0, baseline=None,
                        preload=True, verbose="ERROR")
    base = epochs.get_data().astype(np.float32)
    names = [c.rstrip(".").upper() for c in raw.ch_names]
    cz = names.index("CZ")
    views = np.stack([base - base.mean(axis=1, keepdims=True), base - base[:, cz:cz + 1]], axis=1)
    inverse = {v: k for k, v in ids.items()}
    return views, np.array([LABELS[inverse[code]] for code in epochs.events[:, 2]]), names


def build(data_dir: Path) -> None:
    subjects = sorted(p.name for p in data_dir.glob("S[0-9][0-9][0-9]") if p.is_dir())
    if len(subjects) != 109:
        raise ValueError(f"expected 109 subject folders in {data_dir}, found {len(subjects)}")
    verify_sums(data_dir, data_dir / "SHA256SUMS.txt", files(subjects))
    split_of = splits(subjects)
    x, rows, channels, start = [], [], None, time.time()
    for index, subject in enumerate(subjects, 1):
        for run in RUNS:
            views, labels, names = run_views(data_dir / subject / f"{subject}{run}.edf")
            if channels is None:
                channels = names
            elif names != channels:
                raise ValueError(f"{subject}{run}: unexpected channel order")
            x.append(views)
            rows.append(pd.DataFrame({"subject": subject, "run": run, "trial_in_run": np.arange(len(labels)),
                                      "label_id": labels, "split": split_of[subject]}))
        if index % 10 == 0 or index == len(subjects):
            print(f"[1/1] motor trials: records {index}/{len(subjects)}, {time.time() - start:.0f} s", flush=True)
    meta = pd.concat(rows, ignore_index=True)
    meta["pair_id"] = meta.subject + ":" + meta.run + ":" + meta.trial_in_run.astype(str)
    trials_path().parent.mkdir(parents=True, exist_ok=True)
    np.savez(trials_path(), X=np.concatenate(x), channels=np.array(channels),
             **{k: meta[k].to_numpy().astype(str) if meta[k].dtype == object else meta[k].to_numpy() for k in meta})
    print(f"--- motor trials finished: {len(meta)} trials x {len(VIEWS)} views -> {trials_path()}", flush=True)


def main(command: str, data_dir: Path) -> None:
    if command == "download":
        sums = fetch(BASE_URL + "SHA256SUMS.txt", data_dir / "SHA256SUMS.txt")
        for name in files(f"S{i:03d}" for i in range(1, 110)):
            fetch(BASE_URL + name, data_dir / name)
        verify_sums(data_dir, sums, files(f"S{i:03d}" for i in range(1, 110)))
        print(f"downloaded to {data_dir}")
    elif command == "build":
        build(data_dir)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]))
