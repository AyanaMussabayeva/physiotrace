"""HMC Sleep Staging Database 1.1: scored 30 s epochs of electrode C4 under three references.

Recordings are split 70/15/15 by a SHA-1 rank of their IDs (seed 7). From each
recording up to 100 evenly spaced scored epochs are kept. F4-M1, C4-M1 and
O2-M1 are low-passed at 35 Hz (IIR), resampled from 256 to 100 Hz (polyphase),
and C4 is re-referenced three ways: to M1 (as recorded), to F4, and to O2. The
task is sleep (N1, N2, N3, REM) against wake.

Usage:
    python paper_examples/hmc_data.py download DATA_DIR   # 13.9 GB zip from PhysioNet
    python paper_examples/hmc_data.py build DATA_DIR      # writes $PHYSIOTRACE_CACHE/hmc_epochs.npz
"""

from __future__ import annotations

import hashlib
import sys
import time
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from common import CACHE, fetch

ZIP_URL = ("https://physionet.org/static/published-projects/hmc-sleep-staging/"
           "haaglanden-medisch-centrum-sleep-staging-database-1.1.zip")
VIEWS = ("C4_M1", "C4_F4", "C4_O2")
SOURCE = ("EEG F4-M1", "EEG C4-M1", "EEG O2-M1")
COEFFICIENTS = np.asarray(((0.0, 1.0, 0.0), (-1.0, 1.0, 0.0), (0.0, 1.0, -1.0)), dtype=np.float32)  # rows: VIEWS
STAGES = {"Sleep stage W": ("W", 0), "Sleep stage N1": ("N1", 1), "Sleep stage N2": ("N2", 2),
          "Sleep stage N3": ("N3", 3), "Sleep stage R": ("REM", 4)}
SEED, FRACTIONS, MAX_EPOCHS, SFREQ, EPOCH = 7, (0.7, 0.15, 0.15), 100, 100.0, 3000


def epochs_path() -> Path:
    return CACHE / "hmc_epochs.npz"


def splits(record_ids: list[str]) -> dict[str, str]:
    """Largest-remainder quotas over a SHA-1 ranking of the recording IDs."""
    raw = np.asarray(FRACTIONS) * len(record_ids)
    counts = np.floor(raw).astype(int)
    remainders = np.round(raw - counts, 12)
    for index in sorted(range(3), key=lambda i: (-remainders[i], i))[: len(record_ids) - counts.sum()]:
        counts[index] += 1
    ranked = sorted(record_ids, key=lambda r: hashlib.sha1(f"sha1_recording_split_v1|{SEED}|{r}".encode()).hexdigest())
    names = np.repeat(("train", "val", "test"), counts)
    return dict(zip(ranked, names))


def scored_epochs(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, skipinitialspace=True)
    frame.columns = [str(c).strip() for c in frame.columns]
    frame["annotation"] = frame["Annotation"].astype(str).str.strip()
    stages = frame[frame.annotation.isin(STAGES)].copy()
    stages["onset_sec"] = pd.to_numeric(stages["Recording onset"])
    stages["epoch_index"] = np.rint(stages.onset_sec.to_numpy(float) / 30.0).astype(np.int64)
    stages["label_id"] = stages.annotation.map(lambda a: STAGES[a][1]).astype(np.int64)
    stages = stages.sort_values("onset_sec").reset_index(drop=True)
    if len(stages) > MAX_EPOCHS:  # evenly spaced, as in the paper's cache
        stages = stages.iloc[np.unique(np.round(np.linspace(0, len(stages) - 1, MAX_EPOCHS)).astype(np.int64))]
    return stages.reset_index(drop=True)


def recording_views(edf: Path, epochs: pd.DataFrame) -> np.ndarray:
    """(epochs, 3 views, 3000) float32 for the selected scored epochs of one recording."""
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
    raw.pick(list(SOURCE))
    raw.reorder_channels(list(SOURCE))
    raw.load_data(verbose="ERROR")
    raw.filter(l_freq=None, h_freq=35.0, method="iir", verbose="ERROR")
    raw.resample(SFREQ, method="polyphase", verbose="ERROR")
    source = np.empty((len(epochs), 3, EPOCH), dtype=np.float32)
    for position, onset in enumerate(epochs.onset_sec):
        start = int(round(float(onset) * SFREQ))
        source[position] = raw.get_data(picks=list(SOURCE), start=start, stop=start + EPOCH).astype(np.float32)
    raw.close()
    return np.einsum("vc,ect->evt", COEFFICIENTS, source, optimize=True).astype(np.float32, copy=False)


def build(data_dir: Path) -> None:
    lines = (data_dir / "RECORDS").read_text().split()
    edfs = {Path(line).stem: data_dir / line for line in lines
            if line.lower().endswith(".edf") and not Path(line).stem.endswith("_sleepscoring")}
    records = sorted(edfs)
    split_of = splits(records)
    x, rows, start = [], [], time.time()
    for index, record in enumerate(records, 1):
        epochs = scored_epochs(edfs[record].with_name(f"{record}_sleepscoring.txt"))
        x.append(recording_views(edfs[record], epochs))
        rows.append(epochs.assign(record_id=record, split=split_of[record])[
            ["record_id", "split", "epoch_index", "onset_sec", "label_id"]])
        if index % 10 == 0 or index == len(records):
            print(f"[1/1] HMC epochs: records {index}/{len(records)}, {time.time() - start:.0f} s", flush=True)
    meta = pd.concat(rows, ignore_index=True)
    epochs_path().parent.mkdir(parents=True, exist_ok=True)
    np.savez(epochs_path(), X=np.concatenate(x), **{k: meta[k].to_numpy().astype(str) if meta[k].dtype == object
                                                    else meta[k].to_numpy() for k in meta})
    print(f"--- HMC epochs finished: {len(meta)} epochs x {len(VIEWS)} views -> {epochs_path()}", flush=True)


def main(command: str, data_dir: Path) -> None:
    if command == "download":
        archive = fetch(ZIP_URL, CACHE / "downloads" / Path(ZIP_URL).name)
        with zipfile.ZipFile(archive) as bundle:
            prefix = bundle.namelist()[0].split("/")[0] + "/"
            for member in bundle.infolist():
                target = data_dir / member.filename.removeprefix(prefix)
                if not member.is_dir() and not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(bundle.read(member))
        print(f"extracted to {data_dir}")
    elif command == "build":
        build(data_dir)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]))
