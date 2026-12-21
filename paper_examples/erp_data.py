"""ERP/P300 across three BNCI Horizon datasets: ALS P300 speller, overt P300 speller, covert GeoSpell.

BNCI 008-2014 (eight ALS patients) and 009-2014 (ten healthy participants, each
recorded with an overt matrix speller "S" and a covert GeoSpell "G"). From every
stimulus onset, 205 samples at 256 Hz of channels Fz, Cz, Pz, Oz, P3, P4, PO7,
PO8 are kept, taken every second sample (103 samples) and centred per channel.
The task is target vs non-target; the provenance group is the dataset. Splits
are by participant: ALS A06 validation, A07-A08 test; healthy A08 validation,
A09-A10 test (both of their healthy datasets), the rest training.

Usage:
    python paper_examples/erp_data.py download DATA_DIR   # 28 MAT files, 0.7 GB
    python paper_examples/erp_data.py build DATA_DIR      # writes $PHYSIOTRACE_CACHE/erp_trials.npz
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

from common import CACHE, fetch, sha256

BASE_URL = "https://bnci-horizon-2020.eu/database/data-sets/"
GROUPS = ("als_p300", "overt_p300", "covert_geospell")
CHANNELS = ("Fz", "Cz", "Pz", "Oz", "P3", "P4", "PO7", "PO8")
EPOCH_SAMPLES = 205
SPLITS = {"als": ({"A06"}, {"A07", "A08"}), "healthy": ({"A08"}, {"A09", "A10"})}  # (validation, test)
SHA256 = {
    "008-2014/A01.mat": "cdf9bca4f48c61ee9c9ba998382a4e84392918c9dbc5a43f45ee0052614e25bd",
    "008-2014/A02.mat": "0023ee04e4a113231c125bcfdf59780ed95d858a5e5c0bc993701eb6c9652894",
    "008-2014/A03.mat": "820287459d83e5512e3ac00cdb25d1806b26518daba14281c61983b230f9dd9f",
    "008-2014/A04.mat": "65b14803eb38fda4910cca1103e4b527be1624155f106fe8083861bbf3e644e3",
    "008-2014/A05.mat": "d372ae2c39ece0c8dded986307e70ebb7f4bdf2c5c2fa2382c8ba489fb59f200",
    "008-2014/A06.mat": "8320e78fb0d73baa03857c4976a4b4d8e605b1c9a7a4cf2e5e80e1bb6fd30337",
    "008-2014/A07.mat": "444d9da58332f58e89e7cdd39f9d9e7b0cb8ee4fd01ce03ef3ce57e53068f47c",
    "008-2014/A08.mat": "7b5d249058dcac4ad477ea8591256d51c19df384551eba82b6c88e3ae6333571",
    "009-2014/A01G.mat": "caa59dfe675e67c5f806c1114c33c3782025682515a17453dfc4cedb3126e20f",
    "009-2014/A01S.mat": "beddf78f1834ddef15553e32c9d18c46bc9b3fd244ef3a8e2fe362066dfb027d",
    "009-2014/A02G.mat": "5db9913de4a9a75b84e4565dba60c3ae8a9207c410232714243306d871100e10",
    "009-2014/A02S.mat": "d6b40d723b90bb9a71127be66d7c3f66a13861cacafdb7c45efbcb8fcf9a726e",
    "009-2014/A03G.mat": "31625f62051b8f16ea84746fdde54784faf0361cdb689e7d36ad5029b08f3fdd",
    "009-2014/A03S.mat": "a19b5a0e1e59e2aea04c6d21ad19b6cf11f7eb2074dd59617bb9effd5b30d212",
    "009-2014/A04G.mat": "1385f0cc094b4b8f1767854c21be2314f1b61851a96e70fded88cc0bc4db03d9",
    "009-2014/A04S.mat": "3958a8fcfc65255629640a89dcd17cd8f374a8d9df2c6c7b807bfb5fae256419",
    "009-2014/A05G.mat": "b65915cde7de7e1b8cc9f6f17e20b22826b1278fcde6952bc7d4e1fb03d9dbbb",
    "009-2014/A05S.mat": "46f42354ec901ea24a3a5f5a7755af7e3bedc5b3f1ac5d0094f6874f9132e53c",
    "009-2014/A06G.mat": "0c2b69388bc2dd66fa56fc39765ccb29f3c26bb50608dac865ee2c91544f9924",
    "009-2014/A06S.mat": "fb8045eae01d52bff6c0d9eff3233992e579fd12d4253ea3bbb5a1e64ea19081",
    "009-2014/A07G.mat": "ca84081bea205eccfa371d5bca0abf031ead20e6040004dfa40bb8112113683c",
    "009-2014/A07S.mat": "d21a920cf252e68fb02153afbfcc6114df50d5c8b082ae48317473776866fd4d",
    "009-2014/A08G.mat": "984f91e38d2e56ee1e48ed451d5659bf210462e9045202de7851f2ef96c88726",
    "009-2014/A08S.mat": "c1e9716f0c48cc78b59892a2ca6e707f66ce8c054da499f43298768e5270074b",
    "009-2014/A09G.mat": "3626c657e6479f65c35d6d858c7cac2b611b9d4943ab735b56b8f828c1e1e92e",
    "009-2014/A09S.mat": "c760087eac882541b2a67fc7d0a2cd698eb9ee469687c8fa2e59ed3d10ba4d48",
    "009-2014/A10G.mat": "9b84da5d9823a5526e7075b38bdd8aa59d041882c74e0f1926b6a0b93014b298",
    "009-2014/A10S.mat": "22361acbc546e7f0f1ef7af7789088068df1bb37bd51f00b4786975c544ddc5e",
}


def trials_path() -> Path:
    return CACHE / "erp_trials.npz"


def split_of(cohort: str, participant: str) -> str:
    validation, test = SPLITS[cohort]
    return "val" if participant in validation else "test" if participant in test else "train"


def session_epochs(data, group: str, subject: str, session: str, split: str) -> tuple[np.ndarray, list[dict]]:
    """One recording session: (trials, 8, 103) float32 and one metadata row per stimulus onset."""
    names = [str(c) for c in np.asarray(data.channels).tolist()]
    signal = np.asarray(data.X, dtype=np.float32)[:, [names.index(c) for c in CHANNELS]]
    target, stimulus = np.asarray(data.y).ravel(), np.asarray(data.y_stim).ravel()
    edges = np.flatnonzero(np.diff(np.r_[0, stimulus != 0, 0]))
    epochs, rows = [], []
    for index, start in enumerate(edges[::2]):
        if start + EPOCH_SAMPLES > len(signal):
            continue
        epoch = signal[start:start + EPOCH_SAMPLES:2].T.astype(np.float32)
        epochs.append(epoch - epoch.mean(axis=1, keepdims=True))
        rows.append({"sample_id": f"{subject}:{session}:{index}", "label_id": int(target[start] == 2),
                     "split": split, "group": group, "subject": subject})
    return np.stack(epochs), rows


def build(data_dir: Path) -> None:
    bad = [name for name, digest in SHA256.items() if not (data_dir / name).is_file() or sha256(data_dir / name) != digest]
    if bad:
        raise ValueError(f"{len(bad)} MAT files missing or changed in {data_dir}, e.g. {bad[:3]}; run download")
    x, rows = [], []
    for name in sorted(n for n in SHA256 if n.startswith("008")):
        participant = Path(name).stem
        data = scipy.io.loadmat(data_dir / name, squeeze_me=True, struct_as_record=False)["data"]
        epochs, meta = session_epochs(data, "als_p300", f"als_{participant}", "als_session",
                                      split_of("als", participant))
        x.append(epochs), rows.extend(meta)
    for suffix, group in (("S", "overt_p300"), ("G", "covert_geospell")):
        for name in sorted(n for n in SHA256 if n.startswith("009") and n.endswith(f"{suffix}.mat")):
            participant = Path(name).stem[:-1]
            sessions = np.atleast_1d(scipy.io.loadmat(data_dir / name, squeeze_me=True, struct_as_record=False)["data"])
            for index, data in enumerate(sessions):
                epochs, meta = session_epochs(data, group, f"healthy_{participant}", f"{suffix.lower()}_{index}",
                                              split_of("healthy", participant))
                x.append(epochs), rows.extend(meta)
    meta = pd.DataFrame(rows)
    trials_path().parent.mkdir(parents=True, exist_ok=True)
    np.savez(trials_path(), X=np.concatenate(x), **{k: meta[k].to_numpy().astype(str) if meta[k].dtype == object
                                                    else meta[k].to_numpy() for k in meta})
    print(f"--- ERP trials finished: {len(meta)} trials -> {trials_path()}", flush=True)


def main(command: str, data_dir: Path) -> None:
    if command == "download":
        for name, digest in SHA256.items():
            fetch(BASE_URL + name, data_dir / name, digest)
        print(f"downloaded to {data_dir}")
    elif command == "build":
        build(data_dir)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]))
