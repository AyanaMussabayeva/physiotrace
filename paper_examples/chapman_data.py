"""Chapman-Shaoxing-Ningbo 12-lead ECG (PhysioNet ecg-arrhythmia 1.0.0): quality control, cohort and views.

Quality control (all 45,152 records): 12 leads named I..V6, 5,000 samples at 500 Hz in format 16+24 and mV
with positive gain; no invalid (-32768) sample and no constant lead; at least one Dx code; and a signal file
that no other record shares byte for byte (both members of such a pair are dropped, their labels disagree).
Cohort: 20,000 passing records (first entries of a fixed permutation of the sorted names). Target: sinus
rhythm (SNOMED-CT 426783006) among the Dx codes. Split: ten label-stratified folds, 1-8 train, 9 val, 10 test.

Views of each recording, as for PTB-XL: DIAG as distributed, MON band-passed 0.5-40 Hz, and LOW decimated to
100 Hz (polyphase, scipy defaults) and interpolated back to 500 Hz.

Usage:
    python paper_examples/chapman_data.py download DATA_DIR    # 2.5 GB zip from PhysioNet
    python paper_examples/chapman_data.py cohort DATA_DIR      # writes $PHYSIOTRACE_CACHE/chapman_cohort.csv
"""

from __future__ import annotations

import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt

from common import CACHE, fetch

ZIP_URL = ("https://physionet.org/static/published-projects/ecg-arrhythmia/"
           "a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0.zip")
VIEWS = ("DIAG", "MON", "LOW")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")  # PTB-XL records500 order
FIELDS = {"fs": 500, "sig_name": list(LEADS)}  # what the encoders' PTB-XL preprocessing reads from wfdb fields
MONITOR_BAND = butter(2, [0.5, 40.0], btype="bandpass", fs=500, output="sos")
GAIN = re.compile(r"^([0-9.eE+-]+?)(?:\(([-0-9]+)\))?(?:/(\S+))?$")
SEED, SINUS_RHYTHM, COHORT_SIZE = 20261107, "426783006", 20_000


class QCError(ValueError):
    """A record that fails quality control; str(error) is the reason."""


def cohort_path() -> Path:
    return CACHE / "chapman_cohort.csv"


def read_header(path: Path) -> dict:
    lines = Path(path).read_text(errors="replace").splitlines()
    body = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    comments = {k.strip(): v.strip() for k, v in (line[1:].split(":", 1) for line in lines
                                                   if line.startswith("#") and ":" in line)}
    try:
        name, n_sig, fs, n_samples = body[0][0], int(body[0][1]), float(body[0][2]), int(body[0][3])
    except (IndexError, ValueError):
        raise QCError("header_unparsable")
    if n_sig != 12 or len(body) != 13 or fs != 500 or n_samples != 5000:
        raise QCError("unexpected_layout")
    gains, baselines, names = [], [], []
    for row in body[1:]:
        match = GAIN.match(row[2]) if len(row) >= 9 else None
        if match is None or row[0] != f"{name}.mat" or row[1] != "16+24" or match.group(3) != "mV":
            raise QCError("unexpected_signal_specification")
        gains.append(float(match.group(1)))
        baselines.append(int(match.group(2)) if match.group(2) is not None else int(row[4]))
        names.append(row[8])
    if sorted(n.upper() for n in names) != sorted(n.upper() for n in LEADS) or min(gains) <= 0:
        raise QCError("unknown_lead_set_or_gain")
    return {"sig_name": names, "gain": gains, "baseline": baselines,
            "dx": [c.strip() for c in comments.get("Dx", "").split(",") if c.strip()]}


def load_record(header_path: Path) -> np.ndarray:
    """(5000, 12) millivolts in PTB-XL lead order."""
    header = read_header(header_path)
    try:
        adc = loadmat(Path(header_path).with_suffix(".mat"))["val"]
    except Exception:
        raise QCError("mat_unreadable")
    if adc.shape != (12, 5000) or adc.dtype != np.int16:
        raise QCError("unexpected_mat_layout")
    if (adc == -32768).any():
        raise QCError("missing_samples")
    if (adc.max(1) == adc.min(1)).any():
        raise QCError("constant_lead")
    mv = (adc.astype(np.float64) - np.array(header["baseline"])[:, None]) / np.array(header["gain"])[:, None]
    return mv[[[n.upper() for n in header["sig_name"]].index(lead.upper()) for lead in LEADS]].T


def make_views(mv: np.ndarray) -> dict[str, np.ndarray]:
    return {"DIAG": mv, "MON": sosfiltfilt(MONITOR_BAND, mv, axis=0),
            "LOW": resample_poly(resample_poly(mv, 1, 5, axis=0), 5, 1, axis=0, padtype="line")}


def build_cohort(data_dir: Path) -> pd.DataFrame:
    sums = dict(reversed(line.split()) for line in (data_dir / "SHA256SUMS.txt").read_text().splitlines())
    shared = Counter(h for p, h in sums.items() if p.endswith(".mat"))
    rows = []
    for index, path in enumerate(sorted(data_dir.glob("WFDBRecords/*/*/*.hea")), 1):
        relative = path.relative_to(data_dir).as_posix()
        row = {"record": path.stem, "header": relative, "dx": "", "passed": False}
        try:
            row["dx"] = ",".join(read_header(path)["dx"])
            load_record(path)
            if shared[sums[relative[:-4] + ".mat"]] > 1:
                raise QCError("duplicate_signal_file")
            row["passed"] = bool(row["dx"])
        except QCError:
            pass
        rows.append(row)
        if index % 5000 == 0:
            print(f"[1/1] Chapman quality control: records {index}/45152", flush=True)
    passed = pd.DataFrame(rows).query("passed").sort_values("record").reset_index(drop=True)
    keep = np.sort(np.random.default_rng([SEED, 1]).permutation(len(passed))[:COHORT_SIZE])
    cohort = passed.iloc[keep].reset_index(drop=True)
    cohort["label_id"] = cohort.dx.str.split(",").map(lambda codes: int(SINUS_RHYTHM in codes))
    rng = np.random.default_rng([SEED, 2])
    cohort["strat_fold"] = 0
    for label in (0, 1):
        index = rng.permutation(cohort.index[cohort.label_id.eq(label)].to_numpy())
        cohort.loc[index, "strat_fold"] = 1 + np.arange(len(index)) % 10
    cohort["split"] = cohort.strat_fold.map(lambda f: "train" if f <= 8 else "val" if f == 9 else "test")
    return cohort[["record", "header", "dx", "label_id", "strat_fold", "split"]]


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
    elif command == "cohort":
        cohort = build_cohort(data_dir)
        cohort_path().parent.mkdir(parents=True, exist_ok=True)
        cohort.to_csv(cohort_path(), index=False)
        print(f"--- Chapman cohort finished: {len(cohort)} records, {cohort.label_id.mean():.3f} sinus rhythm -> "
              f"{cohort_path()}", flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]))
