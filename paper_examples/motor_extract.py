"""Frozen CBraMod, BIOT or LaBraM embeddings of every motor-imagery trial and reference view (CPU, as in the paper).

Usage:
    python paper_examples/motor_data.py build DATA_DIR
    python paper_examples/motor_extract.py MODEL   # cbramod, biot: Braindecode 1.5.1; labram: Braindecode 1.2.0

The adapters are the NMT screen's (nmt_extract.py) on 64 channels at 160 Hz.
The inclusive end sample is dropped (481 -> 480 samples = 3.000 s, i.e. 600
samples or three 1 s patches at 200 Hz), and BIOT gets the channel names in
MNE spelling (FCZ -> FCz) for its montage lookup. Writes
$PHYSIOTRACE_CACHE/embeddings/motor_MODEL.npy, shaped (trial, view, dim) in
the order of motor_trials.npz.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import CACHE, fetch
from motor_data import SFREQ, VIEWS, trials_path
from nmt_extract import LABRAM_SHA256, LABRAM_URL

SAMPLES, N_TIMES, CHUNK, BATCH = 480, 600, 1000, 32  # the paper's chunking and batch size


def embeddings_path(model: str) -> Path:
    return CACHE / "embeddings" / f"motor_{model}.npy"


def mne_case(name: str) -> str:  # FCZ -> FCz, FP1 -> Fp1
    name = "Fp" + name[2:] if name.startswith("FP") else name
    return name[:-1] + "z" if name.endswith("Z") else name


def encoder(model: str, channels: list[str]):
    hf_cache = CACHE / "huggingface"
    if model == "cbramod":
        from encoders import cbramod as m
        net = m.load_cbramod_pretrained(n_times=N_TIMES, cache_dir=hf_cache, device="cpu").model
        config = m.CBraModPreprocessConfig(source_sfreq=SFREQ, amplitude_scale=10_000.0)
        return lambda x: m.extract_cbramod_embeddings(net, x, config, device="cpu", batch_size=BATCH, show_progress=False)
    if model == "biot":
        from encoders import biot as m
        net = m.load_biot_pretrained(channel_names=[mne_case(c) for c in channels], n_times=N_TIMES,
                                     cache_dir=hf_cache, device="cpu").model
        config = m.BiotPreprocessConfig(source_sfreq=SFREQ)
        return lambda x: m.extract_biot_embeddings(net, x, config, device="cpu", batch_size=BATCH, show_progress=False)
    from encoders import labram as m
    checkpoint = fetch(LABRAM_URL, CACHE / "checkpoints" / "labram-base.pth", LABRAM_SHA256)
    net = m.load_labram_base(checkpoint, n_channels=len(channels), n_times=N_TIMES, device="cpu").model
    config = m.LabramPreprocessConfig(source_sfreq=SFREQ, target_samples=N_TIMES)
    return lambda x: m.extract_labram_embeddings(net, x, config, device="cpu", batch_size=BATCH, show_progress=False)


def main(model: str) -> None:
    torch.set_num_threads(6)  # the paper's extraction
    data = np.load(trials_path())
    x = data["X"]
    rows = [(i, v) for v in range(len(VIEWS)) for i in range(len(x))]  # the paper's order: every trial under AVG, then CZREF
    extract = encoder(model, [str(c) for c in data["channels"]])
    flat, start = [], time.time()
    for begin in range(0, len(rows), CHUNK):
        part = rows[begin:begin + CHUNK]
        flat.append(extract(np.stack([x[i, v, :, :SAMPLES] for i, v in part])))
        print(f"[1/1] motor {model}: records {begin + len(part)}/{len(rows)}, {time.time() - start:.0f} s", flush=True)
    flat = np.concatenate(flat).astype(np.float32)
    if not np.isfinite(flat).all():
        raise ValueError("non-finite embeddings")
    out = flat.reshape(len(VIEWS), len(x), -1).transpose(1, 0, 2)
    embeddings_path(model).parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path(model), np.ascontiguousarray(out))
    print(f"--- motor {model} finished: {out.shape} -> {embeddings_path(model)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("cbramod", "biot", "labram"):
        raise SystemExit(__doc__)
    main(sys.argv[1])
