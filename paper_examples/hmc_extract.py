"""Frozen single-channel embeddings of every HMC epoch and reference view (CPU, as in the paper).

Usage:
    python paper_examples/hmc_data.py build DATA_DIR
    python paper_examples/hmc_extract.py MODEL      # MODEL: cbramod, biot, labram (Braindecode 1.5.1)

Writes $PHYSIOTRACE_CACHE/embeddings/hmc_MODEL.npy, shaped (epoch, view, dim) in the
order of hmc_epochs.npz.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import CACHE, fetch
from encoders import single_channel
from hmc_data import VIEWS, epochs_path
from nmt_extract import LABRAM_SHA256, LABRAM_URL


def embeddings_path(model: str) -> Path:
    return CACHE / "embeddings" / f"hmc_{model}.npy"


def main(model: str) -> None:
    torch.set_num_threads(6)  # the paper's extraction; the batch order below is also the paper's
    data = np.load(epochs_path())
    x, split, record, epoch = data["X"], data["split"], data["record_id"], data["epoch_index"]
    rank = {"train": 0, "val": 1, "test": 2}
    order = np.lexsort((epoch, record, [rank[s] for s in split]))  # split, recording, epoch
    rows = np.array([(i, v) for i in order for v in range(len(VIEWS))])
    signals = x[rows[:, 0], rows[:, 1]][:, None, :]
    labram_checkpoint = fetch(LABRAM_URL, CACHE / "checkpoints" / "labram-base.pth", LABRAM_SHA256)
    start = time.time()

    def progress(done):
        if done % 16_000 == 0 or done == len(signals):
            print(f"[1/1] HMC {model}: records {done}/{len(signals)}, {time.time() - start:.0f} s", flush=True)

    flat = single_channel.extract(model, signals, "cpu", CACHE / "huggingface", labram_checkpoint, progress=progress)
    out = np.empty((len(x), len(VIEWS), flat.shape[1]), dtype=np.float32)
    out[rows[:, 0], rows[:, 1]] = flat
    embeddings_path(model).parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path(model), out)
    print(f"--- HMC {model} finished: {out.shape} -> {embeddings_path(model)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in single_channel.DIMENSIONS:
        raise SystemExit(__doc__)
    main(sys.argv[1])
