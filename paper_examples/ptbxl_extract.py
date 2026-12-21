"""Extract frozen-encoder embeddings for the 20,056 audited PTB-XL records.

Usage:
    python paper_examples/ptbxl_extract.py MODEL DATA_DIR [--device cpu|mps|cuda]

MODEL is ``ecgfounder``, ``clef`` or ``merl``. The checkpoint is downloaded from the official source
and checked against its SHA-256. Embeddings are written to
``$PHYSIOTRACE_CACHE/embeddings/ptbxl_MODEL.npz`` (default cache:
``~/.cache/physiotrace-paper``) with the ECG IDs in row order.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

from common import CACHE, fetch
from encoders import clef, ecgfounder, merl
from ptbxl_data import load_records

ENCODERS = {"ecgfounder": ecgfounder, "clef": clef, "merl": merl}


def default_device() -> str:
    # The paper's caches were computed on Apple MPS; there the output matches them bit for bit.
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def embeddings_path(model: str) -> Path:
    return CACHE / "embeddings" / f"ptbxl_{model}.npz"


def embed_records(name: str, records: pd.DataFrame, data_dir: Path, device: str) -> np.ndarray:
    """Embed the 500 Hz record of every row of ``records`` with encoder ``name``, in row order."""
    encoder = ENCODERS[name]
    filename = getattr(encoder, "CHECKPOINT_FILE", encoder.CHECKPOINT_URL.split("?")[0].rsplit("/", 1)[-1])
    checkpoint = fetch(encoder.CHECKPOINT_URL, CACHE / "checkpoints" / filename, encoder.CHECKPOINT_SHA256)
    model = encoder.load(checkpoint, device)
    read = lambda record: encoder.preprocess(*wfdb.rdsamp(str(data_dir / record)))  # noqa: E731
    stats = encoder.input_stats(records, read) if hasattr(encoder, "input_stats") else None
    n, size, start, chunks = len(records), encoder.BATCH_SIZE, time.time(), []
    for first in range(0, n, size):
        batch = np.stack([read(record) for record in records.filename_hr.iloc[first:first + size]])
        chunks.append(encoder.embed(model, batch, device, stats))
        done = min(first + size, n)
        if done // 800 > (done - size) // 800 or done == n:
            print(f"[1/1] {name}: records {done}/{n}, {time.time() - start:.0f} s", flush=True)
    embeddings = np.concatenate(chunks)
    if not np.isfinite(embeddings).all():
        raise ValueError("non-finite embeddings")
    return embeddings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=sorted(ENCODERS))
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    records = load_records(args.data_dir)
    embeddings = embed_records(args.model, records, args.data_dir, args.device)
    out = embeddings_path(args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ecg_id=records.ecg_id.to_numpy(np.int64), embeddings=embeddings)
    print(f"--- {args.model} finished: {embeddings.shape} on {args.device} -> {out}", flush=True)


if __name__ == "__main__":
    main()
