"""ECGFounder and MERL embeddings of three acquisition views of each Chapman recording (Table 45).

Usage:
    python paper_examples/chapman_data.py cohort DATA_DIR
    python paper_examples/chapman_extract.py MODEL DATA_DIR     # MODEL: ecgfounder or merl

As in the paper: CPU with four threads, 256 records per chunk, batches of 8; on CPU the embeddings are
bit-identical to the paper's. Writes $PHYSIOTRACE_CACHE/embeddings/chapman_MODEL.npy, (record, view, dim)
in the order of chapman_cohort.csv.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from chapman_data import FIELDS, VIEWS, cohort_path, load_record, make_views
from common import CACHE, fetch
from encoders import ecgfounder, merl

ENCODERS = {"ecgfounder": ecgfounder, "merl": merl}
CHUNK, BATCH = 256, 8


def embeddings_path(model: str) -> Path:
    return CACHE / "embeddings" / f"chapman_{model}.npy"


def main(model: str, data_dir: Path, limit: int = 0) -> None:
    torch.set_num_threads(4)
    encoder = ENCODERS[model]
    filename = getattr(encoder, "CHECKPOINT_FILE", encoder.CHECKPOINT_URL.split("?")[0].rsplit("/", 1)[-1])
    net = encoder.load(fetch(encoder.CHECKPOINT_URL, CACHE / "checkpoints" / filename, encoder.CHECKPOINT_SHA256), "cpu")
    cohort = pd.read_csv(cohort_path())
    cohort = cohort.head(limit) if limit else cohort
    out, start = [], time.time()
    for first in range(0, len(cohort), CHUNK):
        rows = cohort.iloc[first:first + CHUNK]
        x = np.stack([encoder.preprocess(view, FIELDS) for header in rows.header
                      for view in make_views(load_record(data_dir / header)).values()])
        h = np.concatenate([encoder.embed(net, x[i:i + BATCH], "cpu") for i in range(0, len(x), BATCH)])
        out.append(h.reshape(len(rows), len(VIEWS), -1))
        print(f"[1/1] Chapman {model}: records {first + len(rows)}/{len(cohort)}, {time.time() - start:.0f} s", flush=True)
    embeddings = np.concatenate(out)
    path = embeddings_path(model if not limit else f"{model}_first{limit}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, embeddings)
    print(f"--- Chapman {model} finished: {embeddings.shape} -> {path}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ENCODERS:
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) == 4 else 0)
