"""Frozen CBraMod, BIOT or LaBraM embeddings of the NMT windows.

Usage:
    python paper_examples/nmt_data.py DATA_DIR            # once: windows
    python paper_examples/nmt_extract.py MODEL [--device cpu|mps|cuda]   # MODEL: cbramod, biot, labram

CBraMod and BIOT come from their pinned Hugging Face revisions through
Braindecode 1.5.1 (`pip install braindecode==1.5.1`); LaBraM-Base from the
official repository. Each window goes through the paper's adapter in
`encoders/`: resampling to 200 Hz and the model's own scaling (CBraMod: volts
to 100 uV units; BIOT: 95th-percentile channel normalization after
interpolating to its 18 channels; LaBraM: per-channel z-score).
Embeddings are written to $PHYSIOTRACE_CACHE/embeddings/nmt_MODEL.npy, one row
per window in the order of nmt_windows.npz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import CACHE, fetch
from nmt_data import OUTPUT, windows_path

LABRAM_URL = "https://github.com/935963004/LaBraM/raw/main/checkpoints/labram-base.pth"
LABRAM_SHA256 = "7c50583826afac76c4ab18f43d958df40496c8229accc09ed6a227c9bb57c37c"


def embeddings_path(model: str) -> Path:
    return CACHE / "embeddings" / f"nmt_{model}.npy"


def extract(model: str, x: np.ndarray, device: str) -> np.ndarray:
    hf_cache = CACHE / "huggingface"
    if model == "cbramod":
        from encoders import cbramod as m
        config = m.CBraModPreprocessConfig(source_sfreq=100.0, amplitude_scale=10_000.0)
        sample = m.preprocess_signal_for_cbramod(np.asarray(x[0]), config)
        net = m.load_cbramod_pretrained(n_times=sample.shape[-1], cache_dir=hf_cache, device=device).model
        return m.extract_cbramod_embeddings(net, x, config, device=device, batch_size=128)
    if model == "biot":
        from encoders import biot as m
        config = m.BiotPreprocessConfig(source_sfreq=100.0)
        sample = m.preprocess_signal_for_biot(np.asarray(x[0]), config)
        net = m.load_biot_pretrained(channel_names=OUTPUT, n_times=sample.shape[1], cache_dir=hf_cache,
                                     sfreq=config.target_sfreq, device=device).model
        return m.extract_biot_embeddings(net, x, config, device=device, batch_size=128)
    from encoders import labram as m
    config = m.LabramPreprocessConfig(source_sfreq=100.0, target_sfreq=200.0, target_samples=400, patch_size=200,
                                      z_score_per_channel=True)
    sample = m.preprocess_signal_for_labram(np.asarray(x[0]), config)
    checkpoint = fetch(LABRAM_URL, CACHE / "checkpoints" / "labram-base.pth", LABRAM_SHA256)
    net = m.load_labram_base(checkpoint, n_channels=sample.shape[0], n_times=sample.shape[1], patch_size=200,
                             device=device, strict=False).model
    return m.extract_labram_embeddings(net, x, config, device=device, batch_size=64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=("cbramod", "biot", "labram"))
    parser.add_argument("--device", default="cpu")  # the paper extracted these on CPU
    parser.add_argument("--limit", type=int, default=0, help="only the first N windows (a quick check)")
    args = parser.parse_args()
    x = np.load(windows_path(), mmap_mode="r")["X"]
    x = np.asarray(x[: args.limit] if args.limit else x)
    embeddings = extract(args.model, x, args.device).astype(np.float32)
    if not np.isfinite(embeddings).all():
        raise ValueError("non-finite embeddings")
    out = embeddings_path(args.model) if not args.limit else embeddings_path(f"{args.model}_first{args.limit}")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, embeddings)
    print(f"--- {args.model} finished: {embeddings.shape} on {args.device} -> {out}", flush=True)


if __name__ == "__main__":
    main()
