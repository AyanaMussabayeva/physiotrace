"""Embeddings of the three-site PTB-XL cohort (LPI tables): frozen ECGFounder and MERL, and the 25 trained ResNets.

Usage:
    python paper_examples/ptbxl_site_extract.py ecgfounder DATA_DIR   # also merl
    python paper_examples/ptbxl_site_extract.py resnet DATA_DIR       # five objectives x encoder seeds 7, 13, 23, 42, 52

The frozen encoders read the 500 Hz records on CPU, where the paper computed
these embeddings (on MPS they differ by about 3e-6). The ResNets are the
paper's trained checkpoints, read from
$PHYSIOTRACE_CACHE/checkpoints/ptbxl_resnet/OBJECTIVE_seedSEED.pt; they take
the 100 Hz records with every second sample (12 x 500), standardized
feature-wise on the training ECGs, and run on MPS where available, as in the
paper. Writes $PHYSIOTRACE_CACHE/embeddings/ptbxl_site_MODEL.npy, one row per
ECG in the order of ``site_cohort()``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import wfdb
from sklearn.preprocessing import StandardScaler

from common import CACHE, sha256
from erp_extract import OBJECTIVES, SEEDS
from ptbxl_data import site_cohort
from ptbxl_extract import embed_records

CHECKPOINT_SHA256 = {
    "augmentation_only_seed13": "b2f6aafa56cd535727f3c610acb935b6fdda4be7e3de8c0963f65736f3896cbd",
    "augmentation_only_seed23": "7b3e6198a73d25476f6f7ff514aba07ed3b6b180d0675c6645164ad07e1190ba",
    "augmentation_only_seed42": "b9ec22580bee72ede8c0e8a38f3f3d266364854f723ef957eec5d62b751cd8e8",
    "augmentation_only_seed52": "d14041dfc8aed144d0ff5be2137d8e5010807f7a3e8277273bbb710e7b2b6da7",
    "augmentation_only_seed7": "4c3d382a99b44a60e88890c0235cf821975671b592dfcc736d21bb844b50dc05",
    "invariance_first_seed13": "6ef5ae0ea12dd3d49d8e7e40e9c8c281c22b69d7f84a024e89a0d7a625ba479a",
    "invariance_first_seed23": "ab11dd5f1c88f893a18dd124f46679eed19b10db8f728f7c33b85c8086dbc96e",
    "invariance_first_seed42": "0e02ba6adaf65a1889ee2c4e6517219ccb6a5d5a0d7bb8658fde53febad48d15",
    "invariance_first_seed52": "762e16a4e2ea014c5b5df018376b87bcdc9cb562521da7b465a1b7a1df177130",
    "invariance_first_seed7": "b48aec276af8045e9741f80c0dfef534ec67743661107c5a2bf18b50fbcc364c",
    "masked_reconstruction_seed13": "75aa9924a77dde8af16700a26f2591fe74281b96509962948226584e9d5e8b3a",
    "masked_reconstruction_seed23": "97259aeece96841ed4ca474583bb8d0104bb3c711ce927ce3d12da21ce05170b",
    "masked_reconstruction_seed42": "76a8a2fdfb60cc72bfdd605b7e6f2306a0732d1d552e8cd6682eca8d81bff547",
    "masked_reconstruction_seed52": "8435dc2486180aa0f7bc593990364a875b3bb2e43e7d12af728fef3dce5cdd4d",
    "masked_reconstruction_seed7": "f166a89e6e42fe68a61546930516d6b697dde20451703d6b587aa571f5530a9a",
    "supervised_contrastive_seed13": "52d772a9c3844893914ee7d5f71e936cd5064bf8b5b40f945f2e659ea2a4c3f9",
    "supervised_contrastive_seed23": "69df68a68a53bf650ff92dc19a57730e468e804519d4be27233083169c34ba5f",
    "supervised_contrastive_seed42": "b3ef1f1b413a6f46bb7b743749f20a66e95511269d51da1cd049a2eab168737f",
    "supervised_contrastive_seed52": "f9c5f638178150d26c7b8c58331e06b91accff8c23c6201aa3ace211a63461c6",
    "supervised_contrastive_seed7": "b911ebf42d2dee1c93d00039054036c5c6df1092675441b7d38225e156ced8f5",
    "task_only_seed13": "e60aa95c63471ede2f7583f0dddd2a8f609978c30b0e47d297416d56db39033f",
    "task_only_seed23": "00a31a97121bb24b0f592350a78cfa064b57e257a7ba48332974efa964b889cd",
    "task_only_seed42": "9bd619d0b00c37527e9caf1556b48780a246442b4a31a6746855ddbb7a45e1b5",
    "task_only_seed52": "aa7cc1a65ef927244de2f46414e96702cbf633f0556afc2c8c475094eced1a50",
    "task_only_seed7": "f7203d5386e846ec9542da46213127683ca6c3ea12cda848e09251ed6a49cd34",
}


def site_embeddings_path(model: str) -> Path:
    return CACHE / "embeddings" / f"ptbxl_site_{model}.npy"


def resnets(signals: np.ndarray, split: np.ndarray) -> None:
    from encoders import resnet1d
    device = "mps" if torch.backends.mps.is_available() else "cpu"  # the paper's checkpoints ran on MPS
    train = split == "train"
    scaler = StandardScaler().fit(signals[train].reshape(int(train.sum()), -1))
    standardized = scaler.transform(signals.reshape(len(signals), -1)).astype(np.float32).reshape(signals.shape)
    start = time.time()
    for index, name in enumerate(f"{o}_seed{s}" for o in OBJECTIVES for s in SEEDS):
        checkpoint = CACHE / "checkpoints" / "ptbxl_resnet" / f"{name}.pt"
        if not checkpoint.is_file() or sha256(checkpoint) != CHECKPOINT_SHA256[name]:
            raise ValueError(f"missing or changed checkpoint {checkpoint}")
        encoder = resnet1d.load_encoder(checkpoint, signals.shape[1], device)
        out = np.empty((len(signals), 64), dtype=np.float32)
        for part in ("train", "val", "test"):  # each split in its own batches, as the paper embedded them
            out[split == part] = resnet1d.embed(encoder, standardized[split == part], device)
        np.save(site_embeddings_path(name), out)
        print(f"[{index + 1}/25] PTB-XL {name} on {device}, {time.time() - start:.0f} s", flush=True)
    print(f"--- PTB-XL ResNets finished -> {site_embeddings_path('*').parent}", flush=True)


def main(model: str, data_dir: Path) -> None:
    cohort = site_cohort(data_dir)
    site_embeddings_path(model).parent.mkdir(parents=True, exist_ok=True)
    if model == "resnet":
        signals = np.stack([wfdb.rdsamp(str(data_dir / name))[0][::2].astype(np.float32).T for name in cohort.filename_lr])
        resnets(signals, cohort.split.to_numpy())
        return
    embeddings = embed_records(model, cohort, data_dir, "cpu")
    np.save(site_embeddings_path(model), embeddings)
    print(f"--- PTB-XL site cohort, {model} finished: {embeddings.shape} -> {site_embeddings_path(model)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("ecgfounder", "merl", "resnet"):
        raise SystemExit(__doc__)
    main(sys.argv[1], Path(sys.argv[2]))
