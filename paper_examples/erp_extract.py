"""Embeddings of every ERP trial: frozen CBraMod, BIOT and LaBraM, and the 25 trained shared-backbone ResNets.

Usage:
    python paper_examples/erp_data.py build DATA_DIR
    python paper_examples/erp_extract.py cbramod   # also biot (Braindecode 1.5.1), labram (Braindecode 1.2.0)
    python paper_examples/erp_extract.py resnet    # five objectives x encoder seeds 7, 13, 23, 42, 52

Frozen models run on CPU with the NMT adapters at 128 Hz (CBraMod: microvolts
to 100 uV units). The ResNets are the paper's trained checkpoints, read from
$PHYSIOTRACE_CACHE/checkpoints/erp_resnet/OBJECTIVE_seedSEED.pt; their inputs
are standardized feature-wise on the training trials, and they run on MPS
where available, as in the paper. Writes $PHYSIOTRACE_CACHE/embeddings/erp_MODEL.npy,
one row per trial in the order of erp_trials.npz.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from common import CACHE, fetch, sha256
from erp_data import CHANNELS, trials_path
from nmt_extract import LABRAM_SHA256, LABRAM_URL

SFREQ, BATCH = 128.0, 128
OBJECTIVES = ("task_only", "augmentation_only", "invariance_first", "masked_reconstruction", "supervised_contrastive")
SEEDS = (7, 13, 23, 42, 52)
CHECKPOINT_SHA256 = {
    "augmentation_only_seed13": "d5df6b0bd43c039924a48f2e01ccc28e5b0b2865d5271c1b4266b03859255ea8",
    "augmentation_only_seed23": "bacc7c480584080e33f1267784f9f7d933c661a691be30407fe09ea7232b5553",
    "augmentation_only_seed42": "ac8703418b4f96358e52e34a42bf0fbfdb5aa54c3e3c626581d4829a71d640f7",
    "augmentation_only_seed52": "e7b7e421ed0d5e068c990876388888a72eb1d212fcde373661a37e3a127c2169",
    "augmentation_only_seed7": "f6edd8279e47fbc23133c4fa4e045ee746174abe3188689a6f9a8f15fd06cdd0",
    "invariance_first_seed13": "4072fca04276ba4ddd8c966eb5fa991a8e73725c46c792bedf490f8835dd6eba",
    "invariance_first_seed23": "1f0bb365fb4d385103d7b858e6442b4293486aff8b153eab630c5d7bbd47efcb",
    "invariance_first_seed42": "5efcda9a8ae78b768c96160c5e034f32b07b78d25220f9c990948ae599cf2934",
    "invariance_first_seed52": "813b993bbd2ea256a2b79aa3557dcf7d46a67202613aefc206de19fc70ba8cf9",
    "invariance_first_seed7": "4b4a437f501a7bd09ed43695de06000953d63aab1f20a6a3a0e921fda714c370",
    "masked_reconstruction_seed13": "f0f56464ca94efd1523130ddb72780cae34337ddba91a35478921b3ca637be0b",
    "masked_reconstruction_seed23": "6191ca09be879f30e0f61806e141b5a40026de8b32270683429a18ceffbcff6a",
    "masked_reconstruction_seed42": "48064f0a75a3d0aef36ac1cb685d5d80243a360f7e92b87641d4b79728e77146",
    "masked_reconstruction_seed52": "0511297472de68840ab2bdb4f141c526a01a9fba849136d21957045d0c243086",
    "masked_reconstruction_seed7": "68439c45838bc29bb9802fb57404e0444c05e0398588f864c429ace11456990b",
    "supervised_contrastive_seed13": "b6a5f1f8eddf69004a450886ba0f6a0fa3f1802e4db65c7ff967a2f4c1ce9c33",
    "supervised_contrastive_seed23": "6b40e514b5bc186bee10c1257ee435735ce5c802d9ca40e7c7c56a5bcb155262",
    "supervised_contrastive_seed42": "3cef036789f764d2de986948eeca08cc6d705d8831029369f77f5dd52ab7b85d",
    "supervised_contrastive_seed52": "ae9fc9bc4d29d4a6e23de082a1041efa494d7029b3f80f5c66e4d2421b96f54e",
    "supervised_contrastive_seed7": "9c688e0dbe14235f21cc9a2e3806cd9cf73a3889f58f2accae88fbc4ee94b6d9",
    "task_only_seed13": "5710c565642dea92dde321fe50443afbe201e20e266dc27f6847ad88297d32c2",
    "task_only_seed23": "0cb6e808768d093e7757f9d573a036bfc63d247a6652cf81703488bdda19fd3f",
    "task_only_seed42": "d663e1ad28ca71347bfd59da91de64c5e5ac9a950bd45926ecd8a32988e1e513",
    "task_only_seed52": "628e42076ae7bc035b30416180ceac4fedb9bcd0e66f77114be3fb32c1676bd5",
    "task_only_seed7": "cac0d1a508e4f4fa3ab6dccd31450e4864bd92eb04f82c921cf56670a9ea503e",
}


def embeddings_path(model: str) -> Path:
    return CACHE / "embeddings" / f"erp_{model}.npy"


def frozen(model: str, x: np.ndarray) -> np.ndarray:
    hf_cache = CACHE / "huggingface"
    if model == "cbramod":
        from encoders import cbramod as m
        config = m.CBraModPreprocessConfig(source_sfreq=SFREQ, amplitude_scale=1e-2)
        n_times = m.preprocess_signal_for_cbramod(x[0], config).shape[-1]
        net = m.load_cbramod_pretrained(n_times=n_times, cache_dir=hf_cache, device="cpu").model
        return m.extract_cbramod_embeddings(net, x, config, device="cpu", batch_size=BATCH)
    if model == "biot":
        from encoders import biot as m
        config = m.BiotPreprocessConfig(source_sfreq=SFREQ)
        n_times = m.preprocess_signal_for_biot(x[0], config).shape[-1]
        net = m.load_biot_pretrained(channel_names=list(CHANNELS), n_times=n_times, cache_dir=hf_cache, device="cpu").model
        return m.extract_biot_embeddings(net, x, config, device="cpu", batch_size=BATCH)
    from encoders import labram as m
    config = m.LabramPreprocessConfig(source_sfreq=SFREQ, target_samples=200)
    shape = m.preprocess_signal_for_labram(x[0], config).shape
    checkpoint = fetch(LABRAM_URL, CACHE / "checkpoints" / "labram-base.pth", LABRAM_SHA256)
    net = m.load_labram_base(checkpoint, n_channels=shape[0], n_times=shape[1], device="cpu").model
    return m.extract_labram_embeddings(net, x, config, device="cpu", batch_size=BATCH)


def resnets(x: np.ndarray, split: np.ndarray) -> None:
    from encoders import resnet1d
    device = "mps" if torch.backends.mps.is_available() else "cpu"  # the paper's checkpoints ran on MPS
    scaler = StandardScaler().fit(x[split == "train"].reshape(int((split == "train").sum()), -1))
    standardized = scaler.transform(x.reshape(len(x), -1)).astype(np.float32).reshape(x.shape)
    start = time.time()
    for index, name in enumerate(f"{o}_seed{s}" for o in OBJECTIVES for s in SEEDS):
        checkpoint = CACHE / "checkpoints" / "erp_resnet" / f"{name}.pt"
        if not checkpoint.is_file() or sha256(checkpoint) != CHECKPOINT_SHA256[name]:
            raise ValueError(f"missing or changed checkpoint {checkpoint}")
        encoder = resnet1d.load_encoder(checkpoint, len(CHANNELS), device)
        out = np.empty((len(x), 64), dtype=np.float32)
        for part in ("train", "val", "test"):  # each split in its own batches, as the paper embedded them
            out[split == part] = resnet1d.embed(encoder, standardized[split == part], device)
        np.save(embeddings_path(name), out)
        print(f"[{index + 1}/25] ERP {name} on {device}, {time.time() - start:.0f} s", flush=True)
    print(f"--- ERP ResNets finished -> {embeddings_path('*').parent}", flush=True)


def main(model: str) -> None:
    data = np.load(trials_path())
    embeddings_path(model).parent.mkdir(parents=True, exist_ok=True)
    if model == "resnet":
        resnets(data["X"], data["split"])
        return
    out = frozen(model, data["X"]).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("non-finite embeddings")
    np.save(embeddings_path(model), out)
    print(f"--- ERP {model} finished: {out.shape} -> {embeddings_path(model)}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("cbramod", "biot", "labram", "resnet"):
        raise SystemExit(__doc__)
    main(sys.argv[1])
