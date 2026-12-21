"""Single-channel adapters of CBraMod, BIOT and LaBraM for one 30 s HMC epoch (Braindecode 1.5.1).

Each view is one derivation of C4 at 100 Hz, 3,000 samples.
- CBraMod: native single channel, 200 Hz, volts to 100 uV units; mean over channel and time tokens (200-d).
- BIOT: 200 Hz, 95th-percentile normalization, the encoder's channel token 16 (C3-A2 in its SHHS montage) (256-d).
- LaBraM-Base: two 15 s halves at 200 Hz, z-scored per half, fixed channel name Cz; mean of the halves (200-d).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from encoders import biot, cbramod, labram

DIMENSIONS = {"cbramod": 200, "biot": 256, "labram": 200}


def load(model: str, device, hf_cache: Path, labram_checkpoint: Path):
    """(module, preprocess, forward) for one model."""
    if model == "cbramod":
        config = cbramod.CBraModPreprocessConfig(source_sfreq=100.0, amplitude_scale=1e4)
        net = cbramod.load_cbramod_pretrained(n_times=6000, cache_dir=hf_cache, device=device).model

        def forward(net, x):
            tokens = net(x)
            tokens = tokens.get("features") if isinstance(tokens, dict) else tokens
            return tokens.mean(dim=(1, 2))  # (batch, channels, patches, 200) -> (batch, 200)
        return net, lambda signal: cbramod.preprocess_signal_for_cbramod(signal, config), forward

    if model == "biot":
        from braindecode.models import BIOT
        path = biot._checkpoint_weights_path(biot.DEFAULT_BIOT_MODEL_ID, revision=biot.DEFAULT_BIOT_MODEL_REVISION,
                                             cache_dir=hf_cache)
        state = biot._load_checkpoint_state(path)
        net = BIOT(n_outputs=2, n_chans=18, n_times=6000, sfreq=200)
        result = net.load_state_dict(state, strict=False)
        if result.missing_keys or set(result.unexpected_keys) - {"encoder.index"}:
            raise RuntimeError(f"BIOT checkpoint does not match: {result}")
        biot._validate_loaded_encoder(net, state)
        net = net.to(device).eval().requires_grad_(False)
        config = biot.BiotPreprocessConfig(source_sfreq=100.0)

        def forward(net, x):
            x = biot.quantile_normalize_biot_channels(x, quantile=config.normalization_quantile,
                                                      eps=config.normalization_eps, valid_samples=int(x.shape[-1]))
            return net.encoder(x, n_channel_offset=16)
        return net, lambda signal: biot.preprocess_signal_for_biot(signal, config), forward

    from braindecode.models import Labram
    net = Labram(n_chans=1, n_times=3000, n_outputs=0, sfreq=200, patch_size=200, use_mean_pooling=True)
    patcher = getattr(getattr(net, "patch_embed", None), "segment_patch", None)
    if patcher is not None and hasattr(patcher, "learned_patcher"):
        patcher.learned_patcher = False
    state = labram._state_dict_from_checkpoint(labram._torch_load(labram_checkpoint, torch.device("cpu")))
    compatible, _ = labram._compatible_state_dict(net, state)
    result = net.load_state_dict(compatible, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"LaBraM checkpoint does not match: {result}")
    net = net.to(device).eval().requires_grad_(False)
    config = labram.LabramPreprocessConfig(source_sfreq=100.0, target_sfreq=200.0, target_samples=3000, patch_size=200,
                                           z_score_per_channel=True)

    def preprocess(signal):
        halves = (signal[:, :1500], signal[:, 1500:])
        return np.stack([labram.preprocess_signal_for_labram(half, config) for half in halves]).astype(np.float32)

    def forward(net, x):  # (batch, 2, 1, 3000)
        return net(x.reshape(-1, 1, 3000), ch_names=["Cz"]).reshape(x.shape[0], 2, 200).mean(dim=1)
    return net, preprocess, forward


@torch.inference_mode()
def extract(model: str, signals: np.ndarray, device, hf_cache: Path, labram_checkpoint: Path, batch_size: int = 16,
            progress=None) -> np.ndarray:
    """``signals``: (n, 1, 3000) float32 -> (n, dim) float32, in batches of ``batch_size`` as in the paper."""
    net, preprocess, forward = load(model, device, hf_cache, labram_checkpoint)
    out = []
    for first in range(0, len(signals), batch_size):
        batch = np.stack([np.asarray(preprocess(np.asarray(s, dtype=np.float32)), dtype=np.float32)
                          for s in signals[first:first + batch_size]])
        out.append(forward(net, torch.from_numpy(batch).to(device, dtype=torch.float32)).cpu().numpy().astype(np.float32))
        if progress is not None:
            progress(min(first + batch_size, len(signals)))
    return np.concatenate(out)
