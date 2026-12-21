from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "external_checkpoints" / "labram" / "labram-base.pth"
LABRAM_CHECKPOINT_URL = "https://github.com/935963004/LaBraM/raw/main/checkpoints/labram-base.pth"

LABRAM_INPUT_FS = 200.0
LABRAM_PATCH_SIZE = 200


@dataclass(frozen=True)
class LabramPreprocessConfig:
    source_sfreq: float
    target_sfreq: float = LABRAM_INPUT_FS
    target_samples: int | None = None
    patch_size: int = LABRAM_PATCH_SIZE
    z_score_per_channel: bool = True


@dataclass(frozen=True)
class LabramLoadResult:
    model: nn.Module
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    skipped_keys: tuple[str, ...]
    loaded_keys: tuple[str, ...]
    checkpoint_path: Path


def _prepare_braindecode_runtime() -> None:
    """Keep Braindecode/MNE imports from writing to user-home caches in sandboxed runs."""

    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/physiotrace_matplotlib")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/physiotrace_numba")


def _labram_class():
    _prepare_braindecode_runtime()
    try:
        from braindecode.models import Labram
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "LaBraM extraction requires Braindecode. Install braindecode or run in an environment "
            "where `from braindecode.models import Labram` succeeds."
        ) from exc
    return Labram


def _resolve_device(device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_labram_base_model(
    *,
    n_channels: int,
    n_times: int,
    patch_size: int = LABRAM_PATCH_SIZE,
) -> nn.Module:
    Labram = _labram_class()
    return Labram(
        n_chans=int(n_channels),
        n_times=int(n_times),
        n_outputs=0,
        sfreq=LABRAM_INPUT_FS,
        patch_size=int(patch_size),
    )


def _torch_load(path: Path, device: torch.device) -> Any:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _state_dict_from_checkpoint(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "module", "encoder"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                checkpoint = value
                break

    if not isinstance(checkpoint, dict):
        raise TypeError("LaBraM checkpoint must be a state_dict or contain a model/state_dict key.")

    prefixes = (
        "module.",
        "model.",
        "student.",
        "student_model.",
        "teacher.",
        "teacher_model.",
        "encoder.",
    )
    state_dict: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not isinstance(value, torch.Tensor):
            continue
        clean_key = str(key)
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if clean_key.startswith(prefix):
                    clean_key = clean_key.removeprefix(prefix)
                    changed = True
        clean_key = _map_official_key_to_braindecode_key(clean_key)
        state_dict[clean_key] = value
    return state_dict


def _map_official_key_to_braindecode_key(key: str) -> str:
    if key == "pos_embed":
        return "position_embedding"
    if key == "time_embed":
        return "temporal_embedding"
    if key.startswith("patch_embed."):
        key = key.replace("patch_embed.conv", "patch_embed.temporal_conv.conv", 1)
        key = key.replace("patch_embed.norm", "patch_embed.temporal_conv.norm", 1)
    if ".mlp.fc1." in key:
        key = key.replace(".mlp.fc1.", ".mlp.0.")
    if ".mlp.fc2." in key:
        key = key.replace(".mlp.fc2.", ".mlp.2.")
    if key.startswith("norm."):
        key = key.replace("norm.", "fc_norm.", 1)
    return key


def _adapt_tensor_to_model_shape(
    key: str,
    value: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor | None:
    if tuple(value.shape) == tuple(target.shape):
        return value
    if key in {"position_embedding", "temporal_embedding"} and value.ndim == target.ndim == 3:
        if value.shape[0] == target.shape[0] and value.shape[2] == target.shape[2] and value.shape[1] >= target.shape[1]:
            return value[:, : target.shape[1], :]
    return None


def _compatible_state_dict(
    model: nn.Module,
    checkpoint_state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], tuple[str, ...]]:
    model_state = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, value in checkpoint_state.items():
        if key not in model_state:
            skipped.append(key)
            continue
        adapted_value = _adapt_tensor_to_model_shape(key, value, model_state[key])
        if adapted_value is None:
            skipped.append(key)
            continue
        compatible[key] = adapted_value
    return compatible, tuple(skipped)


def load_labram_base(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    *,
    n_channels: int,
    n_times: int,
    patch_size: int = LABRAM_PATCH_SIZE,
    device: torch.device | str | None = None,
    strict: bool = False,
) -> LabramLoadResult:
    """Load a frozen LaBraM-Base-style encoder for feature extraction.

    The current local Braindecode release exposes the LaBraM architecture but not
    `from_pretrained`, so this loader accepts an explicit checkpoint file and
    loads all shape-compatible weights. Shape-incompatible positional or temporal
    embeddings are intentionally skipped when evaluating smaller channel sets or
    shorter windows.
    """

    resolved_device = _resolve_device(device)
    resolved_path = Path(checkpoint_path).expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Missing LaBraM checkpoint at {resolved_path}. Download it with:\n"
            f"mkdir -p {resolved_path.parent}\n"
            f"curl -L {LABRAM_CHECKPOINT_URL} -o {resolved_path}"
        )

    model = build_labram_base_model(
        n_channels=n_channels,
        n_times=n_times,
        patch_size=patch_size,
    )
    segment_patch = getattr(getattr(model, "patch_embed", None), "segment_patch", None)
    if segment_patch is not None and hasattr(segment_patch, "learned_patcher"):
        segment_patch.learned_patcher = False
    checkpoint = _torch_load(resolved_path, resolved_device)
    state_dict = _state_dict_from_checkpoint(checkpoint)
    compatible_state, skipped_keys = _compatible_state_dict(model, state_dict)
    load_result = model.load_state_dict(compatible_state, strict=strict)

    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    return LabramLoadResult(
        model=model,
        missing_keys=tuple(load_result.missing_keys),
        unexpected_keys=tuple(load_result.unexpected_keys),
        skipped_keys=tuple(skipped_keys),
        loaded_keys=tuple(compatible_state.keys()),
        checkpoint_path=resolved_path,
    )


def z_score_per_channel(signal: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    signal = np.nan_to_num(np.asarray(signal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mean = signal.mean(axis=-1, keepdims=True)
    std = np.maximum(signal.std(axis=-1, keepdims=True), eps)
    return ((signal - mean) / std).astype(np.float32)


def _target_sample_count(signal: np.ndarray, config: LabramPreprocessConfig) -> int:
    if config.target_samples is not None:
        target_samples = int(config.target_samples)
    else:
        duration = signal.shape[-1] / float(config.source_sfreq)
        target_samples = max(1, int(round(duration * float(config.target_sfreq))))
    patch_size = max(1, int(config.patch_size))
    return int(np.ceil(target_samples / patch_size) * patch_size)


def _resample_to_length(signal: np.ndarray, target_samples: int) -> np.ndarray:
    if signal.shape[-1] == target_samples:
        return signal.astype(np.float32)
    old_t = np.linspace(0.0, 1.0, num=signal.shape[-1], endpoint=True)
    new_t = np.linspace(0.0, 1.0, num=target_samples, endpoint=True)
    resampled = np.vstack([np.interp(new_t, old_t, channel) for channel in signal])
    return resampled.astype(np.float32)


def preprocess_signal_for_labram(
    signal: np.ndarray,
    config: LabramPreprocessConfig,
) -> np.ndarray:
    """Convert one `(channels, times)` signal to LaBraM input convention."""

    value = np.asarray(signal, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"Expected signal with shape (channels, times), got {value.shape}.")
    target_samples = _target_sample_count(value, config)
    value = _resample_to_length(value, target_samples)
    if config.z_score_per_channel:
        value = z_score_per_channel(value)
    if not np.isfinite(value).all():
        raise ValueError("LaBraM input contains non-finite values after preprocessing.")
    return value.astype(np.float32)


class LabramArrayDataset(Dataset):
    def __init__(self, signals: np.ndarray, config: LabramPreprocessConfig) -> None:
        if signals.ndim != 3:
            raise ValueError(f"Expected signals with shape (N, C, T), got {signals.shape}.")
        self.signals = np.asarray(signals, dtype=np.float32)
        self.config = config

    def __len__(self) -> int:
        return int(self.signals.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        signal = preprocess_signal_for_labram(self.signals[int(index)], self.config)
        return torch.from_numpy(signal), int(index)


def _forward_labram_features(model: nn.Module, batch_x: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "forward_features"):
        return model.forward_features(batch_x)
    output = model(batch_x)
    if isinstance(output, tuple):
        return output[-1]
    return output


def extract_labram_embeddings(
    model: nn.Module,
    signals: np.ndarray,
    preprocess_config: LabramPreprocessConfig,
    *,
    device: torch.device | str | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    show_progress: bool = True,
) -> np.ndarray:
    """Extract row-aligned frozen LaBraM embeddings from `(N, C, T)` arrays."""

    resolved_device = _resolve_device(device or next(model.parameters()).device)
    dataset = LabramArrayDataset(signals, preprocess_config)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    features: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    model.eval()
    iterator = tqdm(loader, desc="LaBraM embeddings", leave=False) if show_progress else loader
    with torch.no_grad():
        for batch_x, batch_idx in iterator:
            batch_x = batch_x.to(resolved_device, dtype=torch.float32)
            batch_features = _forward_labram_features(model, batch_x)
            features.append(batch_features.detach().cpu().numpy().astype(np.float32))
            indices.append(batch_idx.numpy())

    embeddings = np.concatenate(features, axis=0)
    order = np.concatenate(indices, axis=0)
    if not np.array_equal(order, np.arange(len(dataset))):
        aligned = np.empty_like(embeddings)
        aligned[order] = embeddings
        embeddings = aligned
    if not np.isfinite(embeddings).all():
        raise ValueError("LaBraM embeddings contain non-finite values.")
    return embeddings.astype(np.float32)
