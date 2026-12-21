from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_BIOT_MODEL_ID = "braindecode/biot-pretrained-shhs-prest-18chs"
DEFAULT_BIOT_MODEL_REVISION = "b57c45bbe7ee675deb48c221947d07d5b655be77"
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "external_checkpoints" / "huggingface"

BIOT_INPUT_FS = 200.0
BIOT_MIN_SAMPLES = 200
BIOT_EMBEDDING_DIM = 256
BIOT_REQUIRED_BRAINDECODE_VERSION = "1.5.1"

# Legacy 10-20 names in the NMT artifact are mapped to their modern aliases.
BIOT_CHANNEL_ALIASES = {
    "FP1": "Fp1",
    "FP2": "Fp2",
    "FZ": "Fz",
    "CZ": "Cz",
    "PZ": "Pz",
    "OZ": "Oz",
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

# Braindecode 1.5.1 represents BIOT's bipolar target channels by electrode
# midpoints when it builds the interpolation matrix. This is useful as a fixed,
# reproducible adapter, but it is not a physically exact bipolar derivation.
BIOT_INTERPOLATION_LIMITATION = (
    "Braindecode 1.5.1 InterpolatedBIOT maps source scalp electrodes to "
    "midpoint locations for BIOT's canonical bipolar channels. A bipolar "
    "difference cannot be reconstructed exactly from a midpoint interpolation; "
    "treat this frozen adapter as an explicit sensitivity analysis."
)


@dataclass(frozen=True)
class BiotPreprocessConfig:
    source_sfreq: float
    target_sfreq: float = BIOT_INPUT_FS
    minimum_samples: int = BIOT_MIN_SAMPLES
    normalization_quantile: float = 0.95
    normalization_eps: float = 1e-8
    normalize_after_interpolation: bool = True
    exclude_right_padding_from_normalization: bool = True
    resample_method: str = "scipy_signal_resample"
    short_window_policy: str = "right_zero_pad"

    def __post_init__(self) -> None:
        if self.source_sfreq <= 0 or self.target_sfreq <= 0:
            raise ValueError("Sampling frequencies must be positive.")
        if self.minimum_samples < 1:
            raise ValueError("minimum_samples must be positive.")
        if not 0.0 < self.normalization_quantile <= 1.0:
            raise ValueError("normalization_quantile must be in (0, 1].")
        if self.normalization_eps <= 0:
            raise ValueError("normalization_eps must be positive.")
        if self.resample_method != "scipy_signal_resample":
            raise ValueError(f"Unsupported BIOT resample method: {self.resample_method}")
        if self.short_window_policy != "right_zero_pad":
            raise ValueError(f"Unsupported BIOT short-window policy: {self.short_window_policy}")


@dataclass(frozen=True)
class BiotLoadResult:
    model: nn.Module
    model_id: str
    revision: str | None
    braindecode_version: str
    input_channel_names: tuple[str, ...]
    canonical_input_channel_names: tuple[str, ...]
    interpolation_method: str
    interpolation_mode: str
    interpolation_trainable: bool
    interpolation_matrix_shape: tuple[int, int]
    parameter_count: int
    checkpoint_sha256: str
    encoder_tensor_count: int
    encoder_load_validated: bool
    ignored_checkpoint_encoder_keys: tuple[str, ...]
    checkpoint_cache_dir: Path


def _prepare_braindecode_runtime() -> None:
    """Keep MNE, Matplotlib, Numba, and Hub caches out of the user home."""

    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/physiotrace_matplotlib")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/physiotrace_numba")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/physiotrace_xdg")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _braindecode_biot_symbols() -> tuple[type[nn.Module], str]:
    _prepare_braindecode_runtime()
    try:
        import braindecode
        from braindecode.models import InterpolatedBIOT
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "BIOT extraction requires Braindecode 1.5.1 and huggingface-hub. "
            "Install the package requirements before running this audit."
        ) from exc
    return InterpolatedBIOT, str(braindecode.__version__)


def _resolve_device(device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def canonicalize_biot_channel_names(channel_names: Sequence[str]) -> tuple[str, ...]:
    canonical: list[str] = []
    for raw_name in channel_names:
        name = str(raw_name).strip()
        canonical.append(BIOT_CHANNEL_ALIASES.get(name.upper(), name))
    if len(set(canonical)) != len(canonical):
        raise ValueError(f"Channel aliases produce duplicate names: {canonical}")
    return tuple(canonical)


def build_biot_chs_info(
    channel_names: Sequence[str],
    *,
    sfreq: float = BIOT_INPUT_FS,
    montage_name: str = "standard_1020",
) -> list[dict[str, Any]]:
    """Build the MNE channel metadata required by ``InterpolatedBIOT``."""

    _prepare_braindecode_runtime()
    try:
        import mne
    except ModuleNotFoundError as exc:
        raise RuntimeError("Building BIOT channel geometry requires MNE.") from exc

    canonical_names = canonicalize_biot_channel_names(channel_names)
    mne.set_log_level("ERROR")
    info = mne.create_info(
        ch_names=list(canonical_names),
        sfreq=float(sfreq),
        ch_types=["eeg"] * len(canonical_names),
    )
    info.set_montage(
        mne.channels.make_standard_montage(montage_name),
        match_case=True,
        on_missing="raise",
    )
    return copy.deepcopy(list(info["chs"]))


def _resampled_sample_count(n_times: int, config: BiotPreprocessConfig) -> int:
    duration_seconds = int(n_times) / float(config.source_sfreq)
    return max(1, int(round(duration_seconds * float(config.target_sfreq))))


def preprocess_signal_for_biot(
    signal: np.ndarray,
    config: BiotPreprocessConfig,
) -> np.ndarray:
    """Resample one ``(channels, times)`` signal and pad BIOT-short windows.

    The original BIOT loaders scale each canonical channel by its 95th
    absolute-value quantile. With ``InterpolatedBIOT`` that scaling must happen
    *after* the fixed spatial projection, so it is applied in
    :func:`extract_biot_embeddings`, not here.
    """

    value = np.asarray(signal, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"Expected signal with shape (channels, times), got {value.shape}.")
    if value.shape[-1] < 1:
        raise ValueError("BIOT input must contain at least one time sample.")
    value = np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

    target_samples = _resampled_sample_count(value.shape[-1], config)
    if target_samples != value.shape[-1]:
        from scipy.signal import resample

        value = resample(value, target_samples, axis=-1).astype(np.float32)

    if value.shape[-1] < config.minimum_samples:
        pad_width = int(config.minimum_samples - value.shape[-1])
        value = np.pad(value, ((0, 0), (0, pad_width)), mode="constant")

    value = np.asarray(value, dtype=np.float32)
    if not np.isfinite(value).all():
        raise ValueError("BIOT input contains non-finite values after preprocessing.")
    return value


class BiotArrayDataset(Dataset):
    def __init__(self, signals: np.ndarray, config: BiotPreprocessConfig) -> None:
        if signals.ndim != 3:
            raise ValueError(f"Expected signals with shape (N, C, T), got {signals.shape}.")
        self.signals = np.asarray(signals, dtype=np.float32)
        self.config = config

    def __len__(self) -> int:
        return int(self.signals.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        signal = preprocess_signal_for_biot(self.signals[int(index)], self.config)
        valid_samples = min(
            _resampled_sample_count(self.signals.shape[-1], self.config),
            signal.shape[-1],
        )
        return torch.from_numpy(signal), int(index), int(valid_samples)


def quantile_normalize_biot_channels(
    signal: torch.Tensor,
    *,
    quantile: float = 0.95,
    eps: float = 1e-8,
    valid_samples: int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply BIOT's per-sample, per-channel robust amplitude scaling.

    ``valid_samples`` excludes artificial right-padding from the scale
    statistic while retaining the padded tensor required by the encoder.
    """

    absolute = signal.abs()

    if valid_samples is not None:
        if isinstance(valid_samples, torch.Tensor):
            counts = [int(value) for value in valid_samples.detach().cpu().tolist()]
        else:
            counts = [int(valid_samples)] * int(signal.shape[0])
        if len(counts) != signal.shape[0]:
            raise ValueError(
                f"Expected {signal.shape[0]} valid-sample counts, got {len(counts)}."
            )
        if any(count < 1 or count > signal.shape[-1] for count in counts):
            raise ValueError(
                f"valid_samples must be in [1, {signal.shape[-1]}], got {counts}."
            )
        if len(set(counts)) == 1:
            absolute_for_scale = absolute[..., : counts[0]]
        else:
            scales = [
                _torch_quantile(
                    absolute[row : row + 1, ..., :count],
                    quantile=float(quantile),
                    device=signal.device,
                )
                for row, count in enumerate(counts)
            ]
            scale = torch.cat(scales, dim=0)
            return signal / scale.clamp_min(float(eps))
    else:
        absolute_for_scale = absolute

    scale = _torch_quantile(
        absolute_for_scale,
        quantile=float(quantile),
        device=signal.device,
    )
    return signal / scale.clamp_min(float(eps))


def _torch_quantile(
    absolute: torch.Tensor,
    *,
    quantile: float,
    device: torch.device,
) -> torch.Tensor:
    try:
        return torch.quantile(absolute, q=quantile, dim=-1, keepdim=True)
    except RuntimeError:
        # Some MPS releases do not implement quantile. Keep the fallback
        # deterministic and move only the small normalization statistic.
        return torch.quantile(
            absolute.detach().cpu(),
            q=quantile,
            dim=-1,
            keepdim=True,
        ).to(device)


def _forward_biot_features(
    model: nn.Module,
    batch_x: torch.Tensor,
    preprocess_config: BiotPreprocessConfig,
    valid_samples: int | torch.Tensor | None = None,
) -> torch.Tensor:
    interpolation_layer = getattr(model, "interpolation_layer", None)
    encoder = getattr(model, "encoder", None)
    if interpolation_layer is None or encoder is None:
        raise TypeError(
            "Expected an InterpolatedBIOT model with interpolation_layer and encoder."
        )

    canonical_x = interpolation_layer(batch_x)
    if preprocess_config.normalize_after_interpolation:
        canonical_x = quantile_normalize_biot_channels(
            canonical_x,
            quantile=preprocess_config.normalization_quantile,
            eps=preprocess_config.normalization_eps,
            valid_samples=(
                valid_samples
                if preprocess_config.exclude_right_padding_from_normalization
                else None
            ),
        )
    features = encoder(canonical_x)
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError(
            "BIOT encoder must return a 2D feature tensor; "
            f"got {type(features).__name__} with shape {getattr(features, 'shape', None)}."
        )
    return features


def _checkpoint_weights_path(
    model_id: str,
    *,
    revision: str | None,
    cache_dir: Path,
) -> Path:
    local_dir = Path(model_id).expanduser()
    if local_dir.is_dir():
        candidates = [
            local_dir / "model.safetensors",
            local_dir / "pytorch_model.bin",
        ]
        candidates.extend(sorted(local_dir.glob("*.safetensors")))
        candidates.extend(sorted(local_dir.glob("*.bin")))
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"No checkpoint weights found in local directory: {local_dir}")

    if revision is None:
        raise ValueError(
            "A pinned revision is required for a remote BIOT checkpoint."
        )
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=model_id,
            filename="model.safetensors",
            revision=revision,
            cache_dir=cache_dir,
        )
    ).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def biot_checkpoint_cache_identity(
    model_id: str,
    revision: str | None,
) -> str:
    """Return an immutable cache identity for local or pinned Hub weights."""

    local_dir = Path(model_id).expanduser()
    if local_dir.is_dir():
        checkpoint_path = _checkpoint_weights_path(
            str(local_dir),
            revision=None,
            cache_dir=local_dir,
        )
        return f"sha256:{_sha256_file(checkpoint_path)}"
    if revision is None:
        raise ValueError(
            "A pinned revision is required for a remote BIOT checkpoint."
        )
    return f"huggingface:{model_id}@{revision}"


def _load_checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        return load_file(str(path), device="cpu")
    except SafetensorError:
        pass

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and isinstance(loaded.get("state_dict"), dict):
        loaded = loaded["state_dict"]
    if not isinstance(loaded, dict) or not all(
        isinstance(value, torch.Tensor) for value in loaded.values()
    ):
        raise RuntimeError(f"Unsupported BIOT checkpoint state structure: {path}")
    return loaded


def _validate_loaded_encoder(
    model: nn.Module,
    checkpoint_state: dict[str, torch.Tensor],
) -> tuple[int, tuple[str, ...]]:
    model_state = model.state_dict()
    encoder_keys = {key for key in model_state if key.startswith("encoder.")}
    checkpoint_encoder_keys = {
        key for key in checkpoint_state if key.startswith("encoder.")
    }
    if not encoder_keys:
        raise RuntimeError("Loaded BIOT model exposes no encoder tensors.")

    missing = sorted(encoder_keys - checkpoint_encoder_keys)
    unexpected = sorted(checkpoint_encoder_keys - encoder_keys)
    # Braindecode 1.3 saved this deterministic arange buffer; 1.5.1 registers
    # the same runtime buffer as non-persistent, so it is safe to ignore.
    allowed_unexpected = {"encoder.index"}
    unsupported_unexpected = sorted(set(unexpected) - allowed_unexpected)
    shape_mismatch = sorted(
        key
        for key in encoder_keys & checkpoint_encoder_keys
        if model_state[key].shape != checkpoint_state[key].shape
    )
    value_mismatch = sorted(
        key
        for key in encoder_keys & checkpoint_encoder_keys
        if model_state[key].shape == checkpoint_state[key].shape
        and not torch.equal(model_state[key].detach().cpu(), checkpoint_state[key])
    )
    if missing or unsupported_unexpected or shape_mismatch or value_mismatch:
        raise RuntimeError(
            "BIOT encoder checkpoint validation failed: "
            f"missing={missing}, unexpected={unsupported_unexpected}, "
            f"shape_mismatch={shape_mismatch}, value_mismatch={value_mismatch}."
        )
    return len(encoder_keys), tuple(unexpected)


def load_biot_pretrained(
    *,
    channel_names: Sequence[str],
    n_times: int,
    model_id: str = DEFAULT_BIOT_MODEL_ID,
    revision: str | None = DEFAULT_BIOT_MODEL_REVISION,
    cache_dir: str | Path = DEFAULT_HF_CACHE_DIR,
    sfreq: float = BIOT_INPUT_FS,
    n_outputs: int = 2,
    interpolation_method: str = "spline",
    interpolation_mode: str = "name_match",
    device: torch.device | str | None = None,
) -> BiotLoadResult:
    """Load and freeze the SHHS+PREST contrastive BIOT encoder."""

    InterpolatedBIOT, braindecode_version = _braindecode_biot_symbols()
    if braindecode_version != BIOT_REQUIRED_BRAINDECODE_VERSION:
        raise RuntimeError(
            "This adapter is pinned to Braindecode "
            f"{BIOT_REQUIRED_BRAINDECODE_VERSION}; found {braindecode_version}."
        )

    resolved_device = _resolve_device(device)
    resolved_cache_dir = Path(cache_dir).expanduser().resolve()
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    canonical_names = canonicalize_biot_channel_names(channel_names)
    chs_info = build_biot_chs_info(canonical_names, sfreq=sfreq)

    load_kwargs: dict[str, Any] = {
        "chs_info": chs_info,
        "n_times": int(n_times),
        "sfreq": float(sfreq),
        "n_outputs": int(n_outputs),
        "interpolation_method": interpolation_method,
        "interpolation_mode": interpolation_mode,
        "trainable": False,
        "strict": False,
        "cache_dir": resolved_cache_dir,
    }
    if not Path(model_id).expanduser().is_dir() and revision is not None:
        load_kwargs["revision"] = revision

    model = InterpolatedBIOT.from_pretrained(model_id, **load_kwargs)
    matrix = getattr(getattr(model, "interpolation_layer", None), "matrix", None)
    if matrix is None or matrix.ndim != 2:
        raise RuntimeError("InterpolatedBIOT did not expose a 2D interpolation matrix.")
    checkpoint_path = _checkpoint_weights_path(
        str(model_id),
        revision=None if Path(model_id).expanduser().is_dir() else revision,
        cache_dir=resolved_cache_dir,
    )
    checkpoint_state = _load_checkpoint_state(checkpoint_path)
    encoder_tensor_count, ignored_checkpoint_encoder_keys = _validate_loaded_encoder(
        model,
        checkpoint_state,
    )
    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    return BiotLoadResult(
        model=model,
        model_id=str(model_id),
        revision=None if Path(model_id).expanduser().is_dir() else revision,
        braindecode_version=braindecode_version,
        input_channel_names=tuple(str(name) for name in channel_names),
        canonical_input_channel_names=canonical_names,
        interpolation_method=interpolation_method,
        interpolation_mode=interpolation_mode,
        interpolation_trainable=False,
        interpolation_matrix_shape=tuple(int(size) for size in matrix.shape),
        parameter_count=sum(int(parameter.numel()) for parameter in model.parameters()),
        checkpoint_sha256=_sha256_file(checkpoint_path),
        encoder_tensor_count=encoder_tensor_count,
        encoder_load_validated=True,
        ignored_checkpoint_encoder_keys=ignored_checkpoint_encoder_keys,
        checkpoint_cache_dir=resolved_cache_dir,
    )


def extract_biot_embeddings(
    model: nn.Module,
    signals: np.ndarray,
    preprocess_config: BiotPreprocessConfig,
    *,
    device: torch.device | str | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    show_progress: bool = True,
) -> np.ndarray:
    """Extract row-aligned frozen BIOT embeddings from ``(N, C, T)`` arrays."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    resolved_device = _resolve_device(device or model_device)

    dataset = BiotArrayDataset(signals, preprocess_config)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )
    features: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    model.eval()
    iterator = tqdm(loader, desc="BIOT embeddings", leave=False) if show_progress else loader
    with torch.inference_mode():
        for batch_x, batch_idx, batch_valid_samples in iterator:
            batch_x = batch_x.to(resolved_device, dtype=torch.float32)
            batch_features = _forward_biot_features(
                model,
                batch_x,
                preprocess_config,
                valid_samples=batch_valid_samples,
            )
            features.append(batch_features.detach().cpu().numpy().astype(np.float32))
            indices.append(batch_idx.numpy())

    if not features:
        return np.empty((0, BIOT_EMBEDDING_DIM), dtype=np.float32)

    embeddings = np.concatenate(features, axis=0)
    order = np.concatenate(indices, axis=0)
    if not np.array_equal(order, np.arange(len(dataset))):
        aligned = np.empty_like(embeddings)
        aligned[order] = embeddings
        embeddings = aligned
    if embeddings.ndim != 2 or embeddings.shape[0] != len(dataset):
        raise ValueError(f"Unexpected BIOT embedding shape: {embeddings.shape}.")
    if not np.isfinite(embeddings).all():
        raise ValueError("BIOT embeddings contain non-finite values.")
    return embeddings.astype(np.float32)
