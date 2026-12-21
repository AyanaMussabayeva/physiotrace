from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CBRAMOD_MODEL_ID = "braindecode/cbramod-pretrained"
DEFAULT_CBRAMOD_MODEL_REVISION = "584cdc415913739a05d84bf0c1cb3db397764507"
DEFAULT_CBRAMOD_CHECKPOINT_SHA256 = (
    "a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3"
)
DEFAULT_HF_CACHE_DIR = PROJECT_ROOT / "external_checkpoints" / "huggingface"

CBRAMOD_INPUT_FS = 200.0
CBRAMOD_PATCH_SIZE = 200
CBRAMOD_EMBEDDING_DIM = 200
CBRAMOD_REQUIRED_BRAINDECODE_VERSION = "1.5.1"
CBRAMOD_READOUT = "encoder_token_mean_channels_time_200d"
CBRAMOD_BACKBONE_PREFIXES = ("patch_embedding.", "encoder.", "proj_out.")


@dataclass(frozen=True)
class CBraModPreprocessConfig:
    source_sfreq: float
    amplitude_scale: float = 1.0
    target_sfreq: float = CBRAMOD_INPUT_FS
    patch_size: int = CBRAMOD_PATCH_SIZE
    resample_method: str = "scipy_signal_resample"
    short_window_policy: str = "right_zero_pad_to_patch"

    def __post_init__(self) -> None:
        if not np.isfinite(self.source_sfreq) or self.source_sfreq <= 0:
            raise ValueError("source_sfreq must be finite and positive.")
        if not np.isfinite(self.target_sfreq) or self.target_sfreq <= 0:
            raise ValueError("target_sfreq must be finite and positive.")
        if not np.isfinite(self.amplitude_scale) or self.amplitude_scale <= 0:
            raise ValueError("amplitude_scale must be finite and positive.")
        if self.target_sfreq != CBRAMOD_INPUT_FS:
            raise ValueError(
                f"The pinned CBraMod checkpoint requires {CBRAMOD_INPUT_FS:g} Hz."
            )
        if self.patch_size != CBRAMOD_PATCH_SIZE:
            raise ValueError(
                "The pinned CBraMod checkpoint requires "
                f"{CBRAMOD_PATCH_SIZE}-sample patches."
            )
        if self.resample_method != "scipy_signal_resample":
            raise ValueError(
                f"Unsupported CBraMod resample method: {self.resample_method}"
            )
        if self.short_window_policy != "right_zero_pad_to_patch":
            raise ValueError(
                "Unsupported CBraMod short-window policy: "
                f"{self.short_window_policy}"
            )


@dataclass(frozen=True)
class CBraModLoadResult:
    model: nn.Module
    model_id: str
    revision: str | None
    braindecode_version: str
    n_times: int
    patch_size: int
    embedding_dim: int
    feature_readout: str
    parameter_count: int
    checkpoint_path: Path
    checkpoint_sha256: str
    checkpoint_tensor_count: int
    encoder_tensor_count: int
    encoder_load_validated: bool
    checkpoint_cache_dir: Path


def _prepare_braindecode_runtime() -> None:
    """Keep MNE, Matplotlib, Numba, and Hub caches out of the user home."""

    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/physiotrace_matplotlib")
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/physiotrace_numba")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/physiotrace_xdg")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _braindecode_cbramod_symbols() -> tuple[type[nn.Module], str]:
    _prepare_braindecode_runtime()
    try:
        import braindecode
        from braindecode.models import CBraMod
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "CBraMod extraction requires Braindecode 1.5.1, safetensors, "
            "and huggingface-hub."
        ) from exc
    return CBraMod, str(braindecode.__version__)


def _resolve_device(device: torch.device | str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resampled_sample_count(
    n_times: int,
    config: CBraModPreprocessConfig,
) -> int:
    duration_seconds = int(n_times) / float(config.source_sfreq)
    return max(1, int(round(duration_seconds * float(config.target_sfreq))))


def _padded_sample_count(
    n_times: int,
    config: CBraModPreprocessConfig,
) -> int:
    patch_size = int(config.patch_size)
    return ((int(n_times) + patch_size - 1) // patch_size) * patch_size


def preprocess_signal_for_cbramod(
    signal: np.ndarray,
    config: CBraModPreprocessConfig,
) -> np.ndarray:
    """Convert one ``(channels, times)`` window to CBraMod input units.

    Resampling preserves physical duration. The result is right-padded with
    zeros to the next complete one-second, 200-sample patch. ``amplitude_scale``
    is explicit because the two PhysioTRACE EEG loaders use different units:
    NMT/MNE signals are volts (``1e4``), whereas ERP arrays are microvolts
    (``1 / 100``).
    """

    value = np.asarray(signal, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(
            f"Expected signal with shape (channels, times), got {value.shape}."
        )
    if value.shape[-1] < 1:
        raise ValueError("CBraMod input must contain at least one time sample.")
    value = np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)

    target_samples = _resampled_sample_count(value.shape[-1], config)
    if target_samples != value.shape[-1]:
        from scipy.signal import resample

        value = resample(value, target_samples, axis=-1).astype(np.float32)

    value = value * np.float32(config.amplitude_scale)
    padded_samples = _padded_sample_count(value.shape[-1], config)
    if padded_samples != value.shape[-1]:
        value = np.pad(
            value,
            ((0, 0), (0, padded_samples - value.shape[-1])),
            mode="constant",
        )

    value = np.asarray(value, dtype=np.float32)
    if value.shape[-1] % config.patch_size != 0:
        raise RuntimeError(
            "CBraMod preprocessing did not produce complete temporal patches."
        )
    if not np.isfinite(value).all():
        raise ValueError("CBraMod input contains non-finite values after preprocessing.")
    return value


class CBraModArrayDataset(Dataset):
    def __init__(
        self,
        signals: np.ndarray,
        config: CBraModPreprocessConfig,
    ) -> None:
        if signals.ndim != 3:
            raise ValueError(
                f"Expected signals with shape (N, C, T), got {signals.shape}."
            )
        self.signals = np.asarray(signals, dtype=np.float32)
        self.config = config

    def __len__(self) -> int:
        return int(self.signals.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        signal = preprocess_signal_for_cbramod(
            self.signals[int(index)],
            self.config,
        )
        return torch.from_numpy(signal), int(index)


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
        raise FileNotFoundError(
            f"No CBraMod checkpoint weights found in local directory: {local_dir}"
        )

    if revision is None:
        raise ValueError(
            "A pinned revision is required for a remote CBraMod checkpoint."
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


def cbramod_checkpoint_cache_identity(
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
            "A pinned revision is required for a remote CBraMod checkpoint."
        )
    return f"huggingface:{model_id}@{revision}"


def _load_checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    # Hub snapshots may resolve ``model.safetensors`` to a content-addressed
    # blob with no filename suffix. Try the safe tensor parser first rather
    # than inferring the serialization format from the resolved cache path.
    from safetensors import SafetensorError
    from safetensors.torch import load_file

    try:
        loaded = load_file(str(path), device="cpu")
    except SafetensorError:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict) and isinstance(loaded.get("state_dict"), dict):
            loaded = loaded["state_dict"]

    if not isinstance(loaded, dict) or not all(
        isinstance(value, torch.Tensor) for value in loaded.values()
    ):
        raise RuntimeError(f"Unsupported CBraMod checkpoint state structure: {path}")
    return dict(loaded)


def _validate_loaded_encoder(
    model: nn.Module,
    checkpoint_state: dict[str, torch.Tensor],
) -> tuple[int, int]:
    """Validate every encoder tensor before the reconstruction projection is removed."""

    model_state = model.state_dict()
    encoder_keys = {
        key for key in model_state if key.startswith(CBRAMOD_BACKBONE_PREFIXES)
    }
    checkpoint_encoder_keys = {
        key
        for key in checkpoint_state
        if key.startswith(CBRAMOD_BACKBONE_PREFIXES)
    }
    if not encoder_keys:
        raise RuntimeError("Loaded CBraMod model exposes no encoder tensors.")

    missing = sorted(encoder_keys - checkpoint_encoder_keys)
    unexpected = sorted(checkpoint_encoder_keys - encoder_keys)
    shape_mismatch = sorted(
        key
        for key in encoder_keys & checkpoint_encoder_keys
        if model_state[key].shape != checkpoint_state[key].shape
    )
    value_mismatch = sorted(
        key
        for key in encoder_keys & checkpoint_encoder_keys
        if model_state[key].shape == checkpoint_state[key].shape
        and not torch.equal(
            model_state[key].detach().cpu(),
            checkpoint_state[key].detach().cpu(),
        )
    )
    if missing or unexpected or shape_mismatch or value_mismatch:
        raise RuntimeError(
            "CBraMod encoder checkpoint validation failed: "
            f"missing={missing}, unexpected={unexpected}, "
            f"shape_mismatch={shape_mismatch}, value_mismatch={value_mismatch}."
        )
    return len(encoder_keys), len(checkpoint_state)


def load_cbramod_pretrained(
    *,
    n_times: int,
    model_id: str = DEFAULT_CBRAMOD_MODEL_ID,
    revision: str | None = DEFAULT_CBRAMOD_MODEL_REVISION,
    cache_dir: str | Path = DEFAULT_HF_CACHE_DIR,
    device: torch.device | str | None = None,
) -> CBraModLoadResult:
    """Load, strictly validate, and freeze the pinned CBraMod encoder.

    The checkpoint's ``proj_out`` reconstruction projection is first loaded
    strictly and compared tensor-for-tensor. It is replaced with ``Identity``
    only after validation so the audit pools the contextual encoder tokens.
    """

    if int(n_times) < CBRAMOD_PATCH_SIZE:
        raise ValueError(
            f"CBraMod n_times must be at least {CBRAMOD_PATCH_SIZE}, got {n_times}."
        )
    if int(n_times) % CBRAMOD_PATCH_SIZE != 0:
        raise ValueError(
            f"CBraMod n_times must be divisible by {CBRAMOD_PATCH_SIZE}, got {n_times}."
        )

    CBraMod, braindecode_version = _braindecode_cbramod_symbols()
    if braindecode_version != CBRAMOD_REQUIRED_BRAINDECODE_VERSION:
        raise RuntimeError(
            "This adapter is pinned to Braindecode "
            f"{CBRAMOD_REQUIRED_BRAINDECODE_VERSION}; found "
            f"{braindecode_version}."
        )

    resolved_device = _resolve_device(device)
    resolved_cache_dir = Path(cache_dir).expanduser().resolve()
    resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    effective_revision = None if Path(model_id).expanduser().is_dir() else revision
    checkpoint_path = _checkpoint_weights_path(
        model_id,
        revision=effective_revision,
        cache_dir=resolved_cache_dir,
    )
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    if (
        model_id == DEFAULT_CBRAMOD_MODEL_ID
        and effective_revision == DEFAULT_CBRAMOD_MODEL_REVISION
        and checkpoint_sha256 != DEFAULT_CBRAMOD_CHECKPOINT_SHA256
    ):
        raise RuntimeError(
            "Pinned CBraMod checkpoint SHA-256 mismatch: expected "
            f"{DEFAULT_CBRAMOD_CHECKPOINT_SHA256}, got {checkpoint_sha256}."
        )
    checkpoint_state = _load_checkpoint_state(checkpoint_path)

    model = CBraMod(return_encoder_output=True)
    load_result = model.load_state_dict(checkpoint_state, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            "Strict CBraMod load returned "
            f"missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}."
        )
    encoder_tensor_count, checkpoint_tensor_count = _validate_loaded_encoder(
        model,
        checkpoint_state,
    )
    parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())

    projection = getattr(model, "proj_out", None)
    if not isinstance(projection, nn.Module):
        raise RuntimeError("Loaded CBraMod model exposes no proj_out module.")
    model.proj_out = nn.Identity()
    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    return CBraModLoadResult(
        model=model,
        model_id=str(model_id),
        revision=effective_revision,
        braindecode_version=braindecode_version,
        n_times=int(n_times),
        patch_size=CBRAMOD_PATCH_SIZE,
        embedding_dim=CBRAMOD_EMBEDDING_DIM,
        feature_readout=CBRAMOD_READOUT,
        parameter_count=parameter_count,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_tensor_count=checkpoint_tensor_count,
        encoder_tensor_count=encoder_tensor_count,
        encoder_load_validated=True,
        checkpoint_cache_dir=resolved_cache_dir,
    )


def _forward_cbramod_features(
    model: nn.Module,
    batch_x: torch.Tensor,
) -> torch.Tensor:
    tokens = model(batch_x)
    if isinstance(tokens, dict):
        tokens = tokens.get("features")
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 4:
        raise ValueError(
            "CBraMod encoder must return (batch, channels, patches, embedding) "
            f"tokens; got {type(tokens).__name__} with shape "
            f"{getattr(tokens, 'shape', None)}."
        )
    if tokens.shape[-1] != CBRAMOD_EMBEDDING_DIM:
        raise ValueError(f"Unexpected CBraMod token shape: {tuple(tokens.shape)}.")
    if tokens.shape[1] != batch_x.shape[1]:
        raise ValueError(
            "CBraMod token channel count does not match the input: "
            f"{tokens.shape[1]} versus {batch_x.shape[1]}."
        )
    expected_patches = batch_x.shape[-1] // CBRAMOD_PATCH_SIZE
    if tokens.shape[2] != expected_patches:
        raise ValueError(
            "CBraMod token patch count does not match the input: "
            f"{tokens.shape[2]} versus {expected_patches}."
        )
    return tokens.mean(dim=(1, 2))


def extract_cbramod_embeddings(
    model: nn.Module,
    signals: np.ndarray,
    preprocess_config: CBraModPreprocessConfig,
    *,
    device: torch.device | str | None = None,
    batch_size: int = 64,
    num_workers: int = 0,
    show_progress: bool = True,
) -> np.ndarray:
    """Extract deterministic, row-aligned 200-D frozen CBraMod embeddings."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if num_workers < 0:
        raise ValueError("num_workers must be non-negative.")
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    resolved_device = _resolve_device(device or model_device)
    model.to(resolved_device)

    dataset = CBraModArrayDataset(signals, preprocess_config)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
    )
    features: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    model.eval()
    iterator = (
        tqdm(loader, desc="CBraMod embeddings", leave=False)
        if show_progress
        else loader
    )
    with torch.inference_mode():
        for batch_x, batch_idx in iterator:
            batch_x = batch_x.to(resolved_device, dtype=torch.float32)
            batch_features = _forward_cbramod_features(model, batch_x)
            features.append(
                batch_features.detach().cpu().numpy().astype(np.float32)
            )
            indices.append(batch_idx.numpy())

    if not features:
        return np.empty((0, CBRAMOD_EMBEDDING_DIM), dtype=np.float32)

    embeddings = np.concatenate(features, axis=0)
    order = np.concatenate(indices, axis=0)
    if not np.array_equal(order, np.arange(len(dataset))):
        aligned = np.empty_like(embeddings)
        aligned[order] = embeddings
        embeddings = aligned
    expected_shape = (len(dataset), CBRAMOD_EMBEDDING_DIM)
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected CBraMod embedding shape: {embeddings.shape}; "
            f"expected {expected_shape}."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("CBraMod embeddings contain non-finite values.")
    return embeddings.astype(np.float32)
