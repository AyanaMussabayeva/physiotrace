"""The paper's shared-backbone ERP and ECG encoder: a 1D ResNet-18 with per-sample channel normalization.

Copied from the paper's training code (sharable_modules/pipeline/models.py);
only the parts needed to load a trained checkpoint and compute embeddings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class StdPerSample(nn.Module):
    """Per-sample normalization over time for each channel independently."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True).clamp_min(self.eps)
        return (x - mean) / std


class ResNet1DBasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                                            nn.BatchNorm1d(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.bn2(self.conv2(self.act(self.bn1(self.conv1(x)))))
        identity = x if self.downsample is None else self.downsample(x)
        return self.act(out + identity)


class ResNet1DEncoder(nn.Module):
    def __init__(self, n_channels: int, *, embedding_dim: int = 64, dropout: float = 0.2,
                 layers=(2, 2, 2, 2), base_channels: int = 64, block_kernel_size: int = 7) -> None:
        super().__init__()
        self.input_norm = StdPerSample()
        self.stem = nn.Sequential(nn.Conv1d(n_channels, base_channels, 7, stride=2, padding=3, bias=False),
                                  nn.BatchNorm1d(base_channels), nn.GELU(), nn.MaxPool1d(3, stride=2, padding=1))
        stages, in_channels = [], base_channels
        for index, (depth, width) in enumerate(zip(layers, (base_channels * 2 ** i for i in range(4)))):
            blocks = [ResNet1DBasicBlock(in_channels, width, stride=1 if index == 0 else 2, kernel_size=block_kernel_size)]
            blocks += [ResNet1DBasicBlock(width, width, kernel_size=block_kernel_size) for _ in range(1, depth)]
            stages.append(nn.Sequential(*blocks))
            in_channels = width
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(in_channels, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(self.stages(self.stem(self.input_norm(x)))).squeeze(-1)
        return self.head(self.dropout(z))


def load_encoder(checkpoint: Path, n_channels: int, device: str) -> ResNet1DEncoder:
    """The encoder part of a saved task, contrastive or masked-reconstruction model."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    encoder = ResNet1DEncoder(n_channels)
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")})
    return encoder.to(device).eval()


@torch.no_grad()
def embed(encoder: ResNet1DEncoder, x: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    parts = [encoder(torch.from_numpy(np.array(x[i:i + batch_size], dtype=np.float32)).to(device)).cpu().numpy()
             for i in range(0, len(x), batch_size)]
    return np.concatenate(parts).astype(np.float32)
