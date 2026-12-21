"""Frozen MERL ResNet18 ECG encoder.

The ResNet implementation is adapted from the official MERL repository at
commit 2a38649285e16eff75b69aeb64f2366b380c1a9e:
https://github.com/cheliu-computation/MERL-ICML2024

MIT License

Copyright (c) 2024 Che Liu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

# Encoder-only checkpoint res18_best_encoder.pth from the official MERL Google Drive folder.
CHECKPOINT_URL = "https://drive.google.com/uc?export=download&id=1NG__hPjm8_5c9BiUmCzjlC2Og6ArCtww"
CHECKPOINT_FILE = "res18_best_encoder.pth"
CHECKPOINT_SHA256 = "38ba669c2cc319670c4172d8c292f123e86b8e7106b1a68bb7e10dd89f09daf5"
BATCH_SIZE = 8
# PTB-XL stores aVL before aVF; MERL was pretrained in the MIMIC order, aVF before aVL.
PTBXL_LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
MERL_LEADS = ("I", "II", "III", "AVR", "AVF", "AVL", "V1", "V2", "V3", "V4", "V5", "V6")


class MerlBasicBlock(nn.Module):
    """Official MERL one-dimensional ResNet basic block."""

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return torch.relu(out)


class MerlResNet18Encoder(nn.Module):
    """Official MERL ResNet18 backbone with the classifier removed."""

    def __init__(self) -> None:
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv1d(
            12,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

    def _make_layer(
        self,
        out_channels: int,
        *,
        blocks: int,
        stride: int,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (blocks - 1)
        layers: list[nn.Module] = []
        for block_stride in strides:
            layers.append(
                MerlBasicBlock(
                    self.in_channels,
                    out_channels,
                    stride=block_stride,
                )
            )
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        return self.layer4(out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = self.forward_sequence(x)
        return self.avgpool(sequence).flatten(1)




def load(checkpoint_path, device) -> MerlResNet18Encoder:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items() if isinstance(value, torch.Tensor)}
    model = MerlResNet18Encoder()
    model.load_state_dict({key: value for key, value in state.items() if not key.startswith("linear.")}, strict=True)
    return model.requires_grad_(False).eval().to(device)


def preprocess(signal: np.ndarray, fields: dict) -> np.ndarray:
    """Official MERL input: first 5,000 samples at 500 Hz, MIMIC lead order, min-max over the record."""
    signal = np.asarray(signal, dtype=np.float32)
    if float(fields["fs"]) != 500.0 or signal.shape[0] < 5000 or not np.isfinite(signal).all():
        raise ValueError("expected a finite 500 Hz record of at least 5,000 samples")
    names = [str(name).upper() for name in fields["sig_name"]]
    signal = signal[:5000].T[[names.index(lead) for lead in MERL_LEADS]]
    low = np.float32(signal.min())
    normalized = (signal - low) / (np.float32(signal.max() - low) + np.float32(1e-8))
    return np.ascontiguousarray(normalized, dtype=np.float32)


@torch.inference_mode()
def embed(model: MerlResNet18Encoder, batch: np.ndarray, device, stats=None) -> np.ndarray:
    return model(torch.from_numpy(batch).to(device, dtype=torch.float32)).cpu().numpy().astype(np.float32)
