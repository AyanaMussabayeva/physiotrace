"""Frozen CLEF-Small single-lead encoder (Nokia Bell Labs, BSD 3-Clause Clear License).

Checkpoint-compatible adaptation of the CLEF-Small ``Net1D`` backbone from
https://github.com/Nokia-Bell-Labs/ecg-foundation-model (commit 0a1156e,
``clef/baselines/models/CLEF.py``); the license text is in ``CLEF_LICENSE.txt``.
The embedding is the 256-dimensional pooled feature of lead II at 500 Hz,
standardized with the mean and SD of the site-0 training records.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CHECKPOINT_URL = "https://zenodo.org/records/17572734/files/clef_small.ckpt?download=1"
CHECKPOINT_SHA256 = "b0574117825d37399ce26685712a792bf5febe096bd90e21d3baa4c5f65c2e45"
BATCH_SIZE = 128


class SamePadConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        input_length = inputs.shape[-1]
        output_length = (input_length + self.stride - 1) // self.stride
        total_padding = max(
            0,
            (output_length - 1) * self.stride
            + self.kernel_size
            - input_length,
        )
        left = total_padding // 2
        return self.conv(F.pad(inputs, (left, total_padding - left)))


class SamePadMaxPool1d(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.max_pool = nn.MaxPool1d(kernel_size=kernel_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        total_padding = max(0, self.kernel_size - 1)
        left = total_padding // 2
        return self.max_pool(F.pad(inputs, (left, total_padding - left)))


class Swish(nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs * torch.sigmoid(inputs)


class BasicBlock(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        ratio: float,
        kernel_size: int,
        stride: int,
        groups: int,
        downsample: bool,
        is_first_block: bool,
        use_bn: bool,
        use_do: bool,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.downsample = downsample
        self.stride = stride if downsample else 1
        self.is_first_block = is_first_block
        self.use_bn = use_bn
        self.use_do = use_do
        middle_channels = int(out_channels * ratio)

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.activation1 = Swish()
        self.do1 = nn.Dropout(p=0.5)
        self.conv1 = SamePadConv1d(in_channels, middle_channels, 1, 1)

        self.bn2 = nn.BatchNorm1d(middle_channels)
        self.activation2 = Swish()
        self.do2 = nn.Dropout(p=0.5)
        self.conv2 = SamePadConv1d(
            middle_channels,
            middle_channels,
            kernel_size,
            self.stride,
            groups,
        )

        self.bn3 = nn.BatchNorm1d(middle_channels)
        self.activation3 = Swish()
        self.do3 = nn.Dropout(p=0.5)
        self.conv3 = SamePadConv1d(middle_channels, out_channels, 1, 1)

        self.se_fc1 = nn.Linear(out_channels, out_channels // 2)
        self.se_fc2 = nn.Linear(out_channels // 2, out_channels)
        self.se_activation = Swish()
        if downsample:
            self.max_pool = SamePadMaxPool1d(self.stride)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        identity = inputs
        output = inputs
        if not self.is_first_block:
            if self.use_bn:
                output = self.bn1(output)
            output = self.activation1(output)
            if self.use_do:
                output = self.do1(output)
        output = self.conv1(output)

        if self.use_bn:
            output = self.bn2(output)
        output = self.activation2(output)
        if self.use_do:
            output = self.do2(output)
        output = self.conv2(output)

        if self.use_bn:
            output = self.bn3(output)
        output = self.activation3(output)
        if self.use_do:
            output = self.do3(output)
        output = self.conv3(output)

        squeeze = output.mean(-1)
        squeeze = self.se_activation(self.se_fc1(squeeze))
        squeeze = torch.sigmoid(self.se_fc2(squeeze))
        output = torch.einsum("bct,bc->bct", output, squeeze)

        if self.downsample:
            identity = self.max_pool(identity)
        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            left = (self.out_channels - self.in_channels) // 2
            right = self.out_channels - self.in_channels - left
            identity = F.pad(identity, (left, right))
            identity = identity.transpose(-1, -2)
        return output + identity


class BasicStage(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        ratio: float,
        kernel_size: int,
        stride: int,
        groups: int,
        stage_index: int,
        blocks: int,
        use_bn: bool,
        use_do: bool,
    ) -> None:
        super().__init__()
        self.block_list = nn.ModuleList()
        for block_index in range(blocks):
            self.block_list.append(
                BasicBlock(
                    in_channels=in_channels if block_index == 0 else out_channels,
                    out_channels=out_channels,
                    ratio=ratio,
                    kernel_size=kernel_size,
                    stride=stride if block_index == 0 else 1,
                    groups=groups,
                    downsample=block_index == 0,
                    is_first_block=stage_index == 0 and block_index == 0,
                    use_bn=use_bn,
                    use_do=use_do,
                )
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = inputs
        for block in self.block_list:
            output = block(output)
        return output


class CLEFSmall(nn.Module):
    """Checkpoint-compatible frozen CLEF-Small single-lead backbone."""

    def __init__(self) -> None:
        super().__init__()
        base_filters = 32
        ratio = 0.5
        filter_list = (32, 64, 64, 128, 128, 256)
        block_list = (1, 1, 2, 2, 2, 2)
        kernel_size = 16
        stride = 2
        groups_width = 8
        use_bn = False
        use_do = False

        self.first_conv = SamePadConv1d(1, base_filters, kernel_size, 2)
        self.first_bn = nn.BatchNorm1d(base_filters)
        self.first_activation = Swish()
        stages: list[nn.Module] = []
        in_channels = base_filters
        for stage_index, (out_channels, blocks) in enumerate(
            zip(filter_list, block_list, strict=True)
        ):
            stages.append(
                BasicStage(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    ratio=ratio,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=out_channels // groups_width,
                    stage_index=stage_index,
                    blocks=blocks,
                    use_bn=use_bn,
                    use_do=use_do,
                )
            )
            in_channels = out_channels
        self.stage_list = nn.ModuleList(stages)
        self.dense = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.first_activation(self.first_conv(inputs))
        for stage in self.stage_list:
            output = stage(output)
        return self.dense(output.mean(-1))



def load(checkpoint_path, device) -> CLEFSmall:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["state_dict"]
    if not state or not all(key.startswith("backbone.") for key in state):
        raise ValueError("CLEF checkpoint must contain only backbone.* entries")
    model = CLEFSmall()
    model.load_state_dict({key.removeprefix("backbone."): value for key, value in state.items()}, strict=True)
    return model.requires_grad_(False).eval().to(device)


def preprocess(signal: np.ndarray, fields: dict) -> np.ndarray:
    """Lead II of a 10 s, 500 Hz record as float32 (5000,)."""
    lead = np.asarray(signal, dtype=np.float32)[:, [str(n).upper() for n in fields["sig_name"]].index("II")]
    if lead.shape != (5000,) or float(fields["fs"]) != 500.0 or not np.isfinite(lead).all():
        raise ValueError("expected a finite 10 s, 500 Hz lead II")
    return np.ascontiguousarray(lead)


def input_stats(records, read) -> tuple[float, float]:
    """Mean and SD over all samples of the site-0 training records (strat_fold 1-8)."""
    train = records[records.cohort.eq("site0_primary") & records.strat_fold.le(8)]
    waveforms = np.stack([read(name) for name in train.filename_hr])
    return float(waveforms.mean(dtype=np.float64)), float(waveforms.std(dtype=np.float64))


@torch.inference_mode()
def embed(model: CLEFSmall, batch: np.ndarray, device, stats) -> np.ndarray:
    mean, std = stats
    standardised = (batch - mean) / std
    inputs = torch.from_numpy(standardised.astype(np.float32, copy=False)[:, None, :]).to(device)
    return model(inputs).cpu().numpy().astype(np.float32)
