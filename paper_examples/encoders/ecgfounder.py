"""Frozen ECGFounder 12-lead encoder (PKUDigitalHealth/ECGFounder, MIT License).

The Net1D architecture below is the official ECGFounder ``net1d.py``, trimmed to
inference. The embedding is the 1,024-dimensional penultimate feature of the
12-lead checkpoint, on per-record z-scored PTB-XL 500 Hz records.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CHECKPOINT_URL = "https://huggingface.co/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth"
CHECKPOINT_SHA256 = "ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997"
BATCH_SIZE = 8
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


class MyConv1dPadSame(nn.Module):
    """Official ECGFounder SAME-padding Conv1d primitive."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, groups: int = 1) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        pad = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        pad_left = pad // 2
        pad_right = pad - pad_left
        return self.conv(F.pad(x, (pad_left, pad_right), "constant", 0))


class MyMaxPool1dPadSame(nn.Module):
    """Official ECGFounder SAME-padding MaxPool1d primitive."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.max_pool = nn.MaxPool1d(kernel_size=self.kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = max(0, self.kernel_size - 1)
        pad_left = pad // 2
        pad_right = pad - pad_left
        return self.max_pool(F.pad(x, (pad_left, pad_right), "constant", 0))


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class BasicBlock(nn.Module):
    """ECGFounder bottleneck residual block with squeeze-and-excitation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ratio: float,
        kernel_size: int,
        stride: int,
        groups: int,
        downsample: bool,
        *,
        is_first_block: bool = False,
        use_bn: bool = True,
        use_do: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.downsample = bool(downsample)
        self.stride = int(stride) if self.downsample else 1
        self.is_first_block = bool(is_first_block)
        self.use_bn = bool(use_bn)
        self.use_do = bool(use_do)
        middle_channels = int(self.out_channels * ratio)

        self.bn1 = nn.BatchNorm1d(self.in_channels)
        self.activation1 = Swish()
        self.do1 = nn.Dropout(p=0.5)
        self.conv1 = MyConv1dPadSame(self.in_channels, middle_channels, kernel_size=1, stride=1)

        self.bn2 = nn.BatchNorm1d(middle_channels)
        self.activation2 = Swish()
        self.do2 = nn.Dropout(p=0.5)
        self.conv2 = MyConv1dPadSame(
            middle_channels,
            middle_channels,
            kernel_size=kernel_size,
            stride=self.stride,
            groups=groups,
        )

        self.bn3 = nn.BatchNorm1d(middle_channels)
        self.activation3 = Swish()
        self.do3 = nn.Dropout(p=0.5)
        self.conv3 = MyConv1dPadSame(middle_channels, self.out_channels, kernel_size=1, stride=1)

        reduction = 2
        self.se_fc1 = nn.Linear(self.out_channels, self.out_channels // reduction)
        self.se_fc2 = nn.Linear(self.out_channels // reduction, self.out_channels)
        self.se_activation = Swish()

        if self.downsample:
            self.max_pool = MyMaxPool1dPadSame(kernel_size=self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x

        if not self.is_first_block:
            if self.use_bn:
                out = self.bn1(out)
            out = self.activation1(out)
            if self.use_do:
                out = self.do1(out)
        out = self.conv1(out)

        if self.use_bn:
            out = self.bn2(out)
        out = self.activation2(out)
        if self.use_do:
            out = self.do2(out)
        out = self.conv2(out)

        if self.use_bn:
            out = self.bn3(out)
        out = self.activation3(out)
        if self.use_do:
            out = self.do3(out)
        out = self.conv3(out)

        se = out.mean(-1)
        se = self.se_fc1(se)
        se = self.se_activation(se)
        se = self.se_fc2(se)
        out = torch.einsum("abc,ab->abc", out, torch.sigmoid(se))

        if self.downsample:
            identity = self.max_pool(identity)
        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            left = (self.out_channels - self.in_channels) // 2
            right = self.out_channels - self.in_channels - left
            identity = F.pad(identity, (left, right), "constant", 0).transpose(-1, -2)

        return out + identity


class BasicStage(nn.Module):
    """ECGFounder stage: a sequence of residual bottleneck blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ratio: float,
        kernel_size: int,
        stride: int,
        groups: int,
        i_stage: int,
        m_blocks: int,
        *,
        use_bn: bool = True,
        use_do: bool = True,
    ) -> None:
        super().__init__()
        block_list: list[nn.Module] = []
        for i_block in range(m_blocks):
            block_list.append(
                BasicBlock(
                    in_channels=in_channels if i_block == 0 else out_channels,
                    out_channels=out_channels,
                    ratio=ratio,
                    kernel_size=kernel_size,
                    stride=stride if i_block == 0 else 1,
                    groups=groups,
                    downsample=i_block == 0,
                    is_first_block=i_stage == 0 and i_block == 0,
                    use_bn=use_bn,
                    use_do=use_do,
                )
            )
        self.block_list = nn.ModuleList(block_list)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for block in self.block_list:
            out = block(out)
        return out


class Net1D(nn.Module):
    """Minimal vendored ECGFounder Net1D implementation.

    The architecture is copied from the official ECGFounder `net1d.py` source and trimmed to
    the modules required for frozen 12-lead feature extraction.
    """

    def __init__(
        self,
        in_channels: int,
        base_filters: int,
        ratio: float,
        filter_list: list[int],
        m_blocks_list: list[int],
        kernel_size: int,
        stride: int,
        groups_width: int,
        n_classes: int,
        *,
        use_bn: bool = True,
        use_do: bool = True,
        return_features: bool = False,
    ) -> None:
        super().__init__()
        self.return_features = bool(return_features)
        self.use_bn = bool(use_bn)

        self.first_conv = MyConv1dPadSame(
            in_channels=in_channels,
            out_channels=base_filters,
            kernel_size=kernel_size,
            stride=2,
        )
        self.first_bn = nn.BatchNorm1d(base_filters)
        self.first_activation = Swish()

        stages: list[nn.Module] = []
        stage_in_channels = base_filters
        for i_stage, (out_channels, m_blocks) in enumerate(zip(filter_list, m_blocks_list, strict=True)):
            stages.append(
                BasicStage(
                    in_channels=stage_in_channels,
                    out_channels=out_channels,
                    ratio=ratio,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=out_channels // groups_width,
                    i_stage=i_stage,
                    m_blocks=m_blocks,
                    use_bn=use_bn,
                    use_do=use_do,
                )
            )
            stage_in_channels = out_channels
        self.stage_list = nn.ModuleList(stages)
        self.dense = nn.Linear(stage_in_channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        out = self.first_conv(x)
        if self.use_bn:
            out = self.first_bn(out)
        out = self.first_activation(out)

        for stage in self.stage_list:
            out = stage(out)

        deep_features = out.mean(-1)
        logits = self.dense(deep_features)
        if self.return_features:
            return logits, deep_features
        return logits


def build_ecgfounder_12lead_model(*, return_features: bool = True) -> Net1D:
    """Build the official 12-lead ECGFounder architecture."""

    return Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        use_bn=False,
        use_do=False,
        n_classes=150,
        return_features=return_features,
    )



def load(checkpoint_path, device) -> Net1D:
    model = build_ecgfounder_12lead_model(return_features=True)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state = {key.removeprefix("module."): value for key, value in state.items() if isinstance(value, torch.Tensor)}
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"checkpoint does not match the architecture: {result}")
    return model.to(device).eval().requires_grad_(False)


def preprocess(signal: np.ndarray, fields: dict) -> np.ndarray:
    """WFDB record (time, leads) -> (12, 5000) in canonical lead order, z-scored over the whole record."""
    names = [str(name).upper() for name in fields["sig_name"]]
    signal = np.asarray(signal, dtype=np.float32).T[[names.index(lead) for lead in LEADS]]
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    signal = (signal - signal.mean()) / (signal.std() + 1e-8)
    if signal.shape != (12, 5000) or float(fields["fs"]) != 500.0:
        raise ValueError(f"expected a 10 s, 500 Hz, 12-lead record, got {signal.shape} at {fields['fs']} Hz")
    return signal.astype(np.float32)


@torch.no_grad()
def embed(model: Net1D, batch: np.ndarray, device, stats=None) -> np.ndarray:
    _, features = model(torch.from_numpy(batch).to(device, dtype=torch.float32))
    return features.cpu().numpy().astype(np.float32)
