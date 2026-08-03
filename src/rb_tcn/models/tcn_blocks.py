"""TCN 基础组件（规格书 §11）。

- 因果 Conv1d（padding 在左侧补足，右侧裁剪 chomp）保证序列因果性。
- 每个 TemporalBlock：Conv1d → weight_norm → Chomp1d → ReLU → Dropout →
  第二组同结构卷积 → 残差连接（通道不一致时 1x1 Conv1d 投影）→ ReLU。
- dilation 按层数自动生成 [1, 2, 4, ...]（2^(level)）。
- 显式初始化（kaiming_uniform 卷积 / xavier_uniform 线性），受调用时全局种子控制。
- 每层因果感受野 = 1 + (kernel-1) * (2^L - 1)，供实现方审计。
"""

from __future__ import annotations

import logging
import math

import torch
from torch import nn
from torch.nn.utils import weight_norm

logger = logging.getLogger(__name__)


class Chomp1d(nn.Module):
    """裁剪序列末尾 ``chomp_size`` 个时间步（配合因果 padding）。"""

    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size]


def init_conv_(m: nn.Conv1d) -> None:
    """显式卷积初始化：kaiming_uniform(a=sqrt(5))（ReLU 激活，weight_norm 对象）。"""
    nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
    if m.bias is not None:
        fan_in = m.weight.shape[1] * m.weight.shape[2]
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(m.bias, -bound, bound)


class TemporalBlock(nn.Module):
    """一个带残差连接的因果 TCN 块（§11.1）。

    Args:
        in_channels: 输入通道数。
        out_channels: 输出通道数。
        kernel_size: 卷积核（全项目固定 3）。
        dilation: 本层膨胀率（第 L 层为 2^L）。
        dropout: 丢弃率。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        if dilation < 1:
            raise ValueError(f"dilation must be >= 1, got {dilation}")

        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        pad = (self.kernel_size - 1) * self.dilation  # 左侧因果 padding 总量

        # 两组：Conv1d -> weight_norm -> Chomp1d -> ReLU -> Dropout
        self.conv1 = weight_norm(nn.Conv1d(in_channels, out_channels,
                                           self.kernel_size, dilation=self.dilation,
                                           padding=pad))
        self.chomp1 = Chomp1d(pad)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(nn.Conv1d(out_channels, out_channels,
                                           self.kernel_size, dilation=self.dilation,
                                           padding=pad))
        self.chomp2 = Chomp1d(pad)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # 残差投影：通道不一致时用 1x1 Conv1d（§11.1 第 7 条）
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, 1)

        self._apply_explicit_init()

    def _apply_explicit_init(self) -> None:
        init_conv_(self.conv1)
        init_conv_(self.conv2)
        if self.downsample is not None:
            init_conv_(self.downsample)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout1(self.relu1(self.chomp1(self.conv1(x))))
        out = self.dropout2(self.relu2(self.chomp2(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.relu2(out + res)  # 残差相加后 ReLU（§11.1 第 8 条）

    def receptive_field(self) -> int:
        """本块在时间维度上的因果感受野（单层）。"""
        return 1 + (self.kernel_size - 1) * self.dilation


class TCNStack(nn.Module):
    """堆叠 TemporalBlock（§11.2）。

    Args:
        num_channels: [C_in, C_1, ..., C_L]；dilations 按层数自动生成
                     [1, 2, 4, ..., 2^(L-1)]。
        kernel_size / dropout: 每层透传。
    """

    def __init__(self, num_channels: list[int], kernel_size: int = 3,
                 dropout: float = 0.0):
        super().__init__()
        if len(num_channels) < 2:
            raise ValueError(
                f"num_channels must have at least [C_in, C_out], got {num_channels}")
        self.num_channels = list(num_channels)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)

        layers = []
        n_layers = len(num_channels) - 1
        for i in range(n_layers):
            dilation = 2 ** i
            layers.append(TemporalBlock(
                num_channels[i], num_channels[i + 1],
                kernel_size=self.kernel_size, dilation=dilation, dropout=self.dropout))
        self.net = nn.Sequential(*layers)

        self.dilations = [2 ** i for i in range(n_layers)]
        self._apply_explicit_init()

    def _apply_explicit_init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                init_conv_(m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def receptive_field(self) -> int:
        """整堆因果感受野 = 1 + (k-1) * Σ 2^i = 1 + (k-1)*(2^L - 1)。"""
        return 1 + (self.kernel_size - 1) * (2 ** (len(self.num_channels) - 1) - 1)


def tcn_receptive_field(num_channels: list[int], kernel_size: int) -> int:
    """静态工具：给定配置的整堆感受野（供测试与日志审计）。"""
    n = len(num_channels) - 1
    return 1 + (kernel_size - 1) * (2 ** n - 1)
