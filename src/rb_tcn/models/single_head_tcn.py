"""版本 1：单头 TCN（规格书 §12）。

- 1A（head="mean"）：TCN → Linear(out, 1)，输出 mu，目标 y_return_5d。
- 1B（head="var"）：TCN → Linear(out, 1)，输出 log_var，目标 y_log_var_5d；
  推理时转换为带下限的 var。

公共设置：weight_norm、ReLU、dilations=[1,2,4,...]、batch_size=64、kernel_size=3、
loss=MSE（§11、§12.1）。
"""

from __future__ import annotations

import logging
import math

import torch
from torch import nn

from ..constants import LOG_VAR_MAX, LOG_VAR_MIN, VARIANCE_FLOOR
from .tcn_blocks import TCNStack

logger = logging.getLogger(__name__)


def init_linear_(m: nn.Linear) -> None:
    """显式线性初始化：xavier_uniform（无偏置默认不强制设置）。"""
    nn.init.xavier_uniform_(m.weight)


class SingleHeadTCN(nn.Module):
    """单头 TCN：共享 TCN 栈 + 一个输出头（均值或对数方差）。

    Args:
        num_channels: [C_in, ...]（C_in = 特征数）。
        head: "mean" 或 "var"。
        kernel_size / dropout: TCN 栈参数。
        log_var_bounds: [min, max] 对数方差钳制（head="var" 时生效）。
        variance_floor: 方差下限（head="var" 时生效）。
    """

    def __init__(
        self,
        num_channels: list[int],
        *,
        head: str = "mean",
        kernel_size: int = 3,
        dropout: float = 0.0,
        log_var_bounds: tuple[float, float] = (LOG_VAR_MIN, LOG_VAR_MAX),
        variance_floor: float = VARIANCE_FLOOR,
    ):
        super().__init__()
        if head not in ("mean", "var"):
            raise ValueError(f"head must be 'mean' or 'var', got {head!r}")
        if len(num_channels) < 2:
            raise ValueError(f"num_channels must be [C_in, ...], got {num_channels}")

        self.head = head
        self.num_channels = list(num_channels)
        self.log_var_bounds = tuple(log_var_bounds)
        self.variance_floor = float(variance_floor)

        self.tcn = TCNStack(num_channels, kernel_size=kernel_size, dropout=dropout)
        self.out_linear = nn.Linear(num_channels[-1], 1)
        init_linear_(self.out_linear)

        self._receptive_field = self.tcn.receptive_field()
        logger.debug("SingleHeadTCN(%s) receptive_field=%d",
                     head, self._receptive_field)

    # ── 前向 ───────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入 [B, C, L] → 输出 [B, 1]。

        - head="mean"：mu（不激活）。
        - head="var"：log_var（不激活，钳制在 forward_var 中处理）。
        """
        h = self.tcn(x)[:, :, -1]          # 只取最后时间步（§11.3）
        return self.out_linear(h)

    def forward_mu(self, x: torch.Tensor) -> torch.Tensor:
        """均值输出：head="mean" 时返回 mu；head="var" 时返回 NaN 占位。"""
        raw = self.forward(x)
        if self.head == "mean":
            return raw
        return torch.full_like(raw, float("nan"))

    def forward_var(self, x: torch.Tensor) -> torch.Tensor:
        """方差输出：var = max(exp(clamp(log_var)), variance_floor)。

        - head="var"：由 log_var 转换。
        - head="mean"：返回 NaN 占位。
        """
        raw = self.forward(x)
        if self.head == "var":
            lo, hi = self.log_var_bounds
            return torch.maximum(torch.exp(torch.clamp(raw, lo, hi)),
                                 torch.tensor(self.variance_floor, device=raw.device))
        return torch.full_like(raw, float("nan"))

    def receptive_field(self) -> int:
        return self._receptive_field

    def predict_components(self, x: torch.Tensor):
        """统一接口 (mu, log_var, var)，[B,1]；不适用分量返回 NaN。"""
        raw = self.forward(x)
        if self.head == "mean":
            return (raw,
                    torch.full_like(raw, float("nan")),
                    torch.full_like(raw, float("nan")))
        lo, hi = self.log_var_bounds
        var = torch.maximum(torch.exp(torch.clamp(raw, lo, hi)),
                            torch.tensor(self.variance_floor, device=raw.device))
        return (torch.full_like(raw, float("nan")),
                torch.clamp(raw, lo, hi),
                var)
