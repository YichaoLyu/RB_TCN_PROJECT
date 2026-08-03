"""版本 2：双头 TCN（规格书 §13）。

共享 TCN 栈 + 双输出头（§13.1）：

    mean_head    = Linear(out_channels, 1)
    log_var_head = Linear(out_channels, 16) -> SiLU() -> Linear(16, 1)

推理时：

    mu       = mean_head(h)
    log_var  = clamp(log_var_head(h), log_var_min, log_var_max)
    var      = max(exp(log_var), variance_floor)

两阶段训练中阶段 1 冻结方差头（§13.3 第 1 条），见 trainer_dual_stage。
"""

from __future__ import annotations

import logging

import torch
from torch import nn

from ..constants import LOG_VAR_MAX, LOG_VAR_MIN, VARIANCE_FLOOR
from .single_head_tcn import init_linear_
from .tcn_blocks import TCNStack

logger = logging.getLogger(__name__)


class DualHeadTCN(nn.Module):
    """共享 TCN + 均值头 + 对数方差头（SiLU 隐层）。

    Args:
        num_channels: [C_in, ...]。
        kernel_size / dropout: TCN 栈参数。
        log_var_bounds: 对数方差钳制 [min, max]（默认 log(1e-8) ~ log(1)）。
        variance_floor: 方差下限。
        var_hidden: 方差头隐层宽度（默认 16，规格书 §13.1）。
    """

    def __init__(
        self,
        num_channels: list[int],
        *,
        kernel_size: int = 3,
        dropout: float = 0.0,
        log_var_bounds: tuple[float, float] = (LOG_VAR_MIN, LOG_VAR_MAX),
        variance_floor: float = VARIANCE_FLOOR,
        var_hidden: int = 16,
        log_var_bias_init: float | None = None,
    ):
        super().__init__()
        if len(num_channels) < 2:
            raise ValueError(f"num_channels must be [C_in, ...], got {num_channels}")
        if var_hidden < 1:
            raise ValueError(f"var_hidden must be >= 1, got {var_hidden}")

        self.num_channels = list(num_channels)
        self.log_var_bounds = tuple(log_var_bounds)
        self.variance_floor = float(variance_floor)
        self.var_hidden = int(var_hidden)
        self.log_var_bias_init = log_var_bias_init

        self.tcn = TCNStack(num_channels, kernel_size=kernel_size, dropout=dropout)
        self.mean_head = nn.Linear(num_channels[-1], 1)
        self.log_var_head = nn.Sequential(
            nn.Linear(num_channels[-1], self.var_hidden),
            nn.SiLU(),
            nn.Linear(self.var_hidden, 1),
        )
        init_linear_(self.mean_head)
        for m in self.log_var_head:
            if isinstance(m, nn.Linear):
                init_linear_(m)
        # 方差头末层 bias 初始化（§11.4 显式初始化）：
        # 默认 0（xavier 语义）；传入 log_var_bias_init 时置为该值，用于把
        # log_var 起始点放到训练集实现方差量级（log 均值 ~ -7），避免 GNLL
        # 阶段 2 陷入 var=clamp_max 的退化局部最优（详见 PROGRESS Phase 5）。
        if log_var_bias_init is not None:
            last = self.log_var_head[-1]
            nn.init.constant_(last.bias, float(log_var_bias_init))

        self._receptive_field = self.tcn.receptive_field()
        logger.debug("DualHeadTCN receptive_field=%d", self._receptive_field)

    # ── 前向 ───────────────────────────────────────────────────────
    def forward_raw(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (mu, raw_log_var)，均 [B, 1]，不钳制（供训练/GNLL 使用）。"""
        h = self.tcn(x)[:, :, -1]          # 只取最后时间步（§11.3）
        mu = self.mean_head(h)
        log_var_raw = self.log_var_head(h)
        return mu, log_var_raw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输出 mu（[B, 1]），方差头忽略（接口兼容）。"""
        mu, _ = self.forward_raw(x)
        return mu

    def forward_mu(self, x: torch.Tensor) -> torch.Tensor:
        mu, _ = self.forward_raw(x)
        return mu

    def forward_var(self, x: torch.Tensor) -> torch.Tensor:
        """var = max(exp(clamp(raw_log_var)), variance_floor)，[B, 1]。"""
        _, raw_log_var = self.forward_raw(x)
        lo, hi = self.log_var_bounds
        return torch.maximum(torch.exp(torch.clamp(raw_log_var, lo, hi)),
                             torch.tensor(self.variance_floor, device=raw_log_var.device))

    def forward_log_var(self, x: torch.Tensor) -> torch.Tensor:
        """钳制后的 log_var（[B, 1]，供预测文件/报告使用）。"""
        _, raw = self.forward_raw(x)
        lo, hi = self.log_var_bounds
        return torch.clamp(raw, lo, hi)

    def freeze_var_head(self) -> None:
        """阶段 1：冻结方差头参数（§13.3）。"""
        for p in self.log_var_head.parameters():
            p.requires_grad = False

    def unfreeze_var_head(self) -> None:
        """阶段 2：解冻全部参数（§13.3）。"""
        for p in self.log_var_head.parameters():
            p.requires_grad = True

    def head_frozen(self) -> bool:
        return all(not p.requires_grad for p in self.log_var_head.parameters())

    def predict_components(self, x: torch.Tensor):
        """统一接口 (mu, log_var, var)，[B,1]。"""
        mu, raw = self.forward_raw(x)
        lo, hi = self.log_var_bounds
        log_var = torch.clamp(raw, lo, hi)
        var = torch.maximum(torch.exp(log_var),
                            torch.tensor(self.variance_floor, device=raw.device))
        return mu, log_var, var

    def receptive_field(self) -> int:
        return self._receptive_field
