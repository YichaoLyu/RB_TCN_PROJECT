"""损失函数（规格书 §12.1、§13.2）。

- MSE：版本 1 全部阶段与版本 2 阶段 1。
- GNLL：版本 2 阶段 2，口径与报告/选参保持一致（常数项 0.5*log(2π) 省略）：
      GNLL = mean[0.5 * (log_var + (y - mu)^2 / var)]
      var = max(exp(clamp(log_var, log_var_min, log_var_max)), variance_floor)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..constants import LOG_VAR_MAX, LOG_VAR_MIN, VARIANCE_FLOOR


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """逐元素 MSE（mean 归约），target 自动 reshape 到 pred 形状。"""
    return F.mse_loss(pred, target.reshape_as(pred))


def gaussian_nll_loss(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    y: torch.Tensor,
    *,
    log_var_min: float = LOG_VAR_MIN,
    log_var_max: float = LOG_VAR_MAX,
    variance_floor: float = VARIANCE_FLOOR,
) -> torch.Tensor:
    """高斯负对数似然（省略 0.5*log(2π) 常数，全流程统一口径）。

    Args:
        mu / log_var: 模型输出 [B, 1]。
        y: 观测 [B]（或 [B, 1]）。
        log_var_min/max: 对数方差钳制；variance_floor: 方差下限。
    """
    if mu.shape[-1] != 1:
        raise ValueError(f"mu must be [B, 1], got {tuple(mu.shape)}")
    y = y.reshape_as(mu)
    log_var = torch.clamp(log_var, log_var_min, log_var_max)
    var = torch.maximum(torch.exp(log_var),
                        torch.tensor(variance_floor, dtype=log_var.dtype,
                                     device=log_var.device))
    return torch.mean(0.5 * (log_var + (y - mu) ** 2 / var))
