"""回归与排序指标（规格书 §14.1-§14.3）。

- MSE：mean((pred - target)^2)。
- RankIC：评估区间内 mu 与 y_return_5d 的 Spearman 相关系数。
- RankICIR：按自然月计算月度 RankIC，每月有效样本 < 5 时跳过，
  RankICIR = mean(monthly) / std(monthly, ddof=1)，不年化（规格书 §14.3 默认）。
- 样本数不足或任一序列为常数时返回 NaN 并记录原因（§14.2）。
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def mse(pred: np.ndarray, target: np.ndarray) -> float:
    """MSE（§14.1）。pred/target 中 NaN 配对样本剔除并记录（标签缺失场景）。

    预测本身为 NaN 属于异常（调用方应已修复），此处仅对"标签缺失"容忍。
    """
    pred = np.asarray(pred, dtype="float64").reshape(-1)
    target = np.asarray(target, dtype="float64").reshape(-1)
    if len(pred) != len(target):
        raise ValueError(f"pred ({len(pred)}) and target ({len(target)}) length mismatch")
    mask = ~(np.isnan(pred) | np.isnan(target))
    if not mask.all():
        dropped = int((~mask).sum())
        logger.debug("mse: dropped %d NaN pairs", dropped)
        pred, target = pred[mask], target[mask]
    if len(pred) == 0:
        return float("nan")
    return float(np.mean((pred - target) ** 2))


def rankic(pred: np.ndarray, target: np.ndarray,
           *, why: dict[str, Any] | None = None) -> float:
    """RankIC：Spearman 相关（§14.2）。

    样本 < 2 或任一序列常数时返回 NaN，原因写入 ``why``（调用方可记录）。
    """
    pred = np.asarray(pred, dtype="float64").reshape(-1)
    target = np.asarray(target, dtype="float64").reshape(-1)
    if len(pred) != len(target):
        raise ValueError(f"pred ({len(pred)}) and target ({len(target)}) length mismatch")
    mask = ~(np.isnan(pred) | np.isnan(target))
    pred, target = pred[mask], target[mask]
    if len(pred) < 2:
        if why is not None:
            why["rankic"] = f"insufficient samples ({len(pred)} < 2)"
        return float("nan")
    if np.unique(pred).size < 2 or np.unique(target).size < 2:
        if why is not None:
            why["rankic"] = "constant sequence (pred or target)"
        return float("nan")
    rho, _ = stats.spearmanr(pred, target)
    return float(rho)


def monthly_rankic_series(pred: np.ndarray, target: np.ndarray,
                          dates: pd.Series, *, min_samples: int = 5) -> pd.Series:
    """按自然月聚合的月度 RankIC（§14.3 明细，供审计/改用其他定义）。

    Args:
        pred / target: 评估区间预测与实现值。
        dates: 与 pred 等长的日期序列（评估区间内）。
        min_samples: 月内有效样本数下限，不足跳过（默认 5）。

    Returns:
        Series（索引为 YYYY-MM），月内样本不足或无法计算时该月缺失。
    """
    pred = np.asarray(pred, dtype="float64").reshape(-1)
    target = np.asarray(target, dtype="float64").reshape(-1)
    if len(pred) != len(target) or len(pred) != len(dates):
        raise ValueError("pred/target/dates length mismatch")
    mask = ~(np.isnan(pred) | np.isnan(target))
    df = pd.DataFrame({
        "ym": pd.to_datetime(np.asarray(dates)[mask]).strftime("%Y-%m"),
        "pred": pred[mask],
        "target": target[mask],
    })
    out: dict[str, float] = {}
    for ym, sub in df.groupby("ym", sort=True):
        if len(sub) < min_samples:
            continue
        if np.unique(sub["pred"]).size < 2 or np.unique(sub["target"]).size < 2:
            continue
        rho, _ = stats.spearmanr(sub["pred"], sub["target"])
        out[ym] = float(rho)
    return pd.Series(out, dtype="float64", name="monthly_rankic")


def rankicir(pred: np.ndarray, target: np.ndarray, dates: pd.Series,
             *, min_samples: int = 5, why: dict[str, Any] | None = None) -> float:
    """RankICIR（§14.3）：月度 RankIC 均值 / 标准差（ddof=1），不年化。"""
    monthly = monthly_rankic_series(pred, target, dates, min_samples=min_samples)
    if len(monthly) < 2:
        if why is not None:
            why["rankicir"] = f"valid months {len(monthly)} < 2"
        return float("nan")
    if np.std(monthly.to_numpy(), ddof=1) < 1e-12:
        if why is not None:
            why["rankicir"] = "monthly rankic constant"
        return float("nan")
    return float(np.mean(monthly) / np.std(monthly.to_numpy(), ddof=1))


def coverage(lower: np.ndarray, upper: np.ndarray, target: np.ndarray) -> float:
    """覆盖率：实际值落在区间 [lower, upper] 内的比例（§14.6）。

    区间边界 NaN（预测无效）视为未覆盖；实际值 NaN 对剔除。
    """
    lower = np.asarray(lower, dtype="float64").reshape(-1)
    upper = np.asarray(upper, dtype="float64").reshape(-1)
    target = np.asarray(target, dtype="float64").reshape(-1)
    mask = ~np.isnan(target)
    if not mask.any():
        return float("nan")
    l, u, t = lower[mask], upper[mask], target[mask]
    if np.isnan(l).any() or np.isnan(u).any():
        raise ValueError("coverage: NaN in interval bounds (fix predictions first)")
    return float(np.mean((t >= l) & (t <= u)))
