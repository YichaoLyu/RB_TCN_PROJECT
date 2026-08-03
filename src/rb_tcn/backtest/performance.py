"""回测绩效指标（规格书 §17.4）。

- 年化收益率：CAGR，equity_end^(252 / n) - 1（n = 区间交易日数）。
- 最大回撤：min(drawdown_t)，drawdown = equity / running_max - 1；
  报告为负数（与 §17.4 第 3 条约定一致）。
- 夏普比率：mean(日对数策略收益) / std(ddof=1) * sqrt(252)，
  无风险利率默认 0。

全部输入为日对数收益序列；至少 2 个交易日，否则返回 NaN。
"""

from __future__ import annotations

import math

import numpy as np


def annualized_return(daily_log_return: np.ndarray, *,
                      annualization_days: int = 252) -> float:
    """年化收益率（CAGR，§17.4 第 1 条）。"""
    r = np.asarray(daily_log_return, dtype="float64").reshape(-1)
    r = r[~np.isnan(r)]
    if len(r) < 2:
        return float("nan")
    total = float(np.sum(r))
    return math.exp(total * annualization_days / len(r)) - 1.0


def max_drawdown(drawdown: np.ndarray) -> float:
    """最大回撤：min(drawdown_t)，负数（§17.4 第 2 条）。"""
    d = np.asarray(drawdown, dtype="float64").reshape(-1)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    return float(np.min(d))


def sharpe_ratio(daily_log_return: np.ndarray, *,
                 annualization_days: int = 252,
                 risk_free_rate: float = 0.0) -> float:
    """夏普比率（§17.4 第 4 条）。

    日对数收益、无风险利率 0、ddof=1；样本 < 2 或 std 为 0 时返回 NaN。
    """
    r = np.asarray(daily_log_return, dtype="float64").reshape(-1)
    r = r[~np.isnan(r)]
    if len(r) < 2:
        return float("nan")
    rf_daily = risk_free_rate / annualization_days
    excess = r - rf_daily
    sd = float(np.std(excess, ddof=1))
    if not math.isfinite(sd) or sd < 1e-12:
        return float("nan")
    return float(np.mean(excess) / sd * math.sqrt(annualization_days))
