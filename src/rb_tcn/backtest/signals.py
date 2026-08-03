"""回测信号生成（规格书 §17.1-§17.2）。

在交易日 t 结算后，用截至 t 的预测 (mu_t, var_t) 生成目标仓位：

    position_t = clip(mu_t / max(var_t, variance_floor), -position_cap, +position_cap)

该仓位最早 t+1 生效（execution_lag=1，§17.2 第 3 条）。每 5 个交易日
（rebalance_every）重新计算一次，非重叠调仓序列；两次调仓之间的日子
沿用上一次调仓日的仓位（§17.3：strategy_return_d = position_{d-1} * return_d）。

无效预测（mu/var 缺失、var 非正）时该周期仓位为 0 并记录原因（§17.2 第 5 条）。
预测表为 §16.2 schema 的完整三切分表，本模块只做信号映射，不涉及价格。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..constants import VARIANCE_FLOOR

logger = logging.getLogger(__name__)

POSITION_COLUMNS = ["date", "signal_date", "position", "is_rebalance", "reason"]


@dataclass(frozen=True)
class SignalResult:
    """调仓信号输出。

    Attributes:
        signals: 每交易日一行（区间内全部交易日），含当日生效仓位。
        rebalances: 仅调仓日行（signal_date 对应每周期首个生效日）。
        stats: 诊断统计（触底比例、触及上限比例、无效周期数、调仓次数）。
    """

    signals: pd.DataFrame
    rebalances: pd.DataFrame
    stats: dict[str, Any]


def compute_position(
    mu: float | np.ndarray,
    var: float | np.ndarray,
    *,
    position_cap: float = 2.0,
    variance_floor: float = VARIANCE_FLOOR,
) -> tuple[float | np.ndarray, str | None]:
    """单点或向量化目标仓位。

    position = clip(mu / max(var, floor), -cap, +cap)。

    Returns:
        (position, reason)：预测无效时 position=0 且 reason 非空；
        有效时 reason=None。
    """
    mu = np.asarray(mu, dtype="float64")
    var = np.asarray(var, dtype="float64")
    if mu.shape != var.shape:
        raise ValueError(f"mu shape {mu.shape} != var shape {var.shape}")
    out = np.zeros_like(mu)
    reason = np.full(mu.shape, None, dtype=object)

    invalid = ~(np.isfinite(mu) & np.isfinite(var))
    low_var = ~invalid & (var <= variance_floor)
    out[~invalid & ~low_var] = np.clip(
        mu[~invalid & ~low_var] / var[~invalid & ~low_var],
        -position_cap, position_cap)
    reason[invalid] = "invalid prediction (mu/var NaN or inf)"
    reason[low_var] = "var at floor (<= variance_floor)"

    if np.ndim(mu) == 0:  # 标量输入 -> 标量输出
        return float(out[()]), reason[()] if reason[()] is not None else None
    return out, reason


def build_signals(
    pred: pd.DataFrame,
    *,
    start_date: str,
    end_date: str,
    rebalance_every: int = 5,
    position_cap: float = 2.0,
    execution_lag_days: int = 1,
    variance_floor: float = VARIANCE_FLOOR,
    date_col: str = "date",
) -> SignalResult:
    """由预测表生成调仓信号（§17.2）。

    Args:
        pred: §16.2 schema 预测表（date/mu/var 必需，其余忽略）。
            必须覆盖 [start_date, end_date] 的全部交易日（缺失会报错，
            不允许回测区间存在无预测的日子）。
        start_date / end_date: 回测区间（包含式，按预测表日期截取）。
        rebalance_every: 调仓周期（交易日数，默认 5）。
        position_cap: 仓位绝对值上限（默认 2.0）。
        execution_lag_days: 信号生效延迟（默认 1：t 日信号最早 t+1 生效）。
        variance_floor: 方差下限（§17.1）。
        date_col: 预测表日期列名。

    Returns:
        SignalResult：signals 每交易日一行；rebalances 仅调仓周期首行。
    """
    if rebalance_every < 1:
        raise ValueError(f"rebalance_every must be >= 1, got {rebalance_every}")
    if execution_lag_days < 0:
        raise ValueError(f"execution_lag_days must be >= 0, got {execution_lag_days}")
    if position_cap <= 0:
        raise ValueError(f"position_cap must be > 0, got {position_cap}")

    for col in ("date", "mu", "var"):
        if col not in pred.columns:
            raise ValueError(f"prediction table missing column {col!r} "
                             "(expected §16.2 schema)")

    dates = pd.to_datetime(pred[date_col]).dt.normalize()
    if dates.duplicated().any():
        raise ValueError("prediction table has duplicated dates")
    df = pred.assign(date=dates).sort_values("date").reset_index(drop=True)

    # 回测区间内的全部交易日必须都有预测（不允许出现无预测的日子）
    start_ts, end_ts = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start_ts < df["date"].min() or end_ts > df["date"].max():
        raise ValueError(
            f"backtest range [{start_date}, {end_date}] not fully covered by "
            f"predictions [{df['date'].min().date()}, {df['date'].max().date()}]")
    mask = (df["date"] >= start_ts) & (df["date"] <= end_ts)
    if not mask.any():
        raise ValueError(f"no predictions in backtest range "
                         f"[{start_date}, {end_date}]")
    win = df.loc[mask].reset_index(drop=True)
    if len(win) < rebalance_every + execution_lag_days:
        raise ValueError(
            f"backtest range has {len(win)} trading days; need at least "
            f"{rebalance_every + execution_lag_days} to form one holding cycle")

    mu = win["mu"].to_numpy(dtype="float64")
    var = win["var"].to_numpy(dtype="float64")

    # ── 每周期计算一次目标仓位（非重叠调仓序列，§17.2 第 4 条）──────
    cycle_positions = np.full(len(win), 0.0)
    cycle_reasons: list[str | None] = []
    rebalance_rows: list[dict[str, Any]] = []
    for i in range(0, len(win) - execution_lag_days, rebalance_every):
        sig_idx = i
        eff_idx = i + execution_lag_days
        p, why = compute_position(mu[sig_idx], var[sig_idx],
                                  position_cap=position_cap,
                                  variance_floor=variance_floor)
        cycle_positions[eff_idx:min(eff_idx + rebalance_every, len(win))] = p
        cycle_reasons.append(why)
        rebalance_rows.append({
            "date": win["date"].iloc[eff_idx],          # 首个生效日
            "signal_date": win["date"].iloc[sig_idx],   # 信号生成日（t）
            "position": float(p),
            "is_rebalance": True,
            "reason": why,
        })

    n_invalid = int(sum(r is not None for r in cycle_reasons))
    n_rebalances = len(rebalance_rows)
    if cycle_reasons:
        log_reasons = pd.Series(cycle_reasons).value_counts()
        logger.info("signals: %d cycles, %d invalid (position=0): %s",
                    n_rebalances, n_invalid,
                    log_reasons.to_dict() if n_invalid else "none")

    signals = pd.DataFrame({
        "date": win["date"],
        "signal_date": win["date"],     # 非调仓日沿用前周期信号，见下
        "position": cycle_positions,
        "is_rebalance": False,
        "reason": pd.Series([None] * len(win), dtype=object),
        "var": win["var"].to_numpy(),   # 预测方差（触底统计口径，§17.6）
    })
    # 每个周期首行打调仓标记并记录 signal_date（非调仓日的 signal_date
    # 保留其所在周期的信号生成日，便于审计）
    for r in rebalance_rows:
        eff = win["date"] == r["date"]
        signals.loc[eff, "signal_date"] = r["signal_date"]
        signals.loc[eff, "is_rebalance"] = True
        signals.loc[eff, "reason"] = r["reason"]
    signals["date"] = pd.to_datetime(signals["date"])
    signals["signal_date"] = pd.to_datetime(signals["signal_date"])

    rebalances = pd.DataFrame(rebalance_rows)
    rebalances["date"] = pd.to_datetime(rebalances["date"])
    rebalances["signal_date"] = pd.to_datetime(rebalances["signal_date"])

    stats = {
        "n_trading_days": len(win),
        "n_rebalances": n_rebalances,
        "n_invalid_cycles": n_invalid,
        "position_floor_ratio": float(np.mean(var <= variance_floor)),
        "position_cap_ratio": float(np.mean(np.abs(cycle_positions) >= position_cap)),
    }
    return SignalResult(signals=signals, rebalances=rebalances, stats=stats)
