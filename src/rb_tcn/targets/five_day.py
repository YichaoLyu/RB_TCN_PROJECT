"""五日预测标签（规格书 §8）。

- y_return_5d(t)     = log(P_{t+5}^adj / P_t^adj)，复权结算价两端取价。
- realized_var_5d(t) = Σ r_{t+i}², i=1..5，r 为复权价一日对数收益；
  窗口内任一收益缺失则整段为 NaN（不伪造）。
- y_log_var_5d(t)    = log(max(realized_var_5d(t), variance_floor))。

标签尾部：最后 return_horizon 个交易日无法形成标签，必须删除。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TARGET_COLUMNS = ["y_return_5d", "realized_var_5d", "y_log_var_5d"]


def build_targets(
    adj_settle: pd.Series,
    *,
    return_horizon: int = 5,
    variance_floor: float = 1.0e-8,
) -> pd.DataFrame:
    """从复权结算价构建五日收益与实现方差标签。

    Args:
        adj_settle: 按日期升序的复权结算价序列（等距交易日）。
        return_horizon: 预测周期 H（默认 5）。
        variance_floor: 对数方差下限保护（默认 1e-8，见 configs/targets.yaml）。

    Returns:
        与输入等长等索引的 DataFrame，列为 :data:`TARGET_COLUMNS`。
        最后 return_horizon 行为 NaN（调用方负责删除，见 :func:`drop_target_tail`）。
    """
    if return_horizon < 1:
        raise ValueError(f"return_horizon must be >= 1, got {return_horizon}")
    if variance_floor <= 0:
        raise ValueError(f"variance_floor must be positive, got {variance_floor}")

    adj = pd.Series(adj_settle, index=adj_settle.index, dtype="float64")
    H = return_horizon

    # 未来 H 日对数收益：log(P_{t+H} / P_t)，两端均取复权结算价
    y_return = np.log(adj.shift(-H) / adj).to_numpy()

    # 一日对数收益序列；未来 H 日平方和（任一日缺失 -> 整段 NaN）
    r1 = np.log(adj / adj.shift(1)).to_numpy()
    squared = r1 * r1
    realized = _realized_variance(squared, H)

    # 对数方差：下限保护（y_log_var 的 NaN 仅由 realized 缺失而来）
    y_log_var = np.log(np.maximum(realized, variance_floor))

    return pd.DataFrame({
        "y_return_5d": y_return,
        "realized_var_5d": realized,
        "y_log_var_5d": y_log_var,
    }, index=adj_settle.index)


def _realized_variance(squared: np.ndarray, H: int) -> np.ndarray:
    """Σ r_{t+i}², i=1..H；窗口内任一日缺失 -> NaN。

    尾部 t > n-H-1 无法形成完整窗口，恒为 NaN。
    """
    n = len(squared)
    realized = np.full(n, np.nan)
    for t in range(n - H):
        seg = squared[t + 1: t + 1 + H]
        if np.isnan(seg).any():
            continue
        realized[t] = seg.sum()
    return realized


def drop_target_tail(
    df: pd.DataFrame,
    *,
    return_horizon: int = 5,
    log: bool = True,
) -> pd.DataFrame:
    """删除末尾无法形成标签的 return_horizon 行（§8.3）。

    Args:
        df: 含标签列与 date 列的建模表。
        return_horizon: 预测周期 H。

    Returns:
        删除尾部后的 DataFrame（原始索引保留，供切分对照）。
    """
    n = len(df)
    out = df.iloc[: n - return_horizon]
    if log:
        logger.info("drop_target_tail: dropped last %d of %d rows (labels unavailable)",
                    return_horizon, n)
    return out
