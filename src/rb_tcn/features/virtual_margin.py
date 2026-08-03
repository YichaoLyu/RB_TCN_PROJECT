"""虚拟钢厂利润因子（规格书 §7.5、§7.6）。

virtual_steel_margin(t) = rb_main_settle_raw(t)
                          - 1.6 * iron_ore_matched_settle_raw(t)
                          - 0.5 * coke_matched_settle_raw(t)

virtual_steel_margin_adj(t) = virtual_steel_margin(t)
                              / rolling_std_120(virtual_steel_margin, ending_at=t)
- 滚动窗口只包含 t 及以前数据，默认要求至少 120 个有效观测，不足为 NaN。
- 分母低于 std_floor 时输出 NaN 并记录异常，不得直接除零。
- 定义不是减均值后的标准 Z-score，字段名保持 virtual_steel_margin_adj。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def virtual_steel_margin(
    rb_main_settle_raw: pd.Series,
    iron_ore_settle_raw: pd.Series,
    coke_settle_raw: pd.Series,
    *,
    iron_coef: float = 1.6,
    coke_coef: float = 0.5,
    name: str = "virtual_steel_margin",
) -> pd.Series:
    """虚拟钢厂利润（使用主力合约未复权结算价与对应合约结算价）。"""
    out = (
        pd.Series(rb_main_settle_raw, index=rb_main_settle_raw.index, dtype="float64")
        - iron_coef * pd.Series(iron_ore_settle_raw, index=rb_main_settle_raw.index)
        - coke_coef * pd.Series(coke_settle_raw, index=rb_main_settle_raw.index)
    )
    out.name = name
    return out


def virtual_steel_margin_adj(
    margin: pd.Series,
    *,
    window: int = 120,
    min_obs: int = 120,
    std_floor: float = 1.0e-12,
    name: str = "virtual_steel_margin_adj",
) -> pd.Series:
    """调整后虚拟钢厂利润 = 利润 / 近 window 日利润滚动标准差。

    Args:
        margin: 虚拟钢厂利润序列（可含 NaN）。
        window: 滚动标准差窗口（默认 120）。
        min_obs: 窗口内最小有效观测数，不足为 NaN（默认 120）。
        std_floor: 标准差下限；分母低于该值输出 NaN 并记录异常（默认 1e-12）。

    Returns:
        调整后利润序列；无足够滚动历史、分母过低或分子缺失时为 NaN。
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if min_obs < 1 or min_obs > window:
        raise ValueError(f"min_obs must be in [1, window], got {min_obs}")
    if std_floor <= 0:
        raise ValueError(f"std_floor must be positive, got {std_floor}")

    roll_std = margin.rolling(window=window, min_periods=min_obs).std(ddof=1)

    # 逐日判断分母，低波动处拒绝除零，输出 NaN 并记录异常（限频避免刷屏）
    out = margin / roll_std
    bad_mask = roll_std.notna() & (roll_std < std_floor)
    n_bad = int(bad_mask.sum())
    if n_bad > 0:
        out = out.mask(bad_mask)
        first_date = margin.index[bad_mask.to_numpy()][0] if isinstance(margin.index, pd.DatetimeIndex) else None
        logger.warning(
            "virtual_steel_margin_adj: %d date(s) with rolling std < %.3e "
            "(floor) set to NaN (first: %s)",
            n_bad, std_floor, first_date.date() if first_date is not None else "?",
        )
    out.name = name
    return out
