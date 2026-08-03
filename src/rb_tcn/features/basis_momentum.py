"""基差动量因子（规格书 §7.4）。

basis_momentum(t) = [far_log_return_5d(t) - main_log_return_5d(t)] / month_gap_t
- 主力与远月的 5 日收益均按"当日所选合约自身的未复权结算价"两端取价
  （连续合约表中已按此口径计算，t 对 t-5，不跨合约拼接）。
- 换月导致合约身份变化时同样使用当日所选合约与其自身 5 个交易日前价格。
"""

from __future__ import annotations

import pandas as pd


def basis_momentum(
    main_log_return_5d: pd.Series,
    far_log_return_5d: pd.Series,
    month_gap: pd.Series,
    *,
    name: str = "basis_momentum",
) -> pd.Series:
    """基差动量因子。

    Args:
        main_log_return_5d: 主力合约近 5 日对数收益率。
        far_log_return_5d: 远月合约近 5 日对数收益率。
        month_gap: 主力与远月自然月份差（正整数）。

    Returns:
        基差动量序列；任一输入缺失或 month_gap 非正时为 NaN。
    """
    month_gap = pd.Series(month_gap, index=main_log_return_5d.index, dtype="float64")
    if (month_gap <= 0).any():
        raise ValueError("month_gap must be positive")
    out = (far_log_return_5d - main_log_return_5d) / month_gap
    out.name = name
    return out
