"""日内振幅因子（规格书 §7.7）。

intraday_range(t) = log(high_t / low_t)，使用当日主力合约原始最高价与最低价。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def intraday_range(
    high_raw: pd.Series,
    low_raw: pd.Series,
    *,
    name: str = "intraday_range",
) -> pd.Series:
    """日内振幅 = log(最高价 / 最低价)。

    Args:
        high_raw: 主力合约当日最高价（未复权）。
        low_raw: 主力合约当日最低价（未复权）。

    Returns:
        振幅序列；high/low 任一缺失或非正时为 NaN。
    """
    high = pd.Series(high_raw, index=high_raw.index, dtype="float64")
    low = pd.Series(low_raw, index=low_raw.index, dtype="float64")
    valid = (high > 0) & (low > 0) & (high >= low)
    out = np.where(valid, np.log(high / low), np.nan)
    result = pd.Series(out, index=high.index, name=name)
    return result
