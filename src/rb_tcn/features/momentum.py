"""动量因子（规格书 §7.1）。

momentum_n(t) = log(P_t^adj / P_{t-n}^adj)，P^adj 为复权结算价。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(
    adj_settle: pd.Series,
    window: int,
    *,
    name: str | None = None,
) -> pd.Series:
    """计算 n 日对数动量（复权结算价）。

    Args:
        adj_settle: 按日期升序的复权结算价序列。
        window: 回看天数 n（>=1）。
        name: 输出列名；默认 ``momentum_{n}``。

    Returns:
        与输入等长等索引的 Series；窗口不足处为 NaN。
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    shifted = adj_settle.shift(window)
    out = np.log(adj_settle / shifted)
    out.name = name or f"momentum_{window}"
    return out
