"""波动率因子（规格书 §7.2）。

volatility_n(t) = std(r_{t-n+1}, ..., r_t)，r 为复权价一日对数收益。
- 工程默认样本标准差 ddof=1（§24 默认 8；configs/features.yaml 可覆盖）。
- 滚动窗口只使用 t 及以前数据；窗口内任一收益缺失则结果为 NaN（不伪造）。
"""

from __future__ import annotations

import pandas as pd

from .returns import log_return_1d


def volatility(
    adj_settle: pd.Series,
    window: int,
    *,
    ddof: int = 1,
    name: str | None = None,
) -> pd.Series:
    """近 n 日对数收益率的滚动标准差（仅用 t 及以前数据）。

    Args:
        adj_settle: 按日期升序的复权结算价序列。
        window: 回看天数 n（>=1）。
        ddof: 样本标准差自由度（全项目一致，默认 1）。
        name: 输出列名；默认 ``volatility_{n}``。

    Returns:
        与输入等长等索引的 Series；窗口不足或窗口内收益有缺失时为 NaN。
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if ddof < 0:
        raise ValueError(f"ddof must be >= 0, got {ddof}")
    r = log_return_1d(adj_settle)
    out = r.rolling(window=window, min_periods=window).std(ddof=ddof)
    out.name = name or f"volatility_{window}"
    return out
