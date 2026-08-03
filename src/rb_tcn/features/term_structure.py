"""期限结构因子（规格书 §7.3）。

term_structure(t) = log(P_t^far / P_t^main) / month_gap_t
- 使用不复权结算价（远月、主力均为当日实际结算价）。
- month_gap 为按自然月份计算的正整数（跨年正确，由连续合约表给出）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def term_structure(
    main_settle_raw: pd.Series,
    far_settle_raw: pd.Series,
    month_gap: pd.Series,
    *,
    name: str = "term_structure",
) -> pd.Series:
    """期限结构因子。

    Args:
        main_settle_raw: 主力合约未复权结算价。
        far_settle_raw: 远月合约未复权结算价。
        month_gap: 主力与远月自然月份差（正整数）。

    Returns:
        期限结构序列；价格任一缺失或 month_gap 非正时为 NaN。
    """
    month_gap = pd.Series(month_gap, index=main_settle_raw.index, dtype="float64")
    if (month_gap <= 0).any():
        raise ValueError("month_gap must be positive")
    ratio = far_settle_raw / main_settle_raw
    out = np.log(ratio) / month_gap
    out.name = name
    return out
