"""对数收益工具（规格书 §7.2 前置）。

复权连续价的一日对数收益 r_t = log(P_t^adj / P_{t-1}^adj)，全项目统一口径。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def log_return_1d(adj_settle: pd.Series) -> pd.Series:
    """复权结算价的一日对数收益。"""
    return np.log(adj_settle / adj_settle.shift(1))
