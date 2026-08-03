"""螺纹钢主力/远月连续合约构建（规格书 §6.5、§6.6、§6.7）。

递推规则（T 日成交量决定 T+1 日合约）：
- 初始化：首个交易日比较 RB1905 / RB1910 成交量，较大者为主力，下一个标准合约为远月，
  复权因子 = 1.0。
- 若 volume(M_T, T) >= volume(F_T, T)：T+1 日主力/远月/因子均不变。
- 否则统计 T 日主力之后（按交割月顺序）成交量非零合约数：
  - > 1：T+1 日主力 = T 日远月，远月 = 新主力的下一标准合约，
    因子 *= settle(M_T, T+1) / settle(M_{T+1}, T+1)；仅当旧/新合约 T+1 日结算价均可用才换月。
  - <= 1：合约保持不变。

对数收益约定（规格书 §7.4，记录于 PROGRESS）：
- 主力/远月 5 日对数收益均按"当日所选合约自身的未复权结算价"两端取价：
  主力 5 日收益 = log(P_t^main / P_{t-5}^main)、远月 = log(P_t^far / P_{t-5}^far)，
  为 t 对 t-5 的 5 个交易日间隔；不足 5 日历史或任一价格缺失为 NaN。
- 换月（合约身份变化）不改变上述口径：始终使用当日所选合约与其自身
  5 个交易日前的结算价计算，不跨合约拼接、不回退复权连续价。
- 主力 1 日对数收益基于复权连续价（换月处连续，无跳变）。
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from ..constants import MATCHED_MONTH
from .contract_codes import (
    Contract,
    matched_cycle_contract,
    month_gap,
    next_standard_contract,
)

logger = logging.getLogger(__name__)

# §6.7 最终基础表字段（输出顺序）
CONTINUOUS_COLUMNS: list[str] = [
    "date",
    "rb_main_symbol",
    "rb_far_symbol",
    "rb_adjustment_factor",
    "rb_main_settle_raw",
    "rb_main_settle_adj",
    "rb_main_high_raw",
    "rb_main_low_raw",
    "rb_main_volume",
    "rb_main_log_return_1d",
    "rb_main_log_return_5d",
    "rb_far_settle_raw",
    "rb_far_volume",
    "rb_far_log_return_5d",
    "month_gap",
    "j_matched_symbol",
    "j_matched_settle_raw",
    "i_matched_symbol",
    "i_matched_settle_raw",
    "prev_main_symbol",
    "roll_reason",
    "roll_flag",
]

ROLL_DAYS_LOOKBACK = 5  # 5 日对数收益窗口（t-5 ... t）

# 换月原因取值（§6.5 审计：保存每日换月标记、旧主力、新主力和换月原因）
ROLL_REASON_INIT = "init"
ROLL_REASON_STAY = "volume_stay"
ROLL_REASON_ROLLED = "rolled"
ROLL_REASON_BLOCKED = "blocked_missing_settle"
ROLL_REASON_FAR_MISSING = "far_missing_settle"


def _sorted_contracts(symbols: Sequence[str]) -> list[Contract]:
    return sorted((Contract.parse(s) for s in symbols))


def build_continuous_contract(
    rb_table: pd.DataFrame,
    main_calendar: pd.DataFrame,
    *,
    init_symbols: Sequence[str] = ("RB1905", "RB1910"),
) -> pd.DataFrame:
    """构建螺纹钢主力连续合约表（§6.7 全量字段）。

    Args:
        rb_table: RB 合约长表（date/symbol/volume/settle/high/low，已通过 §6.3 校验）。
        main_calendar: 单列 ``date`` 的 RB 主日历（:func:`build_main_calendar` 输出）。
        init_symbols: 初始化候选合约（§6.5，默认 RB1905/RB1910）。

    Returns:
        :data:`CONTINUOUS_COLUMNS` 顺序的连续合约表。
    """
    rb = rb_table.sort_values(["date", "symbol"])
    calendar = main_calendar["date"].reset_index(drop=True)
    dates = pd.to_datetime(calendar).to_numpy()

    symbols = sorted(rb["symbol"].unique())
    contracts = _sorted_contracts(symbols)
    cidx = {c.symbol: i for i, c in enumerate(contracts)}

    # ── 逐合约矩阵（date × symbol）──────────────────────────────────
    piv_vol = rb.pivot(index="date", columns="symbol", values="volume").reindex(index=calendar)
    piv_settle = rb.pivot(index="date", columns="symbol", values="settle").reindex(index=calendar)
    piv_high = rb.pivot(index="date", columns="symbol", values="high").reindex(index=calendar)
    piv_low = rb.pivot(index="date", columns="symbol", values="low").reindex(index=calendar)
    # 主力/远月 5 日收益：当日所选合约自身的未复权结算价，t 对 t-5（§7.4）。
    # 逐合约矩阵：piv_ret_5d[i, j] = log(settle[i, j] / settle[i-5, j])。
    piv_ret_5d = np.full_like(piv_settle.to_numpy(dtype="float64"), np.nan)
    if len(calendar) > ROLL_DAYS_LOOKBACK:
        vals = piv_settle.to_numpy(dtype="float64")
        now = vals[ROLL_DAYS_LOOKBACK:, :]
        shifted = vals[:-ROLL_DAYS_LOOKBACK, :]
        valid = (now > 0) & (shifted > 0)
        ret = np.full_like(now, np.nan)
        ret[valid] = np.log(now[valid] / shifted[valid])
        piv_ret_5d[ROLL_DAYS_LOOKBACK:, :] = ret

    def vol_at(i: int, c: Contract) -> float:
        col = cidx.get(c.symbol, -1)
        if col < 0:
            return 0.0  # 合约无任何数据（如窗口末日的远月）→ 视为零成交量
        v = piv_vol.iat[i, col]
        return 0.0 if pd.isna(v) else float(v)

    def settle_at(i: int, c: Contract) -> float | None:
        col = cidx.get(c.symbol, -1)
        if col < 0:
            return None
        v = piv_settle.iat[i, col]
        return None if pd.isna(v) or v <= 0 else float(v)

    n = len(calendar)
    main_arr: list[Contract] = [None] * n  # type: ignore[list-item]
    far_arr: list[Contract] = [None] * n   # type: ignore[list-item]
    factor_arr = np.ones(n, dtype="float64")
    prev_main_arr: list[Contract] = [None] * n  # type: ignore[list-item]
    roll_flag = np.zeros(n, dtype=bool)
    roll_reason = np.full(n, ROLL_REASON_INIT, dtype=object)

    # ── 初始化（§6.5）：首个交易日比较初始合约成交量 ───────────────────
    init = sorted(init_symbols, key=lambda s: Contract.parse(s).delivery_date)
    i_c0, i_c1 = (cidx.get(s) for s in init)
    if i_c0 is None or i_c1 is None:
        raise ValueError(
            f"init contracts {init_symbols} not in data; available RB symbols: {symbols}")
    v0, v1 = vol_at(0, contracts[i_c0]), vol_at(0, contracts[i_c1])
    if v0 <= 0 and v1 <= 0:
        raise ValueError(
            f"no volume for init contracts {init_symbols} on first day "
            f"{dates[0]}; available RB symbols: {symbols}")
    if v0 >= v1:
        main_arr[0] = contracts[i_c0]   # 平手取交割更早者（RB1905）
    else:
        main_arr[0] = contracts[i_c1]
    far_arr[0] = next_standard_contract(main_arr[0].prefix,
                                        main_arr[0].year, main_arr[0].month)

    # ── 每日递推：T 日成交量决定 T+1 日合约 ──────────────────────────
    blocked_rolls = 0
    for i in range(n - 1):
        main, far = main_arr[i], far_arr[i]
        factor = factor_arr[i]
        new_main, new_far = main, far
        rolled = False
        blocked = False

        if vol_at(i, main) < vol_at(i, far):
            # 统计主力之后（交割更晚）成交量非零合约数
            main_idx = cidx[main.symbol]
            later_nz = 0
            for c in contracts[main_idx + 1:]:
                if vol_at(i, c) > 0:
                    later_nz += 1
            if later_nz > 1:
                candidate_main = far
                candidate_far = next_standard_contract(
                    candidate_main.prefix, candidate_main.year, candidate_main.month)
                old_s = settle_at(i + 1, main)
                new_s = settle_at(i + 1, candidate_main)
                if old_s is not None and new_s is not None:
                    new_main, new_far = candidate_main, candidate_far
                    factor = factor * old_s / new_s
                    rolled = True
                else:
                    blocked_rolls += 1
                    blocked = True
                    logger.warning(
                        "roll blocked on %s: old=%s settle=%s new=%s settle=%s",
                        dates[i + 1], main.symbol, old_s, candidate_main.symbol, new_s)

        main_arr[i + 1] = new_main
        far_arr[i + 1] = new_far
        prev_main_arr[i + 1] = main
        factor_arr[i + 1] = factor
        roll_flag[i + 1] = rolled
        # 换月原因审计（§6.5）：逐日记录旧主力、新主力和原因
        if rolled:
            roll_reason[i + 1] = ROLL_REASON_ROLLED
        elif blocked:
            roll_reason[i + 1] = ROLL_REASON_BLOCKED
        elif vol_at(i, far) == 0:
            roll_reason[i + 1] = ROLL_REASON_FAR_MISSING
        else:
            roll_reason[i + 1] = ROLL_REASON_STAY

    # ── 组装输出列（§6.7）───────────────────────────────────────────
    settle_mat = piv_settle.to_numpy(dtype="float64")
    high_mat = piv_high.to_numpy(dtype="float64")
    low_mat = piv_low.to_numpy(dtype="float64")
    vol_mat = piv_vol.to_numpy(dtype="float64")
    main_col = np.array([cidx[c.symbol] for c in main_arr])
    # 远月合约可能超出数据窗口（窗口末日的下一标准合约尚无数据）→ 列索引置 NaN
    far_col = np.array([
        cidx[c.symbol] if c.symbol in cidx else -1 for c in far_arr
    ])
    rows = np.arange(n)

    def _far_value(mat: np.ndarray) -> np.ndarray:
        out = np.full(n, np.nan)
        ok = far_col >= 0
        out[ok] = mat[rows[ok], far_col[ok]]
        return out

    main_settle_raw = settle_mat[rows, main_col]
    factor = factor_arr
    main_settle_adj = main_settle_raw * factor
    if np.isnan(main_settle_raw).any():
        bad = dates[np.isnan(main_settle_raw)]
        raise ValueError(f"main contract settle missing on dates: {bad[:10]}")
    if not np.isfinite(factor).all() or (factor <= 0).any():
        raise ValueError("adjustment factor must be positive and finite")

    adj_series = pd.Series(main_settle_adj, index=calendar.index)
    main_ret_1d = np.log(adj_series / adj_series.shift(1)).to_numpy()
    # 主力 5 日收益：当日所选主力合约自身的未复权结算价，t 对 t-5（§7.4）
    main_ret_5d = piv_ret_5d[rows, main_col]

    far_ret_5d = _far_value(piv_ret_5d)

    gaps = np.array([
        month_gap(m.delivery_date, f.delivery_date)
        for m, f in zip(main_arr, far_arr)
    ], dtype="int64")
    if (gaps <= 0).any():
        raise ValueError("month_gap must be positive")
    out = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "rb_main_symbol": [c.symbol for c in main_arr],
        "rb_far_symbol": [c.symbol for c in far_arr],
        "rb_adjustment_factor": factor,
        "rb_main_settle_raw": main_settle_raw,
        "rb_main_settle_adj": main_settle_adj,
        "rb_main_high_raw": high_mat[rows, main_col],
        "rb_main_low_raw": low_mat[rows, main_col],
        "rb_main_volume": vol_mat[rows, main_col],
        "rb_main_log_return_1d": main_ret_1d,
        "rb_main_log_return_5d": main_ret_5d,
        "rb_far_settle_raw": _far_value(settle_mat),
        "rb_far_volume": _far_value(vol_mat),
        "rb_far_log_return_5d": _far_value(piv_ret_5d),
        "month_gap": gaps,
        # §6.5 审计：旧主力、换月原因、换月标记（逐日可还原换月决策）
        "prev_main_symbol": [c.symbol if c is not None else "" for c in prev_main_arr],
        "roll_reason": roll_reason,
        "roll_flag": roll_flag,
    })
    logger.info("continuous contract built: %d days, %d rolls, %d blocked rolls",
                n, int(roll_flag.sum()), blocked_rolls)
    return out


def attach_auxiliary_matches(
    continuous: pd.DataFrame,
    aux_wide: pd.DataFrame,
    product: str,
    *,
    month_map: dict[int, int] | None = None,
) -> pd.DataFrame:
    """为连续合约表挂接铁矿石/焦炭对应合约结算价（§6.6）。

    螺纹钢主力月 {1,5,10} -> 铁矿/焦炭月 {1,5,9}（MATCHED_MONTH）；
    年份与主力一致并按实际到期顺序做同一周期校验
    （:func:`matched_cycle_contract`，跨年不纯替换月份）。
    返回完整的 :data:`CONTINUOUS_COLUMNS` 列序表。
    """
    month_map = month_map or MATCHED_MONTH
    product = product.upper()
    if product not in ("I", "J"):
        raise ValueError(f"auxiliary product must be I or J, got {product!r}")

    main_contracts = [Contract.parse(s) for s in continuous["rb_main_symbol"]]
    matched_syms = [
        matched_cycle_contract(product, c, month_map).symbol
        for c in main_contracts
    ]
    missing = sorted({s for s in matched_syms if f"{s}_settle" not in aux_wide.columns})
    if missing:
        raise ValueError(
            f"matched {product} contracts missing from aligned data: {missing}")

    cols = [f"{s}_settle" for s in matched_syms]
    aligned = aux_wide.set_index("date").reindex(pd.to_datetime(continuous["date"]))
    matched_settle = aligned[cols].to_numpy(dtype="float64").diagonal()

    out = continuous.copy()
    out[f"{product.lower()}_matched_symbol"] = matched_syms
    out[f"{product.lower()}_matched_settle_raw"] = matched_settle
    return out
