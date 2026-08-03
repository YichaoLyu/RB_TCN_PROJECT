"""交易日历对齐与前向填充（规格书 §6.4）。

- 主日历：螺纹钢（RB）全部合约日期并集，严格升序去重。
- 辅助品种（I/J）：对主日历逐品种左连接，只允许前向填充，
  连续填充天数超过 ``max_forward_fill_days`` 时记录异常（warning 或 error，可配置）。
- 填充后的辅助价格用于"对应合约结算价"，主力/远月自身字段不在此处填充。
- 每个合约只在其存续区间内参与填充（首次出现之前不填充，避免伪造未来价格）。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_main_calendar(contract_table: pd.DataFrame, *, product: str = "RB") -> pd.DataFrame:
    """构建主日历：RB 合约日期的升序去重序列，返回单列 ``date`` 的 DataFrame。"""
    dates = (
        pd.Series(pd.to_datetime(contract_table.loc[
            contract_table["product"] == product, "date"]))
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    if len(dates) == 0:
        raise ValueError(f"no rows for calendar product {product!r}")
    return dates.to_frame()


def _ffill_with_runs(
    values: np.ndarray,
    calendar: pd.Series,
    active_mask: np.ndarray,
    *,
    max_forward_fill_days: int,
    on_exceed: str,
    symbol: str,
    col: str,
    fill_days: np.ndarray,
) -> np.ndarray:
    """前向填充一列；同时累计每处空白的连续填充天数到 fill_days。

    ``active_mask``：只有 True 的日期参与填充（合约存续区间内）。
    """
    out = values.astype("float64", copy=True)
    last: float | None = None
    last_valid_idx: int | None = None
    for i in range(len(calendar)):
        if not active_mask[i]:
            continue
        if pd.notna(out[i]):
            last = float(out[i])
            last_valid_idx = i
        elif last is not None:
            run_len = i - last_valid_idx
            out[i] = last
            if col == "settle" and run_len > fill_days[i]:
                fill_days[i] = run_len
            if run_len > max_forward_fill_days:
                msg = (f"{symbol} column {col}: forward fill run of {run_len} days "
                       f"exceeds limit {max_forward_fill_days} on "
                       f"{calendar.iloc[i].date()}")
                if on_exceed == "error":
                    raise ValueError(msg)
                logger.warning(msg)
    return out


def align_auxiliary(
    main_calendar: pd.DataFrame,
    aux_table: pd.DataFrame,
    *,
    max_forward_fill_days: int = 5,
    on_exceed: str = "warn",
) -> pd.DataFrame:
    """将辅助品种合约数据对齐到主日历并前向填充。

    Args:
        main_calendar: 单列 ``date`` 的主日历。
        aux_table: 辅助品种（单一品种）长表，含 date/symbol/settle/volume 等列。
        max_forward_fill_days: 连续前向填充天数上限（§24 默认 5）。
        on_exceed: 超限处理，"warn"（记录 warning 并统计）或 "error"（抛 ValueError）。

    Returns:
        对齐后的宽表：每行一个主日历日期，列 ``{symbol}_settle``、``{symbol}_volume``；
        另带 ``fill_days`` 列记录当日最长连续填充天数（按结算价口径）。
    """
    if "date" not in aux_table.columns or "symbol" not in aux_table.columns:
        raise KeyError("aux_table must contain 'date' and 'symbol' columns")
    if max_forward_fill_days < 0:
        raise ValueError(f"max_forward_fill_days must be >= 0, got {max_forward_fill_days}")

    calendar = main_calendar["date"].reset_index(drop=True)
    symbols = sorted(aux_table["symbol"].dropna().unique())
    if not symbols:
        raise ValueError("aux_table has no symbols")

    result = pd.DataFrame({"date": calendar})
    fill_days = np.zeros(len(calendar), dtype="int64")

    for sym in symbols:
        sub = aux_table.loc[aux_table["symbol"] == sym].sort_values("date")
        # 合约存续区间 = [首个观测日, 最后一个观测日]；跨过交割日不得继续填充
        first, last = sub["date"].min(), sub["date"].max()
        active = ((calendar >= first) & (calendar <= last)).to_numpy()
        merged = pd.DataFrame({"date": calendar}).merge(
            sub[["date", "settle", "volume"]], on="date", how="left")

        for col in ("settle", "volume"):
            values = merged[col].to_numpy()
            out = _ffill_with_runs(
                values, calendar, active,
                max_forward_fill_days=max_forward_fill_days,
                on_exceed=on_exceed, symbol=sym, col=col, fill_days=fill_days,
            )
            result[f"{sym}_{col}"] = out

    result["fill_days"] = pd.Series(fill_days, index=calendar.index)
    return result
