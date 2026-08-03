"""原始数据统一 schema 与校验（规格书 §6.3、§20.2）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 原始统一字段（§6.3）：核心计算必须使用 settle，缺失即报错
RAW_COLUMNS: list[str] = [
    "date",
    "symbol",
    "product",
    "contract_year",
    "contract_month",
    "open",
    "high",
    "low",
    "close",
    "settle",
    "volume",
    "open_interest",  # 接口可得时保留，akshare 字段名为 hold
    "source",
]

# akshare futures_zh_daily_sina 返回列 -> 统一字段
SINA_COLUMN_MAP: dict[str, str] = {
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "hold": "open_interest",
    "settle": "settle",
}


def validate_raw_table(
    df: pd.DataFrame,
    *,
    symbol: str,
    product: str,
    source: str,
) -> None:
    """校验一个合约的原始日线表，不合法即抛错（§20.2 结算价缺失/非正等）。"""
    if df.empty:
        raise ValueError(f"empty raw table for {symbol}")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"raw table for {symbol} missing columns: {missing}")

    df = df.sort_values("date")
    if df["date"].duplicated().any():
        raise ValueError(f"duplicated dates for {symbol}")

    if df["settle"].isna().any() or (df["settle"] <= 0).any():
        raise ValueError(f"settle missing/non-positive for {symbol}")
    if df["open"].isna().any() or (df["open"] <= 0).any():
        raise ValueError(f"open missing/non-positive for {symbol}")
    if df["high"].isna().any() or df["low"].isna().any():
        raise ValueError(f"high/low missing for {symbol}")
    if (df["high"] < df["low"]).any():
        raise ValueError(f"high < low for {symbol}")
    if df["volume"].isna().any() or (df["volume"] < 0).any():
        raise ValueError(f"volume missing/negative for {symbol}")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise ValueError(f"date column must be datetime for {symbol}")


def normalize_contract_table(
    raw: pd.DataFrame,
    *,
    symbol: str,
    product: str,
    source: str,
    contract_year: int,
    contract_month: int,
) -> pd.DataFrame:
    """将接口返回表规范化到 RAW_COLUMNS 顺序与类型。

    已知数据缺陷处理（新浪源实测）：
    - 少数日期 settle=0 且 open/high/low/close 正常（如 2019-04-30、2019-12-10/23、
      2024-09-25），为新浪数据缺失标记。结算价为慢变量，按前一日结算价前向填充，
      并在 ``attrs["settle_ffill_corrected"]`` 记录修正次数。
    - 挂牌初期连续 settle=0 且无前值可填（如 I2105 2020-07 初），
      视为合约该阶段无结算价，直接丢弃这些行（``attrs["settle_rows_dropped"]``）。
    - 内容校验交给 :func:`validate_raw_table`（校正后执行）。
    """
    frame = raw.rename(columns=SINA_COLUMN_MAP)
    missing = [c for c in ["date", "open", "high", "low", "close", "volume",
                            "settle"] if c not in frame.columns]
    if missing:
        raise KeyError(f"interface response for {symbol} missing columns: {missing}")
    settle = frame["settle"].astype("float64")
    n_bad = int((settle <= 0).sum())
    n_ffill, n_dropped = 0, 0
    if n_bad > 0:
        corrected = settle.where(settle > 0)
        corrected = corrected.ffill()
        still_bad = corrected.isna() | (corrected <= 0)
        if still_bad.any():
            # 开头不可修复 → 丢弃（挂牌初期无结算价）
            n_dropped = int(still_bad.sum())
            keep = ~still_bad.to_numpy()
            corrected = corrected.to_numpy()[keep]
            frame = frame.loc[keep].reset_index(drop=True)
        n_ffill = n_bad - n_dropped
        settle = corrected.to_numpy() if not isinstance(corrected, np.ndarray) else corrected
    out = pd.DataFrame({
        "date": pd.to_datetime(frame["date"]),
        "symbol": symbol,
        "product": product,
        "contract_year": contract_year,
        "contract_month": contract_month,
        "open": frame["open"].astype("float64"),
        "high": frame["high"].astype("float64"),
        "low": frame["low"].astype("float64"),
        "close": frame["close"].astype("float64"),
        "settle": settle,
        "volume": frame["volume"].astype("int64"),
        "open_interest": (
            frame["open_interest"].astype("int64")
            if "open_interest" in frame and not frame["open_interest"].isna().all()
            else pd.Series([0] * len(frame), dtype="int64")
        ),
        "source": source,
    })
    if n_ffill:
        out.attrs["settle_ffill_corrected"] = n_ffill
    if n_dropped:
        out.attrs["settle_rows_dropped"] = n_dropped
    validate_raw_table(out, symbol=symbol, product=product, source=source)
    return out


def cache_path_for(symbol: str, product: str, raw_dir: Path) -> Path:
    """单合约缓存文件路径：data/raw/{product}/{symbol}.parquet（§5 目录规则）。"""
    return raw_dir / product.lower() / f"{symbol}.parquet"
