"""数据质量报告（规格书 §21.3）。

对原始长表与连续合约表生成质量指标：日期唯一递增、缺失率、换月次数与日期、
复权前后跳变分布、因子（基础表内）极值与非有限值等。输出 dict + 可选 JSON。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .continuous_contract import CONTINUOUS_COLUMNS

logger = logging.getLogger(__name__)


def _summarize_numeric(series: pd.Series, name: str) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {f"{name}_count": int(series.notna().sum()), f"{name}_nan_count": int(series.isna().sum())}
    out: dict[str, Any] = {
        f"{name}_count": int(series.notna().sum()),
        f"{name}_nan_count": int(series.isna().sum()),
        f"{name}_min": float(s.min()),
        f"{name}_max": float(s.max()),
        f"{name}_mean": float(s.mean()),
    }
    non_finite = int((~np.isfinite(s)).sum())
    if non_finite:
        out[f"{name}_non_finite"] = non_finite
    return out


def report_raw_table(table: pd.DataFrame) -> dict[str, Any]:
    """原始合约长表质量报告。"""
    report: dict[str, Any] = {
        "n_rows": int(len(table)),
        "n_symbols": int(table["symbol"].nunique()),
        "products": {p: int(n) for p, n in table["product"].value_counts().items()},
        "date_min": str(table["date"].min().date()) if len(table) else None,
        "date_max": str(table["date"].max().date()) if len(table) else None,
    }
    dates = pd.to_datetime(table["date"])
    report["date_sorted_within_symbol"] = bool(
        table.groupby("symbol")["date"].apply(lambda s: s.is_monotonic_increasing).all())
    report["duplicate_symbol_date"] = int(table.duplicated(["symbol", "date"]).sum())
    report["missing_rate"] = {
        col: float(round(table[col].isna().mean(), 6)) for col in table.columns
    }
    report["missing_rate_max"] = float(round(table.isna().mean().max(), 6))

    for col in ("settle", "open", "high", "low", "close", "volume", "open_interest"):
        if col in table.columns:
            report.update(_summarize_numeric(table[col], col))

    report["settle_non_positive"] = int((table["settle"] <= 0).sum())
    report["high_below_low"] = int((table["high"] < table["low"]).sum())
    report["volume_negative"] = int((table["volume"] < 0).sum())

    # 每个合约存续天数分布
    life = table.groupby("symbol")["date"].count()
    report["contract_life_days"] = {
        "min": int(life.min()), "max": int(life.max()), "median": int(life.median()),
    }
    return report


def report_continuous(cont: pd.DataFrame) -> dict[str, Any]:
    """连续合约表质量报告。"""
    report: dict[str, Any] = {
        "n_days": int(len(cont)),
        "date_min": str(cont["date"].min().date()),
        "date_max": str(cont["date"].max().date()),
        "n_rolls": int(cont["roll_flag"].sum()),
        "roll_dates": [str(d.date()) for d in cont.loc[cont["roll_flag"], "date"]],
        "roll_reason_counts": {
            str(k): int(v) for k, v in cont["roll_reason"].value_counts().items()
        },
        "n_distinct_main": int(cont["rb_main_symbol"].nunique()),
        "n_distinct_far": int(cont["rb_far_symbol"].nunique()),
    }
    adj = cont["rb_main_settle_adj"]
    raw = cont["rb_main_settle_raw"]
    log_jump = np.log(adj / adj.shift(1)).dropna()
    raw_jump = np.log(raw / raw.shift(1)).dropna()
    report["adj_1d_log_return"] = {
        "min": float(log_jump.min()), "max": float(log_jump.max()),
        "std": float(log_jump.std()), "p99_abs": float(log_jump.abs().quantile(0.99)),
    }
    report["raw_1d_log_return"] = {
        "min": float(raw_jump.min()), "max": float(raw_jump.max()),
        "std": float(raw_jump.std()), "p99_abs": float(raw_jump.abs().quantile(0.99)),
    }
    # 换月前后复权价跳变（应接近 0）
    roll_mask = cont["roll_flag"].to_numpy()
    if roll_mask.any():
        jumps = log_jump.to_numpy()[roll_mask[1:]]
        report["roll_day_adj_jump"] = {
            "max_abs": float(np.abs(jumps).max()) if len(jumps) else None,
            "mean_abs": float(np.abs(jumps).mean()) if len(jumps) else None,
        }
    report["factor"] = _summarize_numeric(cont["rb_adjustment_factor"], "factor")
    report["factor_non_positive"] = int((cont["rb_adjustment_factor"] <= 0).sum())

    for col in CONTINUOUS_COLUMNS:
        if col in cont.columns and col not in ("date", "roll_flag"):
            s = cont[col]
            if pd.api.types.is_numeric_dtype(s):
                report.update(_summarize_numeric(s, col))

    report["month_gap_non_positive"] = int((cont["month_gap"] <= 0).sum())
    if "i_matched_settle_raw" in cont.columns:
        report["i_matched_missing"] = int(cont["i_matched_settle_raw"].isna().sum())
    if "j_matched_settle_raw" in cont.columns:
        report["j_matched_missing"] = int(cont["j_matched_settle_raw"].isna().sum())
    return report


def write_quality_report(path: Path | str, **sections: dict[str, Any]) -> Path:
    """将各节质量报告写为 JSON（utf-8），返回路径。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sections, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    logger.info("quality report written: %s", out)
    return out
