"""回测结果汇总与比较（规格书 §17.6）。

- 每模型保存日度明细（仓位、调仓日预测、收益、成本、权益、回撤）。
- 汇总生成 backtest_comparison.csv（按模型名称展示，不默认选择"最佳模型"）。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from ..constants import ARTIFACTS_BACKTESTS

logger = logging.getLogger(__name__)

METRIC_COLUMNS = ["annualized_return", "max_drawdown", "sharpe_ratio"]
COMPARISON_COLUMNS = ["model", "annualized_return", "max_drawdown",
                      "sharpe_ratio", "n_trading_days", "n_rebalances",
                      "n_invalid_cycles", "position_cap_ratio",
                      "position_floor_ratio", "variance_floor_ratio",
                      "total_cost_bps"]


def save_backtest_result(result, *, out_dir: Path | str,
                         filename: str | None = None) -> dict[str, Path]:
    """保存单个回测结果。

    - {filename}.csv：日度明细表。
    - {filename}_metrics.json：绩效指标 + 配置 + 诊断统计。

    Returns:
        {daily, metrics} 路径 dict。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = filename or (result.config.get("model_name") or "backtest")
    daily_path = out / f"{name}.csv"
    result.daily.to_csv(daily_path, index=False)

    import json
    metrics_path = out / f"{name}_metrics.json"
    payload = {
        "metrics": result.metrics,
        "stats": result.stats,
        "config": result.config,
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                       default=str), encoding="utf-8")
    logger.info("backtest saved: %s (%d rows), metrics %s",
                daily_path, len(result.daily), metrics_path)
    return {"daily": daily_path, "metrics": metrics_path}


def make_comparison(results: dict[str, object]) -> pd.DataFrame:
    """汇总多模型回测指标为比较表（§17.6，不默认选优）。

    Args:
        results: {模型名: BacktestResult}。

    Returns:
        比较 DataFrame，列见 COMPARISON_COLUMNS；指标缺失填 NaN。
    """
    rows = []
    for name, res in results.items():
        m = res.metrics
        s = res.stats
        row = {
            "model": name,
            **{c: m.get(c, float("nan")) for c in METRIC_COLUMNS},
            "n_trading_days": s.get("n_trading_days"),
            "n_rebalances": s.get("n_rebalances"),
            "n_invalid_cycles": s.get("n_invalid_cycles"),
            "position_cap_ratio": s.get("position_cap_ratio"),
            "position_floor_ratio": s.get("position_floor_ratio"),
            "variance_floor_ratio": s.get("variance_floor_ratio",
                                          s.get("position_floor_ratio")),
            "total_cost_bps": s.get("total_cost_bps", 0.0),
        }
        rows.append(row)
    out = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
    out["model"] = pd.Categorical(out["model"], ordered=False)
    return out


def save_comparison(df: pd.DataFrame, *,
                    path: Path | str | None = None) -> Path:
    """保存比较表（默认 artifacts/backtests/backtest_comparison.csv）。"""
    out = Path(path) if path else ARTIFACTS_BACKTESTS / "backtest_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("backtest comparison saved: %s", out)
    return out


def print_comparison(df: pd.DataFrame) -> None:
    """终端打印比较表（UTF-8 安全，与 reporter 风格一致）。"""
    if df.empty:
        print("(no backtest results)")
        return
    cols = ["model", "annualized_return", "max_drawdown", "sharpe_ratio",
            "n_rebalances"]
    header = "|" + "".join(f" {c} |" for c in cols)
    sep = "|" + "|".join("-" * (len(c) + 2) for c in cols) + "|"
    print(header)
    print(sep)
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(f"{v:.6f}")
            else:
                cells.append("-" if pd.isna(v) else str(v))
        print("|" + "|".join(f" {c} |" for c in cells))
