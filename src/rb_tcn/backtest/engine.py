"""回测执行引擎（规格书 §17.3-§17.4）。

输入：调仓信号 + 螺纹钢主力连续复权结算价（rb_main_settle_adj，来自
data/interim/rb_continuous.parquet，即 Phase 2 连续合约表）。

日度收益计算（§17.3）：

    asset_log_return_d = log(P_d^adj / P_{d-1}^adj)
    strategy_log_return_d = position_{d-1} * asset_log_return_d - costs_d
    equity = exp(cumsum(strategy_log_return_d))

- 仓位使用前一日已确定值（position_{d-1}），严格避免未来函数：
  调仓日首日仓位来自 t 日信号、最早 t+1 生效；非调仓日沿用上一日仓位。
- 交易成本与滑点默认 0（配置保留）：每次调仓（仓位变化）按双边成本扣除。
- 无效预测周期仓位为 0（signals 层已处理）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..constants import VARIANCE_FLOOR

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """单模型回测结果。

    Attributes:
        daily: 日度明细表（§17.6 全字段）。
        equity_curve: equity / drawdown / running_max 表（= daily 视图列）。
        metrics: 绩效指标（年化收益率、最大回撤、夏普）。
        stats: 诊断统计（触底比例、触顶比例、调仓次数、成本合计）。
        config: 回测配置快照（超参 + 模型名 + 区间）。
    """

    daily: pd.DataFrame
    metrics: dict[str, float]
    stats: dict[str, Any]
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def equity_curve(self) -> pd.DataFrame:
        return self.daily[["date", "equity", "running_max", "drawdown"]]


def run_backtest(
    pred: pd.DataFrame,
    price: pd.DataFrame,
    *,
    model_name: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    rebalance_every: int = 5,
    position_cap: float = 2.0,
    execution_lag_days: int = 1,
    variance_floor: float = VARIANCE_FLOOR,
    annualization_days: int = 252,
    risk_free_rate: float = 0.0,
    transaction_cost_bps: float = 0.0,
    slippage_bps: float = 0.0,
    date_col: str = "date",
    price_col: str = "rb_main_settle_adj",
) -> BacktestResult:
    """在 [start_date, end_date] 上执行五日调仓回测（§17）。

    Args:
        pred: §16.2 schema 预测表（含 date/mu/var）。
        price: 连续合约表（含日期与复权结算价列）。
        model_name: 结果标注（组合时便于区分）。
        start_date / end_date: 回测区间（默认取 pred 全区间；按实际交易日截取）。
        rebalance_every / position_cap / execution_lag_days / variance_floor:
            信号层参数（§17.2）。
        annualization_days / risk_free_rate: 绩效计算（§17.4）。
        transaction_cost_bps / slippage_bps: 每次调仓的双边成本（默认 0，
            保留字段与报告，§17.3 最后一条）。
        date_col / price_col: 价格表列名。

    Returns:
        BacktestResult。
    """
    for col in (date_col, price_col):
        if col not in price.columns:
            raise ValueError(f"price table missing column {col!r}")

    px = price.copy()
    px[date_col] = pd.to_datetime(px[date_col]).dt.normalize()
    px = px.dropna(subset=[price_col])
    if (px[price_col] <= 0).any():
        raise ValueError("price table contains non-positive settlement prices")
    px = px.sort_values(date_col).drop_duplicates(date_col).reset_index(drop=True)

    start = pd.Timestamp(start_date) if start_date else px[date_col].min()
    end = pd.Timestamp(end_date) if end_date else px[date_col].max()

    # ── 信号层：区间内全部交易日必须有预测 ─────────────────────────
    from .signals import build_signals
    sig = build_signals(
        pred, start_date=start, end_date=end,
        rebalance_every=rebalance_every, position_cap=position_cap,
        execution_lag_days=execution_lag_days, variance_floor=variance_floor,
        date_col=date_col)
    sig_df = sig.signals

    # ── 对齐：信号表 -> 价格表（严格内连接，日期类型一致）───────────
    merged = pd.merge(
        sig_df[["date", "position", "is_rebalance", "reason", "var"]],
        px[[date_col, price_col]],
        left_on="date", right_on=date_col, how="inner")
    merged = merged.sort_values("date").reset_index(drop=True)
    if len(merged) == 0:
        raise ValueError("no overlapping trading days between signals and price")
    if len(merged) != len(sig_df):
        missing = set(pd.to_datetime(sig_df["date"])) - set(pd.to_datetime(merged["date"]))
        raise ValueError(
            f"price table does not cover {len(missing)} trading day(s) in "
            f"[{start.date()}, {end.date()}], e.g. {sorted(missing)[:3]} "
            f"(extend the continuous contract table)")

    # ── 日度收益（§17.3）───────────────────────────────────────────
    ret = np.full(len(merged), np.nan)
    ret[1:] = np.log(merged[price_col].to_numpy()[1:]
                     / merged[price_col].to_numpy()[:-1])
    ret[0] = 0.0
    if not np.isfinite(ret).all():
        bad = int((~np.isfinite(ret)).sum())
        raise ValueError(f"price series produced {bad} non-finite daily returns")

    # 仓位列在第 d 行已是"前一日收盘确定值"（signals 层：t 日信号、t+1
    # 生效并持有至下一调仓日前一日，§17.2 第 3 条），直接相乘即为
    # §17.3 的 strategy_return_d = position_{d-1} * asset_log_return_d。
    position = merged["position"].to_numpy(dtype="float64")
    strat_ret = position * ret

    # 成本：每个调仓日按双边成本扣除（每次调仓视为一次完整换仓，
    # 无论新旧仓位是否相同；默认 0 则无成本），单位 bps -> 日对数收益。
    # position[0] 恒为 0（首周期最早 t+1 生效），初始建仓视为首次调仓。
    cost_bps_total = float(transaction_cost_bps + slippage_bps)
    rebalance_mask = merged["is_rebalance"].to_numpy(dtype=bool)
    costs = np.zeros(len(merged), dtype="float64")
    if cost_bps_total != 0:
        costs[rebalance_mask] = cost_bps_total * 1e-4  # 双边：建仓+平仓各一份
    # 首日若恰好也是调仓日，仓位为 0（首周期信号日不生效），不计成本
    costs[0] = 0.0

    strat_ret = strat_ret - costs
    log_equity = np.concatenate([[0.0], np.cumsum(strat_ret[1:])])
    equity = np.exp(log_equity)
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1.0

    daily = pd.DataFrame({
        "date": merged["date"],
        "position": position,
        "is_rebalance": merged["is_rebalance"],
        "reason": merged["reason"],
        "asset_return": ret,
        "strategy_return": strat_ret,
        "costs": costs,
        "equity": equity,
        "running_max": running_max,
        "drawdown": drawdown,
        "settle_adj": merged[price_col],
    })

    # ── 绩效指标（§17.4）───────────────────────────────────────────
    from .performance import annualized_return, max_drawdown, sharpe_ratio
    metrics = {
        "annualized_return": annualized_return(
            strat_ret, annualization_days=annualization_days),
        "max_drawdown": max_drawdown(drawdown),
        "sharpe_ratio": sharpe_ratio(
            strat_ret, annualization_days=annualization_days,
            risk_free_rate=risk_free_rate),
    }
    stats = dict(sig.stats)
    stats["n_trading_days"] = len(daily)
    stats["total_cost_bps"] = float(np.sum(costs) * 1e4)
    stats["position_cap_ratio"] = float(
        np.mean(np.abs(daily["position"].to_numpy()) >= position_cap))
    # 预测方差触底比例（§17.6）：var <= variance_floor 的交易日占比，
    # 由信号层原值保留（signals.stats 已正确统计 mean(var <= variance_floor)）。
    # 仅以调度日对齐的 var 列精确重算并覆盖，保持与信号层同口径。
    merged_var = merged["var"].to_numpy(dtype="float64")
    stats["variance_floor_ratio"] = float(
        np.mean(merged_var <= variance_floor))
    stats["position_floor_ratio"] = stats["variance_floor_ratio"]  # 兼容旧字段名

    config = {
        "model_name": model_name,
        "start_date": str(pd.Timestamp(start).date()),
        "end_date": str(pd.Timestamp(end).date()),
        "rebalance_every": rebalance_every,
        "position_cap": position_cap,
        "execution_lag_days": execution_lag_days,
        "variance_floor": variance_floor,
        "annualization_days": annualization_days,
        "risk_free_rate": risk_free_rate,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
    }
    logger.info("backtest %s [%s, %s]: ann_ret=%.4f mdd=%.4f sharpe=%.3f "
                "rebalances=%d", model_name, start.date(), end.date(),
                metrics["annualized_return"], metrics["max_drawdown"],
                metrics["sharpe_ratio"], stats["n_rebalances"])
    return BacktestResult(daily=daily, metrics=metrics, stats=stats,
                          config=config)


def combine_ab(
    mu_pred: pd.DataFrame,
    var_pred: pd.DataFrame,
    *,
    model_name: str = "(0A,0B)",
) -> pd.DataFrame:
    """组合 A/B 双模型预测：A 提供 mu，B 提供 var（§17.5 第 1、2 条）。

    两个预测表必须同源切分、日期完全对齐（与集成相同的对齐约束）。
    输出 §16.2 schema（log_var 由 var 重算；sigma=sqrt(var)；标签取 A 的）。
    """
    if len(mu_pred) != len(var_pred):
        raise ValueError(f"mu_pred ({len(mu_pred)}) and var_pred "
                         f"({len(var_pred)}) length mismatch")
    d1 = mu_pred[["date", "split"]].reset_index(drop=True)
    d2 = var_pred[["date", "split"]].reset_index(drop=True)
    if not d1.equals(d2):
        raise ValueError("mu_pred and var_pred date/split not aligned; "
                         "regenerate predictions from the same modeling table")

    mu = mu_pred["mu"].to_numpy(dtype="float64")
    var = np.maximum(var_pred["var"].to_numpy(dtype="float64"), 1e-12)
    out = pd.DataFrame({
        "date": mu_pred["date"], "split": mu_pred["split"],
        "model_name": model_name, "seed": np.nan,
        "mu": mu,
        "log_var": np.log(var),
        "var": var,
        "sigma": np.sqrt(var),
        "y_return_5d": mu_pred["y_return_5d"].to_numpy(dtype="float64"),
        "realized_var_5d": mu_pred["realized_var_5d"].to_numpy(dtype="float64"),
        "y_log_var_5d": mu_pred["y_log_var_5d"].to_numpy(dtype="float64"),
    })
    return out
