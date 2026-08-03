"""回测子包（规格书 §17）。

- signals：调仓信号（t 日预测 -> t+1 生效，五日非重叠调仓）
- engine：回测执行（仓位/收益/权益，严格避免未来函数）
- performance：年化收益率 / 最大回撤 / 夏普比率
- comparison：明细保存与多模型比较表
"""

from .comparison import (COMPARISON_COLUMNS, METRIC_COLUMNS,
                         make_comparison, print_comparison,
                         save_backtest_result, save_comparison)
from .engine import BacktestResult, combine_ab, run_backtest
from .performance import annualized_return, max_drawdown, sharpe_ratio
from .signals import POSITION_COLUMNS, SignalResult, build_signals, compute_position

__all__ = [
    "BacktestResult",
    "SignalResult",
    "compute_position",
    "build_signals",
    "run_backtest",
    "combine_ab",
    "annualized_return",
    "max_drawdown",
    "sharpe_ratio",
    "make_comparison",
    "print_comparison",
    "save_backtest_result",
    "save_comparison",
    "POSITION_COLUMNS",
    "COMPARISON_COLUMNS",
    "METRIC_COLUMNS",
]
