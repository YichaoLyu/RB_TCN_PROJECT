"""因子构建流水线（规格书 §7）：连续合约表 -> 全量因子列。

所有因子在时点 t 只使用 t 日及以前的数据（滚动窗口、shift、rolling 均为
"左闭"语义，不使用未来值）。输出列 = 8 个因子 + 原始基础列。
"""

from __future__ import annotations

import logging

import pandas as pd

from ..config import Config, validate_required
from .basis_momentum import basis_momentum
from .intraday_range import intraday_range
from .momentum import momentum
from .term_structure import term_structure
from .virtual_margin import virtual_steel_margin, virtual_steel_margin_adj
from .volatility import volatility

logger = logging.getLogger(__name__)

# 因子 -> 计算所需的基础列（§6.7 连续合约表）
BASE_COLUMNS = [
    "rb_main_settle_adj",   # 复权结算价（动量/波动率）
    "rb_main_settle_raw",   # 未复权主力结算价（期限结构/虚拟利润）
    "rb_far_settle_raw",    # 未复权远月结算价（期限结构）
    "rb_main_high_raw",     # 日内振幅
    "rb_main_low_raw",
    "rb_main_log_return_5d",  # 基差动量（复权口径）
    "rb_far_log_return_5d",   # 基差动量（远月合约自身口径）
    "month_gap",            # 期限结构/基差动量分母
    "i_matched_settle_raw", # 虚拟钢厂利润
    "j_matched_settle_raw",
]

# 流水线输出的全部因子列名
FEATURE_COLUMNS = [
    "momentum_5",
    "momentum_20",
    "volatility_5",
    "volatility_20",
    "intraday_range",
    "term_structure",
    "basis_momentum",
    "virtual_steel_margin_adj",
]

FEATURE_CONFIG_DEFAULTS = {
    "momentum_windows": [5, 20],
    "volatility_windows": [5, 20],
    "volatility_ddof": 1,
    "rolling_std_window": 120,
    "rolling_std_min_obs": 120,
    "std_floor": 1.0e-12,
}


def build_features(
    continuous: pd.DataFrame,
    config: Config | None = None,
) -> pd.DataFrame:
    """从连续合约基础表构建全部因子列。

    Args:
        continuous: :data:`CONTINUOUS_COLUMNS` 列序的连续合约表（§6.7）。
        config: 特征配置（configs/features.yaml）；缺失键回退默认值。

    Returns:
        复制的基础表 + 8 个因子列（FEATURE_COLUMNS 顺序）。因子列在基础列之后，
        基础列保持原顺序。
    """
    missing = [c for c in BASE_COLUMNS if c not in continuous.columns]
    if missing:
        raise KeyError(f"continuous table missing required columns: {missing}")

    cfg = dict(FEATURE_CONFIG_DEFAULTS)
    if config is not None:
        cfg.update(config.to_dict())

    momentum_windows = list(cfg["momentum_windows"])
    volatility_windows = list(cfg["volatility_windows"])
    ddof = int(cfg["volatility_ddof"])
    roll_window = int(cfg["rolling_std_window"])
    roll_min_obs = int(cfg["rolling_std_min_obs"])
    std_floor = float(cfg["std_floor"])

    idx = continuous.index

    # ── 动量（复权结算价）─────────────────────────────────────────────
    for window in momentum_windows:
        continuous = continuous.assign(
            **{f"momentum_{window}": momentum(
                continuous["rb_main_settle_adj"], window).to_numpy()}
        )

    # ── 波动率（复权结算价的一日对数收益滚动标准差）────────────────────
    for window in volatility_windows:
        continuous = continuous.assign(
            **{f"volatility_{window}": volatility(
                continuous["rb_main_settle_adj"], window, ddof=ddof).to_numpy()}
        )

    # ── 期限结构（不复权）─────────────────────────────────────────────
    continuous = continuous.assign(
        term_structure=term_structure(
            continuous["rb_main_settle_raw"],
            continuous["rb_far_settle_raw"],
            continuous["month_gap"],
        ).to_numpy(),
    )

    # ── 基差动量 ──────────────────────────────────────────────────────
    continuous = continuous.assign(
        basis_momentum=basis_momentum(
            continuous["rb_main_log_return_5d"],
            continuous["rb_far_log_return_5d"],
            continuous["month_gap"],
        ).to_numpy(),
    )

    # ── 虚拟钢厂利润（未复权主力结算价）───────────────────────────────
    margin = virtual_steel_margin(
        continuous["rb_main_settle_raw"],
        continuous["i_matched_settle_raw"],
        continuous["j_matched_settle_raw"],
    )
    margin.index = pd.to_datetime(continuous["date"])
    margin_adj = virtual_steel_margin_adj(
        margin, window=roll_window, min_obs=roll_min_obs, std_floor=std_floor,
    )
    continuous = continuous.assign(virtual_steel_margin=margin.to_numpy())
    continuous = continuous.assign(virtual_steel_margin_adj=margin_adj.to_numpy())

    # ── 日内振幅（当日主力原始最高/最低价）────────────────────────────
    continuous = continuous.assign(
        intraday_range=intraday_range(
            continuous["rb_main_high_raw"],
            continuous["rb_main_low_raw"],
        ).to_numpy(),
    )

    logger.info("features built: %d rows, %d feature columns", len(continuous),
                len(FEATURE_COLUMNS))
    return continuous
