"""连续合约构建流水线：原始长表 -> §6.7 完整基础表（脚本 02 与集成测试共用）。"""

from __future__ import annotations

import logging

import pandas as pd

from .calendar import align_auxiliary, build_main_calendar
from .continuous_contract import (
    CONTINUOUS_COLUMNS,
    attach_auxiliary_matches,
    build_continuous_contract,
)
from .schema import validate_raw_table

logger = logging.getLogger(__name__)


def build_continuous_pipeline(
    contract_table: pd.DataFrame,
    *,
    calendar_product: str = "RB",
    aux_products: tuple[str, ...] = ("I", "J"),
    init_symbols: tuple[str, ...] = ("RB1905", "RB1910"),
    max_forward_fill_days: int = 5,
    on_exceed: str = "warn",
) -> pd.DataFrame:
    """从多品种原始长表构建连续合约基础表。

    Args:
        contract_table: 统一 schema 长表（§6.3，含 product/symbol/date/volume/settle/high/low）。
        calendar_product: 主日历品种（默认 RB）。
        aux_products: 需挂接的辅助品种（I/J）。
        init_symbols: RB 主力初始化候选合约。
        max_forward_fill_days / on_exceed: 透传给辅助品种对齐。

    Returns:
        :data:`CONTINUOUS_COLUMNS` 顺序的连续合约表（§6.7）。
    """
    required = {"date", "symbol", "product", "volume", "settle", "high", "low"}
    missing = required - set(contract_table.columns)
    if missing:
        raise KeyError(f"contract_table missing columns: {sorted(missing)}")

    for (product, symbol), sub in contract_table.groupby(["product", "symbol"]):
        validate_raw_table(sub, symbol=symbol, product=product, source="pipeline")

    main_calendar = build_main_calendar(contract_table, product=calendar_product)
    rb_table = contract_table.loc[contract_table["product"] == calendar_product]

    continuous = build_continuous_contract(rb_table, main_calendar, init_symbols=init_symbols)

    for aux in aux_products:
        aux_table = contract_table.loc[contract_table["product"] == aux]
        if aux_table.empty:
            logger.warning("auxiliary product %s has no rows; skipping match", aux)
            continue
        aux_wide = align_auxiliary(
            main_calendar, aux_table,
            max_forward_fill_days=max_forward_fill_days,
            on_exceed=on_exceed,
        )
        continuous = attach_auxiliary_matches(continuous, aux_wide, aux)

    # §6.7 全量字段列序（含匹配列，须在全部挂接完成后重组）
    continuous = continuous[CONTINUOUS_COLUMNS]
    logger.info("continuous pipeline done: %d rows", len(continuous))
    return continuous
