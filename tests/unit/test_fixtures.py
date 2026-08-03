"""Phase 1：合成数据 fixture 契约测试（确定性、schema、换月动力学）。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from rb_tcn.data.synthetic import generate_contract_table, make_trading_calendar

EXPECTED_COLUMNS = [
    "date", "symbol", "product", "contract_year", "contract_month",
    "open", "high", "low", "close", "settle", "volume", "open_interest", "source",
]


def test_fixture_columns(synthetic_df: pd.DataFrame) -> None:
    assert list(synthetic_df.columns) == EXPECTED_COLUMNS


def test_fixture_no_na_no_duplicates(synthetic_df: pd.DataFrame) -> None:
    assert synthetic_df.isna().sum().sum() == 0
    assert not synthetic_df.duplicated(["symbol", "date"]).any()


def test_fixture_values_positive(synthetic_df: pd.DataFrame) -> None:
    assert (synthetic_df["settle"] > 0).all()
    assert (synthetic_df["volume"] >= 0).all()
    assert (synthetic_df["high"] >= synthetic_df["settle"]).all()
    assert (synthetic_df["low"] <= synthetic_df["settle"]).all()
    assert (synthetic_df["open"] > 0).all()


def test_fixture_date_coverage(synthetic_df: pd.DataFrame) -> None:
    assert synthetic_df["date"].min().date() >= date(2018, 5, 1)
    assert synthetic_df["date"].max().date() >= date(2026, 6, 20)


def test_fixture_symbol_months(synthetic_df: pd.DataFrame) -> None:
    rb_months = set(synthetic_df.loc[synthetic_df["product"] == "RB", "contract_month"])
    i_months = set(synthetic_df.loc[synthetic_df["product"] == "I", "contract_month"])
    j_months = set(synthetic_df.loc[synthetic_df["product"] == "J", "contract_month"])
    assert rb_months <= {1, 5, 10}
    assert i_months <= {1, 5, 9}
    assert j_months <= {1, 5, 9}
    assert {"RB1905", "RB1910"} <= set(synthetic_df["symbol"])  # 规格书 §6.5 初始化合约


def test_fixture_auxiliary_calendar_subset_of_rb(synthetic_df: pd.DataFrame) -> None:
    """I/J 合约的交易日必须落在 RB 交易日历内（供 Phase 2 前向填充测试）。"""
    rb_days = set(synthetic_df.loc[synthetic_df["product"] == "RB", "date"])
    for product in ("I", "J"):
        days = set(synthetic_df.loc[synthetic_df["product"] == product, "date"])
        assert days <= rb_days, f"{product} 出现 RB 日历外的日期"


def test_fixture_roll_dynamics(synthetic_df: pd.DataFrame) -> None:
    """初始化 1905 为主力；2019 年 4-5 月 1910 成交量反超且后续仍有非零合约。"""
    first_day = synthetic_df["date"].min()
    v_1905 = synthetic_df.loc[(synthetic_df["symbol"] == "RB1905") & (synthetic_df["date"] == first_day), "volume"]
    v_1910 = synthetic_df.loc[(synthetic_df["symbol"] == "RB1910") & (synthetic_df["date"] == first_day), "volume"]
    assert len(v_1905) == 1 and len(v_1910) == 1
    assert v_1905.iloc[0] > v_1910.iloc[0]

    window = synthetic_df[(synthetic_df["date"] >= "2019-04-01") & (synthetic_df["date"] <= "2019-05-10")]
    piv = window.pivot_table(index="date", columns="symbol", values="volume", aggfunc="sum")
    cross = piv[(piv["RB1910"] > piv["RB1905"])]
    assert len(cross) >= 1, "RB1910 应在 2019 年 4-5 月反超 RB1905"
    on_cross = cross.index[0]
    later_nonzero = window[(window["date"] == on_cross) & (window["symbol"] > "RB1905")]
    n_nonzero = (later_nonzero["volume"] > 0).sum()
    assert n_nonzero >= 2, "反超日主力后应有 >= 2 个非零成交量合约"


def test_fixture_generation_deterministic() -> None:
    a = generate_contract_table(seed=28)
    b = generate_contract_table(seed=28)
    pd.testing.assert_frame_equal(a, b)


def test_fixture_seed_changes_output() -> None:
    a = generate_contract_table(seed=28)
    b = generate_contract_table(seed=28 + 1)
    assert not a.equals(b)


def test_trading_calendar_excludes_holidays() -> None:
    cal = make_trading_calendar(date(2019, 1, 1), date(2019, 12, 31))
    cal_set = set(cal)
    assert date(2019, 1, 1) not in cal_set          # 元旦
    assert date(2019, 2, 5) not in cal_set          # 春节
    assert date(2019, 10, 1) not in cal_set         # 国庆
    assert all(d.weekday() < 5 for d in cal)        # 无周末
    assert date(2019, 4, 1) in cal_set              # 普通工作日
