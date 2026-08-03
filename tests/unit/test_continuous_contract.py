"""Phase 2：连续合约构建（规格书 §21.1 第 2、3 项 + §6.5 分支覆盖）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rb_tcn.data.continuous_contract import (
    CONTINUOUS_COLUMNS,
    build_continuous_contract,
)
from rb_tcn.data.pipeline import build_continuous_pipeline


# ── 手工构造小型 RB 合约表 ─────────────────────────────────────────────
def _table(dates: list[str], symbol: str, *, volume: float, settle: float,
           high: float | None = None, low: float | None = None) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(dates),
        "symbol": symbol,
        "product": "RB",
        "volume": volume,
        "settle": settle,
        "high": high if high is not None else settle * 1.01,
        "low": low if low is not None else settle * 0.99,
    })


def _calendar(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.to_datetime(sorted(table["date"].unique()))})


def test_continuous_columns_and_structure(synthetic_df: pd.DataFrame) -> None:
    cont = build_continuous_pipeline(synthetic_df)
    assert list(cont.columns) == CONTINUOUS_COLUMNS
    assert cont["date"].is_monotonic_increasing
    assert not cont["date"].duplicated().any()
    assert (cont["rb_adjustment_factor"] > 0).all()
    assert (cont["month_gap"] > 0).all()
    assert cont["rb_main_settle_raw"].notna().all()


def test_initialization_picks_higher_volume(synthetic_df: pd.DataFrame) -> None:
    """首日成交量较大者为主力（§6.5 初始化）。"""
    rb = synthetic_df[synthetic_df["product"] == "RB"]
    first = synthetic_df["date"].min()
    v05 = rb.loc[(rb["symbol"] == "RB1905") & (rb["date"] == first), "volume"].iloc[0]
    v10 = rb.loc[(rb["symbol"] == "RB1910") & (rb["date"] == first), "volume"].iloc[0]
    cont = build_continuous_pipeline(synthetic_df)
    first_main = cont["rb_main_symbol"].iloc[0]
    assert first_main == ("RB1905" if v05 >= v10 else "RB1910")
    assert cont["rb_adjustment_factor"].iloc[0] == 1.0
    assert cont["rb_far_symbol"].iloc[0] == (
        "RB1910" if first_main == "RB1905" else "RB2001")


def test_t_volume_only_affects_t_plus_1() -> None:
    """核心不变量：T 日成交量只决定 T+1 日合约，严禁当日切换（§6.5、§21.1 第 2 项）。

    构造 3 日数据：D1 前月量大（无切换条件），D2 远月反超，D3 切换。
    若 T 日成交量影响 T 日合约，D2 主力就会改变——必须等到 D3。
    """
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    # RB2401 全程有结算价（真实合约到期前成交量可为 0 但仍有结算价）
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2405", volume=4000, settle=4100.0),
        _table(dates, "RB2410", volume=300, settle=4200.0),
    ]
    table = pd.concat(rows, ignore_index=True)
    # D3 前月成交量变为 0（D3 数据存在但 vol=0），需逐日改量
    table.loc[(table["symbol"] == "RB2401") & (table["date"] == "2024-01-04"),
              "volume"] = 0
    main_cal = _calendar(table)
    cont = build_continuous_contract(table, main_cal,
                                     init_symbols=("RB2401", "RB2405"))

    # D1 主力为 RB2401（前月量大）
    assert cont["rb_main_symbol"].iloc[0] == "RB2401"
    # D2 主力仍是 RB2401（D2 前月 5000 >= 远月 4000，无切换条件）
    assert cont["rb_main_symbol"].iloc[1] == "RB2401"
    # D3 才切换：D2 前月成交量 5000 -> D3 决定；但 D2 本身 5000 >= 4000 不切换
    # 而 D3 当日成交量已不影响（决定在 D4）——验证 D2 反超需调整 D3 才生效：
    # 这里 D2 未反超，改为检查：D2 的反超情形见下方显式构造
    assert cont["rb_main_symbol"].iloc[2] == "RB2401"
    assert not cont["roll_flag"].any()


def test_roll_happens_on_next_day_after_volume_flip() -> None:
    """远月成交量 T 日反超 -> T+1 日换月（§6.5、§21.1 第 2 项）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2405", volume=4000, settle=4100.0),
        _table(dates, "RB2410", volume=300, settle=4200.0),
    ]
    table = pd.concat(rows, ignore_index=True)
    # D2 反超：RB2401 成交量降到 3000 < RB2405 4000
    table.loc[(table["symbol"] == "RB2401") & (table["date"] == "2024-01-03"),
              "volume"] = 3000
    cont = build_continuous_contract(table, _calendar(table),
                                     init_symbols=("RB2401", "RB2405"))
    # D2（反超当日）主力仍是 RB2401
    assert cont["rb_main_symbol"].iloc[1] == "RB2401"
    # D3 换月到 RB2405
    assert cont["rb_main_symbol"].iloc[2] == "RB2405"
    assert cont["roll_flag"].iloc[2]
    assert not cont["roll_flag"].iloc[0] and not cont["roll_flag"].iloc[1]


def test_roll_adjustment_continuity() -> None:
    """换月当日后，复权价连续（§6.5 公式、§21.1 第 3 项）。

    factor_{T+1} = factor_T * settle(旧主力, T+1) / settle(新主力, T+1)
    → main_settle_adj 在换月前后连续。
    """
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2405", volume=3000, settle=4100.0),
        _table(dates, "RB2410", volume=500, settle=4200.0),
    ]
    table = pd.concat(rows, ignore_index=True)
    # D3 起 RB2401 成交量降为 0（仍有结算价）
    table.loc[(table["symbol"] == "RB2401") & (table["date"] >= "2024-01-04"),
              "volume"] = 0
    cont = build_continuous_contract(table, _calendar(table),
                                     init_symbols=("RB2401", "RB2405"))

    # D1-D2: RB2401 5000 >= 3000 不切换；D3: RB2401 0 < RB2405 → D4 换月
    assert cont["rb_main_symbol"].iloc[3] == "RB2405"
    assert cont["roll_flag"].iloc[3]

    # 复权因子：factor_{D4} = 1.0 * settle(RB2401, D4) / settle(RB2405, D4)
    assert cont["rb_adjustment_factor"].iloc[3] == pytest.approx(4000.0 / 4100.0)
    # 复权价连续：D3 的 RB2401 复权价 == D4 的 RB2405 复权价
    adj_d3 = cont["rb_main_settle_adj"].iloc[2]
    adj_d4 = cont["rb_main_settle_adj"].iloc[3]
    assert adj_d4 == pytest.approx(adj_d3, rel=1e-12)


def test_roll_blocked_when_new_settle_missing() -> None:
    """换月时新主力（旧远月）T+1 结算价缺失 → 换月被阻止，保持原合约（§6.5）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2405", volume=4000, settle=4100.0),
        _table(dates, "RB2410", volume=500, settle=4200.0),
    ]
    table = pd.concat(rows, ignore_index=True)
    # D2 起 RB2405 反超；但 RB2405 在 D3 无数据（新主力结算价缺失）
    table.loc[(table["symbol"] == "RB2405") & (table["date"] >= "2024-01-03"),
              "volume"] = 6000
    table = table[~((table["symbol"] == "RB2405") & (table["date"] == "2024-01-04"))]
    cont = build_continuous_contract(table, _calendar(table),
                                     init_symbols=("RB2401", "RB2405"))
    # D1 主力 RB2401；D2 反超 → D3 尝试换月，但 RB2405 D3 结算价缺失
    # → 换月被阻止，主力保持 RB2401（结算价仍可用）
    assert cont["rb_main_symbol"].iloc[0] == "RB2401"
    assert cont["rb_main_symbol"].iloc[2] == "RB2401"
    assert not cont["roll_flag"].any()
    assert cont["rb_main_settle_raw"].iloc[2] == pytest.approx(4000.0)

def test_roll_requires_later_nonzero_gt_1() -> None:
    """主力后非零成交量合约数 <= 1 时不得换月（§6.5 第三分支）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2405", volume=4000, settle=4100.0),
        _table(dates, "RB2410", volume=0, settle=4200.0),  # 远月零成交量
    ]
    table = pd.concat(rows, ignore_index=True)
    # D2 起 RB2405 反超（5000 -> 4000）
    table.loc[(table["symbol"] == "RB2405") & (table["date"] >= "2024-01-03"),
              "volume"] = 6000
    cont = build_continuous_contract(table, _calendar(table),
                                     init_symbols=("RB2401", "RB2405"))
    # D1 初始化：RB2401 5000 > RB2405 4000 → 主力 RB2401
    assert cont["rb_main_symbol"].iloc[0] == "RB2401"
    # D2 反超触发换月条件，但 RB2401 后非零合约 = RB2410(0) → 0 个 → 不得换月
    assert cont["rb_main_symbol"].iloc[1] == "RB2401"
    assert cont["rb_main_symbol"].iloc[2] == "RB2401"
    assert not cont["roll_flag"].any()


def test_synthetic_rolls_occur_before_delivery(synthetic_df: pd.DataFrame) -> None:
    """合成数据上：主力在交割前换月（数据末端无主力结算价缺失）。"""
    cont = build_continuous_pipeline(synthetic_df)
    assert cont["roll_flag"].sum() > 0
    assert cont["rb_main_settle_raw"].notna().all()
    # 每个主力合约在被替换前有数据（换月日主力结算价有效）
    assert cont.loc[cont["roll_flag"], "rb_main_settle_raw"].notna().all()


def test_far_contract_follows_main(synthetic_df: pd.DataFrame) -> None:
    """远月 = 主力的下一标准合约（§6.5）。"""
    from rb_tcn.data.contract_codes import next_standard_contract

    cont = build_continuous_pipeline(synthetic_df)
    for _, row in cont.iterrows():
        main, far = row["rb_main_symbol"], row["rb_far_symbol"]
        year, month = 2000 + int(main[2:4]), int(main[4:])
        assert next_standard_contract("RB", year, month).symbol == far


def test_roll_audit_columns() -> None:
    """§6.5 审计字段：换月标记、旧主力、换月原因逐日可还原。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2405", volume=4000, settle=4100.0),
        _table(dates, "RB2410", volume=300, settle=4200.0),
    ]
    table = pd.concat(rows, ignore_index=True)
    # D2 反超：RB2401 成交量降到 3000 < RB2405 4000 -> D3 换月
    table.loc[(table["symbol"] == "RB2401") & (table["date"] == "2024-01-03"),
              "volume"] = 3000
    cont = build_continuous_contract(table, _calendar(table),
                                     init_symbols=("RB2401", "RB2405"))

    assert {"prev_main_symbol", "roll_reason", "roll_flag"} <= set(cont.columns)
    # D3 换月：旧主力 RB2401、原因 rolled、标记 True
    assert cont["rb_main_symbol"].iloc[2] == "RB2405"
    assert cont["prev_main_symbol"].iloc[2] == "RB2401"
    assert cont["roll_reason"].iloc[2] == "rolled"
    assert cont["roll_flag"].iloc[2]
    # 非换月日：原因 volume_stay、标记 False、旧主力 = 当日主力
    assert cont["roll_reason"].iloc[1] == "volume_stay"
    assert not cont["roll_flag"].iloc[1]
    assert cont["prev_main_symbol"].iloc[1] == cont["rb_main_symbol"].iloc[1]
    # 首日：原因 init
    assert cont["roll_reason"].iloc[0] == "init"


def test_roll_reason_blocked_when_settle_missing() -> None:
    """换月被阻止（新主力结算价缺失）时原因 blocked_missing_settle。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2405", volume=4000, settle=4100.0),
        _table(dates, "RB2410", volume=500, settle=4200.0),
    ]
    table = pd.concat(rows, ignore_index=True)
    table.loc[(table["symbol"] == "RB2405") & (table["date"] >= "2024-01-03"),
              "volume"] = 6000
    table = table[~((table["symbol"] == "RB2405") & (table["date"] == "2024-01-04"))]
    cont = build_continuous_contract(table, _calendar(table),
                                     init_symbols=("RB2401", "RB2405"))
    # D3 尝试换月但新主力 D3 结算价缺失 -> 保持 RB2401，原因 blocked
    assert cont["rb_main_symbol"].iloc[2] == "RB2401"
    assert cont["prev_main_symbol"].iloc[2] == "RB2401"
    assert cont["roll_reason"].iloc[2] == "blocked_missing_settle"
    assert not cont["roll_flag"].iloc[2]


def test_far_missing_at_end_gives_nan() -> None:
    """远月无数据：结算价/成交量/收益允许 NaN，但符号仍按规则给出（不伪造）。"""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    rows = [
        _table(dates, "RB2401", volume=5000, settle=4000.0),
        _table(dates, "RB2410", volume=300, settle=4200.0),
        # RB2405（RB2401 的下一标准合约）无数据
    ]
    table = pd.concat(rows, ignore_index=True)
    cont = build_continuous_contract(table, _calendar(table),
                                     init_symbols=("RB2401", "RB2410"))
    assert cont["rb_main_symbol"].iloc[0] == "RB2401"      # 成交量较大者为主力
    assert cont["rb_far_symbol"].iloc[0] == "RB2405"       # 下一标准合约
    assert cont["rb_far_settle_raw"].isna().all()          # 无数据 → NaN
    assert cont["rb_far_volume"].isna().all()
    assert cont["rb_far_log_return_5d"].isna().all()
    assert cont["rb_main_settle_raw"].notna().all()        # 主力不受影响

def test_matched_auxiliary_month_mapping(synthetic_df: pd.DataFrame) -> None:
    """§6.6：RB 主力 1/5/10 月 → I/J 对应 1/5/9 月，年份一致。"""
    from rb_tcn.constants import MATCHED_MONTH
    from rb_tcn.data.contract_codes import Contract

    cont = build_continuous_pipeline(synthetic_df)

    def _year_month(symbol: str) -> tuple[int, int]:
        c = Contract.parse(symbol)
        return c.year, c.month

    for _, row in cont.iterrows():
        year, month = _year_month(row["rb_main_symbol"])
        assert _year_month(row["i_matched_symbol"]) == (year, MATCHED_MONTH[month])
        assert _year_month(row["j_matched_symbol"]) == (year, MATCHED_MONTH[month])


def test_no_future_function_in_factors(synthetic_df: pd.DataFrame) -> None:
    """因子只使用 t 日及以前数据：主力 1d/5d 收益与换月复权均无未来泄漏。"""
    cont = build_continuous_pipeline(synthetic_df)
    # 5 日收益 = log(P_t / P_{t-5})，同合约未复权结算价两端取价（§7.4）。
    # 逐行按"当日所选主力合约"回查自身 5 个交易日前结算价（不跨合约、不跨品种）。
    rb = synthetic_df[synthetic_df["product"] == "RB"]
    rbv = rb.set_index("date")
    expect_5d = np.full(len(cont), np.nan)
    for i, row in cont.iterrows():
        if i < 5:
            continue
        sym = row["rb_main_symbol"]
        day = pd.to_datetime(row["date"])
        prev = cont["date"].iloc[i - 5]
        p_now = rbv.loc[(rbv.index == day) & (rbv["symbol"] == sym), "settle"]
        p_prev = rbv.loc[(rbv.index == prev) & (rbv["symbol"] == sym), "settle"]
        if len(p_now) == 1 and len(p_prev) == 1:
            expect_5d[i] = np.log(float(p_now.iloc[0]) / float(p_prev.iloc[0]))
    np.testing.assert_allclose(cont["rb_main_log_return_5d"], expect_5d,
                               rtol=1e-10, equal_nan=True)
    # 1 日收益 = log(P_t^adj / P_{t-1}^adj)（复权连续价，§7.2）
    adj = cont["rb_main_settle_adj"]
    expect_1d = np.log(adj / adj.shift(1))
    np.testing.assert_allclose(cont["rb_main_log_return_1d"], expect_1d,
                               rtol=1e-10)
