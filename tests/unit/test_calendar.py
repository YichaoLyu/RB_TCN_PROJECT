"""Phase 2：交易日历对齐与前向填充（规格书 §21.1 第 4 项、§6.4）。"""

from __future__ import annotations

import pandas as pd
import pytest

from rb_tcn.data.calendar import align_auxiliary, build_main_calendar


def _aux_table() -> pd.DataFrame:
    """两个 I 合约：I1901 覆盖 1/5-1/15，I1905 覆盖 1/15 之后。"""
    dates_a = pd.to_datetime(["2019-01-05", "2019-01-08", "2019-01-15"])
    dates_b = pd.to_datetime(["2019-01-15", "2019-01-16", "2019-01-17"])
    a = pd.DataFrame({"date": dates_a, "symbol": "I1901",
                      "settle": [100.0, 101.0, 102.0], "volume": [1000, 900, 800]})
    b = pd.DataFrame({"date": dates_b, "symbol": "I1905",
                      "settle": [200.0, 201.0, 202.0], "volume": [100, 200, 300]})
    return pd.concat([a, b], ignore_index=True)


def _calendar() -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime([
            "2019-01-07", "2019-01-08", "2019-01-09", "2019-01-10",
            "2019-01-15", "2019-01-16", "2019-01-17", "2019-01-18",
        ]),
    })


class TestBuildMainCalendar:
    def test_dedup_sorted(self) -> None:
        table = pd.DataFrame({
            "date": pd.to_datetime(["2019-01-08", "2019-01-07", "2019-01-08"]),
            "product": ["RB", "RB", "RB"],
        })
        cal = build_main_calendar(table)
        assert list(cal["date"]) == list(pd.to_datetime(["2019-01-07", "2019-01-08"]))

    def test_only_calendar_product(self) -> None:
        table = pd.DataFrame({
            "date": pd.to_datetime(["2019-01-08"]),
            "product": ["I"],
        })
        with pytest.raises(ValueError):
            build_main_calendar(table)


class TestAlignAuxiliary:
    def test_forward_fill_only_within_contract_life(self) -> None:
        """只前向填充；合约首次出现前不填充（§6.4 禁止伪造未来价格）。"""
        out = align_auxiliary(_calendar(), _aux_table(), max_forward_fill_days=5)
        i1901 = out["I1901_settle"]
        # 1/7 在 I1901 首次观测（1/8）之前 → NaN；1/9-1/10 前向填充 1/8 的值
        assert pd.isna(i1901.iloc[0])
        assert i1901.iloc[1] == pytest.approx(101.0)   # 1/8 原始
        assert i1901.iloc[2] == pytest.approx(101.0)   # 1/9 填充
        assert i1901.iloc[3] == pytest.approx(101.0)   # 1/10 填充
        # 1/15 原始 102.0；1/16-1/18 超过 I1901 最后观测 → 不填充（跨过交割）
        assert i1901.iloc[4] == pytest.approx(102.0)
        assert pd.isna(i1901.iloc[5])

    def test_no_backward_fill(self) -> None:
        """禁止后向填充：缺失值保持 NaN，不得用未来值回填。"""
        out = align_auxiliary(_calendar(), _aux_table(), max_forward_fill_days=5)
        # I1905 首次观测 1/15：1/7-1/10 保持 NaN
        i1905 = out["I1905_settle"]
        assert pd.isna(i1905.iloc[0]) and pd.isna(i1905.iloc[1])
        assert i1905.iloc[4] == pytest.approx(200.0)

    def test_fill_days_tracked(self) -> None:
        out = align_auxiliary(_calendar(), _aux_table(), max_forward_fill_days=5)
        # 1/9、1/10 各连续填充 1、2 天（I1901）
        assert out.loc[out["date"] == "2019-01-09", "fill_days"].iloc[0] == 1
        assert out.loc[out["date"] == "2019-01-10", "fill_days"].iloc[0] == 2

    def test_exceeds_limit_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging

        with caplog.at_level(logging.WARNING):
            align_auxiliary(_calendar(), _aux_table(), max_forward_fill_days=1)
        assert any("forward fill run" in r.message for r in caplog.records)

    def test_exceeds_limit_errors(self) -> None:
        with pytest.raises(ValueError, match="exceeds limit"):
            align_auxiliary(_calendar(), _aux_table(),
                            max_forward_fill_days=1, on_exceed="error")

    def test_volume_filled_too(self) -> None:
        out = align_auxiliary(_calendar(), _aux_table(), max_forward_fill_days=5)
        assert out.loc[out["date"] == "2019-01-09", "I1901_volume"].iloc[0] == 900
        assert pd.isna(out.loc[out["date"] == "2019-01-07", "I1905_volume"].iloc[0])

    def test_fill_days_after_last_observation_zero(self) -> None:
        """超过合约最后观测日不填充 → fill_days 不再累计。"""
        out = align_auxiliary(_calendar(), _aux_table(), max_forward_fill_days=5)
        assert out.loc[out["date"] == "2019-01-16", "fill_days"].iloc[0] == 0

    def test_auxiliary_without_rb_calendar_dates(self) -> None:
        """辅助合约日期落在主日历之外：不做任何处理（左连接自然缺失）。"""
        aux = pd.DataFrame({
            "date": pd.to_datetime(["2019-01-06"]),  # 主日历无此日
            "symbol": "I1901",
            "settle": [50.0],
            "volume": [10],
        })
        out = align_auxiliary(_calendar(), aux, max_forward_fill_days=5)
        assert pd.isna(out["I1901_settle"]).all()
