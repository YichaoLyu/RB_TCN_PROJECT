"""Phase 2：合约代码解析、跨年下一合约、月份差（规格书 §21.1 第 1 项）。"""

from __future__ import annotations

from datetime import date

import pytest

from rb_tcn.data.contract_codes import (
    Contract,
    enumerate_contracts,
    matched_cycle_contract,
    month_gap,
    next_standard_contract,
    standard_months,
)


class TestContractParse:
    def test_parse_rb1905(self) -> None:
        c = Contract.parse("RB1905")
        assert (c.prefix, c.year, c.month) == ("RB", 2019, 5)
        assert c.symbol == "RB1905"
        assert c.delivery_date == date(2019, 5, 10)

    def test_parse_lowercase(self) -> None:
        assert Contract.parse("i2509").symbol == "I2509"

    def test_parse_invalid(self) -> None:
        for bad in ("RB190", "RB19113", "RB", "1905", "RB19X5", ""):
            with pytest.raises(ValueError):
                Contract.parse(bad)

    def test_ordering_by_delivery(self) -> None:
        assert Contract.parse("RB1910") > Contract.parse("RB1905")
        assert Contract.parse("RB2001") > Contract.parse("RB1910")
        assert Contract.parse("RB2601") > Contract.parse("RB2510")


class TestStandardMonths:
    def test_months_by_product(self) -> None:
        assert standard_months("RB") == [1, 5, 10]
        assert standard_months("I") == [1, 5, 9]
        assert standard_months("J") == [1, 5, 9]

    def test_unknown_prefix(self) -> None:
        with pytest.raises(ValueError):
            standard_months("XX")


class TestNextStandardContract:
    def test_within_year(self) -> None:
        assert next_standard_contract("RB", 2024, 1).symbol == "RB2405"
        assert next_standard_contract("RB", 2024, 5).symbol == "RB2410"

    def test_cross_year(self) -> None:
        """跨年：10 月 -> 次年 1 月；9 月 -> 次年 1 月（I/J）。"""
        assert next_standard_contract("RB", 2024, 10).symbol == "RB2501"
        assert next_standard_contract("I", 2024, 9).symbol == "I2501"
        assert next_standard_contract("J", 2024, 9).symbol == "J2501"

    def test_auxiliary_cycle(self) -> None:
        assert next_standard_contract("I", 2024, 1).symbol == "I2405"
        assert next_standard_contract("I", 2024, 5).symbol == "I2409"

    def test_invalid_month_for_product(self) -> None:
        with pytest.raises(ValueError):
            next_standard_contract("RB", 2024, 9)  # RB 无 9 月合约


class TestMonthGap:
    def test_positive_gap(self) -> None:
        assert month_gap(date(2024, 5, 10), date(2024, 10, 10)) == 5
        assert month_gap(date(2024, 5, 10), date(2025, 1, 10)) == 8  # 跨年
        assert month_gap(date(2024, 10, 10), date(2025, 1, 10)) == 3

    def test_rejects_non_positive(self) -> None:
        with pytest.raises(ValueError):
            month_gap(date(2024, 10, 10), date(2024, 5, 10))
        with pytest.raises(ValueError):
            month_gap(date(2024, 5, 10), date(2024, 5, 10))


class TestEnumerateContracts:
    def test_covers_through_end_plus_next(self) -> None:
        """窗口末日仍可能把"下一标准合约"选为远月，须枚举到 end 之后。"""
        contracts = enumerate_contracts("RB", "2026-01-01", "2026-06-30")
        syms = {c.symbol for c in contracts}
        assert "RB2601" in syms and "RB2605" in syms and "RB2610" in syms
        assert "RB2701" in syms  # RB2610 的下一标准合约（窗口内远月候选）

    def test_cross_year_contracts(self) -> None:
        contracts = enumerate_contracts("I", "2025-11-01", "2026-06-30")
        syms = {c.symbol for c in contracts}
        assert "I2601" in syms and "I2609" in syms and "I2701" in syms

    def test_sorted_by_delivery(self) -> None:
        contracts = enumerate_contracts("RB", "2020-01-01", "2020-06-30")
        deliveries = [c.delivery_date for c in contracts]
        assert deliveries == sorted(deliveries)

    def test_min_delivery_filter(self) -> None:
        contracts = enumerate_contracts(
            "I", "2018-05-01", "2018-12-31", min_delivery="2018-05-01")
        assert all(c.delivery_date >= date(2018, 5, 1) for c in contracts)


class TestMatchedCycleContract:
    """规格书 §6.6：按实际到期顺序匹配，不能仅替换月份（跨年同周期校验）。"""

    MM = {1: 1, 5: 5, 10: 9}  # RB -> I/J

    def test_same_year(self) -> None:
        assert matched_cycle_contract("I", Contract.parse("RB2405"), self.MM).symbol \
            == "I2405"
        assert matched_cycle_contract("J", Contract.parse("RB2410"), self.MM).symbol \
            == "J2409"

    def test_cross_year_same_cycle(self) -> None:
        """主力 10 月 -> 目标 9 月（同年）；主力 1 月 -> 目标 1 月（同年）。

        跨年场景：主力 RB2510（2025-10-10）的对应合约为 I2509
        （同生产/交割周期），不得映射到 I2601（下一周期）。
        """
        assert matched_cycle_contract("I", Contract.parse("RB2510"), self.MM).symbol \
            == "I2509"
        assert matched_cycle_contract("I", Contract.parse("RB2501"), self.MM).symbol \
            == "I2501"

    def test_rejects_next_cycle(self) -> None:
        """匹配落入下一周期（交割日差超窗口）必须报错（§6.6 顺序校验）。"""
        with pytest.raises(ValueError, match="cycle"):
            matched_cycle_contract(
                "I", Contract.parse("RB2510"), self.MM, cycle_window_days=20)

    def test_unknown_month(self) -> None:
        with pytest.raises(ValueError):
            matched_cycle_contract("I", Contract.parse("RB2409"), self.MM)

    def test_chooses_closest_delivery_across_years(self) -> None:
        """按实际到期序列选年份：RB2510（2025-10-10）的 I 对应月为 9 月，
        I2509（2025-09-10）与 I2609（2026-09-10）中选交割日更近者 I2509。
        """
        assert matched_cycle_contract("I", Contract.parse("RB2510"), self.MM).symbol \
            == "I2509"
