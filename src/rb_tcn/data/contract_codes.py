"""合约代码解析与生成（规格书 §6.2、§6.5、§6.6）。

代码形如 ``RB1905`` / ``I2509`` / ``J2001``：
- 前缀 1-2 字母，年份两位，月份两位（01/05/09/10）。
- ``month_gap`` 按自然月份计算并正确处理跨年。
- ``next_standard_contract`` 按各品种标准交割月（RB: 1/5/10，I/J: 1/5/9）求下一合约。
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

from ..constants import PRODUCT_MONTHS

_SYMBOL_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)(?P<yy>\d{2})(?P<mm>\d{2})$")


class Contract:
    """一个具体合约：prefix（如 RB）+ 交割年月。"""

    __slots__ = ("prefix", "year", "month")

    def __init__(self, prefix: str, year: int, month: int):
        if not prefix:
            raise ValueError("contract prefix must be non-empty")
        if not 1900 <= year <= 2100:
            raise ValueError(f"invalid contract year: {year}")
        if not 1 <= month <= 12:
            raise ValueError(f"invalid contract month: {month}")
        self.prefix = prefix.upper()
        self.year = year
        self.month = month

    @classmethod
    def parse(cls, symbol: str) -> "Contract":
        match = _SYMBOL_RE.fullmatch(symbol.strip())
        if match is None:
            raise ValueError(f"invalid contract symbol: {symbol!r}")
        return cls(
            match.group("prefix"),
            2000 + int(match.group("yy")),
            int(match.group("mm")),
        )

    @property
    def symbol(self) -> str:
        return f"{self.prefix}{self.year % 100:02d}{self.month:02d}"

    @property
    def delivery_date(self) -> date:
        """交割日近似：当月 10 日（用于排序与远近判断）。"""
        return date(self.year, self.month, 10)

    def __lt__(self, other: "Contract") -> bool:
        return (self.year, self.month) < (other.year, other.month)

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Contract)
                and self.prefix == other.prefix
                and self.year == other.year
                and self.month == other.month)

    def __hash__(self) -> int:
        return hash((self.prefix, self.year, self.month))

    def __repr__(self) -> str:
        return f"Contract({self.symbol})"


def standard_months(prefix: str) -> list[int]:
    """品种标准交割月（RB: [1,5,10]，I/J: [1,5,9]）。"""
    prefix = prefix.upper()
    if prefix not in PRODUCT_MONTHS:
        raise ValueError(f"unknown product prefix: {prefix!r}")
    return list(PRODUCT_MONTHS[prefix])


def next_standard_contract(prefix: str, year: int, month: int) -> Contract:
    """当前合约的下一标准合约，正确处理跨年与月份循环。

    例：RB2010 -> RB2101；I2009 -> I2101；I2101 -> I2105。
    """
    months = standard_months(prefix)
    idx = months.index(month)
    if idx + 1 < len(months):
        return Contract(prefix, year, months[idx + 1])
    return Contract(prefix, year + 1, months[0])


def month_gap(a: date, b: date) -> int:
    """两个交割日之间的自然月份差（正整数，跨年正确）。

    返回 ``(b.year - a.year) * 12 + (b.month - a.month)``，保证 a < b 时为正。
    """
    gap = (b.year - a.year) * 12 + (b.month - a.month)
    if gap <= 0:
        raise ValueError(f"month gap must be positive, got {a} vs {b} (gap={gap})")
    return gap


def matched_cycle_contract(
    prefix: str,
    ref: Contract,
    month_map: dict[int, int],
    *,
    cycle_window_days: int = 150,
) -> Contract:
    """将参考合约映射到目标品种"同一生产/交割周期"合约（规格书 §6.6）。

    按**实际到期序列**选择年份：月份由 ``month_map`` 表给出（§6.6：
    RB 1/5/10 -> I/J 1/5/9），年份在 ``ref.year - 1 .. ref.year + 1``
    的目标合约（同一品种全部标准交割月）中，选择与参考合约交割日最近者；
    再做顺序校验——交割日差必须落在同一周期窗口内（默认 ±150 天），
    不得早于上一周期、也不得跳入下一周期，否则报错（§6.6
    "年份需按实际到期顺序匹配，不能仅替换月份"的顺序校验）。

    Args:
        prefix: 目标品种前缀（如 "I" / "J"）。
        ref: 参考合约（如螺纹钢主力）。
        month_map: 参考品种月份 -> 目标品种月份映射。
        cycle_window_days: 同一生产/交割周期的交割日差上限。

    Returns:
        同一周期内、交割日距离参考合约最近的目标合约。
    """
    if ref.month not in month_map:
        raise ValueError(f"no matched month for {ref.symbol} (month {ref.month})")
    target_month = month_map[ref.month]
    # 实际到期序列：目标品种该月份的相邻年份合约（跨年时正确进位年份）
    candidates = [
        Contract(prefix, ref.year + dy, target_month)
        for dy in (-1, 0, 1)
    ]
    best = min(candidates, key=lambda c: abs(
        (c.delivery_date - ref.delivery_date).days))
    gap = (best.delivery_date - ref.delivery_date).days
    if not (-cycle_window_days <= gap <= cycle_window_days):
        raise ValueError(
            f"auxiliary match {best.symbol} is not in the same production/"
            f"delivery cycle as main contract {ref.symbol} "
            f"(delivery gap {gap}d, spec §6.6)")
    return best


def enumerate_contracts(
    prefix: str,
    start_date: date | str,
    end_date: date | str,
    *,
    min_year: int | None = None,
    min_delivery: date | str | None = None,
) -> list[Contract]:
    """枚举在 [start_date, end_date] 期间需拉取的合约，按交割日升序。

    - 覆盖所有在窗口内任意一天可能被选为主力/远月的合约（含窗口末日的下一标准合约，
      因为远月可能是"主力后下一个合约"，见 §6.5）。
    - ``min_year`` / ``min_delivery`` 可裁剪早期合约（如无数据的 I1901/J1901）。
    """
    start = pd.Timestamp(start_date).date()
    end = pd.Timestamp(end_date).date()
    months = standard_months(prefix)
    min_year = max(start.year, min_year or start.year)
    min_deliv = pd.Timestamp(min_delivery).date() if min_delivery is not None else None
    out: list[Contract] = []
    for year in range(min_year, end.year + 2):
        for month in months:
            delivery = date(year, month, 10)
            if min_deliv is not None and delivery < min_deliv:
                continue
            listing = delivery - pd.Timedelta(days=400)  # 挂牌提前量，保守覆盖
            if listing <= end and delivery > start:
                out.append(Contract(prefix, year, month))
    out.sort()
    return out
