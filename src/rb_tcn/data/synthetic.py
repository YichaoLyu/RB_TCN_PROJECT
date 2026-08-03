"""确定性合成期货日线数据生成器（Phase 1 fixtures，Phase 2 集成测试复用）。

设计要点：
- 长表格式：每行一个合约一个交易日，字段对齐规格书 §6.3 的原始统一字段。
- RB 主力/远月递推由成交量驱动：成交量按"距最近到期合约的排名"分配，
  前月合约在临近交割（约 25 天）时成交量线性衰减，次月合约随之超过 -> 触发换月；
  远月合约保留 5% 基础非零成交量 -> 可覆盖"主力后非零合约 > 1"分支。
- I/J 合约主动缺失少量交易日（种子随机），用于测试跨品种日历对齐与前向填充。
- 全部随机性由固定种子控制，同种子输出完全一致。
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import PRODUCT_MONTHS
from ..reproducibility import set_global_seed

# ── 固定节假日（元旦、劳动节、国庆、春节假期近似值，2019-2026）──────────
_CNY_HOLIDAYS = [
    # (year, month, day) 春节假期 7 天
    (2019, 2, 4), (2019, 2, 5), (2019, 2, 6), (2019, 2, 7), (2019, 2, 8),
    (2020, 1, 24), (2020, 1, 25), (2020, 1, 26), (2020, 1, 27), (2020, 1, 28),
    (2021, 2, 11), (2021, 2, 12), (2021, 2, 13), (2021, 2, 14), (2021, 2, 15),
    (2022, 1, 31), (2022, 2, 1), (2022, 2, 2), (2022, 2, 3), (2022, 2, 4),
    (2023, 1, 21), (2023, 1, 22), (2023, 1, 23), (2023, 1, 24), (2023, 1, 25),
    (2024, 2, 9), (2024, 2, 10), (2024, 2, 11), (2024, 2, 12), (2024, 2, 13),
    (2025, 1, 28), (2025, 1, 29), (2025, 1, 30), (2025, 1, 31), (2025, 2, 1),
    (2026, 2, 16), (2026, 2, 17), (2026, 2, 18), (2026, 2, 19), (2026, 2, 20),
]

_FIXED_HOLIDAYS = [
    (1, 1),            # 元旦
    (5, 1), (5, 2),    # 劳动节
    (10, 1), (10, 2), (10, 3),  # 国庆节
]


def make_trading_calendar(start: date, end: date) -> list[date]:
    """工作日（周一至周五）扣除固定节假日后形成交易日历。"""
    holidays = {(y, m, d) for (y, m, d) in _CNY_HOLIDAYS}
    days = pd.date_range(start, end, freq="B")
    out = []
    for day in days:
        y, m, d = day.year, day.month, day.day
        if (y, m, d) in holidays or (m, d) in _FIXED_HOLIDAYS:
            continue
        out.append(day.date())
    return out


def _contracts_for_product(prefix: str, months: list[int], start: date, end: date,
                           listing_lookback_days: int = 400,
                           start_year: int | None = None,
                           min_delivery: date | None = None) -> list[dict[str, Any]]:
    """枚举在 [start, end] 内会挂牌交易的合约（含跨年月份映射）。

    ``start_year`` 限定最早合约年份；``min_delivery`` 限定最早交割日。
    规格书 §6.5 以 RB1905/RB1910 初始化，故 RB 从 (2019, 5) 起生成，
    与真实接口 2018-05 起可获得的最早主力合约一致。
    """
    start = pd.Timestamp(start).date()
    end = pd.Timestamp(end).date()
    min_year = max(start.year, start_year or start.year)
    contracts = []
    for year in range(min_year, end.year + 2):
        for month in months:
            delivery = date(year, month, 10)  # 交割日约定为当月 10 日
            if min_delivery is not None and delivery < min_delivery:
                continue
            listing = pd.Timestamp(delivery) - pd.Timedelta(days=listing_lookback_days)
            if listing.date() <= end and delivery > start:
                contracts.append({
                    "prefix": prefix,
                    "year": year,
                    "month": month,
                    "delivery": delivery,
                    "listing": max(listing.date(), start),
                })
    contracts.sort(key=lambda c: c["delivery"])
    return contracts


def _symbol(prefix: str, year: int, month: int) -> str:
    return f"{prefix}{year % 100:02d}{month:02d}"


def _rank_weights_and_front_d(
    i0: int, i1: int, contracts: list[dict], dates: np.ndarray, own_delivery: date
) -> tuple[np.ndarray, np.ndarray]:
    """逐日计算每个合约的排名权重与当日前端合约距交割天数。

    rank 0（前端）：权重 1.0，但临近交割 25 天内线性衰减至 0；
    rank 1（次月）：权重 0.12 -> 1.0（前月交割前约 13 天反超，此时前月仍有数据）；
    rank >= 2（远月）：固定 0.05，保持非零以覆盖"非零合约 > 1"分支。

    Returns:
        (w_rank, front_d)：均为长度 i1-i0 的数组
    """
    w_rank = np.full(i1 - i0, np.nan)
    front_d = np.full(i1 - i0, np.nan)
    all_deliveries = np.array([c["delivery"] for c in contracts], dtype="datetime64[D]")
    all_listings = np.array([c["listing"] for c in contracts], dtype="datetime64[D]")
    own = np.datetime64(own_delivery)

    for k in range(i0, i1):
        t = dates[k]
        active = (all_listings <= t) & (all_deliveries > t)
        if not active.any():
            w_rank[k - i0] = 0.05
            front_d[k - i0] = np.nan
            continue
        active_deliveries = np.sort(all_deliveries[active])
        front = active_deliveries[0]
        fd = float((pd.Timestamp(front) - pd.Timestamp(t)).days)
        rank = int(np.searchsorted(active_deliveries, own))
        if rank == 0:
            # 前端合约：临近交割 25 天线性衰减至 0
            w = np.clip(fd / 25.0, 0.0, 1.0)
        elif rank == 1:
            # 次月合约：随前端临近交割升至 1.0（约交割前 13.3 天反超）
            w = 0.12 + 0.88 * np.clip(1.0 - fd / 25.0, 0.0, 1.0)
        else:
            w = 0.05
        w_rank[k - i0] = w
        front_d[k - i0] = fd
    return w_rank, front_d


def generate_contract_table(
    seed: int = 28,
    start: date | str = date(2018, 5, 2),
    end: date | str = date(2026, 6, 30),
) -> pd.DataFrame:
    """生成 RB/I/J 全部合约日线长表（确定性）。"""
    set_global_seed(seed)
    start = pd.Timestamp(start).date()
    end = pd.Timestamp(end).date()

    calendar = make_trading_calendar(start, end)
    n_days = len(calendar)
    dates = np.array(calendar, dtype="datetime64[D]")

    # ── 底层"现货"随机游走：驱动各品种全部合约价格 ──────────────────────
    z = np.random.default_rng(seed + 1)
    spot_ret = 0.0002 + 0.012 * z.standard_normal(n_days)
    rb_spot = 3600.0 * np.exp(np.cumsum(spot_ret))
    i_spot = 820.0 * np.exp(np.cumsum(0.0001 + 0.011 * z.standard_normal(n_days)))
    j_spot = 2100.0 * np.exp(np.cumsum(0.0001 + 0.011 * z.standard_normal(n_days)))

    rng = np.random.default_rng(seed + 2)

    rows: list[pd.DataFrame] = []
    for prefix, months in PRODUCT_MONTHS.items():
        # RB 初始化为 1905/1910（§6.5），从 (2019, 5) 起生成合约
        rb_start = prefix == "RB"
        contracts = _contracts_for_product(
            prefix, months, start, end,
            start_year=2019 if rb_start else None,
            min_delivery=date(2019, 5, 10) if rb_start else None,
        )
        # 规格书 §6.5：初始化日须同时有 RB1905 与 RB1910 成交量可用。
        # 挂牌日晚于日历起点的首两个 RB 合约强制从首日起有数据。
        if rb_start:
            for c in contracts[:2]:
                c["listing"] = start
        base = np.exp(rng.normal(np.log(120_000), 0.3, size=len(contracts)))
        for idx, c in enumerate(contracts):
            i0 = int(np.searchsorted(dates, np.datetime64(c["listing"])))
            i1 = int(np.searchsorted(dates, np.datetime64(c["delivery"])))
            if i1 - i0 < 20:
                continue  # 存续过短，跳过

            w_rank, front_d = _rank_weights_and_front_d(i0, i1, contracts, dates, c["delivery"])
            # 衰减只作用于前端合约自身（rank==0）；次月/远月不受前端衰减影响
            decay = np.where(np.isnan(front_d), 1.0, np.minimum(1.0, front_d / 25.0))
            w = w_rank * decay

            # 挂牌初期线性放量
            ramp = np.minimum(1.0, (np.arange(i1 - i0) + 1) / 20.0)

            vol_raw = base[idx] * w * ramp * np.exp(0.2 * rng.standard_normal(i1 - i0))
            volume = np.maximum(np.round(vol_raw), 0).astype("int64")

            # ── 价格：现货 × 远期温和升水 × 合约噪声 ────────────────────
            if prefix == "RB":
                spot = rb_spot[i0:i1]
            elif prefix == "I":
                spot = i_spot[i0:i1]
            else:
                spot = j_spot[i0:i1]
            d_arr = (pd.Timestamp(c["delivery"]) - pd.to_datetime(dates[i0:i1])).days.astype(float)
            basis = 0.06 * (d_arr / 365.0)
            eps = rng.normal(0.0, 0.004, size=i1 - i0)
            settle = np.maximum(spot * np.exp(basis + eps), 1.0)

            open_ = settle * np.exp(0.002 * rng.standard_normal(i1 - i0))
            hi_noise = np.abs(rng.standard_normal(i1 - i0))
            lo_noise = np.abs(rng.standard_normal(i1 - i0))
            high = np.maximum(open_, settle) * (1.0 + 0.003 * hi_noise)
            low = np.minimum(open_, settle) * (1.0 - 0.003 * lo_noise)
            close = settle * np.exp(0.001 * rng.standard_normal(i1 - i0))
            open_interest = (volume * (0.4 + 0.6 * rng.random(i1 - i0))).astype("int64")

            rows.append(pd.DataFrame({
                "date": dates[i0:i1],
                "symbol": _symbol(prefix, c["year"], c["month"]),
                "product": prefix,
                "contract_year": c["year"],
                "contract_month": c["month"],
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "settle": settle,
                "volume": volume,
                "open_interest": open_interest,
                "source": "synthetic",
            }))

    table = pd.concat(rows, ignore_index=True)
    table["date"] = pd.to_datetime(table["date"])

    # ── I/J 日历差异：主动随机缺失少量交易日（种子固定）──────────────────
    rng_drop = np.random.default_rng(seed + 3)
    drop_frac = {"RB": 0.0, "I": 0.015, "J": 0.02}
    for prefix, frac in drop_frac.items():
        if frac <= 0:
            continue
        mask = table["product"].to_numpy() == prefix
        drop_arr = rng_drop.random(len(table)) < frac
        drop_arr &= mask
        table = table[~drop_arr]

    # 缺失日直接删除对应行（不留 NaN 行，由 Phase 2 对齐逻辑前向填充）
    table = table.sort_values(["symbol", "date"]).reset_index(drop=True)
    return table


def save_fixture(
    out_path: Path | str,
    seed: int = 28,
    start: date | str = date(2018, 5, 2),
    end: date | str = date(2026, 6, 30),
) -> Path:
    """生成并保存合成数据 parquet + meta JSON，返回 parquet 路径。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = generate_contract_table(seed=seed, start=start, end=end)
    table.to_parquet(out, index=False)

    meta = {
        "generator": "rb_tcn.data.synthetic.generate_contract_table",
        "script": "scripts/make_fixtures.py",
        "seed": seed,
        "calendar_start": str(pd.Timestamp(start).date()),
        "calendar_end": str(pd.Timestamp(end).date()),
        "n_rows": int(len(table)),
        "n_symbols": int(table["symbol"].nunique()),
        "symbols_by_product": {p: int(n) for p, n in
                               table.groupby("product")["symbol"].nunique().items()},
        "source": "synthetic",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "columns": list(table.columns),
    }
    out.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
