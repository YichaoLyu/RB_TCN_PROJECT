"""因子单元测试（规格书 §21.1 第 5、6 项）：公式、窗口边界、无未来数据。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rb_tcn.features.basis_momentum import basis_momentum
from rb_tcn.features.intraday_range import intraday_range
from rb_tcn.features.momentum import momentum
from rb_tcn.features.pipeline import FEATURE_COLUMNS, build_features
from rb_tcn.features.term_structure import term_structure
from rb_tcn.features.virtual_margin import (
    virtual_steel_margin,
    virtual_steel_margin_adj,
)
from rb_tcn.features.volatility import volatility


def _price_series(n: int = 50, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.01, n)
    price = 3000 * np.exp(np.cumsum(rets))
    return pd.Series(price)


# ── §7.1 动量 ─────────────────────────────────────────────────────────
class TestMomentum:
    def test_formula(self):
        p = _price_series(30)
        m = momentum(p, 5)
        expected = np.log(p.to_numpy()[5:] / p.to_numpy()[:-5])
        np.testing.assert_allclose(m.to_numpy()[5:], expected, rtol=1e-12)
        # shift 前值 NaN 处（位置 0-4）动量未定义
        assert pd.isna(momentum(p, 20).iloc[:19]).all()

    def test_name_and_validation(self):
        assert momentum(pd.Series([1.0, 2.0]), 5).name == "momentum_5"
        assert momentum(pd.Series([1.0, 2.0]), 5, name="x").name == "x"
        with pytest.raises(ValueError):
            momentum(pd.Series([1.0, 2.0]), 0)

    def test_no_future(self):
        p = _price_series(30)
        m = momentum(p, 5)
        # t 日动量只依赖 <= t 的价格
        np.testing.assert_allclose(
            m.to_numpy()[10], np.log(p.iloc[10] / p.iloc[5]), rtol=1e-12)


# ── §7.2 波动率 ───────────────────────────────────────────────────────
class TestVolatility:
    def test_formula(self):
        p = _price_series(50)
        v = volatility(p, 5, ddof=1)
        r = np.log(p.to_numpy()[1:] / p.to_numpy()[:-1])
        for t in (5, 20, 49):
            expected = np.std(r[t - 5: t], ddof=1)
            np.testing.assert_allclose(v.to_numpy()[t], expected, rtol=1e-10)

    def test_window_boundary(self):
        p = _price_series(30)
        v = volatility(p, 5)
        # 前 5 个收益不完整 -> NaN（第一个收益本身在 t=1 才出现）
        assert pd.isna(v.iloc[0])
        assert pd.notna(v.iloc[5])

    def test_nan_in_window_yields_nan(self):
        p = _price_series(30)
        p.iloc[7] = np.nan
        v = volatility(p, 5)
        # r7 与 r8 均为 NaN（log 用到 P7）-> 污染 t=7..12 的窗口（r[t-4..t]）
        assert pd.isna(v.iloc[8])
        assert pd.isna(v.iloc[12])
        # t=13 窗口 r[9..13] 不含 r7/r8 -> 正常
        assert pd.notna(v.iloc[13])

    def test_ddof1_vs_numpy(self):
        p = _price_series(20)
        r = np.log(p.to_numpy()[1:] / p.to_numpy()[:-1])
        v = volatility(p, 10, ddof=1)
        np.testing.assert_allclose(v.iloc[10], np.std(r[0:10], ddof=1), rtol=1e-10)

    def test_bad_args(self):
        with pytest.raises(ValueError):
            volatility(pd.Series([1.0]), 0)
        with pytest.raises(ValueError):
            volatility(pd.Series([1.0]), 5, ddof=-1)


# ── §7.3 期限结构 ─────────────────────────────────────────────────────
class TestTermStructure:
    def test_formula(self):
        main = pd.Series([3000.0, 3100.0])
        far = pd.Series([3100.0, 3200.0])
        gap = pd.Series([4, 4])
        ts = term_structure(main, far, gap)
        expected = np.log(np.array([3100.0, 3200.0]) / np.array([3000.0, 3100.0])) / 4
        np.testing.assert_allclose(ts.to_numpy(), expected, rtol=1e-12)

    def test_uses_unadjusted_prices(self):
        # 规格书 §7.3：不复权结算价
        main = pd.Series([3000.0, 3000.0])
        far = pd.Series([3300.0, 3300.0])
        gap = pd.Series([3, 3])
        ts = term_structure(main, far, gap)
        np.testing.assert_allclose(ts.to_numpy(), np.log(1.1) / 3, rtol=1e-12)

    def test_missing_yields_nan_and_bad_gap_raises(self):
        ts = term_structure(
            pd.Series([3000.0, np.nan]), pd.Series([3100.0, 3200.0]),
            pd.Series([4, 4]))
        assert pd.isna(ts.iloc[1])
        with pytest.raises(ValueError):
            term_structure(pd.Series([1.0]), pd.Series([2.0]), pd.Series([0]))


# ── §7.4 基差动量 ─────────────────────────────────────────────────────
class TestBasisMomentum:
    def test_formula(self):
        main_r = pd.Series([0.01, 0.02, 0.03])
        far_r = pd.Series([0.015, 0.025, 0.035])
        gap = pd.Series([4, 4, 4])
        bm = basis_momentum(main_r, far_r, gap)
        expected = (far_r - main_r) / 4
        np.testing.assert_allclose(bm.to_numpy(), expected.to_numpy(), rtol=1e-12)

    def test_uses_5d_returns_from_continuous_table(self):
        # 输入即连续合约表的 rb_main_log_return_5d / rb_far_log_return_5d
        bm = basis_momentum(
            pd.Series([0.01]), pd.Series([0.03]), pd.Series([3]))
        np.testing.assert_allclose(bm.to_numpy(), [0.02 / 3], rtol=1e-12)


# ── §7.5 / §7.6 虚拟钢厂利润 ──────────────────────────────────────────
class TestVirtualMargin:
    def test_margin_formula(self):
        m = virtual_steel_margin(
            pd.Series([3000.0]), pd.Series([500.0]), pd.Series([1000.0]))
        expected = 3000.0 - 1.6 * 500.0 - 0.5 * 1000.0
        assert m.iloc[0] == pytest.approx(expected)

    def test_adj_needs_120_obs(self):
        margin = pd.Series(np.linspace(100.0, 200.0, 130))
        adj = virtual_steel_margin_adj(margin, window=120, min_obs=120)
        assert pd.isna(adj.iloc[:119]).all()
        assert pd.notna(adj.iloc[119:]).all()

    def test_adj_formula(self):
        margin = pd.Series(np.linspace(100.0, 200.0, 130))
        adj = virtual_steel_margin_adj(margin, window=120, min_obs=120)
        expected = margin.iloc[129] / margin.iloc[10:130].std(ddof=1)
        np.testing.assert_allclose(adj.iloc[129], expected, rtol=1e-10)

    def test_adj_no_future(self):
        """§21.1 第 6 项：120 日利润调整不使用未来数据。"""
        margin = pd.Series(np.linspace(100.0, 200.0, 130))
        adj = virtual_steel_margin_adj(margin, window=120, min_obs=120)
        for t in (119, 125, 129):
            expected = margin.iloc[t] / margin.iloc[t - 119: t + 1].std(ddof=1)
            np.testing.assert_allclose(adj.iloc[t], expected, rtol=1e-10)

    def test_adj_std_floor(self):
        """分母低于 std_floor 时输出 NaN 并记录异常（不直接除零）。"""
        # 前 120 日利润恒定 -> 首个 120 日窗口标准差为 0 < floor
        margin = pd.Series(np.concatenate([
            np.full(120, 300.0),
            np.full(10, 400.0),   # 第 120 日起跳变
        ]))
        adj = virtual_steel_margin_adj(
            margin, window=120, min_obs=120, std_floor=1e-3)
        # t=119 窗口 [0..119] 全 300.0 -> std=0 -> NaN
        assert pd.isna(adj.iloc[119])
        # t=120 窗口 [1..120] 含 400 -> 标准差远高于 floor
        assert pd.notna(adj.iloc[120])
        # 完全平稳序列整段输出 NaN
        adj2 = virtual_steel_margin_adj(
            pd.Series(np.full(200, 300.0)), window=120, min_obs=120, std_floor=1e-3)
        assert adj2.isna().all()

    def test_missing_input_yields_nan(self):
        margin = pd.Series(np.linspace(100.0, 200.0, 130))
        margin.iloc[128] = np.nan
        adj = virtual_steel_margin_adj(margin, window=120, min_obs=120)
        # t=119 窗口 [0..119] 不含 128 -> 正常；t=128 窗口 [9..128] 含 128 -> NaN
        assert pd.notna(adj.iloc[119])
        assert pd.isna(adj.iloc[128])
        assert pd.notna(adj.iloc[127])

    def test_name_and_validation(self):
        assert virtual_steel_margin_adj(pd.Series(np.ones(200))).name == "virtual_steel_margin_adj"
        with pytest.raises(ValueError):
            virtual_steel_margin_adj(pd.Series(np.ones(200)), window=0)


# ── §7.7 日内振幅 ─────────────────────────────────────────────────────
class TestIntradayRange:
    def test_formula(self):
        ir = intraday_range(pd.Series([3100.0]), pd.Series([3000.0]))
        assert ir.iloc[0] == pytest.approx(np.log(3100.0 / 3000.0))

    def test_missing_or_invalid(self):
        ir = intraday_range(
            pd.Series([3100.0, np.nan, 0.0, 3000.0]),
            pd.Series([3000.0, 3000.0, 3000.0, 3100.0]))
        # row2 high=NaN, row3 high=0（非正）, row4 high<low
        assert pd.isna(ir.iloc[1])
        assert pd.isna(ir.iloc[2])
        assert pd.isna(ir.iloc[3])

    def test_uses_raw_main_high_low(self):
        ir = intraday_range(pd.Series([3100.0]), pd.Series([3000.0]))
        assert ir.iloc[0] > 0


# ── §7.8 特征流水线 ───────────────────────────────────────────────────
def _continuous_like(n: int = 250) -> pd.DataFrame:
    """最小连续合约表（含 §6.7 必要列），供流水线测试。"""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2020-01-02", periods=n)
    adj = 3000 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    raw = adj / np.linspace(1.0, 1.05, n)          # 复权因子略增
    far = raw * (1 + 0.01 * np.sin(np.arange(n) / 10.0))
    main_r5 = np.log(adj / np.roll(adj, 5))[5:]
    far_r5 = np.log(far / np.roll(far, 5))[5:]
    return pd.DataFrame({
        "date": dates,
        "rb_main_settle_adj": adj,
        "rb_main_settle_raw": raw,
        "rb_far_settle_raw": far,
        "rb_main_high_raw": raw * 1.01,
        "rb_main_low_raw": raw * 0.99,
        "rb_main_log_return_5d": np.concatenate([np.full(5, np.nan), main_r5]),
        "rb_far_log_return_5d": np.concatenate([np.full(5, np.nan), far_r5]),
        "month_gap": np.full(n, 4),
        "i_matched_settle_raw": np.full(n, 500.0),
        "j_matched_settle_raw": np.full(n, 1000.0),
    })


class TestFeaturePipeline:
    def test_all_features_columns_present(self):
        out = build_features(_continuous_like(200))
        assert set(FEATURE_COLUMNS) <= set(out.columns)

    def test_required_columns_missing_raises(self):
        with pytest.raises(KeyError):
            build_features(_continuous_like(200).drop(columns=["month_gap"]))

    def test_momentum_matches_manual(self):
        df = _continuous_like(200)
        out = build_features(df)
        for t in (30, 100):
            expected = np.log(df["rb_main_settle_adj"].iloc[t]
                              / df["rb_main_settle_adj"].iloc[t - 5])
            np.testing.assert_allclose(out["momentum_5"].iloc[t], expected, rtol=1e-12)

    def test_pipeline_factor_no_future(self):
        """流水线因子在 t 日只依赖 t 及以前的数据（用未来值扰动验证）。"""
        df = _continuous_like(200)
        base = build_features(df)
        df2 = df.copy()
        # 扰动 t=100 的未来价格（t+10 起）不应影响 t<=100 的动量/波动率/期限结构
        df2.loc[df2.index[110:], "rb_main_settle_adj"] *= 1.5
        df2.loc[df2.index[110:], "rb_far_settle_raw"] *= 1.5
        out2 = build_features(df2)
        for col in ["momentum_5", "momentum_20", "volatility_5", "volatility_20",
                    "term_structure", "basis_momentum"]:
            np.testing.assert_allclose(
                out2[col].to_numpy()[:110], base[col].to_numpy()[:110],
                rtol=1e-12, err_msg=f"column {col} leaks future data")
