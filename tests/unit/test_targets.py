"""标签单元测试（规格书 §21.1 第 7 项）：五日标签对齐、尾部删除、方差下限。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rb_tcn.targets.five_day import (
    TARGET_COLUMNS,
    build_targets,
    drop_target_tail,
)


def _prices(n: int = 40, seed: int = 11) -> pd.Series:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.008, n)
    idx = pd.date_range("2020-01-02", periods=n, freq="B")
    return pd.Series(3000 * np.exp(np.cumsum(rets)), index=idx)


class TestBuildTargets:
    def test_forward_return_formula(self):
        """y_return_5d(t) = log(P_{t+5}^adj / P_t^adj)。"""
        p = _prices(30)
        t = build_targets(p, return_horizon=5)
        for i in (0, 5, 20):
            expected = np.log(p.iloc[i + 5] / p.iloc[i])
            np.testing.assert_allclose(t["y_return_5d"].iloc[i], expected, rtol=1e-12)

    def test_realized_variance_formula(self):
        """realized_var_5d(t) = Σ r_{t+k}², k=1..5。"""
        p = _prices(40)
        t = build_targets(p, return_horizon=5)
        r = np.log(p.to_numpy()[1:] / p.to_numpy()[:-1])
        for i in (0, 3, 30):
            expected = sum(r[i: i + 5] ** 2)
            np.testing.assert_allclose(t["realized_var_5d"].iloc[i], expected, rtol=1e-12)

    def test_log_var_floor(self):
        """y_log_var = log(max(realized, floor))；realized < floor 时用 floor。"""
        p = pd.Series([100.0] * 20)  # 无波动 -> realized=0
        t = build_targets(p, return_horizon=5, variance_floor=1e-8)
        assert (t["realized_var_5d"].iloc[:15] == 0).all()
        np.testing.assert_allclose(t["y_log_var_5d"].iloc[:15], np.log(1e-8))

    def test_tail_nan_alignment(self):
        """最后 H 行标签恒 NaN；第 n-H-1 行有效。"""
        p = _prices(30)
        t = build_targets(p, return_horizon=5)
        assert t[["y_return_5d", "realized_var_5d", "y_log_var_5d"]].iloc[-5:].isna().all().all()
        assert t["y_return_5d"].iloc[-6] == t["y_return_5d"].iloc[-6]
        # 30 行中有效样本 = 30 - 5（return tail） - 0（首日有前值）= 25
        assert int(t["y_return_5d"].notna().sum()) == 25

    def test_nan_price_yields_nan_window(self):
        p = _prices(30)
        p.iloc[10] = np.nan  # r9 缺失 -> 影响窗口 5..14
        t = build_targets(p, return_horizon=5)
        assert pd.isna(t["realized_var_5d"].iloc[5])
        assert pd.notna(t["realized_var_5d"].iloc[15])
        assert pd.isna(t["y_log_var_5d"].iloc[5])  # 缺失不被 floor 掩盖

    def test_variance_floor_only_applies_to_finite(self):
        p = _prices(30)
        t = build_targets(p, return_horizon=5)
        # 有效 realized 均 > 0，y_log_var 不与 log(floor) 相等
        valid = t.loc[t["realized_var_5d"].notna(), "y_log_var_5d"]
        assert (valid > np.log(1e-8)).all()

    def test_columns_and_index(self):
        p = _prices(20)
        t = build_targets(p)
        assert list(t.columns) == TARGET_COLUMNS
        assert (t.index == p.index).all()

    def test_bad_args(self):
        with pytest.raises(ValueError):
            build_targets(_prices(10), return_horizon=0)
        with pytest.raises(ValueError):
            build_targets(_prices(10), variance_floor=0.0)


class TestDropTargetTail:
    def test_drops_last_h(self):
        df = pd.DataFrame({"date": pd.date_range("2020-01-02", periods=20, freq="B"),
                           "x": np.arange(20.0)})
        out = drop_target_tail(df, return_horizon=5, log=False)
        assert len(out) == 15
        assert list(out["date"])[:5] == list(df["date"])[:5]
        assert out["date"].iloc[-1] == df["date"].iloc[14]

    def test_chained_usage(self):
        p = _prices(30)
        t = build_targets(p)
        out = drop_target_tail(t, return_horizon=5, log=False)
        assert len(out) == 25
        assert out["y_return_5d"].notna().all()
        assert out["y_log_var_5d"].notna().all()
