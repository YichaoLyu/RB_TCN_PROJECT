"""评价指标测试（规格书 §14）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rb_tcn.evaluation.mincer_zarnowitz import mincer_zarnowitz
from rb_tcn.evaluation.regression_metrics import (coverage, mse, rankic,
                                                  rankicir)


class TestMSE:
    def test_basic(self):
        assert mse(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == 0.0
        assert mse(np.array([0.0, 0.0]), np.array([1.0, -1.0])) == 1.0

    def test_nan_pair_dropped(self):
        pred = np.array([1.0, np.nan, 3.0])
        target = np.array([1.0, 2.0, 3.0])
        assert mse(pred, target) == 0.0  # 仅保留第 0、2 对

    def test_length_mismatch(self):
        with pytest.raises(ValueError):
            mse(np.zeros(3), np.zeros(4))


class TestRankIC:
    def test_perfect_rank(self):
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        target = np.array([0.1, 0.4, 0.7, 1.0])
        assert rankic(pred, target) == pytest.approx(1.0)

    def test_anti_rank(self):
        pred = np.array([1.0, 2.0, 3.0])
        target = np.array([3.0, 2.0, 1.0])
        assert rankic(pred, target) == pytest.approx(-1.0)

    def test_constant_returns_nan(self):
        why: dict = {}
        assert np.isnan(rankic(np.ones(5), np.arange(5.0), why=why))
        assert "constant" in why["rankic"]

    def test_insufficient_samples(self):
        why: dict = {}
        assert np.isnan(rankic(np.array([1.0]), np.array([1.0]), why=why))
        assert "insufficient" in why["rankic"]


class TestRankICIR:
    def test_known_monthly(self):
        """手工构造：2 个月各 5 个样本，月内完全正相关 -> RankICIR 由月间均值/方差。"""
        dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07",
                                "2025-01-08", "2025-02-03", "2025-02-04", "2025-02-05",
                                "2025-02-06", "2025-02-07"])
        pred = np.arange(10.0)
        target = np.arange(10.0) + 0.5  # 每月内与 pred 完全共单调
        # 每月 rankic = 1.0 -> mean=1, std=0 -> 规范返回 NaN（恒等）并记录原因
        why: dict = {}
        assert np.isnan(rankicir(pred, target, dates, why=why))

    def test_monthly_detail_exposed(self):
        dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07",
                                "2025-01-08", "2025-02-03", "2025-02-04", "2025-02-05",
                                "2025-02-06", "2025-02-07"])
        pred = np.array([1, 2, 3, 4, 5, 1, 2, 3, 4, 5], dtype=float)
        target = np.array([1, 2, 3, 4, 5, 5, 4, 3, 2, 1], dtype=float)
        from rb_tcn.evaluation.regression_metrics import monthly_rankic_series
        ser = monthly_rankic_series(pred, target, dates)
        assert ser.index[0] == "2025-01"
        assert ser.loc["2025-01"] == pytest.approx(1.0)
        assert ser.loc["2025-02"] == pytest.approx(-1.0)
        # RankICIR = mean([1,-1]) / std([1,-1], ddof=1) = 0 / sqrt(2)
        assert rankicir(pred, target, dates) == pytest.approx(0.0, abs=1e-9)

    def test_min_samples_skips(self):
        dates = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06",
                                "2025-02-03", "2025-02-04"])
        pred = np.arange(5.0)
        target = np.arange(5.0)
        assert np.isnan(rankicir(pred, target, dates))  # 两月均不足 5 个样本


class TestCoverage:
    def test_all_covered(self):
        lower = np.array([-1.0, -1.0])
        upper = np.array([1.0, 1.0])
        target = np.array([0.0, 0.9])
        assert coverage(lower, upper, target) == 1.0

    def test_partial(self):
        lower = np.array([0.0, 0.0])
        upper = np.array([1.0, 1.0])
        target = np.array([0.5, 2.0])
        assert coverage(lower, upper, target) == 0.5

    def test_nan_target_excluded(self):
        lower = np.array([-1.0, -1.0])
        upper = np.array([1.0, 1.0])
        target = np.array([0.0, np.nan])
        assert coverage(lower, upper, target) == 1.0


class TestMincerZarnowitz:
    def test_known_coefficients(self):
        """realized = 1e-4 + 0.8 * pred + noise -> 恢复 alpha/beta。"""
        rng = np.random.default_rng(3)
        pred = np.abs(rng.standard_normal(500)) * 1e-3 + 1e-6
        realized = 1e-4 + 0.8 * pred + rng.standard_normal(500) * 1e-5
        mz = mincer_zarnowitz(realized, pred)
        assert mz.alpha == pytest.approx(1e-4, abs=5e-5)
        assert mz.beta == pytest.approx(0.8, abs=5e-2)
        assert mz.n_obs == 500

    def test_invalid_predictions_masked(self):
        pred = np.array([1e-4, np.nan, 2e-4, -1.0, 3e-4])
        realized = np.array([1e-4, 1e-4, 2e-4, 2e-4, 3e-4])
        mz = mincer_zarnowitz(realized, pred, variance_floor=1e-8)
        assert mz.n_obs == 3  # NaN 与 <=0 被剔除

    def test_too_few_observations(self):
        with pytest.raises(ValueError):
            mincer_zarnowitz(np.zeros(2), np.zeros(2))
