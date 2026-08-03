"""回测单元测试（规格书 §21.1 第 14、15 条）。

覆盖：
- 仓位延迟一日生效（t 日信号最早 t+1 生效，§21.1 第 14 条）。
- 五日调仓非重叠、无未来函数（§21.1 第 15 条）：
  * 每周期只用信号日的 mu/var，绝不混入周期内后续信息；
  * 通过"扰动未来预测不影响当前持仓周期收益"验证因果性。
- 仓位钳制在 [-cap, cap]、var 触底置零。
- 绩效公式（年化/回撤/夏普）与手工计算对照。
- 无效预测处理与错误路径。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rb_tcn.backtest import (BacktestResult, annualized_return,  # noqa: E402
                             build_signals, combine_ab, compute_position,
                             make_comparison, max_drawdown, run_backtest,
                             sharpe_ratio)
from rb_tcn.constants import VARIANCE_FLOOR  # noqa: E402

PRED_COLS = ["date", "split", "model_name", "seed", "mu", "log_var", "var",
             "sigma", "y_return_5d", "realized_var_5d", "y_log_var_5d"]


def make_prediction(n: int = 60, *, mu: float = 0.01, var: float = 1e-4,
                    start: str = "2025-07-01", seed: int = 28,
                    name: str = "m") -> pd.DataFrame:
    """构造 §16.2 schema 的预测表（连续交易日序列）。"""
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame({
        "date": dates, "split": "test", "model_name": name, "seed": seed,
        "mu": np.full(n, mu), "log_var": np.full(n, np.log(var)),
        "var": np.full(n, var), "sigma": np.full(n, np.sqrt(var)),
        "y_return_5d": np.zeros(n), "realized_var_5d": np.full(n, 1e-3),
        "y_log_var_5d": np.full(n, np.log(1e-3)),
    })[PRED_COLS]


def make_price(n: int = 60, *, start: str = "2025-07-01") -> pd.DataFrame:
    """连续合约表：几何随机游走复权结算价。"""
    dates = pd.bdate_range(start, periods=n)
    rng = np.random.default_rng(7)
    price = 4000.0 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    return pd.DataFrame({"date": dates, "rb_main_settle_adj": price})


class TestComputePosition:
    """§17.2 目标仓位公式与钳制。"""

    def test_formula(self):
        p, why = compute_position(0.02, 1e-4)
        assert p == pytest.approx(2.0)
        assert why is None

    def test_clip_upper_lower(self):
        p, _ = compute_position(0.05, 1e-4, position_cap=2.0)
        assert p == pytest.approx(2.0)
        p, _ = compute_position(-0.05, 1e-4, position_cap=2.0)
        assert p == pytest.approx(-2.0)

    def test_var_at_floor_zeros(self):
        p, why = compute_position(0.01, VARIANCE_FLOOR)
        assert p == 0.0
        assert why is not None

    def test_nan_invalid(self):
        p, why = compute_position(np.nan, 1e-4)
        assert p == 0.0
        assert why is not None
        p, why = compute_position(0.01, np.inf)
        assert p == 0.0
        assert why is not None

    def test_vectorized(self):
        mu = np.array([0.02, 0.0, np.nan, -0.05])
        var = np.array([1e-4, 1e-4, 1e-4, 1e-4])
        p, why = compute_position(mu, var)
        assert np.allclose(p, [2.0, 0.0, 0.0, -2.0])
        assert why[0] is None and why[2] is not None


class TestSignals:
    """§21.1 第 14 条：仓位延迟一日生效；五日调仓非重叠（§17.2）。"""

    def test_position_lags_one_day(self):
        """t=0 的预测在 t=1 才生效（execution_lag=1）。"""
        n = 12
        dates = pd.bdate_range("2025-07-01", periods=n)
        mu = np.zeros(n)
        var = np.ones(n) * 1e-4
        # 首日大信号，其余为零
        mu[0] = 0.02
        pred = make_prediction(n, mu=0.0, var=1e-4)
        pred["mu"] = mu
        sig = build_signals(pred, start_date=str(dates[0].date()),
                            end_date=str(dates[-1].date()),
                            rebalance_every=5, position_cap=2.0)
        pos = sig.signals["position"].to_numpy()
        assert pos[0] == pytest.approx(0.0)   # 信号生成日不生效
        assert pos[1] == pytest.approx(2.0)   # t+1 生效

    def test_non_overlapping_five_day_cycles(self):
        n = 26
        pred = make_prediction(n, mu=0.01, var=1e-4)
        dates = pred["date"]
        sig = build_signals(pred, start_date=str(pred["date"].iloc[0].date()),
                            end_date=str(pred["date"].iloc[-1].date()),
                            rebalance_every=5)
        reb = sig.rebalances
        # 周期起点为信号日+1（index 1, 6, 11, 16, 21），共 5 个周期
        assert len(reb) == 5
        starts = pd.to_datetime(reb["date"])
        assert starts.is_monotonic_increasing
        # 相邻周期起点相隔恰好 5 个交易日（非重叠，§21.1 第 15 条）
        gaps = [np.busday_count(prev.date(), cur.date())
                for prev, cur in zip(starts, starts.shift(-1).dropna())]
        assert gaps == [5, 5, 5, 5]

    def test_invalid_prediction_zero_position(self):
        n = 12
        pred = make_prediction(n, mu=0.01, var=1e-4)
        pred.loc[0, "mu"] = np.nan
        dates = pred["date"]
        sig = build_signals(pred, start_date=str(pred["date"].iloc[0].date()),
                            end_date=str(pred["date"].iloc[-1].date()),
                            rebalance_every=5)
        # 周期 0 无效 -> 生效日仓位 0
        assert sig.signals["position"].iloc[0:1].sum() == 0.0
        assert sig.stats["n_invalid_cycles"] == 1
        assert sig.rebalances["position"].iloc[0] == 0.0
        assert sig.rebalances["reason"].iloc[0] is not None

    def test_requires_full_prediction_coverage(self):
        pred = make_prediction(10, mu=0.01, var=1e-4)
        # 区间超过预测范围 -> 报错
        with pytest.raises(ValueError):
            build_signals(pred, start_date="2025-07-01",
                          end_date="2025-08-30", rebalance_every=5)

    def test_bad_args(self):
        pred = make_prediction(10)
        with pytest.raises(ValueError):
            build_signals(pred, start_date="2025-07-01",
                          end_date="2025-07-15", rebalance_every=0)
        with pytest.raises(ValueError):
            build_signals(pred, start_date="2025-07-01",
                          end_date="2025-07-15", position_cap=0.0)


class TestBacktestEngine:
    """§21.1 第 15 条：回测无未来函数。"""

    def test_daily_returns_formula(self):
        n = 20
        pred = make_prediction(n, mu=0.0, var=1e-4)  # 恒零仓位
        price = make_price(n)
        res = run_backtest(pred, price, model_name="t",
                           start_date=str(pred["date"].iloc[0].date()),
                           end_date=str(pred["date"].iloc[-1].date()))
        # 恒零仓位 -> 策略收益全 0，equity=1
        assert np.allclose(res.daily["strategy_return"], 0.0)
        assert np.allclose(res.daily["equity"], 1.0)
        # 资产收益 = log(P_t/P_{t-1})，首日为 0
        p = price["rb_main_settle_adj"].to_numpy()
        expected = np.concatenate([[0.0], np.log(p[1:] / p[:-1])])
        assert np.allclose(res.daily["asset_return"], expected)

    def test_no_lookahead_perturb_future(self):
        """扰动未来信号不影响当前持仓周期收益（无未来函数核心验证）。

        策略收益 = position_{d-1} * asset_return_d，position 只依赖
        周期首个信号日的 mu/var。把周期中间日子的预测改成相反方向，
        已生成信号的周期不应受影响。
        """
        n = 12
        pred = make_prediction(n, mu=0.02, var=1e-4)  # 正向信号 -> +2
        price = make_price(n)
        # 参考结果：周期 1 生效（day 1..5 仓位 +2）
        res = run_backtest(pred, price, model_name="t",
                           start_date=str(pred["date"].iloc[0].date()),
                           end_date=str(pred["date"].iloc[-1].date()))
        ref_pos = res.daily["position"].to_numpy().copy()
        ref_ret = res.daily["strategy_return"].to_numpy().copy()

        # 扰动 day 1..4（周期 1 持仓期内）的 mu 为负方向
        pred2 = pred.copy()
        pred2.loc[1:4, "mu"] = -0.05
        res2 = run_backtest(pred2, price, model_name="t",
                            start_date=str(pred2["date"].iloc[0].date()),
                            end_date=str(pred2["date"].iloc[-1].date()))
        # 周期 1（day 1..5）仓位与收益完全不变
        assert np.allclose(res2.daily["position"].to_numpy(), ref_pos)
        assert np.allclose(res2.daily["strategy_return"].to_numpy(), ref_ret)

    def test_position_capped(self):
        n = 12
        pred = make_prediction(n, mu=0.5, var=1e-4)  # mu/var=5000 -> 必须钳制
        price = make_price(n)
        res = run_backtest(pred, price, model_name="t",
                           start_date=str(pred["date"].iloc[0].date()),
                           end_date=str(pred["date"].iloc[-1].date()),
                           position_cap=2.0)
        pos = res.daily["position"].to_numpy()
        assert np.abs(pos).max() <= 2.0 + 1e-12
        assert res.stats["position_cap_ratio"] > 0.5

    def test_variance_floor_ratio_counts_var_not_position(self):
        """§17.6 触底比例统计预测方差（var<=floor）而非仓位（position<=floor）。

        混合 var=1e-4 与 var=floor（仓位被置零）的周期，验证
        variance_floor_ratio 等于 var<=floor 的占比，且不再被仓位覆盖。
        """
        n = 12
        pred = make_prediction(n, mu=0.02, var=1e-4)
        # 前半 var 高于 floor、后半 var 恰好等于 floor（仓位 0）
        pred.loc[6:, "var"] = VARIANCE_FLOOR
        pred.loc[6:, "log_var"] = np.log(VARIANCE_FLOOR)
        price = make_price(n)
        res = run_backtest(pred, price, model_name="t",
                           start_date=str(pred["date"].iloc[0].date()),
                           end_date=str(pred["date"].iloc[-1].date()))
        expected = float(np.mean(
            pred["var"].to_numpy() <= VARIANCE_FLOOR))
        assert res.stats["variance_floor_ratio"] == pytest.approx(expected)
        assert res.stats["position_floor_ratio"] == pytest.approx(expected)

    def test_equity_is_cumulative(self):
        n = 15
        pred = make_prediction(n, mu=0.01, var=1e-4)
        price = make_price(n)
        res = run_backtest(pred, price, model_name="t",
                           start_date=str(pred["date"].iloc[0].date()),
                           end_date=str(pred["date"].iloc[-1].date()))
        strat = res.daily["strategy_return"].to_numpy()
        equity = res.daily["equity"].to_numpy()
        assert np.allclose(equity, np.exp(np.cumsum(np.concatenate([[0.0], strat[1:]]))))

    def test_costs_deducted_on_rebalance(self):
        n = 12
        pred = make_prediction(n, mu=0.02, var=1e-4)
        price = make_price(n)
        res = run_backtest(pred, price, model_name="t",
                           start_date=str(pred["date"].iloc[0].date()),
                           end_date=str(pred["date"].iloc[-1].date()),
                           transaction_cost_bps=10.0, slippage_bps=5.0)
        # 每周期（含首次建仓）按双边 15bps 计一次成本
        total = res.stats["n_rebalances"] * 15.0
        assert res.stats["total_cost_bps"] == pytest.approx(total)
        assert res.stats["total_cost_bps"] > 0.0

    def test_requires_price_coverage(self):
        pred = make_prediction(10)
        price = make_price(3)  # 覆盖不足
        with pytest.raises(ValueError):
            run_backtest(pred, price, model_name="t",
                         start_date=str(pred["date"].iloc[0].date()),
                         end_date=str(pred["date"].iloc[-1].date()))


class TestCombineAB:
    """§17.5：A/B 组合的 mu/var 来源。"""

    def test_combine(self):
        mu = make_prediction(6, mu=0.02, var=np.nan)
        var = make_prediction(6, mu=np.nan, var=1e-4)
        out = combine_ab(mu, var, model_name="(0A,0B)")
        assert out["mu"].iloc[0] == pytest.approx(0.02)
        assert out["var"].iloc[0] == pytest.approx(1e-4)
        assert out["model_name"].iloc[0] == "(0A,0B)"

    def test_misaligned_rejected(self):
        mu = make_prediction(6)
        var = make_prediction(5)
        with pytest.raises(ValueError):
            combine_ab(mu, var)


class TestPerformance:
    """§17.4：绩效指标公式。"""

    def test_annualized_return(self):
        r = np.full(252, 0.0005)  # 日 0.05%
        v = annualized_return(r, annualization_days=252)
        assert v == pytest.approx(np.exp(0.0005 * 252) - 1)

    def test_max_drawdown_negative(self):
        dd = np.array([0.0, -0.1, -0.2, -0.05, -0.3])
        assert max_drawdown(dd) == pytest.approx(-0.3)

    def test_sharpe(self):
        rng = np.random.default_rng(3)
        r = rng.normal(0.0002, 0.01, 252)
        v = sharpe_ratio(r, annualization_days=252)
        manual = r.mean() / r.std(ddof=1) * np.sqrt(252)
        assert v == pytest.approx(manual)

    def test_insufficient_samples(self):
        assert np.isnan(annualized_return(np.array([0.01])))
        assert np.isnan(sharpe_ratio(np.array([0.01, 0.01, 0.01])))  # std=0

    def test_make_comparison(self):
        r1 = make_prediction(12)
        p1 = make_price(12)
        res = run_backtest(r1, p1, model_name="A",
                           start_date=str(r1["date"].iloc[0].date()),
                           end_date=str(r1["date"].iloc[-1].date()))
        df = make_comparison({"A": res})
        assert list(df.columns)[:4] == ["model", "annualized_return",
                                        "max_drawdown", "sharpe_ratio"]
        assert df["model"].tolist() == ["A"]


class TestEndToEndDeterminism:
    """同一输入两次回测结果逐位一致（可复现性）。"""

    def test_deterministic(self):
        pred = make_prediction(30, mu=0.005, var=2e-4)
        price = make_price(30)
        a = run_backtest(pred, price, model_name="d",
                         start_date=str(pred["date"].iloc[0].date()),
                         end_date=str(pred["date"].iloc[-1].date()))
        b = run_backtest(pred, price, model_name="d",
                         start_date=str(pred["date"].iloc[0].date()),
                         end_date=str(pred["date"].iloc[-1].date()))
        pd.testing.assert_frame_equal(a.daily, b.daily)
