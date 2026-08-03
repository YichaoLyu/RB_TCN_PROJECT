"""Phase 5 单元测试（规格书 §21.1 第 11、12 条 + 搜参/选参/集成流程）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rb_tcn.constants import VARIANCE_FLOOR
from rb_tcn.models import DualHeadTCN
from rb_tcn.models.ensemble import PREDICTION_COLUMNS, build_1c, build_2e
from rb_tcn.training.optuna_runner import (build_scaled_bundles, is_oom,
                                           log_var_prior_from_table,
                                           scaled_sample_counts, trials_table)

COLS = PREDICTION_COLUMNS


def _frame(mu_val, var_val, n=12, model_name="m", seed=28):
    dates = pd.to_datetime(pd.date_range("2025-01-01", periods=n, freq="D"))
    mu = np.full(n, mu_val) if mu_val is not None else np.full(n, np.nan)
    var = np.full(n, var_val) if var_val is not None else np.full(n, np.nan)
    return pd.DataFrame({
        "date": dates, "split": ["test"] * n, "model_name": model_name,
        "seed": seed, "mu": mu,
        "log_var": np.log(np.maximum(var, 1e-12)) if var_val is not None else np.full(n, np.nan),
        "var": var, "sigma": np.sqrt(np.maximum(var, 0.0)) if var_val is not None else np.full(n, np.nan),
        "y_return_5d": np.zeros(n), "realized_var_5d": np.full(n, 1e-3),
        "y_log_var_5d": np.full(n, -6.9),
    })[COLS]


class TestEnsemble1C:
    """§21.1 第 11 条：1C 在方差水平平均（禁止直接平均 log_var）。"""

    def test_mu_and_var_arithmetic_mean(self):
        a1, a2, a3 = _frame(0.01, 4e-4), _frame(0.03, 4e-4), _frame(-0.01, 4e-4)
        b1, b2, b3 = _frame(None, 1e-4), _frame(None, 2e-4), _frame(None, 3e-4)
        out = build_1c([a1, a2, a3], [b1, b2, b3])
        assert out["mu"].iloc[0] == pytest.approx(0.01)
        assert out["var"].iloc[0] == pytest.approx(2e-4)
        # log_var 由平均后的 var 重算，而非 log_var 的平均
        assert out["log_var"].iloc[0] == pytest.approx(np.log(2e-4))
        assert out["model_name"].iloc[0] == "model_1C"
        assert out["seed"].isna().all()

    def test_log_var_mean_differs(self):
        """反例：平均 log_var 不等于 log(平均 var)，必须用 var 平均。"""
        a1, a2, a3 = _frame(0.0, 1e-4), _frame(0.0, 1e-4), _frame(0.0, 1e-4)
        b1, b2, b3 = _frame(None, 1e-6), _frame(None, 1e-4), _frame(None, 1e-2)
        out = build_1c([a1, a2, a3], [b1, b2, b3])
        mean_var = (1e-6 + 1e-4 + 1e-2) / 3
        mean_log_var = (np.log(1e-6) + np.log(1e-4) + np.log(1e-2)) / 3
        assert out["var"].iloc[0] == pytest.approx(mean_var)
        assert out["log_var"].iloc[0] == pytest.approx(np.log(mean_var))
        assert out["log_var"].iloc[0] != pytest.approx(mean_log_var)

    def test_misaligned_members_rejected(self):
        a1 = _frame(0.01, 4e-4)
        a2 = _frame(0.02, 4e-4, n=11)  # 行数不同
        a3 = _frame(-0.01, 4e-4)
        b1, b2, b3 = _frame(None, 1e-4), _frame(None, 2e-4), _frame(None, 3e-4)
        with pytest.raises(ValueError):
            build_1c([a1, a2, a3], [b1, b2, b3])


class TestEnsemble2E:
    """§21.1 第 12 条：2E 总方差公式 var = max(mean(mu^2+var) - mu_E^2, floor)。"""

    def test_total_variance_formula(self):
        members = [_frame(0.02, 1e-4), _frame(0.04, 1e-4), _frame(0.0, 1e-4)]
        out = build_2e(members)
        mu_e = (0.02 + 0.04 + 0.0) / 3
        second = ((0.02 ** 2 + 1e-4) + (0.04 ** 2 + 1e-4) + (0.0 ** 2 + 1e-4)) / 3
        assert out["mu"].iloc[0] == pytest.approx(mu_e)
        assert out["var"].iloc[0] == pytest.approx(second - mu_e ** 2)
        # var 包含成员 mu 的离散度（跨模型不确定性）
        naive_var_mean = np.mean([1e-4, 1e-4, 1e-4])
        assert out["var"].iloc[0] > naive_var_mean

    def test_variance_floor_applied(self):
        members = [_frame(0.01, 1e-8), _frame(0.01, 1e-8), _frame(0.01, 1e-8)]
        out = build_2e(members)
        assert out["var"].iloc[0] == pytest.approx(max(VARIANCE_FLOOR, 1e-8))
        assert (out["var"] >= VARIANCE_FLOOR).all()

    def test_missing_columns_rejected(self):
        members = [_frame(0.02, 1e-4), _frame(0.04, 1e-4), _frame(0.0, 1e-4)]
        bad = members[0].drop(columns=["var"])
        with pytest.raises(ValueError):
            build_2e([bad, members[1], members[2]])


class TestScaledBundles:
    """§9.1：TCN 输入为 Z-score 标准化特征，且仅训练集拟合 scaler。"""

    @pytest.fixture(scope="class")
    def table(self):
        from rb_tcn.data.pipeline import build_continuous_pipeline
        from rb_tcn.features.pipeline import build_features
        from rb_tcn.targets.five_day import build_targets, drop_target_tail
        raw = pd.read_parquet(Path(__file__).resolve().parents[2]
                              / "tests" / "fixtures" / "synthetic_contract_data.parquet")
        cont = build_continuous_pipeline(
            raw, calendar_product="RB", aux_products=("I", "J"),
            init_symbols=("RB1905", "RB1910"), max_forward_fill_days=5,
            on_exceed="warn")
        t = build_features(cont)
        t = pd.concat([t, build_targets(t["rb_main_settle_adj"])], axis=1)
        return drop_target_tail(t, return_horizon=5)

    @pytest.fixture(scope="class")
    def prepared(self, table):
        from rb_tcn.datasets import build_datasets, build_scaler
        feats = ["momentum_5", "momentum_20", "term_structure",
                 "basis_momentum", "virtual_steel_margin_adj"]
        bounds = {"train": ("2019-07-01", "2024-06-30"),
                  "validation": ("2024-07-01", "2025-06-30"),
                  "test": ("2025-07-01", "2026-06-30")}
        pre = build_datasets(table, feature_names=feats, target_col="y_return_5d",
                             seq_len=10, split_bounds=bounds, allow_empty_splits=True)
        scaler = build_scaler(pre["train"], feats)
        bundles = build_scaled_bundles(table, feature_names=feats,
                                       target_col="y_return_5d", seq_len=10,
                                       split_bounds=bounds, scaler=scaler,
                                       allow_empty_splits=True)
        return feats, scaler, bundles

    def test_features_are_zscored(self, prepared, table):
        feats, scaler, bundles = prepared
        seq = bundles["train"].sequence
        t0 = seq.sample_indices()[0]
        X = seq.X[0]
        # 手工对照：建模表 t0 行的特征经 scaler 后应与 X[:, -1] 一致
        manual = (float(table.iloc[t0][feats[0]]) - scaler.means[0]) / scaler.stds[0]
        assert abs(float(X[0, -1]) - manual) < 1e-6

    def test_scaler_fit_on_train_only(self, prepared):
        feats, scaler, bundles = prepared
        # scaler 参数与训练集 nanmean/nanstd 一致
        from rb_tcn.datasets.scaler import FeatureScaler
        train = bundles["train"].table
        arr = train[feats].to_numpy(dtype="float64")
        assert np.allclose(scaler.means, np.nanmean(arr, axis=0), rtol=1e-9)
        assert np.allclose(scaler.stds, np.nanstd(arr, axis=0), rtol=1e-9)

    def test_sample_counts_consistent(self, prepared, table):
        feats, scaler, bundles = prepared
        bounds = {"train": ("2019-07-01", "2024-06-30"),
                  "validation": ("2024-07-01", "2025-06-30"),
                  "test": ("2025-07-01", "2026-06-30")}
        counts = scaled_sample_counts(
            table, feature_names=feats, target_col="y_return_5d",
            seq_len=10, split_bounds=bounds, scaler=scaler)
        assert counts == {s: len(bundles[s].sequence)
                          for s in ("train", "validation", "test")}


class TestTrialsTable:
    """§15.2：trial 指标表导出（早停/失败 trial 均含列，缺列填 NaN）。"""

    def _mk_study(self, tmp_path):
        url = f"sqlite:///{(tmp_path / 't.db').as_posix()}"
        s = optuna.create_study(storage=url, study_name="t")

        t = s.ask()
        t.suggest_categorical("nc", [[16, 32], [16, 32, 16]])
        t.suggest_float("lr", 1e-4, 1e-3, log=True)
        t.set_user_attr("metrics", {"train_mse": 0.001, "valid_mse": 0.002,
                                    "best_epoch": 7})
        t.set_user_attr("score", 0.0025)
        s.tell(t, 0.0025)

        # 失败 trial 必须沿用同一搜索空间（optuna 不支持动态空间）
        # 注意：user_attr 必须在 tell 之前设置（finished trial 不可再改）
        t2 = s.ask()
        t2.suggest_categorical("nc", [[16, 32], [16, 32, 16]])
        t2.suggest_float("lr", 1e-4, 1e-3, log=True)
        t2.set_user_attr("error", "boom")
        s.tell(t2, None, state=optuna.trial.TrialState.FAIL)
        return s

    def test_complete_and_failed_rows(self, tmp_path):
        df = trials_table(self._mk_study(tmp_path))
        assert set(df["state"]) == {"COMPLETE", "FAIL"}
        comp = df[df["state"] == "COMPLETE"].iloc[0]
        assert comp["train_mse"] == pytest.approx(0.001)
        assert comp["valid_mse"] == pytest.approx(0.002)
        assert comp["score"] == pytest.approx(0.0025)
        fail = df[df["state"] == "FAIL"].iloc[0]
        assert np.isnan(fail["score"]) if "score" in df else True
        assert pd.isna(fail["score"])

    def test_param_columns_present(self, tmp_path):
        df = trials_table(self._mk_study(tmp_path))
        assert "param_nc" in df.columns
        assert "param_lr" in df.columns
        comp = df[df["state"] == "COMPLETE"].iloc[0]
        assert comp["param_nc"] in ([16, 32], [16, 32, 16])


class TestDualVarBiasInit:
    """Phase 5 工程修复：方差头末层 bias 显式初始化（GNLL 退化局部最优规避）。"""

    def test_bias_init_applied(self):
        torch.manual_seed(1)
        m = DualHeadTCN([3, 8, 8], log_var_bias_init=-7.2)
        bias = m.log_var_head[-1].bias.detach().cpu()
        assert bias.shape == (1,)
        assert float(bias[0]) == pytest.approx(-7.2)

    def test_default_bias_untouched(self):
        """默认：bias 保持 PyTorch 默认均匀初始化（不显式覆盖）。"""
        torch.manual_seed(1)
        m = DualHeadTCN([3, 8, 8])
        bias = m.log_var_head[-1].bias.detach().cpu()
        assert bias.shape == (1,)
        # torch 默认均匀 init 边界 ±1/sqrt(fan_in)；显式 init 未覆盖它
        bound = 1.0 / (m.log_var_head[-1].weight.shape[1] ** 0.5)
        assert abs(float(bias[0])) <= bound

    def test_prior_from_table(self):
        df = pd.DataFrame({"realized_var_5d": [1e-4, 2e-4, 3e-4]})
        prior = log_var_prior_from_table(df)
        assert prior == pytest.approx(np.log(2e-4))
        # 全 NaN / 非正 -> 下限保护
        assert log_var_prior_from_table(pd.DataFrame(
            {"realized_var_5d": [np.nan, np.nan]})) == pytest.approx(
                np.log(VARIANCE_FLOOR))


class TestOomDetection:
    def test_runtime_error_oom(self):
        assert is_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        assert is_oom(RuntimeError("RuntimeError: CUDA error: out of memory"))

    def test_other_errors_not_oom(self):
        assert not is_oom(RuntimeError("loss is NaN"))
        assert not is_oom(ValueError("bad"))
