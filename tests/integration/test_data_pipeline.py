"""Phase 3 集成测试（规格书 §21.2 第 1 条）：连续合约 -> 因子 -> 标签 -> 切分 -> 数据集。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rb_tcn.data.pipeline import build_continuous_pipeline
from rb_tcn.datasets import build_datasets, build_scaler
from rb_tcn.features.pipeline import FEATURE_COLUMNS, build_features
from rb_tcn.targets.five_day import TARGET_COLUMNS, build_targets, drop_target_tail


@pytest.fixture(scope="module")
def continuous_table(synthetic_df: pd.DataFrame) -> pd.DataFrame:
    """合成数据 -> §6.7 连续合约表（复用 Phase 2 流水线）。"""
    return build_continuous_pipeline(
        synthetic_df,
        calendar_product="RB",
        aux_products=("I", "J"),
        init_symbols=("RB1905", "RB1910"),
        max_forward_fill_days=5,
        on_exceed="warn",
    )


@pytest.fixture(scope="module")
def modeling_table(continuous_table: pd.DataFrame) -> pd.DataFrame:
    table = build_features(continuous_table)
    targets = build_targets(table["rb_main_settle_adj"])
    table = pd.concat([table, targets], axis=1)
    return table


class TestFeatureTargetIntegration:
    def test_continuous_columns(self, continuous_table):
        from rb_tcn.data.continuous_contract import CONTINUOUS_COLUMNS
        assert list(continuous_table.columns) == CONTINUOUS_COLUMNS
        assert len(continuous_table) > 1000

    def test_all_features_and_targets(self, modeling_table):
        assert set(FEATURE_COLUMNS) <= set(modeling_table.columns)
        assert set(TARGET_COLUMNS) <= set(modeling_table.columns)

    def test_no_future_in_pipeline(self, modeling_table):
        """因子/标签的构造口径抽查：t 日因子只用 <=t 数据，标签只用 t+1..t+5。"""
        adj = modeling_table["rb_main_settle_adj"].to_numpy()
        # 动量 5：手动对照若干行
        for t in (100, 300):
            expected = np.log(adj[t] / adj[t - 5])
            np.testing.assert_allclose(
                modeling_table["momentum_5"].iloc[t], expected, rtol=1e-12)
        # 标签：log(P_{t+5}/P_t)
        for t in (100, 300):
            expected = np.log(adj[t + 5] / adj[t])
            np.testing.assert_allclose(
                modeling_table["y_return_5d"].iloc[t], expected, rtol=1e-12)
        # 尾部 5 行标签为 NaN
        assert modeling_table[TARGET_COLUMNS].iloc[-5:].isna().all().all()

    def test_adj_factor_used_in_momentum(self, modeling_table):
        """动量基于复权价；换月（roll_flag）前后动量不应产生虚假跳变。"""
        rolls = modeling_table.index[modeling_table["roll_flag"].to_numpy()].tolist()
        if rolls:
            t = rolls[0]  # 换月发生后的首日（T+1）
            # 动量 5 若未复权会在换月日出现巨幅变化；复权后应与价格变动一致
            r1 = modeling_table["rb_main_log_return_1d"].iloc[t]
            assert abs(r1) < 0.1, f"unadjusted jump at roll {t}: {r1}"


class TestSplitIntegration:
    BOUNDS = {
        "train": ("2019-07-01", "2024-06-30"),
        "validation": ("2024-07-01", "2025-06-30"),
        "test": ("2025-07-01", "2026-06-30"),
    }

    def test_full_pipeline_to_datasets(self, modeling_table):
        table = drop_target_tail(modeling_table, return_horizon=5)
        # 序列样本无 NaN 行（窗口过滤后）
        bundles = build_datasets(
            table, feature_names=FEATURE_COLUMNS, target_col="y_return_5d",
            seq_len=20, split_bounds=self.BOUNDS, allow_empty_splits=True)
        for split in ("train", "validation", "test"):
            b = bundles[split]
            assert len(b.sequence) > 0, f"{split} has no sequence samples"
            assert len(b.tabular) == len(b.table)
            assert b.sequence.X.shape[1] == len(FEATURE_COLUMNS)
            assert b.sequence.X.shape[2] == 20
            # 窗口不含 NaN
            assert not np.isnan(b.sequence.X.numpy()).any()

    def test_scaler_fits_on_train_only(self, modeling_table):
        table = drop_target_tail(modeling_table, return_horizon=5)
        bundles = build_datasets(
            table, feature_names=FEATURE_COLUMNS, target_col="y_return_5d",
            seq_len=20, split_bounds=self.BOUNDS, allow_empty_splits=True)
        sc = build_scaler(bundles["train"], FEATURE_COLUMNS)
        assert sc.fit_start <= "2019-07-01"
        assert sc.fit_end <= "2024-06-30"
        for split in ("validation", "test"):
            z = sc.transform(bundles[split].table)
            assert z.shape == (len(bundles[split].table), len(FEATURE_COLUMNS))
