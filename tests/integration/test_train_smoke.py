"""Phase 4 集成测试（规格书 §21.2 第 2、3 条）：合成数据上的训练 smoke。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from rb_tcn.data.pipeline import build_continuous_pipeline
from rb_tcn.datasets import build_datasets, build_scaler
from rb_tcn.datasets.dataloaders import make_dataloader
from rb_tcn.evaluation import predict_model
from rb_tcn.features.pipeline import build_features
from rb_tcn.models import DualHeadTCN, LinearBaseline, SingleHeadTCN
from rb_tcn.targets.five_day import build_targets, drop_target_tail
from rb_tcn.training.losses import gaussian_nll_loss, mse_loss
from rb_tcn.training.trainer_dual_stage import train_dual_stage
from rb_tcn.training.trainer_single import train_single

BOUNDS = {
    "train": ("2019-07-01", "2024-06-30"),
    "validation": ("2024-07-01", "2025-06-30"),
    "test": ("2025-07-01", "2026-06-30"),
}
MEAN_FEATS = ["momentum_5", "momentum_20", "term_structure",
              "basis_momentum", "virtual_steel_margin_adj"]
VAR_FEATS = ["volatility_5", "volatility_20", "intraday_range",
             "term_structure", "virtual_steel_margin_adj"]
JOINT_FEATS = ["momentum_5", "momentum_20", "volatility_5", "volatility_20",
               "intraday_range", "term_structure", "basis_momentum",
               "virtual_steel_margin_adj"]


@pytest.fixture(scope="module")
def modeling_table(synthetic_df: pd.DataFrame) -> pd.DataFrame:
    cont = build_continuous_pipeline(
        synthetic_df, calendar_product="RB", aux_products=("I", "J"),
        init_symbols=("RB1905", "RB1910"), max_forward_fill_days=5,
        on_exceed="warn")
    table = build_features(cont)
    table = pd.concat([table, build_targets(table["rb_main_settle_adj"])], axis=1)
    return drop_target_tail(table, return_horizon=5)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TestTrainSmoke:
    def test_linear_baseline_train_predict(self, modeling_table):
        bundles = build_datasets(
            modeling_table, feature_names=MEAN_FEATS, target_col="y_return_5d",
            seq_len=20, split_bounds=BOUNDS, allow_empty_splits=True)
        scaler = build_scaler(bundles["train"], MEAN_FEATS)
        X = scaler.transform(bundles["train"].table)
        y = bundles["train"].table["y_return_5d"].to_numpy(dtype="float64")
        keep = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        m = LinearBaseline(target="y_return_5d", feature_names=MEAN_FEATS)
        m.fit(X[keep], y[keep])
        assert m.coef.shape == (len(MEAN_FEATS),)
        # 测试集推理（经 scaler）
        Xt = scaler.transform(bundles["test"].table)
        mu = m.predict(Xt)
        assert mu.shape == (len(bundles["test"].table),)
        # 特征为 NaN 的行（预热窗口不足）预测为 NaN；有效行必须有限
        valid = ~np.isnan(Xt).any(axis=1)
        assert np.isfinite(mu[valid]).all()
        assert valid.sum() > 100  # 合成数据测试集 246 行中有效行应占多数

    def test_single_head_tcn_smoke(self, modeling_table):
        """1A 结构训练一个 epoch（§21.2 第 2 条）。"""
        torch.manual_seed(28)
        bundles = build_datasets(
            modeling_table, feature_names=MEAN_FEATS, target_col="y_return_5d",
            seq_len=20, split_bounds=BOUNDS, allow_empty_splits=True)
        model = SingleHeadTCN([len(MEAN_FEATS), 8, 8], head="mean", dropout=0.1)
        model.to(_device())
        tl = make_dataloader(bundles["train"].sequence, batch_size=64,
                             shuffle=True, seed=28, drop_last=True)
        vl = make_dataloader(bundles["validation"].sequence, batch_size=64,
                             shuffle=False, seed=28)
        res = train_single(model, tl, vl, model_name="m1A", device=_device(),
                           seed=28, max_epoch=1, patience=1, base_lr=1e-3)
        assert res.best_epoch == 1
        assert res.best_valid_metric is not None
        assert np.isfinite(res.best_valid_metric)
        # 训练后推理 -> §16.2 预测表
        frames, per, _ = predict_model(
            model, bundles, model_name="m1A", seed=28, kind="mean",
            device=_device())
        assert len(frames["train"]) == len(bundles["train"].sequence)
        assert np.isfinite(per["validation"]["mse"])

    def test_var_head_tcn_smoke(self, modeling_table):
        torch.manual_seed(28)
        bundles = build_datasets(
            modeling_table, feature_names=VAR_FEATS, target_col="y_log_var_5d",
            seq_len=20, split_bounds=BOUNDS, allow_empty_splits=True)
        model = SingleHeadTCN([len(VAR_FEATS), 8, 8], head="var", dropout=0.1)
        model.to(_device())
        tl = make_dataloader(bundles["train"].sequence, batch_size=64,
                             shuffle=True, seed=28, drop_last=True)
        vl = make_dataloader(bundles["validation"].sequence, batch_size=64,
                             shuffle=False, seed=28)
        res = train_single(model, tl, vl, model_name="m1B", device=_device(),
                           seed=28, max_epoch=1, patience=1, base_lr=1e-3)
        # 方差输出带下限
        x = bundles["validation"].sequence.X[:8].to(_device())
        var = model.forward_var(x)
        assert (var >= 1e-8).all()

    def test_dual_stage_tcn_smoke(self, modeling_table):
        """2A 两阶段训练（§21.2 第 3 条）：冻结/解冻与阶段切换正常。"""
        torch.manual_seed(28)
        bundles = build_datasets(
            modeling_table, feature_names=JOINT_FEATS, target_col="y_return_5d",
            seq_len=20, split_bounds=BOUNDS, allow_empty_splits=True)
        model = DualHeadTCN([len(JOINT_FEATS), 8, 8], dropout=0.1)
        model.to(_device())
        tl = make_dataloader(bundles["train"].sequence, batch_size=64,
                             shuffle=True, seed=28, drop_last=True)
        vl = make_dataloader(bundles["validation"].sequence, batch_size=64,
                             shuffle=False, seed=28)
        res = train_dual_stage(
            model, tl, vl, model_name="m2A", device=_device(), seed=28,
            base_lr=1e-3, decay_factor=0.1,
            stage1_max_epoch=1, stage1_patience=1,
            stage2_max_epoch=1, stage2_patience=1)
        assert res.stage1.best_epoch == 1 and res.stage2.best_epoch == 1
        # 阶段 2 后所有参数可训练
        assert not model.head_frozen()
        # 训练后 GNLL 有限
        frames, per, _ = predict_model(
            model, bundles, model_name="m2A", seed=28, kind="dual",
            device=_device())
        assert np.isfinite(per["validation"]["gnll"])
        assert 0.0 <= per["validation"]["coverage"] <= 1.0

    def test_two_stage_best_score_reset(self, modeling_table):
        """阶段切换后早停从零开始（§13.3）：阶段 2 首个 epoch 即登记为 best。"""
        torch.manual_seed(28)
        bundles = build_datasets(
            modeling_table, feature_names=JOINT_FEATS, target_col="y_return_5d",
            seq_len=20, split_bounds=BOUNDS, allow_empty_splits=True)
        model = DualHeadTCN([len(JOINT_FEATS), 8, 8], dropout=0.1).to(_device())
        tl = make_dataloader(bundles["train"].sequence, batch_size=64,
                             shuffle=True, seed=28, drop_last=True)
        vl = make_dataloader(bundles["validation"].sequence, batch_size=64,
                             shuffle=False, seed=28)
        res = train_dual_stage(
            model, tl, vl, model_name="m2A", device=_device(), seed=28,
            base_lr=1e-3, decay_factor=0.1,
            stage1_max_epoch=1, stage1_patience=1,
            stage2_max_epoch=2, stage2_patience=2)
        # 阶段 2 的 best 一定登记于阶段 2 内（而非继承阶段 1 的 MSE best）
        assert res.stage2.best_epoch in (1, 2)

    def test_variance_floor_in_gnll(self):
        """方差下限生效：极端 log_var 不产生 NaN（§21.1 第 13 条）。"""
        mu = torch.zeros(4, 1)
        log_var = torch.full((4, 1), -50.0)
        y = torch.zeros(4)
        loss = gaussian_nll_loss(mu, log_var, y)
        assert torch.isfinite(loss)
        assert float(loss) == pytest.approx(0.5 * np.log(1e-8), rel=1e-3)
