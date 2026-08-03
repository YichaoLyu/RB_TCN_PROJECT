"""checkpoint / 预测表持久化测试（规格书 §16）。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from rb_tcn.datasets.scaler import FeatureScaler
from rb_tcn.models import DualHeadTCN, SingleHeadTCN
from rb_tcn.models.linear import LinearBaseline
from rb_tcn.training.checkpoint import (build_prediction_frame, save_checkpoint,
                                        save_prediction_frame)


class TestSaveCheckpoint:
    def test_linear_checkpoint(self, tmp_path):
        m = LinearBaseline(target="y_return_5d", feature_names=["a", "b"])
        m.fit(np.random.randn(100, 2), np.random.randn(100))
        sc = FeatureScaler(["a", "b"]).fit(
            pd.DataFrame({"a": np.random.randn(50), "b": np.random.randn(50),
                          "date": pd.date_range("2020-01-01", periods=50)}))
        paths = save_checkpoint(
            m, model_name="model_0A", config={"name": "model_0A"},
            feature_names=["a", "b"],
            target_definition={"target": "y_return_5d"}, scaler=sc,
            seed=28, best_epoch=None, best_valid_metric=0.001, out_dir=tmp_path / "m0",
            model_type="linear")
        data = json.loads(paths["json"].read_text(encoding="utf-8"))
        assert data["model_name"] == "model_0A"
        assert data["state_dict"] is None
        assert len(data["coef"]) == 2
        assert data["scaler"]["feature_names"] == ["a", "b"]
        assert data["seed"] == 28
        assert data["environment"]["torch_version"]
        assert paths["weights"] is None

    def test_nn_checkpoint(self, tmp_path):
        torch.manual_seed(28)
        m = DualHeadTCN([3, 8, 8])
        sc = FeatureScaler(["a", "b", "c"]).fit(
            pd.DataFrame({"a": np.random.randn(30), "b": np.random.randn(30),
                          "c": np.random.randn(30),
                          "date": pd.date_range("2020-01-01", periods=30)}))
        paths = save_checkpoint(
            m, model_name="model_2A", config={"num_channels": [3, 8, 8]},
            feature_names=["a", "b", "c"], target_definition={"target": "y_return_5d"},
            scaler=sc, seed=28, best_epoch=5, best_valid_metric=-1.2,
            out_dir=tmp_path / "m2")
        data = json.loads(paths["json"].read_text(encoding="utf-8"))
        assert paths["weights"].is_file()
        assert data["best_epoch"] == 5
        assert data["log_var_bounds"] == [-18.420680743952367, 0.0]
        # 权重可加载回模型
        w = torch.load(paths["weights"], weights_only=True, map_location="cpu")
        m2 = DualHeadTCN([3, 8, 8])
        m2.load_state_dict(w)
        x = torch.randn(2, 3, 10)
        torch.manual_seed(28)
        m3 = DualHeadTCN([3, 8, 8])
        m3.load_state_dict(w)
        assert torch.allclose(m2.forward_mu(x), m3.forward_mu(x))


class TestPredictionFrame:
    def test_schema_fixed(self):
        dates = pd.date_range("2025-07-01", periods=5)
        frame = build_prediction_frame(
            model_name="model_1A", seed=28, split="test", dates=dates,
            mu=np.arange(5.0), var=np.full(5, 1e-4),
            y_return=np.zeros(5), realized_var=np.full(5, 1e-4),
            y_log_var=np.full(5, -9.21))
        assert list(frame.columns) == [
            "date", "split", "model_name", "seed", "mu", "log_var", "var",
            "sigma", "y_return_5d", "realized_var_5d", "y_log_var_5d"]
        assert len(frame) == 5
        assert (frame["sigma"] == np.sqrt(1e-4)).all()
        assert frame["log_var"].isna().all()  # 未提供 -> NaN

    def test_roundtrip_parquet(self, tmp_path):
        frame = build_prediction_frame(
            model_name="model_0B", seed=28, split="validation",
            dates=pd.date_range("2024-07-01", periods=3),
            log_var=np.full(3, -2.0), var=np.full(3, 1e-2))
        path = save_prediction_frame(frame, out_dir=tmp_path / "pred")
        back = pd.read_parquet(path)
        pd.testing.assert_frame_equal(back, frame)

    def test_length_mismatch_rejected(self):
        import pytest
        with pytest.raises(ValueError):
            build_prediction_frame(
                model_name="m", seed=1, split="test",
                dates=pd.date_range("2025-07-01", periods=3), mu=np.zeros(4))
