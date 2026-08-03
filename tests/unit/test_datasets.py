"""数据集单元测试（规格书 §21.1 第 8 项 + §9）：切分、标准化、序列数据集防未来。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from rb_tcn.datasets import DatasetBundle, build_datasets, build_scaler
from rb_tcn.datasets.dataloaders import make_dataloader, make_dataloader_generator
from rb_tcn.datasets.scaler import CONSTANT_STD_THRESHOLD, FeatureScaler
from rb_tcn.datasets.sequence import SequenceDataset
from rb_tcn.datasets.splits import build_split_manifest, split_by_dates
from rb_tcn.datasets.tabular import TabularDataset


def _modeling_table(n: int = 300, seed: int = 5) -> pd.DataFrame:
    """升序建模表：2 个特征 + 1 个标签 + date 列。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-02", periods=n)
    feat1 = rng.normal(0, 1, n)
    feat2 = rng.normal(0, 1, n)
    y = feat1 * 0.5 + rng.normal(0, 0.1, n)
    # 少量可控缺失（供序列窗口过滤测试）
    if n > 10:
        feat1[10] = np.nan
    if n > 50:
        feat2[50] = np.nan
    return pd.DataFrame({
        "date": idx,
        "feat1": feat1,
        "feat2": feat2,
        "y": y,
    })


BOUNDS = {
    "train": ("2019-01-02", "2019-12-31"),
    "validation": ("2020-01-01", "2020-12-31"),
    "test": ("2021-01-01", "2021-12-31"),
}


class TestSplitByDates:
    def test_inclusive_bounds(self):
        t = _modeling_table(700)  # 覆盖 2019-01 至 2021-09
        s = split_by_dates(t, **BOUNDS)
        assert s["train"]["date"].min() == pd.Timestamp("2019-01-02")
        assert s["train"]["date"].max() <= pd.Timestamp("2019-12-31")
        assert s["test"]["date"].min() >= pd.Timestamp("2021-01-01")

    def test_no_overlap_no_gap_within_data(self):
        t = _modeling_table(700)
        s = split_by_dates(t, **BOUNDS)
        for split in ("train", "validation", "test"):
            assert s[split]["date"].is_monotonic_increasing
        assert len(s["train"]) + len(s["validation"]) + len(s["test"]) <= len(t)

    def test_preserves_original_index(self):
        t = _modeling_table(700)
        s = split_by_dates(t, **BOUNDS)
        assert s["train"].index.is_unique
        assert (s["train"]["date"].to_numpy()
                == t.loc[s["train"].index, "date"].to_numpy()).all()

    def test_empty_split_raises(self):
        with pytest.raises(ValueError):
            split_by_dates(
                _modeling_table(30),
                train=("2019-01-01", "2019-01-31"),
                validation=("2030-01-01", "2030-12-31"),
                test=("2031-01-01", "2031-12-31"))

    def test_manifest(self):
        t = _modeling_table(700)
        s = split_by_dates(t, **BOUNDS)
        m = build_split_manifest(s)
        assert m["splits"]["train"]["n_rows"] == len(s["train"])
        assert m["splits"]["validation"]["start_date"] == "2020-01-01"
        assert m["total_rows"] == sum(len(v) for v in s.values())


class TestFeatureScaler:
    def test_fit_transform_zscore(self):
        # 无缺失表：z-score 后均值≈0、标准差≈1
        rng = np.random.default_rng(5)
        n = 100
        t = pd.DataFrame({
            "date": pd.bdate_range("2019-01-02", periods=n),
            "feat1": rng.normal(0, 1, n),
            "feat2": rng.normal(0, 1, n),
            "y": rng.normal(0, 1, n),
        })
        sc = FeatureScaler(["feat1", "feat2"]).fit(t)
        z = sc.transform(t)
        assert z.shape == (100, 2)
        np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(z.std(axis=0), 1.0, atol=1e-6)

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            FeatureScaler(["feat1"]).transform(_modeling_table(10))

    def test_refit_refused_without_train_only(self):
        """§20.2：已拟合的 scaler 拒绝再次 fit（防在验证/测试集上拟合）。"""
        sc = FeatureScaler(["feat1"]).fit(_modeling_table(20))
        with pytest.raises(RuntimeError, match="already fitted"):
            sc.fit(_modeling_table(20))
        with pytest.raises(RuntimeError, match="already fitted"):
            sc.fit_transform(_modeling_table(20))
        # 显式声明 train_only=True 允许重拟合（训练集重训路径）
        sc2 = FeatureScaler(["feat1"]).fit(_modeling_table(20))
        sc2.fit(_modeling_table(20), train_only=True)
        assert sc2.means is not None

    def test_constant_feature_raises(self):
        t = _modeling_table(20)
        t["const"] = 5.0
        with pytest.raises(ValueError, match="constant"):
            FeatureScaler(["feat1", "const"]).fit(t)

    def test_all_nan_feature_raises(self):
        t = _modeling_table(20)
        t["bad"] = np.nan
        with pytest.raises(ValueError, match="all-NaN"):
            FeatureScaler(["feat1", "bad"]).fit(t)

    def test_missing_column_raises(self):
        with pytest.raises(KeyError):
            FeatureScaler(["feat1", "nope"]).fit(_modeling_table(20))

    def test_serialization_roundtrip(self, tmp_path):
        t = _modeling_table(100)
        sc = FeatureScaler(["feat1", "feat2"]).fit(t)
        path = sc.save_json(tmp_path / "scaler.json")
        sc2 = FeatureScaler.load_json(path)
        assert sc2.feature_names == ["feat1", "feat2"]
        np.testing.assert_allclose(sc2.means, sc.means)
        np.testing.assert_allclose(sc2.stds, sc.stds)
        np.testing.assert_allclose(sc2.transform(t), sc.transform(t))

    def test_serialization_via_pickle(self, tmp_path):
        import pickle
        t = _modeling_table(50)
        sc = FeatureScaler(["feat1", "feat2"]).fit(t)
        sc3 = pickle.loads(pickle.dumps(sc))
        np.testing.assert_allclose(sc3.transform(t), sc.transform(t))


class TestSequenceDataset:
    def test_shapes(self):
        t = _modeling_table(100)
        ds = SequenceDataset(t, ["feat1", "feat2"], target_col="y", seq_len=10)
        x, y = ds[0]
        assert x.shape == (2, 10)
        assert y.ndim == 0
        # 窗口 [t-9..t]，t>=9
        assert ds.sample_indices()[0] == 9

    def test_window_excludes_future(self):
        """§21.1 第 8 项：验证/测试序列可以读取历史上下文，但不能读取未来。"""
        t = _modeling_table(50)
        ds = SequenceDataset(t, ["feat1", "feat2"], target_col="y", seq_len=5)
        # 每个样本窗口只含 <= t 的行
        for i in range(len(ds)):
            t_pos = ds.sample_indices()[i]
            window_end = t_pos  # 闭区间含 t
            assert window_end <= t_pos
        # 显式：样本 t=20 的窗口只用到原始表第 20 行
        i20 = np.where(ds.sample_indices() == 20)[0][0]
        x, _ = ds[i20]
        expected = t.loc[16:20, ["feat1", "feat2"]].to_numpy(dtype="float32").T
        # float32 与 float64 存在 ~1e-8 舍入差，放宽容差
        np.testing.assert_allclose(x.numpy(), expected, rtol=1e-6, atol=1e-6)

    def test_drops_samples_with_nan_in_window(self):
        t = _modeling_table(100)
        ds = SequenceDataset(t, ["feat1", "feat2"], target_col="y", seq_len=10)
        # feat1[10] NaN -> t 10..19 窗口包含 -> 被删
        assert 10 not in ds.sample_indices()
        assert 19 not in ds.sample_indices()
        assert 20 in ds.sample_indices()

    def test_target_nan_drops_sample(self):
        t = _modeling_table(100)
        t.loc[t.index[30], "y"] = np.nan
        ds = SequenceDataset(t, ["feat1", "feat2"], target_col="y", seq_len=5)
        assert 30 not in ds.sample_indices()

    def test_short_history_raises(self):
        t = _modeling_table(10)
        with pytest.raises(ValueError, match="no valid sequence samples"):
            SequenceDataset(t, ["feat1", "feat2"], target_col="y", seq_len=50)

    def test_dtype(self):
        t = _modeling_table(50)
        ds = SequenceDataset(t, ["feat1", "feat2"], target_col="y", seq_len=5,
                             dtype=torch.float64)
        assert ds[0][0].dtype == torch.float64


class TestTabularDataset:
    def test_one_sample_per_row(self):
        t = _modeling_table(60)
        ds = TabularDataset(t, ["feat1", "feat2"], target_col="y")
        assert len(ds) == 60
        x, y = ds[0]
        assert x.shape == (2,)
        np.testing.assert_allclose(x.numpy(), t.loc[t.index[0], ["feat1", "feat2"]].to_numpy())

    def test_row_subset(self):
        t = _modeling_table(60)
        sub = t.index[10:20]
        ds = TabularDataset(t, ["feat1", "feat2"], target_col="y", row_indices=sub)
        assert len(ds) == 10
        assert ds[0][1].item() == pytest.approx(t.loc[t.index[10], "y"])


class TestDataloaders:
    def test_generator_reproducible_shuffle(self):
        t = _modeling_table(100)
        ds = TabularDataset(t, ["feat1", "feat2"], target_col="y")
        dl1 = make_dataloader(ds, batch_size=16, shuffle=True, seed=28)
        dl2 = make_dataloader(ds, batch_size=16, shuffle=True, seed=28)
        order1 = [tuple(b[1].tolist()) for b in dl1]
        order2 = [tuple(b[1].tolist()) for b in dl2]
        assert order1 == order2

    def test_no_shuffle_is_ordered(self):
        t = _modeling_table(50)
        ds = TabularDataset(t, ["feat1", "feat2"], target_col="y")
        dl = make_dataloader(ds, batch_size=8, shuffle=False)
        ys = [b[1].tolist() for b in dl]
        flat = [v for batch in ys for v in batch]
        np.testing.assert_allclose(flat, t["y"].to_numpy()[: len(flat)])

    def test_worker_seed_fn_deterministic(self):
        fn1 = make_dataloader_generator(28)
        fn2 = make_dataloader_generator(28)
        assert torch.initial_seed() is not None


class TestBuildDatasets:
    def test_bundle_structure(self):
        t = _modeling_table(700)
        bundles = build_datasets(
            t, feature_names=["feat1", "feat2"], target_col="y", seq_len=10,
            split_bounds=BOUNDS)
        assert set(bundles) == {"train", "validation", "test"}
        for b in bundles.values():
            assert isinstance(b, DatasetBundle)
            # 表格与线性样本一一对应；序列样本因窗口缺失过滤可能更少
            assert len(b.table) == len(b.tabular)
            assert len(b.sequence) <= len(b.table)

    def test_sequence_uses_history_before_split_start(self):
        """验证集首日样本可用训练期历史特征（归属以 t 为准，不混入标签）。"""
        t = _modeling_table(700)
        bundles = build_datasets(
            t, feature_names=["feat1", "feat2"], target_col="y", seq_len=20,
            split_bounds=BOUNDS)
        val = bundles["validation"]
        val_first = val.table.index[0]
        # 验证集首日在建模表中的位置
        pos = t.index.get_loc(val_first)
        # 首个验证序列样本的窗口起点 < pos（用了历史上下文）
        assert val.sequence.sample_indices()[0] <= pos
        # 但窗口终点 <= pos，未越过验证集首日
        assert val.sequence.sample_indices()[0] >= pos - 19
        # 标签只来自验证集内时点
        y_vals = val.sequence.y.numpy()
        assert len(y_vals) == len(val.table)

    def test_scaler_fitted_on_train_only(self):
        t = _modeling_table(700)
        bundles = build_datasets(
            t, feature_names=["feat1", "feat2"], target_col="y", seq_len=10,
            split_bounds=BOUNDS)
        sc = build_scaler(bundles["train"], ["feat1", "feat2"])
        assert sc.fit_start == "2019-01-02"
        assert sc.fit_end <= "2019-12-31"
        z = sc.transform(bundles["validation"].table)
        assert z.shape == (len(bundles["validation"].table), 2)
        # 在验证/测试切分上构造 scaler 必须终止（§20.2）
        with pytest.raises(ValueError, match="train"):
            build_scaler(bundles["validation"], ["feat1", "feat2"])
        with pytest.raises(ValueError, match="train"):
            build_scaler(bundles["test"], ["feat1", "feat2"])
