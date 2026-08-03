"""数据集统一构建入口（规格书 §9）。

build_datasets 输入：已删除标签尾部的建模表（date 列升序）。
输出：

- 按切分裁剪后的表（train/validation/test），各保留建模表原始位置索引；
- 每个切分的 SequenceDataset（验证/测试允许历史上下文，归属以 t 为准）；
- 每个切分的 TabularDataset（线性模型用）；
- 仅用训练集拟合的 FeatureScaler。

标签列允许 None（仅做切分/裁剪时用）；特征列缺失会报错。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .dataloaders import make_dataloader
from .scaler import FeatureScaler
from .sequence import SequenceDataset
from .splits import SPLIT_ORDER, build_split_manifest, split_by_dates
from .tabular import TabularDataset


@dataclass
class DatasetBundle:
    """一个切分所需数据集的集合。"""

    split: str
    table: pd.DataFrame                # 切分内表（含特征与标签，保留原索引）
    sequence: SequenceDataset          # TCN 用
    tabular: TabularDataset            # 线性模型用

    @property
    def row_positions(self) -> pd.Index:
        """切分表在建模表中的原始位置索引（SequenceDataset 窗口下标基准）。"""
        return self.table.index


def build_datasets(
    table: pd.DataFrame,
    *,
    feature_names: list[str],
    target_col: str,
    seq_len: int,
    split_bounds: dict[str, tuple[str, str]],
    date_col: str = "date",
    allow_empty_splits: bool = False,
) -> dict[str, DatasetBundle]:
    """从建模表构建全部切分的数据集（§9.1-§9.3）。

    Args:
        table: 建模表（已 drop_target_tail），date 列升序。
        feature_names: 模型输入特征（对应表内列）。
        target_col: 目标列（y_return_5d / y_log_var_5d）。
        seq_len: TCN 序列长度。
        split_bounds: {"train": (start, end), ...} 包含式日期边界。
        date_col / allow_empty_splits: 透传给 :func:`split_by_dates`。

    Returns:
        {split: DatasetBundle}；train/validation/test 全量构建。
    """
    missing = [c for c in feature_names if c not in table.columns]
    if missing:
        raise KeyError(f"feature columns missing from modeling table: {missing}")
    if target_col not in table.columns:
        raise KeyError(f"target column {target_col!r} not in modeling table")

    splits = split_by_dates(
        table, train=split_bounds["train"], validation=split_bounds["validation"],
        test=split_bounds["test"], date_col=date_col,
        allow_empty=allow_empty_splits,
    )

    bundles: dict[str, DatasetBundle] = {}
    for split in SPLIT_ORDER:
        sub = splits[split]
        seq = SequenceDataset(
            table, feature_names, target_col=target_col, seq_len=seq_len,
            row_indices=sub.index.to_numpy(),
        )
        tab = TabularDataset(
            table, feature_names, target_col=target_col,
            row_indices=sub.index,
        )
        bundles[split] = DatasetBundle(split=split, table=sub,
                                       sequence=seq, tabular=tab)
    return bundles


def build_scaler(
    train_bundle: DatasetBundle,
    feature_names: list[str],
    *,
    date_col: str = "date",
) -> FeatureScaler:
    """在训练集可用样本上拟合标准化器（§9.1；严禁在其他切分上拟合）。

    Raises:
        ValueError: ``train_bundle`` 不是 train 切分（验证/测试切分直接拒绝，
            §20.2 "scaler 在非训练数据上拟合必须终止"，不依赖调用方自觉）。
    """
    if train_bundle.split != "train":
        raise ValueError(
            f"scaler must be fitted on the training split only, got "
            f"split={train_bundle.split!r} (spec §9.1, §20.2)")
    return FeatureScaler(feature_names).fit(
        train_bundle.table, date_col=date_col, train_only=True)
