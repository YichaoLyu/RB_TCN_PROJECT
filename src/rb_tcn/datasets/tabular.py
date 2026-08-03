"""线性模型表格数据集（规格书 §9.2）。

每个时点一行，不使用序列窗口。按切分行索引切片。
"""

from __future__ import annotations

import pandas as pd
import torch
from torch.utils.data import Dataset


class TabularDataset(Dataset):
    """按行索引切片后的建模表（特征 + 标签）。"""

    def __init__(
        self,
        table: pd.DataFrame,
        feature_names: list[str],
        *,
        target_col: str,
        row_indices: pd.Index | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        if target_col not in table.columns:
            raise KeyError(f"target column {target_col!r} not in table")
        self.feature_names = list(feature_names)
        self.target_col = target_col
        self.row_indices = table.index if row_indices is None else row_indices
        self.features = table.loc[self.row_indices, self.feature_names].to_numpy(
            dtype="float64")
        self.targets = table.loc[self.row_indices, target_col].to_numpy(dtype="float64")
        self.dtype = dtype

    def __len__(self) -> int:
        return len(self.row_indices)

    def __getitem__(self, idx: int):
        x = torch.tensor(self.features[idx], dtype=self.dtype)
        y = torch.tensor(self.targets[idx], dtype=self.dtype)
        return x, y
