"""TCN 序列数据集（规格书 §9.3）。

对于预测时点 t 与序列长度 L：

    X_t = features[t-L+1 : t]      # 注意：闭区间含 t
    y_t = target[t]

输出张量形状 [B, C, L]（C = 特征数）。设计要点：

- 归属以预测时点 t 为准：验证/测试样本可以使用此前日期段的历史特征作为
  上下文（§4.3 第 5 条、§9.3 第 2 条）。
- 窗口内任一特征缺失则删除该样本（§9.3 第 1 条）。
- 窗口严格不含未来日期（t+1 及以后）——训练样本的标签恰好使用未来 H 日
  价格，但特征窗口永远只到 t 为止。
- 类内 ``indices`` 记录每个样本在建模表中的原始行位置，便于审计与回测对齐。
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    """按预测时点 t 切片的因果序列数据集。"""

    def __init__(
        self,
        table: pd.DataFrame,
        feature_names: list[str],
        *,
        target_col: str,
        seq_len: int,
        row_indices: Iterable[int] | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if target_col not in table.columns:
            raise KeyError(f"target column {target_col!r} not in table")

        rows = np.asarray(list(range(len(table)) if row_indices is None else row_indices),
                          dtype="int64")
        self.row_indices = rows
        self.seq_len = int(seq_len)
        self.dtype = dtype

        feats = table[feature_names].to_numpy(dtype="float64")
        targets = table[target_col].to_numpy(dtype="float64")
        n = len(table)

        # 预构建合法样本：窗口起点 >= 0 且窗口内特征无缺失
        valid = []
        for t in rows:
            start = t - self.seq_len + 1
            if start < 0:
                continue
            window = feats[start: t + 1]
            if np.isnan(window).any():
                continue
            if np.isnan(targets[t]):
                continue
            valid.append(t)
        self.valid_t = np.asarray(valid, dtype="int64")

        if len(self.valid_t) == 0:
            raise ValueError(
                f"no valid sequence samples (seq_len={seq_len}); "
                "shorten seq_len, or drop NaN feature rows first")

        # 预取特征/标签张量（保持 float32 供训练）
        self.X = torch.as_tensor(
            np.stack([
                feats[t - self.seq_len + 1: t + 1].T for t in self.valid_t
            ]), dtype=dtype)                       # [N, C, L]
        self.y = torch.as_tensor(targets[self.valid_t], dtype=dtype)  # [N]

    def __len__(self) -> int:
        return len(self.valid_t)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]

    def sample_indices(self) -> np.ndarray:
        """样本对应的建模表原始行位置（预测时点 t）。"""
        return self.valid_t.copy()
