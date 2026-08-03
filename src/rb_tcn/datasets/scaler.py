"""特征标准化（规格书 §9.1、§20.2）。

- 线性模型与 TCN 均对输入特征执行逐列 Z-score。
- 均值与标准差只允许在训练集可用时点上拟合（§4.3 第 2 条）；
  对验证/测试仅做变换。
- scaler 已拟合后默认拒绝再次 fit（§20.2：在非训练数据上拟合必须终止），
  重新拟合须显式声明 ``train_only=True``。
- 标准差低于 ``1e-12`` 的特征视为常数特征并报错（不静默通过）。
- scaler 序列化保存：均值、标准差、特征顺序、拟合日期范围。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONSTANT_STD_THRESHOLD = 1.0e-12


@dataclass
class FeatureScaler:
    """逐列 Z-score 标准化器（仅训练集拟合）。

    ``means`` / ``stds`` 为 ``np.ndarray``，``feature_names`` 记录特征顺序。
    """

    feature_names: list[str] = field(default_factory=list)
    means: np.ndarray | None = None
    stds: np.ndarray | None = None
    fit_start: str | None = None
    fit_end: str | None = None
    # 防护（§20.2）：已拟合的 scaler 默认拒绝再次 fit——
    # 若对验证/测试集调用 fit 将直接终止，而非静默覆盖训练集统计量。
    train_only: bool = False

    def fit(self, X: pd.DataFrame, *, date_col: str = "date",
            train_only: bool = False) -> "FeatureScaler":
        """在训练集可用样本上拟合（§4.3 第 2 条、§9.1）。

        Args:
            X: 拟合样本（仅限训练集）。
            date_col: 日期列（记录拟合日期范围）。
            train_only: 允许对已拟合 scaler 重新拟合（幂等保护；正常路径
                由 :func:`build_scaler` 传入 True）。对验证/测试集调用 fit
                且未显式声明 train_only 时抛 ``RuntimeError``（§20.2）。

        Raises:
            RuntimeError: 已拟合过且未传 ``train_only=True``。
        """
        if self.means is not None and not train_only:
            raise RuntimeError(
                "scaler already fitted; refusing to re-fit (spec §20.2: "
                "scaler must be fitted on training data only; pass "
                "train_only=True to intentionally re-fit on training data)")
        self._validate_columns(X)
        arr = X[self.feature_names].to_numpy(dtype="float64")
        means = np.nanmean(arr, axis=0)
        # NaN 视为缺失观测：用有效值的总体标准差（ddof=0）做缩放因子
        stds = np.nanstd(arr, axis=0)
        if np.isnan(means).any() or np.isnan(stds).any():
            bad = [self.feature_names[i] for i in range(len(self.feature_names))
                   if np.isnan(means[i]) or np.isnan(stds[i])]
            raise ValueError(f"scaler fit: features with all-NaN values: {bad}")
        if (stds < CONSTANT_STD_THRESHOLD).any():
            bad = [self.feature_names[i] for i in range(len(self.feature_names))
                   if stds[i] < CONSTANT_STD_THRESHOLD]
            raise ValueError(
                f"scaler fit: near-constant features (std < {CONSTANT_STD_THRESHOLD:.1e}): {bad}")
        self.means = means
        self.stds = stds
        dates = pd.to_datetime(X[date_col])
        self.fit_start = str(dates.min().date())
        self.fit_end = str(dates.max().date())
        logger.info("scaler fitted on %d rows, %d features (std>=%.1e)",
                    len(X), len(self.feature_names), CONSTANT_STD_THRESHOLD)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """对任意时点集合做 Z-score 变换（无 fit 时禁止调用）。"""
        if self.means is None or self.stds is None:
            raise RuntimeError("transform called before fit")
        self._validate_columns(X)
        arr = X[self.feature_names].to_numpy(dtype="float64")
        return (arr - self.means) / self.stds

    def fit_transform(self, X: pd.DataFrame, *, date_col: str = "date",
                      train_only: bool = False) -> np.ndarray:
        return self.fit(X, date_col=date_col,
                        train_only=train_only).transform(X)

    def _validate_columns(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise KeyError(f"feature columns missing from input: {missing}")

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.feature_names),
            "means": None if self.means is None else self.means.tolist(),
            "stds": None if self.stds is None else self.stds.tolist(),
            "fit_start": self.fit_start,
            "fit_end": self.fit_end,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureScaler":
        return cls(
            feature_names=list(data["feature_names"]),
            means=np.asarray(data["means"], dtype="float64") if data.get("means") else None,
            stds=np.asarray(data["stds"], dtype="float64") if data.get("stds") else None,
            fit_start=data.get("fit_start"),
            fit_end=data.get("fit_end"),
        )

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> "FeatureScaler":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __getstate__(self):
        return self.to_dict()

    def __setstate__(self, state: dict):
        d = self.__class__.from_dict(state)
        self.feature_names = d.feature_names
        self.means = d.means
        self.stds = d.stds
        self.fit_start = d.fit_start
        self.fit_end = d.fit_end
