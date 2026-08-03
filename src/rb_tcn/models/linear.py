"""版本 0 线性基线模型（规格书 §10）。

- 模型 0A：普通最小二乘线性回归（含截距），特征 MEAN_FEATURES，
  目标 y_return_5d，输出 mu。
- 模型 0B：同一 OLS 结构，特征 VAR_FEATURES，目标 y_log_var_5d；
  原始输出 log_var，推理时转换为带下限的 var：
      var = max(exp(clamp(log_var, log_var_min, log_var_max)), variance_floor)

拟合用 numpy 最小二乘（``lstsq``，相当于 scikit-learn ``LinearRegression``
含截距的解），避免引入额外依赖；训练期不允许存在 NaN（§20.2 错误处理）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import Config, save_json
from ..constants import LOG_VAR_MAX, LOG_VAR_MIN, VARIANCE_FLOOR

logger = logging.getLogger(__name__)


def _clamp_log_var(log_var: np.ndarray,
                   lo: float = LOG_VAR_MIN, hi: float = LOG_VAR_MAX) -> np.ndarray:
    return np.clip(log_var, lo, hi)


def _to_var(log_var: np.ndarray,
            lo: float = LOG_VAR_MIN, hi: float = LOG_VAR_MAX,
            floor: float = VARIANCE_FLOOR) -> np.ndarray:
    return np.maximum(np.exp(_clamp_log_var(log_var, lo, hi)), floor)


@dataclass
class LinearBaseline:
    """OLS 线性基线（0A / 0B 共用实现）。

    Args:
        target: "y_return_5d"（0A，输出 mu）或 "y_log_var_5d"（0B，输出 var）。
        log_var_bounds: [min, max] 对数方差钳制（0B 用）。
        variance_floor: 方差下限（0B 用，默认 1e-8）。
    """

    target: str = "y_return_5d"
    log_var_bounds: list[float] = field(default_factory=lambda: [LOG_VAR_MIN, LOG_VAR_MAX])
    variance_floor: float = VARIANCE_FLOOR
    feature_names: list[str] = field(default_factory=list)
    coef: np.ndarray | None = None     # 长度 = 特征数（不含截距）
    intercept: float | None = None

    # ── 拟合 ───────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearBaseline":
        """OLS 拟合（含截距）。

        Args:
            X: [n, f] float64 特征（已标准化，训练期禁止 NaN）。
            y: [n] float64 目标。

        Raises:
            ValueError: X/y 含 NaN 或样本数不足。
        """
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64").reshape(-1)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"X ({len(X)}) and y ({len(y)}) length mismatch")
        if X.shape[0] < 2:
            raise ValueError("at least 2 samples required for OLS fit")
        if np.isnan(X).any():
            raise ValueError("OLS fit: X contains NaN; drop NaN rows before fitting")
        if np.isnan(y).any():
            raise ValueError("OLS fit: y contains NaN; drop NaN rows before fitting")

        A = np.column_stack([np.ones(len(X)), X])
        self.coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        self.intercept = float(self.coef[0])
        self.coef = self.coef[1:]
        logger.info("linear baseline fit: target=%s, %d features, intercept=%.6f",
                    self.target, len(self.feature_names), self.intercept)
        return self

    # ── 推理 ───────────────────────────────────────────────────────
    def predict_log_var(self, X: np.ndarray) -> np.ndarray:
        """原始 log_var 输出（[n]）。0B 推理使用，0A 不适用。"""
        if self.coef is None or self.intercept is None:
            raise RuntimeError("predict called before fit")
        return self.intercept + X @ self.coef

    def predict(self, X: np.ndarray) -> np.ndarray:
        """模型输出。

        - 0A（target=y_return_5d）：返回 mu = intercept + X·coef。
        - 0B（target=y_log_var_5d）：返回 var（钳制 + 下限后）。
        """
        raw = self.predict_log_var(X)
        if self.target == "y_log_var_5d":
            return _to_var(raw, self.log_var_bounds[0], self.log_var_bounds[1],
                           self.variance_floor)
        return raw

    def predict_mu(self, X: np.ndarray) -> np.ndarray:
        """仅均值输出（0A 用；0B 返回 NaN，调用方按需忽略）。"""
        if self.target == "y_log_var_5d":
            return np.full(len(X), np.nan)
        return self.predict(X)

    def predict_components(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """统一接口 (mu, log_var, var)（§16.2 / 评价 predictor 约定）。"""
        n = len(np.asarray(X))
        if self.target == "y_log_var_5d":
            log_var = self.predict_log_var(X)
            var = _to_var(log_var, self.log_var_bounds[0], self.log_var_bounds[1],
                          self.variance_floor)
            return np.full(n, np.nan), log_var, var
        return self.predict(X), np.full(n, np.nan), np.full(n, np.nan)

    # ── 持久化 ─────────────────────────────────────────────────────
    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": None,  # 由保存侧补全
            "model_class": self.__class__.__name__,
            "target": self.target,
            "feature_names": list(self.feature_names),
            "coef": None if self.coef is None else self.coef.tolist(),
            "intercept": self.intercept,
            "log_var_bounds": list(self.log_var_bounds),
            "variance_floor": float(self.variance_floor),
            "state_dict": None,  # 兼容 §16.1 checkpoint schema
            "config": {"target": self.target,
                       "log_var_bounds": list(self.log_var_bounds),
                       "variance_floor": float(self.variance_floor)},
            "target_definition": None,
            "scaler": None,
            "seed": None,
            "best_epoch": None,
            "best_valid_metric": None,
            "data_split": None,
            "environment": None,
            "git_commit": None,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LinearBaseline":
        cfg = data.get("config") or {}
        model = cls(
            target=data.get("target") or cfg.get("target", "y_return_5d"),
            log_var_bounds=list(data.get("log_var_bounds")
                                or cfg.get("log_var_bounds", [LOG_VAR_MIN, LOG_VAR_MAX])),
            variance_floor=float(data.get("variance_floor")
                                 or cfg.get("variance_floor", VARIANCE_FLOOR)),
            feature_names=list(data["feature_names"]),
        )
        if data.get("coef") is not None:
            model.coef = np.asarray(data["coef"], dtype="float64")
        model.intercept = data.get("intercept")
        return model

    def save_json(self, path) -> "LinearBaseline":
        save_json(path, self.to_dict())
        return self

    @classmethod
    def load_json(cls, path) -> "LinearBaseline":
        import json
        from pathlib import Path
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def make_linear_model(model_config: Config) -> LinearBaseline:
    """按模型配置构造 0A/0B 基线（读取 target/特征引用由调用方解析）。"""
    target = model_config.get("target", "y_return_5d")
    return LinearBaseline(target=target)
