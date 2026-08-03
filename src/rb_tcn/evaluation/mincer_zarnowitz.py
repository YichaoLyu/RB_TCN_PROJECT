"""Mincer–Zarnowitz 回归（规格书 §14.4、§12.7）。

口径：在方差水平上执行

    realized_var_5d = alpha + beta * predicted_var_5d + error

- predicted_var 由 exp(log_var) 转换并应用方差下限。
- 默认仅在 predicted_var 有限（>0 且非 NaN）的样本上回归；``drop_nan_target``
  控制是否剔除实现方差缺失样本（默认剔除）。
- 报告 alpha / beta / 标准误 / R² / 联合检验 (alpha=0, beta=1)。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class MZResult:
    alpha: float
    beta: float
    alpha_se: float
    beta_se: float
    r2: float
    joint_p_value: float | None
    n_obs: int

    def to_dict(self) -> dict:
        return {
            "alpha": round(self.alpha, 6),
            "beta": round(self.beta, 6),
            "alpha_se": round(self.alpha_se, 6),
            "beta_se": round(self.beta_se, 6),
            "r2": round(self.r2, 6),
            "joint_p_value": round(self.joint_p_value, 6) if self.joint_p_value is not None else None,
            "n_obs": int(self.n_obs),
        }


def mincer_zarnowitz(
    realized_var: np.ndarray,
    predicted_var: np.ndarray,
    *,
    variance_floor: float = 1.0e-8,
    drop_nan_target: bool = True,
) -> MZResult:
    """方差水平上的 MZ 回归。

    Args:
        realized_var: 实现方差（realized_var_5d）。
        predicted_var: 预测方差（已由 exp(log_var) 转换并应用下限）。
        variance_floor: 预测方差下限保护（对 <=0 的预测置为 floor）。
        drop_nan_target: 实现方差为 NaN 的样本是否剔除（默认剔除）。

    Returns:
        MZResult（alpha/beta/标准误/R²/联合检验）。
    """
    pred = np.asarray(predicted_var, dtype="float64").reshape(-1)
    real = np.asarray(realized_var, dtype="float64").reshape(-1)
    if len(pred) != len(real):
        raise ValueError(f"predicted ({len(pred)}) and realized ({len(real)}) length mismatch")

    mask = np.isfinite(pred) & (pred > 0)
    if drop_nan_target:
        mask &= np.isfinite(real)
    pred = np.maximum(pred[mask], variance_floor)
    real = real[mask]

    if len(pred) < 3:
        raise ValueError(f"mincer_zarnowitz: only {len(pred)} valid observations (< 3)")

    X = np.column_stack([np.ones(len(pred)), pred])
    coef, *_ = np.linalg.lstsq(X, real, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])

    resid = real - X @ coef
    dof = len(pred) - 2
    sigma2 = float(np.sum(resid ** 2)) / dof if dof > 0 else float("nan")
    cov = sigma2 * np.linalg.inv(X.T @ X) if np.isfinite(sigma2) else np.full((2, 2), np.nan)
    alpha_se = float(np.sqrt(cov[0, 0])) if np.isfinite(cov[0, 0]) else float("nan")
    beta_se = float(np.sqrt(cov[1, 1])) if np.isfinite(cov[1, 1]) else float("nan")

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((real - np.mean(real)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # 联合检验 H0: alpha=0, beta=1 —— F 检验
    joint_p_value = None
    try:
        R = np.array([[1.0, 0.0], [0.0, 1.0]])
        q = np.array([0.0, 1.0])
        d = len(q)
        diff = R @ coef - q
        vcv = cov  # 已乘 sigma2
        f_stat = float(diff @ np.linalg.inv(R @ vcv @ R.T) @ diff) / d
        joint_p_value = float(1.0 - stats.f.cdf(f_stat, d, dof))
    except Exception:
        joint_p_value = None

    return MZResult(alpha=alpha, beta=beta, alpha_se=alpha_se, beta_se=beta_se,
                    r2=r2, joint_p_value=joint_p_value, n_obs=int(len(pred)))
