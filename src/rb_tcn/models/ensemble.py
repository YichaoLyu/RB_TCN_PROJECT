"""集成模型（规格书 §12.9、§13.8）。

- 1C：mu 取三均值模型的算术平均；var 取三方差模型的算术平均。
  必须先由 log_var 转成 var（预测表已含 var 列）再平均；
  禁止直接平均对数方差（§12.9 最后一条）。
- 2E：mu 取算术平均；总方差按二阶矩集成：
      second_moment_E = mean(mu_i^2 + var_i)
      var_E = max(second_moment_E - mu_E^2, variance_floor)   （§13.8）

输入为 §16.2 schema 的成员预测 DataFrame（date/split 完全对齐），
输出同 schema 的集成预测 DataFrame。本模块只做数值组合，不读写文件。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..constants import VARIANCE_FLOOR

logger = logging.getLogger(__name__)

PREDICTION_COLUMNS = [
    "date", "split", "model_name", "seed", "mu", "log_var", "var", "sigma",
    "y_return_5d", "realized_var_5d", "y_log_var_5d",
]


def _as_float64(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype="float64")


def _check_aligned(members: list[pd.DataFrame], names: list[str]) -> None:
    """成员预测 (date, split) 序列必须完全一致（同源切分）。"""
    if not members:
        raise ValueError("ensemble requires at least one member")
    base = members[0][["date", "split"]].reset_index(drop=True)
    for name, df in zip(names[1:], members[1:]):
        if not base.equals(df[["date", "split"]].reset_index(drop=True)):
            raise ValueError(f"member {name} date/split not aligned with "
                             "first member; regenerate predictions from the "
                             "same modeling table")


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} prediction missing columns: {missing}")


def build_1c(
    mean_frames: list[pd.DataFrame],
    var_frames: list[pd.DataFrame],
    *,
    model_name: str = "model_1C",
    variance_floor: float = VARIANCE_FLOOR,
) -> pd.DataFrame:
    """模型 1C：均值与方差各自在水平上算术平均（§12.9）。

    Args:
        mean_frames: model_1A1/1A2/1A3 的预测表（mu 有效）。
        var_frames: model_1B1/1B2/1B3 的预测表（var 有效，已含方差下限）。
        model_name / variance_floor: 输出命名与下限保护。

    Returns:
        集成预测 DataFrame（§16.2 schema；log_var 由平均后的 var 重新取对数）。
    """
    all_frames = mean_frames + var_frames
    names = [f"mean_member{i}" for i in range(len(mean_frames))] \
        + [f"var_member{i}" for i in range(len(var_frames))]
    _check_aligned(all_frames, names)
    for df in all_frames:
        _require_columns(df, PREDICTION_COLUMNS, "member")

    mu = np.mean(np.stack([_as_float64(df, "mu") for df in mean_frames]), axis=0)
    var = np.mean(np.stack([_as_float64(df, "var") for df in var_frames]), axis=0)
    var = np.maximum(var, variance_floor)
    log_var = np.log(var)
    sigma = np.sqrt(var)

    return _assemble_frame(
        mean_frames[0], mu=mu, log_var=log_var, var=var, sigma=sigma,
        model_name=model_name)


def build_2e(
    member_frames: list[pd.DataFrame],
    *,
    model_name: str = "model_2E",
    variance_floor: float = VARIANCE_FLOOR,
) -> pd.DataFrame:
    """模型 2E：二阶矩集成（§13.8）。

    Args:
        member_frames: model_2B/2C/2D 的预测表（mu 与 var 均有效）。
        model_name / variance_floor: 输出命名与下限保护。

    Returns:
        集成预测 DataFrame（§16.2 schema）。
    """
    _check_aligned(member_frames, [f"member{i}" for i in range(len(member_frames))])
    for df in member_frames:
        _require_columns(df, PREDICTION_COLUMNS, "member")

    mu = np.mean(np.stack([_as_float64(df, "mu") for df in member_frames]), axis=0)
    second = np.mean(np.stack([
        _as_float64(df, "mu") ** 2 + _as_float64(df, "var")
        for df in member_frames]), axis=0)
    var = np.maximum(second - mu ** 2, variance_floor)
    log_var = np.log(var)
    sigma = np.sqrt(var)

    return _assemble_frame(
        member_frames[0], mu=mu, log_var=log_var, var=var, sigma=sigma,
        model_name=model_name)


def _assemble_frame(
    template: pd.DataFrame,
    *,
    mu: np.ndarray,
    log_var: np.ndarray,
    var: np.ndarray,
    sigma: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """按 §16.2 schema 组装集成预测表（seed 填 NaN 表示集成）。"""
    frame = pd.DataFrame({
        "date": template["date"], "split": template["split"],
        "model_name": model_name, "seed": np.nan,
        "mu": mu, "log_var": log_var, "var": var, "sigma": sigma,
        "y_return_5d": template["y_return_5d"],
        "realized_var_5d": template["realized_var_5d"],
        "y_log_var_5d": template["y_log_var_5d"],
    })[PREDICTION_COLUMNS]
    return frame
