"""模型 checkpoint 与预测持久化（规格书 §16）。

- checkpoint：§16.1 的 JSON 结构（model_name/model_class/state_dict/config/
  feature_names/target_definition/scaler/seed/best_epoch/best_valid_metric/
  variance_floor/log_var_bounds/data_split/environment/git_commit）。
- 预测文件：§16.2 的统一 Parquet schema（date/split/model_name/seed/mu/
  log_var/var/sigma/y_return_5d/realized_var_5d/y_log_var_5d），不适用字段填 NaN。
- 线性模型 state_dict 为 null；TCN 序列化为 PyTorch 权重文件 + JSON 元数据。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..config import save_json
from ..constants import (ARTIFACTS_PREDICTIONS, ARTIFACTS_SCALERS,
                         VARIANCE_FLOOR, LOG_VAR_MIN, LOG_VAR_MAX, get_git_commit)
from ..datasets.scaler import FeatureScaler
from ..reproducibility import get_environment_info

logger = logging.getLogger(__name__)

PREDICTION_COLUMNS = [
    "date", "split", "model_name", "seed",
    "mu", "log_var", "var", "sigma",
    "y_return_5d", "realized_var_5d", "y_log_var_5d",
]


# ── checkpoint 保存 / 加载 ─────────────────────────────────────────
def build_checkpoint(
    *,
    model_name: str,
    model,
    config: dict[str, Any],
    feature_names: list[str],
    target_definition: dict[str, Any],
    scaler: FeatureScaler,
    seed: int,
    best_epoch: int | None,
    best_valid_metric: float | None,
    variance_floor: float = VARIANCE_FLOOR,
    log_var_bounds: tuple[float, float] = (LOG_VAR_MIN, LOG_VAR_MAX),
    data_split: dict[str, Any] | None = None,
    model_type: str = "nn",
) -> dict[str, Any]:
    """组装 §16.1 checkpoint dict。

    Args:
        model_type: "nn"（PyTorch 权重）或 "linear"（coef/intercept 已内联）。
    """
    if model_type == "linear":
        state = None
        extra = {
            "coef": [float(v) for v in model.coef] if getattr(model, "coef", None) is not None else None,
            "intercept": getattr(model, "intercept", None),
        }
    else:
        state = {k: v.cpu().detach().numpy() if isinstance(v, torch.Tensor)
                 else v for k, v in model.state_dict().items()}
        extra = {"config": config}

    ckpt: dict[str, Any] = {
        "model_name": model_name,
        "model_class": model.__class__.__name__,
        "state_dict": state,
        "config": config,
        "feature_names": list(feature_names),
        "target_definition": dict(target_definition),
        "scaler": scaler.to_dict(),
        "seed": int(seed),
        "best_epoch": best_epoch,
        "best_valid_metric": best_valid_metric,
        "variance_floor": float(variance_floor),
        "log_var_bounds": [float(log_var_bounds[0]), float(log_var_bounds[1])],
        "data_split": data_split,
        "environment": get_environment_info(),
        "git_commit": get_git_commit(),
    }
    ckpt.update(extra)
    return ckpt


def save_checkpoint(
    model,
    *,
    model_name: str,
    config: dict[str, Any],
    feature_names: list[str],
    target_definition: dict[str, Any],
    scaler: FeatureScaler,
    seed: int,
    best_epoch: int | None,
    best_valid_metric: float | None,
    out_dir: Path | str,
    variance_floor: float = VARIANCE_FLOOR,
    log_var_bounds: tuple[float, float] = (LOG_VAR_MIN, LOG_VAR_MAX),
    data_split: dict[str, Any] | None = None,
    model_type: str = "nn",
) -> dict[str, Path]:
    """保存 checkpoint 到 ``out_dir``，返回 {json, weights} 路径。

    - linear：单个 JSON（coef/intercept 内联在 state_dict=null + config 中）。
    - nn：``weights.pt``（PyTorch 权重） + ``checkpoint.json``。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = build_checkpoint(
        model_name=model_name, model=model, config=config,
        feature_names=feature_names, target_definition=target_definition,
        scaler=scaler, seed=seed, best_epoch=best_epoch,
        best_valid_metric=best_valid_metric, variance_floor=variance_floor,
        log_var_bounds=log_var_bounds, data_split=data_split, model_type=model_type,
    )
    json_path = save_json(out / "checkpoint.json", ckpt)
    weights_path = None
    if model_type != "linear":
        torch.save({k: torch.from_numpy(np.asarray(v)) if isinstance(v, np.ndarray)
                    else v for k, v in model.state_dict().items()},
                   out / "weights.pt")
        weights_path = out / "weights.pt"
    logger.info("checkpoint saved: %s (json=%s, weights=%s)",
                model_name, json_path, weights_path)
    return {"json": json_path, "weights": weights_path}


def save_scaler(scaler: FeatureScaler, name: str,
                out_dir: Path | str = ARTIFACTS_SCALERS) -> Path:
    """保存 scaler（artifacts/scalers/{name}.json）。"""
    out = Path(out_dir) / f"{name}.json"
    return scaler.save_json(out)


# ── 预测文件（§16.2）───────────────────────────────────────────────
def build_prediction_frame(
    *,
    model_name: str,
    seed: int,
    split: str,
    dates: pd.Series,
    mu: np.ndarray | None = None,
    log_var: np.ndarray | None = None,
    var: np.ndarray | None = None,
    y_return: np.ndarray | None = None,
    realized_var: np.ndarray | None = None,
    y_log_var: np.ndarray | None = None,
) -> pd.DataFrame:
    """组装 §16.2 预测表（列名固定，缺失列填 NaN）。"""
    n = len(dates)
    frame = pd.DataFrame({col: np.full(n, np.nan) for col in PREDICTION_COLUMNS})
    frame["date"] = pd.to_datetime(dates).to_numpy()
    frame["split"] = split
    frame["model_name"] = model_name
    frame["seed"] = int(seed)

    def _fill(col: str, arr: np.ndarray | None) -> None:
        if arr is not None:
            a = np.asarray(arr, dtype="float64").reshape(-1)
            if len(a) != n:
                raise ValueError(f"{col}: expected {n} values, got {len(a)}")
            frame.loc[:, col] = a

    _fill("mu", mu)
    _fill("log_var", log_var)
    _fill("var", var)
    _fill("sigma", None if var is None else np.sqrt(np.asarray(var, dtype="float64").reshape(-1)))
    _fill("y_return_5d", y_return)
    _fill("realized_var_5d", realized_var)
    _fill("y_log_var_5d", y_log_var)
    return frame


def save_prediction_frame(frame: pd.DataFrame, *,
                          out_dir: Path | str = ARTIFACTS_PREDICTIONS,
                          filename: str | None = None) -> Path:
    """保存预测 parquet（文件名默认 ``{model_name}.parquet``，取自表内首行）。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if filename is None:
        name = str(frame["model_name"].iloc[0]) if len(frame) else "predictions"
        filename = f"{name}.parquet"
    path = out / filename
    frame.to_parquet(path, index=False)
    logger.info("predictions saved: %s (%d rows)", path, len(frame))
    return path


def load_prediction_frame(path: Path | str) -> pd.DataFrame:
    return pd.read_parquet(path)


def save_metrics_json(metrics: dict[str, Any], *, model_name: str,
                      out_dir: Path | str) -> Path:
    """保存指标 JSON（artifacts/metrics/{model_name}_metrics.json）。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = save_json(out / f"{model_name}_metrics.json", metrics)
    return path
