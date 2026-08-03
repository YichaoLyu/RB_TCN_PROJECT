"""统一推理与指标（规格书 §12.6、§13.7、§16.2）。

predict_model 对 train/validation/test 三个切分分别推理并汇总指标。

统一接口约定：任何模型对象必须提供 ``predict_components(x)``，返回三元组
``(mu, log_var, var)``（形状 [N,1] 或 [N]；不适用分量返回 NaN）：

- 均值模型（0A/1A）：mu 有效，log_var/var 为 NaN。
- 方差模型（0B/1B）：log_var/var 有效，mu 为 NaN。
- 双头/集成（2A/2B/2E/1C）：三者均有效（log_var 为钳制后）。

线性模型走 numpy 路径（tabular 特征矩阵，按有效行对齐）；TCN 走
SequenceDataset + DataLoader 路径（按序列样本行对齐）。

指标输出：
- 每切分预测 DataFrame（§16.2 schema，含真实标签）。
- 每切分指标 dict（均值型：mse/rankic/rankicir；方差型：mse/MZ；
  双头：gnll/rankic/rankicir/coverage + 区间半宽）。
- 汇总 dict（含 monthly_rankic 明细与 MZ 明细）。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..constants import LOG_VAR_MAX, LOG_VAR_MIN, VARIANCE_FLOOR
from ..datasets import DatasetBundle
from ..training.losses import gaussian_nll_loss
from .mincer_zarnowitz import mincer_zarnowitz
from .regression_metrics import (coverage, monthly_rankic_series, mse, rankic,
                                 rankicir)

logger = logging.getLogger(__name__)

SPLIT_ORDER = ["train", "validation", "test"]
KINDS = ("mean", "var", "dual")


def predict_model(
    model,
    bundles: dict[str, DatasetBundle],
    *,
    model_name: str,
    seed: int,
    kind: str = "mean",
    device: torch.device | None = None,
    log_var_bounds: tuple[float, float] = (LOG_VAR_MIN, LOG_VAR_MAX),
    variance_floor: float = VARIANCE_FLOOR,
    batch_size: int = 64,
    is_linear: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict], dict]:
    """对全部切分推理并返回（预测表, 每切分指标, 汇总）。

    Args:
        model: 支持 predict_components 的模型/集成对象。
        bundles: build_datasets 输出（sequence 用于 TCN、tabular 用于线性）。
        kind: "mean" | "var" | "dual"（决定主指标集合）。
        device: TCN 推理设备。
        is_linear: 线性模型走 numpy tabular 路径。
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")

    all_frames: dict[str, pd.DataFrame] = {}
    per_split: dict[str, dict[str, Any]] = {}
    monthly_detail: dict[str, dict] = {}
    mz_detail: dict[str, dict] = {}

    for split in SPLIT_ORDER:
        bundle = bundles[split]

        if is_linear:
            # ── 线性路径：tabular 全行（脚本侧已保证特征无 NaN）──────
            dates = pd.to_datetime(bundle.table["date"]).to_numpy()
            y_return = bundle.table["y_return_5d"].to_numpy(dtype="float64")
            y_log_var = bundle.table["y_log_var_5d"].to_numpy(dtype="float64")
            realized_var = bundle.table["realized_var_5d"].to_numpy(dtype="float64")
            mu, log_var, var = _linear_components(model, bundle.tabular.features)
            n = len(dates)
        else:
            # ── TCN 路径：序列样本按行位置对齐 ──────────────────────
            seq = bundle.sequence
            global_rows = seq.sample_indices()          # 建模表全局位置
            rows = bundle.table.index.get_indexer(global_rows)  # 切分表局部位置
            dates = pd.to_datetime(bundle.table["date"]).to_numpy()[rows]
            y_return = bundle.table["y_return_5d"].to_numpy(dtype="float64")[rows]
            y_log_var = bundle.table["y_log_var_5d"].to_numpy(dtype="float64")[rows]
            realized_var = bundle.table["realized_var_5d"].to_numpy(dtype="float64")[rows]

            loader = DataLoader(seq, batch_size=batch_size, shuffle=False)
            mu_list, lv_list, var_list = [], [], []
            with torch.inference_mode():
                for x, _y in loader:
                    x = x.to(device) if device is not None else x
                    m_b, lv_b, v_b = model.predict_components(x)
                    mu_list.append(_np(m_b))
                    lv_list.append(_np(lv_b))
                    var_list.append(_np(v_b))
            mu = np.concatenate(mu_list) if mu_list else np.full(len(rows), np.nan)
            log_var = np.concatenate(lv_list) if lv_list else np.full(len(rows), np.nan)
            var = np.concatenate(var_list) if var_list else np.full(len(rows), np.nan)
            n = len(rows)

        # ── 预测表（§16.2 schema，列序固定）────────────────────────
        frame = pd.DataFrame({
            "date": dates, "split": split, "model_name": model_name, "seed": int(seed),
            "mu": mu, "log_var": log_var, "var": var,
            "sigma": np.sqrt(np.maximum(var, 0.0)),
            "y_return_5d": y_return, "realized_var_5d": realized_var,
            "y_log_var_5d": y_log_var,
        })[["date", "split", "model_name", "seed", "mu", "log_var", "var",
            "sigma", "y_return_5d", "realized_var_5d", "y_log_var_5d"]]
        all_frames[split] = frame

        # ── 指标 ────────────────────────────────────────────────────
        m: dict[str, Any] = {}
        why: dict[str, Any] = {}

        if kind in ("mean", "dual"):
            m["mse"] = mse(mu, y_return)
            m["rankic"] = rankic(mu, y_return, why=why)
            m["rankicir"] = rankicir(mu, y_return, dates, why=why)
            monthly_detail[split] = monthly_rankic_series(mu, y_return, dates).to_dict()
            m["_why"] = why

        if kind == "var":
            m["mse"] = mse(log_var, y_log_var)
            mz = mincer_zarnowitz(realized_var, var, variance_floor=variance_floor)
            m["mz_alpha"] = mz.alpha
            m["mz_beta"] = mz.beta
            m["mz"] = mz.to_dict()
            mz_detail[split] = mz.to_dict()

        if kind == "dual":
            m["gnll"] = float(gaussian_nll_loss(
                torch.as_tensor(mu, dtype=torch.float32).reshape(-1, 1),
                torch.as_tensor(log_var, dtype=torch.float32).reshape(-1, 1),
                torch.as_tensor(y_return, dtype=torch.float32),
                log_var_min=log_var_bounds[0], log_var_max=log_var_bounds[1],
                variance_floor=variance_floor))
            lower = mu - 1.96 * np.sqrt(np.maximum(var, 0.0))
            upper = mu + 1.96 * np.sqrt(np.maximum(var, 0.0))
            m["coverage"] = coverage(lower, upper, y_return)
            m["interval_halfwidth"] = float(np.mean(np.sqrt(np.maximum(var, 0.0))))

        per_split[split] = m
        logger.info("[%s] %s: %d samples | %s", model_name, split, n,
                    {k: (round(v, 5) if isinstance(v, float) else v)
                     for k, v in m.items() if not k.startswith("_")})

    summary: dict[str, Any] = {"model_name": model_name, "seed": int(seed),
                               "kind": kind, "per_split": per_split,
                               "monthly_rankic_detail": monthly_detail,
                               "mz_detail": mz_detail}
    return all_frames, per_split, summary


def _np(t) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy().reshape(-1)
    return np.asarray(t, dtype="float64").reshape(-1)


def _linear_components(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """线性模型的 (mu, log_var, var)，走统一 predict_components 接口。"""
    mu, log_var, var = model.predict_components(np.asarray(X, dtype="float64"))
    return (np.asarray(mu, dtype="float64").reshape(-1),
            np.asarray(log_var, dtype="float64").reshape(-1),
            np.asarray(var, dtype="float64").reshape(-1))


def concat_frames(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """合并三切分预测表为一张 §16.2 parquet 表。"""
    return pd.concat([frames[s] for s in SPLIT_ORDER], ignore_index=True)
