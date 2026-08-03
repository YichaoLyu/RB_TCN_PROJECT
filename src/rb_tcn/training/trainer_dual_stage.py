"""双头 TCN 两阶段训练器（规格书 §13.3）。

阶段 1（均值预训练）：
- 冻结方差头（``model.freeze_var_head()``），损失 MSE（对 y_return_5d）。
- max_epoch=30、lr=base_lr、patience=5，监控验证集 MSE。
- 阶段结束恢复该阶段最佳共享层与均值头权重（§13.3 第 1 条最后一句）。

阶段 2（联合训练）：
- 解冻全部参数，重新创建优化器（方差头参数加入，§13.3 第 2 条）。
- 损失 GNLL（对 y_return_5d），max_epoch=70、lr=base_lr*decay_factor、
  patience=15，监控验证集 GNLL。
- 切换阶段时早停器 reset（best_score=+inf、patience 计数与最佳状态重置），
  避免损失口径从 MSE 变为 GNLL 造成错误早停（§13.3 最后一条）。
- 阶段结束恢复验证集 GNLL 最佳权重。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from ..constants import LOG_VAR_MAX, LOG_VAR_MIN, VARIANCE_FLOOR
from .early_stopping import EarlyStopping
from .losses import gaussian_nll_loss, mse_loss

logger = logging.getLogger(__name__)


@dataclass
class StageResult:
    stage: int
    best_epoch: int | None
    best_valid_metric: float | None
    epochs_run: int
    stop_reason: str
    history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "best_epoch": self.best_epoch,
            "best_valid_metric": self.best_valid_metric,
            "epochs_run": self.epochs_run,
            "stop_reason": self.stop_reason,
            "history": self.history,
        }


@dataclass
class DualTrainResult:
    model_name: str
    stage1: StageResult
    stage2: StageResult
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "stage1": self.stage1.to_dict(),
            "stage2": self.stage2.to_dict(),
            "elapsed_sec": round(self.elapsed_sec, 3),
        }


def _run_stage(
    model: nn.Module,
    train_loader,
    valid_loader,
    *,
    stage: int,
    device: torch.device,
    max_epoch: int,
    patience: int,
    lr: float,
    weight_decay: float,
    verbose: bool,
    frozen_var_head: bool,
    model_label: str,
    log_var_bounds: tuple[float, float],
    variance_floor: float,
) -> StageResult:
    if frozen_var_head:
        model.freeze_var_head()
    else:
        model.unfreeze_var_head()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    es = EarlyStopping(patience=patience, name=f"{model_label}/stage{stage}")
    history: list[dict[str, float]] = []
    stop_reason = f"max_epoch={max_epoch} reached"

    for epoch in range(1, max_epoch + 1):
        model.train()
        train_losses: list[float] = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if stage == 1:
                pred = model(x)  # 均值头
                loss = mse_loss(pred, y)
            else:
                mu, raw_log_var = model.forward_raw(x)
                loss = gaussian_nll_loss(mu, raw_log_var, y,
                                         log_var_min=log_var_bounds[0],
                                         log_var_max=log_var_bounds[1],
                                         variance_floor=variance_floor)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        valid_losses: list[float] = []
        with torch.inference_mode():
            for x, y in valid_loader:
                x, y = x.to(device), y.to(device)
                if stage == 1:
                    pred = model(x)
                    vloss = mse_loss(pred, y)
                else:
                    mu, raw_log_var = model.forward_raw(x)
                    vloss = gaussian_nll_loss(mu, raw_log_var, y,
                                              log_var_min=log_var_bounds[0],
                                              log_var_max=log_var_bounds[1],
                                              variance_floor=variance_floor)
                valid_losses.append(float(vloss.cpu()))

        train_l = float(np.mean(train_losses))
        valid_l = float(np.mean(valid_losses))
        es.step(valid_l, epoch)
        history.append({"epoch": epoch, "train_loss": train_l,
                        "valid_loss": valid_l})
        if es.improved:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        monitor = "valid_mse" if stage == 1 else "valid_gnll"
        if verbose and (epoch % 5 == 0 or es.should_stop or epoch == 1):
            logger.info("%s stage%d epoch %3d | train_loss=%.6f | %s=%.6f | best=%s (ep %s)",
                        model_label, stage, epoch, train_l, monitor, valid_l,
                        f"{es.best_score:.6f}" if es.best_score is not None else "-",
                        es.best_epoch)

        if es.should_stop:
            stop_reason = (f"early stop after {es.counter} non-improving epochs "
                           f"(patience={patience})")
            break

    model.load_state_dict(best_state)  # 恢复本阶段最佳权重
    return StageResult(stage=stage, best_epoch=es.best_epoch, best_valid_metric=es.best_score,
                       epochs_run=epoch, stop_reason=stop_reason, history=history)


def train_dual_stage(
    model: nn.Module,
    train_loader,
    valid_loader,
    *,
    model_name: str,
    device: torch.device,
    seed: int,
    base_lr: float = 5e-4,
    decay_factor: float = 0.1,
    stage1_max_epoch: int = 30,
    stage1_patience: int = 5,
    stage2_max_epoch: int = 70,
    stage2_patience: int = 15,
    weight_decay: float = 0.0,
    verbose: bool = True,
    log_var_bounds: tuple[float, float] = (LOG_VAR_MIN, LOG_VAR_MAX),
    variance_floor: float = VARIANCE_FLOOR,
) -> DualTrainResult:
    """两阶段训练（§13.3），返回结果并恢复阶段 2 最佳权重。

    Args:
        model: DualHeadTCN（置于 device）。
        train_loader / valid_loader: y_return_5d 标签的 DataLoader。
        base_lr: 阶段 1 学习率；阶段 2 学习率 = base_lr * decay_factor。
        stage1_max_epoch / stage1_patience: 阶段 1 上限与耐心（30/5）。
        stage2_max_epoch / stage2_patience: 阶段 2 上限与耐心（70/15）。
        log_var_bounds / variance_floor: 透传给 GNLL。
    """
    t0 = time.perf_counter()
    # 阶段 1：MSE，冻结方差头
    stage1 = _run_stage(
        model, train_loader, valid_loader, stage=1, device=device,
        max_epoch=stage1_max_epoch, patience=stage1_patience, lr=base_lr,
        weight_decay=weight_decay, verbose=verbose, frozen_var_head=True,
        model_label=model_name, log_var_bounds=log_var_bounds,
        variance_floor=variance_floor,
    )
    # 阶段 2：GNLL，解冻全部；早停器在 _run_stage 内新建（等效 best_score 重置）
    stage2 = _run_stage(
        model, train_loader, valid_loader, stage=2, device=device,
        max_epoch=stage2_max_epoch, patience=stage2_patience,
        lr=base_lr * decay_factor, weight_decay=weight_decay,
        verbose=verbose, frozen_var_head=False,
        model_label=model_name, log_var_bounds=log_var_bounds,
        variance_floor=variance_floor,
    )
    model.eval()
    result = DualTrainResult(model_name=model_name, stage1=stage1, stage2=stage2,
                             elapsed_sec=time.perf_counter() - t0)
    logger.info("%s two-stage done: s1 best_ep=%s valid_mse=%.6f | s2 best_ep=%s "
                "valid_gnll=%.6f | %.1fs",
                model_name, stage1.best_epoch, stage1.best_valid_metric or float("nan"),
                stage2.best_epoch, stage2.best_valid_metric or float("nan"),
                result.elapsed_sec)
    return result
