"""单头 TCN 训练器（规格书 §12.1）：MSE、AdamW(weight_decay=0)、无 LR 调度。

- 早停监控验证集 MSE，patience=15，max_epoch=100（配置可覆盖）。
- 每个 epoch 验证集指标下降时保存最佳状态；训练结束恢复最佳权重
  （``model.load_state_dict(best_state)``），保证保存的 checkpoint 即最优。
- 返回结构化结果：每 epoch 指标、最佳 epoch/指标、停止原因、训练时长。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from .early_stopping import EarlyStopping
from .losses import mse_loss

logger = logging.getLogger(__name__)


@dataclass
class SingleTrainResult:
    model_name: str
    best_epoch: int | None
    best_valid_metric: float | None
    epochs_run: int
    stop_reason: str
    elapsed_sec: float
    history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "best_epoch": self.best_epoch,
            "best_valid_metric": self.best_valid_metric,
            "epochs_run": self.epochs_run,
            "stop_reason": self.stop_reason,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "history": self.history,
        }


def _to_device(batch, device: torch.device):
    x, y = batch
    return x.to(device), y.to(device)


def train_single(
    model: nn.Module,
    train_loader,
    valid_loader,
    *,
    model_name: str,
    device: torch.device,
    seed: int,
    max_epoch: int = 100,
    patience: int = 15,
    base_lr: float = 5e-4,
    weight_decay: float = 0.0,
    loss_fn: Callable = mse_loss,
    verbose: bool = True,
    metric_name: str = "valid_mse",
) -> SingleTrainResult:
    """训练单头模型（MSE，早停），返回最佳状态并恢复到模型。

    Args:
        model: 已构建（权重随机化由调用方种子控制）并置于 device 的模型。
        train_loader / valid_loader: 训练/验证 DataLoader（batch_size=64）。
        model_name: 日志与结果标识。
        device / seed: 运行设备与种子（日志用）。
        max_epoch: 最大 epoch 数（版本 1 默认 100）。
        patience: 早停耐心（版本 1 默认 15）。
        base_lr: AdamW 学习率。
        weight_decay: 默认 0（§12.1）。
        loss_fn: 损失函数（默认 MSE）。
        verbose: 是否打印每 epoch 摘要。
        metric_name: 验证指标名（日志用）。
    """
    t0 = time.perf_counter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr,
                                  weight_decay=weight_decay)
    es = EarlyStopping(patience=patience, name=f"{model_name}/single")

    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []
    stop_reason = f"max_epoch={max_epoch} reached"

    for epoch in range(1, max_epoch + 1):
        model.train()
        train_losses: list[float] = []
        for x, y in train_loader:
            x, y = _to_device((x, y), device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        valid_losses: list[float] = []
        with torch.inference_mode():
            for x, y in valid_loader:
                x, y = _to_device((x, y), device)
                pred = model(x)
                valid_losses.append(float(loss_fn(pred, y).cpu()))
        train_mse = float(np.mean(train_losses))
        valid_mse = float(np.mean(valid_losses))

        es.step(valid_mse, epoch)
        history.append({"epoch": epoch, "train_mse": train_mse,
                        "valid_mse": valid_mse})
        if es.improved:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if verbose and (epoch % 5 == 0 or es.should_stop or epoch == 1):
            logger.info("%s epoch %3d | train_mse=%.6f | %s=%.6f | best=%s (ep %s)",
                        model_name, epoch, train_mse, metric_name, valid_mse,
                        f"{es.best_score:.6f}" if es.best_score is not None else "-",
                        es.best_epoch)

        if es.should_stop:
            stop_reason = f"early stop after {es.counter} non-improving epochs (patience={patience})"
            break

    # 恢复验证指标最佳权重（保存的 checkpoint 即最优）
    model.load_state_dict(best_state)
    model.eval()

    result = SingleTrainResult(
        model_name=model_name,
        best_epoch=es.best_epoch,
        best_valid_metric=es.best_score,
        epochs_run=epoch,
        stop_reason=stop_reason,
        elapsed_sec=time.perf_counter() - t0,
        history=history,
    )
    logger.info("%s done: best_epoch=%s best_%s=%.6f | %s | %.1fs",
                model_name, es.best_epoch, metric_name, es.best_score or float("nan"),
                stop_reason, result.elapsed_sec)
    return result


def predict_tcn(model: nn.Module, loader, device: torch.device) -> np.ndarray:
    """对 DataLoader 全量推理（顺序批次，验证/测试 shuffle=False）。"""
    model.eval()
    out: list[np.ndarray] = []
    with torch.inference_mode():
        for x, _y in loader:
            x = x.to(device)
            out.append(model(x).cpu().numpy())
    return np.concatenate(out, axis=0).reshape(-1)
