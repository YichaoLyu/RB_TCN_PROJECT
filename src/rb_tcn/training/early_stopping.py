"""早停（规格书 §12.1、§13.3）。

- 版本 1：max_epoch=100，patience=15，监控验证集 MSE。
- 版本 2 阶段 1：patience=5，监控验证集 MSE；阶段 2：patience=15，监控验证集 GNLL。
- 切换阶段时必须重置 best_score=+inf、patience 计数与最佳 checkpoint 状态
  （规格书 §13.3 最后一条）——因此 EarlyStopping 提供 ``reset()``。
- 早停只是停止训练，不是 pruning；trial 指标仍完整计算（规格书 §15.1）。
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class EarlyStopping:
    """基于验证指标最小化的早停器。

    语义：连续 ``patience`` 个 epoch 验证指标未下降即停止（"未下降"按严格
    小于判断，与需求"连续 15 个 epoch 损失函数未下降则自动停止"一致）。
    每次登记更优指标时刷新 best_score 与 patience 计数，并置
    ``is_best_epoch`` 标志，训练器据此保存/恢复 checkpoint。
    """

    def __init__(self, patience: int = 15, *, min_delta: float = 0.0,
                 name: str = "early_stopping"):
        if patience < 0:
            raise ValueError(f"patience must be >= 0, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.name = name
        self.best_score: float | None = None
        self.counter = 0
        self.best_epoch: int | None = None
        self.should_stop = False
        self.is_best_epoch = False

    def reset(self) -> "EarlyStopping":
        """阶段切换时重置全部状态（§13.3）：best_score=+inf 语义、计数清零。"""
        self.best_score = None
        self.counter = 0
        self.best_epoch = None
        self.should_stop = False
        self.is_best_epoch = False
        logger.info("%s: state reset (best_score=+inf, patience counter=0)", self.name)
        return self

    def step(self, score: float, epoch: int) -> None:
        """登记一个 epoch 的验证指标。"""
        if self.best_score is None or score < self.best_score - self.min_delta:
            self.best_score = float(score)
            self.counter = 0
            self.best_epoch = int(epoch)
            self.is_best_epoch = True
        else:
            self.counter += 1
            self.is_best_epoch = False
            self.should_stop = self.counter >= self.patience

    @property
    def improved(self) -> bool:
        return self.is_best_epoch

    def __repr__(self) -> str:
        return (f"EarlyStopping({self.name}, best={self.best_score}, "
                f"epoch={self.best_epoch}, counter={self.counter}, "
                f"stop={self.should_stop})")
