"""DataLoader 工厂（规格书 §3.1、§20.3）。

- 显式 generator 与 worker_init_fn，保证多进程取数可复现。
- 默认 ``num_workers=0``（Windows 避免多进程问题，§20.3）。
- 单 GPU trial 串行执行，不在 GPU 上并行多个 DataLoader 批次。
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def make_dataloader_generator(seed: int) -> torch.Generator:
    """创建受控种子的 DataLoader 采样 generator（shuffle 顺序可复现）。"""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def make_worker_init_fn(seed: int):
    """worker 初始化：独立随机源（np/torch/random），保证多 worker 可复现。"""

    def _init_fn(worker_id: int) -> None:
        base = (seed + worker_id * 1000) % (2**31)
        random.seed(base)
        np.random.seed(base)
        torch.manual_seed(base)

    return _init_fn


def make_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int = 28,
    num_workers: int = 0,
    drop_last: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    """构建可复现 DataLoader。

    Args:
        dataset: 任意 torch Dataset（TabularDataset / SequenceDataset）。
        batch_size: 批大小（固定 64，规格书 §11.1）。
        shuffle: 是否打乱（训练 True，验证/测试 False）。
        seed: 采样与 worker 的随机种子。
        num_workers: 默认 0（Windows 兼容，§20.3）。
        drop_last: 训练按需丢弃不完整尾批；验证/测试必须 False。
        pin_memory: 是否启用 pin memory（默认 False，CPU 上无意义）。

    Returns:
        配置好的 DataLoader；shuffle 时使用显式 generator。
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    generator = make_dataloader_generator(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=make_worker_init_fn(seed) if num_workers > 0 else None,
        pin_memory=pin_memory,
    )
