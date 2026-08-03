"""可复现性：全局种子、环境信息、DataLoader 确定性工具（规格书 §3.1、§20.3）。"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import platform
import random
import sys
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_global_seed(seed: int, deterministic: bool = True) -> dict[str, Any]:
    """设置全局随机种子；默认启用确定性算法。

    - ``PYTHONHASHSEED`` 必须在进程启动前设置，这里仅记录警告（§3.1）。
    - CuBLAS 确定性工作区（§3.1）：不设置时 ``use_deterministic_algorithms``
      只警告不保证位级可复现；须在 cuBLAS 句柄创建（首次 GPU 算子调用）前设置。
    - 若某 CUDA 算子不支持确定性模式，记录警告并在返回的运行元数据中标记。

    Args:
        deterministic: 是否启用确定性算法。True（默认）时 ``use_deterministic_algorithms``
            与 ``cudnn.deterministic`` 生效，位级可复现但 **cuDNN 卷积慢约 50 倍**
            （RTX 4060 实测 97.5ms vs 1.9ms/step，见 PROGRESS Phase 5.8）。
            Optuna 搜参等长流程可传 False：仅关闭确定性算法（种子仍固定、
            DataLoader shuffle 仍可复现），换取 1.9ms/step 的搜索速度；
            选参后的正式训练必须恢复 True（§3.1、§22.5）。
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic  # 快速模式用 autotuner

    deterministic_applied = True
    warnings: list[str] = []
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as exc:  # 极老版本或无警告参数
            deterministic_applied = False
            warnings.append(f"use_deterministic_algorithms unavailable: {exc!r}")
            logger.warning("deterministic algorithms unavailable: %r", exc)

    if "PYTHONHASHSEED" not in os.environ:
        warnings.append(
            "PYTHONHASHSEED was not set before process start; string hashing "
            "may not be reproducible across processes"
        )

    meta = {
        "seed": seed,
        "deterministic": deterministic,
        "deterministic_algorithms_applied": deterministic_applied,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "warnings": warnings,
    }
    logger.info("global seed set: %s", meta)
    return meta


def make_worker_init_fn(seed: int):
    """DataLoader ``worker_init_fn``：子进程 worker 的 numpy/random 种子。"""

    def _worker_init_fn(worker_id: int) -> None:
        np.random.seed((seed + worker_id) % (2**32))
        random.seed(seed + worker_id)

    return _worker_init_fn


def make_dataloader_generator(seed: int) -> torch.Generator:
    """DataLoader ``generator``：保证洗牌顺序可复现。"""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def get_environment_info() -> dict[str, Any]:
    """收集 Python / PyTorch / CUDA / 关键库版本与显卡信息，写入运行清单与 checkpoint。"""

    def _version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "numpy_version": _version("numpy"),
        "pandas_version": _version("pandas"),
        "pyarrow_version": _version("pyarrow"),
        "akshare_version": _version("akshare"),
        "optuna_version": _version("optuna"),
        "scipy_version": _version("scipy"),
        "scikit_learn_version": _version("scikit-learn"),
        "pyyaml_version": _version("PyYAML"),
    }
    return info
