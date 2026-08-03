"""日志与运行清单：双输出日志、唯一 run_id、RunManifest 追踪（规格书 §20.1、§15）。"""

from __future__ import annotations

import json
import logging
import secrets
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Config
from .constants import RUN_MANIFESTS, LOGS_DIR
from .reproducibility import get_environment_info, set_global_seed

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_LOGGER_NAME = "rb_tcn"


def make_run_id() -> str:
    """生成唯一 run_id：本地时间戳 + 6 位随机十六进制。"""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{secrets.token_hex(3)}"


def setup_logging(
    log_dir: Path | str = LOGS_DIR,
    *,
    run_id: str | None = None,
    log_level: str = "INFO",
    console: bool = True,
) -> tuple[logging.Logger, str, Path]:
    """配置根 logger（控制台 + 文件双输出）。

    Returns:
        (logger, run_id, log_file_path)
    """
    run_id = run_id or make_run_id()
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.handlers.clear()  # 避免重复 handler

    formatter = logging.Formatter(_LOG_FORMAT)

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    log_file = log_dir_path / f"{run_id}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    logger.info("logging initialized: run_id=%s log_file=%s level=%s",
                run_id, log_file, log_level)
    return logger, run_id, log_file


class RunManifest:
    """运行清单：记录配置快照、环境、产物路径与状态，存为 JSON（§20.1、§16.1）。"""

    def __init__(
        self,
        run_id: str,
        *,
        run_name: str = "",
        manifest_dir: Path | str = RUN_MANIFESTS,
        configs: dict[str, Config] | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ):
        self.run_id = run_id
        self.run_name = run_name
        self.manifest_dir = Path(manifest_dir)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)

        self._data: dict[str, Any] = {
            "run_id": run_id,
            "run_name": run_name,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "command": shlex.join(sys.argv),
            "cwd": str(Path.cwd()),
            "seed": seed,
            "configs": {name: cfg.to_dict() for name, cfg in (configs or {}).items()},
            "environment": get_environment_info(),
            "outputs": {},
            "metrics": {},
            "notes": {},
        }
        if extra:
            self._data["notes"].update(extra)

    # ── 修改入口 ────────────────────────────────────────────────────
    def add_output(self, kind: str, path: Path | str) -> "RunManifest":
        self._data["outputs"][kind] = str(Path(path))
        return self

    def add_metric(self, name: str, value: Any) -> "RunManifest":
        self._data["metrics"][name] = value
        return self

    def add_note(self, key: str, value: Any) -> "RunManifest":
        self._data["notes"][key] = value
        return self

    def finish(self, status: str = "success", **metrics: Any) -> "RunManifest":
        """结束运行：状态 success/failed，可附带最终指标。"""
        self._data["status"] = status
        self._data["finished_at"] = datetime.now(timezone.utc).isoformat()
        self._data["metrics"].update(metrics)
        return self.save()

    def save(self) -> "RunManifest":
        (self.manifest_dir / f"{self.run_id}.json").write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return self

    @property
    def path(self) -> Path:
        return self.manifest_dir / f"{self.run_id}.json"

    def to_dict(self) -> dict[str, Any]:
        return self._data


def init_run(
    run_name: str,
    *,
    seed: int,
    deterministic: bool = True,
    configs: dict[str, Config] | None = None,
    log_dir: Path | str = LOGS_DIR,
    manifest_dir: Path | str = RUN_MANIFESTS,
    log_level: str = "INFO",
    extra: dict[str, Any] | None = None,
) -> tuple[logging.Logger, RunManifest]:
    """一键初始化一次运行：日志 + 运行清单 + 全局种子。

    Args:
        deterministic: 透传给 :func:`set_global_seed`。搜参等长流程可关
            （种子仍固定，仅关闭确定性算法，速度提升约 50 倍；正式训练必须
            保持 True，见 PROGRESS Phase 5.8）。

    Returns:
        (logger, manifest)
    """
    logger, run_id, _ = setup_logging(log_dir=log_dir, log_level=log_level)
    seed_meta = set_global_seed(seed, deterministic=deterministic)
    manifest = RunManifest(
        run_id,
        run_name=run_name,
        manifest_dir=manifest_dir,
        configs=configs,
        seed=seed,
        extra=extra,
    )
    manifest.add_note("seed_meta", seed_meta)
    logger.info("run %s (%s) started, seed=%d, manifest=%s",
                run_name, run_id, seed, manifest.path)
    return logger, manifest
