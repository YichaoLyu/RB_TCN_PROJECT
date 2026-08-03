"""指标报告（规格书 §12.6、§13.7、§15.1、§16.2）。

- 终端打印统一格式表格（切分 x 指标）。
- 指标 JSON 持久化（artifacts/metrics/{model_name}_metrics.json）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def format_metric(value: Any) -> str:
    """指标格式化：float 保留 6 位，NaN 显示为 '-'-。"""
    if value is None or (isinstance(value, float) and value != value):
        return "-"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def print_metrics_table(model_name: str, per_split: dict[str, dict],
                        columns: list[str] | None = None) -> None:
    """打印切分 x 指标表格（控制台，UTF-8 安全）。"""
    cols = columns or []
    if not cols:
        # 自动发现列（跳过 _why 等内部键）
        seen: dict[str, Any] = {}
        for m in per_split.values():
            for k, v in m.items():
                if not k.startswith("_") and isinstance(v, (int, float, str)):
                    seen[k] = True
        cols = sorted(seen)
    header = "| split |" + "".join(f" {c} |" for c in cols)
    sep = "|" + "-" * 8 + "|" + "".join("-" * (len(c) + 3) for c in cols) + "|"
    print(header)
    print(sep)
    for split, m in per_split.items():
        row = f"| {split} |" + "".join(f" {format_metric(m.get(c))} |" for c in cols)
        print(row)


def metrics_to_json(model_name: str, summary: dict[str, Any], path: Path | str) -> Path:
    """指标汇总 JSON（含 monthly rankic 明细与 MZ 明细）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(summary, ensure_ascii=False, default=str))
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("metrics json written: %s", out)
    return out
