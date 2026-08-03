"""配置加载：YAML -> Config 对象，属性访问、校验与快照（规格书 §5、§18）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import yaml


class Config:
    """薄封装 dict 的配置对象：``cfg.train_start`` 等价于 ``cfg["train_start"]``。

    嵌套 dict 在访问时自动包装为 Config，``to_dict()`` 还原为纯 dict。
    """

    def __init__(self, data: dict[str, Any] | None = None, *, path: Path | str | None = None,
                 label: str = "config"):
        object.__setattr__(self, "_data", dict(data or {}))
        object.__setattr__(self, "path", Path(path) if path else None)
        object.__setattr__(self, "label", label)

    def __getattr__(self, key: str) -> Any:
        # 仅在常规属性查找失败时调用
        data = object.__getattribute__(self, "_data")
        if key in data:
            value = data[key]
            return Config(value) if isinstance(value, dict) else value
        raise AttributeError(f"Config {self.label!r} has no key {key!r}")

    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        return Config(value) if isinstance(value, dict) else value

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __repr__(self) -> str:
        return f"Config({self.label}, keys={sorted(self._data)})"

    def get(self, key: str, default: Any = None) -> Any:
        value = self._data.get(key, default)
        return Config(value) if isinstance(value, dict) else value

    def to_dict(self) -> dict[str, Any]:
        """深拷贝为纯 dict（嵌套 Config 一并展开）。"""
        return _unpack(self._data)

    def snapshot(self, path: Path | str) -> Path:
        """将配置快照保存为 YAML（含 path/name 信息注释），返回写入路径。"""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if self.path is not None:
            payload = {"_source": str(self.path), **payload}
        out.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str)


def _unpack(value: Any) -> Any:
    if isinstance(value, Config):
        return _unpack(value._data)
    if isinstance(value, dict):
        return {k: _unpack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unpack(v) for v in value]
    return value


def load_config(path: Path | str, *, name: str | None = None) -> Config:
    """加载 YAML 配置文件。文件必须存在且根节点为映射。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"config file not found: {p}")
    with open(p, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"config file root must be a mapping: {p}")
    return Config(raw, path=p, label=name or p.stem)


def load_configs(paths: dict[str, Path | str]) -> dict[str, Config]:
    """批量加载配置，键为逻辑名（如 "data"、"targets"）。"""
    return {key: load_config(path, name=key) for key, path in paths.items()}


def validate_required(config: Config, keys: Iterable[str], *, where: str = "config") -> None:
    """校验必需键存在，缺失时抛 KeyError 并带上下文。"""
    missing = [k for k in keys if k not in config]
    if missing:
        raise KeyError(f"{where} is missing required keys: {missing}")


def save_json(path: Path | str, payload: dict[str, Any]) -> Path:
    """写 JSON（utf-8，缩进 2），自动建目录。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    return out
