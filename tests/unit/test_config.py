"""Phase 1：配置加载与 12 个 YAML 内容的契约测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rb_tcn.config import Config, load_config, validate_required
from rb_tcn.constants import (JOINT_FEATURES, MEAN_FEATURES, VAR_FEATURES,
                              VARIANCE_FLOOR, LOG_VAR_MIN, LOG_VAR_MAX)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

ALL_CONFIG_FILES = sorted(CONFIG_DIR.glob("*.yaml"))


# ── 基础加载 ──────────────────────────────────────────────────────
def test_all_configs_load() -> None:
    for path in ALL_CONFIG_FILES:
        cfg = load_config(path)
        assert isinstance(cfg.to_dict(), dict), path


def test_all_configs_are_mapping() -> None:
    for path in ALL_CONFIG_FILES:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict), path


def test_config_file_count() -> None:
    assert len(ALL_CONFIG_FILES) == 12


# ── Config 对象行为 ───────────────────────────────────────────────
def test_attribute_access_and_getitem() -> None:
    cfg = Config({"a": 1, "b": {"c": [1, 2]}})
    assert cfg.a == 1
    assert cfg["a"] == 1
    assert cfg.b.c == [1, 2]
    assert cfg.get("missing", "fallback") == "fallback"


def test_missing_key_raises_attribute_error() -> None:
    cfg = Config({"a": 1})
    with pytest.raises(AttributeError):
        _ = cfg.nope


def test_snapshot_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "model_1a.yaml")
    out = cfg.snapshot(tmp_path / "snap.yaml")
    reloaded = load_config(out)
    # snapshot 会注入 _source 元数据键，其余内容应完全一致
    payload = {k: v for k, v in reloaded.to_dict().items() if k != "_source"}
    assert payload == cfg.to_dict()


def test_validate_required_ok() -> None:
    cfg = Config({"train": [1, 2], "test": [3, 4]})
    validate_required(cfg, ["train", "test"])


def test_validate_required_missing() -> None:
    cfg = Config({"train": [1, 2]})
    with pytest.raises(KeyError):
        validate_required(cfg, ["train", "test"])


# ── data.yaml ─────────────────────────────────────────────────────
def test_data_split_boundaries() -> None:
    cfg = load_config(CONFIG_DIR / "data.yaml")
    assert cfg.start_date == "2018-05-01"
    assert cfg.end_date == "2026-06-30"
    assert cfg.train == ["2019-07-01", "2024-06-30"]
    assert cfg.validation == ["2024-07-01", "2025-06-30"]
    assert cfg.test == ["2025-07-01", "2026-06-30"]
    assert cfg.calendar_product == "RB"
    assert cfg.max_forward_fill_days == 5


def test_data_product_months() -> None:
    cfg = load_config(CONFIG_DIR / "data.yaml")
    assert cfg.products.RB.months == [1, 5, 10]
    assert cfg.products.I.months == [1, 5, 9]
    assert cfg.products.J.months == [1, 5, 9]


# ── features.yaml ─────────────────────────────────────────────────
def test_feature_sets_match_constants() -> None:
    cfg = load_config(CONFIG_DIR / "features.yaml")
    assert cfg.mean_features == MEAN_FEATURES
    assert cfg.var_features == VAR_FEATURES
    assert cfg.joint_features == JOINT_FEATURES
    assert len(MEAN_FEATURES) == 5 and len(VAR_FEATURES) == 5 and len(JOINT_FEATURES) == 8


def test_feature_windows() -> None:
    cfg = load_config(CONFIG_DIR / "features.yaml")
    assert cfg.momentum_windows == [5, 20]
    assert cfg.volatility_windows == [5, 20]
    assert cfg.rolling_std_window == 120
    assert cfg.volatility_ddof == 1


# ── targets.yaml ──────────────────────────────────────────────────
def test_targets_defaults() -> None:
    cfg = load_config(CONFIG_DIR / "targets.yaml")
    assert cfg.return_horizon == 5
    assert cfg.return_target == "forward_log_return"
    assert cfg.variance_target == "sum_forward_squared_daily_log_returns"
    assert cfg.variance_floor == VARIANCE_FLOOR
    assert cfg.log_var_min == LOG_VAR_MIN
    assert cfg.log_var_max == LOG_VAR_MAX


# ── 模型配置 ──────────────────────────────────────────────────────
def test_fixed_model_configs() -> None:
    m1a = load_config(CONFIG_DIR / "model_1a.yaml")
    assert m1a.num_channels == [16, 32, 16]
    assert m1a.base_lr == 5e-4
    assert m1a.dropout == 0.23
    assert m1a.seq_len == 20
    assert m1a.max_epoch == 100 and m1a.patience == 15
    assert m1a.batch_size == 64 and m1a.kernel_size == 3
    assert m1a.target == "y_return_5d"

    m1b = load_config(CONFIG_DIR / "model_1b.yaml")
    assert m1b.num_channels == [16, 32, 16, 16]
    assert m1b.target == "y_log_var_5d"

    m2a = load_config(CONFIG_DIR / "model_2a.yaml")
    assert m2a.num_channels == [16, 32, 16]
    assert m2a.decay_factor == 0.1
    assert m2a.stage1.max_epoch == 30 and m2a.stage1.patience == 5
    assert m2a.stage2.max_epoch == 70 and m2a.stage2.patience == 15


def test_linear_model_configs() -> None:
    m0a = load_config(CONFIG_DIR / "model_0a.yaml")
    assert m0a.name == "model_0A"
    assert m0a.fit_intercept is True
    m0b = load_config(CONFIG_DIR / "model_0b.yaml")
    assert m0b.name == "model_0B"


# ── Optuna 配置 ───────────────────────────────────────────────────
def test_optuna_1a_search_space() -> None:
    cfg = load_config(CONFIG_DIR / "optuna_1a.yaml")
    assert cfg.n_trials == 30
    assert cfg.sampler_seed == 28
    ss = cfg.search_space
    assert ss.num_channels.choices == [[16, 32], [16, 32, 16], [16, 32, 64], [16, 32, 64, 32]]
    assert ss.base_lr.low == 1e-4 and ss.base_lr.high == 1e-3 and ss.base_lr.log is True
    assert ss.dropout.choices == [0.1, 0.23, 0.37, 0.5]
    assert ss.seq_len.choices == [10, 20, 30]


def test_optuna_1b_search_space() -> None:
    cfg = load_config(CONFIG_DIR / "optuna_1b.yaml")
    assert cfg.n_trials == 30
    ss = cfg.search_space
    assert ss.num_channels.choices == [[16, 32, 16], [16, 32, 64], [16, 32, 64, 32]]
    assert ss.seq_len.choices == [20, 40, 60]


def test_optuna_2_search_space() -> None:
    cfg = load_config(CONFIG_DIR / "optuna_2.yaml")
    assert cfg.n_trials == 50
    ss = cfg.search_space
    assert ss.num_channels.choices == [[16, 32], [16, 32, 16], [16, 32, 64],
                                       [32, 64, 32], [16, 32, 64, 32]]
    assert ss.decay_factor.low == 0.05 and ss.decay_factor.high == 0.5
    assert ss.seq_len.choices == [10, 20, 30]
