"""Phase 1：双输出日志、run_id 与 RunManifest 运行清单。"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from rb_tcn.config import load_config
from rb_tcn.constants import RUN_MANIFESTS
from rb_tcn.logging_utils import RunManifest, init_run, make_run_id, setup_logging


def test_run_id_unique() -> None:
    assert make_run_id() != make_run_id()


def test_setup_logging_writes_file(tmp_path: Path) -> None:
    logger, run_id, log_file = setup_logging(tmp_path / "logs", log_level="INFO")
    logger.info("hello from test")
    assert log_file.exists()
    assert run_id in log_file.name
    text = log_file.read_text(encoding="utf-8")
    assert "hello from test" in text
    assert f"run_id={run_id}" in text


def test_manifest_saves_json(tmp_path: Path) -> None:
    manifest = RunManifest("test_run_001", run_name="smoke", manifest_dir=tmp_path,
                           configs={"data": load_config("configs/data.yaml")}, seed=28)
    manifest.add_output("model", "artifacts/models/version0/x.pt")
    manifest.add_metric("valid_mse", 0.123)
    manifest.finish(status="success")

    path = manifest.path
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["run_id"] == "test_run_001"
    assert payload["status"] == "success"
    assert payload["seed"] == 28
    assert payload["configs"]["data"]["start_date"] == "2018-05-01"
    assert payload["outputs"]["model"].endswith("x.pt")
    assert payload["metrics"]["valid_mse"] == 0.123
    assert "environment" in payload and "torch_version" in payload["environment"]


def test_manifest_default_dir_is_run_manifests() -> None:
    manifest = RunManifest("zz_test_default_dir_zz")
    assert manifest.manifest_dir == RUN_MANIFESTS
    manifest.save()
    assert manifest.path.exists()
    manifest.path.unlink()  # 清理


def test_init_run_wires_seed_and_manifest(tmp_path: Path) -> None:
    logger, manifest = init_run("unit-smoke", seed=28, configs=None,
                                log_dir=tmp_path / "logs", manifest_dir=tmp_path / "manifests")
    a = torch.randn(3)
    logger.info("after-seed draw %s", a)
    manifest.add_note("draw_first", a.tolist())
    manifest.finish()
    assert manifest.path.exists()

    # 重新以同种子初始化，随机数一致
    _, m2 = init_run("unit-smoke-2", seed=28, configs=None,
                     log_dir=tmp_path / "logs", manifest_dir=tmp_path / "manifests")
    assert torch.equal(a, torch.randn(3))
    m2.finish()
