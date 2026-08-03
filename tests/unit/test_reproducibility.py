"""Phase 1：全局种子、环境信息与 DataLoader 确定性工具。"""

from __future__ import annotations

import numpy as np
import torch

from rb_tcn.reproducibility import (get_environment_info, make_dataloader_generator,
                                    make_worker_init_fn, set_global_seed)


def _fixed_draw(seed: int) -> torch.Tensor:
    set_global_seed(seed)
    return torch.randn(4, 4)


def test_seed_deterministic_same_draws() -> None:
    a = _fixed_draw(28)
    b = _fixed_draw(28)
    assert torch.equal(a, b)


def test_different_seeds_different_draws() -> None:
    a = _fixed_draw(28)
    b = _fixed_draw(32768)
    assert not torch.equal(a, b)


def test_numpy_and_random_also_seeded() -> None:
    set_global_seed(28)
    n1 = np.random.randn(5)
    set_global_seed(28)
    n2 = np.random.randn(5)
    np.testing.assert_array_equal(n1, n2)


def test_seed_meta_shape() -> None:
    meta = set_global_seed(28)
    assert meta["seed"] == 28
    assert "deterministic_algorithms_applied" in meta
    assert "warnings" in meta


def test_worker_init_fn_deterministic() -> None:
    fn = make_worker_init_fn(28)
    fn(0)
    a = np.random.randn(3)
    fn(0)
    b = np.random.randn(3)
    np.testing.assert_array_equal(a, b)


def test_dataloader_generator_deterministic() -> None:
    g1 = make_dataloader_generator(28)
    g2 = make_dataloader_generator(28)
    perm1 = torch.randperm(10, generator=g1)
    perm2 = torch.randperm(10, generator=g2)
    assert torch.equal(perm1, perm2)


def test_environment_info_contains_key_versions() -> None:
    info = get_environment_info()
    assert info["torch_version"].startswith("2.5")
    assert isinstance(info["cuda_available"], bool)
    assert info["numpy_version"] and info["pandas_version"]
    assert "platform" in info
    assert info["gpu_count"] >= 0
    if info["cuda_available"]:
        assert info["gpu_name"]
