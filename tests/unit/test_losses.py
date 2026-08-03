"""损失函数测试（规格书 §13.2、§21.1 第 13 条）。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rb_tcn.training.losses import gaussian_nll_loss, mse_loss


class TestMSE:
    def test_scalar_and_shape(self):
        y = torch.tensor([1.0, 2.0, 3.0])
        pred = torch.tensor([1.0, 2.0, 3.0]).reshape(-1, 1)
        assert float(mse_loss(pred, y)) == pytest.approx(0.0)

    def test_target_broadcast(self):
        pred = torch.tensor([[0.0], [2.0]])
        y = torch.tensor([1.0, 1.0])
        assert float(mse_loss(pred, y)) == pytest.approx(1.0)


class TestGNLL:
    def test_known_value(self):
        """GNLL 手工对照：y=0, mu=0, var=1 -> 0.5*log(1) + 0 = 0。"""
        mu = torch.zeros(1, 1)
        log_var = torch.zeros(1, 1)
        y = torch.zeros(1)
        assert float(gaussian_nll_loss(mu, log_var, y)) == pytest.approx(0.0, abs=1e-6)

    def test_matches_direct_formula(self):
        torch.manual_seed(0)
        mu = torch.randn(8, 1)
        log_var = (torch.randn(8, 1) * 0.2) - 2.0  # 全部在钳制区间内
        y = torch.randn(8)
        var = torch.exp(log_var)
        expected = torch.mean(0.5 * (log_var + (y.reshape(-1, 1) - mu) ** 2 / var))
        assert float(gaussian_nll_loss(mu, log_var, y)) == pytest.approx(
            float(expected), rel=1e-5)

    def test_clamp_consistent_with_formula(self):
        """log_var 越界时与「先钳制再手算」一致。"""
        torch.manual_seed(1)
        mu = torch.randn(6, 1)
        log_var = torch.randn(6, 1) * 2.0  # 部分越界
        y = torch.randn(6)
        lv_c = torch.clamp(log_var, np.log(1e-8), 0.0)
        var_c = torch.maximum(torch.exp(lv_c), torch.tensor(1e-8))
        expected = torch.mean(0.5 * (lv_c + (y.reshape(-1, 1) - mu) ** 2 / var_c))
        assert float(gaussian_nll_loss(mu, log_var, y)) == pytest.approx(
            float(expected), rel=1e-5)

    def test_variance_floor_prevents_overflow(self):
        """极端 log_var 被钳制，不产生 inf/NaN。"""
        mu = torch.zeros(1, 1)
        log_var = torch.tensor([[-100.0]])  # exp -> 0，会除零
        y = torch.zeros(1)
        loss = gaussian_nll_loss(mu, log_var, y)
        assert torch.isfinite(loss)
        # log_var=-100 -> clamp 到 log(1e-8)，var=1e-8
        assert float(loss) == pytest.approx(0.5 * np.log(1e-8), rel=1e-3)

    def test_upper_clamp(self):
        mu = torch.zeros(1, 1)
        log_var = torch.tensor([[5.0]])  # clamp 到 0 -> var=1
        y = torch.zeros(1)
        assert float(gaussian_nll_loss(mu, log_var, y)) == pytest.approx(0.0, abs=1e-6)
