"""TCN 结构测试（规格书 §21.1 第 9 条、§11）。

- 输入输出维度 [B, C, L] -> [B, 1]。
- 因果性：输出时间步只依赖 <=t 输入。
- dilation 自动生成 [1, 2, 4, ...]；感受野公式。
- 残差连接、weight_norm、双头结构、冻结/解冻。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rb_tcn.models import DualHeadTCN, SingleHeadTCN, TCNStack, TemporalBlock
from rb_tcn.models.tcn_blocks import tcn_receptive_field


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(28)


class TestTemporalBlock:
    def test_receptive_field(self):
        for k, d in ((3, 1), (3, 2), (3, 4)):
            block = TemporalBlock(4, 8, kernel_size=k, dilation=d)
            assert block.receptive_field() == 1 + (k - 1) * d

    def test_output_length_preserved(self):
        block = TemporalBlock(4, 8, kernel_size=3, dilation=2)
        x = torch.randn(2, 4, 20)
        y = block(x)
        assert tuple(y.shape) == (2, 8, 20)

    def test_uses_weight_norm(self):
        block = TemporalBlock(4, 8)
        # weight_norm 参数化权重：暴露 weight_g / weight_v
        assert hasattr(block.conv1, "weight_g") and hasattr(block.conv1, "weight_v")

    def test_residual_shortcut_channels(self):
        block = TemporalBlock(4, 8)  # 通道不一致 -> 1x1 投影
        assert block.downsample is not None
        block2 = TemporalBlock(8, 8)  # 通道一致 -> 恒等
        assert block2.downsample is None


class TestTCNStack:
    def test_dilations_auto(self):
        stack = TCNStack([4, 16, 32, 16])
        assert stack.dilations == [1, 2, 4]

    def test_output_shape(self):
        stack = TCNStack([4, 16, 32, 16], dropout=0.1)
        x = torch.randn(3, 4, 20)
        assert tuple(stack(x).shape) == (3, 16, 20)

    def test_receptive_field_formula(self):
        # [4,16,32,16] 三层：1 + 2*(2^3 - 1) = 15
        stack = TCNStack([4, 16, 32, 16], kernel_size=3)
        assert stack.receptive_field() == 15
        assert tcn_receptive_field([4, 16, 32, 16], 3) == 15
        assert tcn_receptive_field([4, 16, 32, 16, 16], 3) == 31

    def test_bad_channels(self):
        with pytest.raises(ValueError):
            TCNStack([4])


class TestCausality:
    def test_causal_output_does_not_depend_on_future(self):
        """扰动 t' > t 的输入不影响输出时间步 t（因果性核心）。"""
        torch.manual_seed(7)
        stack = TCNStack([3, 8, 8], kernel_size=3, dropout=0.0)
        stack.eval()
        L = 20
        x = torch.randn(1, 3, L)
        with torch.inference_mode():
            y_orig = stack(x)[0, :, :]
        # 只扰动最后一个时间步 -> 前 L-1 个输出必须不变
        x_pert = x.clone()
        x_pert[0, :, -1] += 1.0
        with torch.inference_mode():
            y_pert = stack(x_pert)[0, :, :]
        assert torch.allclose(y_orig[:, : L - 1], y_pert[:, : L - 1], atol=1e-6)


class TestSingleHeadTCN:
    def test_mean_head_output(self):
        m = SingleHeadTCN([5, 16, 32, 16], head="mean")
        assert tuple(m(torch.randn(4, 5, 20)).shape) == (4, 1)

    def test_var_head_output_and_floor(self):
        m = SingleHeadTCN([5, 16, 32, 16, 16], head="var", variance_floor=1e-8)
        var = m.forward_var(torch.randn(4, 5, 20))
        assert tuple(var.shape) == (4, 1)
        assert (var >= 1e-8).all()

    def test_var_head_clamp(self):
        m = SingleHeadTCN([5, 16], head="var", variance_floor=1e-8)
        # 注入极大 log_var 输出，验证上限钳制 log(1)=0
        m.out_linear.weight.data.fill_(5.0)
        m.out_linear.bias.data.fill_(0.0)
        var = m.forward_var(torch.randn(2, 5, 20))
        assert float(var.max()) <= 1.0 + 1e-6
        assert float(var.min()) >= 1e-8

    def test_receptive_field(self):
        m = SingleHeadTCN([5, 16, 32, 16], head="mean")
        assert m.receptive_field() == 15


class TestDualHeadTCN:
    def test_outputs(self):
        m = DualHeadTCN([8, 16, 32, 16])
        x = torch.randn(4, 8, 20)
        mu, raw_lv = m.forward_raw(x)
        assert tuple(mu.shape) == (4, 1)
        assert tuple(raw_lv.shape) == (4, 1)
        assert tuple(m.forward_var(x).shape) == (4, 1)

    def test_var_head_architecture(self):
        """log_var 头 = Linear(out,16) + SiLU + Linear(16,1)。"""
        m = DualHeadTCN([8, 16, 32, 16])
        assert isinstance(m.log_var_head[0], torch.nn.Linear)
        assert isinstance(m.log_var_head[1], torch.nn.SiLU)
        assert isinstance(m.log_var_head[2], torch.nn.Linear)
        assert m.log_var_head[0].out_features == 16
        assert m.log_var_head[2].out_features == 1

    def test_freeze_unfreeze(self):
        m = DualHeadTCN([8, 16, 32, 16])
        m.freeze_var_head()
        assert m.head_frozen()
        assert all(not p.requires_grad for p in m.log_var_head.parameters())
        assert all(p.requires_grad for p in m.tcn.parameters())
        m.unfreeze_var_head()
        assert not m.head_frozen()

    def test_var_floor_and_clamp(self):
        m = DualHeadTCN([8, 16], variance_floor=1e-8)
        # 强制 log_var 头输出大值
        m.log_var_head[-1].weight.data.fill_(5.0)
        m.log_var_head[-1].bias.data.fill_(0.0)
        var = m.forward_var(torch.randn(3, 8, 20))
        assert float(var.max()) <= 1.0 + 1e-6
        assert float(var.min()) >= 1e-8
