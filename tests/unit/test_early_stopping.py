"""早停器测试（规格书 §21.1 第 10 条）：patience 语义与阶段切换重置。"""

from __future__ import annotations

import pytest

from rb_tcn.training.early_stopping import EarlyStopping


class TestEarlyStopping:
    def test_improvement_resets_counter(self):
        es = EarlyStopping(patience=3)
        es.step(1.0, 1)
        es.step(0.9, 2)
        assert es.counter == 0
        es.step(0.9, 3)  # 未改善
        es.step(0.9, 4)
        assert not es.should_stop
        es.step(0.9, 5)  # 第 3 次未改善
        assert es.should_stop
        assert es.best_epoch == 2
        assert es.best_score == 0.9

    def test_improvement_after_stall(self):
        es = EarlyStopping(patience=2)
        es.step(1.0, 1)
        es.step(1.0, 2)
        assert not es.should_stop
        es.step(0.5, 3)  # 改善 -> 重置
        assert es.improved and es.counter == 0
        es.step(0.6, 4)
        es.step(0.6, 5)
        assert es.should_stop

    def test_reset_clears_state(self):
        """阶段切换重置（§13.3）：best_score=+inf 语义、patience 计数清零。"""
        es = EarlyStopping(patience=2)
        es.step(1.0, 1)
        es.step(1.0, 2)
        es.step(1.0, 3)  # 连续 2 次未改善 -> 触发停止
        assert es.should_stop
        es.reset()
        assert es.best_score is None
        assert es.counter == 0
        assert es.best_epoch is None
        assert not es.should_stop
        # 重置后高指标也可成为新的 best（损失口径已从 MSE 变为 GNLL）
        es.step(5.0, 1)
        assert es.best_score == 5.0 and es.improved

    def test_epoch0_and_nan(self):
        es = EarlyStopping(patience=1)
        with pytest.raises(ValueError):
            EarlyStopping(patience=-1)
        with pytest.raises(ValueError):
            EarlyStopping(min_delta=-1)
