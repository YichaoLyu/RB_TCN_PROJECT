"""线性基线模型测试（规格书 §10、§21.1）。"""

from __future__ import annotations

import numpy as np
import pytest

from rb_tcn.models.linear import LinearBaseline


class TestLinearBaselineFit:
    def test_known_solution(self):
        """手工构造 y = 1 + 2x1 - 3x2，验证 OLS 系数。"""
        rng = np.random.default_rng(42)
        X = rng.standard_normal((500, 2))
        y = 1.0 + 2.0 * X[:, 0] - 3.0 * X[:, 1] + rng.standard_normal(500) * 1e-6
        m = LinearBaseline(target="y_return_5d", feature_names=["a", "b"])
        m.fit(X, y)
        np.testing.assert_allclose(m.intercept, 1.0, atol=1e-3)
        np.testing.assert_allclose(m.coef, [2.0, -3.0], atol=1e-3)

    def test_var_model_output_floor(self):
        """0B：var 输出 >= variance_floor 且钳制上限。"""
        rng = np.random.default_rng(0)
        X = rng.standard_normal((200, 3))
        y = np.log(1e-6 + 1e-2 * X[:, 0] ** 2)  # 很低的对数方差
        m = LinearBaseline(target="y_log_var_5d", feature_names=list("abc"),
                           variance_floor=1e-8)
        m.fit(X, y)
        var = m.predict(X)
        assert (var >= 1e-8).all()
        assert np.isfinite(var).all()
        # 极大输入 -> log_var 被钳制到上限 log(1)=0
        var_big = m.predict(X * 1e6)
        assert (var_big <= 1.0 + 1e-6).all()

    def test_mean_model_components(self):
        m = LinearBaseline(target="y_return_5d", feature_names=["a"])
        m.fit(np.random.randn(50, 1), np.random.randn(50))
        mu, lv, var = m.predict_components(np.random.randn(10, 1))
        assert mu.shape == (10,)
        assert np.isnan(lv).all() and np.isnan(var).all()

    def test_var_model_components(self):
        m = LinearBaseline(target="y_log_var_5d", feature_names=["a"],
                           variance_floor=1e-8)
        m.fit(np.random.randn(50, 1), np.random.randn(50))
        mu, lv, var = m.predict_components(np.random.randn(10, 1))
        assert np.isnan(mu).all()
        assert lv.shape == (10,) and var.shape == (10,)
        assert (var >= 1e-8).all()

    def test_nan_rejected(self):
        m = LinearBaseline(target="y_return_5d", feature_names=["a"])
        with pytest.raises(ValueError):
            m.fit(np.array([[1.0], [np.nan]]), np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            m.fit(np.array([[1.0], [2.0]]), np.array([1.0, np.nan]))

    def test_length_mismatch(self):
        m = LinearBaseline(target="y_return_5d")
        with pytest.raises(ValueError):
            m.fit(np.zeros((5, 2)), np.zeros(4))

    def test_predict_before_fit(self):
        m = LinearBaseline(target="y_return_5d")
        with pytest.raises(RuntimeError):
            m.predict(np.zeros((3, 2)))


class TestLinearSerialization:
    def test_json_roundtrip(self, tmp_path):
        rng = np.random.default_rng(1)
        X = rng.standard_normal((300, 3))
        y = rng.standard_normal(300)
        m = LinearBaseline(target="y_return_5d", feature_names=["a", "b", "c"])
        m.fit(X, y)
        path = tmp_path / "model_0a.json"
        m.save_json(path)
        m2 = LinearBaseline.load_json(path)
        assert m2.feature_names == m.feature_names
        np.testing.assert_allclose(m2.coef, m.coef)
        assert m2.intercept == pytest.approx(m.intercept)
        np.testing.assert_allclose(m2.predict(X), m.predict(X))

    def test_checkpoint_style_dict(self, tmp_path):
        """§16.1 风格 dict（target 在 config 中）也能反序列化。"""
        m = LinearBaseline(target="y_log_var_5d", feature_names=["a"],
                           variance_floor=1e-8)
        m.fit(np.random.randn(100, 1), np.random.randn(100))
        data = m.to_dict()
        data["config"] = {"target": "y_log_var_5d", "variance_floor": 1e-8}
        m2 = LinearBaseline.from_dict(data)
        assert m2.target == "y_log_var_5d"
        np.testing.assert_allclose(m2.coef, m.coef)
