"""评价指标子包（规格书 §14）。

- regression_metrics：MSE / RankIC / RankICIR / Coverage
- mincer_zarnowitz：方差水平 MZ 回归
- predictor：统一推理 -> §16.2 预测表 + 各切分指标汇总
- reporter：终端表格与指标 JSON 输出
"""

from .mincer_zarnowitz import MZResult, mincer_zarnowitz
from .predictor import SPLIT_ORDER, concat_frames, predict_model
from .regression_metrics import (coverage, monthly_rankic_series, mse, rankic,
                                 rankicir)

__all__ = [
    "MZResult",
    "mincer_zarnowitz",
    "coverage",
    "monthly_rankic_series",
    "mse",
    "rankic",
    "rankicir",
    "predict_model",
    "concat_frames",
    "SPLIT_ORDER",
]
