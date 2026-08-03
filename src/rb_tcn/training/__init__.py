"""training 子包：损失、早停、checkpoint、训练器（规格书 §11-§13、§16）。"""

from .early_stopping import EarlyStopping
from .losses import gaussian_nll_loss, mse_loss
from .optuna_runner import (MODEL_LABELS, build_scaled_bundles, build_study,
                            define_search_space, run_search, scaled_sample_counts,
                            trials_table)

__all__ = [
    "EarlyStopping",
    "gaussian_nll_loss",
    "mse_loss",
    "MODEL_LABELS",
    "build_scaled_bundles",
    "build_study",
    "define_search_space",
    "run_search",
    "scaled_sample_counts",
    "trials_table",
]
