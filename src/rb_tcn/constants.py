"""全局常量：路径、种子、特征集合、目标定义（规格书 §3、§7.8、§8）。"""

from __future__ import annotations

import math
from pathlib import Path

# ── 项目根目录与数据/产物目录（规格书 §5）─────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_RAW_RB = DATA_RAW / "rb"
DATA_RAW_I = DATA_RAW / "i"
DATA_RAW_J = DATA_RAW / "j"
DATA_INTERIM = DATA_DIR / "interim"
DATA_PROCESSED = DATA_DIR / "processed"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_SCALERS = ARTIFACTS_DIR / "scalers"
ARTIFACTS_MODELS = ARTIFACTS_DIR / "models"
ARTIFACTS_MODELS_V0 = ARTIFACTS_MODELS / "version0"
ARTIFACTS_MODELS_V1 = ARTIFACTS_MODELS / "version1"
ARTIFACTS_MODELS_V2 = ARTIFACTS_MODELS / "version2"
ARTIFACTS_OPTUNA = ARTIFACTS_DIR / "optuna"
ARTIFACTS_PREDICTIONS = ARTIFACTS_DIR / "predictions"
ARTIFACTS_METRICS = ARTIFACTS_DIR / "metrics"
ARTIFACTS_BACKTESTS = ARTIFACTS_DIR / "backtests"
ARTIFACTS_FIGURES = ARTIFACTS_DIR / "figures"
RUN_MANIFESTS = ARTIFACTS_DIR / "run_manifests"

LOGS_DIR = PROJECT_ROOT / "logs"

CONFIG_DIR = PROJECT_ROOT / "configs"

# ── 随机种子（规格书 §3）────────────────────────────────────────────
DEFAULT_SEED = 28
MULTISEED_SEEDS = [28, 32768, 20260731]

# ── 特征集合（规格书 §7.8；configs/features.yaml 可覆盖）──────────────
MEAN_FEATURES = [
    "momentum_5",
    "momentum_20",
    "term_structure",
    "basis_momentum",
    "virtual_steel_margin_adj",
]

VAR_FEATURES = [
    "volatility_5",
    "volatility_20",
    "intraday_range",
    "term_structure",
    "virtual_steel_margin_adj",
]

JOINT_FEATURES = [
    "momentum_5",
    "momentum_20",
    "volatility_5",
    "volatility_20",
    "intraday_range",
    "term_structure",
    "basis_momentum",
    "virtual_steel_margin_adj",
]

# ── 目标与方差钳制（规格书 §8、§13.2、§18.2）────────────────────────
RETURN_HORIZON = 5
VARIANCE_FLOOR = 1.0e-8
LOG_VAR_MIN = math.log(VARIANCE_FLOOR)  # -18.420680743952367
LOG_VAR_MAX = math.log(1.0)  # 0.0

# ── 合约集合（规格书 §6.2）───────────────────────────────────────────
# 螺纹钢主力月 {1,5,10} -> 铁矿/焦炭对应月 {1,5,9}（§6.6）
CALENDAR_PRODUCT = "RB"
PRODUCT_MONTHS = {
    "RB": [1, 5, 10],
    "I": [1, 5, 9],
    "J": [1, 5, 9],
}
# 螺纹钢主力月 -> 铁矿/焦炭对应月
MATCHED_MONTH = {1: 1, 5: 5, 10: 9}

# ── 模型名常量 ─────────────────────────────────────────────────────
MODEL_0A = "model_0A"
MODEL_0B = "model_0B"
MODEL_1A = "model_1A"
MODEL_1B = "model_1B"
MODEL_2A = "model_2A"
MULTISEED_1A = ["model_1A1", "model_1A2", "model_1A3"]
MULTISEED_1B = ["model_1B1", "model_1B2", "model_1B3"]
MULTISEED_2 = ["model_2B", "model_2C", "model_2D"]


def get_git_commit() -> str | None:
    """返回仓库 HEAD commit（非 git 仓库时返回 None，§16.1 git_commit 字段）。"""
    try:
        import subprocess
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(PROJECT_ROOT), timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None
