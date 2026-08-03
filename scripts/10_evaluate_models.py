"""统一评价脚本（规格书 §23 Phase 6：统一预测和指标报告）。

用法：
    python scripts/10_evaluate_models.py --all
    python scripts/10_evaluate_models.py --models 1A 2A 2B 1C 2E

行为：
- 读取 artifacts/predictions/*.parquet（§16.2 schema，由 04/05/08/09 生成）。
- 对每个模型在 train/validation/test 三切分上报告：
  * 均值型（0A/1A/1A1-3/1B/1B1-3 的 mu 或 var 侧）：mse / rankic / rankicir
  * 方差型（0B/1B/1B1-3）：mse / mz_alpha / mz_beta（方差水平 MZ，§14.4）
  * 双头型（2A/2B/2C/2D/1C/2E）：gnll / rankic / rankicir / coverage
- 保存统一指标 JSON 至 artifacts/metrics/evaluation_{model}.json。
- 纯预测文件消费，不加载 checkpoint、不推理、不读测试集选择模型（§22.3）。

指标定义与 predict_model 完全一致（月度 RankICIR 不年化、MZ 用 realized_var
对 var 回归、GNLL 同一口径），保证 Phase 4/5 报告与本报告可比。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rb_tcn.config import save_json  # noqa: E402
from rb_tcn.constants import (ARTIFACTS_METRICS, ARTIFACTS_PREDICTIONS,  # noqa: E402
                              DEFAULT_SEED, LOG_VAR_MAX, LOG_VAR_MIN,
                              VARIANCE_FLOOR)
from rb_tcn.evaluation.regression_metrics import (coverage, monthly_rankic_series,  # noqa: E402
                                                  mse, rankic, rankicir)
from rb_tcn.evaluation.mincer_zarnowitz import mincer_zarnowitz  # noqa: E402
from rb_tcn.evaluation.reporter import print_metrics_table  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.models.ensemble import PREDICTION_COLUMNS  # noqa: E402
from rb_tcn.training.losses import gaussian_nll_loss  # noqa: E402

logger = logging.getLogger(__name__)

SPLIT_ORDER = ["train", "validation", "test"]

# 模型名 -> (展示名, kind)
# kind: "mean"（mu 侧）/ "var"（var 侧）/ "dual"（双头联合）
ALL_MODELS: dict[str, str] = {
    # 固定配置（Phase 4/5 重训版）
    "0A": "mean",
    "0B": "var",
    "1A": "mean",
    "1B": "var",
    "2A": "dual",
    # 多种子
    "1A1": "mean", "1A2": "mean", "1A3": "mean",
    "1B1": "var", "1B2": "var", "1B3": "var",
    "2B": "dual", "2C": "dual", "2D": "dual",
    # 集成
    "1C": "dual",
    "2E": "dual",
}

PREDICTION_FILES: dict[str, str] = {
    "0A": "model_0A.parquet",
    "0B": "model_0B.parquet",
    "1A": "model_1A_seed28.parquet",
    "1B": "model_1B_seed28.parquet",
    "2A": "model_2A_seed28.parquet",
    "1A1": "model_1A1_seed28.parquet",
    "1A2": "model_1A2_seed32768.parquet",
    "1A3": "model_1A3_seed20260731.parquet",
    "1B1": "model_1B1_seed28.parquet",
    "1B2": "model_1B2_seed32768.parquet",
    "1B3": "model_1B3_seed20260731.parquet",
    "2B": "model_2B_seed28.parquet",
    "2C": "model_2C_seed32768.parquet",
    "2D": "model_2D_seed20260731.parquet",
    "1C": "model_1C.parquet",
    "2E": "model_2E.parquet",
}


def load_predictions(model: str, pred_dir: Path) -> pd.DataFrame:
    """读取预测表并校验 §16.2 schema。"""
    path = pred_dir / PREDICTION_FILES[model]
    if not path.is_file():
        raise FileNotFoundError(
            f"prediction file not found: {path}\n"
            f"run the corresponding training script first (04/05/08/09)")
    frame = pd.read_parquet(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{model} prediction missing columns: {missing}")
    return frame


def _eval_split(frame: pd.DataFrame, kind: str) -> dict:
    """单个切分的指标（与 predict_model 口径一致，§14）。"""
    y_return = frame["y_return_5d"].to_numpy(dtype="float64")
    dates = pd.to_datetime(frame["date"])
    m: dict = {}

    if kind in ("mean", "dual"):
        mu = frame["mu"].to_numpy(dtype="float64")
        m["mse"] = mse(mu, y_return)
        why: dict = {}
        m["rankic"] = rankic(mu, y_return, why=why)
        m["rankicir"] = rankicir(mu, y_return, dates, why=why)
        m["_why"] = why
        m["_monthly_rankic"] = monthly_rankic_series(
            mu, y_return, dates).to_dict()

    if kind == "var":
        log_var = frame["log_var"].to_numpy(dtype="float64")
        y_log_var = frame["y_log_var_5d"].to_numpy(dtype="float64")
        var = frame["var"].to_numpy(dtype="float64")
        realized = frame["realized_var_5d"].to_numpy(dtype="float64")
        m["mse"] = mse(log_var, y_log_var)
        mz = mincer_zarnowitz(realized, var, variance_floor=VARIANCE_FLOOR)
        m["mz_alpha"] = mz.alpha
        m["mz_beta"] = mz.beta
        m["mz"] = mz.to_dict()

    if kind == "dual":
        mu = frame["mu"].to_numpy(dtype="float64")
        log_var = frame["log_var"].to_numpy(dtype="float64")
        var = frame["var"].to_numpy(dtype="float64")
        m["gnll"] = float(gaussian_nll_loss(
            torch_as_tensor(mu).reshape(-1, 1),
            torch_as_tensor(log_var).reshape(-1, 1),
            torch_as_tensor(y_return),
            log_var_min=LOG_VAR_MIN, log_var_max=LOG_VAR_MAX,
            variance_floor=VARIANCE_FLOOR))
        sigma = np.sqrt(np.maximum(var, 0.0))
        m["coverage"] = coverage(mu - 1.96 * sigma, mu + 1.96 * sigma, y_return)
        m["interval_halfwidth"] = float(np.mean(sigma))
    return m


def torch_as_tensor(x: np.ndarray):
    import torch
    return torch.as_tensor(x, dtype=torch.float32)


def evaluate_model(model: str, kind: str, pred_dir: Path) -> tuple[pd.DataFrame, dict]:
    """评价单个模型：返回（三切分指标表, 汇总 dict）。"""
    frame = load_predictions(model, pred_dir)
    per_split: dict[str, dict] = {}
    summary: dict = {"model_name": model, "kind": kind,
                     "per_split": per_split,
                     "monthly_rankic_detail": {},
                     "mz_detail": {}}
    for split in SPLIT_ORDER:
        sub = frame[frame["split"] == split]
        if len(sub) == 0:
            logger.warning("%s: split %s empty", model, split)
            continue
        per_split[split] = _eval_split(sub, kind)
        if kind == "dual":
            summary["monthly_rankic_detail"][split] = \
                per_split[split].pop("_monthly_rankic", {})
        if kind == "var":
            summary["mz_detail"][split] = per_split[split].get("mz")
    return frame, summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate all trained models from prediction files")
    parser.add_argument("--models", nargs="+", default=None,
                        help="model names (default: all)")
    parser.add_argument("--all", action="store_true",
                        help="evaluate all known models")
    parser.add_argument("--config", type=Path, default=None,
                        help="accepted for §19 CLI uniformity (evaluation reads saved predictions)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="accepted for §19 CLI uniformity; evaluation is CPU-only")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="accepted for §19 CLI uniformity (evaluation is deterministic)")
    parser.add_argument("--pred-dir", type=Path, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="accepted for §19 CLI uniformity (evaluation always rewrites outputs)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    if args.models is None:
        args.all = True
    if args.all and args.models:
        parser.error("use either --models or --all, not both")

    pred_dir = args.pred_dir or ARTIFACTS_PREDICTIONS
    models = sorted(ALL_MODELS) if args.all else args.models
    unknown = [m for m in models if m not in ALL_MODELS]
    if unknown:
        parser.error(f"unknown model(s): {unknown}")

    logger, manifest = init_run(
        args.run_name or "evaluate_models", seed=args.seed,
        extra={"models": models, "pred_dir": str(pred_dir), "device": args.device})

    try:
        for model in models:
            kind = ALL_MODELS[model]
            frame, summary = evaluate_model(model, kind, pred_dir)
            out = ARTIFACTS_METRICS / f"evaluation_{model}_metrics.json"
            save_json(out, summary)
            manifest.add_output(f"{model}_metrics", out)
            manifest.add_metric(
                f"{model}_valid",
                summary["per_split"].get("validation", {}).get(
                    "mse", float("nan")))
            print(f"\n=== {model} (kind={kind}) ===")
            print_metrics_table(model, summary["per_split"])
        manifest.finish("success")
        print("\n[ok] evaluation complete")
        return 0
    except Exception as exc:
        logger.error("evaluation failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
