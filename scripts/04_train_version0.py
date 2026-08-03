"""训练版本 0 线性基线（规格书 §10、§19）。

用法：
    python scripts/04_train_version0.py --models 0A 0B
    python scripts/04_train_version0.py --models 0A --device cpu

行为：
- 读取 data/processed/modeling_table.parquet 与 split_manifest.json。
- 每模型：按特征集构建 bundles（序列上下文由 SequenceDataset 提供），
  仅用训练集拟合 scaler；训练集剔除 NaN 行后 OLS 拟合。
- 对三切分推理并输出 MSE / RankIC / RankICIR（0A）或 MSE / MZ alpha/beta（0B）。
- 保存：checkpoint（artifacts/models/version0/{name}/）、
  scaler（artifacts/scalers/{name}.json）、预测 parquet（§16.2）、
  指标 JSON（artifacts/metrics/）、运行清单。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rb_tcn.config import load_config  # noqa: E402
from rb_tcn.constants import (ARTIFACTS_METRICS, ARTIFACTS_MODELS_V0,  # noqa: E402
                              ARTIFACTS_PREDICTIONS, DATA_PROCESSED,
                              DEFAULT_SEED, LOG_VAR_MAX, LOG_VAR_MIN,
                              VARIANCE_FLOOR)
from rb_tcn.datasets import build_datasets, build_scaler  # noqa: E402
from rb_tcn.evaluation import concat_frames, predict_model  # noqa: E402
from rb_tcn.evaluation.reporter import metrics_to_json, print_metrics_table  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.models.linear import LinearBaseline  # noqa: E402
from rb_tcn.training.checkpoint import save_checkpoint, save_prediction_frame, save_scaler  # noqa: E402

MODEL_SPECS = {
    "0A": dict(config="model_0a.yaml", target="y_return_5d", kind="mean",
               feat_key="mean_features"),
    "0B": dict(config="model_0b.yaml", target="y_log_var_5d", kind="var",
               feat_key="var_features"),
}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train version-0 linear baselines")
    parser.add_argument("--models", nargs="+", default=["0A", "0B"],
                        help="models to train: 0A 0B")
    parser.add_argument("--model-config", type=Path, default=None,
                        help="single model YAML (--models must name one model)")
    parser.add_argument("--data-config", type=Path,
                        default=root / "configs" / "data.yaml")
    parser.add_argument("--feature-config", type=Path,
                        default=root / "configs" / "features.yaml")
    parser.add_argument("--target-config", type=Path,
                        default=root / "configs" / "targets.yaml")
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    if args.model_config is not None and len(args.models) != 1:
        parser.error("--model-config requires exactly one --models entry")
    models = [args.models[0]] if args.model_config is not None else args.models
    for name in models:
        if name not in MODEL_SPECS:
            parser.error(f"unknown model {name!r}; choose from {sorted(MODEL_SPECS)}")

    data_cfg = load_config(args.data_config)
    feature_cfg = load_config(args.feature_config)
    target_cfg = load_config(args.target_config)

    table_path = Path(args.table) if args.table else DATA_PROCESSED / "modeling_table.parquet"
    if not table_path.is_file():
        print(f"[error] modeling table not found: {table_path} "
              f"(run scripts/03_build_dataset.py first)", file=sys.stderr)
        return 1

    logger, manifest = init_run(
        args.run_name or "train_version0", seed=args.seed,
        configs={"data": data_cfg, "features": feature_cfg, "targets": target_cfg,
                 **{f"model_{m}": load_config(root / "configs" / MODEL_SPECS[m]["config"])
                    for m in models}},
        extra={"models": models, "table": str(table_path)})

    table = pd.read_parquet(table_path)
    table = table.dropna(subset=["y_return_5d", "y_log_var_5d", "realized_var_5d"])
    split_bounds = {
        "train": tuple(data_cfg.train),
        "validation": tuple(data_cfg.validation),
        "test": tuple(data_cfg.test),
    }
    logger.info("table: %d rows (%s .. %s)", len(table), table["date"].min(), table["date"].max())

    try:
        for name in models:
            spec = MODEL_SPECS[name]
            model_cfg = load_config(root / "configs" / spec["config"])
            feat_names = list(feature_cfg[spec["feat_key"]])
            target = spec["target"]

            out_dir = ARTIFACTS_MODELS_V0 / f"model_{name.lower()}"
            ckpt_json = out_dir / "checkpoint.json"
            if ckpt_json.is_file() and not args.overwrite:
                logger.warning("model %s already exists: %s (use --overwrite)", name, ckpt_json)
                print(f"[skip] model_{name} exists (--overwrite to retrain)")
                continue

            bundles = build_datasets(
                table, feature_names=feat_names, target_col=target,
                seq_len=20, split_bounds=split_bounds)
            scaler = build_scaler(bundles["train"], feat_names)

            # 训练集拟合：剔除 NaN 行（预热期窗口不足）
            X_train = scaler.transform(bundles["train"].table)
            y_train = bundles["train"].table[target].to_numpy(dtype="float64")
            keep = ~(np.isnan(X_train).any(axis=1) | np.isnan(y_train))
            logger.info("%s: %d/%d train rows usable after NaN drop", name,
                        int(keep.sum()), len(keep))

            model = LinearBaseline(
                target=target, feature_names=feat_names,
                log_var_bounds=[float(target_cfg.log_var_min),
                                float(target_cfg.log_var_max)],
                variance_floor=float(target_cfg.variance_floor),
            )
            model.fit(X_train[keep], y_train[keep])

            # 推理：对未标准化特征 transform 后走线性路径
            class _ScaledLinear:
                """对 scaler.transform 后的特征调用模型统一接口。"""

                def __init__(self, m, s):
                    self.m, self.s = m, s

                def predict_components(self, x):
                    X_df = pd.DataFrame(np.asarray(x, dtype="float64"),
                                        columns=self.m.feature_names)
                    return self.m.predict_components(self.s.transform(X_df))

            frames, per_split, summary = predict_model(
                _ScaledLinear(model, scaler), bundles,
                model_name=f"model_{name}", seed=args.seed, kind=spec["kind"],
                is_linear=True, variance_floor=float(target_cfg.variance_floor))

            # ── 保存 ────────────────────────────────────────────────
            ckpt_paths = save_checkpoint(
                model, model_name=f"model_{name}",
                config=model_cfg.to_dict(), feature_names=feat_names,
                target_definition={"target": target,
                                   "return_target": target_cfg.return_target,
                                   "variance_target": target_cfg.variance_target,
                                   "variance_floor": float(target_cfg.variance_floor)},
                scaler=scaler, seed=args.seed, best_epoch=None,
                best_valid_metric=per_split["validation"].get("mse"),
                out_dir=out_dir, variance_floor=float(target_cfg.variance_floor),
                log_var_bounds=(float(target_cfg.log_var_min),
                                float(target_cfg.log_var_max)),
                data_split={k: list(v) for k, v in split_bounds.items()},
                model_type="linear",
            )
            scaler_path = save_scaler(scaler, f"model_{name}", )
            pred_path = save_prediction_frame(
                concat_frames(frames), out_dir=ARTIFACTS_PREDICTIONS,
                filename=f"model_{name}.parquet")
            metrics_path = metrics_to_json(
                f"model_{name}", summary, ARTIFACTS_METRICS / f"model_{name}_metrics.json")

            # ── 展示 ────────────────────────────────────────────────
            print(f"\n=== model_{name} (seed={args.seed}) ===")
            print_metrics_table(f"model_{name}", per_split)
            manifest.add_output(f"model_{name}_checkpoint", ckpt_paths["json"])
            manifest.add_output(f"model_{name}_scaler", scaler_path)
            manifest.add_output(f"model_{name}_predictions", pred_path)
            manifest.add_output(f"model_{name}_metrics", metrics_path)
            manifest.add_metric(f"model_{name}_valid_mse",
                                per_split["validation"].get("mse"))

        manifest.finish("success")
        print(f"\n[ok] version0 training complete (manifest: {manifest.path})")
        return 0
    except Exception as exc:
        logger.error("training failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
