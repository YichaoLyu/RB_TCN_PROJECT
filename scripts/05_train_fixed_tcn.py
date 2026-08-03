"""训练固定配置 TCN（规格书 §12.1-§12.3、§13.3-§13.4、§19）。

用法：
    python scripts/05_train_fixed_tcn.py --model 1A --seed 28
    python scripts/05_train_fixed_tcn.py --model 1B --seed 28
    python scripts/05_train_fixed_tcn.py --model 2A --seed 28

行为：
- 读取建模表与 data.yaml 切分边界，按模型特征集/目标构建 bundles。
- 1A/1B：SingleHeadTCN + MSE，max_epoch=100、patience=15、AdamW(weight_decay=0)。
- 2A：DualHeadTCN 两阶段（阶段 1 MSE 冻结方差头 patience=5 / 阶段 2 GNLL
  patience=15，阶段切换早停状态重置，§13.3）。
- 三切分推理与指标（1A：mse/rankic/rankicir；1B：mse/MZ；2A：gnll/rankic/
  rankicir/coverage），保存 checkpoint + scaler + 预测 parquet + 指标 JSON。
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rb_tcn.config import load_config  # noqa: E402
from rb_tcn.constants import (ARTIFACTS_METRICS, ARTIFACTS_MODELS_V1,  # noqa: E402
                              ARTIFACTS_MODELS_V2, ARTIFACTS_PREDICTIONS,
                              DATA_PROCESSED, DEFAULT_SEED, LOG_VAR_MAX,
                              LOG_VAR_MIN, VARIANCE_FLOOR)
from rb_tcn.datasets import build_datasets, build_scaler  # noqa: E402
from rb_tcn.evaluation import concat_frames, predict_model  # noqa: E402
from rb_tcn.evaluation.reporter import metrics_to_json, print_metrics_table  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.models import DualHeadTCN, SingleHeadTCN  # noqa: E402
from rb_tcn.training.checkpoint import (save_checkpoint,  # noqa: E402
                                        save_prediction_frame, save_scaler)
from rb_tcn.training.trainer_dual_stage import train_dual_stage  # noqa: E402
from rb_tcn.training.trainer_single import train_single  # noqa: E402

# 模型 -> (配置文件, 输出目录, 目标列)
FIXED_MODELS = {
    "1A": ("model_1a.yaml", ARTIFACTS_MODELS_V1 / "model_1a", "y_return_5d"),
    "1B": ("model_1b.yaml", ARTIFACTS_MODELS_V1 / "model_1b", "y_log_var_5d"),
    "2A": ("model_2a.yaml", ARTIFACTS_MODELS_V2 / "model_2a", "y_return_5d"),
}


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(choice)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train fixed-config TCN models")
    parser.add_argument("--model", required=True, choices=sorted(FIXED_MODELS),
                        help="1A | 1B | 2A")
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--data-config", type=Path,
                        default=root / "configs" / "data.yaml")
    parser.add_argument("--feature-config", type=Path,
                        default=root / "configs" / "features.yaml")
    parser.add_argument("--target-config", type=Path,
                        default=root / "configs" / "targets.yaml")
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-epoch", type=int, default=None,
                        help="override max epochs (smoke/test 用)")
    parser.add_argument("--patience", type=int, default=None,
                        help="override early-stop patience (smoke/test 用)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    cfg_name, out_dir, target = FIXED_MODELS[args.model]
    model_cfg_path = Path(args.model_config) if args.model_config else root / "configs" / cfg_name
    model_cfg = load_config(model_cfg_path)
    data_cfg = load_config(args.data_config)
    feature_cfg = load_config(args.feature_config)
    target_cfg = load_config(args.target_config)

    table_path = Path(args.table) if args.table else DATA_PROCESSED / "modeling_table.parquet"
    if not table_path.is_file():
        print(f"[error] modeling table not found: {table_path} "
              f"(run scripts/03_build_dataset.py first)", file=sys.stderr)
        return 1

    logger, manifest = init_run(
        args.run_name or f"train_{args.model}", seed=args.seed,
        configs={"data": data_cfg, "features": feature_cfg, "targets": target_cfg,
                 "model": model_cfg},
        extra={"model": args.model, "table": str(table_path)})

    # 输出目录带 seed（多种子模型隔离）
    model_dir = out_dir / f"seed_{args.seed}"

    try:
        if (model_dir / "checkpoint.json").is_file() and not args.overwrite:
            logger.warning("model %s (seed %d) already exists: %s (use --overwrite)",
                           args.model, args.seed, model_dir / "checkpoint.json")
            print(f"[skip] model_{args.model} seed_{args.seed} exists (--overwrite to retrain)")
            return 0

        device = resolve_device(args.device)
        logger.info("device=%s", device)

        feat_key = model_cfg.get("features", "joint_features")
        feat_names = list(feature_cfg[feat_key])
        num_channels = [len(feat_names)] + [int(c) for c in model_cfg.num_channels]
        seq_len = int(model_cfg.seq_len)
        base_lr = float(model_cfg.base_lr)
        dropout = float(model_cfg.dropout)
        batch_size = int(model_cfg.get("batch_size", 64))
        kernel_size = int(model_cfg.get("kernel_size", 3))
        weight_decay = float(model_cfg.get("weight_decay", 0.0))
        log_var_bounds = (float(target_cfg.log_var_min), float(target_cfg.log_var_max))
        variance_floor = float(target_cfg.variance_floor)

        table = pd.read_parquet(table_path)
        split_bounds = {
            "train": tuple(data_cfg.train),
            "validation": tuple(data_cfg.validation),
            "test": tuple(data_cfg.test),
        }
        bundles = build_datasets(
            table, feature_names=feat_names, target_col=target,
            seq_len=seq_len, split_bounds=split_bounds)
        scaler = build_scaler(bundles["train"], feat_names)
        # 特征统一走 Z-score 标准化（§9.1）：序列/线性输入均为标准化特征，
        # 均值/标准差仅由训练集拟合（Phase 5 起与 Optuna/多种子训练一致）
        from rb_tcn.training.optuna_runner import build_scaled_bundles
        bundles = build_scaled_bundles(
            table, feature_names=feat_names, target_col=target,
            seq_len=seq_len, split_bounds=split_bounds, scaler=scaler)
        logger.info("samples: train=%d validation=%d test=%d",
                    len(bundles["train"].sequence), len(bundles["validation"].sequence),
                    len(bundles["test"].sequence))

        from rb_tcn.datasets.dataloaders import make_dataloader
        train_loader = make_dataloader(
            bundles["train"].sequence, batch_size=batch_size, shuffle=True,
            seed=args.seed, drop_last=True)
        valid_loader = make_dataloader(
            bundles["validation"].sequence, batch_size=batch_size, shuffle=False,
            seed=args.seed)

        if args.model in ("1A", "1B"):
            model = SingleHeadTCN(
                num_channels, head="mean" if args.model == "1A" else "var",
                kernel_size=kernel_size, dropout=dropout,
                log_var_bounds=log_var_bounds, variance_floor=variance_floor)
            model.to(device)
            result = train_single(
                model, train_loader, valid_loader,
                model_name=f"model_{args.model}", device=device, seed=args.seed,
                max_epoch=int(args.max_epoch or model_cfg.get("max_epoch", 100)),
                patience=int(args.patience or model_cfg.get("patience", 15)),
                base_lr=base_lr, weight_decay=weight_decay,
                metric_name="valid_mse",
            )
            best_epoch, best_metric = result.best_epoch, result.best_valid_metric
            kind = "mean" if args.model == "1A" else "var"
        else:  # 2A
            from rb_tcn.training.optuna_runner import log_var_prior_from_table
            model = DualHeadTCN(
                num_channels, kernel_size=kernel_size, dropout=dropout,
                log_var_bounds=log_var_bounds, variance_floor=variance_floor,
                log_var_bias_init=log_var_prior_from_table(table))
            model.to(device)
            decay_factor = float(model_cfg.decay_factor)
            result = train_dual_stage(
                model, train_loader, valid_loader,
                model_name=f"model_{args.model}", device=device, seed=args.seed,
                base_lr=base_lr, decay_factor=decay_factor,
                stage1_max_epoch=int(args.max_epoch or model_cfg.stage1.max_epoch),
                stage1_patience=int(args.patience or model_cfg.stage1.patience),
                stage2_max_epoch=int(args.max_epoch or model_cfg.stage2.max_epoch),
                stage2_patience=int(args.patience or model_cfg.stage2.patience),
                weight_decay=weight_decay, log_var_bounds=log_var_bounds,
                variance_floor=variance_floor,
            )
            best_epoch = result.stage2.best_epoch
            best_metric = result.stage2.best_valid_metric
            kind = "dual"

        # ── 推理与指标 ─────────────────────────────────────────────
        frames, per_split, summary = predict_model(
            model, bundles, model_name=f"model_{args.model}", seed=args.seed,
            kind=kind, device=device, log_var_bounds=log_var_bounds,
            variance_floor=variance_floor, batch_size=batch_size)

        # ── 保存 ────────────────────────────────────────────────────
        ckpt_paths = save_checkpoint(
            model, model_name=f"model_{args.model}",
            config=model_cfg.to_dict(), feature_names=feat_names,
            target_definition={"target": target,
                               "return_target": target_cfg.return_target,
                               "variance_target": target_cfg.variance_target,
                               "variance_floor": variance_floor},
            scaler=scaler, seed=args.seed, best_epoch=best_epoch,
            best_valid_metric=best_metric,
            out_dir=model_dir, variance_floor=variance_floor,
            log_var_bounds=log_var_bounds,
            data_split={k: list(v) for k, v in split_bounds.items()})
        scaler_path = save_scaler(scaler, f"model_{args.model}_seed{args.seed}")
        pred_path = save_prediction_frame(
            concat_frames(frames), out_dir=ARTIFACTS_PREDICTIONS,
            filename=f"model_{args.model}_seed{args.seed}.parquet")
        metrics_path = metrics_to_json(
            f"model_{args.model}_seed{args.seed}", summary,
            ARTIFACTS_METRICS / f"model_{args.model}_seed{args.seed}_metrics.json")

        # ── 展示 ────────────────────────────────────────────────────
        print(f"\n=== model_{args.model} (seed={args.seed}, device={device}) ===")
        print(f"best_epoch={best_epoch} best_valid={best_metric:.6f} "
              f"epochs={result.epochs_run if hasattr(result, 'epochs_run') else '-'}")
        print_metrics_table(f"model_{args.model}", per_split)

        manifest.add_output("checkpoint", ckpt_paths["json"])
        manifest.add_output("weights", ckpt_paths["weights"])
        manifest.add_output("scaler", scaler_path)
        manifest.add_output("predictions", pred_path)
        manifest.add_output("metrics", metrics_path)
        manifest.add_metric("best_epoch", best_epoch)
        manifest.add_metric("best_valid_metric", best_metric)
        if hasattr(result, "to_dict"):
            manifest.add_note("train_result", result.to_dict())
        manifest.finish("success")
        print(f"\n[ok] model_{args.model} trained (manifest: {manifest.path})")
        return 0
    except Exception as exc:
        logger.error("training failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    finally:
        if torch.cuda.is_available():
            if "model" in locals():
                del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
