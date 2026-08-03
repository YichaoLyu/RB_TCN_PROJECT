"""多种子训练（规格书 §12.6、§12.8、§13.7、§19）。

用法：
    python scripts/08_train_multiseed.py --group 1A
    python scripts/08_train_multiseed.py --group 1B
    python scripts/08_train_multiseed.py --group 2

行为：
- 读取冻结的选中参数 artifacts/optuna/{study}/selected_trial.json
  （由 07_select_trial.py 生成），对三个种子依次训练：
  * 1A：seed 28 -> model_1A1，32768 -> model_1A2，20260731 -> model_1A3
  * 1B：model_1B1 / 1B2 / 1B3（目标 y_log_var_5d）
  * 2：model_2B / 2C / 2D（双头两阶段）
- 每个模型：保存 checkpoint + scaler + 预测 parquet + 指标 JSON，
  并展示 train/validation/test 指标：
  * 1A：mse / rankic / rankicir
  * 1B：mse + MZ 截距 alpha 与斜率 beta
  * 2：gnll / rankic / rankicir / 95% coverage
- 特征统一走 Z-score 标准化（§9.1，仅训练集拟合 scaler）。
- 可选 --overwrite 重训；已存在且未覆盖时跳过（与 05 脚本一致）。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rb_tcn.config import load_config  # noqa: E402
from rb_tcn.constants import (ARTIFACTS_METRICS, ARTIFACTS_MODELS_V1,  # noqa: E402
                              ARTIFACTS_MODELS_V2, ARTIFACTS_OPTUNA,
                              ARTIFACTS_PREDICTIONS, DATA_PROCESSED,
                              DEFAULT_SEED, LOG_VAR_MAX, LOG_VAR_MIN,
                              MULTISEED_SEEDS, VARIANCE_FLOOR)
from rb_tcn.datasets import build_datasets, build_scaler  # noqa: E402
from rb_tcn.datasets.dataloaders import make_dataloader  # noqa: E402
from rb_tcn.evaluation import concat_frames, predict_model  # noqa: E402
from rb_tcn.evaluation.reporter import metrics_to_json, print_metrics_table  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.models import DualHeadTCN, SingleHeadTCN  # noqa: E402
from rb_tcn.training.checkpoint import (save_checkpoint,  # noqa: E402
                                        save_prediction_frame, save_scaler)
from rb_tcn.training.optuna_runner import build_scaled_bundles  # noqa: E402
from rb_tcn.training.trainer_dual_stage import train_dual_stage  # noqa: E402
from rb_tcn.training.trainer_single import train_single  # noqa: E402

# 组 -> (optuna study 名, 特征集键, 输出目录, 模型名列表)
GROUPS = {
    "1A": ("model_1a", "mean_features", ARTIFACTS_MODELS_V1 / "model_1a",
           ["model_1A1", "model_1A2", "model_1A3"]),
    "1B": ("model_1b", "var_features", ARTIFACTS_MODELS_V1 / "model_1b",
           ["model_1B1", "model_1B2", "model_1B3"]),
    "2": ("model_2", "joint_features", ARTIFACTS_MODELS_V2 / "model_2",
          ["model_2B", "model_2C", "model_2D"]),
}
GROUP_NAMES = {"1A": "1A", "1B": "1B", "2": "2"}


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(choice)


def load_selected_params(study_name: str, selected_path: Path | None = None) -> dict:
    """读取冻结的选中参数，并校验选择文件属于目标 study。"""
    selected = selected_path or (
        ARTIFACTS_OPTUNA / study_name / "selected_trial.json")
    if not selected.is_file():
        raise FileNotFoundError(
            f"selected trial file not found: {selected}\n"
            f"run scripts/06_optuna_search.py then scripts/07_select_trial.py first")
    payload = json.loads(selected.read_text(encoding="utf-8"))
    if payload.get("study") != study_name:
        raise ValueError(
            f"selected trial study mismatch: expected {study_name!r}, "
            f"got {payload.get('study')!r} from {selected}")
    return payload


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train multiseed models with "
                                                 "selected hyper-parameters")
    parser.add_argument("--group", required=True, choices=sorted(GROUPS))
    parser.add_argument("--data-config", type=Path,
                        default=root / "configs" / "data.yaml")
    parser.add_argument("--feature-config", type=Path,
                        default=root / "configs" / "features.yaml")
    parser.add_argument("--target-config", type=Path,
                        default=root / "configs" / "targets.yaml")
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument(
        "--selected-trial", type=Path, default=None,
        help="explicit selected_trial*.json to activate; defaults to the "
             "canonical artifacts/optuna/{study}/selected_trial.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="run seed (sampler)；模型种子用 MULTISEED_SEEDS")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    study_name, feat_key, base_dir, model_names = GROUPS[args.group]
    data_cfg = load_config(args.data_config)
    feature_cfg = load_config(args.feature_config)
    target_cfg = load_config(args.target_config)

    table_path = Path(args.table) if args.table else DATA_PROCESSED / "modeling_table.parquet"
    if not table_path.is_file():
        print(f"[error] modeling table not found: {table_path} "
              f"(run scripts/03_build_dataset.py first)", file=sys.stderr)
        return 1

    logger, manifest = init_run(
        args.run_name or f"multiseed_{args.group}", seed=args.seed,
        configs={"data": data_cfg, "features": feature_cfg, "targets": target_cfg},
        extra={"group": args.group, "table": str(table_path),
               "selected_trial_file": str(args.selected_trial) if args.selected_trial else None,
               "seeds": list(MULTISEED_SEEDS)})

    try:
        selected = load_selected_params(study_name, args.selected_trial)
        params = selected["params"]
        logger.info("selected params (trial %s): %s",
                    selected.get("trial_number"), params)
        print(f"[selected trial {selected.get('trial_number')}] params: {params}")

        feat_names = list(feature_cfg[feat_key])
        seq_len = int(params["seq_len"])
        num_channels = [len(feat_names)] + list(params["num_channels"])
        base_lr = float(params["base_lr"])
        dropout = float(params["dropout"])
        batch_size = int(data_cfg.get("batch_size", 64) if "batch_size" in data_cfg
                         else 64)
        kernel_size = 3
        weight_decay = 0.0
        log_var_bounds = (float(target_cfg.log_var_min), float(target_cfg.log_var_max))
        variance_floor = float(target_cfg.variance_floor)

        target = "y_return_5d" if args.group in ("1A", "2") else "y_log_var_5d"
        split_bounds = {
            "train": tuple(data_cfg.train),
            "validation": tuple(data_cfg.validation),
            "test": tuple(data_cfg.test),
        }

        table = pd.read_parquet(table_path)
        # 预切分（含切分表列）用于 scaler 拟合与推理对齐
        pre = build_datasets(table, feature_names=feat_names, target_col=target,
                             seq_len=seq_len, split_bounds=split_bounds)
        scaler = build_scaler(pre["train"], feat_names)
        bundles = build_scaled_bundles(
            table, feature_names=feat_names, target_col=target, seq_len=seq_len,
            split_bounds=split_bounds, scaler=scaler)
        logger.info("samples (scaled): train=%d validation=%d test=%d",
                    len(bundles["train"].sequence),
                    len(bundles["validation"].sequence),
                    len(bundles["test"].sequence))
        manifest.add_note("sample_counts", {s: len(bundles[s].sequence)
                                            for s in ("train", "validation", "test")})

        device = resolve_device(args.device)
        logger.info("device=%s", device)

        target_definition = {
            "target": target,
            "return_target": target_cfg.return_target,
            "variance_target": target_cfg.variance_target,
            "variance_floor": variance_floor,
        }

        all_metrics: dict[str, dict] = {}
        for model_name, seed in zip(model_names, MULTISEED_SEEDS):
            # 多种子目录独立于固定配置（固定配置在 {base}/seed_28）：
            # 之前共用目录导致 1A1 被误判为已存在而跳过（2026-08-02 修复）。
            model_dir = base_dir / "multiseed" / f"seed_{seed}"
            if (model_dir / "checkpoint.json").is_file() and not args.overwrite:
                logger.warning("model %s (seed %d) already exists: %s "
                               "(use --overwrite)", args.group, seed,
                               model_dir / "checkpoint.json")
                print(f"[skip] {model_name} seed_{seed} exists (--overwrite to retrain)")
                continue

            print(f"\n=== training {model_name} (seed={seed}, device={device}) ===")
            torch.manual_seed(seed)
            train_loader = make_dataloader(
                bundles["train"].sequence, batch_size=64, shuffle=True,
                seed=seed, drop_last=True)
            valid_loader = make_dataloader(
                bundles["validation"].sequence, batch_size=64, shuffle=False,
                seed=seed)

            if args.group in ("1A", "1B"):
                model = SingleHeadTCN(
                    num_channels, head="mean" if args.group == "1A" else "var",
                    kernel_size=kernel_size, dropout=dropout,
                    log_var_bounds=log_var_bounds, variance_floor=variance_floor)
                model.to(device)
                result = train_single(
                    model, train_loader, valid_loader,
                    model_name=model_name, device=device, seed=seed,
                    max_epoch=100, patience=15, base_lr=base_lr,
                    weight_decay=weight_decay, metric_name="valid_mse")
                best_epoch, best_metric = result.best_epoch, result.best_valid_metric
                kind = "mean" if args.group == "1A" else "var"
            else:  # 2
                from rb_tcn.training.optuna_runner import log_var_prior_from_table
                model = DualHeadTCN(
                    num_channels, kernel_size=kernel_size, dropout=dropout,
                    log_var_bounds=log_var_bounds, variance_floor=variance_floor,
                    log_var_bias_init=log_var_prior_from_table(table))
                model.to(device)
                decay_factor = float(params["decay_factor"])
                result = train_dual_stage(
                    model, train_loader, valid_loader,
                    model_name=model_name, device=device, seed=seed,
                    base_lr=base_lr, decay_factor=decay_factor,
                    stage1_max_epoch=30, stage1_patience=5,
                    stage2_max_epoch=70, stage2_patience=15,
                    weight_decay=weight_decay, log_var_bounds=log_var_bounds,
                    variance_floor=variance_floor)
                best_epoch = result.stage2.best_epoch
                best_metric = result.stage2.best_valid_metric
                kind = "dual"

            frames, per_split, summary = predict_model(
                model, bundles, model_name=model_name, seed=seed,
                kind=kind, device=device, log_var_bounds=log_var_bounds,
                variance_floor=variance_floor, batch_size=64)

            ckpt_paths = save_checkpoint(
                model, model_name=model_name,
                config={"num_channels": num_channels[1:], "base_lr": base_lr,
                        "dropout": dropout, "seq_len": seq_len,
                        "decay_factor": params.get("decay_factor"),
                        "kernel_size": kernel_size, "batch_size": 64,
                        "weight_decay": weight_decay,
                        "selected_trial": selected.get("trial_number"),
                        "feature_key": feat_key},
                feature_names=feat_names, target_definition=target_definition,
                scaler=scaler, seed=seed, best_epoch=best_epoch,
                best_valid_metric=best_metric,
                out_dir=model_dir, variance_floor=variance_floor,
                log_var_bounds=log_var_bounds,
                data_split={k: list(v) for k, v in split_bounds.items()})
            scaler_path = save_scaler(scaler, f"{model_name}_seed{seed}")
            pred_path = save_prediction_frame(
                concat_frames(frames), out_dir=ARTIFACTS_PREDICTIONS,
                filename=f"{model_name}_seed{seed}.parquet")
            metrics_path = metrics_to_json(
                model_name, summary,
                ARTIFACTS_METRICS / f"{model_name}_seed{seed}_metrics.json")

            all_metrics[model_name] = summary
            print(f"\n=== {model_name} (seed={seed}) ===")
            print(f"best_epoch={best_epoch} best_valid={best_metric:.6f}")
            print_metrics_table(model_name, per_split)

            manifest.add_output(f"{model_name}_checkpoint", ckpt_paths["json"])
            manifest.add_output(f"{model_name}_weights", ckpt_paths["weights"])
            manifest.add_output(f"{model_name}_scaler", scaler_path)
            manifest.add_output(f"{model_name}_predictions", pred_path)
            manifest.add_output(f"{model_name}_metrics", metrics_path)
            manifest.add_metric(f"{model_name}_best_epoch", best_epoch)

            if torch.cuda.is_available():
                del model
                gc.collect()
                torch.cuda.empty_cache()

        manifest.finish("success")
        print(f"\n[ok] multiseed group {args.group} done: "
              f"{[m for m in model_names if m in all_metrics]}")
        print("    next: python scripts/09_build_ensembles.py "
              f"--ensembles {'1C' if args.group in ('1A', '1B') else '2E'}")
        return 0
    except Exception as exc:
        logger.error("multiseed failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
