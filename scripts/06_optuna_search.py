"""Optuna 搜参（规格书 §12.4、§12.7、§13.5、§15、§19）。

用法：
    python scripts/06_optuna_search.py --model 1A --n-trials 30
    python scripts/06_optuna_search.py --model 1B --n-trials 30
    python scripts/06_optuna_search.py --model 2 --n-trials 50

行为：
- 读取建模表与 data.yaml 切分边界；按模型特征集/目标构建 bundles 与
  仅训练集拟合的 scaler（§9.1），再交给 optuna_runner.run_search。
- 持久化 SQLite study（artifacts/optuna/{study}/study.db），支持断点续跑。
- 逐 trial 驱动：早停 trial 正常返回 score 参与排名（非 pruning）；CUDA
  OOM / 异常标记 FAIL 并继续，不中断 study（§15.1）。
- 每 trial 指标（train/valid mse、rankic、rankicir、MZ 截距/斜率、GNLL、
  score、best_epoch 等）写入 user_attrs 并随 SQLite 持久化。
- 完成后按 trial_number 展示全部 trial 的指标表（§15.2），并导出
  trials.csv / trials.parquet 到 artifacts/optuna/{study}/。
- 评价只使用验证集；禁止读取测试集（§4.3 第 7 条）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rb_tcn.config import load_config, save_json  # noqa: E402
from rb_tcn.constants import (ARTIFACTS_OPTUNA, DATA_PROCESSED,  # noqa: E402
                              DEFAULT_SEED, MODEL_1A, MODEL_1B, MODEL_2A)
from rb_tcn.datasets import build_scaler  # noqa: E402
from rb_tcn.evaluation.reporter import print_metrics_table  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.training.optuna_runner import (MODEL_LABELS, run_search,  # noqa: E402
                                           scaled_sample_counts, trials_table)

MODEL_SPEC = {
    "1A": ("optuna_1a.yaml", "mean_features", "y_return_5d"),
    "1B": ("optuna_1b.yaml", "var_features", "y_log_var_5d"),
    "2": ("optuna_2.yaml", "joint_features", "y_return_5d"),
}

# 展示列（按 trial 指标表全部列打印，完整表格不只 top-k，§15.2）
DISPLAY_COLUMNS = {
    "1A": ["trial_number", "state", "best_epoch", "train_mse", "valid_mse",
           "valid_rankic", "valid_rankicir", "score"],
    "1B": ["trial_number", "state", "best_epoch", "train_mse", "valid_mse",
           "train_mz_alpha", "train_mz_beta", "valid_mz_alpha",
           "valid_mz_beta", "score"],
    "2": ["trial_number", "state", "stage1_best_epoch", "stage2_best_epoch",
          "train_gnll", "valid_gnll", "valid_rankic", "valid_rankicir",
          "score"],
}


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return torch.device(choice)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Optuna hyper-parameter search")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPEC),
                        help="1A | 1B | 2")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--optuna-config", type=Path, default=None)
    parser.add_argument("--data-config", type=Path,
                        default=root / "configs" / "data.yaml")
    parser.add_argument("--feature-config", type=Path,
                        default=root / "configs" / "features.yaml")
    parser.add_argument("--target-config", type=Path,
                        default=root / "configs" / "targets.yaml")
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--deterministic", action="store_true",
                        help="use deterministic algorithms (bit-reproducible but "
                             "~50x slower on GPU conv; default off for search speed)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    optuna_cfg_path = Path(args.optuna_config) if args.optuna_config \
        else root / "configs" / MODEL_SPEC[args.model][0]
    optuna_cfg = load_config(optuna_cfg_path)
    data_cfg = load_config(args.data_config)
    feature_cfg = load_config(args.feature_config)
    target_cfg = load_config(args.target_config)

    table_path = Path(args.table) if args.table else DATA_PROCESSED / "modeling_table.parquet"
    if not table_path.is_file():
        print(f"[error] modeling table not found: {table_path} "
              f"(run scripts/03_build_dataset.py first)", file=sys.stderr)
        return 1

    logger, manifest = init_run(
        args.run_name or f"optuna_{args.model}", seed=args.seed,
        deterministic=args.deterministic,
        configs={"data": data_cfg, "features": feature_cfg, "targets": target_cfg,
                 "optuna": optuna_cfg},
        extra={"model": args.model, "table": str(table_path),
               "n_trials": args.n_trials})

    try:
        cfg_name, feat_key, target = MODEL_SPEC[args.model]
        feat_names = list(feature_cfg[feat_key])
        split_bounds = {
            "train": tuple(data_cfg.train),
            "validation": tuple(data_cfg.validation),
            "test": tuple(data_cfg.test),
        }

        # 数据预检：切分、scaler 仅训练集拟合、样本数预检（§9.1、§20.2）
        table = pd.read_parquet(table_path)
        from rb_tcn.datasets import build_datasets
        pre_bundles = build_datasets(
            table, feature_names=feat_names, target_col=target,
            seq_len=10, split_bounds=split_bounds)
        scaler = build_scaler(pre_bundles["train"], feat_names)
        counts = scaled_sample_counts(
            table, feature_names=feat_names, target_col=target,
            seq_len=max(int(c) for c in optuna_cfg.search_space.seq_len.choices),
            split_bounds=split_bounds, scaler=scaler)
        logger.info("samples (scaled, max seq_len): train=%d validation=%d test=%d",
                    counts["train"], counts["validation"], counts["test"])
        if counts["validation"] == 0:
            raise ValueError("validation set has 0 sequence samples; check "
                             "feature NaN coverage in validation window")
        manifest.add_note("sample_counts", counts)

        device = resolve_device(args.device)
        logger.info("device=%s", device)
        study, df = run_search(
            optuna_cfg, kind=args.model, table=table,
            feature_names=feat_names, scaler=scaler,
            split_bounds=split_bounds, device=device,
            n_trials=args.n_trials,
            base_target_cfg={
                "target": target,
                "return_target": target_cfg.return_target,
                "variance_target": target_cfg.variance_target,
                "variance_floor": float(target_cfg.variance_floor),
            },
            verbose=(args.log_level == "DEBUG"),
        )

        # ── 导出与展示（§15.2）────────────────────────────────────
        out_dir = ARTIFACTS_OPTUNA / optuna_cfg.study_name
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "trials.csv"
        pq_path = out_dir / "trials.parquet"
        df.to_csv(csv_path, index=False)
        df.to_parquet(pq_path, index=False)
        manifest.add_output("trials_csv", csv_path)
        manifest.add_output("trials_parquet", pq_path)
        manifest.add_output("study_db", ARTIFACTS_OPTUNA / optuna_cfg.study_name / "study.db")

        print(f"\n=== Optuna study {optuna_cfg.study_name} "
              f"({args.model}, device={device}) ===")
        print(f"study storage: sqlite:///{(ARTIFACTS_OPTUNA / optuna_cfg.study_name / 'study.db').as_posix()}")
        print(f"trials: {len(df)} | completed: {(df['state'] == 'COMPLETE').sum()} | "
              f"failed: {(df['state'] == 'FAIL').sum()}")

        cols = [c for c in DISPLAY_COLUMNS[args.model] if c in df.columns]
        display = df[cols].copy()
        for c in display.columns:
            if c not in ("trial_number", "state"):
                display[c] = display[c].round(6)
        print(display.to_string(index=False))

        print("\n[trial metrics detail]")
        for _, row in df.iterrows():
            if row["state"] != "COMPLETE":
                print(f"  trial {int(row['trial_number'])} [{row['state']}] "
                      f"{row.get('error', '-')}")
        # 参数明细打印（含 num_channels 列表值，避免表格列过长）
        print("\n[trial params]")
        for _, row in df.iterrows():
            print(f"  trial {int(row['trial_number'])} "
                  f"{dict(row[[c for c in df.columns if c.startswith('param_')]])}")

        best = df[df["state"] == "COMPLETE"].sort_values("score").head(1)
        if not best.empty:
            bt = int(best.iloc[0]["trial_number"])
            print(f"\n[best by score] trial {bt} (score={best.iloc[0]['score']:.6f})")
        print(f"\n[ok] trials exported: {csv_path} / {pq_path}")
        print("    next: python scripts/07_select_trial.py "
              f"--study {optuna_cfg.study_name}")

        manifest.add_metric("n_trials", int(len(df)))
        manifest.add_metric("n_completed", int((df["state"] == "COMPLETE").sum()))
        manifest.add_metric("n_failed", int((df["state"] == "FAIL").sum()))
        manifest.finish("success")
        return 0
    except Exception as exc:
        logger.error("optuna search failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
