"""构建因子、标签与建模表（规格书 §7、§8、§9、§19）。

用法：
    python scripts/03_build_dataset.py \
        --data-config configs/data.yaml \
        --feature-config configs/features.yaml \
        --target-config configs/targets.yaml \
        [--out data/processed/modeling_table.parquet]

行为：
- 读取 data/interim/rb_continuous.parquet（02 号脚本输出）。
- 构建全部 8 个因子（§7）、五日收益与实现方差标签（§8）。
- 删除尾部无法形成标签的交易日（§8.3）。
- 按 data.yaml 的日期边界切分（包含式），生成 split_manifest.json。
- 输出：
  * data/processed/modeling_table.parquet（全量建模表，未删尾）
  * data/processed/split_manifest.json（§4.2、§8.3）
  * data/processed/data_dictionary.json（列说明，§5）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from rb_tcn.config import load_config, save_json  # noqa: E402
from rb_tcn.constants import DATA_PROCESSED  # noqa: E402
from rb_tcn.datasets.splits import build_split_manifest, split_by_dates  # noqa: E402
from rb_tcn.features.pipeline import FEATURE_COLUMNS, build_features  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.targets.five_day import TARGET_COLUMNS, build_targets, drop_target_tail  # noqa: E402

DATA_DICTIONARY = {
    # §6.7 基础列
    "date": "交易日（RB 主日历）",
    "rb_main_symbol": "螺纹钢主力合约代码",
    "rb_far_symbol": "螺纹钢远月合约代码",
    "rb_adjustment_factor": "螺纹钢复权因子",
    "rb_main_settle_raw": "螺纹钢主力合约结算价（未复权）",
    "rb_main_settle_adj": "螺纹钢主力合约结算价（复权）",
    "rb_main_high_raw": "螺纹钢主力合约最高价（未复权）",
    "rb_main_low_raw": "螺纹钢主力合约最低价（未复权）",
    "rb_main_volume": "螺纹钢主力合约成交量",
    "rb_main_log_return_1d": "螺纹钢主力近 1 日对数收益率（复权价）",
    "rb_main_log_return_5d": "螺纹钢主力近 5 日对数收益率（复权价）",
    "rb_far_settle_raw": "螺纹钢远月合约结算价（未复权）",
    "rb_far_volume": "螺纹钢远月合约成交量",
    "rb_far_log_return_5d": "螺纹钢远月近 5 日对数收益率（同合约未复权价）",
    "month_gap": "主力与远月自然月份差",
    "j_matched_symbol": "焦炭对应合约代码",
    "j_matched_settle_raw": "焦炭对应合约结算价（未复权）",
    "i_matched_symbol": "铁矿石对应合约代码",
    "i_matched_settle_raw": "铁矿石对应合约结算价（未复权）",
    "prev_main_symbol": "前一交易日主力合约（换月审计，§6.5）",
    "roll_reason": "换月原因：rolled/blocked_missing_settle/volume_stay/far_missing_settle/init",
    "roll_flag": "是否换月（T 日成交量决定 T+1 日合约）",
    # §7 因子列
    "momentum_5": "5 日动量 = log(P_t^adj / P_{t-5}^adj)",
    "momentum_20": "20 日动量 = log(P_t^adj / P_{t-20}^adj)",
    "volatility_5": "5 日波动率 = 近 5 日复权对数收益率标准差（ddof=1）",
    "volatility_20": "20 日波动率 = 近 20 日复权对数收益率标准差（ddof=1）",
    "intraday_range": "日内振幅 = log(当日最高价 / 当日最低价)",
    "term_structure": "期限结构 = log(远月结算价/主力结算价) / 月份差",
    "basis_momentum": "基差动量 = (远月 5 日收益 - 主力 5 日收益) / 月份差",
    "virtual_steel_margin": "虚拟钢厂利润 = 主力结算价 - 1.6*铁矿 - 0.5*焦炭",
    "virtual_steel_margin_adj": "虚拟钢厂利润 / 过去 120 日利润标准差",
    # §8 标签列
    **{c: f"标签：{c}" for c in TARGET_COLUMNS},
}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build factors, targets and modeling table")
    parser.add_argument("--data-config", type=Path,
                        default=root / "configs" / "data.yaml")
    parser.add_argument("--feature-config", type=Path,
                        default=root / "configs" / "features.yaml")
    parser.add_argument("--target-config", type=Path,
                        default=root / "configs" / "targets.yaml")
    parser.add_argument("--config", type=Path, default=None,
                        help="unified --config alias (equivalent to --data-config, §19)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="accepted for §19 CLI uniformity; dataset build is CPU-only")
    parser.add_argument("--seed", type=int, default=28,
                        help="accepted for §19 CLI uniformity (build is deterministic)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="accepted for §19 CLI uniformity (build always rewrites outputs)")
    parser.add_argument("--interim", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    data_cfg = load_config(args.config or args.data_config)
    feature_cfg = load_config(args.feature_config)
    target_cfg = load_config(args.target_config)

    interim_path = Path(args.interim) if args.interim else root / "data" / "interim" / "rb_continuous.parquet"
    out_path = Path(args.out) if args.out else DATA_PROCESSED / "modeling_table.parquet"

    logger, manifest = init_run(
        args.run_name or "build_dataset", seed=args.seed,
        configs={"data": data_cfg, "features": feature_cfg,
                 "targets": target_cfg},
        log_level=args.log_level,
        extra={"interim": str(interim_path), "out": str(out_path),
               "device": args.device})

    try:
        if not interim_path.is_file():
            raise FileNotFoundError(
                f"interim table not found: {interim_path}; run scripts/02_build_continuous.py first")

        continuous = pd.read_parquet(interim_path)
        logger.info("continuous table: %d rows, %s .. %s",
                    len(continuous), continuous["date"].min(), continuous["date"].max())

        # ── 因子（§7）────────────────────────────────────────────────
        table = build_features(continuous, config=feature_cfg)
        feature_cols = [c for c in FEATURE_COLUMNS if c in table.columns]

        # ── 标签（§8）────────────────────────────────────────────────
        targets = build_targets(
            table["rb_main_settle_adj"],
            return_horizon=int(target_cfg.return_horizon),
            variance_floor=float(target_cfg.variance_floor),
        )
        table = pd.concat([table, targets], axis=1)

        # ── 尾部删除（§8.3）──────────────────────────────────────────
        table_full = table.copy()  # 未删尾（仅用于 split_manifest 审计元数据）
        table = drop_target_tail(table, return_horizon=int(target_cfg.return_horizon))

        # ── 切分（§4.2，包含式）──────────────────────────────────────
        split_bounds = {
            "train": tuple(data_cfg.train),
            "validation": tuple(data_cfg.validation),
            "test": tuple(data_cfg.test),
        }
        splits = split_by_dates(table, **split_bounds)
        split_manifest = build_split_manifest(
            splits,
            raw_start=str(table_full["date"].min()),
            raw_end=str(table_full["date"].max()),
            n_rows_before_tail_drop=int(len(table_full)),
            target_columns=TARGET_COLUMNS,
        )

        # ── 输出（§8.3：最终建模表不含无标签尾部）──────────────────
        out_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out_path, index=False)

        manifest_path = save_json(
            DATA_PROCESSED / "split_manifest.json", split_manifest)
        dict_path = save_json(DATA_PROCESSED / "data_dictionary.json", DATA_DICTIONARY)

        logger.info("modeling table written: %s (%d rows after tail drop, %d cols)",
                    out_path, len(table), table.shape[1])
        manifest.add_output("modeling_table", out_path)
        manifest.add_output("split_manifest", manifest_path)
        manifest.add_output("data_dictionary", dict_path)
        manifest.add_metric("n_rows", int(len(table)))
        manifest.add_metric("n_rows_before_tail_drop", int(len(table_full)))
        manifest.add_metric("n_features", len(feature_cols))
        manifest.add_metric("n_train", split_manifest["splits"]["train"]["n_rows"])
        manifest.add_metric("n_validation", split_manifest["splits"]["validation"]["n_rows"])
        manifest.add_metric("n_test", split_manifest["splits"]["test"]["n_rows"])
        manifest.finish("success")

        print(f"[ok]   modeling table: {out_path} ({len(table)} rows, tail dropped)")
        print(f"[ok]   train={split_manifest['splits']['train']['n_rows']} "
              f"validation={split_manifest['splits']['validation']['n_rows']} "
              f"test={split_manifest['splits']['test']['n_rows']}")
        print(f"[ok]   split manifest: {manifest_path}")
        return 0
    except Exception as exc:
        logger.error("build failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
