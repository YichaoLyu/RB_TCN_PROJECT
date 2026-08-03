"""构建螺纹钢连续合约基础表（规格书 §6.5、§6.6、§6.7、§19）。

用法：
    python scripts/02_build_continuous.py [--config configs/data.yaml]
                                         [--raw-dir data/raw] [--out data/interim/rb_continuous.parquet]

行为：
- 读取 data/raw/{product}/*.parquet（01 号脚本输出），合并为统一长表。
- 以 RB 为主日历，I/J 对齐并前向填充（只填充合约存续区间内空缺）。
- 按 §6.5 递推构建主力/远月连续合约与复权因子，挂接 I/J 对应合约结算价。
- 输出 §6.7 全量字段到 data/interim/rb_continuous.parquet。
- 同时输出数据质量报告 data/interim/quality_report.json（§21.3）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from rb_tcn.config import load_config  # noqa: E402
from rb_tcn.constants import DATA_INTERIM, DATA_RAW  # noqa: E402
from rb_tcn.data.pipeline import build_continuous_pipeline  # noqa: E402
from rb_tcn.data.quality_report import report_continuous, report_raw_table, write_quality_report  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402


def _load_raw(raw_dir: Path) -> pd.DataFrame:
    """读取全部合约 parquet 缓存，合并为统一长表（§6.3 字段）。"""
    files = sorted(raw_dir.glob("*/[A-Z]*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"no contract parquet files under {raw_dir}; run scripts/01_download_data.py first")
    frames = []
    for f in files:
        try:
            frames.append(pd.read_parquet(f))
        except Exception as exc:
            raise ValueError(f"cannot read {f}: {exc}") from exc
    table = pd.concat(frames, ignore_index=True)
    if table.empty:
        raise ValueError("raw contract data is empty")
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description="Build continuous contract table")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / "data.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="accepted for §19 CLI uniformity; build is CPU-only")
    parser.add_argument("--seed", type=int, default=28,
                        help="accepted for §19 CLI uniformity (build is deterministic)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="accepted for §19 CLI uniformity (build always rewrites output)")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-forward-fill-days", type=int, default=None)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(args.raw_dir) if args.raw_dir else DATA_RAW
    out_path = Path(args.out) if args.out else DATA_INTERIM / "rb_continuous.parquet"

    logger, manifest = init_run(
        args.run_name or "build_continuous", seed=args.seed, configs={"data": cfg},
        log_level=args.log_level,
        extra={"raw_dir": str(raw_dir), "out": str(out_path),
               "device": args.device})

    try:
        raw = _load_raw(raw_dir)
        logger.info("raw table: %d rows, %d symbols",
                    len(raw), raw["symbol"].nunique())

        max_ff = (args.max_forward_fill_days
                  if args.max_forward_fill_days is not None
                  else int(cfg.max_forward_fill_days))

        continuous = build_continuous_pipeline(
            raw,
            calendar_product=str(cfg.calendar_product),
            aux_products=("I", "J"),
            init_symbols=tuple(cfg.init_contracts["RB"]),
            max_forward_fill_days=max_ff,
            on_exceed="warn",
        )

        # ── 数据边界（§4.1、§18.1）：连续表严格裁剪至配置 end_date ──
        # 原始接口缓存可能超出配置结束日期（如新浪源延至 2026-07-31），
        # 超出部分不得进入连续表/建模表，保证测试集标签只使用配置窗口内行情。
        end_cap = pd.Timestamp(cfg.end_date)
        continuous = continuous[pd.to_datetime(continuous["date"]) <= end_cap] \
            .reset_index(drop=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        continuous.to_parquet(out_path, index=False)

        quality = write_quality_report(
            DATA_INTERIM / "quality_report.json",
            raw_table=report_raw_table(raw),
            continuous=report_continuous(continuous),
        )

        logger.info("continuous table written: %s (%d rows, %s .. %s)",
                    out_path, len(continuous),
                    continuous["date"].min(), continuous["date"].max())
        manifest.add_output("continuous_table", out_path)
        manifest.add_output("quality_report", quality)
        manifest.add_metric("n_days", int(len(continuous)))
        manifest.add_metric("n_rolls", int(continuous["roll_flag"].sum()))
        manifest.finish("success")

        print(f"[ok]   continuous table: {out_path} ({len(continuous)} rows)")
        print(f"[ok]   rolls: {int(continuous['roll_flag'].sum())}")
        print(f"[ok]   quality report: {quality}")
        return 0
    except Exception as exc:
        logger.error("build failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
