"""下载并缓存 RB/I/J 合约日线数据（规格书 §6.1、§6.2、§19）。

用法：
    python scripts/01_download_data.py [--config configs/data.yaml] [--overwrite]
                                      [--raw-dir data/raw] [--retries 3]

行为：
- 按 configs/data.yaml 的合约集合与时间范围枚举全部合约（含窗口末日的下一标准合约，
  因为远月可能是"主力后下一个合约"）。
- 逐合约调用 futures_zh_daily_sina，缓存到 data/raw/{product}/{symbol}.parquet。
- 断点续拉：已缓存且数据覆盖到交割日附近的合约跳过（--overwrite 强制重拉）。
- 早期无数据合约（如 I1901）记录为 empty，不中止整体下载。
- 下载清单写入 data/raw/download_manifest.json。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rb_tcn.config import load_config  # noqa: E402
from rb_tcn.constants import DATA_RAW  # noqa: E402
from rb_tcn.data.akshare_client import download_contracts  # noqa: E402
from rb_tcn.data.contract_codes import Contract, enumerate_contracts  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402


def _build_symbol_list(
    products: dict, start_date: str, end_date: str,
) -> list[dict]:
    """枚举全部需要下载的合约（含窗口末日的下一标准合约）。"""
    entries: list[dict] = []
    for prefix, spec in products.items():
        months = spec["months"]
        # 早期合约裁剪：I/J 从 1905 起才有数据（1901 等为空），直接跳过可省请求
        min_delivery = "2019-05-01" if prefix in ("I", "J") else None
        contracts = enumerate_contracts(
            prefix, start_date, end_date, min_delivery=min_delivery)
        for c in contracts:
            entries.append({
                "symbol": c.symbol,
                "product": prefix,
                "contract_year": c.year,
                "contract_month": c.month,
                "months": months,
            })
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description="Download RB/I/J daily futures data")
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs" / "data.yaml")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="accepted for §19 CLI uniformity; data download is CPU-only")
    parser.add_argument("--seed", type=int, default=28,
                        help="accepted for §19 CLI uniformity (download is deterministic)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    cfg = load_config(args.config)
    start_date, end_date = cfg.start_date, cfg.end_date
    raw_dir = Path(args.raw_dir) if args.raw_dir else DATA_RAW

    logger, manifest = init_run(
        args.run_name or "download_data", seed=args.seed, configs={"data": cfg},
        log_level=args.log_level,
        extra={"start_date": start_date, "end_date": end_date,
               "device": args.device, "overwrite": args.overwrite})

    try:
        symbols = _build_symbol_list(cfg.products.to_dict(), start_date, end_date)
        logger.info("plan: %d contracts to check (%s ~ %s)", len(symbols),
                    start_date, end_date)

        paths, statuses, manifest_path = download_contracts(
            symbols, end_date=end_date, raw_dir=raw_dir,
            overwrite=args.overwrite, retries=args.retries)

        n_ok = sum(1 for s in statuses.values() if s in ("downloaded", "cached"))
        n_empty = sum(1 for s in statuses.values() if s == "empty")
        logger.info("done: %d ok, %d empty, %d cached", n_ok, n_empty,
                    sum(1 for s in statuses.values() if s == "cached"))
        manifest.add_metric("n_contracts_ok", n_ok)
        manifest.add_metric("n_contracts_empty", n_empty)
        manifest.add_output("download_manifest", manifest_path)
        manifest.finish("success")
        print(f"[ok]   {n_ok} contracts downloaded/cached, {n_empty} empty")
        print(f"[ok]   manifest: {manifest_path}")
        print(f"[ok]   raw dir: {raw_dir}")
        return 0
    except Exception as exc:
        logger.error("download failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
