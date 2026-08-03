"""测试集回测脚本（规格书 §17、§19、§22.4）。

用法：
    python scripts/11_run_backtest.py \
      --start-date 2025-07-01 --end-date 2026-06-30 \
      --models 0AB 1AB 1C 2A 2B 2E

行为：
- 读取 artifacts/predictions/*.parquet（§16.2 schema）与
  data/interim/rb_continuous.parquet（复权结算价）。
- 组合模型（§17.5）：
  * 0AB = (model_0A, model_0B)：0A 提供 mu，0B 提供 var
  * 1AB = (model_1A, model_1B)：固定配置 seed_28 单种子模型（§17.5 第 2 条）
  * 1C / 2A / 2B / 2E：直接消费其预测表（2B = model_2B_seed28）
- 每 5 个交易日调仓，t 日信号最早 t+1 生效（§17.2），
  position = clip(mu / max(var, floor), -2, 2)。
- 输出：每模型日度明细 + 指标 JSON + backtest_comparison.csv（§17.6），
  打印三指标比较表；不默认按表现选择"最佳模型"。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from rb_tcn.backtest import (combine_ab, make_comparison,  # noqa: E402
                             print_comparison, run_backtest,
                             save_backtest_result, save_comparison)
from rb_tcn.config import load_config  # noqa: E402
from rb_tcn.constants import (ARTIFACTS_BACKTESTS,  # noqa: E402
                              ARTIFACTS_PREDICTIONS, DATA_INTERIM,
                              DEFAULT_SEED)
from rb_tcn.logging_utils import init_run  # noqa: E402

# 组合模型 -> 预测文件（§17.5）
MODEL_FILES = {
    "0A": "model_0A.parquet",
    "0B": "model_0B.parquet",
    "1A": "model_1A_seed28.parquet",
    "1B": "model_1B_seed28.parquet",
    "1C": "model_1C.parquet",
    "2A": "model_2A_seed28.parquet",
    "2B": "model_2B_seed28.parquet",
    "2E": "model_2E.parquet",
}

# 回测对象（§17.5 第 5 条：1AB 用固定配置 seed_28，不得用 1A1/1B1 替代）
COMBOS = {
    "0AB": ("(0A,0B)", [("mu", "0A"), ("var", "0B")]),
    "1AB": ("(1A,1B)", [("mu", "1A"), ("var", "1B")]),
    "1C": ("1C", [("dual", "1C")]),
    "2A": ("2A", [("dual", "2A")]),
    "2B": ("2B", [("dual", "2B")]),
    "2E": ("2E", [("dual", "2E")]),
}


def load_prediction(name: str, pred_dir: Path) -> pd.DataFrame:
    path = pred_dir / MODEL_FILES[name]
    if not path.is_file():
        raise FileNotFoundError(
            f"prediction file not found: {path}\n"
            f"run the corresponding training script first "
            f"(scripts/04/05/08/09)")
    return pd.read_parquet(path)


def resolve_combo_prediction(combo: str, pred_dir: Path) -> pd.DataFrame:
    """按组合定义解析为单张 §16.2 预测表。

    0AB/1AB 由 (mu 模型, var 模型) 合并；其余直接取模型预测表。
    """
    label, spec = COMBOS[combo]
    if combo in ("0AB", "1AB"):
        parts = dict(spec)
        mu_pred = load_prediction(parts["mu"], pred_dir)
        var_pred = load_prediction(parts["var"], pred_dir)
        return combine_ab(mu_pred, var_pred, model_name=label)
    pred = load_prediction(spec[0][1], pred_dir)
    return pred


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run 5-day backtests on test set")
    parser.add_argument("--models", nargs="+", default=sorted(COMBOS),
                        choices=sorted(COMBOS),
                        help="backtest combos: 0AB 1AB 1C 2A 2B 2E")
    parser.add_argument("--start-date", required=True,
                        help="backtest start date (inclusive)")
    parser.add_argument("--end-date", required=True,
                        help="backtest end date (inclusive)")
    parser.add_argument("--backtest-config", type=Path,
                        default=root / "configs" / "backtest.yaml")
    parser.add_argument("--config", type=Path, default=None,
                        help="unified --config alias (equivalent to --backtest-config, §19)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="accepted for §19 CLI uniformity; backtest is CPU-only")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="accepted for §19 CLI uniformity (backtest is deterministic)")
    parser.add_argument("--pred-dir", type=Path, default=None)
    parser.add_argument("--price", type=Path, default=None,
                        help="continuous contract table "
                             "(default data/interim/rb_continuous.parquet)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="accepted for §19 CLI uniformity (backtest always rewrites outputs)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    bt_cfg = load_config(args.config or args.backtest_config)
    pred_dir = args.pred_dir or ARTIFACTS_PREDICTIONS
    price_path = args.price or DATA_INTERIM / "rb_continuous.parquet"
    if not price_path.is_file():
        print(f"[error] price table not found: {price_path} "
              f"(run scripts/02_build_continuous.py first)", file=sys.stderr)
        return 1

    logger, manifest = init_run(
        args.run_name or "run_backtest", seed=args.seed,
        configs={"backtest": bt_cfg},
        extra={"models": args.models, "start": args.start_date,
               "end": args.end_date, "price": str(price_path),
               "device": args.device})

    try:
        price = pd.read_parquet(price_path)
        results = {}
        for combo in args.models:
            label, _spec = COMBOS[combo]
            pred = resolve_combo_prediction(combo, pred_dir)
            logger.info("backtest %s: %d prediction rows", label, len(pred))
            result = run_backtest(
                pred, price, model_name=label,
                start_date=args.start_date, end_date=args.end_date,
                rebalance_every=int(bt_cfg.rebalance_every),
                position_cap=float(bt_cfg.position_cap),
                execution_lag_days=int(bt_cfg.execution_lag_days),
                variance_floor=float(bt_cfg.get("variance_floor", 1e-8)),
                annualization_days=int(bt_cfg.annualization_days),
                risk_free_rate=float(bt_cfg.risk_free_rate),
                transaction_cost_bps=float(bt_cfg.transaction_cost_bps),
                slippage_bps=float(bt_cfg.slippage_bps),
            )
            paths = save_backtest_result(
                result, out_dir=ARTIFACTS_BACKTESTS,
                filename=f"{label.replace('(', '').replace(')', '').replace(',', '_')}_backtest")
            manifest.add_output(f"{label}_daily", paths["daily"])
            manifest.add_output(f"{label}_metrics", paths["metrics"])
            manifest.add_metric(f"{label}_annualized_return",
                                result.metrics["annualized_return"])
            manifest.add_metric(f"{label}_max_drawdown",
                                result.metrics["max_drawdown"])
            manifest.add_metric(f"{label}_sharpe", result.metrics["sharpe_ratio"])
            results[label] = result
            print(f"\n=== {label} ===")
            for k, v in result.metrics.items():
                print(f"  {k}: {v:.6f}")
            print(f"  rebalances={result.stats['n_rebalances']} "
                  f"invalid_cycles={result.stats['n_invalid_cycles']}")

        comparison = make_comparison(results)
        comp_path = save_comparison(comparison,
                                    path=ARTIFACTS_BACKTESTS /
                                          "backtest_comparison.csv")
        manifest.add_output("comparison", comp_path)
        print("\n=== backtest comparison (test set) ===")
        print_comparison(comparison)
        print(f"\n[ok] comparison saved: {comp_path}")

        manifest.finish("success")
        print("\n[ok] backtest complete")
        return 0
    except Exception as exc:
        logger.error("backtest failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
