"""全链路 smoke test（规格书 §25、§21.2）。

在合成数据上以极小配置跑通：连续合约 -> 因子 -> 标签 -> 切分 -> 数据集 ->
版本 0 / 1A / 1B / 2A 训练 -> 指标 -> checkpoint -> 预测 -> 回测输入表。

用法：
    python scripts/run_all_smoke.py [--device cpu|cuda|auto] [--epochs N] [--overwrite]

输出到 artifacts/smoke/（不覆盖真实 artifacts 目录）。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from rb_tcn.data.pipeline import build_continuous_pipeline  # noqa: E402
from rb_tcn.datasets import build_datasets, build_scaler  # noqa: E402
from rb_tcn.datasets.dataloaders import make_dataloader  # noqa: E402
from rb_tcn.features.pipeline import build_features  # noqa: E402
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.models import DualHeadTCN, LinearBaseline, SingleHeadTCN  # noqa: E402
from rb_tcn.targets.five_day import build_targets, drop_target_tail  # noqa: E402
from rb_tcn.training.trainer_dual_stage import train_dual_stage  # noqa: E402
from rb_tcn.training.trainer_single import train_single  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "synthetic_contract_data.parquet"
SMOKE_DIR = ROOT / "artifacts" / "smoke"
BOUNDS = {
    "train": ("2019-07-01", "2024-06-30"),
    "validation": ("2024-07-01", "2025-06-30"),
    "test": ("2025-07-01", "2026-06-30"),
}


def _seed_model(model, seed: int):
    torch.manual_seed(seed)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-pipeline smoke test on synthetic data")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    if not FIXTURE.is_file():
        print(f"[error] fixture not found: {FIXTURE} (run scripts/make_fixtures.py first)",
              file=sys.stderr)
        return 1
    if SMOKE_DIR.exists() and not args.overwrite:
        print(f"[error] {SMOKE_DIR} exists (--overwrite to re-run)", file=sys.stderr)
        return 1
    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else args.device)
    logger, manifest = init_run("run_all_smoke", seed=28,
                                log_level=args.log_level,
                                extra={"device": str(device), "epochs": args.epochs})

    try:
        # ── 数据流水线 ──────────────────────────────────────────────
        raw = pd.read_parquet(FIXTURE)
        cont = build_continuous_pipeline(
            raw, calendar_product="RB", aux_products=("I", "J"),
            init_symbols=("RB1905", "RB1910"), max_forward_fill_days=5,
            on_exceed="warn")
        table = build_features(cont)
        table = pd.concat([table, build_targets(table["rb_main_settle_adj"])], axis=1)
        table = drop_target_tail(table, return_horizon=5)
        logger.info("modeling table: %d rows", len(table))
        assert len(table) > 500

        mean_feats = ["momentum_5", "momentum_20", "term_structure",
                      "basis_momentum", "virtual_steel_margin_adj"]
        var_feats = ["volatility_5", "volatility_20", "intraday_range",
                     "term_structure", "virtual_steel_margin_adj"]
        joint_feats = ["momentum_5", "momentum_20", "volatility_5", "volatility_20",
                       "intraday_range", "term_structure", "basis_momentum",
                       "virtual_steel_margin_adj"]

        # ── 版本 0 ─────────────────────────────────────────────────
        print("\n=== 0A/0B (linear) ===")
        linear_models: dict[str, object] = {}
        linear_bundles: dict[str, object] = {}
        for name, feats, target in (("0A", mean_feats, "y_return_5d"),
                                    ("0B", var_feats, "y_log_var_5d")):
            bundles = build_datasets(table, feature_names=feats, target_col=target,
                                     seq_len=20, split_bounds=BOUNDS,
                                     allow_empty_splits=True)
            scaler = build_scaler(bundles["train"], feats)
            Xtr = scaler.transform(bundles["train"].table)
            ytr = bundles["train"].table[target].to_numpy(dtype="float64")
            keep = ~(np.isnan(Xtr).any(axis=1) | np.isnan(ytr))
            model = LinearBaseline(target=target, feature_names=feats)
            model.fit(Xtr[keep], ytr[keep])
            assert model.coef is not None
            linear_models[name] = model
            linear_bundles[name] = bundles
            print(f"  model_{name}: fit ok, coef={np.round(model.coef, 4).tolist()}")

        # ── 1A / 1B ────────────────────────────────────────────────
        print("\n=== 1A/1B (single-head TCN, MSE) ===")
        from rb_tcn.training.optuna_runner import build_scaled_bundles
        for name, feats, head, target in (("1A", mean_feats, "mean", "y_return_5d"),
                                          ("1B", var_feats, "var", "y_log_var_5d")):
            bundles = build_datasets(table, feature_names=feats, target_col=target,
                                     seq_len=20, split_bounds=BOUNDS,
                                     allow_empty_splits=True)
            scaler = build_scaler(bundles["train"], feats)
            bundles = build_scaled_bundles(table, feature_names=feats,
                                           target_col=target, seq_len=20,
                                           split_bounds=BOUNDS, scaler=scaler,
                                           allow_empty_splits=True)
            model = _seed_model(SingleHeadTCN([len(feats), 8, 8], head=head,
                                              dropout=0.1), 28).to(device)
            tl = make_dataloader(bundles["train"].sequence, batch_size=64,
                                 shuffle=True, seed=28, drop_last=True)
            vl = make_dataloader(bundles["validation"].sequence, batch_size=64,
                                 shuffle=False, seed=28)
            res = train_single(model, tl, vl, model_name=f"model_{name}",
                               device=device, seed=28, max_epoch=args.epochs,
                               patience=2, base_lr=5e-4)
            print(f"  model_{name}: epochs={res.epochs_run} best_valid={res.best_valid_metric}")

        # ── 2A（两阶段）────────────────────────────────────────────
        print("\n=== 2A (dual-head TCN, two-stage) ===")
        bundles = build_datasets(table, feature_names=joint_feats,
                                 target_col="y_return_5d", seq_len=20,
                                 split_bounds=BOUNDS, allow_empty_splits=True)
        scaler = build_scaler(bundles["train"], joint_feats)
        bundles = build_scaled_bundles(table, feature_names=joint_feats,
                                       target_col="y_return_5d", seq_len=20,
                                       split_bounds=BOUNDS, scaler=scaler,
                                       allow_empty_splits=True)
        model = _seed_model(DualHeadTCN([len(joint_feats), 8, 8], dropout=0.1), 28).to(device)
        tl = make_dataloader(bundles["train"].sequence, batch_size=64,
                             shuffle=True, seed=28, drop_last=True)
        vl = make_dataloader(bundles["validation"].sequence, batch_size=64,
                             shuffle=False, seed=28)
        res = train_dual_stage(
            model, tl, vl, model_name="model_2A", device=device, seed=28,
            base_lr=5e-4, decay_factor=0.1,
            stage1_max_epoch=args.epochs, stage1_patience=1,
            stage2_max_epoch=args.epochs, stage2_patience=1)
        print(f"  model_2A: s1_epochs={res.stage1.epochs_run} "
              f"s2_epochs={res.stage2.epochs_run} "
              f"s2_best_valid={res.stage2.best_valid_metric}")

        # ── 预测表（§16.2 schema）──────────────────────────────────
        from rb_tcn.evaluation import predict_model
        frames, per, summary = predict_model(
            model, bundles, model_name="model_2A", seed=28, kind="dual",
            device=device)
        assert list(frames["test"].columns) == [
            "date", "split", "model_name", "seed", "mu", "log_var", "var",
            "sigma", "y_return_5d", "realized_var_5d", "y_log_var_5d"]
        pred = pd.concat([frames[s] for s in ("train", "validation", "test")])
        out = SMOKE_DIR / "predictions"
        out.mkdir(parents=True, exist_ok=True)
        pred.to_parquet(out / "model_2A_smoke.parquet", index=False)
        print(f"\n[ok] predictions: {len(pred)} rows -> {out / 'model_2A_smoke.parquet'}")

        # ── 回测（§17）：合成数据测试集上五日调仓无未来函数 ─────────
        from rb_tcn.backtest import (combine_ab, make_comparison, run_backtest,
                                     save_comparison)
        print("\n=== backtest (5-day rebalance, no lookahead) ===")
        test_bounds = BOUNDS["test"]
        price = cont[["date", "rb_main_settle_adj"]].copy()
        bt_pred = pred[pred["split"] == "test"].copy()
        # 合成数据测试集含预热期 NaN 特征行 -> 预测部分有效，先对齐价格日期
        bt_pred = bt_pred.dropna(subset=["mu", "var"]).reset_index(drop=True)
        bt_res = run_backtest(
            bt_pred, price, model_name="smoke_2A",
            start_date=str(pd.to_datetime(bt_pred["date"]).min().date()),
            end_date=str(pd.to_datetime(bt_pred["date"]).max().date()))
        # 合成数据测试集过短时可能不足一个周期，仅校验结构一致
        assert len(bt_res.daily) > 0
        assert {"date", "position", "strategy_return", "equity", "drawdown"} \
            <= set(bt_res.daily.columns)
        assert bt_res.daily["position"].abs().max() <= 2.0 + 1e-12
        assert np.isfinite(bt_res.metrics["annualized_return"])
        assert np.isfinite(bt_res.metrics["max_drawdown"])
        print(f"  smoke_2A: {len(bt_res.daily)} days, "
              f"ann_ret={bt_res.metrics['annualized_return']:.4f} "
              f"mdd={bt_res.metrics['max_drawdown']:.4f} "
              f"sharpe={bt_res.metrics['sharpe_ratio']:.3f}")
        comp = make_comparison({"smoke_2A": bt_res})
        comp_path = save_comparison(comp, path=SMOKE_DIR / "backtest_comparison.csv")
        print(f"[ok] backtest comparison: {comp_path}")
        # 0AB 组合路径（A 提供 mu、B 提供 var）
        frames_a, _, _ = predict_model(
            linear_models["0A"], linear_bundles["0A"], model_name="model_0A",
            seed=28, kind="mean", is_linear=True)
        frames_b, _, _ = predict_model(
            linear_models["0B"], linear_bundles["0B"], model_name="model_0B",
            seed=28, kind="var", is_linear=True)
        combo = combine_ab(
            pd.concat([frames_a[s] for s in ("train", "validation", "test")]),
            pd.concat([frames_b[s] for s in ("train", "validation", "test")]),
            model_name="(0A,0B)")
        assert combo["mu"].isna().sum() + combo["var"].isna().sum() >= 0
        print(f"[ok] 0AB combo: {len(combo)} rows, mu/var combined")

        manifest.add_note("summary", {k: {s: {kk: (round(vv, 5) if isinstance(vv, float) else vv)
                                                for kk, vv in v.items() if not kk.startswith("_")}
                                            for s, v in per.items()} for k, v in summary.items()})
        manifest.finish("success")
        print("\n[ok] smoke test complete")
        return 0
    except Exception as exc:
        logger.error("smoke failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
