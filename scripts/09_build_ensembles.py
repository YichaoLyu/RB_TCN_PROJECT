"""构建集成模型（规格书 §12.9、§13.8、§19）。

用法：
    python scripts/09_build_ensembles.py --ensembles 1C 2E

行为：
- 读取多种子预测 parquet（§16.2 schema，见 08_train_multiseed.py），
  由 src/rb_tcn/models/ensemble.py 按 (date, split) 对齐后组合：
  * 1C：mu = mean(mu_1A1..1A3)；var = mean(var_1B1..1B3)（方差水平平均，§12.9）
  * 2E：mu = mean(mu_2B..2D)；var = max(mean(mu^2+var) - mu^2, floor)（§13.8）
- 输出：artifacts/predictions/model_1C.parquet / model_2E.parquet（§16.2 schema，
  seed=NaN 表示集成）+ artifacts/models/versionX/{name}/ensemble.json 描述文件
  （成员 checkpoint 路径、公式；不复制底层权重，§13.8）。
- 缺少成员预测时给出清晰错误，不静默缺员。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from rb_tcn.config import save_json  # noqa: E402
from rb_tcn.constants import (ARTIFACTS_MODELS_V1, ARTIFACTS_MODELS_V2,  # noqa: E402
                              ARTIFACTS_PREDICTIONS,
                              MULTISEED_1A, MULTISEED_1B, MULTISEED_2,
                              MULTISEED_SEEDS, VARIANCE_FLOOR)
from rb_tcn.logging_utils import init_run  # noqa: E402
from rb_tcn.models.ensemble import PREDICTION_COLUMNS, build_1c, build_2e  # noqa: E402

ENSEMBLE_SPEC = {
    "1C": {
        "out_name": "model_1C",
        "out_dir": ARTIFACTS_MODELS_V1 / "model_1c",
        "mean_members": MULTISEED_1A,
        "var_members": MULTISEED_1B,
        "builder": build_1c,
    },
    "2E": {
        "out_name": "model_2E",
        "out_dir": ARTIFACTS_MODELS_V2 / "model_2e",
        "mean_members": MULTISEED_2,
        "var_members": MULTISEED_2,
        "builder": build_2e,
    },
}


MEMBER_SEED = {m: s for m, s in zip(MULTISEED_1A + MULTISEED_1B + MULTISEED_2,
                                    MULTISEED_SEEDS * 3)}


def load_member(name: str) -> pd.DataFrame:
    """读取成员预测 parquet，校验 schema（§16.2 固定列）。

    成员预测文件名约定：{model_name}_seed{seed}.parquet（08 脚本输出，
    每个成员用其真实种子，见 MEMBER_SEED）。
    """
    path = ARTIFACTS_PREDICTIONS / f"{name}_seed{MEMBER_SEED[name]}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"member prediction not found: {path}\n"
            f"run scripts/08_train_multiseed.py first")
    frame = pd.read_parquet(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{name} prediction missing columns: {missing}")
    return frame


def _member_checkpoint_path(member_name: str) -> Path:
    """成员 checkpoint 路径（多种子模型目录：{base}/multiseed/seed_{seed}/checkpoint.json）。"""
    seed = MEMBER_SEED[member_name]
    if member_name in MULTISEED_1A:
        base = ARTIFACTS_MODELS_V1 / "model_1a"
    elif member_name in MULTISEED_1B:
        base = ARTIFACTS_MODELS_V1 / "model_1b"
    else:
        base = ARTIFACTS_MODELS_V2 / "model_2"
    return base / "multiseed" / f"seed_{seed}" / "checkpoint.json"


def build_ensemble(name: str) -> dict:
    spec = ENSEMBLE_SPEC[name]
    mean_frames = [load_member(m) for m in spec["mean_members"]]
    var_frames = [load_member(m) for m in spec["var_members"]]
    builder = spec["builder"]
    if name == "1C":
        frame = builder(mean_frames, var_frames, model_name=spec["out_name"])
    else:  # 2E：同一组模型既提供 mu 也提供 var
        frame = builder(mean_frames, model_name=spec["out_name"])
    formula = {
        "1C": "mu = mean(mu_1A1..1A3); var = mean(var_1B1..1B3) (variance level, §12.9)",
        "2E": "mu = mean(mu_2B..2D); var = max(mean(mu^2+var) - mu^2, floor) (§13.8)",
    }[name]
    return {
        "name": name,
        "out_name": spec["out_name"],
        "members": list(spec["mean_members"] + spec["var_members"]),
        "formula": formula,
        "frame": frame,
        "out_dir": spec["out_dir"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ensemble models 1C / 2E")
    parser.add_argument("--ensembles", nargs="+", default=["1C", "2E"],
                        choices=sorted(ENSEMBLE_SPEC))
    parser.add_argument("--config", type=Path, default=None,
                        help="accepted for §19 CLI uniformity (ensembles read frozen selected trials)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="accepted for §19 CLI uniformity; ensemble build is CPU-only")
    parser.add_argument("--seed", type=int, default=28,
                        help="accepted for §19 CLI uniformity (build is deterministic)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="accepted for §19 CLI uniformity (build always rewrites outputs)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logger, manifest = init_run(
        args.run_name or "build_ensembles", seed=args.seed,
        extra={"ensembles": args.ensembles, "device": args.device})

    try:
        for name in args.ensembles:
            res = build_ensemble(name)
            out_dir = res["out_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            pred_path = ARTIFACTS_PREDICTIONS / f"{res['out_name']}.parquet"
            res["frame"].to_parquet(pred_path, index=False)
            desc = {
                "ensemble_name": res["out_name"],
                "members": res["members"],
                "formula": res["formula"],
                "prediction_file": str(pred_path),
                "member_checkpoints": [
                    str(_member_checkpoint_path(m)) for m in res["members"]
                ],
                "variance_floor": VARIANCE_FLOOR,
            }
            desc_path = save_json(out_dir / "ensemble.json", desc)
            manifest.add_output(f"{res['out_name']}_predictions", pred_path)
            manifest.add_output(f"{res['out_name']}_descriptor", desc_path)
            logger.info("ensemble %s built: %d rows -> %s",
                        res["out_name"], len(res["frame"]), pred_path)
            print(f"\n[ok] {res['out_name']}: {len(res['frame'])} rows -> "
                  f"{pred_path}")
            print(f"     descriptor: {desc_path}")
            print(f"     formula: {desc['formula']}")
        manifest.finish("success")
        print("\n[ok] ensembles done")
        return 0
    except Exception as exc:
        logger.error("ensemble build failed: %s", exc, exc_info=True)
        manifest.finish("failed")
        print(f"[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
