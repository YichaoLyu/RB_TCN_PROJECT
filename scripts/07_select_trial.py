"""Optuna trial 人工选择（规格书 §12.5、§13.6、§15.2、§19）。

用法：
    python scripts/07_select_trial.py --study model_1a          # 交互输入 trial 号
    python scripts/07_select_trial.py --study model_1a --trial-number 12

行为：
- 从持久化 SQLite study 读取全部 trial，按 trial_number 完整展示指标表。
- 交互模式提示用户输入 trial 编号（Ctrl+C 退出不改动）；
  非交互模式用 --trial-number 直接指定。
- 校验：trial 存在且状态为 COMPLETE（早停 trial 已是 COMPLETE，参与选择）。
- 选中参数保存为 artifacts/optuna/{study}/selected_trial.json，
  冻结参数文件供 08 多种子训练只读使用（§15.2）。
- 版本控制：同名文件已存在且内容不同时，写入带时间戳的
  selected_trial_v{NN}.json 并打印警告，禁止静默覆盖旧结果（§15.2 最后一条）。
- 禁止自动使用测试集指标辅助选择（§12.5 第 5 条）。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import optuna  # noqa: E402
import pandas as pd  # noqa: E402

from rb_tcn.config import load_config, save_json  # noqa: E402
from rb_tcn.constants import ARTIFACTS_OPTUNA  # noqa: E402
from rb_tcn.training.optuna_runner import build_study, trials_table  # noqa: E402

DISPLAY_COLUMNS = {
    "model_1a": ["trial_number", "state", "best_epoch", "train_mse",
                 "valid_mse", "valid_rankic", "valid_rankicir", "score"],
    "model_1b": ["trial_number", "state", "best_epoch", "train_mse",
                 "valid_mse", "train_mz_alpha", "train_mz_beta",
                 "valid_mz_alpha", "valid_mz_beta", "score"],
    "model_2": ["trial_number", "state", "stage1_best_epoch",
                "stage2_best_epoch", "train_gnll", "valid_gnll",
                "valid_rankic", "valid_rankicir", "score"],
}


def load_study(study_name: str, *, cfg_path: Path | None = None) -> optuna.Study:
    """从持久化 SQLite 恢复 study（含 user_attrs 中的 trial 指标）。"""
    if cfg_path is None:
        cfg_path = {
            "model_1a": "configs/optuna_1a.yaml",
            "model_1b": "configs/optuna_1b.yaml",
            "model_2": "configs/optuna_2.yaml",
        }[study_name]
    return build_study(load_config(cfg_path))


def select_trial(study: optuna.Study, trial_number: int) -> optuna.Trial:
    """校验并返回选中 trial（必须存在且状态 COMPLETE，§12.5 第 3 条）。"""
    trial = study.trials[trial_number]
    if trial.state != optuna.trial.TrialState.COMPLETE:
        raise ValueError(f"trial {trial_number} state is {trial.state.name}; "
                         "only COMPLETE trials are selectable")
    return trial


def save_selected(study_name: str, trial: optuna.Trial) -> Path:
    """冻结选中参数（§15.2），带版本控制不静默覆盖。"""
    out_dir = ARTIFACTS_OPTUNA / study_name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "study": study_name,
        "trial_number": trial.number,
        "state": trial.state.name,
        "score": trial.user_attrs.get("score"),
        "params": dict(trial.params),
        "metrics": trial.user_attrs.get("metrics"),
        "selected_at": datetime.now().isoformat(),
    }
    target = out_dir / "selected_trial.json"
    if target.is_file():
        existing = __import__("json").loads(target.read_text(encoding="utf-8"))
        if existing.get("trial_number") != trial.number or \
                existing.get("params") != dict(trial.params):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            target = out_dir / f"selected_trial_v{stamp}.json"
            print(f"[warn] previous selection exists; writing versioned file "
                  f"instead of overwriting (spec §15.2): {target}")
    save_json(target, payload)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description="Select best Optuna trial manually")
    parser.add_argument("--study", required=True,
                        choices=sorted(DISPLAY_COLUMNS),
                        help="model_1a | model_1b | model_2")
    parser.add_argument("--config", type=Path, default=None,
                        help="optuna config path (defaults to per-study configs/optuna_*.yaml)")
    parser.add_argument("--trial-number", type=int, default=None,
                        help="non-interactive selection (spec §12.5)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="accepted for §19 CLI uniformity; selection is CPU-only")
    parser.add_argument("--seed", type=int, default=28,
                        help="accepted for §19 CLI uniformity (selection is deterministic)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="accept for §19 CLI uniformity (selection versions new files, §15.2)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    try:
        study = load_study(args.study, cfg_path=args.config)
    except Exception as exc:
        print(f"[error] cannot load study {args.study}: {exc}\n"
              f"        run scripts/06_optuna_search.py --model "
              f"{args.study.split('_')[1].upper()} first", file=sys.stderr)
        return 1

    df = trials_table(study)
    if df.empty:
        print(f"[error] study {args.study} has no trials yet", file=sys.stderr)
        return 1

    print(f"\n=== study {args.study}: all {len(df)} trials ===")
    print(f"completed: {(df['state'] == 'COMPLETE').sum()} | "
          f"failed: {(df['state'] == 'FAIL').sum()} | "
          f"pruned: {(df['state'] == 'PRUNED').sum()}")

    cols = [c for c in DISPLAY_COLUMNS[args.study] if c in df.columns]
    display = df[cols].copy()
    for c in display.columns:
        if c not in ("trial_number", "state"):
            display[c] = display[c].round(6)
    print(display.to_string(index=False))

    print("\n[trial params]")
    param_cols = [c for c in df.columns if c.startswith("param_")]
    for _, row in df.iterrows():
        print(f"  trial {int(row['trial_number'])} "
              f"{dict(row[param_cols])}")

    if args.trial_number is not None:
        choice = args.trial_number
    else:
        print("\n请输入 trial 编号（回车取消，Ctrl+C 退出）:", end=" ", flush=True)
        try:
            line = sys.stdin.readline().strip()
        except KeyboardInterrupt:
            print("\n[abort] no trial selected")
            return 0
        if not line:
            print("[abort] no trial selected")
            return 0
        try:
            choice = int(line)
        except ValueError:
            print(f"[error] invalid trial number: {line!r}", file=sys.stderr)
            return 1

    try:
        trial = select_trial(study, choice)
    except (IndexError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1

    path = save_selected(args.study, trial)
    print(f"\n[ok] selected trial {trial.number}")
    print(f"    params: {trial.params}")
    print(f"    frozen to: {path}")
    print("    next: python scripts/08_train_multiseed.py --group "
          f"{args.study.split('_')[1].upper()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
