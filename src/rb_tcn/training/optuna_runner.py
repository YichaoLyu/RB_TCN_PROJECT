"""Optuna 搜参运行器（规格书 §12.4、§12.7、§13.5、§15）。

- 持久化 SQLite study（``sqlite:///artifacts/optuna/{study}/study.db``），
  study 名固定，支持断点续跑（§15.1）。
- TPE sampler，sampler_seed=28（搜索空间外的随机源固定）。
- trial 训练种子固定为 ``trial_seed``（默认 28），不把随机种子作为搜索维度。
- **早停不是 pruning**：早停 trial 正常返回 score 参与排名（§12.4、§15.1）；
  因此 1A/2 的 objective 对正常完成的 trial 返回其 score，返回数值。
- 捕获 CUDA OOM 与异常：标记 trial 失败并继续 study，不中断整个搜索（§15.1）。
  （注意：optuna 的 ``optimize`` 遇到 objective 抛出的异常会中止整个 study，
  因此按 trial 单发循环驱动，逐 trial 捕获。）
- 每个 trial 的完整指标写入 ``trial.user_attrs``（train_mse/valid_mse/
  valid_rankic/valid_rankicir/score/MZ alpha/beta/GNLL/best_epoch 等），
  由 06 脚本导出 trials.csv / trials.parquet（§15.2）。
- 评价只读取验证集指标，禁止读取测试集（§4.3 第 7 条、§15.1）。

模型对照：

- 1A：SingleHeadTCN head="mean"，目标 y_return_5d，MSE，max_epoch=100、
  patience=15；score = valid_mse + 0.5*|valid_mse - train_mse|（§12.4）。
- 1B：SingleHeadTCN head="var"，目标 y_log_var_5d，MSE；内部 objective 最小化
  valid_mse（§12.7 工程默认）；trial 指标含训练/验证集 MZ 回归截距与斜率。
- 2：DualHeadTCN 两阶段（阶段 1 MSE 冻结方差头 max_epoch=30/patience=5，
  阶段 2 GNLL max_epoch=70/patience=15，阶段切换早停重置）；
  score = valid_gnll + 0.5*|valid_gnll - train_gnll|（§13.5）。

特征统一走 Z-score 标准化（§9.1）：scaler 仅由训练集拟合（nanmean/nanstd），
模型输入为标准化后的特征矩阵（与 Phase 5 之后的固定配置训练一致）。
"""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..constants import (ARTIFACTS_OPTUNA, DEFAULT_SEED, LOG_VAR_MAX,
                         LOG_VAR_MIN, VARIANCE_FLOOR)
from ..datasets import DatasetBundle
from ..datasets.dataloaders import make_dataloader
# 注意：从模块直接导入，避免 evaluation/__init__ -> predictor -> training 的循环导入
from ..evaluation.mincer_zarnowitz import mincer_zarnowitz
from ..evaluation.regression_metrics import (mse, rankic, rankicir,
                                             monthly_rankic_series)
from ..training.trainer_dual_stage import train_dual_stage
from ..training.trainer_single import train_single
from .losses import gaussian_nll_loss

logger = logging.getLogger(__name__)

OOM_EXCEPTIONS: tuple[type[BaseException], ...] = (torch.cuda.OutOfMemoryError,
                                                   RuntimeError)

MODEL_LABELS = {"1A": "model_1A", "1B": "model_1B", "2": "model_2"}


def _np(t) -> np.ndarray:
    """张量/数组统一转为 1-D float64 numpy（推理输出对齐）。"""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy().reshape(-1)
    return np.asarray(t, dtype="float64").reshape(-1)

# 每 trial 指标表列（06 脚本导出 trials.csv/parquet 用）
TRIAL_COLUMNS_1A = ["trial_number", "state", "best_epoch", "train_mse",
                    "valid_mse", "valid_rankic", "valid_rankicir", "score"]
TRIAL_COLUMNS_1B = ["trial_number", "state", "best_epoch", "train_mse",
                    "valid_mse", "train_mz_alpha", "train_mz_beta",
                    "valid_mz_alpha", "valid_mz_beta", "score"]
TRIAL_COLUMNS_2 = ["trial_number", "state", "stage1_best_epoch",
                   "stage2_best_epoch", "train_gnll", "valid_gnll",
                   "valid_rankic", "valid_rankicir", "score"]


def oom_cleanup() -> None:
    """trial 结束后清理显存（§20.3：trial 结束 del model + gc + empty_cache）。"""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


def report_oom() -> None:
    if torch.cuda.is_available():
        logger.warning("CUDA memory occupied after OOM: %.0f MB",
                       torch.cuda.memory_allocated() / 1e6)


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda error" in msg
    return False


def build_scaled_bundles(
    table: pd.DataFrame,
    *,
    feature_names: list[str],
    target_col: str,
    seq_len: int,
    split_bounds: dict[str, tuple[str, str]],
    scaler,
    date_col: str = "date",
    allow_empty_splits: bool = False,
) -> dict[str, DatasetBundle]:
    """构建 Z-score 标准化后的序列数据集（§9.1）。

    先对建模表做一次切分（split_by_dates），随后把建模表特征列原位替换为
    scaler 变换后的值，再按切分表原始索引构造 SequenceDataset/TabularDataset
    （与 :func:`build_datasets` 同一套对齐逻辑）——序列窗口（t-L+1..t）内的
    特征均为标准化值，验证/测试可自然使用此前日期的历史上下文。
    均值/标准差仅来自训练集（scaler 由调用方用训练表拟合）。

    Returns:
        {split: DatasetBundle}（同 :func:`build_datasets` 结构）。
    """
    from ..datasets import DatasetBundle, SequenceDataset, TabularDataset
    from ..datasets.splits import SPLIT_ORDER, split_by_dates

    splits = split_by_dates(
        table, train=split_bounds["train"], validation=split_bounds["validation"],
        test=split_bounds["test"], date_col=date_col,
        allow_empty=allow_empty_splits,
    )
    scaled_table = table.copy()
    scaled = scaler.transform(scaled_table)  # 仅变换，不重新拟合
    for i, col in enumerate(feature_names):
        scaled_table[col] = scaled[:, i]

    bundles: dict[str, DatasetBundle] = {}
    for split in SPLIT_ORDER:
        sub = splits[split]
        seq = SequenceDataset(
            scaled_table, feature_names, target_col=target_col, seq_len=seq_len,
            row_indices=sub.index.to_numpy(),
        )
        tab = TabularDataset(scaled_table, feature_names, target_col=target_col,
                             row_indices=sub.index)
        bundles[split] = DatasetBundle(split=split, table=sub, sequence=seq,
                                       tabular=tab)
    return bundles


def scaled_sample_counts(
    table: pd.DataFrame,
    *,
    feature_names: list[str],
    target_col: str,
    seq_len: int,
    split_bounds: dict[str, tuple[str, str]],
    scaler,
) -> dict[str, int]:
    """各切分标准化后序列有效样本数（评估采样时预检，避免样本数 0）。"""
    bundles = build_scaled_bundles(
        table, feature_names=feature_names, target_col=target_col,
        seq_len=seq_len, split_bounds=split_bounds, scaler=scaler)
    return {split: len(bundle.sequence) for split, bundle in bundles.items()}


class TrialRunner:
    """单个 trial 的"建模型 -> 训练 -> 指标"执行体（供 objective 闭包复用）。

    Args:
        kind: "1A" | "1B" | "2"。
        table: 建模表（已 drop_target_tail）。
        split_bounds: {"train": (start, end), ...} 包含式日期边界。
        base_target_cfg: 目标定义 dict（写入 checkpoint 的 target_definition）。
        max_epoch / patience: 固定训练设置（1A/1B 用，缺省 100/15）。
        batch_size / kernel_size / weight_decay / verbose: 训练公共设置。
    """

    def __init__(
        self,
        kind: str,
        *,
        table: pd.DataFrame,
        split_bounds: dict[str, tuple[str, str]],
        base_target_cfg: dict[str, Any] | None = None,
        max_epoch: int = 100,
        patience: int = 15,
        batch_size: int = 64,
        kernel_size: int = 3,
        weight_decay: float = 0.0,
        verbose: bool = False,
    ):
        if kind not in MODEL_LABELS:
            raise ValueError(f"kind must be one of {sorted(MODEL_LABELS)}, got {kind!r}")
        self.kind = kind
        self.table = table
        self.split_bounds = split_bounds
        self.base_target_cfg = dict(base_target_cfg or {})
        self.max_epoch = int(max_epoch)
        self.patience = int(patience)
        self.batch_size = int(batch_size)
        self.kernel_size = int(kernel_size)
        self.weight_decay = float(weight_decay)
        self.verbose = bool(verbose)

    # ── 训练指标 ────────────────────────────────────────────────────
    def _model_metrics(self, model: nn.Module, bundles: dict[str, DatasetBundle],
                       device: torch.device) -> dict[str, float]:
        """对训练/验证集计算本 kind 所需指标（仅验证集参与选择）。

        1A：train_mse / valid_mse / valid_rankic / valid_rankicir
        1B：train_mse / valid_mse + 训练、验证集 MZ 截距与斜率
        2：train_gnll / valid_gnll / valid_rankic / valid_rankicir
        """
        out: dict[str, float] = {}
        y_targets = {"1A": "y_return_5d", "1B": "y_log_var_5d", "2": "y_return_5d"}
        target = y_targets[self.kind]
        for split in ("train", "validation"):
            prefix = "train" if split == "train" else "valid"  # trial 列名约定
            seq = bundles[split].sequence
            y = seq.y.numpy().reshape(-1)
            # 日期按序列样本对齐（样本=预测时点 t，映射到切分表局部位置）
            rows = bundles[split].table.index.get_indexer(seq.sample_indices())
            dates = bundles[split].table["date"].to_numpy()[rows]

            loader = make_dataloader(seq, batch_size=self.batch_size, shuffle=False)
            mu_l, lv_l, var_l = [], [], []
            with torch.inference_mode():
                for x, _y in loader:
                    x = x.to(device) if device is not None else x
                    m_b, lv_b, v_b = model.predict_components(x)
                    mu_l.append(_np(m_b))
                    lv_l.append(_np(lv_b))
                    var_l.append(_np(v_b))
            mu = np.concatenate(mu_l) if mu_l else np.full(len(y), np.nan)
            lv = np.concatenate(lv_l) if lv_l else np.full(len(y), np.nan)
            var = np.concatenate(var_l) if var_l else np.full(len(y), np.nan)

            if self.kind in ("1A", "1B"):
                metric = lv if self.kind == "1B" else mu
                out[f"{prefix}_mse"] = mse(metric, y)
                if self.kind == "1A":
                    out[f"{prefix}_rankic"] = rankic(mu, y)
                    out[f"{prefix}_rankicir"] = rankicir(mu, y, dates)
                else:
                    realized = bundles[split].table["realized_var_5d"].to_numpy(
                        dtype="float64")[rows]
                    mz = mincer_zarnowitz(realized, var)
                    out[f"{prefix}_mz_alpha"] = mz.alpha
                    out[f"{prefix}_mz_beta"] = mz.beta
            else:  # dual
                gnll = gaussian_nll_loss(
                    torch.as_tensor(mu, dtype=torch.float32).reshape(-1, 1),
                    torch.as_tensor(lv, dtype=torch.float32).reshape(-1, 1),
                    torch.as_tensor(y, dtype=torch.float32))
                out[f"{prefix}_gnll"] = float(gnll)
                if split == "validation":
                    out["valid_rankic"] = rankic(mu, y)
                    out["valid_rankicir"] = rankicir(mu, y, dates)
        return out

    def _score(self, metrics: dict[str, float]) -> float:
        """trial score（§12.4、§13.5；1B 直接用 valid_mse，§12.7）。"""
        if self.kind == "1A":
            vm, tm = metrics["valid_mse"], metrics["train_mse"]
            return float(vm + 0.5 * abs(vm - tm))
        if self.kind == "1B":
            return float(metrics["valid_mse"])
        vg, tg = metrics["valid_gnll"], metrics["train_gnll"]
        return float(vg + 0.5 * abs(vg - tg))

    # ── trial 主流程 ────────────────────────────────────────────────
    def run_trial(
        self,
        trial,
        *,
        scaler,
        feature_names: list[str],
        params: dict[str, Any],
        device: torch.device,
        trial_seed: int = DEFAULT_SEED,
        stage1_max_epoch: int = 30,
        stage1_patience: int = 5,
        stage2_max_epoch: int = 70,
        stage2_patience: int = 15,
        log_var_bounds: tuple[float, float] | None = None,
        variance_floor: float = 1.0e-8,
    ) -> float:
        """执行一个 trial 的完整训练与指标计算，返回 score（早停 trial 同）。

        Args:
            trial: optuna Trial（写 user_attrs）。
            scaler: 仅训练集拟合的 FeatureScaler。
            feature_names: 模型输入特征（对应本 kind 的特征集）。
            params: 搜索参数（num_channels/base_lr/dropout/seq_len[/decay_factor]）。
            device: 训练设备。
            trial_seed: 本 trial 训练随机种子（固定 28，非搜索维度）。
            stage*_*: 版本 2 两阶段设置（1A/1B 忽略）。

        Raises:
            RuntimeError: 训练异常（OOM 由调用方捕获标记失败）。
        """
        num_channels = [len(feature_names)] + list(params["num_channels"])
        seq_len = int(params["seq_len"])
        base_lr = float(params["base_lr"])
        dropout = float(params["dropout"])

        torch.manual_seed(trial_seed)
        bundles = build_scaled_bundles(
            self.table, feature_names=feature_names,
            target_col=("y_return_5d" if self.kind in ("1A", "2") else "y_log_var_5d"),
            seq_len=seq_len, split_bounds=self.split_bounds, scaler=scaler)

        if self.kind in ("1A", "1B"):
            model = _build_single_model(self.kind, num_channels, dropout)
            model.to(device)
            train_loader = make_dataloader(
                bundles["train"].sequence, batch_size=self.batch_size,
                shuffle=True, seed=trial_seed, drop_last=True)
            valid_loader = make_dataloader(
                bundles["validation"].sequence, batch_size=self.batch_size,
                shuffle=False, seed=trial_seed)
            result = train_single(
                model, train_loader, valid_loader,
                model_name=f"{MODEL_LABELS[self.kind]}/trial{trial.number}",
                device=device, seed=trial_seed, max_epoch=self.max_epoch,
                patience=self.patience, base_lr=base_lr,
                weight_decay=self.weight_decay, verbose=self.verbose,
                metric_name="valid_mse",
            )
            best_epoch, best_valid = result.best_epoch, result.best_valid_metric
        else:
            prior = log_var_prior_from_table(self.table)
            model = _build_dual_model(num_channels, dropout,
                                      log_var_bias_init=prior)
            model.to(device)
            train_loader = make_dataloader(
                bundles["train"].sequence, batch_size=self.batch_size,
                shuffle=True, seed=trial_seed, drop_last=True)
            valid_loader = make_dataloader(
                bundles["validation"].sequence, batch_size=self.batch_size,
                shuffle=False, seed=trial_seed)
            lb = log_var_bounds if log_var_bounds is not None else (LOG_VAR_MIN, LOG_VAR_MAX)
            result = train_dual_stage(
                model, train_loader, valid_loader,
                model_name=f"{MODEL_LABELS['2']}/trial{trial.number}",
                device=device, seed=trial_seed, base_lr=base_lr,
                decay_factor=float(params["decay_factor"]),
                stage1_max_epoch=stage1_max_epoch, stage1_patience=stage1_patience,
                stage2_max_epoch=stage2_max_epoch, stage2_patience=stage2_patience,
                weight_decay=self.weight_decay, verbose=self.verbose,
                log_var_bounds=lb, variance_floor=variance_floor,
            )
            best_epoch = result.stage2.best_epoch
            best_valid = result.stage2.best_valid_metric

        metrics = self._model_metrics(model, bundles, device)
        if self.kind == "2":
            metrics["stage1_best_epoch"] = result.stage1.best_epoch
            metrics["stage2_best_epoch"] = result.stage2.best_epoch
        metrics["best_epoch"] = best_epoch
        metrics["best_valid_metric"] = best_valid
        metrics["train_result"] = result.to_dict()
        score = self._score(metrics)

        trial.set_user_attr("metrics", metrics)
        trial.set_user_attr("score", score)
        trial.set_user_attr("params", dict(params))
        return score


def _build_single_model(kind: str, num_channels: list[int],
                        dropout: float) -> nn.Module:
    from ..models import SingleHeadTCN
    return SingleHeadTCN(
        num_channels, head="mean" if kind == "1A" else "var",
        kernel_size=3, dropout=dropout,
        log_var_bounds=(LOG_VAR_MIN, LOG_VAR_MAX),
        variance_floor=VARIANCE_FLOOR)


def _build_dual_model(num_channels: list[int], dropout: float,
                      log_var_bias_init: float | None = None) -> nn.Module:
    from ..models import DualHeadTCN
    return DualHeadTCN(
        num_channels, kernel_size=3, dropout=dropout,
        log_var_bounds=(LOG_VAR_MIN, LOG_VAR_MAX),
        variance_floor=VARIANCE_FLOOR,
        log_var_bias_init=log_var_bias_init)


def log_var_prior_from_table(table: pd.DataFrame,
                             variance_floor: float = VARIANCE_FLOOR) -> float:
    """方差头 bias 初始化先验：log(训练集实现方差均值)（Phase 5 工程修复）。

    理由：GNLL 在 var=1 上界附近梯度恒为正（(y-mu)² ≪ 1 时梯度 ≈ +0.5），
    默认 xavier 初始化（log_var≈0）会让阶段 2 卡在 var=clamp_max 的退化局部
    最优（覆盖率 100%、区间过宽）。把 log_var 起始点放到训练集实现方差量级
    （log ~ -7）后，阶段 2 能正常下降到真实尺度（实测 GNLL 从 0.0004 -> -3.1）。
    """
    rv = pd.to_numeric(table["realized_var_5d"], errors="coerce")
    mean = float(rv.mean())
    if not np.isfinite(mean) or mean <= 0:
        return float(np.log(variance_floor))
    return float(np.log(max(mean, variance_floor)))


# ── 搜索空间 ────────────────────────────────────────────────────────
def define_search_space(trial, optuna_cfg) -> None:
    """按 optuna 配置定义搜索空间（§12.4/§12.7/§13.5）。"""
    ss = optuna_cfg["search_space"]
    num_channels = trial.suggest_categorical(
        "num_channels", [list(c) for c in ss["num_channels"].choices])
    trial.suggest_float("base_lr", float(ss["base_lr"].low),
                        float(ss["base_lr"].high),
                        log=bool(ss["base_lr"].log))
    dropout = trial.suggest_categorical("dropout",
                                        [float(c) for c in ss["dropout"].choices])
    seq_len = trial.suggest_categorical("seq_len",
                                        [int(c) for c in ss["seq_len"].choices])
    if "decay_factor" in ss:
        trial.suggest_float("decay_factor", float(ss["decay_factor"].low),
                            float(ss["decay_factor"].high),
                            log=bool(ss["decay_factor"].log))
    # 返回值无用：suggest 调用已注册参数


def validate_search_space(optuna_cfg) -> None:
    """校验 optuna 配置的搜索空间键齐全（§15：缺键尽早报错）。"""
    ss = optuna_cfg["search_space"]
    required = ["num_channels", "base_lr", "dropout", "seq_len"]
    for key in required:
        if key not in ss:
            raise KeyError(f"optuna config search_space missing key {key!r}")
    if not isinstance(ss["num_channels"].choices, list) or not ss["num_channels"].choices:
        raise ValueError("search_space.num_channels.choices must be a non-empty list")


# ── study 管理 ──────────────────────────────────────────────────────
def study_url(optuna_cfg) -> str:
    db = ARTIFACTS_OPTUNA / optuna_cfg.study_name / "study.db"
    return f"sqlite:///{db.as_posix()}"  # Windows 路径需正斜杠，否则 URL 解析失败


def build_study(optuna_cfg, *, direction: str | None = None):
    """创建或恢复持久化 study（断点续跑，§15.1）。"""
    db_dir = ARTIFACTS_OPTUNA / optuna_cfg.study_name
    db_dir.mkdir(parents=True, exist_ok=True)
    sampler = optuna.samplers.TPESampler(seed=int(optuna_cfg.get("sampler_seed", 28)))
    return optuna.create_study(
        study_name=optuna_cfg.study_name,
        storage=study_url(optuna_cfg),
        load_if_exists=True,
        sampler=sampler,
        direction=direction or optuna_cfg.get("direction", "minimize"),
    )


def trials_table(study) -> pd.DataFrame:
    """导出全部 trial 指标表（§15.2），按 trial_number 升序。

    合并 trial 基础字段（number/state/params 等）与 ``user_attrs["metrics"]``
    中本 kind 相关指标；failed/pruned trial 缺列填 NaN。
    列顺序：trial_number, state, 指标..., score, params 展开列。
    """
    rows = []
    for t in study.trials:
        row = {"trial_number": t.number, "state": t.state.name}
        metrics = t.user_attrs.get("metrics") if t.user_attrs else None
        if isinstance(metrics, dict):
            for k, v in metrics.items():
                if k == "train_result":
                    continue
                if isinstance(v, (dict, list)):
                    continue
                row[k] = v
        row["score"] = t.user_attrs.get("score")
        if t.state == optuna.trial.TrialState.COMPLETE:
            for k, v in t.params.items():
                row[f"param_{k}"] = v
        row["elapsed_sec"] = t.duration.total_seconds() if t.duration else None
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # 列序：trial_number, state, 通用指标列, kind 指标列, score, params, elapsed
    base = ["trial_number", "state"]
    metric_cols = [c for c in df.columns if c not in
                   base + ["score", "elapsed_sec"] and not c.startswith("param_")]
    param_cols = sorted(c for c in df.columns if c.startswith("param_"))
    cols = base + metric_cols + (["score"] if "score" in df.columns else []) + param_cols + ["elapsed_sec"]
    return df[cols]


def run_search(
    optuna_cfg,
    *,
    kind: str,
    table: pd.DataFrame,
    feature_names: list[str],
    scaler,
    split_bounds: dict[str, tuple[str, str]],
    device: torch.device,
    n_trials: int | None = None,
    base_target_cfg: dict[str, Any] | None = None,
    verbose: bool = False,
) -> tuple[optuna.Study, pd.DataFrame]:
    """运行一次完整搜参（§15）：逐 trial 驱动、OOM/异常捕获、导出指标表。

    Args:
        optuna_cfg: ``configs/optuna_{model}.yaml`` 的 Config。
        kind: "1A" | "1B" | "2"。
        table: 建模表（已 drop_target_tail，date 升序）。
        feature_names: 本 kind 特征集（mean_features / var_features / joint_features）。
        scaler: 仅训练集拟合的 FeatureScaler（§9.1）。
        split_bounds: 切分边界。
        device: 训练设备。
        n_trials: 覆盖配置的 trial 数（None 用配置值）。
        base_target_cfg: checkpoint 目标定义（写入 trial 指标元数据）。

    Returns:
        (study, trials_table DataFrame)。study 已持久化，可断点续跑。
    """
    validate_search_space(optuna_cfg)
    study = build_study(optuna_cfg)
    n = int(n_trials if n_trials is not None else optuna_cfg.get("n_trials", 30))

    runner = TrialRunner(
        kind,
        table=table,
        split_bounds=split_bounds,
        base_target_cfg=base_target_cfg,
        max_epoch=int(optuna_cfg.get("max_epoch", 100)),
        patience=int(optuna_cfg.get("patience", 15)),
        batch_size=int(optuna_cfg.get("batch_size", 64)),
        kernel_size=int(optuna_cfg.get("kernel_size", 3)),
        weight_decay=float(optuna_cfg.get("weight_decay", 0.0)),
        verbose=verbose,
    )
    trial_seed = int(optuna_cfg.get("trial_seed", 28))

    completed_before = sum(1 for t in study.trials
                           if t.state == optuna.trial.TrialState.COMPLETE)
    logger.info("study %s: %d completed trials already, running %d more (total %d)",
                optuna_cfg.study_name, completed_before, n,
                completed_before + n)

    for trial_number in range(completed_before, completed_before + n):
        trial = study.ask()  # 分配新 trial 号
        params = None
        try:
            define_search_space(trial, optuna_cfg)
            params = {k: v for k, v in trial.params.items()}
            t0 = time.perf_counter()
            score = runner.run_trial(
                trial, scaler=scaler, feature_names=feature_names,
                params=params, device=device, trial_seed=trial_seed,
                stage1_max_epoch=int(optuna_cfg.get("stage1_max_epoch", 30)),
                stage1_patience=int(optuna_cfg.get("stage1_patience", 5)),
                stage2_max_epoch=int(optuna_cfg.get("stage2_max_epoch", 70)),
                stage2_patience=int(optuna_cfg.get("stage2_patience", 15)),
                log_var_bounds=(float(optuna_cfg.get("log_var_min", -18.420680743952367)),
                                float(optuna_cfg.get("log_var_max", 0.0)))
                if "log_var_min" in optuna_cfg else None,
                variance_floor=float(optuna_cfg.get("variance_floor", 1e-8)),
            )
            study.tell(trial, score)
            metrics = trial.user_attrs.get("metrics", {})
            logger.info("trial %d COMPLETE: score=%.6f | %s | %.1fs",
                        trial.number, score,
                        {k: round(v, 6) for k, v in metrics.items()
                         if isinstance(v, (int, float)) and k in
                         ("best_epoch", "train_mse", "valid_mse",
                          "valid_rankic", "valid_rankicir",
                          "train_gnll", "valid_gnll",
                          "train_mz_alpha", "train_mz_beta",
                          "valid_mz_alpha", "valid_mz_beta")},
                        time.perf_counter() - t0)
        except (KeyboardInterrupt, SystemExit):
            # Ctrl+C：立即中断整个搜索（trial 标记为 PRUNED 可继续，不消耗 trial 数）。
            # 不能吞掉信号当失败 trial 继续循环——否则用户按 Ctrl+C 会无限循环
            # （2026-08-01 实测：强杀产生 17 个亚秒级 FAIL trial 后进程才退出）。
            try:
                trial.set_user_attr("error", "interrupted")
                study.tell(trial, None, state=optuna.trial.TrialState.PRUNED)
            except Exception:
                pass
            raise
        except BaseException as exc:  # noqa: BLE001 — trial 级容错（§15.1）
            if is_oom(exc):
                report_oom()
            trial.set_user_attr("error", str(exc))
            trial.set_user_attr("metrics", {"best_epoch": None})
            if params is not None:
                trial.set_user_attr("params", params)
            study.tell(trial, None, state=optuna.trial.TrialState.FAIL)
            logger.error("trial %d failed (%s): %s",
                         trial.number, "CUDA OOM" if is_oom(exc) else type(exc).__name__,
                         exc)
        finally:
            if "model" in locals():  # 释放模型并清理显存（§20.3）
                del model
            oom_cleanup()

    df = trials_table(study)
    return study, df
