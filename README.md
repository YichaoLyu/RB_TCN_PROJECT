# RB-TCN：螺纹钢期货五日收益—风险预测与回测

基于 PyTorch 2.5.1+cu121、AKShare、Optuna 的研究工程：构建螺纹钢连续合约与多品种因子，
训练线性基线（0A/0B）、单头 TCN（1A/1B）、双头 TCN（2A），经 Optuna 搜参与人工选参、
多种子训练与集成（1C/2E），最后在测试集上无未来函数回测比较。

需求来源：`Original_Requirements.txt`；可执行规格：`RB_TCN_Project_Spec.md`；
实施进度：`PROGRESS.md`。

## 环境安装

```bash
# Python >= 3.10，建议使用独立 venv
python -m venv .venv
source .venv/Scripts/activate        # Windows: .venv\Scripts\activate

# torch 2.5.1+cu121（RTX 4060 使用 CUDA 12.1）
pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121

# 项目依赖与锁版本（见 requirements-lock.txt）
pip install -r requirements-lock.txt
pip install pytest
pip install -e . --no-build-isolation
```

## 目录结构

```text
configs/        12 个 YAML 配置（数据、因子、目标、模型、Optuna、回测）
src/rb_tcn/     正式逻辑包（数据、因子、模型、训练、评估、回测）
scripts/        命令行入口（01_download_data.py ... 11_run_backtest.py, make_fixtures.py）
data/raw|interim|processed   原始 / 中间 / 可建模数据
artifacts/      模型、Optuna、预测、指标、回测、运行清单
tests/          单元测试、集成测试、合成数据 fixtures
logs/           运行日志（run_id 唯一命名）
```

## 快速开始（项目已完成）

```bash
# 生成合成数据 fixture（确定性，种子 28）
python scripts/make_fixtures.py

# 运行单元测试
pytest

# 真实数据：下载 RB/I/J 日线（~78 合约，首次约 1 分钟，之后缓存命中）
python scripts/01_download_data.py --config configs/data.yaml

# 构建螺纹钢连续合约基础表（主力/远月递推 + 复权因子 + 辅助匹配）
python scripts/02_build_continuous.py --config configs/data.yaml
# 输出：data/interim/rb_continuous.parquet、data/interim/quality_report.json
```

## 完整执行顺序（Phase 1-6）

```bash
python scripts/01_download_data.py --config configs/data.yaml
python scripts/02_build_continuous.py --config configs/data.yaml
python scripts/03_build_dataset.py --data-config configs/data.yaml \
  --feature-config configs/features.yaml --target-config configs/targets.yaml
python scripts/04_train_version0.py --models 0A 0B
python scripts/05_train_fixed_tcn.py --model 1A --seed 28
python scripts/05_train_fixed_tcn.py --model 1B --seed 28
python scripts/05_train_fixed_tcn.py --model 2A --seed 28

# Phase 5：Optuna 搜参 -> 人工选 trial -> 多种子训练 -> 集成
python scripts/06_optuna_search.py --model 1A --n-trials 30
python scripts/07_select_trial.py --study model_1a      # 交互输入 trial 号
python scripts/08_train_multiseed.py --group 1A
python scripts/06_optuna_search.py --model 1B --n-trials 30
python scripts/07_select_trial.py --study model_1b
python scripts/08_train_multiseed.py --group 1B
python scripts/06_optuna_search.py --model 2 --n-trials 50
python scripts/07_select_trial.py --study model_2
python scripts/08_train_multiseed.py --group 2
python scripts/09_build_ensembles.py --ensembles 1C 2E

# Phase 6：评价与回测
python scripts/10_evaluate_models.py --all
python scripts/11_run_backtest.py --start-date 2025-07-01 --end-date 2026-06-23 \
  --models 0AB 1AB 1C 2A 2B 2E
```

说明：
- 06 搜参支持断点续跑（SQLite 持久化 study）：重复执行同一命令只补跑缺失 trial。
- 07 人工选择支持非交互：`--trial-number N`；重选不会静默覆盖旧选择文件。
- 08 多种子训练读取 07 冻结的参数文件，必须按 06→07→08 顺序执行。
- 特征统一走 Z-score 标准化（§9.1），scaler 仅由训练集拟合。
- 本轮人工冻结的 trial：1A=`59`、1B=`31`、模型 2=`61`。
- 数据配置截止 2026-06-30；删除无法形成五日标签的尾部后，测试预测与回测
  实际截止日为 2026-06-23。

## 最终测试集回测结果

最终回测于 2026-08-03 执行，区间为 2025-07-01 至 2026-06-23，共 237 个
交易日、48 次非重叠五日调仓。交易成本与滑点均按配置取 0；所有模型均无
无效预测周期。

| 模型 | 年化收益率 | 最大回撤 | 夏普比率 | 仓位触顶比例 |
|---|---:|---:|---:|---:|
| (0A,0B) | -15.72% | -19.44% | -0.861 | 84.81% |
| (1A,1B) | -25.08% | -30.54% | -1.463 | 95.36% |
| 1C | -9.76% | -20.26% | -0.506 | 99.58% |
| 2A | -27.01% | -34.83% | -1.611 | 89.03% |
| 2B | 0.13% | -16.58% | 0.006 | 97.47% |
| 2E | -12.22% | -20.26% | -0.666 | 91.14% |

测试期内 2B 的年化收益率、最大回撤和夏普比率均为六组中最好，但收益和
夏普接近于零，不能视为具有显著经济优势。该比较仅为样本外报告，不用于
再次选择或调参。完整逐日结果见
`artifacts/backtests/backtest_comparison.csv` 及同目录各模型明细。

## 常见错误处理

| 现象 | 处理 |
|---|---|
| Windows 下 DataLoader 多进程崩溃 | `num_workers=0` 或 2（规格书 §20.3） |
| AKShare 接口字段/返回变化 | 检查 `src/rb_tcn/data/akshare_client.py` 的字段映射与元数据 |
| 首次拉数网络中断 | 客户端支持本地缓存与断点续拉（`--overwrite` 强制重拉） |
| 新浪源 settle=0 脏数据 | 自动前向填充（有前值）或丢弃挂牌初期行（无前值），记录在日志 |
| 早期合约（如 I1901）返回空 | 自动标记 empty 跳过，不中止整体下载 |
| CUDA OOM 中断 Optuna | trial 级捕获，清理显存并标记失败，不中断 study |
| 复现差异 | 确认调用 `set_global_seed(seed)` 且确定性算法标记无警告 |
| Optuna categorical 传 list 警告 | optuna 对 list 值 categorical 打印 UserWarning（持久化仍正确），可忽略 |
| 06 重复执行 | SQLite study 断点续跑：只补跑缺失 trial（completed 数从 study 读取） |
| 07 重选 trial | 生成带时间戳版本文件，不静默覆盖旧选择（§15.2） |

## 工程默认定义（规格书 §24）

方差标签=未来五日日收益平方和；RankICIR=月度 RankIC 均值/标准差（不年化）；
1B 的 Optuna objective=验证集对数方差 MSE；优化器=AdamW(weight_decay=0)；
MZ 回归=实际方差对预测方差水平回归；回测信号 T 日生成、T+1 生效；
成本/滑点默认 0；波动率 ddof=1；log_var 上下界 [log(1e-8), log(1.0)]；
辅助品种最长前向填充 5 个螺纹钢交易日。
**双头模型方差头 bias 初始化 = log(训练集实现方差均值)**（约 −7.2）：GNLL 在
var=1 上界处梯度恒为正（(y−mu)²≪1），默认初始化会让方差头卡在退化区间
（coverage=100%、var≡1）；prior 初始化使 log_var 从真实量级起跳（详见 PROGRESS §5.7）。

## AI使用情况

- 前期讨论：DeepSeek-V4-Flash、DeepSeek-V4-Pro、GLM-5.2。
- 规格书撰写：使用GPT-5.6-Sol从原始需求文档整合出项目规格书。
- 代码生成：使用Claude Code v2.1.201调用DeepSeek-V4-Flash完成。
- 项目审计：使用Codex v0.146.0调用GPT-5.6-Sol完成。
