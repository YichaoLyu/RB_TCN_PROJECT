# 螺纹钢期货五日收益—风险预测与回测项目实施规范

> 文档性质：面向 coding agent 的可执行项目规格书  
> 需求来源：`Original_Requirements.txt`  
> 技术栈：Python、PyTorch 2.5.1+cu121、AKShare、Optuna  
> 目标硬件：单张 NVIDIA RTX 4060  
> 默认随机种子：28；多种子实验使用 28、32768、20260731

---

## 1. 项目目标

构建一套可复现、无未来函数、适合单张 RTX 4060 运行的研究与回测工程，用于：

1. 获取并整理螺纹钢、铁矿石、焦炭期货历史日线数据。
2. 按成交量规则构建螺纹钢主力连续合约、远月合约及复权因子。
3. 构建动量、波动率、期限结构、基差动量、虚拟钢厂利润和日内振幅因子。
4. 训练并评估三组模型：
   - 版本 0：线性均值模型与线性方差模型；
   - 版本 1：分别预测均值和对数方差的两个单头 TCN；
   - 版本 2：联合预测均值和对数方差的双头 TCN。
5. 对 TCN 模型执行 Optuna 搜参、人工选择 trial、多随机种子训练和集成。
6. 以 `mu / var` 生成五日调仓仓位，在测试集比较各模型的年化收益率、最大回撤和夏普比率。

## 2. 范围与非目标

### 2.1 本期范围

- 日频数据，不处理分钟或逐笔数据。
- 单品种交易标的：螺纹钢主力连续合约。
- 预测周期：未来 5 个交易日。
- 回测仅比较需求中列出的模型组合。
- 所有数据处理、训练、评估和回测均通过配置与命令行脚本执行。

### 2.2 非目标

- 不实现实盘下单、账户风控或交易所接入。
- 不进行跨品种组合优化。
- 不引入需求之外的宏观、现货或另类数据。
- 不默认计入手续费、滑点和保证金利息；相关接口须预留。
- 不使用测试集选择超参数、trial 或模型。

---

## 3. 固定约束

| 项目 | 约束 |
|---|---|
| PyTorch | `2.5.1+cu121` |
| GPU | 单张 RTX 4060 |
| 默认种子 | `28` |
| 多种子 | `28, 32768, 20260731` |
| TCN batch size | `64` |
| TCN kernel size | `3` |
| TCN normalization | `weight_norm` |
| TCN activation | `ReLU` |
| dilation | 按层自动生成 `[1, 2, 4, ...]` |
| 数据频率 | 日频 |
| 调仓频率 | 每 5 个交易日 |
| 仓位上限 | `abs(position) <= 2` |

### 3.1 可复现性要求

统一实现 `set_global_seed(seed, deterministic=True)`：

- `random.seed(seed)`
- `numpy.random.seed(seed)`
- `torch.manual_seed(seed)`
- `torch.cuda.manual_seed_all(seed)`
- DataLoader 使用显式 `generator` 与 `worker_init_fn`
- 设置 `PYTHONHASHSEED`
- 默认启用确定性算法；如某 CUDA 算子不支持，记录警告并在运行元数据中标记
- 保存 Python、PyTorch、CUDA、cuDNN、AKShare、Optuna 和显卡信息

---

## 4. 时间范围与数据切分

### 4.1 原始数据范围

从 **2018-05-01** 起拉取数据，用于形成滚动窗口、120 日标准差和序列样本。

### 4.2 数据集划分

| 数据集 | 起始日期 | 结束日期 | 用途 |
|---|---:|---:|---|
| Train | 2019-07-01 | 2024-06-30 | 拟合模型、拟合特征标准化器 |
| Validation | 2024-07-01 | 2025-06-30 | 早停、Optuna 评价、人工选 trial |
| Test | 2025-07-01 | 2026-06-30 | 最终评估与回测；不得参与选择 |

日期边界按实际交易日截取，均为包含式边界。

### 4.3 防泄漏原则

1. 时间切分必须先于模型训练，禁止随机切分。
2. 标准化器只能在训练集可用样本上拟合，再应用于验证集和测试集。
3. 任意时点 `t` 的特征只能使用 `t` 日及以前可获得的数据。
4. 标签可以使用 `t+1 ... t+5`，但只用于监督学习，不得进入输入。
5. 序列样本归属以预测时点 `t` 为准，不按序列起点归属。
6. 早停和超参数选择只能读取验证集指标。
7. 测试集仅在参数确定后一次性用于报告和回测。

---

## 5. 项目文件树

```text
rb_tcn_project/
├─ README.md
├─ pyproject.toml
├─ requirements-lock.txt
├─ .gitignore
├─ configs/
│  ├─ data.yaml
│  ├─ features.yaml
│  ├─ targets.yaml
│  ├─ backtest.yaml
│  ├─ model_0a.yaml
│  ├─ model_0b.yaml
│  ├─ model_1a.yaml
│  ├─ model_1b.yaml
│  ├─ model_2a.yaml
│  ├─ optuna_1a.yaml
│  ├─ optuna_1b.yaml
│  └─ optuna_2.yaml
├─ data/
│  ├─ raw/
│  │  ├─ rb/
│  │  ├─ i/
│  │  └─ j/
│  ├─ interim/
│  │  ├─ aligned_contracts.parquet
│  │  └─ rb_continuous.parquet
│  └─ processed/
│     ├─ modeling_table.parquet
│     ├─ data_dictionary.json
│     └─ split_manifest.json
├─ artifacts/
│  ├─ scalers/
│  ├─ models/
│  │  ├─ version0/
│  │  ├─ version1/
│  │  └─ version2/
│  ├─ optuna/
│  ├─ predictions/
│  ├─ metrics/
│  ├─ backtests/
│  ├─ figures/
│  └─ run_manifests/
├─ logs/
├─ notebooks/
│  └─ exploration_only.ipynb
├─ scripts/
│  ├─ 01_download_data.py
│  ├─ 02_build_continuous.py
│  ├─ 03_build_dataset.py
│  ├─ 04_train_version0.py
│  ├─ 05_train_fixed_tcn.py
│  ├─ 06_optuna_search.py
│  ├─ 07_select_trial.py
│  ├─ 08_train_multiseed.py
│  ├─ 09_build_ensembles.py
│  ├─ 10_evaluate_models.py
│  ├─ 11_run_backtest.py
│  └─ run_all_smoke.py
├─ src/
│  └─ rb_tcn/
│     ├─ __init__.py
│     ├─ constants.py
│     ├─ reproducibility.py
│     ├─ logging_utils.py
│     ├─ config.py
│     ├─ data/
│     │  ├─ akshare_client.py
│     │  ├─ contract_codes.py
│     │  ├─ downloader.py
│     │  ├─ calendar.py
│     │  ├─ continuous_contract.py
│     │  ├─ adjustment.py
│     │  ├─ schema.py
│     │  └─ validation.py
│     ├─ features/
│     │  ├─ returns.py
│     │  ├─ momentum.py
│     │  ├─ volatility.py
│     │  ├─ term_structure.py
│     │  ├─ basis_momentum.py
│     │  ├─ virtual_margin.py
│     │  ├─ intraday_range.py
│     │  └─ pipeline.py
│     ├─ targets/
│     │  └─ five_day.py
│     ├─ datasets/
│     │  ├─ splits.py
│     │  ├─ scaler.py
│     │  ├─ tabular.py
│     │  ├─ sequence.py
│     │  └─ dataloaders.py
│     ├─ models/
│     │  ├─ linear.py
│     │  ├─ tcn_blocks.py
│     │  ├─ single_head_tcn.py
│     │  ├─ dual_head_tcn.py
│     │  └─ ensemble.py
│     ├─ training/
│     │  ├─ losses.py
│     │  ├─ early_stopping.py
│     │  ├─ trainer_single.py
│     │  ├─ trainer_dual_stage.py
│     │  ├─ checkpoint.py
│     │  └─ optuna_runner.py
│     ├─ evaluation/
│     │  ├─ regression_metrics.py
│     │  ├─ rank_metrics.py
│     │  ├─ calibration.py
│     │  ├─ mincer_zarnowitz.py
│     │  └─ reporter.py
│     └─ backtest/
│        ├─ signals.py
│        ├─ engine.py
│        ├─ performance.py
│        └─ comparison.py
└─ tests/
   ├─ unit/
   │  ├─ test_contract_roll.py
   │  ├─ test_adjustment.py
   │  ├─ test_features.py
   │  ├─ test_targets.py
   │  ├─ test_sequence_dataset.py
   │  ├─ test_tcn_shapes.py
   │  ├─ test_losses.py
   │  ├─ test_ensemble.py
   │  └─ test_backtest_no_lookahead.py
   ├─ integration/
   │  ├─ test_data_pipeline.py
   │  ├─ test_train_smoke.py
   │  └─ test_end_to_end_smoke.py
   └─ fixtures/
      └─ synthetic_contract_data.parquet
```

### 5.1 目录规则

- `data/raw`：原始接口返回结果，只追加或重拉，不人工修改。
- `data/interim`：对齐、连续合约等中间结果。
- `data/processed`：最终可建模表与切分清单。
- `artifacts`：模型、指标、预测、trial、回测和运行元数据。
- `notebooks`：仅探索，不承载正式生产逻辑。
- 所有正式逻辑放在 `src/rb_tcn`，`scripts` 只负责解析参数并调用模块。

---

## 6. 数据获取与连续合约构建

## 6.1 数据源

使用 AKShare。优先调查并封装以下接口：

- `futures_zh_daily_sina`
- 其他能够稳定获得所需期货日线字段的 AKShare 接口

AKShare 接口可能发生字段或可用性变化，因此 `akshare_client.py` 必须：

1. 将外部字段映射到项目内部统一字段；
2. 对缺列、空返回、重复日期、异常类型抛出清晰错误；
3. 支持本地缓存与断点续拉；
4. 在元数据中记录接口名、拉取时间和 AKShare 版本。

## 6.2 合约集合

- 螺纹钢：1、5、10 月合约；代码前缀 `RB`
- 铁矿石：1、5、9 月合约；代码前缀 `I`
- 焦炭：1、5、9 月合约；代码前缀 `J`

需要覆盖从 2018-05 起至测试期结束，并额外拉取连续构造所需的相邻下一合约。

## 6.3 原始统一字段

每个合约日线至少包含：

```text
date
symbol
product
contract_year
contract_month
open
high
low
close
settle
volume
open_interest          # 接口可得时保留
source
```

其中核心计算必须使用 `settle`；若某接口缺失结算价，不得静默用收盘价替代，应报错或在配置中显式允许替代。

## 6.4 交易日历对齐

1. 以螺纹钢交易日为主日历。
2. 铁矿石、焦炭数据左连接至螺纹钢日历。
3. 对铁矿石、焦炭缺失值执行前向填充。
4. 禁止后向填充。
5. 每个字段记录连续前向填充天数；超过配置阈值时警告或报错。
6. 螺纹钢主力与远月自身所需字段缺失时，不得通过跨日填充伪造可交易价格。

## 6.5 螺纹钢主力与远月选择

### 初始化

首个可用交易日：

1. 比较螺纹 `1905` 与 `1910` 的成交量；
2. 成交量较大者设为主力；
3. 主力后的下一个标准月份合约设为远月；
4. 复权因子 `adjustment_factor = 1.0`。

如初始化合约在实际接口中不可用，程序必须终止并输出可用合约列表，不得自行改用其他合约。

### 每日递推

设 T 日主力为 `M_T`，远月为 `F_T`：

```python
if volume(M_T, T) >= volume(F_T, T):
    M_{T+1} = M_T
    F_{T+1} = F_T
    factor_{T+1} = factor_T
else:
    later_nonzero = count_nonzero_volume_contracts_after(M_T, on=T)
    if later_nonzero > 1:
        M_{T+1} = F_T
        F_{T+1} = next_standard_contract(M_{T+1})
        factor_{T+1} = factor_T * settle(M_T, T+1) / settle(M_{T+1}, T+1)
    else:
        M_{T+1} = M_T
        F_{T+1} = F_T
        factor_{T+1} = factor_T
```

### 关键实现要求

- T 日成交量仅决定 T+1 日合约，严禁在 T 日提前切换。
- 换月复权比率使用 T+1 日旧、新合约结算价。
- 只有旧、新合约 T+1 日结算价均可用时才允许换月。
- “主力合约后还有几个成交量非零合约”必须按到期月份顺序计算，而非字符串排序。
- 保存每日换月标记、旧主力、新主力和换月原因，便于审计。
- 复权结算价定义为：

```text
rb_main_settle_adj = rb_main_settle_raw * adjustment_factor
```

## 6.6 铁矿石与焦炭对应合约

按螺纹钢主力交割月份映射：

| 螺纹钢主力月份 | 铁矿石对应月份 | 焦炭对应月份 |
|---:|---:|---:|
| 1 | 1 | 1 |
| 5 | 5 | 5 |
| 10 | 9 | 9 |

年份需按实际到期顺序匹配，不能仅替换月份。例如，跨年时须确保对应合约与螺纹主力属于同一生产/交割周期。

## 6.7 最终基础表字段

至少输出：

```text
date
rb_main_symbol
rb_far_symbol
rb_adjustment_factor
rb_main_settle_raw
rb_main_settle_adj
rb_main_high_raw
rb_main_low_raw
rb_main_volume
rb_main_log_return_1d
rb_main_log_return_5d
rb_far_settle_raw
rb_far_volume
rb_far_log_return_5d
month_gap
j_matched_symbol
j_matched_settle_raw
i_matched_symbol
i_matched_settle_raw
roll_flag
```

并保存为 `data/interim/rb_continuous.parquet`。

---

## 7. 因子构建

所有因子在时点 `t` 只能使用 `t` 日及以前的数据。

设复权结算价为 `P_t^adj`，原始主力结算价为 `P_t^main`，远月结算价为 `P_t^far`。

### 7.1 动量

```text
momentum_n(t) = log(P_t^adj / P_{t-n}^adj)
```

构建：

- `momentum_5`
- `momentum_20`

### 7.2 波动率

先定义复权价的一日对数收益：

```text
r_t = log(P_t^adj / P_{t-1}^adj)
```

再定义：

```text
volatility_n(t) = std(r_{t-n+1}, ..., r_t)
```

构建：

- `volatility_5`
- `volatility_20`

工程约定：默认使用样本标准差 `ddof=1`；可在配置中修改，但全项目必须一致。

### 7.3 期限结构

```text
term_structure(t)
= log(P_t^far / P_t^main) / month_gap_t
```

- 使用不复权结算价。
- `month_gap` 为按自然月份计算的正整数，必须正确处理跨年。

### 7.4 基差动量

```text
basis_momentum(t)
= [far_log_return_5d(t) - main_log_return_5d(t)] / month_gap_t
```

主力与远月的 5 日收益均按各自未复权结算价计算；换月导致合约身份变化时，窗口内必须使用“当日所选合约序列”的价格，且不得拼接未来已知合约。

### 7.5 虚拟钢厂利润

```text
virtual_steel_margin(t)
= rb_main_settle_raw(t)
  - 1.6 * iron_ore_matched_settle_raw(t)
  - 0.5 * coke_matched_settle_raw(t)
```

### 7.6 调整后虚拟钢厂利润

```text
virtual_steel_margin_adj(t)
= virtual_steel_margin(t)
  / rolling_std_120(virtual_steel_margin, ending_at=t)
```

- 滚动窗口只包含 `t` 及以前数据。
- 默认要求至少 120 个有效观测；不足时为 `NaN`。
- 分母低于 `std_floor` 时输出 `NaN` 并记录异常，不得直接除零。
- 该定义不是减均值后的标准 Z-score，字段名必须保持 `virtual_steel_margin_adj`，避免误标为 `zscore`。

### 7.7 日内振幅

```text
intraday_range(t) = log(high_t / low_t)
```

使用当日主力合约原始最高价与最低价。

### 7.8 特征集合

```python
MEAN_FEATURES = [
    "momentum_5",
    "momentum_20",
    "term_structure",
    "basis_momentum",
    "virtual_steel_margin_adj",
]

VAR_FEATURES = [
    "volatility_5",
    "volatility_20",
    "intraday_range",
    "term_structure",
    "virtual_steel_margin_adj",
]

JOINT_FEATURES = [
    "momentum_5",
    "momentum_20",
    "volatility_5",
    "volatility_20",
    "intraday_range",
    "term_structure",
    "basis_momentum",
    "virtual_steel_margin_adj",
]
```

---

## 8. 标签定义

原始需求明确预测“未来 5 日收益率期望”和“未来 5 日对数方差”，但未给出方差代理变量的精确公式。为保证可执行性，本项目采用以下**工程默认定义**，并通过 `configs/targets.yaml` 显式记录；如用户另行指定，只替换目标模块，不修改其余流程。

### 8.1 未来五日收益标签

```text
y_return_5d(t) = log(P_{t+5}^adj / P_t^adj)
```

该标签同时用于：

- 版本 0A、1A 的监督目标；
- 版本 2 的高斯 NLL 观测值；
- RankIC、RankICIR 和覆盖率评价。

### 8.2 未来五日实现方差代理

默认使用未来五个一日对数收益平方和：

```text
realized_var_5d(t) = Σ[r_{t+i}²], i=1..5
```

再定义：

```text
y_log_var_5d(t) = log(max(realized_var_5d(t), variance_floor))
```

用途：

- 版本 0B、1B 的监督目标；
- Mincer–Zarnowitz 方差校准回归中的实际方差。

默认 `variance_floor = 1e-8`，写入配置且随模型保存。

### 8.3 标签尾部处理

最后 5 个交易日无法形成标签，必须删除。删除应发生在完整特征和标签表生成后，并在 `split_manifest.json` 中记录每个数据集实际样本数。

---

## 9. 特征标准化与样本构造

## 9.1 标准化

- 线性模型和 TCN 均默认对输入特征执行逐列 Z-score。
- 均值与标准差仅用训练集的可用时点拟合。
- 标准差低于 `1e-12` 的特征视为常数特征并报错。
- 不对日期、代码、标签和原始价格标准化。
- 保存 scaler 的均值、标准差、特征顺序和拟合日期范围。

## 9.2 线性模型样本

每个时点一行，不使用序列窗口。

## 9.3 TCN 序列样本

对于预测时点 `t` 和序列长度 `L`：

```text
X_t = features[t-L+1 : t]
y_t = target[t]
```

输出张量形状：

```text
X: [batch, channels=num_features, seq_len]
y: [batch, 1]
```

- 窗口内任意特征缺失则删除该样本。
- 验证集与测试集的首批样本允许使用此前时间段的历史特征作为上下文，但标签归属必须在当前数据集内。
- 上下文只用于构建输入，不得将前一数据集标签混入当前指标。

---

## 10. 版本 0：线性基线

## 10.1 模型 0A

- 模型：普通最小二乘线性回归，含截距。
- 特征：`MEAN_FEATURES`
- 目标：`y_return_5d`
- 输出：`mu`

## 10.2 模型 0B

- 模型：普通最小二乘线性回归，含截距。
- 特征：`VAR_FEATURES`
- 目标：`y_log_var_5d`
- 原始输出：`log_var`
- 方差输出：

```text
var = max(exp(clamp(log_var, log_var_min, log_var_max)), variance_floor)
```

默认：

```text
log_var_min = log(1e-8)
log_var_max = log(1.0)
```

上限应配置化并在运行报告中注明。

## 10.3 版本 0 保存内容

- 回归系数、截距、特征顺序
- scaler
- train/validation/test 预测
- 评价指标
- 配置快照与运行环境

---

## 11. TCN 公共结构

## 11.1 残差块

每个 `TemporalBlock`：

1. 因果 `Conv1d`
2. `weight_norm`
3. `Chomp1d` 移除右侧填充
4. `ReLU`
5. `Dropout`
6. 第二组同结构卷积
7. 残差连接；通道不一致时用 `1x1 Conv1d`
8. 残差相加后 `ReLU`

### 11.2 dilation

若 `num_channels` 有 N 层：

```text
dilations = [2^0, 2^1, ..., 2^(N-1)]
```

### 11.3 输出特征

TCN 输出 `[B, C_out, L]`，只取最后一个时间步：

```python
h = tcn(x)[:, :, -1]
```

### 11.4 初始化

- Conv1d 和 Linear 使用显式初始化函数。
- 初始化受当前模型 seed 控制。
- 不依赖库默认初始化而不记录。

---

## 12. 版本 1：两个单头 TCN

## 12.1 公共训练设置

- batch size：64
- kernel size：3
- loss：MSE
- max epochs：100
- early stopping patience：15
- early stopping 监控：验证集 MSE
- 恢复并保存验证 MSE 最佳 checkpoint
- 优化器：工程默认使用 AdamW；`weight_decay=0`，除非配置另有声明
- 不启用学习率调度器，避免引入需求外变量

## 12.2 固定配置模型 1A

```yaml
name: model_1A
features: MEAN_FEATURES
target: y_return_5d
num_channels: [16, 32, 16]
base_lr: 0.0005
dropout: 0.23
seq_len: 20
```

输出：`mu`。

## 12.3 固定配置模型 1B

```yaml
name: model_1B
features: VAR_FEATURES
target: y_log_var_5d
num_channels: [16, 32, 16, 16]
base_lr: 0.0005
dropout: 0.23
seq_len: 20
```

输出：`log_var`，推理时转换为带下限的 `var`。

## 12.4 模型 1A Optuna 搜参

- trial 数：30
- sampler seed：28
- 搜索空间：

```yaml
num_channels:
  - [16, 32]
  - [16, 32, 16]
  - [16, 32, 64]
  - [16, 32, 64, 32]
base_lr:
  type: float
  low: 0.0001
  high: 0.001
  log: true
dropout: [0.1, 0.23, 0.37, 0.5]
seq_len: [10, 20, 30]
```

每个 trial 必须输出：

```text
trial_number
state
best_epoch
train_mse
valid_mse
valid_rankic
valid_rankicir
score
params
```

```text
score = valid_mse + 0.5 * abs(valid_mse - train_mse)
```

早停 trial 仍为正常完成 trial，必须计算并参与排名。

## 12.5 模型 1A trial 人工选择

搜索完成后：

1. 将全部 30 个 trial 按 trial number 展示并导出 CSV/Parquet。
2. CLI 提示用户输入 trial number。
3. 校验 trial 存在且状态可用。
4. 将选中参数保存为 `artifacts/optuna/model_1a/selected_trial.json`。
5. 禁止自动使用测试集指标辅助选择。

支持非交互参数：

```bash
python scripts/07_select_trial.py --study model_1a --trial-number 12
```

## 12.6 模型 1A 多种子训练

用选中参数分别训练：

| 名称 | seed |
|---|---:|
| 1A1 | 28 |
| 1A2 | 32768 |
| 1A3 | 20260731 |

报告 train/validation/test：

- MSE
- RankIC
- RankICIR

## 12.7 模型 1B Optuna 搜参

- trial 数：30
- sampler seed：28
- 搜索空间：

```yaml
num_channels:
  - [16, 32, 16]
  - [16, 32, 64]
  - [16, 32, 64, 32]
base_lr:
  type: float
  low: 0.0001
  high: 0.001
  log: true
dropout: [0.1, 0.23, 0.37, 0.5]
seq_len: [20, 40, 60]
```

每个 trial 展示训练集和验证集：

- MSE（对 `y_log_var_5d`）
- Mincer–Zarnowitz 截距 `alpha`
- Mincer–Zarnowitz 斜率 `beta`
- best epoch
- 参数

为便于排序，内部 Optuna objective 默认使用 `valid_mse`；原始需求未另行指定 1B 的复合 score，报告中不得伪称使用了其他评分。

## 12.8 模型 1B 多种子训练

| 名称 | seed |
|---|---:|
| 1B1 | 28 |
| 1B2 | 32768 |
| 1B3 | 20260731 |

报告 train/validation/test：

- MSE
- Mincer–Zarnowitz `alpha`
- Mincer–Zarnowitz `beta`

## 12.9 模型 1C 集成

对三个均值模型和三个方差模型分别算术平均：

```text
mu_1C = mean(mu_1A1, mu_1A2, mu_1A3)
var_1C = mean(var_1B1, var_1B2, var_1B3)
```

注意：必须先将 1B 的 `log_var` 转成 `var`，再平均；禁止直接平均对数方差后当作方差。

---

## 13. 版本 2：双头 TCN

## 13.1 输入与输出

输入特征：`JOINT_FEATURES`。

共享 TCN 后接两个输出头：

```python
mean_head = Linear(out_channels, 1)
log_var_head = Sequential(
    Linear(out_channels, 16),
    SiLU(),
    Linear(16, 1),
)
```

输出：

```text
mu
log_var
var = exp(clamped_log_var), with variance floor
```

## 13.2 高斯 NLL

对未来五日收益 `y_return_5d`：

```text
GNLL = mean[0.5 * (log_var + (y - mu)^2 / var)]
```

常数项 `0.5*log(2π)`可省略，但训练、Optuna 和报告必须保持同一口径。

为防数值异常：

```text
log_var = clamp(raw_log_var, log_var_min, log_var_max)
var = exp(log_var)
var = max(var, variance_floor)
```

## 13.3 两阶段训练

### 阶段 1：均值预训练

- 冻结方差头参数。
- loss：均值头预测与 `y_return_5d` 的 MSE。
- max epochs：30
- learning rate：`base_lr`
- patience：5
- 监控：validation MSE
- 阶段结束恢复该阶段最佳共享层与均值头权重。

### 阶段 2：联合训练

- 解冻全部参数。
- 重新创建优化器，确保方差头参数被加入。
- loss：GNLL
- max epochs：70
- learning rate：`base_lr * decay_factor`
- patience：15
- 监控：validation GNLL
- 切换阶段时必须将 `best_score = +inf`、patience counter 和最佳 checkpoint 状态全部重置。
- 阶段结束恢复 validation GNLL 最佳权重。

## 13.4 固定配置模型 2A

```yaml
name: model_2A
features: JOINT_FEATURES
num_channels: [16, 32, 16]
base_lr: 0.0005
decay_factor: 0.1
dropout: 0.23
seq_len: 20
batch_size: 64
kernel_size: 3
```

模型必须先作为 smoke/full run 跑通并保存，再执行 Optuna。

## 13.5 模型 2 Optuna 搜参

- trial 数：50
- sampler seed：28
- 搜索空间：

```yaml
num_channels:
  - [16, 32]
  - [16, 32, 16]
  - [16, 32, 64]
  - [32, 64, 32]
  - [16, 32, 64, 32]
base_lr:
  type: float
  low: 0.0001
  high: 0.001
  log: true
decay_factor:
  type: float
  low: 0.05
  high: 0.5
  log: true
dropout: [0.1, 0.23, 0.37, 0.5]
seq_len: [10, 20, 30]
```

每个 trial 输出：

```text
trial_number
state
stage1_best_epoch
stage2_best_epoch
train_gnll
valid_gnll
valid_rankic
valid_rankicir
score
params
```

```text
score = valid_gnll + 0.5 * abs(valid_gnll - train_gnll)
```

Optuna objective 使用该 `score` 最小化。

## 13.6 模型 2 trial 人工选择

展示全部 50 个 trial，由用户输入 trial number，保存选中参数。逻辑与版本 1A 相同。

## 13.7 模型 2 多种子训练

| 名称 | seed |
|---|---:|
| 2B | 28 |
| 2C | 32768 |
| 2D | 20260731 |

每个模型报告 train/validation/test：

- GNLL
- RankIC
- RankICIR
- 95% Coverage

```text
lower = mu - 1.96 * sigma
upper = mu + 1.96 * sigma
coverage = mean(lower <= y_return_5d <= upper)
```

## 13.8 模型 2E 集成

先计算：

```text
mu_E = mean(mu_2B, mu_2C, mu_2D)
second_moment_E = mean(mu_i^2 + var_i)
var_E = max(second_moment_E - mu_E^2, variance_floor)
```

保存集成描述文件，不复制三份底层权重；描述文件记录成员 checkpoint、权重和集成公式。

---

## 14. 指标定义

## 14.1 MSE

```text
MSE = mean((prediction - target)^2)
```

对均值模型使用收益目标；对 1B 使用对数方差目标。

## 14.2 RankIC

单品种时间序列上的 RankIC 定义为预测值和实际值在评估区间内的 Spearman 相关系数。

- 均值模型：`corr_rank(mu, y_return_5d)`
- 双头模型的 RankIC 同样只评价均值头
- 样本数不足或任一序列为常数时返回 `NaN` 并记录原因

## 14.3 RankICIR

原始需求未指定 RankICIR 的时间分组。工程默认：

1. 按自然月计算月度 RankIC；
2. 每月有效样本数少于 5 时跳过；
3. `RankICIR = mean(monthly_rankic) / std(monthly_rankic, ddof=1)`；
4. 不年化。

必须同时保存月度 RankIC 明细，以便用户改用其他定义。

## 14.4 Mincer–Zarnowitz 回归

方差校准默认在方差水平上执行：

```text
realized_var_5d = alpha + beta * predicted_var_5d + error
```

报告：

- `alpha`
- `beta`
- 可选：标准误、R²、联合检验 `alpha=0, beta=1`

预测方差先由 `exp(log_var)` 转换并应用方差下限。

## 14.5 GNLL

按第 13.2 节统一定义。训练集和验证集的 GNLL 必须在相同 checkpoint 上计算。

## 14.6 Coverage

评价未来五日收益是否落入高斯 95% 预测区间。除总覆盖率外，建议保存区间平均宽度，但不得替代原始需求指标。

---

## 15. Optuna 与人工选参工作流

### 15.1 通用要求

- 使用持久化 SQLite study，例如：`sqlite:///artifacts/optuna/model_1a/study.db`。
- study 名固定，支持断点续跑。
- trial 训练种子默认 28，避免把随机种子作为搜索维度。
- 捕获 CUDA OOM：清理显存并将 trial 标记为失败，不中断整个 study。
- 每个 trial 保存参数、最佳 epoch、指标、运行时长和失败原因。
- 早停不是 pruning；早停 trial 正常参与排名。
- 不允许读取测试集计算 trial 选择指标。

### 15.2 展示与选择

- 终端打印完整表格，不只打印 top-k。
- 同时输出 `trials.csv` 和 `trials.parquet`。
- 人工选择后冻结参数文件；后续多种子训练只读取冻结文件。
- 若重新选择 trial，创建新的选择版本，禁止静默覆盖旧结果。

---

## 16. 模型保存与预测格式

## 16.1 checkpoint

每个神经网络 checkpoint 至少包含：

```python
{
  "model_name": str,
  "model_class": str,
  "state_dict": dict,
  "config": dict,
  "feature_names": list[str],
  "target_definition": dict,
  "scaler": dict,
  "seed": int,
  "best_epoch": int,
  "best_valid_metric": float,
  "variance_floor": float,
  "log_var_bounds": [float, float],
  "data_split": dict,
  "environment": dict,
  "git_commit": str | None,
}
```

## 16.2 预测文件

统一 Parquet schema：

```text
date
split
model_name
seed
mu
log_var
var
sigma
y_return_5d
realized_var_5d
y_log_var_5d
```

不适用字段填 `NaN`，不得变更列名。

---

## 17. 回测模块

## 17.1 输入

```python
run_backtest(
    model_or_ensemble,
    start_date,
    end_date,
    rebalance_every=5,
    position_cap=2.0,
    variance_floor=1e-8,
    transaction_cost_bps=0.0,
    slippage_bps=0.0,
)
```

## 17.2 信号与执行时点

为严格避免未来函数，默认流程：

1. 在交易日 `t` 结算后，使用截至 `t` 的特征生成 `mu_t`、`var_t`。
2. 计算目标仓位：

```text
position_t = clip(mu_t / max(var_t, variance_floor), -2, 2)
```

3. 该仓位从 `t+1` 开始生效，持有至下一调仓日前一日。
4. 每 5 个交易日重新计算一次，采用非重叠调仓序列。
5. 若某次预测无效，则该周期仓位设为 0，并记录原因。

## 17.3 收益计算

使用螺纹钢主力连续复权结算价：

```text
asset_log_return_d = log(P_d^adj / P_{d-1}^adj)
strategy_log_return_d = position_{d-1} * asset_log_return_d - costs_d
```

- 仓位使用前一日已确定值。
- 默认交易成本与滑点为 0，但接口和报告必须保留对应字段。
- 权益曲线：`equity = exp(cumulative_strategy_log_return)`。

## 17.4 绩效指标

### 年化收益率

按日权益曲线计算 CAGR：

```text
annualized_return = equity_end^(252 / n_trading_days) - 1
```

### 最大回撤

```text
drawdown_t = equity_t / running_max(equity_t) - 1
max_drawdown = min(drawdown_t)
```

报告时显示为负数或绝对值必须全项目一致；默认报告负数。

### 夏普比率

```text
sharpe = mean(daily_simple_or_log_return) / std(...) * sqrt(252)
```

默认使用日对数策略收益、无风险利率 0、`ddof=1`。

## 17.5 回测对象

测试集上比较：

1. `(0A, 0B)`：0A 提供 `mu`，0B 提供 `var`
2. `(1A, 1B)`：固定配置单种子模型 1A 与 1B
3. `1C`
4. `2A`
5. `2B`
6. `2E`

固定配置模型 1A、1B 默认使用 seed 28。若原始固定配置模型未保存，回测脚本必须提示先训练，不得用 1A1/1B1 静默替代。

## 17.6 回测输出

每个模型保存：

- 日度仓位
- 调仓日预测
- 日度标的收益、策略收益、成本
- 权益曲线与回撤曲线
- 年化收益率、最大回撤、夏普比率
- 预测方差触底比例
- 仓位触及上下限比例

汇总生成 `backtest_comparison.csv`，按模型名称展示，不默认按测试表现选择“最佳模型”。

---

## 18. 配置文件最低内容

### 18.1 `configs/data.yaml`

```yaml
start_date: "2018-05-01"
end_date: "2026-06-30"
train: ["2019-07-01", "2024-06-30"]
validation: ["2024-07-01", "2025-06-30"]
test: ["2025-07-01", "2026-06-30"]
calendar_product: "RB"
forward_fill_auxiliary: true
max_forward_fill_days: 5
raw_format: "parquet"
```

### 18.2 `configs/targets.yaml`

```yaml
return_horizon: 5
return_target: "forward_log_return"
variance_target: "sum_forward_squared_daily_log_returns"
variance_floor: 1.0e-8
log_var_min: -18.420680743952367
log_var_max: 0.0
```

### 18.3 `configs/backtest.yaml`

```yaml
rebalance_every: 5
position_cap: 2.0
execution_lag_days: 1
annualization_days: 252
risk_free_rate: 0.0
transaction_cost_bps: 0.0
slippage_bps: 0.0
```

---

## 19. 命令行接口

示例：

```bash
# 1. 下载与缓存数据
python scripts/01_download_data.py --config configs/data.yaml

# 2. 构建连续合约
python scripts/02_build_continuous.py --config configs/data.yaml

# 3. 构建因子、标签和数据切分
python scripts/03_build_dataset.py \
  --data-config configs/data.yaml \
  --feature-config configs/features.yaml \
  --target-config configs/targets.yaml

# 4. 训练线性基线
python scripts/04_train_version0.py --models 0A 0B

# 5. 训练固定配置 TCN
python scripts/05_train_fixed_tcn.py --model 1A --seed 28
python scripts/05_train_fixed_tcn.py --model 1B --seed 28
python scripts/05_train_fixed_tcn.py --model 2A --seed 28

# 6. Optuna
python scripts/06_optuna_search.py --model 1A --n-trials 30
python scripts/06_optuna_search.py --model 1B --n-trials 30
python scripts/06_optuna_search.py --model 2 --n-trials 50

# 7. 人工选择 trial
python scripts/07_select_trial.py --study model_1a
python scripts/07_select_trial.py --study model_1b
python scripts/07_select_trial.py --study model_2

# 8. 多种子训练
python scripts/08_train_multiseed.py --group 1A
python scripts/08_train_multiseed.py --group 1B
python scripts/08_train_multiseed.py --group 2

# 9. 构建 1C 与 2E
python scripts/09_build_ensembles.py --ensembles 1C 2E

# 10. 最终评价
python scripts/10_evaluate_models.py --all

# 11. 测试集回测
python scripts/11_run_backtest.py \
  --start-date 2025-07-01 \
  --end-date 2026-06-30 \
  --models 0AB 1AB 1C 2A 2B 2E
```

每个脚本必须支持：

```text
--config / 模型配置路径
--device auto|cuda|cpu
--seed
--run-name
--overwrite（默认 false）
--log-level
```

---

## 20. 日志、错误处理与资源控制

### 20.1 日志

- 控制台与文件双输出。
- 每个 run 使用唯一 `run_id`。
- 记录数据行数、缺失率、特征范围、标签范围、GPU 峰值显存、训练耗时和最佳 epoch。

### 20.2 错误处理

以下情况必须终止当前步骤：

- 结算价缺失或非正数
- 主力/远月合约顺序异常
- 月份差小于等于 0
- 复权因子非正或非有限
- scaler 在非训练数据上拟合
- 序列输入包含未来日期
- 预测方差为 NaN、Inf 或非正且无法通过配置下限修复

### 20.3 RTX 4060 资源约束

- 不启用超出需求的宽大模型。
- 默认 `num_workers` 取 0 或 2，避免 Windows 多进程问题。
- 可启用 AMP，但须通过配置控制；固定配置的基准结果应注明是否启用。
- trial 结束后执行 `del model`、`gc.collect()` 和 `torch.cuda.empty_cache()`。
- 禁止并行运行多个 GPU trial。

---

## 21. 测试要求

## 21.1 单元测试

至少覆盖：

1. 合约月份解析与跨年下一合约。
2. T 日成交量只影响 T+1 日主力。
3. 换月当日复权价连续性。
4. 不同品种交易日历只前向填充。
5. 所有因子公式和窗口边界。
6. 120 日利润调整不使用未来数据。
7. 五日标签对齐与尾部删除。
8. 验证/测试序列可以读取历史上下文但不能读取未来。
9. TCN 输入输出维度。
10. 两阶段切换后 `best_score` 和 patience 重置。
11. 1C 在方差水平平均。
12. 2E 的总方差公式。
13. 方差下限生效。
14. 回测仓位延迟一日生效。
15. 回测五日调仓不重叠且无未来函数。

## 21.2 集成测试

用小型合成数据完成：

- 数据对齐 → 连续合约 → 因子 → 标签 → 切分
- 单个 epoch 的 1A、1B、2A 训练
- 2A 两阶段训练切换
- 一个 2-trial Optuna smoke study
- 预测 → 集成 → 回测全链路

## 21.3 数据质量测试

生成报告：

- 日期是否严格递增且唯一
- 各字段缺失率
- 合约切换次数与日期
- 复权前后跳变分布
- 因子极值与非有限值
- 每个切分实际样本数
- 标签与输入最大日期关系

---

## 22. 验收标准

### 22.1 数据

- 能从 2018-05 起生成可审计的连续合约表。
- 主力换月规则通过合成数据单元测试。
- 复权因子始终为正且换月处连续性符合公式。
- 最终建模表包含需求列、全部因子和标签。

### 22.2 模型

- 0A、0B、1A、1B、2A 均可独立训练、保存和加载推理。
- 1A 与 1B 各完成 30 个有效/可审计 trial 记录。
- 版本 2 完成 50 个有效/可审计 trial 记录。
- 人工 trial 选择可复现并保存。
- 多种子模型与 1C、2E 集成可生成统一预测文件。

### 22.3 指标

- 所有指定模型输出需求规定的指标。
- 早停 trial 仍有完整训练/验证指标。
- 测试指标不进入 Optuna 或 trial 选择逻辑。
- MZ、RankICIR、Coverage 的定义在报告中明确。

### 22.4 回测

- 支持输入 `start_date`、`end_date`。
- 信号在 t 日生成、最早 t+1 生效。
- 仓位严格限制在 `[-2, 2]`。
- 对 `(0A,0B)`、`(1A,1B)`、`1C`、`2A`、`2B`、`2E` 输出年化收益率、最大回撤和夏普比率。
- 输出完整日度明细，可逐日复核。

### 22.5 可复现性

- 相同环境、配置和 seed 下，数据切分与模型结果可重复至合理数值容差。
- 每个 artifact 均能追溯到配置、代码版本、数据范围和 seed。

---

## 23. 推荐实施顺序

### Phase 1：工程骨架与配置

- 创建目录、配置加载、日志、随机种子和运行清单。
- 建立合成数据 fixtures。

### Phase 2：数据层

- AKShare 下载与缓存。
- 合约代码解析、交易日对齐、主力/远月递推与复权。
- 完成数据质量报告和核心单元测试。

### Phase 3：因子、标签与数据集

- 实现全部因子。
- 实现五日收益和实现方差代理。
- 实现切分、标准化、线性与序列 Dataset。

### Phase 4：版本 0 与固定 TCN

- 训练 0A、0B。
- 实现 TCN block、1A、1B、2A。
- 跑通 smoke test 和固定配置完整训练。

### Phase 5：Optuna 与多种子

- 依次完成 1A、1B、版本 2 的搜参与人工选择。
- 训练多种子模型。
- 构建 1C、2E。

### Phase 6：评价与回测

- 统一预测和指标报告。
- 实现无未来函数回测。
- 输出测试集模型对比报告。

---

## 24. 必须显式确认或保留配置的需求缺口

以下内容原始需求未完全定义，coding agent 不得隐式改变；本规范给出了默认值：

1. **未来五日方差标签**：默认用未来五个日收益平方和。
2. **RankICIR**：默认按自然月计算月度 RankIC 后取均值/标准差，不年化。
3. **1B Optuna objective**：默认最小化验证集对数方差 MSE。
4. **优化器**：默认 AdamW、`weight_decay=0`。
5. **MZ 回归口径**：默认实际方差对预测方差水平回归。
6. **回测执行时点**：默认 t 日结算后预测，t+1 生效。
7. **交易成本**：默认 0，但保留配置。
8. **波动率 `ddof`**：默认 1。
9. **对数方差上下界**：默认 `[log(1e-8), log(1.0)]`。
10. **辅助品种最长前向填充**：默认 5 个螺纹钢交易日。

所有默认值均须出现在配置、运行清单和最终报告中，便于后续修改。

---

## 25. Coding agent 完成定义

coding agent 只有在以下条件全部满足时，才能宣告项目完成：

- `pytest` 全部通过；
- `run_all_smoke.py` 在 CPU 和可用 CUDA 环境均可运行；
- 固定配置模型可完成训练与加载；
- Optuna 流程可断点续跑并人工选择 trial；
- 多种子与集成预测可复现；
- 回测不存在当日信号当日收益的时间穿越；
- 所有模型、预测、指标、回测结果和配置快照均保存到规定目录；
- README 包含环境安装、数据获取、完整执行顺序和常见错误处理；
- 最终报告明确列出所有工程默认定义，不将其描述为原始需求已明确规定。
