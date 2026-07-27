# PHMFD

PHMFD 是一个面向时序故障诊断的统一训练框架，覆盖预训练、监督微调、
K-shot 和 KNN 评估。项目同时提供时域、频域、时频双分支模型，以及多种
CNN、Transformer 和预训练模型基线。

核心能力：

- 使用同一个入口运行预训练、微调或完整流程；
- 原生读取 HDF5 和 Parquet 数据；
- 支持变长、不同采样率和多通道时序；
- 使用 YAML 继承、实验列表和矩阵展开管理实验；
- 支持单卡、单机多卡 DDP、FP32、FP16 和 BF16；
- 保存完整配置、checkpoint、训练曲线和最终指标，便于复现。

训练入口为 [`main.py`](main.py)，推荐优先使用 [`configs/`](configs/) 中的
YAML 配置。

## 目录

- [快速开始](#快速开始)
- [数据格式](#数据格式)
- [配置系统](#配置系统)
- [支持的模型](#支持的模型)
- [常用工作流](#常用工作流)
- [输入处理与多通道约定](#输入处理与多通道约定)
- [输出与复现](#输出与复现)
- [项目结构](#项目结构)
- [验证](#验证)
- [延伸文档](#延伸文档)

## 快速开始

### 1. 安装

需要 Python 3.9 或更高版本。建议使用独立虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDA 用户可先按本机驱动和 CUDA 版本安装对应的 PyTorch，再安装其余依赖。

如需运行 GPT4TS、MOMENT 或官方 FISHER，再安装可选依赖：

```bash
python -m pip install -r requirements-optional.txt
```

### 2. 准备数据

默认数据目录为：

```text
data/
├── Pretraining/
│   └── CWRU/
│       ├── train.h5
│       └── val.h5
└── Finetuning/
    └── PU/
        ├── train.h5
        ├── val.h5
        └── test.h5
```

数据集不随本仓库发布。也可以通过 `--pretrain_data_dir` 和
`--finetune_data_dir` 使用其他目录。

### 3. 运行一个实验

下面的命令使用默认 TimeFreq 配置，在 CWRU 上预训练并在 PU 上微调：

```bash
python main.py \
  --config configs/experiments/single_runs/timefreq_default.yaml \
  --pretrain_data_ids CWRU \
  --finetune_data_ids PU
```

命令行参数会覆盖 YAML 中的同名配置。首次使用建议先查看完整帮助：

```bash
python main.py --help
```

## 数据格式

### 目录与 split

预训练读取：

```text
<pretrain_data_dir>/<dataset>/train.h5       或 train.parquet
<pretrain_data_dir>/<dataset>/val.h5         或 val.parquet
```

预训练不要求标签，也不会读取 `test` split。

微调读取：

```text
<finetune_data_dir>/<dataset>/train_1p.h5    或 train_1p.parquet
<finetune_data_dir>/<dataset>/train.h5       或 train.parquet
<finetune_data_dir>/<dataset>/val.h5         或 val.parquet
<finetune_data_dir>/<dataset>/test.h5        或 test.parquet
```

`finetune_shot: 0` 时优先查找 `train_1p`，不存在时回退到 `train`。
`finetune_shot: K` 时只读取 `train_Kshot`，不会自动回退：

```bash
python main.py \
  --config configs/experiments/finetune/timefreq_5shot.yaml \
  --pretrained_path /path/to/best_pretrain.pt \
  --finetune_data_ids PU
```

数据根目录也可以直接存放这些 split 文件，不必额外创建数据集子目录。
具体查找与回退规则见
[`utils/data_loader.py`](utils/data_loader.py)。

### 文件内容

HDF5 文件使用根键：

```text
x    时序样本，常见形状为 [N, C, L]
y    类别标签；预训练数据可省略
```

Parquet 文件使用列：

```text
samples    每行一个时序样本
labels     类别标签；预训练数据可省略
```

标签可以是类别索引，也可以是 one-hot 向量。模型内部统一使用
`[batch, channel, length]`；变长样本会在 collate 阶段 padding 并生成 mask。

## 配置系统

配置目录按用途组织：

```text
configs/
├── base_configs/                 可复用的完整基础配置
└── experiments/
    ├── single_runs/              单次实验
    ├── finetune/                 微调配置
    ├── sweeps/                   多实验配置
    ├── ablations/                消融实验
    └── sensitivity/              敏感性实验
```

### 单次实验与继承

单次实验通常只覆盖基础配置中的少量字段：

```yaml
base_config: ../../base_configs/base_timefreq.yaml

run_name: timefreq_default
seed: 42
```

相对路径始终相对于当前 YAML 文件解析。配置优先级为：

```text
解析器默认值 < base_config < 当前配置/实验覆盖 < 命令行参数
```

### Sweep

使用 `--sweep_config` 顺序运行多个实验：

```bash
python main.py \
  --sweep_config configs/experiments/sweeps/timefreq_knn_1p.yaml
```

Sweep 支持手写实验和笛卡尔积矩阵：

```yaml
base_config: ../../base_configs/base_timefreq.yaml

base:
  stage: pretrain

experiments:
  - name: no_tail_stats
    overrides:
      freq_tail_stats: false

matrix:
  seed: [42, 43, 44]
  freq_position_encoding: [harmonic_pope, additive_log_sincos]
```

也可以一次执行多份 sweep：

```bash
./run_sweeps.sh path/to/first.yaml path/to/second.yaml
```

## 支持的模型

| `model_arch` | 训练方式 | 主要输入或用途 |
| --- | --- | --- |
| `unifault` | Contrastive / MAE / 微调 | UniFault 时域基线 |
| `time_only` | Contrastive / MAE / FFT 重建 / 微调 | 带 mask 的物理时间 patch |
| `freq_only` | Contrastive / MAE / 微调 | Global FFT、Patch FFT 或 FFT-Conv token |
| `timefreq` | 跨模态 Contrastive / 微调 | 时域与频域双分支，默认主模型 |
| `stft_vit` | Contrastive / MAE / 微调 | 固定物理时间 STFT 与频带 ViT |
| `TF-ProFM` | ContrastCluster / 微调 | 随机局部频域 patch Transformer |
| `short_window_adapted_fisher` | Masked MSE / KNN / 微调 | 面向短窗口的本地 adapted-FISHER |
| `HSE` | Contrastive / 微调 | 随机时间—通道 patch tokenizer |
| `WDCNN`, `QCNN`, `SimpleCNN` | 仅监督微调 | CNN 分类基线 |
| `SimpleTransformer` | 仅监督微调 | 输入处理消融基线 |
| `LSTM` | 仅监督微调 | 随机 patch LSTM 基线 |
| `C-Transformer` | 仅监督微调 | CNN tokenizer + Transformer |
| `MOMENT` | 仅监督微调 | Hugging Face MOMENT checkpoint |
| `GPT4TS` | 仅监督微调 | 预训练 GPT-2 层编码时序 patch |
| `FISHER` | KNN / 监督微调 | Hugging Face 官方 FISHER checkpoint |

`FISHER` 和 `short_window_adapted_fisher` 是两条不同路径：前者加载官方
checkpoint，后者是本仓库针对短窗口实现的 masked-MSE 模型。
`freq_only` 使用 `patch_fft` 时不支持 MAE；该组合应改用 Contrastive，或将
tokenizer 切换为 `global_fft`。

更完整的数据路由与模型实现说明见：

- [`docs/code_summary.md`](docs/code_summary.md)：项目结构和训练流程；
- [`docs/data_to_loss_flow.md`](docs/data_to_loss_flow.md)：从输入到 loss 的数据流；
- [`docs/time_frequency_branches.md`](docs/time_frequency_branches.md)：时域、频域和双分支实现；
- [`docs/short_window_adapted_fisher.md`](docs/short_window_adapted_fisher.md)：短窗口 adapted-FISHER。

## 常用工作流

### 只预训练或只微调

`stage` 支持 `pretrain`、`finetune` 和 `all`：

```bash
# 只预训练
python main.py \
  --config configs/experiments/single_runs/timefreq_default.yaml \
  --stage pretrain \
  --pretrain_data_ids CWRU

# 从已有 checkpoint 微调
python main.py \
  --config configs/experiments/single_runs/timefreq_default.yaml \
  --stage finetune \
  --pretrained_path log/timefreq/my_run/pretrain/best_pretrain.pt \
  --finetune_data_ids PU
```

使用 `stage: all` 且未指定外部 checkpoint 时，微调阶段会自动加载同一次
运行产生的 `best_pretrain.pt`。

### KNN 评估

KNN 不更新模型参数。默认使用验证集特征作为 reference set，并在测试集上
评估：

```bash
python main.py \
  --config configs/experiments/single_runs/timefreq_default.yaml \
  --stage finetune \
  --finetune_method knn \
  --knn_neighbors 5 \
  --knn_feature_space backbone \
  --pretrained_path /path/to/best_pretrain.pt \
  --finetune_data_ids PU
```

使用 K-shot 训练集作为 reference set：

```bash
python main.py \
  --config configs/experiments/single_runs/timefreq_default.yaml \
  --stage finetune \
  --finetune_method knn \
  --knn_reference_split train \
  --finetune_shot 10 \
  --pretrained_path /path/to/best_pretrain.pt \
  --finetune_data_ids PU
```

`knn_feature_space: projector` 可用于支持预训练 projector 的模型；默认
`backbone` 使用分类头之前的 backbone feature。

### TimeFreq 分支融合

监督微调支持两种融合方式：

```yaml
timefreq_fusion: concat       # 拼接两路 feature
timefreq_fusion: learned_gate # 样本级可学习加权
```

`learned_gate` 依赖目标标签训练，只适用于 `finetune_method: train`，不能用于
KNN。预训练始终使用时域和频域的跨模态对齐目标。

### 多卡与混合精度

`pretrain_batch_size` 和 `finetune_batch_size` 表示全局 batch size，多卡运行时
会自动分配到每个 rank：

```bash
python main.py \
  --config configs/experiments/single_runs/timefreq_default.yaml \
  --devices 0,1,2,3 \
  --precision bf16
```

单卡可使用 `--devices 1`，CPU 可使用 `--device cpu`。多卡 YAML 中的
`devices` 必须写成逗号分隔字符串，例如 `"0,1,2,3"`。

## 输入处理与多通道约定

`input_length_mode` 控制长度处理：

| 模式 | 行为 |
| --- | --- |
| `auto` | 由模型选择默认策略 |
| `preserve` | 保留原始长度 |
| `resample` | 重采样到 `input_target_len` |
| `truncate` | 截取前 `input_target_len` 点 |

显式截断改变物理时长时，应同步调整 `window_seconds`，否则采样率和
FFT/STFT 频率解释会不正确。

多通道处理遵循以下原则：

- 单通道预训练样本可直接进入 encoder；
- TimeFreq、单分支和 STFT-ViT 微调时逐通道共享 encoder，再对有效通道取均值；
- CNN、LSTM 和 C-Transformer 使用各自的通道融合策略；
- HSE 在 tokenizer 内联合采样时间和通道；
- padding 位置由 mask 排除，不参与有效 feature 聚合。

详细张量形状和 mask 传播见
[`docs/time_frequency_branches.md`](docs/time_frequency_branches.md)。

## 输出与复现

默认输出根目录是 `log`，并按模型架构和运行名称组织：

```text
log/timefreq/<run_name>/
├── args.yaml
├── run_info.txt
├── pretrain/
│   ├── best_pretrain.pt
│   ├── latest_pretrain.pt
│   ├── checkpoints/
│   ├── batch_loss.csv
│   ├── epoch_loss.csv
│   ├── pretrain_loss_curve.png
│   └── final_result.txt
└── finetune/
    └── <dataset>/
        ├── best_finetune.pt
        ├── final_result.txt
        └── knn_predictions.csv
```

部分文件只在相应训练方式下生成，例如 `knn_predictions.csv` 只属于 KNN。
设置 `--no_save_logs` 可关闭日志和 checkpoint 保存。

`fixed_run_name: true` 会直接使用 `run_name` 或 sweep experiment name；关闭时
目录名会追加配置 hash。`output_run_dir` 可显式指定完整输出目录，并覆盖自动
命名规则。

已有日志目录可以转换成新的微调 sweep：

```bash
python notebooks/generate_sweep_from_logs.py log/timefreq \
  --output /tmp/timefreq_existing.yaml \
  --model_arch timefreq \
  --finetune_data_ids NEW_DATASET

python main.py --sweep_config /tmp/timefreq_existing.yaml
```

此类配置包含本机 checkpoint 和日志路径，建议按需生成，不要作为通用配置提交。

## Parquet 性能

Parquet 随机读取主要受 DataLoader worker 和 row-group 缓存影响：

```bash
python main.py ... \
  --parquet_num_workers 2 \
  --parquet_cache_row_groups 2
```

内存紧张时将 `parquet_num_workers` 设为 `0`；读取成为瓶颈且内存充足时，可将
worker 和缓存逐步增加到 `2` 或 `4`。这些参数不会传给 HDF5 Dataset。

## 项目结构

```text
main.py                         CLI、配置解析和多卡启动
cli_args/                       按职责拆分的命令行参数
model/                          模型与 tokenizer
trainer/                        预训练、微调和运行编排
utils/                          数据、配置、checkpoint、分布式与日志工具
configs/                        单次实验、sweep、消融与敏感性配置
tests/                          单元测试和配置语义校验
docs/                           实现细节与实验设计文档
```

新增模型时需要同步更新 `main.py` 的 `model_arch`、`cli_args/`、
[`model/factory.py`](model/factory.py) 和 [`trainer/trainer.py`](trainer/trainer.py)。
开发约定见 [`AGENT.md`](AGENT.md)。

## 验证

安装开发依赖：

```bash
python -m pip install -r requirements-dev.txt
```

运行本地检查：

```bash
python -m py_compile main.py cli_args/*.py model/*.py trainer/*.py utils/*.py tests/*.py
python -m flake8 main.py cli_args model trainer utils tests --select=E9,F
bash -n run_sweeps.sh
python -m pytest -q
```

配置测试会遍历仓库中的 YAML，检查继承路径、参数名称和模型语义组合。
真实训练 smoke test 需要用户自行准备数据集。

## 延伸文档

- [`docs/code_summary.md`](docs/code_summary.md)：完整代码结构；
- [`docs/data_to_loss_flow.md`](docs/data_to_loss_flow.md)：各架构输入到 loss 的流程；
- [`docs/time_frequency_branches.md`](docs/time_frequency_branches.md)：TimeFreq 张量、mask 和目标；
- [`docs/frequency_harmonic_pope.md`](docs/frequency_harmonic_pope.md)：频率 Harmonic PoPE；
- [`docs/short_window_adapted_fisher.md`](docs/short_window_adapted_fisher.md)：短窗口 adapted-FISHER；
- [`docs/timefreq_ablation_summary.md`](docs/timefreq_ablation_summary.md)：消融实验汇总；
- [`docs/timefreq_strategy_notes.md`](docs/timefreq_strategy_notes.md)：策略演进与实验设计。
