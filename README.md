# PHMFD

训练入口只保留 [main.py](/data1/PHM-Vibench/PHMFD/main.py:1)。

当前仓库聚焦一个简洁的预训练 + 微调主干：

- 原生 PyTorch 训练循环
- FD 分类任务
- H5 / parquet 数据读取
- `contrastive` 和 `mae` 两种预训练方式
- 训练前打印模型参数规模
- 每个 epoch 的 train / val / test 进度条
- 每次实验保存 `args.yaml`

默认模型路径仍是原 UniFault 风格时域 Transformer。显式传
`--model_arch freq_moe` 时，会启用新增的 FFT 幅值谱频域 MoE：

- 输入先转为 `abs(rfft(x))`，不再重采样到固定 1024 点
- 不同采样率/窗口长度产生的不同频点数会在 batch 内 padding，并使用 `freq_mask`
- 专家按真实 Hz 线性等宽划分，支持 `--expert_overlap_ratio` 重叠
- 默认 expert 是轻量 `pool_mlp`：attention pooling + MLP，不是 Transformer
- 专家关系可选：`expert_attention`、`global_attention`、`graph_attention`、`none`
- 频率位置编码可选：`none`、`linear_sincos`、`log_sincos`

第一版 `freq_moe` 支持监督微调和 `contrastive` 预训练；`mae` 预训练仍只支持
默认 `unifault` 路径。

其中 H5 和 parquet 都是懒加载读取；parquet 会按 row group 缓存当前块，而不是在初始化时整文件进内存。

数据预处理约定：

- `--data_normalize none`：不做归一化
- `--data_normalize sample_zscore`：每个样本自身 z-score
- `--data_normalize sample_minmax`：每个样本自身 min-max
- `--data_normalize train_zscore`：使用训练集统计量做 z-score
- `--data_normalize train_minmax`：使用训练集统计量做 min-max
- `--augment_methods` 为空时不做数据增强；只有 `train` split 会应用增强

## 基本用法

预训练：

```bash
python main.py \
  --stage pretrain \
  --pretrain_data_dir data/Pretraining \
  --pretrain_data_ids PU XJTU
```

微调：

```bash
python main.py \
  --stage finetune \
  --finetune_data_dir data/Finetuning \
  --finetune_data_ids FEMTO
```

先预训练再微调：

```bash
python main.py \
  --stage all \
  --pretrain_data_dir data/Pretraining \
  --finetune_data_dir data/Finetuning \
  --pretrain_data_ids PU XJTU \
  --finetune_data_ids FEMTO
```

加载已有预训练权重做微调：

```bash
python main.py \
  --stage finetune \
  --finetune_data_dir data/Finetuning \
  --finetune_data_ids FEMTO \
  --pretrained_path log/<run>/pretrain/best_pretrain.pt
```

FFT 频域 MoE 微调：

```bash
python main.py \
  --stage finetune \
  --model_arch freq_moe \
  --finetune_data_dir data/Finetuning \
  --finetune_data_ids FEMTO \
  --window_seconds 0.1 \
  --num_experts 4 \
  --expert_encoder pool_mlp \
  --expert_relation expert_attention \
  --freq_pos_encoding log_sincos
```

## 数据约定

预训练默认读取：

```text
data/Pretraining/<dataset>/train.h5 or train.parquet
data/Pretraining/<dataset>/val.h5 or val.parquet
```

微调默认读取：

```text
data/Finetuning/<dataset>/train_1p.h5 or train_1p.parquet
data/Finetuning/<dataset>/train.h5 or train.parquet
data/Finetuning/<dataset>/val.h5 or val.parquet
data/Finetuning/<dataset>/test.h5 or test.parquet
```

其中微调训练集会优先使用 `train_1p.*`，如果不存在再回退到 `train.*`。

parquet 约定：

- `samples` 列必需
- `labels` 列在微调时必需，在预训练时可缺省
