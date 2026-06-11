# Short-Window Adapted-FISHER

本文档描述 PHMFD 中的 `short_window_adapted_fisher`。它是针对 0.1 秒振动
窗口改造的 FISHER-style 对比基线，不是官方 FISHER 模型，也不加载官方权重。

## 1. 整体流程

当前默认实验由两个阶段组成：

```text
单通道无标签样本
-> STFT log-magnitude
-> 随机 mask spectrogram patches
-> Transformer 重建被 mask patch，使用 MSE
-> 保存 best_pretrain.pt
-> 冻结 encoder
-> 在目标数据集提取 backbone feature
-> 5-NN 分类
```

配置入口：

```bash
python main.py \
  --config configs/experiments/single_runs/fisher_default.yaml

python main.py \
  --sweep_config configs/experiments/sweeps/fisher_pretrain_finetune_sweep.yaml
```

Sweep 虽保留历史文件名 `fisher_pretrain_finetune_sweep.yaml`，当前实际执行的是
三个 seed（42、43、44）的 masked-MSE 预训练加 KNN 评估。

## 2. 输入和 STFT

模型输入是未重采样的原始振动信号：

```text
time_x: [B, C, L]
time_mask: [B, L]
raw_len: [B]
channel_count: [B]
```

采样率优先读取 batch 中的 `sampling_rate`；没有该字段时按固定物理窗口推断：

```text
sampling_rate = raw_len / window_seconds
```

默认 `window_seconds=0.1`。每个样本按自己的采样率计算 STFT 参数：

```text
win_length = int(0.025 * sampling_rate)
hop_length = int(0.005 * sampling_rate)
n_fft = win_length
center = False
```

STFT 后取 `log1p(abs(stft))` 并移除 DC bin。频率维保留前 600 个非 DC bin，
不足时右侧补零；时间维固定为 16 帧，过长时中心裁剪，过短时补零。最终输入
spectrogram 为：

```text
[B, C, 600, 16]
```

有效频率和时间位置会生成 mask，padding 不参与 pooling 或 MSE。

## 3. Spectrogram Tokenizer

默认 patch 和步长相同：

```text
patch_freq_size = 16
patch_time_size = 4
stride_freq = 16
stride_time = 4
```

600 不能被 16 整除，因此内部频率网格补到 608：

```text
frequency patches = 608 / 16 = 38
time patches = 16 / 4 = 4
token count = 38 * 4 = 152
```

每个 `[1, 16, 4]` patch 通过共享 `Conv2d` 投影到 128 维。模型使用独立的
learnable frequency/time 位置向量，相加得到简单二维位置编码。

Transformer 默认配置：

```text
embed_dim = 128
depth = 4
num_heads = 4
mlp_ratio = 4
dropout = 0.1
attention_dropout = 0.1
```

模型不使用 CLS token。有效 token 经过 masked mean pooling，得到
`[B, 128]` backbone feature。

## 4. 单通道 MSE 预训练

FISHER 预训练 collate 会把多通道输入展开为单通道样本：

```text
[B, C, L] -> [sum(C_i), 1, L]
```

因此每个物理通道独立参与预训练，不在预训练阶段做通道平均。默认随机 mask
50% 的有效 spectrogram patch：

```text
mae_mask_ratio = 0.5
```

被 mask token 由 learnable mask token 替换。Transformer 输出经过线性重建头，
预测每个原始 `[16, 4]` log-magnitude patch，即每个 token 对应 64 个目标值：

```text
prediction: [B, 152, 64]
target:     [B, 152, 64]
```

损失只在被 mask 且有效的 token 上计算：

```text
loss = MSE(prediction[masked_valid], target[masked_valid])
```

预训练 checkpoint 中模型位于 `encoder.*` 命名空间。下游加载时
`load_matching_weights()` 会去除该前缀并加载到普通 FISHER encoder。

## 5. 多通道下游特征

目标数据包含多个物理通道时，每个通道共享同一套 patch embedding 和
Transformer：

```text
[B, C, 600, 16]
-> [B*C, 152, 128]
-> per-channel masked mean
-> [B, C, 128]
-> valid-channel mean
-> [B, 128]
```

这种处理保持单通道预训练参数与多通道下游模型完全兼容。

## 6. KNN 评估

默认 `base_fisher.yaml` 使用：

```yaml
finetune_method: knn
knn_neighbors: 5
knn_feature_space: backbone
knn_reference_split: train
finetune_shot: 0
```

`finetune_shot: 0` 使用框架原有的 `train_1p` 优先查找逻辑。因此默认流程是：

```text
train_1p -> reference features
test     -> query features
cosine similarity -> 5-NN prediction
```

KNN 阶段构建 `num_classes=0` 的 FISHER，分类头不存在，`classify()` 直接返回
128 维 backbone feature。所有参数被冻结，不进行 optimizer step。

结果保存在每个目标数据集目录：

```text
finetune/<dataset>/final_result.txt
finetune/<dataset>/knn_predictions.csv
```

如需 10-shot KNN，只需覆盖：

```yaml
knn_reference_split: train
finetune_shot: 10
```

如需恢复神经网络监督微调，则覆盖：

```yaml
finetune_method: train
```

此时普通 FISHER 使用 `Linear(128, num_classes)` 分类头，并允许 backbone
按 `finetune_backbone_lr_scale` 参与训练。

## 7. 关键文件

```text
model/short_window_adapted_fisher.py
cli_args/fisher.py
model/factory.py
trainer/trainer.py
trainer/fine_tuning_trainer.py
configs/base_configs/base_fisher.yaml
configs/experiments/single_runs/fisher_default.yaml
configs/experiments/sweeps/fisher_pretrain_finetune_sweep.yaml
```
