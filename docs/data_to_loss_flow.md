# PHMFD Data-To-Loss Flow

本文档说明当前代码从数据读取、预处理、模型前向，到最终 loss 计算的完整流程。当前仓库同时保留两套路径：

- `--model_arch unifault`：默认路径，使用原 UniFault 风格的时域 Transformer。
- `--model_arch freq_moe`：新增路径，使用 FFT 幅值谱和频率 MoE。

默认不传 `--model_arch` 时，仍然运行 `unifault`，不会自动启用频域模型。

关于 `freq_moe` 中 MoE 的具体作用、频率建模方式和 harmonic relation 后续设计，见 `docs/frequency_moe_role.md`。

## 1. 入口与模型选择

训练入口是 `main.py`，核心参数包括：

```bash
--stage {pretrain,finetune,all}
--model_arch {unifault,freq_moe}
--pretrain_method {contrastive,mae}
--target_seq_len 1024
--patch_size 64
```

频域 MoE 相关参数：

```bash
--window_seconds 0.1
--num_experts 4
--expert_overlap_ratio 0.25
--expert_encoder {pool_mlp,transformer}
--expert_relation {expert_attention,global_attention,graph_attention,none}
--freq_pos_encoding {none,linear_sincos,log_sincos}
```

模型由 `model/factory.py` 创建：

- `model_arch == "unifault"`：创建 `Transformer_bkbone`。
- `model_arch == "freq_moe"`：创建 `FrequencyMoEBackbone`。
- `pretrain_method == "mae"` 且 `model_arch == "unifault"`：创建 `MaskedAutoencoderTimeSeries`。
- `pretrain_method == "mae"` 且 `model_arch == "freq_moe"`：当前第一版不支持，会直接报错。

## 2. 数据读取

数据读取逻辑在 `utils/data_loader.py`。

### H5

H5 文件约定：

```text
x: 样本数据，形状一般为 [N, L, C] 或 [N, C, L]
y: 标签，微调时必需
```

`H5Dataset.__getitem__()` 每次懒加载单个样本：

```text
x = h5["x"][index]
y = h5["y"][index] 或 0
```

然后转成 `torch.Tensor`，再进入 transform。

### Parquet

Parquet 文件约定：

```text
samples: 样本列
labels: 标签列，微调时必需
```

Parquet 按 row group 缓存读取，避免初始化时整文件进内存。

### 多文件数据集

当一个 split 来自多个数据文件时，`MultiFileDataset` 会把多个子数据集按长度拼接。`freq_moe` 允许不同文件样本长度不同，因为后面会用 padding + mask 处理。

## 3. Transform 流程

transform 由 `build_transform()` 构建。它先把样本统一成 channel-first，然后根据模型路径决定后续处理。

### 3.1 Channel First

`ToChannelFirst` 将单个样本统一成：

```text
[C, L]
```

规则：

- 如果输入是 `[L]`，变为 `[1, L]`。
- 如果输入是 `[L, C]`，转置为 `[C, L]`。
- 如果输入已经是 `[C, L]`，保持不变。

### 3.2 训练集在线时域增强

如果传了：

```bash
--augment_methods jitter scale shift
```

则只对 `train` split 生效，不会扩充样本数量，只是在 `__getitem__()` 时在线扰动当前样本。

当前增强包括：

- `jitter`：加高斯噪声。
- `scale`：每个通道乘随机幅值因子。
- `shift`：沿时间维循环平移。

对于 `freq_moe`，这一步发生在 FFT 之前。因此：

```text
raw time signal -> optional time-domain augment -> FFT
```

### 3.3 Unifault 时域路径

当 `model_arch == "unifault"` 时，`input_domain` 被设置为 `time`。

数据处理为：

```text
raw sample
-> ToChannelFirst
-> optional TimeSeriesAugment, train only
-> ResampleLength(target_seq_len)
-> normalization
```

输出给模型的 batch 形状：

```text
x: [B, C, L]
```

其中 `L` 默认是 `target_seq_len=1024`。

### 3.4 Freq MoE 频域路径

当 `model_arch == "freq_moe"` 时，`configure_model_arch()` 会强制：

```text
input_domain = fft_mag
```

数据处理为：

```text
raw sample
-> ToChannelFirst
-> optional TimeSeriesAugment, train only
-> FFTMagnitude
-> normalization
```

`FFTMagnitude` 使用：

```python
torch.fft.rfft(x.float(), dim=-1).abs()
```

即：

```text
[C, L] -> [C, F]
```

只保留 rFFT 后的幅值谱，不保留相位，不做 log 或 dB。

如果原始时间窗长度是 `0.1s`，频率 bin 的理论分辨率是：

```text
1 / 0.1 = 10 Hz
```

当前代码中真实频率由模型里的 `window_seconds` 推导。

## 4. Batch Collate 与 Mask

### 4.1 Unifault

`unifault` 使用 PyTorch 默认 collate，要求同一个 batch 内样本形状一致。因为已经被 resample 到固定长度，所以 batch 为：

```text
x: [B, C, L]
y: [B]
```

### 4.2 Freq MoE

不同采样率或不同原始长度会导致 rFFT 后频点数 `F` 不同。因此 `freq_moe` 使用 `pad_frequency_collate()`。

它会把 batch 内所有频谱 pad 到当前 batch 最大长度：

```text
x_i: [C, F_i]
max_F = max(F_i)
```

输出：

```text
{
  "x": [B, C, max_F],
  "y": [B],
  "freq_mask": [B, max_F]
}
```

`freq_mask` 中：

```text
True  = 真实频点
False = padding 频点
```

后续模型会使用 `freq_mask` 避免 padding 频点参与有效计算。

## 5. Unifault 模型路径

代码在 `model/model_unifault.py`。

### 5.1 PatchEmbed

输入：

```text
x: [B, C, L]
```

`PatchEmbed.patchify()` 沿时间维切 patch：

```text
[B, C, L]
-> unfold
-> [B, C, num_patches, patch_size]
-> [B*C, num_patches, patch_size]
```

然后线性投影：

```text
Linear(patch_size -> embed_dim)
```

得到：

```text
x_patch: [B*C, num_patches, embed_dim]
```

### 5.2 位置编码与 Transformer Encoder

加可学习位置编码：

```text
x_patch + pos_embed
```

然后进入 `Encoder`，内部由多层 `EncoderLayer` 组成。每层包括：

- multi-head self-attention。
- MLP/FFN。
- residual connection。
- LayerNorm。

输出 reshape 为：

```text
features: [B, C * num_patches, embed_dim]
```

### 5.3 分类 head

`predict()` 对 token 维做平均：

```text
features.mean(dim=1)
```

如果 `num_classes > 0`，再进入：

```text
Linear(embed_dim -> num_classes)
```

得到分类 logits：

```text
logits: [B, num_classes]
```

## 6. Freq MoE 模型路径

代码在 `model/frequency_moe.py`。

输入：

```text
x: [B, C, F]
freq_mask: [B, F]
```

### 6.1 频域 Patchify

`FrequencyMoEBackbone._patchify()` 会先确保频谱长度能被 `patch_size` 整除。如果不能整除，就在频率维右侧补 0，同时把对应 `freq_mask` 补为 `False`。

然后沿频率维切 patch：

```text
[B, C, F]
-> [B, C, num_patches, patch_size]
```

每个 patch 通过：

```text
Linear(patch_size -> embed_dim)
```

然后对通道维取平均：

```text
tokens: [B, num_patches, embed_dim]
```

`patch_mask` 由 `freq_mask` 聚合得到：

```text
patch_mask: [B, num_patches]
```

只要一个 patch 内存在真实频点，该 patch 就视为有效。

### 6.2 真实频率与位置编码

每个 patch 的中心频率由 `_patch_frequencies()` 计算：

```text
center_bin = patch_index * patch_size + (patch_size - 1) * 0.5
freq_hz = center_bin / window_seconds
```

位置编码由 `--freq_pos_encoding` 控制：

- `none`：不加频率位置编码。
- `linear_sincos`：对线性 Hz 归一化后做 sin/cos 编码。
- `log_sincos`：对 `log1p(freq_hz)` 归一化后做 sin/cos 编码。

默认是：

```bash
--freq_pos_encoding log_sincos
```

这是为了让模型更容易表达故障诊断中常见的倍频关系。

### 6.3 Expert 频带划分

频带划分由 `_expert_ranges()` 完成。

用户通过：

```bash
--num_experts 4
--expert_overlap_ratio 0.25
```

控制 expert 数量和重叠比例。

给定当前 batch 的最高 patch 频率 `max_freq`：

```text
base_width = max_freq / num_experts
overlap = base_width * expert_overlap_ratio
```

第 `i` 个 expert 的频带大致为：

```text
start = i * base_width - overlap
end   = (i + 1) * base_width + overlap
```

首尾会裁到合法范围。相邻 expert 因为 overlap 会共享一部分频率 patch。

### 6.4 Expert Encoder

expert encoder 由：

```bash
--expert_encoder {pool_mlp,transformer}
```

控制。默认是：

```bash
--expert_encoder pool_mlp
```

#### pool_mlp 默认轻量 expert

`LightweightFrequencyExpert` 不是 Transformer。它包含：

1. `Linear(embed_dim -> 1)`：给该 expert 频带内的每个 patch token 打分。
2. masked softmax：只在该样本有效 patch 上归一化。
3. attention pooling：把该频带 token 聚合成一个 expert token。
4. `LayerNorm + MLP`：对 expert token 做轻量非线性变换。

输出：

```text
expert_token_i: [B, embed_dim]
```

#### transformer 可选重版本

如果显式传：

```bash
--expert_encoder transformer
```

每个 expert 会使用一个 `TransformerEncoder` 编码自己的频带 token。这个版本参数和计算更重，主要适合做消融，不是默认设计。

### 6.5 Expert 关系建模

所有 expert 输出堆叠为：

```text
expert_tokens: [B, num_experts, embed_dim]
expert_valid:  [B, num_experts]
```

`--expert_relation` 控制不同频率 expert 之间如何建模。

#### none

不使用关系模块，直接对有效 expert token 做 masked mean：

```text
features = mean(valid expert_tokens)
```

#### expert_attention

把 `num_experts` 个 expert token 输入一层 `TransformerEncoder`：

```text
[B, num_experts, embed_dim]
-> expert-level Transformer
```

注意这里 Transformer 不是每个 expert 内部的大模型，而是在少量 expert token 之间建模频带关系。

#### graph_attention

同样使用 expert-level Transformer，但加 attention mask，只允许相邻 expert 互相 attention。

当前 mask 逻辑是：

```text
abs(expert_i - expert_j) > 1 的连接被屏蔽
```

#### global_attention

先对所有频率 patch token 做一层全局 Transformer，再送入各个 expert 聚合。这个模式会更重一些，因为它在 patch token 级别建模全局频率关系。

### 6.6 输出 feature 与 head

最终 expert tokens 被 masked mean 融合：

```text
features: [B, embed_dim]
```

为了兼容现有接口，`forward()` 返回：

```text
[B, 1, embed_dim]
```

`predict()` 再对 token 维求均值，并进入 head：

```text
Linear(embed_dim -> num_classes)
```

分类时输出：

```text
logits: [B, num_classes]
```

contrastive 预训练时，`num_classes` 会被临时设置为 `projection_dim`，所以输出是：

```text
z: [B, projection_dim]
```

## 7. Fine-Tuning Loss 流程

代码在 `trainer/fine_tuning_trainer.py`。

### 7.1 Batch 到设备

`_batch_to_xy()` 支持两种 batch：

Unifault 默认 batch：

```text
(x, y)
```

Freq MoE dict batch：

```text
{
  "x": x,
  "y": y,
  "freq_mask": freq_mask
}
```

然后：

```text
x -> float -> device
y -> long -> device
freq_mask -> device
```

如果 `y` 是 one-hot，会先 `argmax` 成类别 id。

### 7.2 Forward

Unifault：

```python
logits = model.classify(x)
```

Freq MoE：

```python
logits = model.classify(x, freq_mask=freq_mask)
```

### 7.3 Classification Loss

分类 loss 在 `utils/losses.py`：

```python
F.cross_entropy(logits, targets.long())
```

输入输出：

```text
logits:  [B, num_classes]
targets: [B]
loss: scalar
```

训练时执行：

```text
loss.backward()
optimizer.step()
scheduler.step(), 如果启用
```

验证和测试时只前向，不反向传播。

### 7.4 Metrics

每个 epoch 统计：

- mean loss
- accuracy
- macro F1

验证集 `macro_f1` 更高时保存 best checkpoint。

## 8. Contrastive Pretraining Loss 流程

代码在 `trainer/pretraining_trainer.py` 和 `utils/losses.py`。

### 8.1 Batch 到设备

`_batch_to_x()` 读取：

```text
x
freq_mask, 如果是 freq_moe
```

预训练不使用标签。若数据源没有标签，预训练 dataloader 会通过 `DummyTarget` 填一个 dummy y。

### 8.2 两个增强视图

#### Unifault contrastive

代码在 `Transformer_bkbone.cl_pretrain()`：

```text
x_aug1 = time_shift(x)
x_aug2 = scaling_with_jitter(x)
```

两路增强都是时域增强，然后分别过同一个模型：

```text
z1 = model(x_aug1)
z2 = model(x_aug2)
```

#### Freq MoE contrastive

进入 `FrequencyMoEBackbone.cl_pretrain()` 时，`x` 已经是频域幅值谱：

```text
x: [B, C, F]
```

当前不是“原始样本 + 一个增强样本”，而是同一个频谱生成两个增强视图：

```text
x_aug1 = _augment_spectrum(x)
x_aug2 = _augment_spectrum(x)
```

`_augment_spectrum()` 做频域增强：

- 每个样本/通道乘一个随机幅值 scale。
- 以 0.05 概率随机 drop 频点。
- 使用 `freq_mask` 保证 padding 频点仍为 0。

然后两路增强分别过同一个 `freq_moe`：

```text
z1 = predict(forward(x_aug1, freq_mask))
z2 = predict(forward(x_aug2, freq_mask))
```

输出会做 L2 normalize：

```text
z1: [B, projection_dim]
z2: [B, projection_dim]
```

### 8.3 NT-Xent Loss

contrastive loss 是 `NTXentLoss`。

先拼接：

```text
z = concat(z1, z2)  # [2B, projection_dim]
```

计算相似度矩阵：

```text
logits = z @ z.T / temperature
```

对角线是自己和自己，会被 mask 掉。

正样本定义：

```text
z1[i] 的正样本是 z2[i]
z2[i] 的正样本是 z1[i]
```

标签通过：

```python
labels = (arange(2B) + B) % (2B)
```

得到。

最终 loss：

```python
F.cross_entropy(logits, labels)
```

要求 batch size 至少为 2。

## 9. MAE Pretraining 边界

MAE 当前只支持 `unifault` 路径。

当：

```bash
--model_arch unifault --pretrain_method mae
```

会创建 `MaskedAutoencoderTimeSeries`。

大致流程：

```text
time-domain x
-> patchify
-> random masking
-> encoder 编码 visible patches
-> decoder 重建 masked patches
-> masked MSE loss
```

loss 使用：

```python
masked_mse_loss(pred, patches, mask)
```

当：

```bash
--model_arch freq_moe --pretrain_method mae
```

当前会直接报错：

```text
freq_moe does not support MAE pretraining in this first version
```

## 10. 总体流程图

### Unifault Fine-Tuning

```text
h5/parquet
-> Dataset.__getitem__
-> ToChannelFirst
-> optional train augment
-> ResampleLength(target_seq_len)
-> normalization
-> DataLoader default collate
-> x [B,C,L], y [B]
-> Transformer_bkbone
-> logits [B,num_classes]
-> cross_entropy(logits, y)
```

### Freq MoE Fine-Tuning

```text
h5/parquet
-> Dataset.__getitem__
-> ToChannelFirst
-> optional train time-domain augment
-> abs(rFFT)
-> normalization
-> pad_frequency_collate
-> x [B,C,Fmax], y [B], freq_mask [B,Fmax]
-> frequency patchify
-> frequency positional encoding
-> overlapping frequency-band experts
-> optional expert/global relation module
-> logits [B,num_classes]
-> cross_entropy(logits, y)
```

### Unifault Contrastive Pretraining

```text
time-domain x
-> time_shift(x), scaling_with_jitter(x)
-> same Transformer_bkbone
-> z1, z2
-> NT-Xent loss
```

### Freq MoE Contrastive Pretraining

```text
raw x
-> abs(rFFT)
-> frequency spectrum x
-> spectrum augment view 1
-> spectrum augment view 2
-> same FrequencyMoEBackbone
-> z1, z2
-> NT-Xent loss
```

## 11. 当前设计要点

- `freq_moe` 默认不会把每个 expert 做成 Transformer；默认 expert 是 `pool_mlp`。
- Transformer 主要用于 expert token 之间的关系建模，即低成本地建模不同频带关系。
- `freq_mask` 是频域变长 batch 的关键，padding 频点不会参与有效聚合。
- `--augment_methods` 不扩充数据集，只做在线增强；样本数量不变。
- `freq_moe` 的 contrastive augment 当前发生在频域幅值谱上。
- `unifault` 路径保持原时域处理和原模型结构。
