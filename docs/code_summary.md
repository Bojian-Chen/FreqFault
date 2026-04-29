# PHMFD 代码结构总结

本文档总结当前仓库的主要代码结构、数据流、模型路径和训练逻辑，方便后续继续维护 `freq_moe` 与 `timefreq_moe`。

## 1. 总体入口

训练入口是 `main.py`。核心流程是：

```text
parse_args()
-> trainer.trainer.run(args)
-> apply_model_config(args)
-> configure_model_arch(args)
-> build_dataloaders(...)
-> build_model(...)
-> train_pretraining(...) / train_finetuning(...)
```

当前支持三种模型路径：

```text
unifault      原 UniFault 风格时域 Transformer
freq_moe     FFT 幅值谱 + 频域 MoE
timefreq_moe 时域 tokenizer + freq_moe tokens + 共享 Transformer
```

`configure_model_arch()` 会根据 `model_arch` 自动设置输入域：

```text
unifault      -> input_domain = time
freq_moe     -> input_domain = fft_mag
timefreq_moe -> input_domain = timefreq
```

## 2. 数据读取与 Transform

数据读取集中在 `utils/data_loader.py`。

支持两类数据文件：

```text
H5:
  x: [N, L, C] 或 [N, C, L]
  y: [N]，微调必需

Parquet:
  samples: 样本列
  labels: 标签列，微调必需
```

每个样本先经过 `ToChannelFirst`，统一成：

```text
[C, L]
```

不同输入域的 transform：

```text
time:
  ToChannelFirst
  -> optional TimeSeriesAugment
  -> ResampleLength(target_seq_len)
  -> normalization

fft_mag:
  ToChannelFirst
  -> optional TimeSeriesAugment
  -> FFTMagnitude
  -> normalization

timefreq:
  ToChannelFirst
  -> optional TimeSeriesAugment
  -> TimeFrequencyPair
```

`TimeFrequencyPair` 会同时保留时域和频域：

```text
{
  "time_x": [C, L],
  "freq_x": [C, F]
}
```

## 3. Batch Collate

`unifault` 使用 PyTorch 默认 collate，要求 batch 内形状一致。

`freq_moe` 使用 `pad_frequency_collate()`：

```text
{
  "x": [B, C, max_F],
  "y": [B],
  "freq_mask": [B, max_F]
}
```

`timefreq_moe` 使用 `pad_timefreq_collate()`：

```text
{
  "time_x": [B, C, max_L],
  "time_mask": [B, max_L],
  "freq_x": [B, C, max_F],
  "freq_mask": [B, max_F],
  "y": [B]
}
```

mask 中：

```text
True  = 真实数据
False = padding
```

## 4. 模型工厂

模型由 `model/factory.py` 创建：

```text
model_arch == unifault:
  Transformer_bkbone

model_arch == freq_moe:
  FrequencyMoEBackbone

model_arch == timefreq_moe:
  TimeFrequencyBackbone

pretrain_method == mae 且 model_arch == unifault:
  MaskedAutoencoderTimeSeries
```

`freq_moe` 和 `timefreq_moe` 当前只支持 `contrastive` 预训练，不支持 MAE。

## 5. freq_moe 结构

代码在 `model/frequency_moe.py`。

输入是 FFT 幅值谱： 

```text
x: [B, C, F]
freq_mask: [B, F]
```

核心步骤：

```text
1. _patchify()
   频率维按 patch_size 切 patch
   [B, C, F] -> [B, num_freq_patches, embed_dim]

2. _patch_frequencies()
   根据 window_seconds 把 patch center bin 转成真实 Hz

3. _pos_embed()
   给频率 patch token 加频率位置编码

4. global_attention 可选
   在所有频率 patch token 上做一层全局 Transformer

5. frequency-band experts
   按真实 Hz 划分频带，每个 expert 聚合一个频带内的 patch tokens

6. expert_relation 可选
   expert_attention / graph_attention 建模 expert token 之间的关系

7. masked mean pooling
   得到最终样本 feature
```

新增的 `encode_tokens()` 会暴露 expert-level frequency tokens：

```text
freq_tokens: [B, num_experts, embed_dim]
freq_token_mask: [B, num_experts]
```

原有 `forward()`、`classify()`、`cl_pretrain()` 保持兼容，仍然输出 pooled feature 或 logits。

## 6. timefreq_moe 结构

代码在 `model/time_frequency_moe.py`。

它由三部分组成：

```text
PhysicalTimeTokenizer
FrequencyMoEBackbone
shared TransformerEncoder
```

### 6.1 PhysicalTimeTokenizer

输入：

```text
time_x: [B, C, L]
time_mask: [B, L]
```

核心逻辑：

```text
1. 用 valid_len / window_seconds 推断 fs_i
2. 用 time_patch_seconds 定义固定物理时间窗
3. 每个样本按物理时间窗切分
4. 每个窗口内部用 Conv1d + masked pooling 编码
5. 输出 time tokens
```

输出：

```text
time_tokens: [B, num_time_tokens, embed_dim]
time_token_mask: [B, num_time_tokens]
```

例如：

```text
window_seconds = 0.1
time_patch_seconds = 0.005
```

则每个 0.1s 样本大约产生 20 个 time tokens。不同采样率下，每个 token 覆盖的采样点数不同，但物理时间长度一致。

### 6.2 Frequency Tokens

`timefreq_moe` 内部复用 `FrequencyMoEBackbone.encode_tokens()`：

```text
freq_x: [B, C, F]
-> freq_tokens: [B, num_experts, embed_dim]
```

这部分保留了 `freq_moe` 的频带 MoE 归纳偏置。

### 6.3 共享 Transformer

时域 token 和频域 token 分别加 modality embedding：

```text
time token + time modality embedding
freq token + freq modality embedding
```

分类时拼接后输入共享 Transformer：

```text
[time_tokens, freq_tokens]
-> shared TransformerEncoder
-> masked mean pooling
-> classification head
```

对比学习时分别编码 time-only 和 freq-only：

```text
z_time = encode(time_x)
z_freq = encode(freq_x)
```

同一样本的 `z_time[i]` 和 `z_freq[i]` 是正样本，其他样本是负样本。

### 6.4 双分支模型中的数据操作细节

`timefreq_moe` 的核心不是简单把原始信号复制两份，而是在数据 transform 阶段就构造一个双视图样本：

```text
原始样本 x
-> time_x: 保留时域波形
-> freq_x: 对同一条波形做 rFFT 幅值谱
```

对应代码在 `utils/data_loader.py`：

```python
class TimeFrequencyPair:
    def __call__(self, x):
        time_x = x
        if self.time_normalize is not None:
            time_x = self.time_normalize(time_x)

        freq_x = self.fft(x)
        if self.freq_normalize is not None:
            freq_x = self.freq_normalize(freq_x)

        return {
            "time_x": time_x.contiguous(),
            "freq_x": freq_x.contiguous(),
        }
```

假设单个样本进入 transform 前是：

```text
x_raw: [L, C] 或 [C, L]
```

先由 `ToChannelFirst` 统一成：

```text
x: [C, L]
```

然后 `TimeFrequencyPair` 输出：

```text
time_x: [C, L]
freq_x: [C, F]
F = floor(L / 2) + 1
```

这里 `freq_x` 是 `torch.fft.rfft(x, dim=-1).abs()`，只保留幅值谱，不保留相位。

#### 6.4.1 batch 内 padding 与 mask

不同数据集、不同文件的样本长度可能不同，所以双分支不能直接使用默认 collate。`pad_timefreq_collate()` 会分别对时域长度和频域长度 padding，并生成两个 mask：

```python
def pad_timefreq_collate(batch):
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]

    max_time_len = max(int(x["time_x"].shape[-1]) for x in xs)
    max_freq_len = max(int(x["freq_x"].shape[-1]) for x in xs)
    ...
    return {
        "time_x": torch.stack(padded_time_xs, dim=0),
        "time_mask": torch.stack(time_masks, dim=0),
        "freq_x": torch.stack(padded_freq_xs, dim=0),
        "freq_mask": torch.stack(freq_masks, dim=0),
        "y": y,
    }
```

batch 进入模型时的结构是：

```text
batch = {
  "time_x":    [B, C, max_L],
  "time_mask": [B, max_L],
  "freq_x":    [B, C, max_F],
  "freq_mask": [B, max_F],
  "y":         [B]
}
```

mask 语义统一为：

```text
True  = 原始有效数据
False = padding 补出来的数据
```

这两个 mask 会一路传进模型，避免 padding 参与 token pooling、attention pooling 和最终 mean pooling。

#### 6.4.2 时域分支：按物理时间窗切 token

时域分支由 `PhysicalTimeTokenizer` 实现，输入是：

```text
time_x:    [B, C, L]
time_mask: [B, L]
```

它先根据每个样本真实长度 `valid_len = time_mask.sum()`，按固定物理时间比例估计每个 time token 覆盖多少采样点：

```python
def _window_plan(self, valid_lengths):
    ratio = self.time_patch_seconds / self.window_seconds
    plans = []
    max_windows = 0
    for valid_len in valid_lengths:
        valid_len = max(1, int(valid_len))
        window_len = max(1, int(round(valid_len * ratio)))
        num_windows = max(1, int(math.ceil(float(valid_len) / float(window_len))))
        plans.append((valid_len, window_len, num_windows))
        max_windows = max(max_windows, num_windows)
    return plans, max_windows
```

关键含义：

```text
window_seconds      = 原始样本对应的物理时间长度
time_patch_seconds  = 一个时域 token 覆盖的物理时间长度
ratio               = time_patch_seconds / window_seconds
window_len          = valid_len * ratio
num_windows         ~= window_seconds / time_patch_seconds
```

例如：

```text
window_seconds = 0.1
time_patch_seconds = 0.005
num_windows ~= 20
```

如果两个样本采样率不同，它们的 `valid_len` 可能不同，但每个 token 对应的物理时长仍然接近 `0.005s`。也就是说，时域分支对齐的是物理时间，而不是固定采样点数。

随后 tokenizer 对每个样本逐窗切片：

```python
for batch_id, (valid_len, window_len, num_windows) in enumerate(plans):
    for window_id in range(num_windows):
        start = window_id * window_len
        end = min(start + window_len, valid_len)
        segment = x[batch_id, :, start:end]
        segment_mask = time_mask[batch_id, start:end]
        segments.append(segment)
        segment_masks.append(segment_mask)
        batch_ids.append(batch_id)
        window_ids.append(window_id)
```

切出来的窗口长度可能不同，所以又在 tokenizer 内部 padding 到 `max_segment_len`：

```python
segment_tensor = x.new_zeros(len(segments), self.num_channels, max_segment_len)
segment_valid = torch.zeros(len(segments), max_segment_len, device=x.device, dtype=torch.bool)
for index, (segment, segment_mask) in enumerate(zip(segments, segment_masks)):
    length = int(segment.shape[-1])
    segment_tensor[index, :, :length] = segment
    segment_valid[index, :length] = segment_mask
```

每个时间窗经过一个轻量 Conv1d 编码器：

```python
self.encoder = nn.Sequential(
    nn.Conv1d(self.num_channels, conv_dim, kernel_size=5, padding=2),
    nn.GELU(),
    nn.Dropout(p=float(args.dropout)),
    nn.Conv1d(conv_dim, conv_dim, kernel_size=3, padding=1),
    nn.GELU(),
)
self.proj = nn.Linear(conv_dim, self.embed_dim)
```

然后使用 `segment_valid` 做 masked pooling，只聚合真实采样点：

```python
encoded = self.encoder(segment_tensor)
weights = segment_valid.to(dtype=encoded.dtype).unsqueeze(1)
pooled = (encoded * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1.0)
token_values = self.proj(pooled)
```

最后把窗口 token 放回对应 batch 和 window 位置，并加时间位置编码：

```python
tokens[batch_ids, window_ids] = token_values
token_mask[batch_ids, window_ids] = True

positions = torch.arange(max_windows, device=x.device, dtype=tokens.dtype)
tokens = tokens + _sincos_from_values(positions, self.embed_dim).unsqueeze(0)
tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
```

时域分支输出：

```text
time_tokens:     [B, T, D]
time_token_mask: [B, T]

T = batch 内最大 time token 数
D = embed_dim
```

#### 6.4.3 频域分支：频谱 patch 到 expert token

频域分支复用 `FrequencyMoEBackbone.encode_tokens()`，输入是：

```text
freq_x:    [B, C, F]
freq_mask: [B, F]
```

第一步是按频率维切 patch。`patch_size` 表示每个频谱 patch 覆盖多少个 FFT bin：

```python
patches = x.unfold(dimension=-1, size=self.patch_size, step=self.patch_size)
patch_mask = freq_mask.unfold(
    dimension=-1,
    size=self.patch_size,
    step=self.patch_size,
).any(dim=-1)
tokens = self.input_layer(patches).mean(dim=1)
```

形状变化是：

```text
freq_x:  [B, C, F]
patches: [B, C, P, patch_size]
tokens:  [B, P, D]
```

其中：

```text
P = ceil(F / patch_size)
```

如果 `F` 不能被 `patch_size` 整除，`_patchify()` 会在频率维右侧补零，同时把补出来的位置标记为 `False`：

```python
pad_len = (-freq_len) % self.patch_size
if pad_len:
    x = F.pad(x, (0, pad_len))
    freq_mask = F.pad(freq_mask, (0, pad_len), value=False)
```

第二步是给每个 patch 计算物理频率中心。这里用 `window_seconds` 把 FFT bin 转成 Hz：

```python
def _patch_frequencies(self, num_patches, device, dtype):
    centers = (
        torch.arange(num_patches, device=device, dtype=dtype) * self.patch_size
        + (self.patch_size - 1) * 0.5
    )
    return centers / self.window_seconds
```

含义是：

```text
FFT bin 频率间隔约为 1 / window_seconds
patch center bin = patch_id * patch_size + (patch_size - 1) / 2
patch center Hz  = patch center bin / window_seconds
```

第三步是加入频率位置编码：

```python
tokens = tokens + self._pos_embed(freqs, tokens.dtype).unsqueeze(0)
tokens = self.pos_drop(tokens)
tokens = tokens.masked_fill(~patch_mask.unsqueeze(-1), 0.0)
```

`freq_pos_encoding=log_sincos` 时会先对 Hz 做 `log1p` 压缩，再生成 sin/cos 编码；这对机械信号中低频密集、高频跨度大的情况更稳。

第四步是按频带划分 expert。每个 expert 负责一个频率范围，`expert_overlap_ratio` 控制相邻频带重叠：

```python
def _expert_ranges(self, freqs):
    max_freq = freqs.max().item()
    base_width = max_freq / float(self.num_experts)
    overlap = base_width * self.expert_overlap_ratio
    ranges = []
    for expert_id in range(self.num_experts):
        start = max(0.0, expert_id * base_width - overlap)
        end = max_freq if expert_id == self.num_experts - 1 else (
            (expert_id + 1) * base_width + overlap
        )
        ranges.append((start, end))
    return ranges
```

每个 expert 只选择落在自己频带内的 patch token：

```python
for expert, (start, end) in zip(self.experts, self._expert_ranges(freqs)):
    expert_patch_mask = (freqs >= start) & (freqs <= end)
    pooled, valid = self._encode_expert(
        expert,
        tokens,
        patch_mask,
        expert_patch_mask,
    )
    expert_tokens.append(pooled)
    expert_valids.append(valid)
```

默认的 `pool_mlp` expert 使用可学习 attention score 聚合频带内 patch：

```python
scores = self.score(tokens).squeeze(-1)
scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
weights = torch.softmax(scores, dim=1)
weights = weights * valid.to(dtype=weights.dtype)
weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)

pooled = torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)
return pooled + self.mlp(self.norm(pooled))
```

得到的频域 token 是 expert 级别，而不是原始 patch 级别：

```text
freq_tokens:     [B, E, D]
freq_token_mask: [B, E]

E = num_experts
```

如果 `expert_relation` 是 `expert_attention` 或 `graph_attention`，还会在 expert token 之间做一层关系建模：

```python
expert_tokens = self.relation_encoder(
    expert_tokens,
    mask=self._relation_mask(expert_tokens.device),
    src_key_padding_mask=key_padding_mask,
)
expert_tokens = expert_tokens.masked_fill(~expert_valid.unsqueeze(-1), 0.0)
```

`graph_attention` 会限制每个 expert 只和相邻频带交互：

```python
ids = torch.arange(self.num_experts, device=device)
return (ids.unsqueeze(0) - ids.unsqueeze(1)).abs() > 1
```

#### 6.4.4 双分支融合：拼接 token 后共享编码

`TimeFrequencyBackbone.encode_tokens()` 是双分支融合的核心函数：

```python
def encode_tokens(self, batch):
    time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
    time_tokens, time_token_mask = self.time_tokenizer(time_x, time_mask=time_mask)
    freq_tokens, freq_token_mask = self.freq_moe.encode_tokens(
        freq_x,
        freq_mask=freq_mask,
    )
    time_tokens = time_tokens + self.modality_embed[0].view(1, 1, -1)
    freq_tokens = freq_tokens + self.modality_embed[1].view(1, 1, -1)
    tokens = torch.cat([time_tokens, freq_tokens], dim=1)
    token_mask = torch.cat([time_token_mask, freq_token_mask], dim=1)
    tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
    return self._encode_shared(tokens, token_mask), token_mask
```

融合前：

```text
time_tokens: [B, T, D]
freq_tokens: [B, E, D]
```

融合后：

```text
tokens:     [B, T + E, D]
token_mask: [B, T + E]
```

`modality_embed` 的作用是告诉共享 Transformer 当前 token 来自哪个模态：

```text
time token + modality_embed[0]
freq token + modality_embed[1]
```

共享 Transformer 用 `src_key_padding_mask` 屏蔽 padding token：

```python
def _encode_shared(self, tokens, token_mask):
    key_padding_mask = ~token_mask
    empty_rows = token_mask.sum(dim=1) == 0
    if empty_rows.any():
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[empty_rows, 0] = False

    encoded = self.shared_encoder(tokens, src_key_padding_mask=key_padding_mask)
    encoded = encoded.masked_fill(~token_mask.unsqueeze(-1), 0.0)
    return encoded
```

输出仍然是 token 序列：

```text
encoded_tokens: [B, T + E, D]
token_mask:     [B, T + E]
```

#### 6.4.5 分类路径：双分支 token 到 logits

分类时，`classify()` 调用路径是：

```text
model.classify(batch)
-> forward(batch)
-> encode_tokens(batch)
-> _pool(encoded_tokens, token_mask)
-> predict(features)
```

关键代码：

```python
def _pool(self, tokens, token_mask):
    weights = token_mask.to(dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

def forward(self, batch):
    tokens, token_mask = self.encode_tokens(batch)
    return self._pool(tokens, token_mask).unsqueeze(1)

def predict(self, features):
    features_flat = features.mean(dim=1)
    if self.head is None:
        return features_flat
    return self.head(features_flat)

def classify(self, batch):
    return self.predict(self.forward(batch))
```

形状变化：

```text
encoded_tokens: [B, T + E, D]
pooled feature: [B, D]
forward output: [B, 1, D]
logits:         [B, num_classes]
```

训练器中的调用位置在 `trainer/fine_tuning_trainer.py`：

```python
if getattr(args, "model_arch", "unifault") == "timefreq_moe":
    logits = model.classify(x)
```

这里的 `x` 实际上是已经移动到 device 上的 batch dict。

#### 6.4.6 对比预训练路径：时域与频域互为正样本

`timefreq_moe` 的对比学习不是对同一模态做两次增强，而是把同一样本的时域表示和频域表示作为正样本对：

```python
def cl_pretrain(self, batch):
    time_x, time_mask, freq_x, freq_mask = self._unpack(batch)
    time_tokens, time_token_mask = self.encode_time_tokens(
        time_x,
        time_mask=time_mask,
    )
    freq_tokens, freq_token_mask = self.encode_frequency_tokens(
        freq_x,
        freq_mask=freq_mask,
    )
    z_time = self.predict(self._pool(time_tokens, time_token_mask).unsqueeze(1))
    z_freq = self.predict(self._pool(freq_tokens, freq_token_mask).unsqueeze(1))
    return F.normalize(z_time, dim=1), F.normalize(z_freq, dim=1)
```

`encode_time_tokens()` 只走时域 tokenizer 和共享 Transformer：

```text
time_x -> time_tokens -> modality_embed[0] -> shared_encoder -> z_time
```

`encode_frequency_tokens()` 只走频域 MoE 和共享 Transformer：

```text
freq_x -> freq_moe.encode_tokens -> modality_embed[1] -> shared_encoder -> z_freq
```

训练器中的损失计算：

```python
if getattr(args, "model_arch", "unifault") == "timefreq_moe":
    z1, z2 = model.cl_pretrain(x)
...
return criterion(z1, z2)
```

因此一个 batch 内的对比关系是：

```text
正样本:
  z_time[i] <-> z_freq[i]

负样本:
  z_time[i] <-> z_freq[j], i != j
```

最后进入 `NTXentLoss` 计算跨模态对比损失。

#### 6.4.7 一条样本的完整形状流

以 `model_arch=timefreq_moe`、`patch_size=64`、`num_experts=4`、`embed_dim=128` 为例：

```text
单样本:
  raw x
  -> ToChannelFirst
  -> time_x [C, L]
  -> freq_x [C, floor(L/2)+1]

batch:
  time_x    [B, C, max_L]
  time_mask [B, max_L]
  freq_x    [B, C, max_F]
  freq_mask [B, max_F]

时域分支:
  time_x
  -> 按 time_patch_seconds 切成 T 个物理时间窗
  -> Conv1d + masked pooling
  -> time_tokens [B, T, 128]

频域分支:
  freq_x
  -> 每 64 个 FFT bin 切一个 patch，得到 P 个 patch
  -> Linear(patch_size -> 128) + channel mean
  -> 按 Hz 划分到 4 个 expert
  -> expert pooling / expert relation
  -> freq_tokens [B, 4, 128]

融合:
  [time_tokens, freq_tokens]
  -> tokens [B, T + 4, 128]
  -> shared Transformer
  -> masked mean pooling
  -> feature [B, 128]
  -> classification head
  -> logits [B, num_classes]
```

这条路径里的两个关键设计点是：

```text
1. 时域分支按物理时间切窗，保留冲击、周期、瞬态等时间结构。
2. 频域分支按真实 Hz 分频带，用 expert token 表达不同频段的故障信息。
```

共享 Transformer 看到的是统一维度的 token 序列，因此它可以学习：

```text
时间局部模式 <-> 频带能量模式
```

也就是双分支模型真正的时频交互位置。

## 7. 训练逻辑

预训练代码在 `trainer/pretraining_trainer.py`。

`contrastive` 路径：

```text
unifault:
  两个时域增强视图 -> NTXentLoss

freq_moe:
  两个频谱增强视图 -> NTXentLoss

timefreq_moe:
  时域表征 z_time 与频域表征 z_freq -> NTXentLoss
```

微调代码在 `trainer/fine_tuning_trainer.py`。

分类路径：

```text
unifault:
  model.classify(x)

freq_moe:
  model.classify(x, freq_mask=freq_mask)

timefreq_moe:
  model.classify(batch)
```

损失函数：

```text
classification: cross entropy
contrastive: NT-Xent
mae: masked MSE
```

## 8. 重要参数

通用参数：

```bash
--stage {pretrain,finetune,all}
--model_arch {unifault,freq_moe,timefreq_moe}
--model_size {tiny,small,base}
--pretrain_method {contrastive,mae}
--patch_size 64
```

频域 MoE 参数：

```bash
--window_seconds 0.1
--num_experts 4
--expert_overlap_ratio 0.25
--expert_encoder {pool_mlp,transformer}
--expert_relation {expert_attention,global_attention,graph_attention,none}
--freq_pos_encoding {none,linear_sincos,log_sincos}
```

时频模型参数：

```bash
--time_patch_seconds 0.005
--time_token_conv_dim 0
--timefreq_transformer_layers 1
```

`time_token_conv_dim=0` 表示使用 `embed_dim` 作为时域 Conv hidden width。

## 9. 显存注意点

`timefreq_moe` 比 `freq_moe` 更吃显存，主要原因是 `PhysicalTimeTokenizer` 会把每个样本切成多个时间窗，再对窗口内部做 Conv1d。

大致中间激活规模是：

```text
B * num_time_tokens * time_token_conv_dim * window_points
```

其中：

```text
num_time_tokens ~= window_seconds / time_patch_seconds
window_points ~= fs_i * time_patch_seconds
```

如果出现 OOM，优先调整：

```bash
--pretrain_batch_size 16 或 32
--finetune_batch_size 8 或 16
--time_token_conv_dim 32 或 64
--time_patch_seconds 0.01
--model_size tiny
--precision bf16 或 fp16
```

## 10. 常用命令

频域 MoE 微调：

```bash
python main.py \
  --stage finetune \
  --model_arch freq_moe \
  --finetune_data_dir data/Finetuning \
  --finetune_data_ids PU \
  --window_seconds 0.1
```

时频模型预训练：

```bash
python main.py \
  --stage pretrain \
  --model_arch timefreq_moe \
  --pretrain_data_dir data/Pretraining \
  --pretrain_data_ids PU \
  --window_seconds 0.1 \
  --time_patch_seconds 0.005
```

时频模型微调：

```bash
python main.py \
  --stage finetune \
  --model_arch timefreq_moe \
  --finetune_data_dir data/Finetuning \
  --finetune_data_ids PU \
  --window_seconds 0.1 \
  --time_patch_seconds 0.005
```
