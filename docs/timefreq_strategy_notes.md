# Time-Frequency Strategy Notes

本文用于记录当前 `timefreq` 方法及其 `time_only`、`freq_only` 消融路径的设计思路，
方便后续 review 思路变化和撰写论文。更偏代码实现细节的说明见
`docs/time_frequency_branches.md`。

## 1. 核心问题

故障诊断数据常见的问题是：不同数据集、不同设备、不同采样率、不同窗口长度之间存在明显域差异。
如果直接把时域序列按固定采样点切 patch，模型容易把“采样点尺度”当成时间尺度；
如果只看全局 FFT，又可能丢失故障冲击在时间上的局部性。

当前 `timefreq` 系列的目标是把同一个原始窗口拆成两种互补视角：

- 时域视角：保留冲击、瞬态、波形形态和局部时间结构。
- 频域视角：突出周期性、谐波、共振频带和转频相关模式。

`timefreq` 主路径通过跨模态对比，让同一样本的时域表征和频域表征在投影空间中对齐；
`time_only` 和 `freq_only` 则作为单分支消融，分别验证两个视角单独能提供多少信息。

## 2. 三条路径的角色

| `model_arch` | 目标 | 输入 | 预训练正样本 | 微调特征 |
| --- | --- | --- | --- | --- |
| `time_only` | 验证时域连续时间 tokenizer 的能力 | `time_x`, `time_mask` | 同一样本的两个时域增强 view | `time_feature [B, D]` |
| `freq_only` | 验证频域 tokenizer 的能力 | `freq_x/freq_mask` 或 `time_x/time_mask` | 同一样本的两个频域 view | `freq_feature [B, D]` |
| `timefreq` | 验证时频互补和跨模态对齐 | 时域 + 频域 | 同一样本 `time_feature` 与 `freq_feature` | `[time_feature, freq_feature] [B, 2D]` |

三条路径共享一个重要约定：预训练 DataLoader 会先把多通道样本拆成单通道样本，
因此一个 batch 可以混合不同通道数的样本。在 contrastive 预训练中，每个通道直接作为
独立样本参与 loss，不做通道 mean pooling；在微调/分类中，才把同一样本的多个通道
特征做 mean pooling，得到样本级特征。
这样设计的好处是单通道预训练 checkpoint 可以迁移到多通道微调任务，同时预训练阶段
不把不同通道提前混合。

## 3. 时域策略

时域分支的关键不是按固定采样点数切 patch，而是按物理时间切 patch。

默认参数：

```text
window_seconds = 0.1
time_patch_seconds = 0.00625
num_time_tokens = ceil(window_seconds / time_patch_seconds) = 16
```

对每个样本，先用 `time_mask` 得到有效长度 `valid_len`，再估计：

```text
dt = window_seconds / valid_len
```

然后把有效序列划成固定数量的物理时间 patch。这样不同采样率或不同原始长度的样本，
只要代表同样的物理窗口长度，就会被映射到相同数量的 token。

默认的 `lipm_mhsa` patch 内部处理策略：

1. 在原始点序列前拼接一个 patch 内 `emb_token`。
2. 只用原始数值序列生成 Q/K/V；时间不拼到数值里，也不做加性位置编码。
3. 将 patch 内真实 local time 按本 patch 有效时间范围归一化到约 `[0, 1]`，
   再对 Q/K 施加 IrregularRoPE。
4. 在 `[emb_token, valid points]` 上做 masked full self-attention。
5. 取第 0 个位置，也就是 `emb_token` 的输出作为 patch token。

时域 patch 内操作可以概括为：

```text
[emb_token, raw points]
-> Q/K/V from raw scalar values
-> IrregularRoPE(Q, K, normalized local time)
-> masked self-attention
-> emb_token output
```

也可以设置 `--time_patch_attention mha` 做消融。该模式使用 learnable query
通过手写 multi-head attention 直接聚合 patch 内 valid points，保留相同的物理时间
patch 划分和后续 patch-level Transformer。

得到 `T` 个时域 token 后，再加 patch 序列位置编码，进入时域 Transformer，
最后对固定数量的 `T` 个 token 做 mean pooling 得到：

```text
time_feature [B, D]
```

这条设计的论文表达重点可以是：用物理时间规范化 token 化过程，降低采样率差异导致的
token 语义漂移。

## 4. 频域策略

频域分支当前支持三种 tokenizer，参数是 `--freq_tokenizer`：

```text
global_fft
patch_fft
fft_patch_conv
```

### 4.1 `global_fft`

这是最直接的频域基线：

```text
x -> normalize(x) -> abs(rFFT(x)) / length -> drop DC bin -> keep/pad freq_max_bins
```

每个非 DC FFT bin 作为一个 token，幅值通过 `Linear(1 -> D)` 投影。默认配置会加入
log-frequency sin/cos 位置编码；设置 `--freq_position_encoding harmonic_pope`
时，频率坐标不再加到 token 上，而是在频域 Transformer 的 Q/K RoPE 和
harmonic-aware pairwise attention bias 中进入 MHSA。

优点：

- 频域定义简单。
- 适合作为全局谱信息基线。

限制：

- token 数可能较长。
- 频谱是全局的，不能表达故障冲击在不同时间片段上的局部变化。

### 4.2 `patch_fft`

这是当前默认频域路径。它不是在 data loader 中先构造全局 FFT，而是在模型里从
`time_x/time_mask` 出发，对每个物理时间 patch 做局部 FFT：

```text
time patch -> local rFFT magnitude / patch length -> drop DC
```

每个局部频率 bin 加入按 Hz 计算的 log-frequency 编码，然后用可学习 query attention
把一个 patch 内的多个频率 bin 聚合成一个频域 patch token。

默认参数：

```text
freq_tokenizer = patch_fft
patch_fft_window = rect
patch_fft_log_magnitude = deprecated no-op
patch_fft_num_queries = 1
```

优点：

- 保留局部时间片段内的频率成分。
- 频域 token 数与时域 token 数一致，便于和时域分支做结构对齐。
- 更接近“局部时频分析”，但比 STFT-ViT 更轻量。

限制：

- patch 太短时频率分辨率有限。
- `freq_only + patch_fft` 当前不支持 MAE 预训练，只用于 contrastive 路径。

### 4.3 `fft_patch_conv`

这是介于全局 FFT 和局部 FFT 之间的频域 patch 化路径：

```text
global FFT magnitude + log-frequency position -> fixed-bin patches -> Conv1d projection
```

它把全局频谱按固定 `freq_patch_size` 分块，再用 Conv1d 得到频域 token。

优点：

- token 数比 one-bin-per-token 更短。
- 仍然保留全局频谱视角。

限制：

- patch 按频率 bin 切分，和物理时间没有直接局部对应关系。
- 相比 `patch_fft`，对瞬态故障的局部时频结构表达较弱。

## 5. `time_only` 预训练策略

`time_only` 使用单分支 instance-level contrastive learning。

正样本构造：

```text
view1 = masked time shift
view2 = masked scale + jitter
```

两个 view 经过同一个时域 encoder：

```text
view1 -> time_encoder -> projector -> z1
view2 -> time_encoder -> projector -> z2
```

训练目标是 NT-Xent。若输入是多通道 batch，loss 的有效 batch 会从 `B` 展开成
`B*C`，每个通道独立形成正负样本关系：

```text
positive: same sample, two time augmentations
negative: other samples in batch
```

这条路径回答的问题是：只依赖时域连续时间 tokenization，能否学到跨数据集可迁移的故障表征？

另外，`time_only` 还支持 `time_fft_recon`：

```text
time_feature -> reconstruction head -> abs(rFFT) / length magnitude target
```

这个目标用于检查时域 encoder 的表征是否保留频域可恢复信息。

## 6. `freq_only` 预训练策略

`freq_only` 也是单分支 contrastive learning，但根据 tokenizer 不同，view 构造不同。

如果使用 `global_fft`：

```text
view1 = spectrum scale + bin dropout
view2 = spectrum scale + bin dropout
```

如果使用 `patch_fft` 或 `fft_patch_conv`，频域特征来自模型内 FFT，因此 view 在时域上构造：

```text
view1 = masked time shift -> model-side FFT tokenizer
view2 = masked scale + jitter -> model-side FFT tokenizer
```

然后两个 view 进入同一个频域 encoder 和 projector，使用 NT-Xent 训练。
若输入是多通道 batch，每个通道独立参与 contrastive loss，不做样本内通道平均。

这条路径回答的问题是：只使用频域或局部频域信息，能否覆盖故障类别判别所需的主要信息？

## 7. `timefreq` 主路径策略

`timefreq` 不把时域和频域当成两个增强 view，而是把它们当成同一样本的两种物理视角。

预训练流程：

```text
same raw window
  -> time branch -> time_feature -> time_projector -> z_time
  -> freq branch -> freq_feature -> freq_projector -> z_freq
```

正样本。如果输入是多通道 batch，正样本按展开后的通道级样本建立：

```text
(z_time[i], z_freq[i])
```

负样本：

```text
(z_time[i], z_freq[j]), i != j
```

损失：

```text
NT-Xent(z_time, z_freq)
```

这个设计背后的假设是：同一样本的时域冲击形态和频域周期/共振模式描述同一个健康状态。
跨模态对齐可以逼迫模型学习二者共享的故障语义，而不是只记住某一个域里的局部统计特征。

### 7.1 采样率差异负样本过滤

`--contrastive_diff_sr_negatives` 是一个重要的可选策略。打开后，NT-Xent 不再把 batch
内所有非配对样本都视为负样本，而是先用：

```text
sample_rate = raw_len / window_seconds
```

推断每个样本的采样率，只保留采样率不同的样本作为负样本。同采样率但非配对的样本会从
NT-Xent 分母中屏蔽掉，正样本对始终保留。

这个设置的动机是：同采样率样本往往可能来自相近设备、相近数据域或相似采集协议。
在跨数据集预训练中，强行把它们都作为负样本，可能会把域内共享的故障语义推远。
只使用不同采样率样本作为负样本，可以把对比压力更多放在跨采样率、跨域区分上。

注意事项：

- 该功能依赖 batch 中有 `raw_len` metadata。
- 多通道 contrastive 预训练中，`raw_len` 会按通道展开，使 `sample_rate` 与
  `[B*C, P]` 的通道级 embedding 对齐。
- 它只影响 `contrastive` 预训练，不影响 `mae`、`time_fft_recon` 或微调分类。

微调时，`timefreq` 不再只用投影空间，而是直接拼接两个 encoder 输出：

```text
feature = concat(time_feature, freq_feature)  # [B, 2D]
classifier(feature)
```

也就是说：

- 预训练阶段强调跨模态一致性。
- 微调阶段保留两个模态的互补信息。

## 8. 与 MAE 的关系

当前设计中：

- `time_only` 支持 MAE。
- `freq_only` 在 `global_fft` 路径下支持 MAE。
- `freq_only + patch_fft` 不支持 MAE。
- `timefreq` 不支持 MAE。

原因是 `timefreq` 的主假设是跨模态对齐，而不是 token reconstruction。
如果要做 MAE 消融，应该用 `time_only` 或 `freq_only` 作为单分支实验。

论文中可以把 `timefreq` 描述为 contrastive cross-modal pretraining，
把 MAE 放到单模态 representation learning baseline 或 auxiliary ablation 中。

## 9. 消融设计建议

建议至少保留以下实验组：

| 实验 | 目的 |
| --- | --- |
| `time_only + contrastive` | 验证时域分支本身的迁移能力 |
| `freq_only + contrastive + global_fft` | 验证全局频谱分支 |
| `freq_only + contrastive + patch_fft` | 验证局部频域 patch 设计 |
| `timefreq + contrastive + patch_fft` | 主方法 |
| `timefreq + contrastive + global_fft` | 验证跨模态收益是否依赖局部 FFT |
| `time_only + time_fft_recon` | 检查时域表征的频域可恢复性 |
| `time_only/freq_only + mae` | 单模态重建式预训练 baseline |

可选的参数消融：

- `time_patch_seconds`：控制物理时间 token 粒度。
- `time_patch_attention`：`lipm_mhsa` vs `mha`。
- `freq_tokenizer`：`global_fft` vs `patch_fft` vs `fft_patch_conv`。
- `patch_fft_window`：`rect` vs `hann`。
- `patch_fft_log_magnitude`：兼容旧配置；当前 FFT magnitude 固定做 `/ length`，不做 `log1p`。
- `freq_max_bins`：频率上限。
- `freq_position_encoding`：`global_fft` 的频率位置机制，支持 `additive_log_sincos`、`none`、`harmonic_pope`。
- `freq_pope_harmonics`：`harmonic_pope` 的候选倍频比例，默认 `2,3,4,5`。
- `freq_patch_size`：`fft_patch_conv` 的频域 patch 大小。

## 10. 当前思路变化记录

这部分用于后续继续补充实验后的设计演进。

### 10.1 从单一输入域到显式 `model_arch`

现在用户不再手动指定 `input_domain`。`configure_model_arch()` 根据 `model_arch`
自动选择内部数据流：

```text
time_only -> time_masked
freq_only -> fft_mag 或 time_masked
timefreq  -> timefreq 或 time_masked
```

这让实验入口更清楚：用户选择的是模型策略，而不是底层数据格式。

### 10.2 从固定采样点 patch 到物理时间 patch

时域分支从“固定点数 patch”转向“固定物理时间 patch”。这个变化的核心意义是：
同一个 token 表示相近的物理时间跨度，而不是相同的采样点数量。

### 10.3 从全局 FFT 到局部 `patch_fft`

频域分支最初可以用 `global_fft` 做全局谱 token。当前默认改为 `patch_fft`，
目的是让频域分支也具备局部时间结构，形成更自然的时频互补。

### 10.4 从模态拼接预训练到跨模态对齐预训练

`timefreq` 预训练阶段不直接拼接后分类或重建，而是把时域和频域作为正样本对。
微调阶段再拼接两个特征。这使预训练目标更聚焦在跨模态共享语义，微调阶段仍保留互补信息。

## 11. 论文写作可用表述

可以围绕以下逻辑组织方法章节：

1. 输入窗口被视为固定物理时长 `window_seconds`，不同数据集的采样点数差异通过 mask 处理。
2. 时域 encoder 使用 physical-time tokenizer，把每个窗口切成固定物理时间跨度的 token。
3. 频域 encoder 使用 local patch FFT tokenizer，从每个物理时间片段提取局部频谱 token。
4. 预训练使用跨模态对比学习，使同一样本的时域和频域表征在投影空间中对齐。
5. 下游微调拼接两个 encoder 的表征，用分类头完成故障识别。

可以强调的贡献点：

- 物理时间感知的时域 tokenization。
- 局部频域 patch tokenization。
- 时域-频域跨模态对比预训练。
- 单通道预训练到多通道微调的通道展开与融合策略。

## 12. 注意事项

- `window_seconds` 是当前方法的物理时间标尺，错误设置会影响时间和频率坐标。
- `freq_max_bins` 会决定频域上限；跨数据集比较时需要保持一致或明确说明。
- `patch_fft` 的局部 FFT 分辨率由 `time_patch_seconds` 间接控制，patch 越短，频率分辨率越低。
- 当前微调阶段的多通道融合是 mean pooling，没有显式建模通道间关系；contrastive 预训练阶段不做该融合。
- `timefreq` 的 classifier 输入维度是 `2D`，单分支是 `D`，比较参数量时需要说明。
