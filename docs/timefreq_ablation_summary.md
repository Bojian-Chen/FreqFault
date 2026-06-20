# TimeFreq 消融实验总结

本文总结当前仓库中 TimeFreq 相关消融实验的设计。重点按两个维度组织：

1. 从 loss 设计消融：验证预训练目标中不同对比项的作用。
2. 从 token / 表征构造消融：验证频域 token、位置编码、归一化和输入处理方式的作用。

主要配置文件：

- `configs/experiments/ablations/timefreq_core_ablation_server.yaml`
- `configs/experiments/ablations/timefreq_data_norm_ablation_server.yaml`
- `configs/experiments/ablations/timefreq_1p_global_fft_patch_800.yaml`
- `configs/experiments/ablations/pu_1p_input_processing_tiny.yaml`

## 1. 基准设置

TimeFreq 基准来自 `configs/base_configs/base_timefreq_server.yaml`。默认方法把同一个原始窗口拆成时域和频域两个分支：

- 时域分支：按物理时间切 patch，默认 `time_patch_seconds: 0.00625`，即 0.1 s 窗口对应 16 个 time tokens。
- 频域分支：默认 `freq_tokenizer: global_fft`，整段信号做全局 FFT，去掉 DC 后保留前 `freq_max_bins: 800` 个频率 bin。
- 频域位置：默认 `freq_position_encoding: harmonic_pope`，用 log-frequency RoPE 和谐波感知 bias 建模频率 bin 之间的物理关系。
- 高频尾部信息：默认 `freq_tail_stats: true`，补充被 `freq_max_bins` 截断后的高频尾部统计量。
- 融合方式：默认 `timefreq_fusion: concat`，微调时拼接时域和频域 feature。
- 预训练目标：默认 `pretrain_method: contrastive`，主目标是时域 feature 和频域 feature 的跨分支对比学习。

需要注意的是，`base_timefreq_server.yaml` 默认设置为：

```yaml
time_self_contrast_weight: 1.0
freq_self_contrast_weight: 1.0
```

但核心消融配置 `timefreq_core_ablation_server.yaml` 的 `base` 又覆盖了：

```yaml
time_self_contrast_weight: 0.0
```

因此当前核心消融 sweep 中，实际保留的是“时频跨分支对比 + 频域 self-contrast”，没有启用时域 self-contrast。

## 2. 从 Loss 做消融

TimeFreq 预训练阶段的 loss 可以概括为：

```text
L = L_cross(time, freq)
  + w_time * L_time_self
  + w_freq * L_freq_self
```

其中：

- `L_cross(time, freq)`：同一样本的时域 feature 和频域 feature 构成正样本，其他样本构成负样本，使用 NT-Xent 对齐两个分支。
- `L_time_self`：时域分支内部的增强一致性约束，当前通过 time shift 构造两个时域 view。
- `L_freq_self`：频域分支内部的增强一致性约束，当前通过 spectrum scale 或从 time signal 做 scale 变换构造两个频域 view。

当前实际启用的 loss 消融如下。

| 实验名 | 改动 | 目的 |
| --- | --- | --- |
| `ab_no_freq_self_contrast_seed43` | `freq_self_contrast_weight: 0.0` | 去掉频域分支内部 self-contrast，只保留时频跨分支对比，验证频域增强一致性 loss 的贡献。 |
| `ab_no_freq_self_contrast_seed44` | `freq_self_contrast_weight: 0.0` | 同上，换 seed 验证稳定性。 |

当前配置中还保留了但未启用的 loss 消融注释：

| 注释实验 | 设计含义 |
| --- | --- |
| `ab_no_time_self_contrast` | 去掉时域 self-contrast。由于当前 core sweep 的 `base` 已经设置 `time_self_contrast_weight: 0.0`，这个实验在当前设置下等价于默认 core baseline。 |
| `ab_no_branch_self_contrast` | 同时去掉时域和频域 self-contrast，只保留 `L_cross(time, freq)`。 |

如果论文中需要把 loss 消融讲完整，建议显式报告三组：

1. `L_cross` only。
2. `L_cross + L_freq_self`。
3. `L_cross + L_time_self + L_freq_self`。

目前 YAML 中实际覆盖较完整的是第 1 和第 2 组；第 3 组需要恢复 `time_self_contrast_weight: 1.0` 后单独跑。

## 3. 从 Token / 表征构造做消融

这类实验不主要改变 loss，而是改变输入如何被转换成 token，以及 token 中是否包含物理频率信息、谐波信息或额外统计信息。

### 3.1 Token 组件矩阵

下面用组件视角总结当前 TimeFreq token 消融。`✓` 表示该实验实际启用该组件，`✗` 表示未启用该组件。频域位置编码是互斥组件，同一行通常只会在 `harmonic PoPE`、`log-freq sin/cos`、`sequence sin/cos`、`无频域位置` 中选择一个；`fft_patch_conv` 还可以通过额外输入通道注入 log-frequency 坐标。

| 实验 / 设置 | 物理时间 patch | 全局 FFT 源 | 一频点一 token | 64-bin 频域 patch | patch log-freq 通道 | 高频尾部统计 | harmonic PoPE | log-freq sin/cos | sequence sin/cos | 无频域位置 | 频域 sample-minmax |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| core baseline | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `ab_no_freq_tail_seed43/44` | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `ab_no_harmonic_pope_seed43/44` | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ | ✗ | ✗ | ✓ |
| `ab_no_freq_position_seed43/44` | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ |
| `ab_sequence_freq_position_seed43/44` | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | ✓ |
| `ab_fft_patch_sequence_position_seed43/44` | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✓ |
| `base_sample_time_none_freq_minmax` | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ |
| `timefreq_global_fft_patch800_pretrain_finetune_seed42` | ✓ | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |

组件含义：

| 组件 | 含义 |
| --- | --- |
| 物理时间 patch | 时域分支按 `window_seconds / time_patch_seconds` 切成固定数量 token，而不是按固定采样点切片。 |
| 全局 FFT 源 | 频域信息来自整段 0.1 s 窗口的全局 FFT。 |
| 一频点一 token | `freq_tokenizer: global_fft`，每个保留的非 DC FFT bin 形成一个 token。 |
| 64-bin 频域 patch | `freq_tokenizer: fft_patch_conv` 且 `freq_patch_size: 64`，把连续频率 bin 合成 patch token。 |
| patch log-freq 通道 | `fft_patch_conv` 的 patch 输入包含幅值和 log-frequency 坐标两个通道。 |
| 高频尾部统计 | `freq_tail_stats: true` 且使用 `global_fft` 一频点路径时，为被 `freq_max_bins` 截断后的高频部分补充统计特征。 |
| harmonic PoPE | 在 `global_fft` 一频点路径中，用 log-frequency RoPE 和谐波感知 pairwise bias 建模频率关系。 |
| log-freq sin/cos | 用物理 log-frequency 坐标生成加性 sin/cos 位置编码。 |
| sequence sin/cos | 不使用物理频率坐标，只用普通 token 序号生成位置编码。 |
| 无频域位置 | 频域 token 不加入位置编码。 |
| 频域 sample-minmax | 对频谱幅值做 sample-level min-max 归一化。 |

PU 1% 输入处理消融不走 TimeFreq 双分支，而是用 `SimpleTransformer` 直接比较输入表征。当前实际启用的组件如下：

| 实验 / 设置 | 完整 0.1 s | 重采样 1024 | 截断前 1024 点 | 时域输入 | global FFT 输入 | patch FFT 输入 | STFT 输入 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pu_1p_simpletransformer_resample1024_time_seed42` | ✓ | ✓ | ✗ | ✓ | ✗ | ✗ | ✗ |

### 3.2 高频尾部统计量

| 实验名 | 改动 | 目的 |
| --- | --- | --- |
| `ab_no_freq_tail_seed43` | `freq_tail_stats: false` | 去掉高频尾部统计量，验证被截断频谱尾部信息是否有帮助。 |
| `ab_no_freq_tail_seed44` | `freq_tail_stats: false` | 同上，换 seed 验证稳定性。 |

基准只保留前 800 个非 DC FFT bin。`freq_tail_stats` 用少量统计特征补充 800 bin 之后的频谱能量分布。这个消融回答的问题是：模型性能是否依赖这些截断后频段的摘要信息。

### 3.3 频域位置编码

| 实验名 | 改动 | 目的 |
| --- | --- | --- |
| `ab_no_harmonic_pope_seed43` | `freq_position_encoding: additive_log_sincos` | 用普通 log-frequency sin/cos 位置编码替代 harmonic PoPE，验证谐波感知机制的贡献。 |
| `ab_no_harmonic_pope_seed44` | `freq_position_encoding: additive_log_sincos` | 同上，换 seed 验证稳定性。 |
| `ab_no_freq_position_seed43` | `freq_position_encoding: none` | 完全去掉频域位置编码，验证频率位置信息本身是否必要。 |
| `ab_no_freq_position_seed44` | `freq_position_encoding: none` | 同上，换 seed 验证稳定性。 |
| `ab_sequence_freq_position_seed43` | `freq_position_encoding: sequence_sincos` | 保持一频点一 token，但把物理 log-frequency 坐标换成普通 token 序号位置，验证物理频率坐标的价值。 |
| `ab_sequence_freq_position_seed44` | `freq_position_encoding: sequence_sincos` | 同上，换 seed 验证稳定性。 |

这组实验可以形成递进关系：

```text
无位置编码
-> 普通序列位置
-> 物理 log-frequency 位置
-> harmonic PoPE
```

它对应的问题是：频域 Transformer 需要知道“第几个 token”，还是需要知道“这个 token 对应什么物理频率”，以及谐波关系是否进一步带来收益。

### 3.4 频域 token 粒度

| 实验名 | 改动 | 目的 |
| --- | --- | --- |
| `ab_fft_patch_sequence_position_seed43` | `freq_tokenizer: fft_patch_conv`, `freq_patch_size: 64`, `freq_patch_projection: linear`, `freq_patch_include_log_position: false`, `freq_position_encoding: sequence_sincos`, `freq_tail_stats: false` | 把 800 个 FFT bin 分成 64-bin patch token，并去掉物理频率位置输入，验证频域 patch 化和普通序列位置的效果。 |
| `ab_fft_patch_sequence_position_seed44` | 同上 | 换 seed 验证稳定性。 |
| `timefreq_global_fft_patch800_pretrain_finetune_seed42` | `global FFT -> 800 bins -> 64-bin Conv1d patch` | 在 1% 微调设置下验证全局 FFT 分块 token 化路径。 |

基准 `global_fft` 是“一频点一 token”，token 数为 800。`fft_patch_conv` 把相邻频率 bin 合成一个 patch token，显著减少频域 token 数。这个消融回答的问题是：模型是否需要细粒度频点 token，还是粗粒度频域 patch 已经足够。

### 3.5 归一化路径

`timefreq_data_norm_ablation_server.yaml` 用于比较时域和频域分支的数据归一化方式。当前实际启用的实验是：

| 实验名 | 改动 | 目的 |
| --- | --- | --- |
| `base_sample_time_none_freq_minmax` | `time_data_normalize: none`, `freq_data_normalize: sample_minmax` | 时域不归一化，频域幅值做 sample-level min-max，验证频域幅值归一化的作用。 |

该配置中还保留了若干注释掉的候选实验：

| 注释实验 | 设计含义 |
| --- | --- |
| `base_sample_none` | 时域和频域都不做归一化。 |
| `base_sample_minmax` | 时域和频域都做 sample-level min-max。 |
| `base_sample_zscore` | 时域输入和 FFT 源信号都做 sample-level z-score。 |
| `base_sample_zscore_time` | 只对时域做 sample-level z-score。 |

这组消融属于 token 前的输入表征消融，因为归一化会改变时域点值、FFT 源信号或频谱幅值的尺度。

### 3.6 PU 1% 输入处理消融

`pu_1p_input_processing_tiny.yaml` 是一个监督式输入处理消融，不走 TimeFreq 双分支预训练，而是用 `SimpleTransformer` 在 PU 的 `train_1p` 设置上比较不同输入表征。

设计矩阵是：

```text
长度处理:
  complete 0.1 s / 6400 points
  resample 0.1 s to 1024 points
  truncate first 1024 raw points

输入表征:
  time
  global FFT
  patch FFT
  STFT
```

当前 YAML 中实际启用的是：

| 实验名 | 改动 | 目的 |
| --- | --- | --- |
| `pu_1p_simpletransformer_resample1024_time_seed42` | 完整 0.1 s 样本重采样到 1024 点，输入为时域序列 | 验证“保留完整物理窗口但统一点数”的时域基线。 |

其他组合目前都处于注释状态。这个消融可以作为 TimeFreq token 设计的辅助证据：它直接比较不同输入长度处理和不同频域/时频表征对 PU 低数据量监督训练的影响。

## 4. 汇报口径建议

写论文或汇报时，可以把消融实验组织成两张表。

第一张表：Loss ablation。

| 类别 | 对比项 | 说明 |
| --- | --- | --- |
| Cross only | `L_cross` | 验证单纯时频跨分支对齐的效果。 |
| + Frequency self-contrast | `L_cross + L_freq_self` | 验证频域分支增强一致性约束的贡献。 |
| + Time and frequency self-contrast | `L_cross + L_time_self + L_freq_self` | 验证完整分支自对比目标的贡献；当前需要额外显式启用时域 self-contrast。 |

第二张表：Token / representation ablation。

| 类别 | 对比项 | 说明 |
| --- | --- | --- |
| Tail statistics | with / without `freq_tail_stats` | 验证高频尾部摘要信息。 |
| Position encoding | none / sequence / log-frequency / harmonic PoPE | 验证频域位置和谐波关系建模。 |
| Token granularity | one FFT bin per token / FFT patch token | 验证细粒度频点 token 是否必要。 |
| Normalization | none / sample min-max / sample z-score | 验证时域和频域输入尺度处理。 |
| Input processing | time / global FFT / patch FFT / STFT, preserve / resample / truncate | 验证不同输入表征和长度处理方式。 |

这样分类后，loss 消融回答“训练目标为什么这样设计”，token 消融回答“输入和频域 token 为什么这样构造”。
