# Frequency MoE 的作用与频率建模说明

本文档说明当前 `freq_moe` 方法中 MoE 的作用、它如何利用频率信息、当前是否显式建模频率关系，以及后续可以如何增强到更适合故障诊断的 harmonic-aware 结构。

## 1. 当前 MoE 的定位

当前 `freq_moe` 里的 MoE 不是传统 NLP 中常见的“每个 token 通过 gate 动态选择 top-k expert”的 MoE。

这里的 MoE 更准确地说是：

```text
Frequency-Band MoE
```

也就是：

```text
不同 expert 负责不同频率范围
```

整体流程是：

```text
raw time signal
-> abs(rFFT)
-> frequency patches
-> frequency-band experts
-> expert relation module
-> classifier / projection head
```

因此，MoE 在这里的主要作用不是单纯扩大模型容量，而是引入频率分工：

- 低频 expert 主要处理低频特征。
- 中频 expert 主要处理中频特征。
- 高频 expert 主要处理高频特征。
- 相邻 expert 之间允许频带重叠，避免硬切分带来的边界信息丢失。

## 2. MoE 在模型中具体做了什么

FFT 后，输入模型的频域数据形状是：

```text
x: [B, C, F]
```

其中：

- `B` 是 batch size。
- `C` 是通道数。
- `F` 是 rFFT 后的频点数。

模型先沿频率轴切 patch：

```text
[B, C, F]
-> [B, C, num_patches, patch_size]
-> [B, num_patches, embed_dim]
```

每个 patch token 对应一段连续频率范围。

然后模型根据每个 patch 的真实中心频率 `freq_hz`，把 token 分配给不同 expert：

```text
expert 0: low-frequency tokens
expert 1: mid-low-frequency tokens
expert 2: mid-high-frequency tokens
expert 3: high-frequency tokens
```

expert 数量由参数控制：

```bash
--num_experts 4
```

频带重叠由参数控制：

```bash
--expert_overlap_ratio 0.25
```

每个 expert 只聚合自己频带内的 token，输出一个 expert token：

```text
expert_i tokens -> expert_i representation
```

所有 expert 输出堆叠后得到：

```text
expert_tokens: [B, num_experts, embed_dim]
```

后续的 expert relation module 再建模不同频带 expert 之间的关系。

## 3. Expert 是否使用 Transformer

默认情况下，expert **不使用 Transformer**。

当前默认配置是：

```bash
--expert_encoder pool_mlp
```

对应模块是 `LightweightFrequencyExpert`，它包括：

1. `Linear(embed_dim -> 1)`：对该 expert 频带内的每个 patch token 打分。
2. masked softmax：只在有效频率 patch 上归一化。
3. attention pooling：把频带内多个 patch token 聚合成一个 expert token。
4. `LayerNorm + MLP`：对 expert token 做轻量非线性变换。

所以默认 expert 是：

```text
attention pooling + MLP
```

不是：

```text
TransformerEncoder
```

只有显式传入：

```bash
--expert_encoder transformer
```

时，每个 expert 才会使用 Transformer。这个选项主要用于消融实验，不建议作为默认方案，因为它会让每个频带 expert 过重。

## 4. 是否显式使用了频率信息

当前模型有显式使用频率信息，主要体现在三个地方。

### 4.1 使用真实频率 Hz

每个 frequency patch 会计算中心频率：

```text
center_bin = patch_index * patch_size + (patch_size - 1) * 0.5
freq_hz = center_bin / window_seconds
```

默认：

```bash
--window_seconds 0.1
```

因此频率分辨率是：

```text
1 / 0.1 = 10 Hz
```

也就是说，模型不是只使用抽象的位置 index，而是使用真实 Hz 频率。

### 4.2 Expert 按 Hz 频带划分

expert 的频带由真实 Hz 决定。

给定当前频谱最大 patch 频率 `max_freq`：

```text
base_width = max_freq / num_experts
overlap = base_width * expert_overlap_ratio
```

第 `i` 个 expert 的频带大致是：

```text
start_i = i * base_width - overlap
end_i   = (i + 1) * base_width + overlap
```

首尾会裁剪到合法范围。

例如：

```text
max_freq = 10000 Hz
num_experts = 4
expert_overlap_ratio = 0.25
```

则：

```text
base_width = 2500 Hz
overlap = 625 Hz
```

频带大致为：

```text
expert 0: 0     - 3125 Hz
expert 1: 1875  - 5625 Hz
expert 2: 4375  - 8125 Hz
expert 3: 6875  - 10000 Hz
```

因此每个 expert 的语义是明确的频率范围。

### 4.3 频率位置编码

模型支持三种频率位置编码：

```bash
--freq_pos_encoding none
--freq_pos_encoding linear_sincos
--freq_pos_encoding log_sincos
```

默认是：

```bash
--freq_pos_encoding log_sincos
```

`linear_sincos` 使用线性 Hz 归一化后的 sin/cos 编码。

`log_sincos` 先对真实频率做：

```text
log1p(freq_hz)
```

再做 sin/cos 编码。

使用 log 频率的原因是：故障诊断中常见倍频关系，例如：

```text
f, 2f, 3f, 4f
```

在 log 频率轴上更接近加性结构，因此比纯线性位置编码更符合倍频特征的表达需求。

## 5. 当前如何建模频率之间的关系

频率关系主要通过 `--expert_relation` 控制。

### 5.1 none

不使用 expert 间关系模块。

流程是：

```text
expert_tokens
-> masked mean
-> final feature
```

这种设置只保留频带分工，不显式建模频带之间的交互。

### 5.2 expert_attention

默认推荐选项之一。

流程是：

```text
expert_tokens [B, num_experts, embed_dim]
-> TransformerEncoder
-> updated expert_tokens
```

注意这里的 Transformer 不是每个 expert 内部的大模型，而是作用在少量 expert token 上。

如果 `num_experts=4`，那么 relation Transformer 只处理 4 个 token，因此计算量较小。

它建模的是：

```text
低频 expert、中频 expert、高频 expert 之间的关系
```

### 5.3 graph_attention

`graph_attention` 也使用 expert-level Transformer，但加了 attention mask。

当前规则是只允许相邻 expert 之间 attention：

```text
expert 0 <-> expert 1 <-> expert 2 <-> expert 3
```

非相邻 expert 的连接会被屏蔽：

```text
abs(i - j) > 1
```

这个模式更强调频率局部邻域关系。

### 5.4 global_attention

`global_attention` 会先对所有 frequency patch tokens 做一层全局 Transformer，然后再进入各个 expert。

流程是：

```text
frequency patch tokens
-> global TransformerEncoder
-> frequency-band experts
```

这个方式对频点之间的关系建模更直接，但计算量也更大，因为它作用在 patch token 级别，而不是 expert token 级别。

## 6. 当前频率建模的能力边界

当前模型可以称为：

```text
frequency-aware MoE
```

因为它已经显式使用了：

- 真实 Hz 频率。
- 频带划分。
- 频带重叠。
- 频率位置编码。
- expert 间关系建模。

但它还不是严格意义上的：

```text
harmonic-aware MoE
```

因为当前还没有显式建立故障诊断中常见的谐波关系，例如：

```text
f -> 2f
f -> 3f
f -> 4f
```

当前 `log_sincos` 位置编码只是让模型更容易学习倍频结构，但没有强制或显式告诉模型哪些频率之间是倍频关系。

也就是说：

```text
当前：模型知道每个 token 的真实频率，并按频带组织 expert。
尚未实现：模型显式连接 f、2f、3f 等谐波频率。
```

## 7. 对故障诊断的意义

故障诊断中，不同故障可能表现为：

- 某个特征频率处能量增强。
- 倍频处同时出现峰值。
- 边带频率出现调制特征。
- 低频转频和高频冲击特征同时变化。

当前 `freq_moe` 的设计对应以下假设：

1. 不同频率区域的信息模式不同，应由不同 expert 处理。
2. 相邻频带不应硬切断，因此 expert 频带应有重叠。
3. 故障判断不只依赖单一频带，而依赖多个频带之间的组合关系。
4. log 频率位置编码有助于表达倍频结构。

因此，当前 MoE 的作用是提供频带分工和频带关系建模的框架。

## 8. 后续增强建议：Harmonic Relation

如果希望更明确地建模故障诊断里的倍频关系，建议新增 harmonic relation。

可以新增参数：

```bash
--freq_relation {none, adjacent, harmonic, adjacent_harmonic}
--max_harmonic 4
--harmonic_tolerance_hz 10
```

然后在 frequency patch 层或 expert 层构造关系。

### 8.1 Patch-Level Harmonic Graph

对每个 patch frequency `f_i`，查找接近：

```text
2f_i, 3f_i, ..., max_harmonic * f_i
```

的 patch，建立 attention 边。

例如：

```text
100 Hz -> 200 Hz
100 Hz -> 300 Hz
100 Hz -> 400 Hz
```

优点：

- 最直接表达谐波关系。
- 对故障频率倍频结构友好。

缺点：

- patch 数多时 attention mask 更复杂。
- 需要处理频率容差。

### 8.2 Expert-Level Harmonic Graph

把每个 expert 的中心频率或频带范围作为节点，建立 expert 之间的 harmonic 关系。

优点：

- 节点少，计算轻。
- 和当前 expert relation 模块兼容。

缺点：

- 频带较宽时，harmonic 关系不如 patch-level 精细。

### 8.3 推荐实现顺序

建议先实现：

```text
expert-level harmonic graph
```

原因是它改动小、计算轻，适合验证想法。

之后再扩展到：

```text
patch-level harmonic attention
```

用于更精细地建模具体频率点之间的倍频关系。

## 9. 简短总结

当前 `freq_moe` 中：

- MoE 的作用是频带分工，不是传统 top-k token routing。
- 默认 expert 是轻量 `pool_mlp`，不是 Transformer。
- 频率信息通过真实 Hz、频带划分、频率位置编码显式进入模型。
- expert relation 模块用于建模不同频带之间的关系。
- 当前是 frequency-aware，但还不是强约束的 harmonic-aware。
- 下一步最有价值的增强是加入 harmonic graph/relation，显式连接倍频频率。
