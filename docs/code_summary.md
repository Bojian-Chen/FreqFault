# PHMFD Code Summary

本文档总结当前消融实验版结构。

## 1. 模型入口

```text
unifault  -> 原始时域基线
time_only -> 当前时域分支
freq_only -> 当前频域分支
timefreq  -> 当前时域 + 频域双分支
```

输入数据由 `model_arch` 自动路由，不暴露 `input_domain` 给用户：

```text
unifault  -> ResampleLength(target_seq_len_unifault)
time_only -> pad_time_collate()
freq_only -> FFTMagnitude + pad_frequency_collate()
timefreq  -> TimeFrequencyPair + pad_timefreq_collate()
```

对应 batch：

```text
time_only: time_x, time_mask, y
freq_only: freq_x, freq_mask, y
timefreq:  time_x, time_mask, freq_x, freq_mask, y
```

频域在 collate 阶段丢弃 0Hz/DC bin，并保留前 `--max_freq_bins` 个非 DC bins。

## 2. 时域分支

`ContinuousTimeTokenizer` 保持当前策略：

```text
num_time_tokens = ceil(window_seconds / time_patch_seconds)
```

每个样本根据真实长度：

```text
valid_len = time_mask.sum()
dt = window_seconds / valid_len
```

按真实物理时间比例切 patch。patch 内流程：

```text
sample points [segment_len, C]
-> Linear(C -> D)
-> patch 内真实相对时间 sin/cos 编码
-> learnable RBF aggregation
-> patch token [D]
```

patch tokens 再进入 `time_encoder`，masked mean 后得到：

```text
time_feature: [B, D]
```

## 3. 频域分支

`FrequencyBinTokenizer` 保持当前策略：

```text
freq_x [B, C, F]
-> transpose [B, F, C]
-> Linear(C -> D)
-> log-frequency sin/cos position encoding
-> freq_encoder
-> masked mean
```

输出：

```text
freq_feature: [B, D]
```

## 4. 预训练

`time_only` 使用同模态增强正样本：

```text
time augment view1 -> z1
time augment view2 -> z2
NTXentLoss(z1, z2)
```

`freq_only` 使用频域增强正样本：

```text
freq augment view1 -> z1
freq augment view2 -> z2
NTXentLoss(z1, z2)
```

`timefreq` 保持跨模态正样本：

```text
time_feature -> time_projector -> z_time
freq_feature -> freq_projector -> z_freq
NTXentLoss(z_time, z_freq)
```

## 5. 微调

`time_only`：

```text
time_feature -> single-branch classifier -> logits
```

`freq_only`：

```text
freq_feature -> single-branch classifier -> logits
```

`timefreq`：

```text
[time_feature, freq_feature] -> dual-branch classifier -> logits
```

## 6. 常用参数

```text
--model_arch {unifault,time_only,freq_only,timefreq}
--window_seconds 0.1
--time_patch_seconds 0.005
--max_freq_bins 600
--freq_bin_dropout 0.05
--time_transformer_layers 4
--freq_transformer_layers 4
--projection_dim 64
```
