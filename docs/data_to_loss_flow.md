# Data To Loss Flow

本文档按训练路径描述当前版本从原始样本到 loss 的数据流。

## 1. 共同输入

数据文件支持 H5 和 parquet。单个样本先经过：

```text
raw sample [L, C] or [C, L]
-> ToChannelFirst
-> x [C, L]
```

微调时标签来自数据文件；预训练时如果没有标签，会用 `DummyTarget` 填充。

## 2. UniFault

```text
x [C, L]
-> optional train augmentation
-> ResampleLength(target_seq_len_unifault)
-> normalization
-> default collate
-> batch x [B, C, target_seq_len_unifault]
```

预训练：

```text
MAE or contrastive path from original UniFault backbone
```

微调：

```text
x -> UniFault backbone -> classifier -> classification_loss
```

## 3. Time Only

Transform/collate：

```text
x [C, L]
-> optional train augmentation
-> normalization
-> pad_time_collate
-> time_x [B, C, max_L]
-> time_mask [B, max_L]
```

预训练：

```text
time_x/time_mask
-> masked time shift view
-> time encoder
-> time_projector
-> z1 [B, projection_dim]

time_x/time_mask
-> masked scale+jitter view
-> time encoder
-> time_projector
-> z2 [B, projection_dim]

NTXentLoss(z1, z2)
```

微调：

```text
time_x/time_mask
-> time encoder
-> time_feature [B, D]
-> single-branch classifier
-> logits [B, num_classes]
-> classification_loss
```

## 4. Freq Only

Transform/collate：

```text
x [C, L]
-> optional train augmentation
-> FFTMagnitude = abs(rfft(x))
-> normalization
-> pad_frequency_collate
-> drop 0Hz/DC bin
-> keep first max_freq_bins non-DC bins
-> freq_x [B, C, max_freq_bins]
-> freq_mask [B, max_freq_bins]
```

预训练：

```text
freq_x/freq_mask
-> frequency scale + bin dropout view1
-> freq encoder
-> freq_projector
-> z1 [B, projection_dim]

freq_x/freq_mask
-> frequency scale + bin dropout view2
-> freq encoder
-> freq_projector
-> z2 [B, projection_dim]

NTXentLoss(z1, z2)
```

微调：

```text
freq_x/freq_mask
-> freq encoder
-> freq_feature [B, D]
-> single-branch classifier
-> logits [B, num_classes]
-> classification_loss
```

## 5. TimeFreq

Transform/collate：

```text
x [C, L]
-> optional train augmentation
-> TimeFrequencyPair
   -> time_x [C, L]
   -> freq_x [C, F] = abs(rfft(x))
-> pad_timefreq_collate
   -> time_x [B, C, max_L]
   -> time_mask [B, max_L]
   -> drop 0Hz/DC bin
   -> freq_x [B, C, max_freq_bins]
   -> freq_mask [B, max_freq_bins]
```

预训练：

```text
time_x/time_mask
-> time encoder
-> time_feature [B, D]
-> time_projector
-> z_time [B, projection_dim]

freq_x/freq_mask
-> freq encoder
-> freq_feature [B, D]
-> freq_projector
-> z_freq [B, projection_dim]

NTXentLoss(z_time, z_freq)
```

同一样本的时域/频域表示是正样本，batch 内其他样本是负样本。

微调：

```text
time_x/time_mask -> time encoder -> time_feature [B, D]
freq_x/freq_mask -> freq encoder -> freq_feature [B, D]
[time_feature, freq_feature] -> concat [B, 2D]
-> dual-branch classifier
-> logits [B, num_classes]
-> classification_loss
```

## 6. STFT-ViT

Transform/collate：

```text
x [C, L]
-> optional train augmentation
-> infer sample_rate = L / window_seconds
-> STFTSpectrogram
   -> win_length = round(stft_window_seconds * sample_rate)
   -> hop_length = round(stft_stride_seconds * sample_rate)
   -> log1p(abs(stft))
   -> fixed time frames
   -> fixed-Hz band split by stft_band_edges_hz
-> pad_stft_collate
   -> stft_x [B, num_bands, C, max_band_bins, num_frames]
   -> stft_bin_mask [B, num_bands, max_band_bins]
   -> stft_band_mask [B, num_bands]
   -> stft_freqs [B, num_bands, max_band_bins]
```

预训练：

```text
stft_x/masks
-> STFT scale+jitter+bin-dropout view1
-> per-band ViT encoders
-> concat band CLS feature
-> stft_projector
-> z1 [B, projection_dim]

stft_x/masks
-> STFT scale+jitter+bin-dropout view2
-> per-band ViT encoders
-> concat band CLS feature
-> stft_projector
-> z2 [B, projection_dim]

NTXentLoss(z1, z2)
```

微调：

```text
stft_x/masks
-> per-band ViT encoders
-> per-band CLS tokens
-> concat [B, num_bands * stft_cls_tokens * D]
-> STFT classifier
-> logits [B, num_classes]
-> classification_loss
```

## 7. DDP

多卡训练时：

```text
--devices 0,1
-> main.py spawn 2 processes
-> each process uses one local CUDA device
-> DataLoader uses DistributedSampler
```

对比学习预训练：

```text
local z [local_B, projection_dim]
-> all_gather across ranks
-> global z [global_B, projection_dim]
-> NTXentLoss
```

微调评估：

```text
loss / correct / confusion matrix
-> all_reduce sum
-> global loss / accuracy / macro-F1
```

只有 rank 0 打印主要日志和保存 checkpoint。
