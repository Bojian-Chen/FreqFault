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

通道策略：

```text
pretrain:
  通道已在数据预处理阶段拆成独立单通道样本

finetune:
  多通道样本 [B, C, ...]
  -> 展开成 [B*C, 1, ...]
  -> 每个通道独立进同一个模型
  -> 通道 feature mean 融合成 [B, D]
```

该策略用于 `time_only/freq_only/timefreq/stft_vit`。`unifault` 本身已经按
通道独立 patch，再对 token 做 pooling。

微调使用监督交叉熵分类。

## 2. UniFault

```text
x [C, L]
-> optional train augmentation
-> ResampleLength(unifault_resample_len)
-> normalization
-> default collate
-> batch x [B, C, unifault_resample_len]
```

预训练：

```text
contrastive:
  original UniFault cl_pretrain path

mae:
  original UniFault patch MAE
```

微调：

```text
x -> UniFault backbone -> classifier -> classification_loss
```

## 3. TF-ProFM

Transform/collate：

```text
x [C, L]
-> optional train augmentation
-> ResampleLength(tf_profm_input_len=2048)
-> normalization
-> default collate
-> batch x [B, C, 2048]
```

预训练：

```text
x
-> view 1: time shift by tf_profm_time_shift
-> view 2: additive Gaussian noise
-> random local FFT patches [B, C, tf_profm_num_patches, tf_profm_patch_len]
-> per-channel Transformer encoder
-> channel mean feature [B, tf_profm_feature_dim]
-> instance head [B, tf_profm_instance_dim]
-> cluster head [B, tf_profm_cluster_dim]
-> ContrastClusterLoss = instance-level contrast + cluster-level contrast + cluster entropy regularization
```

微调：

```text
x -> TF-ProFM feature -> classifier -> classification_loss
```

## 4. Time Only (`model/time_only.py`)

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
contrastive:
time_x/time_mask
-> masked time shift view
-> ContinuousTimeTokenizer
   -> patch 内 --time_patch_aggregation {rbf,attention}
-> time encoder
-> time_projector
-> z1 [B, contrastive_projection_dim]

time_x/time_mask
-> masked scale+jitter view
-> ContinuousTimeTokenizer
   -> patch 内 --time_patch_aggregation {rbf,attention}
-> time encoder
-> time_projector
-> z2 [B, contrastive_projection_dim]

NTXentLoss(z1, z2)

mae:
time_x/time_mask
-> ContinuousTimeTokenizer
   -> patch 内 --time_patch_aggregation {rbf,attention}
-> random mask valid time patch tokens
-> time_encoder visible tokens
-> MAE decoder
-> reconstruct masked aggregated time tokens
```

微调：

```text
time_x/time_mask
-> ContinuousTimeTokenizer
   -> patch 内 --time_patch_aggregation {rbf,attention}
-> time encoder
-> time_feature [B, D]
-> single-branch classifier
-> logits [B, num_classes]
-> classification_loss
```

## 5. Freq Only (`model/freq_only.py`)

### 5.1 global_fft

Transform/collate：

```text
x [C, L]
-> optional train augmentation
-> normalization
-> FFTMagnitude = log1p(abs(rfft(x)) / L)
-> pad_frequency_collate
-> drop 0Hz/DC bin
-> keep first freq_max_bins non-DC bins
-> freq_x [B, C, freq_max_bins]
-> freq_mask [B, freq_max_bins]
```

预训练：

```text
contrastive:
freq_x/freq_mask
-> frequency scale + bin dropout view1
-> freq encoder
-> freq_projector
-> z1 [B, contrastive_projection_dim]

freq_x/freq_mask
-> frequency scale + bin dropout view2
-> freq encoder
-> freq_projector
-> z2 [B, contrastive_projection_dim]

NTXentLoss(z1, z2)

mae:
freq_x/freq_mask
-> FrequencyBinTokenizer
-> random mask valid non-DC FFT bin tokens
-> freq_encoder visible tokens
-> MAE decoder
-> reconstruct masked raw channel amplitudes [C]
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

### 5.2 patch_fft / fft_patch_conv

这两个 tokenizer 不在 DataLoader 中预先生成 `freq_x`。它们走时域 batch，
频域 token 在 `FrequencyOnlyBackbone` 内部由 `time_x/time_mask` 生成。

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
contrastive:
time_x/time_mask
-> masked time shift view1
-> model-side FFT tokenizer
   patch_fft:
     local physical-time rFFT patches
   fft_patch_conv:
     global rFFT -> fixed-bin Conv1d patches
-> freq encoder
-> freq_projector
-> z1 [B, contrastive_projection_dim]

time_x/time_mask
-> masked scale+jitter view2
-> same model-side FFT tokenizer
-> freq encoder
-> freq_projector
-> z2 [B, contrastive_projection_dim]

NTXentLoss(z1, z2)
```

微调：

```text
time_x/time_mask
-> model-side FFT tokenizer
-> freq encoder
-> freq_feature [B, D]
-> single-branch classifier
-> logits [B, num_classes]
-> classification_loss
```

`freq_only + patch_fft` 当前不支持 MAE；`freq_only + fft_patch_conv`
可走频域 patch MAE。

## 6. TimeFreq (`model/timefreq.py`)

### 6.1 global_fft

Transform/collate：

```text
x [C, L]
-> optional train augmentation
-> normalization
-> TimeFrequencyPair
   -> time_x [C, L]
   -> freq_x [C, F] = log1p(abs(rfft(time_x)) / L)
-> pad_timefreq_collate
   -> time_x [B, C, max_L]
   -> time_mask [B, max_L]
   -> drop 0Hz/DC bin
   -> freq_x [B, C, freq_max_bins]
   -> freq_mask [B, freq_max_bins]
```

预训练：

```text
contrastive only:
time_x/time_mask
-> ContinuousTimeTokenizer
   -> patch 内 --time_patch_aggregation {rbf,attention}
-> time encoder
-> time_feature [B, D]
-> time_projector
-> z_time [B, contrastive_projection_dim]

freq_x/freq_mask
-> FrequencyBinTokenizer
   -> true log-Hz positional encoding
-> freq encoder
-> freq_feature [B, D]
-> freq_projector
-> z_freq [B, contrastive_projection_dim]

NTXentLoss(z_time, z_freq)
```

同一样本的时域/频域表示是正样本，batch 内其他样本是负样本。
`timefreq` 不支持 `--pretrain_method mae`。

微调：

```text
time_x/time_mask -> time encoder -> time_feature [B, D]
freq_x/freq_mask -> freq encoder -> freq_feature [B, D]
[time_feature, freq_feature] -> concat [B, 2D]
-> dual-branch classifier
-> logits [B, num_classes]
-> classification_loss
```

### 6.2 patch_fft / fft_patch_conv

这两个 tokenizer 让 `timefreq` 两个分支都从同一个 `time_x/time_mask`
出发。时域分支做 patch-by-time；频域分支在模型内部计算局部或全局 FFT token。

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
contrastive only:
time_x/time_mask
-> ContinuousTimeTokenizer
-> time encoder
-> time_feature [B, D]
-> time_projector
-> z_time [B, contrastive_projection_dim]

time_x/time_mask
-> model-side FFT tokenizer
   patch_fft:
     split by physical-time patches
     local log1p(abs(rFFT) / patch_len) magnitude
     query attention over local frequency bins
   fft_patch_conv:
     global log1p(abs(rFFT) / valid_len) magnitude
     fixed-bin frequency patches
     Conv1d patch projection
-> freq encoder
-> freq_feature [B, D]
-> freq_projector
-> z_freq [B, contrastive_projection_dim]

NTXentLoss(z_time, z_freq)
```

微调：

```text
time_x/time_mask -> time encoder -> time_feature [B, D]
time_x/time_mask -> model-side FFT tokenizer -> freq encoder -> freq_feature [B, D]
[time_feature, freq_feature] -> concat [B, 2D]
-> dual-branch classifier
-> logits [B, num_classes]
-> classification_loss
```

## 7. STFT-ViT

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
contrastive:
stft_x/masks
-> STFT scale+jitter+bin-dropout view1
-> per-band ViT encoders
-> concat band CLS feature
-> stft_projector
-> z1 [B, contrastive_projection_dim]

stft_x/masks
-> STFT scale+jitter+bin-dropout view2
-> per-band ViT encoders
-> concat band CLS feature
-> stft_projector
-> z2 [B, contrastive_projection_dim]

NTXentLoss(z1, z2)

mae:
stft_x/masks
-> per-band STFT patches
-> random mask valid patches in valid bands
-> per-band ViT encoder visible patches
-> MAE decoder
-> reconstruct masked log-STFT patches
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

## 8. DDP

多卡训练时：

```text
--devices 0,1
-> main.py spawn 2 processes
-> each process uses one local CUDA device
-> DataLoader uses DistributedSampler
```

对比学习预训练：

```text
local z [local_B, contrastive_projection_dim]
-> all_gather across ranks
-> global z [global_B, contrastive_projection_dim]
-> NTXentLoss
```

微调评估：

```text
loss / correct / confusion matrix
-> all_reduce sum
-> global loss / accuracy / macro-F1
```

只有 rank 0 打印主要日志和保存 checkpoint。
