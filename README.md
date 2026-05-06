# PHMFD

训练入口是 `main.py`。当前模型路径用于消融实验：

- `unifault`：原始时域基线。
- `time_only`：只使用当前时域分支。
- `freq_only`：只使用当前频域分支。
- `timefreq`：同时使用当前时域和频域分支，默认路径。
- `stft_vit`：将时序样本转换为固定物理时间 STFT 图，按固定 Hz 频带分带后独立送入 ViT。
- `TF-ProFM`：复现 BearingGearboxFM 论文主方法，使用随机局部频域 patch Transformer 和 ContrastCluster 预训练。

`model_arch` 会自动选择内部数据流，不需要手动设置输入域：

```text
unifault  -> ResampleLength(unifault_resample_len)
time_only -> time_x, time_mask, y
freq_only -> freq_x, freq_mask, y
timefreq  -> time_x, time_mask, y；模型内部切局部时间 patch 并逐 patch FFT
stft_vit  -> stft_x, stft_bin_mask, stft_band_mask, stft_freqs, y
TF-ProFM  -> ResampleLength(tf_profm_input_len=2048)
```

通道处理遵循 UniFault 的预训练/微调思路：

- 预训练数据默认已经在预处理阶段把通道拆成独立单通道样本。
- 微调遇到多通道样本时，`time_only/freq_only/timefreq/stft_vit` 会把
  `[B, C, ...]` 展开成 `[B*C, 1, ...]`，每个通道独立进入同一个单通道
  encoder，然后把同一样本的 `C` 个通道特征做 mean 融合。
- 这样单通道预训练 checkpoint 的输入投影层可以迁移到多通道微调。

## 基本用法

```bash
python main.py \
  --stage all \
  --model_arch timefreq \
  --pretrain_data_dir data/Pretraining \
  --finetune_data_dir data/Finetuning \
  --pretrain_data_ids PU XJTU \
  --finetune_data_ids FEMTO
```

只跑时域或频域消融时替换：

```bash
--model_arch time_only
--model_arch freq_only
--model_arch stft_vit
```

多卡训练可以直接用 `--devices` 控制，`--pretrain_batch_size` 和
`--finetune_batch_size` 按全局 batch size 理解，代码会自动拆到每张卡。
例如使用 GPU 0 和 1：

```bash
python main.py \
  --stage all \
  --model_arch time_only \
  --devices 0,1 \
  --pretrain_batch_size 512 \
  --finetune_batch_size 128 \
  --eval_batch_size 512
```

TF-ProFM baseline 使用完整 instance + cluster 双层对比预训练：

```bash
python main.py \
  --stage all \
  --model_arch TF-ProFM \
  --pretrain_method contrastcluster
```

单卡指定 GPU 1：

```bash
python main.py --model_arch time_only --devices 1
```

## 关键参数

参数按适用范围命名：

```text
通用:
  --model_arch
  --model_size
  --window_seconds
  --dropout

UniFault only:
  --unifault_resample_len
  --unifault_patch_size

time_only:
  --time_patch_seconds
  --time_transformer_layers

timefreq:
  --timefreq_patch_seconds
  --timefreq_patch_stride_seconds
  --timefreq_freq_max_hz
  --timefreq_freq_bins
  --time_patch_aggregation
  --time_transformer_layers
  --freq_transformer_layers

freq_only:
  --freq_max_bins
  --freq_transformer_layers

freq_only/stft_vit contrastive augmentation:
  --freq_bin_dropout

stft_vit only:
  --stft_window_seconds
  --stft_stride_seconds
  --stft_band_edges_hz
  --stft_patch_freq_bins
  --stft_patch_time_frames
  --stft_cls_tokens
  --stft_transformer_layers

TF-ProFM only:
  --tf_profm_input_len
  --tf_profm_patch_len
  --tf_profm_num_patches
  --tf_profm_d_model
  --tf_profm_layers
  --tf_profm_heads
  --tf_profm_feature_dim

contrastive only:
  --contrastive_projection_dim
  --contrastive_temperature

mae only:
  --mae_mask_ratio
  --mae_decoder_embed_dim
  --mae_decoder_depth
  --mae_decoder_heads

train data augmentation:
  --augment_methods
  --augment_jitter_std
  --augment_scale_std
  --augment_shift_ratio
  --augment_probability
```

```text
--model_arch {unifault,time_only,freq_only,timefreq,stft_vit,TF-ProFM}
--model_size {tiny,small,base}
--window_seconds 0.1
--unifault_resample_len 1024
--unifault_patch_size 64
--time_patch_seconds 0.005
--time_patch_aggregation {rbf,attention}
--timefreq_patch_seconds 0.02
--timefreq_patch_stride_seconds 0.01
--timefreq_freq_max_hz 6000
--timefreq_freq_bins 120
--freq_max_bins 600
--freq_bin_dropout 0.05
--time_transformer_layers 4
--freq_transformer_layers 4
--stft_window_seconds 0.01
--stft_stride_seconds 0.005
--stft_band_edges_hz "0,1000,2000,4000,8000,12000"
--stft_patch_freq_bins 4
--stft_patch_time_frames 2
--stft_cls_tokens 1
--stft_transformer_layers 4
--pretrain_method {contrastive,mae,contrastcluster}
--mae_mask_ratio 0.5
--mae_decoder_embed_dim 128
--mae_decoder_depth 2
--mae_decoder_heads 4
--contrastive_projection_dim 64
--contrastive_temperature 0.07
```

`--contrastive_projection_dim 0` 表示使用 `model_size` 对应的默认值。  
`--freq_max_bins` 只用于 `freq_only`，表示保留前 N 个非 DC FFT bins；0Hz/DC
bin 总是丢弃。

`timefreq` 保留局部时频 patch 设计：默认对 `0.1s` 样本按 `0.02s` 长度、
`0.01s` stride 切出 9 个重叠时间 patch；每个 patch 内部做 FFT，丢弃 0Hz/DC，
按真实 Hz 的 log 位置编码保留到 `6000Hz`，固定为 120 个频率 bin，不足部分补零并
mask。预训练时不再做 patch-level loss，而是分别池化全部局部时间/频率 patch token，
用样本级时域特征和样本级频域特征做 NT-Xent 对齐。

## 预训练方法

```text
contrastive:
  unifault, time_only, freq_only, timefreq, stft_vit

mae:
  unifault, time_only, freq_only, stft_vit

contrastcluster:
  TF-ProFM
```

`timefreq` 的预训练目标是同一样本时域/局部 FFT 频域特征跨模态对齐，因此不支持
`--pretrain_method mae`；做 MAE 消融时使用 `time_only` 或 `freq_only`。

## 异常检测微调

M01/M02/M03 这类二值异常检测数据可以不做监督二分类，而使用常规异常检测：

```bash
python main.py \
  --stage finetune \
  --model_arch time_only \
  --finetune_data_ids M01 \
  --finetune_task anomaly_detection \
  --ad_scorer knn \
  --ad_knn_k 1 \
  --ad_normal_label 0 \
  --ad_threshold best_f1
```

该路径不训练分类头；它会提取 train split 中 `y == ad_normal_label` 的正常特征，
然后在 val/test 上用 frozen feature scorer 计算 anomaly score。默认
`--ad_scorer knn --ad_knn_k 1` 使用最近正常样本距离；也可以设为
`--ad_scorer mahalanobis` 拟合单高斯正常分布。
如果希望 encoder 参与训练，可以使用 `--ad_scorer svdd`，它只用正常样本
做 one-class center loss 微调，最后用到中心的距离作为 anomaly score。
`--ad_threshold best_f1` 使用 val 标签选择阈值；`--ad_threshold quantile`
使用 train normal score 的 `--ad_quantile` 分位数作为阈值。

## 预训练正样本

```text
time_only:
  time augment view1 <-> time augment view2

freq_only:
  freq augment view1 <-> freq augment view2

timefreq:
  same-sample time feature <-> freq feature

stft_vit:
  stft augment view1 <-> stft augment view2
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

更多结构说明见 `docs/code_summary.md`。
