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
unifault                               -> ResampleLength(unifault_resample_len)
time_only                              -> time_x, time_mask, y
freq_only + global_fft                 -> freq_x, freq_mask, y
freq_only + patch_fft / fft_patch_conv -> time_x, time_mask, y
timefreq + global_fft                  -> time_x, time_mask, freq_x, freq_mask, y
timefreq + patch_fft / fft_patch_conv  -> time_x, time_mask, y
stft_vit                               -> stft_x, stft_bin_mask, stft_band_mask, stft_freqs, y
TF-ProFM                               -> ResampleLength(tf_profm_input_len=2048)
```

通道处理遵循 UniFault 的预训练/微调思路：

- 预训练数据默认已经在预处理阶段把通道拆成独立单通道样本。
- 如果 `time_only/freq_only/timefreq` 的 contrastive 预训练输入仍是多通道，
  预训练 DataLoader 会在 collate 阶段把 `[B, C, ...]` 展开成
  `[sum(C_i), 1, ...]`，每个通道作为独立样本参与 contrastive loss，
  不做通道 mean 融合。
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

## 参数组织

`main.py` 只保留最常用、启动时最需要确认的入口参数：

```text
--config
--stage
--model_arch
--pretrain_data_dir
--finetune_data_dir
--pretrain_data_ids
--finetune_data_ids
```

其他参数按职责拆到 `cli_args/`，避免 `main.py` 过长：

```text
cli_args/data.py          数据归一化与增强
cli_args/model_arch.py    通用模型参数，并注册各架构子参数
cli_args/unifault.py      UniFault 专属参数
cli_args/time_frequency.py time_only/freq_only/timefreq 分支参数
cli_args/stft_vit.py      STFT-ViT 专属参数
cli_args/tf_profm.py      TF-ProFM 专属参数
cli_args/pretraining.py   预训练目标相关参数
cli_args/optimization.py  batch size、epoch、optimizer、scheduler
cli_args/runtime.py       checkpoint、输出、设备、DDP、precision、debug limit
```

新增参数时优先放到对应的 `cli_args/` 子文件里；只有运行入口级选择、
模型架构选择、数据路径和数据集 ID 这类需要一眼看到的参数放在 `main.py`。

## 关键参数

参数按适用范围命名：

```text
入口:
  --config
  --stage
  --model_arch
  --pretrain_data_dir
  --finetune_data_dir
  --pretrain_data_ids
  --finetune_data_ids

通用模型:
  --model_size
  --window_seconds
  --dropout

UniFault only:
  --unifault_resample_len
  --unifault_patch_size

time_only/timefreq:
  --time_frequency_embed_dim
  --time_frequency_heads
  --time_patch_seconds
  --time_transformer_layers

freq_only/timefreq:
  --time_frequency_embed_dim
  --time_frequency_heads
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
  --contrastive_diff_sr_negatives

time_fft_recon only:
  --time_fft_recon_bins

mae only:
  --mae_mask_ratio
  --mae_decoder_embed_dim
  --mae_decoder_depth
  --mae_decoder_heads

train data augmentation:
  --data_normalize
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
--time_frequency_embed_dim 0
--time_frequency_heads 0
--time_patch_seconds 0.005
--time_patch_aggregation {rbf,attention}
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
--pretrain_method {contrastive,mae,contrastcluster,time_fft_recon}
--time_fft_recon_bins 0
--mae_mask_ratio 0.5
--mae_decoder_embed_dim 128
--mae_decoder_depth 2
--mae_decoder_heads 4
--contrastive_projection_dim 64
--contrastive_temperature 0.07
--contrastive_diff_sr_negatives false
```

`--contrastive_projection_dim 0` 表示使用 `model_size` 对应的默认值。  
`--contrastive_diff_sr_negatives` 打开后，NT-Xent 用 `raw_len / window_seconds`
推断采样率，只把 batch 内采样率不同的样本作为负样本；默认关闭，保持标准
batch 内全负样本行为。该功能依赖 batch 中存在 `raw_len` metadata；多通道
contrastive 预训练时会按通道展开到 `[B*C]`。  
`--time_fft_recon_bins 0` 表示按训练集最大原始窗口长度推断完整 log1p(abs(rFFT) / length) magnitude 长度，并对短样本右侧 padding；设为正数时使用该固定长度对齐。  
`--freq_max_bins` 表示 `freq_only/timefreq` 保留前 N 个非 DC FFT bins；0Hz/DC
bin 总是丢弃。

## Parquet 读取优化

如果长期使用 parquet 数据，读取速度主要受 row group 随机访问和 DataLoader worker
数量影响。当前提供两个 parquet 专用参数：

```text
--parquet_num_workers
  parquet 文件使用的 DataLoader worker 数。默认 0 最省内存；如果 CPU/RAM 足够，
  可以尝试 2 或 4。

--parquet_cache_row_groups
  每个 dataset worker 缓存的 parquet row group 数。默认 2。训练集 shuffle 时，
  适当增大可以减少重复读取 row group，但会增加内存占用。
```

建议先从保守配置开始：

```bash
python main.py ... --parquet_num_workers 2 --parquet_cache_row_groups 2
```

如果内存充足、DataLoader 仍是瓶颈，再尝试：

```bash
python main.py ... --parquet_num_workers 4 --parquet_cache_row_groups 4
```

## 预训练方法

```text
contrastive:
  unifault, time_only, freq_only, timefreq, stft_vit

mae:
  unifault, time_only, freq_only, stft_vit

contrastcluster:
  TF-ProFM
```

`timefreq` 的预训练目标是同一样本时域/频域特征跨模态对齐，因此不支持
`--pretrain_method mae`；做 MAE 消融时使用 `time_only` 或 `freq_only`。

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

更多结构说明见：

- `docs/code_summary.md`：代码结构总览。
- `docs/time_frequency_branches.md`：`time_only/freq_only/timefreq` 的实现细节。
- `docs/timefreq_strategy_notes.md`：`timefreq` 方法策略、消融设计和论文写作思路。
