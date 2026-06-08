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
TF-ProFM                               -> short samples resampled, long samples truncated to tf_profm_input_len=2048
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

推荐优先使用 `configs/` 下的 YAML 配置：

```bash
python main.py --config configs/experiments/single_runs/timefreq_default.yaml
python main.py --config configs/experiments/single_runs/unifault_default.yaml
python main.py --config configs/experiments/single_runs/tf_profm_default.yaml
```

配置文件支持 `base_config` 继承。单次实验配置通常只需要写：

```yaml
base_config: ../../base_configs/base_timefreq.yaml
run_name: timefreq_default
```

通用 base config 默认使用固定运行目录，不追加 hash，并始终按数据集保存
fine-tuning 结果：

```yaml
fixed_run_name: true
finetune_dataset_subdirs: true
```

这两个选项适用于普通预训练、普通 fine-tuning 和 KNN。重复运行相同
`run_name` 或 sweep `name` 时会复用同一目录；同一数据集的同名结果文件
会被覆盖。

如果已有日志目录被手动重命名，使用 `output_run_dir` 显式指定完整目标
目录。它的优先级高于自动目录名和 `fixed_run_name`：

```yaml
experiments:
  - name: example
    overrides:
      output_run_dir: log/timefreq/my-renamed-run
```

也可以扫描现有日志目录，自动根据每个目录中的 `args.yaml` 生成普通
fine-tuning sweep。例如为 TF-ProFM 的已有预训练和 K-shot 日志补跑
`NEW_DATASET`：

```bash
python notebooks/generate_sweep_from_logs.py log/TF-ProFM \
  --output configs/experiments/sweeps/tf_profm_existing.yaml \
  --model_arch TF-ProFM \
  --finetune_data_ids NEW_DATASET

python main.py \
  --sweep_config configs/experiments/sweeps/tf_profm_existing.yaml
```

源日志可以是 `stage: all` 或 `stage: finetune`，生成结果始终覆盖为
`stage: finetune`。每个实验保留原 `finetune_method`，因此普通训练和
KNN 可以存在于同一份生成的 sweep 中；使用 `--finetune_method` 时才会
只筛选 `train` 或 `knn`。对于 `stage: all` 日志，生成器自动使用其
`pretrain/best_pretrain.pt`。可以通过 `--model_arch`、
`--source_stage`、`--finetune_shot` 和目录名称进一步筛选。

如果要一条命令顺序跑多个实验，使用 `--sweep_config`：

```bash
python main.py --sweep_config configs/experiments/sweeps/timefreq_sweep.yaml
```

Sweep YAML 可以同时使用手写实验和矩阵展开：

```yaml
base_config: ../single_runs/timefreq_default.yaml

experiments:
  - name: no_tail_stats
    overrides:
      freq_tail_stats: false

matrix:
  lr: [0.001, 0.002]
  freq_position_encoding: [harmonic_pope, additive_log_sincos]
```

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

不训练分类头、直接使用验证集作为 reference set 做 KNN 分类：

```bash
python main.py \
  --stage finetune \
  --finetune_method knn \
  --knn_neighbors 5 \
  --knn_feature_space backbone \
  --pretrained_path /path/to/best_pretrain.pt
```

KNN 默认使用完整 val split、余弦相似度和 5 个近邻，预测 test split。
结果保存在 `final_result.txt`，逐样本标签和预测保存在
`knn_predictions.csv`。
`--knn_feature_space projector` 可在支持的模型上使用预训练 projector 后的
特征；当前主要用于 TimeFreq。

使用 10-shot 训练集作为 reference set：

```bash
python main.py \
  --stage finetune \
  --finetune_method knn \
  --knn_reference_split train \
  --finetune_shot 10 \
  --pretrained_path /path/to/best_pretrain.pt
```

## 参数组织

`main.py` 只保留最常用、启动时最需要确认的入口参数：

```text
--config
--sweep_config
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
  --freq_tokenizer
  --freq_max_bins
  --freq_tail_stats
  --freq_position_encoding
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
  --time_self_contrast_weight
  --freq_self_contrast_weight

subset/debug:
  --pretrain_train_subset_ratio
  --pretrain_val_subset_ratio
  --finetune_val_subset_ratio
  --finetune_test_subset_ratio
  --limit_train_batches
  --limit_val_batches
  --limit_test_batches

time_fft_recon only:
  --time_fft_recon_bins

mae only:
  --mae_mask_ratio
  --mae_decoder_embed_dim
  --mae_decoder_depth
  --mae_decoder_heads

train data augmentation:
  --data_normalize
  --time_data_normalize
  --freq_fft_source_normalize
  --freq_data_normalize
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
--time_patch_seconds 0.00625
--time_patch_attention {lipm_mhsa,mha}
--freq_tokenizer {global_fft,patch_fft,fft_patch_conv}
--freq_max_bins 600
--freq_tail_stats true
--freq_position_encoding {harmonic_pope,additive_log_sincos,none}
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
--time_self_contrast_weight 1.0
--freq_self_contrast_weight 1.0
--pretrain_train_subset_ratio 1.0
--pretrain_val_subset_ratio 1.0
--finetune_val_subset_ratio 0.5
--finetune_test_subset_ratio 1.0
```

`--contrastive_projection_dim 0` 对非 TimeFreq 表示使用 `model_size`
对应的默认值。TimeFreq 不再从 `model_size` 推导任何分支维度或 projector
维度，必须通过 `time_frequency_embed_dim`、`time_frequency_heads` 和
`contrastive_projection_dim` 显式指定。
`--contrastive_diff_sr_negatives` 打开后，NT-Xent 用 `raw_len / window_seconds`
推断采样率，只把 batch 内采样率不同的样本作为负样本；默认关闭，保持标准
batch 内全负样本行为。该功能依赖 batch 中存在 `raw_len` metadata；多通道
contrastive 预训练时会按通道展开到 `[B*C]`。  
`--time_fft_recon_bins 0` 表示按训练集最大原始窗口长度推断完整
`abs(rFFT) / length` magnitude 长度，并对短样本右侧 padding；设为正数时使用该固定长度对齐。  
`--freq_max_bins` 表示 `freq_only/timefreq` 保留前 N 个非 DC FFT bins；0Hz/DC
bin 总是丢弃。
`--freq_tail_stats` 打开后，`timefreq + global_fft` 会把被 `freq_max_bins`
截断掉的高频 bins 统计成 `[tail_ratio, mean, std, max, rms]`，通过带
LayerNorm 的 gated residual 加到频域 feature；该统计不参与频域分支自身对比。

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

## 配置与日志目录

配置目录约定：

```text
configs/base_configs/              共享基础配置
configs/experiments/single_runs/   单次正常实验
configs/experiments/sweeps/        多实验 sweep
configs/experiments/ablations/     消融实验配置
```

多卡 YAML 中 `devices` 要写成字符串：

```yaml
devices: "0,1,2,3"
```

不要写成 list，因为代码按逗号分隔字符串解析。

日志默认写到 `log`，并按模型架构分组：

```text
log/timefreq/<run_name>-<hash>/
  args.yaml
  run_info.txt
  pretrain/
  finetune/
```

`--run_name` 或 sweep 中的 `name` 只作为短目录前缀；完整参数、数据集列表和
checkpoint 信息保存在 `args.yaml` 与 `run_info.txt`。

## 预训练正样本

```text
time_only:
  time augment view1 <-> time augment view2

freq_only:
  freq augment view1 <-> freq augment view2

timefreq:
  same-sample time feature <-> freq feature
  plus optional time-shift self contrast and frequency-scale self contrast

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

指定 K-shot 微调时，使用 `--finetune_shot K`，训练集将只读取
`train_Kshot.h5` 或 `train_Kshot.parquet`，不会回退到 `train_1p`：

```bash
python main.py \
  --stage finetune \
  --finetune_data_ids PU \
  --finetune_shot 5
```

上面的命令读取 `data/Finetuning/PU/train_5shot.parquet`（或 `.h5`）。
不传该参数或设置为 `0` 时，保持原有的 `train_1p`、`train` 查找顺序。

更多结构说明见：

- `docs/code_summary.md`：代码结构总览。
- `docs/time_frequency_branches.md`：`time_only/freq_only/timefreq` 的实现细节。
- `docs/timefreq_strategy_notes.md`：`timefreq` 方法策略、消融设计和论文写作思路。
