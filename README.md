# PHMFD

训练入口是 `main.py`。当前模型路径用于消融实验：

- `unifault`：原始时域基线。
- `time_only`：只使用当前时域分支。
- `freq_only`：只使用当前频域分支。
- `timefreq`：同时使用当前时域和频域分支，默认路径。
- `stft_vit`：将时序样本转换为固定物理时间 STFT 图，按固定 Hz 频带分带后独立送入 ViT。
- `TF-ProFM`：复现 BearingGearboxFM 论文主方法，使用随机局部频域 patch Transformer 和 ContrastCluster 预训练。
- `WDCNN` / `QCNN`：复现 `BearingGearboxFM-dev` 中的监督分类基线。
- `SimpleCNN`：用于输入处理消融的三层普通 Conv1d 监督基线。
- `SimpleTransformer`：线性 patch embedding、动态正弦位置编码、无 CLS
  mean pooling 的轻量监督 Transformer。
- `LSTM`：复现 `BearingGearboxFM-dev` 中的随机 patch LSTM 监督基线。
- `C-Transformer`：使用多层一维 CNN 生成时序 token，再由 Transformer
  编码的监督分类基线。
- `HSE`：沿时间和通道随机采样 patch，将信号与物理时间共同映射为 token，
  后接 UniFault Transformer。
- `short_window_adapted_fisher`：面向 0.1 秒窗口的 FISHER-style
  spectrogram Transformer；默认使用单通道 masked-MSE 预训练和冻结
  backbone 的 KNN 评估。它不是官方 FISHER 模型。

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
WDCNN / QCNN / SimpleCNN               -> configurable CNN input length/representation
LSTM                                   -> short samples resampled, long samples truncated to lstm_input_len=2048
C-Transformer                          -> short samples resampled, long samples truncated to c_transformer_input_len=2048
SimpleTransformer                     -> configurable time/global FFT/patch FFT input
HSE                                    -> original length + time mask; random HSE patches replace UniFault PatchEmbed
short_window_adapted_fisher            -> original length + time mask; model-side physical-time STFT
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
- `WDCNN/QCNN/SimpleCNN` 同样按通道独立提取特征，再对通道特征做 mean 融合。
- `LSTM` 对每个通道随机抽取局部 patch，独立编码后做 mean 融合。
- `C-Transformer` 对每个通道分别生成 CNN token 并编码，再做 mean 融合。
- `HSE` 的 tokenizer 在原始多通道样本上随机采样
  `[128 时间点, 3 通道]` patch；输入不重采样，并拼接物理时间值。
- `short_window_adapted_fisher` 预训练时把多通道样本展开为单通道样本，
  独立重建 masked spectrogram patch；下游时共享 encoder 分别处理各通道，
  再对有效通道 feature 做 mean 融合。
- 这样单通道预训练 checkpoint 的输入投影层可以迁移到多通道微调。

## 基本用法

推荐优先使用 `configs/` 下的 YAML 配置：

```bash
python main.py --config configs/experiments/single_runs/timefreq_default.yaml
python main.py --config configs/experiments/single_runs/unifault_default.yaml
python main.py --config configs/experiments/single_runs/tf_profm_default.yaml
python main.py --config configs/experiments/single_runs/wdcnn_default.yaml
python main.py --config configs/experiments/single_runs/qcnn_default.yaml
python main.py --config configs/experiments/single_runs/lstm_default.yaml
python main.py --config configs/experiments/single_runs/c_transformer_default.yaml
python main.py --config configs/experiments/single_runs/hse_default.yaml
python main.py --config configs/experiments/single_runs/fisher_default.yaml
python main.py --config configs/experiments/single_runs/fisher_official_default.yaml
python main.py --sweep_config configs/experiments/sweeps/wdcnn_qcnn_lstm_finetune_sweep.yaml
python main.py --sweep_config configs/experiments/sweeps/hse_pretrain_finetune_sweep.yaml
python main.py --sweep_config configs/experiments/sweeps/fisher_pretrain_finetune_sweep.yaml
python main.py --sweep_config configs/experiments/sweeps/timefreq_learned_fusion_1p.yaml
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

FISHER 默认配置使用 `stage: all`：先以单通道 masked spectrogram-patch MSE
完成预训练，然后自动加载同一次运行生成的 `best_pretrain.pt`，冻结 encoder，
使用 `train_1p` 作为 reference set 做 5-NN。虽然结果仍写在 `finetune/`
目录，但 KNN 阶段不会更新任何模型参数。

官方 FISHER 使用 `model_arch: FISHER` 和
`configs/experiments/single_runs/fisher_official_default.yaml`。它从 Hugging
Face checkpoint 直接加载 `jiangab/FISHER-tiny-0723`，在模型内按官方
25ms/10ms STFT 预处理
raw time series，并对 sub-band 特征做均值池化用于 KNN。首次运行需要官方
FISHER 的可选依赖，例如 `timm`、`einops`、`safetensors`，以及支持
`trust_remote_code` 的 `transformers`。
`fisher_size` 支持 `tiny`、`mini`、`small`，分别映射到官方 HF checkpoint。
`configs/experiments/sweeps/fisher_official_knn_sweep.yaml` 会运行三种尺寸在
seed 42/43/44 下的 KNN 测试。官方 FISHER 也支持 `finetune_method: train`
的监督微调；默认 `fisher_freeze_backbone: true` 只训练线性分类头，设为
`false` 时会端到端更新 FISHER backbone。

TimeFreq 监督微调支持两种分支融合：

```yaml
# 原有固定拼接，分类头学习联合映射
timefreq_fusion: concat

# 样本级 learned fusion
timefreq_fusion: learned_gate
```

`learned_gate` 对时域和频域 feature 分别使用可学习适配层，再由门控 MLP
生成两个 softmax 权重并加权求和。适配层初始化为恒等映射，门控初始化为
两路各 0.5。它依赖目标标签训练，因此只支持 `finetune_method: train`，
不用于 KNN。与 `timefreq_knn_1p.yaml` 对应的直接对比配置是
`timefreq_learned_fusion_1p.yaml`。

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
cli_args/cnn_baselines.py CNN baseline 专属参数
cli_args/lstm_baseline.py LSTM 专属参数
cli_args/c_transformer.py C-Transformer 专属参数
cli_args/hse.py           HSE 专属参数
cli_args/fisher.py        short-window adapted-FISHER 专属参数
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

timefreq fine-tuning:
  --timefreq_fusion {concat,learned_gate}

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

WDCNN/QCNN/SimpleCNN only:
  --cnn_baseline_input_len
  --cnn_baseline_embedding_dim
  --cnn_baseline_pool_bins
  --cnn_baseline_input_representation {time,global_fft,patch_fft}
  --cnn_patch_fft_bins_per_patch

LSTM only:
  --lstm_input_len
  --lstm_patch_len
  --lstm_num_patches
  --lstm_d_model
  --lstm_layers

C-Transformer only:
  --c_transformer_input_len
  --c_transformer_cnn_channels
  --c_transformer_kernel_sizes
  --c_transformer_strides
  --c_transformer_d_model
  --c_transformer_heads
  --c_transformer_layers

SimpleTransformer only:
  --simple_transformer_patch_size
  --simple_transformer_d_model
  --simple_transformer_heads
  --simple_transformer_layers
  --simple_transformer_ffn_multiplier

HSE only:
  --hse_patch_size_l
  --hse_patch_size_c
  --hse_num_patches

short-window adapted-FISHER only:
  --fisher_stft_window_seconds
  --fisher_stft_hop_seconds
  --fisher_freq_max_bins
  --fisher_target_time_frames
  --fisher_patch_freq_size
  --fisher_patch_time_size
  --fisher_embed_dim
  --fisher_depth
  --fisher_heads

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

input length preprocessing:
  --input_length_mode {auto,preserve,resample,truncate}
  --input_target_len
```

```text
--model_arch {unifault,time_only,freq_only,timefreq,stft_vit,TF-ProFM,WDCNN,QCNN,LSTM,C-Transformer,HSE,short_window_adapted_fisher}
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

预训练启用 `save_logs: true` 时，会在每个 run 的 `pretrain/` 下自动保存：

```text
batch_loss.csv             每个训练 batch 的 global step、epoch、loss、learning rate
epoch_loss.csv             每个 epoch 的 train loss 和 validation loss
pretrain_loss_curve.png    逐 step loss、滚动均值和 epoch validation loss 曲线
```

CSV 在每个 batch/epoch 完成后立即追加；曲线图在每次 validation 后刷新。
DDP 训练时，batch loss 先对所有 rank 求均值，再由主进程写入。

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
  unifault, time_only, freq_only, timefreq, stft_vit, HSE

mae:
  unifault, time_only, freq_only, stft_vit

contrastcluster:
  TF-ProFM

masked spectrogram-patch MSE (`pretrain_method: mae`):
  short_window_adapted_fisher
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
log/timefreq/<run_name>/
  args.yaml
  run_info.txt
  pretrain/
  finetune/
```

`--run_name` 或 sweep 中的 `name` 只作为短目录前缀；完整参数、数据集列表和
checkpoint 信息保存在 `args.yaml` 与 `run_info.txt`。共享配置默认使用
`fixed_run_name: true`；关闭时目录名才会追加短 hash。

## 预训练输入与目标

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

HSE:
  original random HSE patches <-> one scale+jitter augmented view

short_window_adapted_fisher:
  single-channel log-STFT patches -> random mask -> MSE reconstruction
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

### PU 1% 输入处理消融

下面的 sweep 使用轻量 `SimpleTransformer`，只运行 seed 42，并固定读取 PU 的
`train_1p.parquet`：

```bash
python main.py \
  --sweep_config configs/experiments/ablations/pu_1p_input_processing_tiny.yaml
```

它包含 9 个实验：

```text
输入长度:
  preserve       完整 0.1 s，即 PU 的 6400 个原始点
  resample       完整 0.1 s 线性重采样到 1024 点
  truncate       取前 1024 个原始点，即 64 kHz 下的 0.016 s

输入表示:
  time            原始时域序列
  global_fft      全局 FFT 的前 600 个非 DC bins
  patch_fft       16 个物理时间 patch，各取 32 个非 DC FFT bins
  stft            log-STFT -> 16×2 Conv2d patch tokens
```

四种表示均使用 SimpleTransformer。STFT 使用 10 ms Hann 窗、5 ms hop、
单个 `0-32 kHz` 频带和 `Conv2d(kernel=stride=(16,2))` tokenization。
截取条件的
`window_seconds` 设置为 `0.016`，记录其真实物理时长；模型的实际输入长度
在时域完整条件为 6400，其余条件为 1024。全局 FFT 的 600 个值和 patch FFT
的 512 个值会零填充到 1024。模型使用 64 点非重叠 patch、`d_model=64`、
2 层、4 heads、动态正弦位置编码和 mean pooling，不使用 CLS。所有条件参数量
固定；不同输入长度只改变 token 数。当前 YAML 只启用了完整 0.1 秒的
Global FFT 和 STFT 两项，其余实验保留为注释。

更多结构说明见：

- `docs/code_summary.md`：代码结构总览。
- `docs/time_frequency_branches.md`：`time_only/freq_only/timefreq` 的实现细节。
- `docs/timefreq_strategy_notes.md`：`timefreq` 方法策略、消融设计和论文写作思路。
- `docs/short_window_adapted_fisher.md`：adapted-FISHER 的 STFT token、
  masked-MSE 预训练、通道处理和 KNN 评估。
- `notebooks/visualize_timefreq.md`：特征聚类和频率归因可视化示例。
- `notebooks/visualize_pu_1p_raw_tsne.md`：不加载模型，直接比较 PU 1p
  九种输入处理的 t-SNE。
