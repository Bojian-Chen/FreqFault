# PHMFD Code Summary

本文档记录当前版本的代码结构、模型路径、数据流、训练逻辑和运行参数。

## 1. 入口

训练入口是 `main.py`：

```text
parse_args()
-> launch_or_run(args)
-> trainer.trainer.run(args)
```

`launch_or_run()` 支持两种运行方式：

```text
不传 --devices      -> 普通单进程训练
--devices 1         -> 单卡，使用物理 GPU 1
--devices 0,1       -> 单机多卡 DDP，自动 spawn 两个进程
torchrun 启动        -> 兼容外部 torchrun 的 DDP 环境变量
```

多卡时 `--pretrain_batch_size`、`--finetune_batch_size`、`--eval_batch_size`
都按全局 batch size 理解，代码会按 `world_size` 自动拆到每张卡。

## 2. 模型架构

当前 `--model_arch` 支持：

```text
unifault  -> 原始 UniFault 时域基线
time_only -> TPFFT 当前时域分支
freq_only -> TPFFT 当前频域分支
timefreq  -> TPFFT 时域 + 频域双分支
stft_vit  -> STFT 分带 ViT 分支
TF-ProFM  -> BearingGearboxFM 随机频域 patch + ContrastCluster
WDCNN     -> 监督一维 CNN baseline
QCNN      -> 监督 QCNN baseline
SimpleCNN -> 三层普通 Conv1d 输入处理消融 baseline
SimpleTransformer -> 线性 patch embedding + 无 CLS Transformer baseline
LSTM      -> 随机局部 patch LSTM baseline
C-Transformer -> 多层 CNN tokenizer + 无 CLS Transformer baseline
HSE       -> 随机物理时间/通道 patch tokenizer + UniFault Transformer
short_window_adapted_fisher
          -> 短窗口 log-STFT patch Transformer
```

模型由 `model/factory.py` 创建：

```text
time_only -> model/time_only.py::TimeOnlyBackbone
             model/time_only.py::TimeFFTReconstructionBackbone

freq_only -> model/freq_only.py::FrequencyOnlyBackbone

timefreq  -> model/timefreq.py::TimeFrequencyBackbone

stft_vit  -> STFTViTBackbone
unifault  -> Transformer_bkbone / MaskedAutoencoderTimeSeries
TF-ProFM  -> TFProFMBackbone
WDCNN     -> WDCNNBackbone
QCNN      -> QCNNBackbone
SimpleCNN -> SimpleCNNBackbone
SimpleTransformer -> SimpleTransformerBackbone
LSTM      -> LSTMBaselineBackbone
C-Transformer -> CTransformerBackbone
HSE       -> HSEBackbone
short_window_adapted_fisher
          -> ShortWindowAdaptedFISHER
          -> MaskedShortWindowAdaptedFISHER (pretrain_method=mae)
```

共享实现拆分为：

```text
model/time_frequency_tokenizers.py:
  ContinuousTimeTokenizer
  FrequencyBinTokenizer
  PatchFFTTokenizer
  FFTPatchConvTokenizer

model/time_frequency_common.py:
  Transformer encoder 构造
  masked pooling
  通道展开/通道 mean
  contrastive augmentation helpers

model/time_frequency.py:
  兼容旧 import 的 re-export 层，不再承载 backbone 实现
```

MoE 路径已经废弃，不再作为有效 `model_arch` 暴露。

## 3. 数据路由

用户不需要设置 `input_domain`。`configure_model_arch()` 会按 `model_arch`
和 `freq_tokenizer` 自动设置内部数据流：

```text
unifault                                  -> input_domain=time
time_only                                 -> input_domain=time_masked
freq_only + global_fft                    -> input_domain=fft_mag
freq_only + patch_fft / fft_patch_conv    -> input_domain=time_masked
timefreq + global_fft                     -> input_domain=timefreq
timefreq + patch_fft / fft_patch_conv     -> input_domain=time_masked
stft_vit                                  -> input_domain=stft
TF-ProFM                                  -> input_domain=time
WDCNN/QCNN/SimpleCNN + time               -> input_domain=time
WDCNN/QCNN/SimpleCNN + global_fft         -> input_domain=fft_mag
WDCNN/QCNN/SimpleCNN + patch_fft          -> input_domain=patch_fft_mag
LSTM/C-Transformer                        -> input_domain=time
SimpleTransformer + time                  -> input_domain=time
SimpleTransformer + global_fft            -> input_domain=fft_mag
SimpleTransformer + patch_fft             -> input_domain=patch_fft_mag
SimpleTransformer + stft                  -> input_domain=stft
HSE                                       -> input_domain=time_masked
short_window_adapted_fisher                -> input_domain=time_masked
```

原始点数处理由 `input_length_mode` 控制，并在 FFT、local FFT tokenizer
或 STFT 之前执行：

```text
auto      -> 保留各架构原有行为
preserve  -> 保留全部原始点
resample  -> 线性插值到 input_target_len
truncate  -> 保留前 input_target_len 个原始点
```

显式 `resample/truncate` 时必须设置正的 `input_target_len`。如果 truncate
改变了样本实际物理时长，调用方还必须同步修改 `window_seconds`，否则 FFT
频率坐标和 STFT 采样率会被错误推断。

PU 1% 输入处理消融见
`configs/experiments/ablations/pu_1p_input_processing_tiny.yaml`。该 sweep
固定 seed 42 和 SimpleTransformer，比较完整 6400 点、完整 0.1 秒重采样到
1024 点以及
前 1024 个原始点三种输入处理。模型支持时域、全局 FFT、patch 后 FFT 和
Conv2d-tokenized STFT；当前 YAML 启用完整 0.1 秒的 Global FFT 与 STFT。
动态正弦位置编码使不同 token 数共享同一组参数。

对应 transform/collate：

```text
unifault:
  ToChannelFirst
  -> ResampleLength(unifault_resample_len)
  -> normalization
  -> default collate

time_only (`model/time_only.py`):
  ToChannelFirst
  -> optional train augmentation
  -> normalization
  -> pad_time_collate
  -> time_x/time_mask/y

freq_only + global_fft (`model/freq_only.py`):
  ToChannelFirst
  -> optional train augmentation
  -> normalization
  -> FFTMagnitude
  -> pad_frequency_collate
  -> drop DC bin
  -> keep first freq_max_bins non-DC bins
  -> freq_x/freq_mask/y

freq_only + patch_fft/fft_patch_conv (`model/freq_only.py`):
  ToChannelFirst
  -> optional train augmentation
  -> normalization
  -> pad_time_collate
  -> model-side FFT tokenizer reads time_x/time_mask

timefreq + global_fft (`model/timefreq.py`):
  ToChannelFirst
  -> optional train augmentation
  -> normalization
  -> TimeFrequencyPair
     -> time_x
     -> freq_x = abs(rfft(time_x)) / L
  -> pad_timefreq_collate
  -> drop DC bin
  -> keep first freq_max_bins non-DC bins
  -> time_x/time_mask/freq_x/freq_mask/y

timefreq + patch_fft/fft_patch_conv (`model/timefreq.py`):
  ToChannelFirst
  -> optional train augmentation
  -> normalization
  -> pad_time_collate
  -> both branches read time_x/time_mask
  -> frequency branch computes model-side FFT tokens

stft_vit:
  ToChannelFirst
  -> optional train augmentation
  -> STFTSpectrogram
  -> pad_stft_collate
  -> stft_x/stft_bin_mask/stft_band_mask/stft_freqs/y

TF-ProFM/WDCNN/QCNN/LSTM/C-Transformer:
  ToChannelFirst
  -> normalization
  -> short samples resampled and long samples truncated to model input length
  -> fixed-length collate

HSE:
  ToChannelFirst
  -> normalization
  -> no resampling
  -> pad_time_collate
  -> model randomly samples a fixed number of physical-time/channel patches

short_window_adapted_fisher:
  ToChannelFirst
  -> normalization
  -> no resampling
  -> pad_time_collate
  -> model infers sampling rate from raw_len/window_seconds
  -> model-side physical-time STFT
```

mask 语义统一为：

```text
True  = 原始有效数据
False = padding
```

## 4. 通道处理策略

当前实现按原始 UniFault 的迁移思路处理通道：

```text
pretrain:
  预处理阶段已将每个通道拆成独立单通道样本
  -> 模型内部按 num_channels=1 构建输入投影/patch 投影

finetune:
  多通道样本 [B, C, ...]
  -> 展开为 [B*C, 1, ...]
  -> 每个通道独立通过同一个 encoder
  -> reshape 为 [B, C, D]
  -> mean over channels
  -> 样本级 feature [B, D]
```

`timefreq` 会分别对时域和频域分支执行上述通道 mean，再拼接
`[time_feature, freq_feature]`。`stft_vit` 在 STFT 图上同样按通道展开后
独立编码，再对通道 feature mean 融合。

其他 baseline 的通道处理：

```text
WDCNN/QCNN/C-Transformer:
  per-channel shared encoder -> channel mean

LSTM:
  per-channel random local patches -> shared LSTM -> channel mean

HSE:
  tokenizer directly samples up to hse_patch_size_c physical channels
  and concatenates physical time values

short_window_adapted_fisher pretrain:
  collate expands [B, C, L] -> [sum(C_i), 1, L]

short_window_adapted_fisher downstream:
  shared spectrogram encoder per channel -> valid-channel mean
```

因此，单通道预训练 checkpoint 加载到多通道微调模型时，输入投影层 shape
保持一致，可以匹配加载；分类头仍按微调类别重新初始化。

## 5. 时域分支

时域分支由 `ContinuousTimeTokenizer` 和 `time_encoder` 组成。

token 数由真实物理窗口决定：

```text
num_time_tokens = ceil(window_seconds / time_patch_seconds)
```

每个样本根据 `time_mask` 得到真实长度：

```text
valid_len = time_mask.sum()
dt = window_seconds / valid_len
```

然后按真实物理时间比例切成固定数量 patch。patch 内流程：

```text
patch samples [segment_len, C]
-> reshape channel samples to [B*C, 1, segment_len]
-> normalize patch-local time values to about [0, 1]
-> patch 内聚合:
   --time_patch_attention lipm_mhsa : emb_token + IrregularRoPE Q/K + masked self-attention
   --time_patch_attention mha       : manual learnable-query multi-head attention
-> per-channel patch token [D]
```

patch token 再加序列位置编码，进入时域 Transformer：

```text
time_tokens [B, T, D]
-> time_encoder
-> mean over fixed T
-> channel mean
-> time_feature [B, D]
```

注意：时域 tokenizer 会构造点级中间张量，例如 `[B * T, patch_points, D]`。
因此 `time_only` 预训练显存主要由时域 tokenizer 和两路增强 view 决定。

## 6. 频域分支

频域分支由 `freq_tokenizer` 和 `freq_encoder` 组成，当前支持三种 tokenizer：
`global_fft`、`patch_fft`、`fft_patch_conv`。

频域输入在 collate 阶段先丢弃 0Hz/DC bin，并截断：

```text
freq_x [B, C, F]
F = freq_max_bins，或 freq_max_bins=0 时保留 batch 内全部非 DC bins
```

`global_fft` 每个 FFT bin 作为一个 token：

```text
freq_x [B, C, F]
-> reshape channel samples to [B*C, 1, F]
-> transpose [B*C, F, 1]
-> Linear(1 -> D)
-> default: log-frequency sin/cos position encoding
   or: harmonic_pope Q/K RoPE + harmonic-aware attention bias
-> freq_encoder
-> masked mean
-> channel mean
-> freq_feature [B, D]
```

`patch_fft` 使用模型内时域输入，按物理时间 patch 做局部 FFT，再通过
learnable query attention 聚合每个时间 patch 内的频率 bin token。

`fft_patch_conv` 使用模型内时域输入做全局 FFT：

```text
time_x/time_mask
-> abs(rFFT(valid time_x)) / valid_len
-> drop DC, keep first freq_max_bins non-DC bins
-> pad to multiple of freq_patch_size
-> concatenate [magnitude, log-frequency coordinate]
-> Conv1d(2 -> D, kernel_size=freq_patch_size, stride=freq_patch_size)
-> freq patch tokens [B*C, num_freq_patches, D]
-> freq_encoder
-> masked mean
-> channel mean
-> freq_feature [B, D]
```

频域 attention 的显存主要随 `B * heads * F * F` 增长，因此
`global_fft` 的 `--freq_max_bins` 是控制频域显存的重要参数。
`fft_patch_conv` 的 Transformer token 数约为
`ceil(freq_max_bins / freq_patch_size)`。

## 7. 预训练

`--pretrain_method` 控制预训练目标：

```text
contrastive: unifault/time_only/freq_only/timefreq/stft_vit/HSE
mae:         unifault/time_only/freq_only/stft_vit/short_window_adapted_fisher
contrastcluster: TF-ProFM
```

`timefreq` 保持跨模态 contrastive 预训练，不支持 MAE。选择
`--model_arch timefreq --pretrain_method mae` 会直接报错。

`time_only`：

```text
time_x -> time augmentation view1 -> time_feature -> time_projector -> z1
time_x -> time augmentation view2 -> time_feature -> time_projector -> z2
NTXentLoss(z1, z2)
```

`freq_only`：

```text
global_fft:
  freq_x -> frequency augmentation view1 -> freq_feature -> freq_projector -> z1
  freq_x -> frequency augmentation view2 -> freq_feature -> freq_projector -> z2

patch_fft / fft_patch_conv:
  time_x -> masked time shift view1 -> model-side FFT tokenizer -> freq_feature -> freq_projector -> z1
  time_x -> masked scale+jitter view2 -> model-side FFT tokenizer -> freq_feature -> freq_projector -> z2

NTXentLoss(z1, z2)
```

`timefreq`：

```text
global_fft:
  time_x -> time_feature -> time_projector -> z_time
  freq_x -> freq_feature -> freq_projector -> z_freq

patch_fft / fft_patch_conv:
  time_x -> time_feature -> time_projector -> z_time
  time_x -> model-side FFT tokenizer -> freq_feature -> freq_projector -> z_freq

NTXentLoss(z_time, z_freq)
```

`stft_vit`：

```text
stft_x -> STFT augmentation view1 -> band CLS feature -> stft_projector -> z1
stft_x -> STFT augmentation view2 -> band CLS feature -> stft_projector -> z2
NTXentLoss(z1, z2)
```

`HSE`：

```text
original signal -> random physical-time/channel patches -> z1
scale+jitter signal -> independently sampled HSE patches -> z2
NTXentLoss(z1, z2)
```

MAE 路径：

```text
unifault:
  原 UniFault patch MAE，重建原始时序 patch

time_only:
  time_x/time_mask -> ContinuousTimeTokenizer -> time patch tokens
  -> random mask fixed time tokens
  -> time_encoder visible tokens
  -> MAE decoder reconstruct masked aggregated time tokens

freq_only:
  global_fft:
    freq_x/freq_mask -> FrequencyBinTokenizer -> freq bin tokens
    -> random mask valid non-DC bins
    -> freq_encoder visible tokens
    -> MAE decoder reconstruct masked raw channel amplitudes [C]
  fft_patch_conv:
    time_x/time_mask -> FFTPatchConvTokenizer -> freq patch tokens
    -> random mask valid frequency patches
    -> freq_encoder visible tokens
    -> MAE decoder reconstruct masked linear FFT magnitude patches

stft_vit:
  stft_x/masks -> per-band STFT patches
  -> random mask valid patches in valid bands
  -> per-band ViT encoder visible patches
  -> MAE decoder reconstruct masked log-STFT patches

short_window_adapted_fisher:
  single-channel raw signal
  -> log1p magnitude STFT, remove DC
  -> fit to [1, 600, 16]
  -> 16x4 patches, 152 tokens after frequency-grid padding
  -> random mask valid tokens
  -> shared Transformer
  -> linear head reconstructs 64 values per masked patch
  -> MSE over masked valid patches only
```

多卡 DDP 预训练时，`z1/z2` 或 `z_time/z_freq` 会跨卡 `all_gather`，
因此 NT-Xent 的负样本来自全局 batch。

## 8. 微调

微调保持原监督分类。微调时 projector 不参与分类，分类使用 projector 前的
encoder feature。

`time_only`：

```text
time_feature [B, D]
-> LayerNorm(D)
-> Linear(D -> D)
-> GELU
-> Dropout
-> Linear(D -> num_classes)
```

`freq_only`：

```text
global_fft:
  freq_x/freq_mask -> freq_feature [B, D]

patch_fft / fft_patch_conv:
  time_x/time_mask -> model-side FFT tokenizer -> freq_feature [B, D]

freq_feature [B, D] -> 同上单分支分类头
```

`timefreq`：

```text
global_fft:
  time_x/time_mask -> time_feature [B, D]
  freq_x/freq_mask -> freq_feature [B, D]

patch_fft / fft_patch_conv:
  time_x/time_mask -> time_feature [B, D]
  time_x/time_mask -> model-side FFT tokenizer -> freq_feature [B, D]

-> concat [B, 2D]
-> LayerNorm(2D)
-> Linear(2D -> D)
-> GELU
-> Dropout
-> Linear(D -> num_classes)
```

设置 `timefreq_fusion=learned_gate` 时，改为显式的样本级门控融合：

```text
time_feature -> identity-initialized adapter ----\
                                                   weighted sum -> [B, D]
freq_feature -> identity-initialized adapter ----/

concat raw branch features
-> gate MLP
-> softmax [w_time, w_freq]
-> weighted sum
-> single-branch classifier
```

门控初始输出两路各 0.5。fusion 和 classifier 属于下游任务参数，使用完整
`finetune_lr`；branch backbone 继续受 `finetune_backbone_lr_scale` 控制。
该模式需要标签训练，与 `finetune_method=knn` 不兼容。

`stft_vit`：

```text
per-band STFT patch tokens
-> independent band ViT encoders
-> per-band CLS tokens [B, cls_tokens, D]
-> concat all bands [B, num_bands * cls_tokens * D]
-> LayerNorm
-> Linear(feature_dim -> D)
-> GELU
-> Dropout
-> Linear(D -> num_classes)
```

fine-tune 加载预训练 checkpoint 时，使用 `load_matching_weights()` 只加载形状匹配
的参数。分类头通常新初始化。预训练 projector 会被冻结，避免 DDP 在微调阶段因
unused parameters 报错。

`finetune_method=knn` 时不训练分类头。trainer 构建 `num_classes=0` 的模型，
冻结全部参数，分别抽取 reference split 和 test split 的 backbone feature，
进行 L2 normalization 后按余弦相似度执行 KNN。`knn_reference_split=train`
可配合 `finetune_shot` 使用 `train_Kshot`；`finetune_shot=0` 保持
`train_1p` 优先的旧查找逻辑。

## 9. STFT-ViT

`stft_vit` 将原始时序按真实物理时间转换成 STFT 图。因为数据没有显式采样率字段，
采样率由 `valid_len / window_seconds` 推断：

```text
fs = valid_len / window_seconds
win_length = round(stft_window_seconds * fs)
hop_length = round(stft_stride_seconds * fs)
```

STFT 输出取：

```text
log1p(abs(torch.stft(..., center=False)))
```

时间帧数固定为：

```text
floor((window_seconds - stft_window_seconds) / stft_stride_seconds) + 1
```

频率维按 `--stft_band_edges_hz` 的固定 Hz 边界分带。低采样率样本覆盖不到的
高频带会置零，并通过 `stft_band_mask=False` 屏蔽。每个频带在 batch 内 pad
到统一高度，ViT 内用 `stft_bin_mask` 忽略 padding bins。

每个频带使用独立 ViT encoder。patch token 加二维物理位置编码：

```text
time position = STFT frame center seconds
freq position = log1p(Hz) / log1p(max_band_edge_hz)
```

每个频带加入固定数量 learnable CLS token，最终拼接所有频带 CLS token 作为样本特征。

## 10. Short-Window Adapted-FISHER

该模型不对原始信号重采样。每个样本使用自己的采样率：

```text
sampling_rate = raw_len / 0.1s
win_length = int(0.025s * sampling_rate)
hop_length = int(0.005s * sampling_rate)
n_fft = win_length
center = False
```

处理流程：

```text
raw [B, C, L]
-> log1p(abs(STFT)), remove DC
-> crop/pad frequency to 600
-> center-crop/pad time to 16
-> pad frequency grid 600 -> 608
-> Conv2d patch embedding, patch=16x4, stride=16x4
-> 38x4=152 tokens
-> learnable 2D frequency/time position embeddings
-> 4-layer, 4-head Transformer, D=128
-> masked mean pooling, no CLS token
-> feature [B, 128]
```

默认 `base_fisher.yaml` 使用单通道 masked-MSE 预训练和 5-NN：

```text
pretrain_method=mae
mae_mask_ratio=0.5
finetune_method=knn
knn_feature_space=backbone
knn_reference_split=train
finetune_shot=0
```

详细说明见 `docs/short_window_adapted_fisher.md`。

## 11. Trainer

训练流程在 `trainer/trainer.py`：

```text
run(args)
-> init_distributed(args)
-> apply_model_config(args)
-> configure_model_arch(args)
-> build_dataloaders(...)
-> make_run_dirs(...)
-> train_pretraining(...)
-> train_finetuning(...)
-> cleanup_distributed()
```

DataLoader：

```text
普通训练 -> shuffle=True/False
DDP      -> DistributedSampler
```

评估 batch：

```text
finetune train -> finetune_batch_size
finetune val   -> eval_batch_size if > 0 else finetune_batch_size
finetune test  -> eval_batch_size if > 0 else finetune_batch_size
```

DDP 下 fine-tune 的 loss、accuracy、macro-F1 会跨卡汇总。

## 12. 日志与输出

输出目录按 `model_arch` 分组：

```text
output_dir/
  time_only/
  freq_only/
  timefreq/
  stft_vit/
  unifault/
  TF-ProFM/
  WDCNN/
  QCNN/
  LSTM/
  C-Transformer/
  HSE/
  short_window_adapted_fisher/
```

共享配置默认设置 `fixed_run_name=true`，因此 run 目录直接使用短
`run_name`。关闭该选项时才追加短 hash；`output_run_dir` 可显式覆盖两者：

```text
fixed_run_name=true:  {run_name_or_sweep_name}
fixed_run_name=false: {run_name_or_sweep_name}-{hash}
```

示例：

```text
log/timefreq/timefreq_default/
```

每个 run 会保存：

```text
args.yaml
run_info.txt
pretrain/model_summary.txt
pretrain/best_pretrain.pt
pretrain/final_result.txt
finetune/model_summary.txt
finetune/best_finetune.pt
finetune/final_result.txt
```

KNN 不生成 `best_finetune.pt`，而是在数据集目录写入
`final_result.txt` 和 `knn_predictions.csv`。

## 13. 关键参数

按适用范围：

```text
通用:
  --model_arch
  --model_size
  --window_seconds
  --dropout

UniFault only:
  --unifault_resample_len
  --unifault_patch_size

time_only/timefreq:
  --time_patch_seconds
  --time_patch_attention
  --time_transformer_layers

timefreq fine-tuning:
  --timefreq_fusion {concat,learned_gate}

freq_only/timefreq:
  --freq_max_bins
  --freq_patch_size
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

short_window adapted-FISHER only:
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

mae only:
  --mae_mask_ratio
  --mae_decoder_embed_dim
  --mae_decoder_depth
  --mae_decoder_heads

训练数据增强:
  --augment_methods
  --augment_jitter_std
  --augment_scale_std
  --augment_shift_ratio
  --augment_probability
```

模型：

```text
--model_arch {unifault,time_only,freq_only,timefreq,stft_vit,TF-ProFM,WDCNN,QCNN,LSTM,C-Transformer,HSE,short_window_adapted_fisher}
--model_size {tiny,small,base}
--contrastive_projection_dim 0
--contrastive_temperature 0.07
--window_seconds 0.1
--unifault_resample_len 1024
--unifault_patch_size 64
```

TPFFT：

```text
--time_patch_seconds 0.00625
--time_patch_attention mha
--freq_max_bins 600
--freq_tail_stats true
--freq_position_encoding harmonic_pope
--freq_patch_size 16
--freq_bin_dropout 0.05
--time_transformer_layers 4
--freq_transformer_layers 4
```

STFT-ViT：

```text
--stft_window_seconds 0.01
--stft_stride_seconds 0.005
--stft_band_edges_hz "0,1000,2000,4000,8000,12000"
--stft_patch_freq_bins 4
--stft_patch_time_frames 2
--stft_cls_tokens 1
--stft_transformer_layers 4
```

训练：

```text
--stage {pretrain,finetune,all}
--pretrain_batch_size 256
--finetune_batch_size 64
--eval_batch_size 512
--pretrain_epochs 5
--finetune_epochs 200
--pretrain_method {contrastive,mae,contrastcluster,time_fft_recon}
--finetune_method {train,knn}
--knn_neighbors 5
--knn_reference_split {val,train}
--knn_feature_space {backbone,projector}
--mae_mask_ratio 0.5
--mae_decoder_embed_dim 128
--mae_decoder_depth 2
--mae_decoder_heads 4
--precision {fp32,fp16,bf16}
```

设备：

```text
--device auto
--devices 0,1
--master_addr 127.0.0.1
--master_port 29500
```

数据：

```text
--input_length_mode {auto,preserve,resample,truncate}
--input_target_len 0
--data_normalize {none,sample_zscore,sample_minmax,train_zscore,train_minmax}
--augment_methods jitter scale shift
--augment_jitter_std 0.01
--augment_scale_std 0.1
--augment_shift_ratio 0.05
--augment_probability 0.5
--num_workers 16
```

parquet 数据默认使用 `parquet_num_workers=0` 以控制内存；需要提高吞吐时可
显式设置 worker 数和每个 worker 的 `parquet_cache_row_groups`。
