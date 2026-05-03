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
```

模型由 `model/factory.py` 创建：

```text
time_only -> TimeOnlyBackbone
freq_only -> FrequencyOnlyBackbone
timefreq  -> TimeFrequencyBackbone
stft_vit  -> STFTViTBackbone
unifault  -> Transformer_bkbone / MaskedAutoencoderTimeSeries
```

MoE 路径已经废弃，不再作为有效 `model_arch` 暴露。

## 3. 数据路由

用户不需要设置 `input_domain`。`configure_model_arch()` 会按 `model_arch`
自动设置内部数据流：

```text
unifault  -> input_domain=time
time_only -> input_domain=time_masked
freq_only -> input_domain=fft_mag
timefreq  -> input_domain=timefreq
stft_vit  -> input_domain=stft
```

对应 transform/collate：

```text
unifault:
  ToChannelFirst
  -> ResampleLength(target_seq_len_unifault)
  -> normalization
  -> default collate

time_only:
  ToChannelFirst
  -> optional train augmentation
  -> normalization
  -> pad_time_collate
  -> time_x/time_mask/y

freq_only:
  ToChannelFirst
  -> optional train augmentation
  -> FFTMagnitude
  -> normalization
  -> pad_frequency_collate
  -> drop DC bin
  -> keep first max_freq_bins non-DC bins
  -> freq_x/freq_mask/y

timefreq:
  ToChannelFirst
  -> optional train augmentation
  -> TimeFrequencyPair
     -> time_x
     -> freq_x = abs(rfft(time_x))
  -> pad_timefreq_collate
  -> time_x/time_mask/freq_x/freq_mask/y

stft_vit:
  ToChannelFirst
  -> optional train augmentation
  -> STFTSpectrogram
  -> pad_stft_collate
  -> stft_x/stft_bin_mask/stft_band_mask/stft_freqs/y
```

mask 语义统一为：

```text
True  = 原始有效数据
False = padding
```

## 4. 时域分支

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
-> Linear(C -> D)
-> patch 内真实相对时间 sin/cos 编码
-> learnable RBF continuous kernel aggregation
-> patch token [D]
```

patch token 再加序列位置编码，进入时域 Transformer：

```text
time_tokens [B, T, D]
-> time_encoder
-> masked mean
-> time_feature [B, D]
```

注意：时域 tokenizer 会构造点级中间张量，例如 `[B * T, patch_points, D]`。
因此 `time_only` 预训练显存主要由时域 tokenizer 和两路增强 view 决定。

## 5. 频域分支

频域分支由 `FrequencyBinTokenizer` 和 `freq_encoder` 组成。

频域输入在 collate 阶段先丢弃 0Hz/DC bin，并截断：

```text
freq_x [B, C, F]
F = max_freq_bins，或 max_freq_bins=0 时保留 batch 内全部非 DC bins
```

每个 FFT bin 作为一个 token：

```text
freq_x [B, C, F]
-> transpose [B, F, C]
-> Linear(C -> D)
-> log-frequency sin/cos position encoding
-> freq_encoder
-> masked mean
-> freq_feature [B, D]
```

频域 attention 的显存主要随 `B * heads * F * F` 增长，因此
`--max_freq_bins` 是控制频域显存的重要参数。

## 6. 预训练

TPFFT 和 `stft_vit` 分支只支持 `contrastive` 预训练，不支持 MAE。

`time_only`：

```text
time_x -> time augmentation view1 -> time_feature -> time_projector -> z1
time_x -> time augmentation view2 -> time_feature -> time_projector -> z2
NTXentLoss(z1, z2)
```

`freq_only`：

```text
freq_x -> frequency augmentation view1 -> freq_feature -> freq_projector -> z1
freq_x -> frequency augmentation view2 -> freq_feature -> freq_projector -> z2
NTXentLoss(z1, z2)
```

`timefreq`：

```text
time_x -> time_feature -> time_projector -> z_time
freq_x -> freq_feature -> freq_projector -> z_freq
NTXentLoss(z_time, z_freq)
```

`stft_vit`：

```text
stft_x -> STFT augmentation view1 -> band CLS feature -> stft_projector -> z1
stft_x -> STFT augmentation view2 -> band CLS feature -> stft_projector -> z2
NTXentLoss(z1, z2)
```

多卡 DDP 预训练时，`z1/z2` 或 `z_time/z_freq` 会跨卡 `all_gather`，
因此 NT-Xent 的负样本来自全局 batch。

## 7. 微调

微调时 projector 不参与分类，分类使用 projector 前的 encoder feature。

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
freq_feature [B, D]
-> 同上单分支分类头
```

`timefreq`：

```text
time_feature [B, D]
freq_feature [B, D]
-> concat [B, 2D]
-> LayerNorm(2D)
-> Linear(2D -> D)
-> GELU
-> Dropout
-> Linear(D -> num_classes)
```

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

## 8. STFT-ViT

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

## 9. Trainer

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

## 10. 日志与输出

输出目录按 `model_arch` 分组：

```text
output_dir/
  time_only/
  freq_only/
  timefreq/
  stft_vit/
  unifault/
```

run name 包含核心超参数：

```text
time_only -> tp{time_patch_seconds}
freq_only -> fb{max_freq_bins}
timefreq  -> tp{time_patch_seconds}_fb{max_freq_bins}
stft_vit  -> sw{stft_window_seconds}_ss{stft_stride_seconds}_sb{num_bands}
unifault  -> len{target_seq_len_unifault}
```

示例：

```text
log/TPFFT/timefreq/all_timefreq_tiny_tp0.005_fb600_pre_A_ft_B_YYYYMMDD_HHMMSS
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

## 11. 关键参数

模型：

```text
--model_arch {unifault,time_only,freq_only,timefreq,stft_vit}
--model_size {tiny,small,base}
--projection_dim 0
--window_seconds 0.1
--target_seq_len_unifault 1024
```

TPFFT：

```text
--time_patch_seconds 0.005
--max_freq_bins 600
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
--data_normalize {none,sample_zscore,sample_minmax,train_zscore,train_minmax}
--augment_methods jitter scale shift
--num_workers 16
```

对于 parquet 数据，代码会强制 `num_workers=0`，避免多 worker 复制 parquet
row-group cache 导致内存过高。
