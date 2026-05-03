# PHMFD

训练入口是 `main.py`。当前模型路径用于消融实验：

- `unifault`：原始时域基线。
- `time_only`：只使用当前时域分支。
- `freq_only`：只使用当前频域分支。
- `timefreq`：同时使用当前时域和频域分支，默认路径。
- `stft_vit`：将时序样本转换为固定物理时间 STFT 图，按固定 Hz 频带分带后独立送入 ViT。

`model_arch` 会自动选择内部数据流，不需要手动设置输入域：

```text
unifault  -> ResampleLength(target_seq_len_unifault)
time_only -> time_x, time_mask, y
freq_only -> freq_x, freq_mask, y
timefreq  -> time_x, time_mask, freq_x, freq_mask, y
stft_vit  -> stft_x, stft_bin_mask, stft_band_mask, stft_freqs, y
```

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

单卡指定 GPU 1：

```bash
python main.py --model_arch time_only --devices 1
```

## 关键参数

```text
--model_arch {unifault,time_only,freq_only,timefreq,stft_vit}
--model_size {tiny,small,base}
--window_seconds 0.1
--target_seq_len_unifault 1024
--time_patch_seconds 0.005
--max_freq_bins 600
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
--projection_dim 64
```

`--projection_dim 0` 表示使用 `model_size` 对应的默认值。  
`--max_freq_bins` 表示保留前 N 个非 DC FFT bins；0Hz/DC bin 总是丢弃。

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
