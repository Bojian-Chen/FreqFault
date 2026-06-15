# 时域与频域分支说明

本文只说明当前 `time_only`、`freq_only`、`timefreq` 三条路径中的时域分支、频域分支和跨模态对比学习。`stft_vit`、`TF-ProFM`、`unifault` 是独立模型路径，不在本文展开。

主要实现位置：

- `model/time_only.py`：`time_only` backbone 和 `time_fft_recon` 预训练头。
- `model/freq_only.py`：`freq_only` backbone。
- `model/timefreq.py`：`timefreq` 双分支 backbone。
- `model/time_frequency_tokenizers.py`：时域 tokenizer 和频域 tokenizer。
- `model/time_frequency_common.py`：三类 backbone 共享的编码、池化和增强 helper。
- `utils/data_loader.py`：时域/频域/时频输入的 transform、collate、mask 和 GPU FFT。
- `utils/losses.py`：`NTXentLoss` 对比学习损失。
- `trainer/pretraining_trainer.py`：预训练时如何调用 `cl_pretrain()` 并计算 loss。

## 1. 张量与 mask 约定

本文统一使用以下符号：

```text
B = batch size
C = 原始通道数
L = 时域有效序列长度或 padding 后长度
F = 保留的非 DC FFT bin 数
D = embed_dim
T = 时域 patch/token 数
P = contrastive_projection_dim
```

三条路径的输入形状为：

```text
time_only:
  time_x    [B, C, L]
  time_mask [B, L]

freq_only:
  freq_x    [B, C, F]
  freq_mask [B, F]

timefreq:
  time_x    [B, C, L]
  time_mask [B, L]
  freq_x    [B, C, F]
  freq_mask [B, F]
```

`mask` 的语义统一为：

```text
True  = 原始有效数据
False = padding
```

预训练 DataLoader 会在 collate 阶段先把多通道样本拆成单通道样本，因此同一个 batch
可以混合不同通道数的样本：

```text
[B, C_i, ...]
-> [sum(C_i), 1, ...]
```

模型内部仍保留通道展开逻辑，作为绕过标准 DataLoader 时的兜底：

```text
[B, C, ...]
-> [B*C, 1, ...]
-> 同一个 tokenizer / encoder
-> feature [B*C, D]
```

在 `contrastive` 预训练的 `cl_pretrain()` 路径中，`time_only/freq_only/timefreq`
会直接用通道级特征进入 projector 和 loss，每个通道视为一个独立样本，不做通道
mean pooling。

在微调/分类的 `forward()` 路径中，才会把通道级特征还原成样本级特征：

```text
feature [B*C, D]
-> reshape [B, C, D]
-> mean over channels
-> sample feature [B, D]
```

这也是当前实现可以用单通道预训练 checkpoint 迁移到多通道微调任务的原因：时域和频域分支内部都按 `num_channels=1` 构建输入投影。

## 2. 数据入口与 mask

`configure_model_arch()` 会按 `--model_arch` 和 `--freq_tokenizer` 自动设置内部输入域：

```text
time_only -> input_domain = time_masked

freq_only + global_fft                 -> input_domain = fft_mag
freq_only + patch_fft / fft_patch_conv -> input_domain = time_masked

timefreq + global_fft                  -> input_domain = timefreq
timefreq + patch_fft / fft_patch_conv  -> input_domain = time_masked
```

### 2.1 time_only

`time_only` 使用原始时序作为输入。collate 阶段会把一个 batch 内不同长度的样本 padding 到同一长度：

```text
x [C, L_i]
-> pad to max_L
-> time_x    [B, C, max_L]
-> time_mask [B, max_L]
```

`time_mask[b, :L_i] = True`，padding 位置为 `False`。后续时域 tokenizer 会用它计算有效长度，只在有效区间内划分固定数量的物理时间 patch；patch 内 attention 会用局部有效点 mask 避免 padding 点参与聚合。完成 patch 化后，时域 Transformer 不再使用 patch 级 token mask。

### 2.2 freq_only + global_fft

`freq_only` 的频谱来自：

```text
x [C, L]
-> torch.fft.rfft(x).abs() / L
-> linear magnitude spectrum [C, F_raw]
```

collate 阶段会删除第 0 个 bin，即 0Hz/DC 分量：

```text
freq_x = freq_x[..., 1:]
```

然后保留前 `freq_max_bins` 个非 DC bin：

```text
freq_max_bins > 0:
  F = freq_max_bins

freq_max_bins = 0:
  F = batch 内最长样本的全部非 DC bins
```

不足 `F` 的样本会右侧 padding，并生成：

```text
freq_x    [B, C, F]
freq_mask [B, F]
```

### 2.3 freq_only + patch_fft / fft_patch_conv

模型内 FFT tokenizer 不在 DataLoader 中提前生成 `freq_x/freq_mask`，而是保留
时域输入：

```text
x [C, L_i]
-> pad to max_L
-> time_x    [B, C, max_L]
-> time_mask [B, max_L]
```

`FrequencyOnlyBackbone` 内部再按 tokenizer 选择频域 token 构造方式：

```text
patch_fft:
  time_x/time_mask
  -> physical-time local abs(rFFT) / patch_len patches
  -> local frequency-bin query attention

fft_patch_conv:
  time_x/time_mask
  -> global abs(rFFT) / valid_len magnitude
  -> fixed-bin Conv1d frequency patches
```

### 2.4 timefreq + global_fft

`timefreq` 同时构造时域输入和频域输入：

```text
x [C, L]
-> time_x = normalize(x)
-> freq_x = abs(rfft(time_x)) / L
-> pad_timefreq_collate
   -> time_x/time_mask
   -> 删除 freq_x 的 DC bin
   -> 截断或 padding 到 freq_max_bins
   -> freq_x/freq_mask
```

如果设置 `--fft_device gpu`，数据加载阶段不会直接产出 `freq_x`，而是保留归一化后的 `fft_source_x`。batch 移动到训练设备后，`apply_gpu_fft_batch()` 再计算 FFT、删除 DC bin、截断或 padding，并生成同样语义的 `freq_x/freq_mask`。

### 2.5 timefreq + patch_fft / fft_patch_conv

模型内 FFT tokenizer 的 `timefreq` 路径不构造 DataLoader 频谱，而是让时域分支和
频域分支共享同一个时域 batch：

```text
x [C, L_i]
-> pad to max_L
-> time_x    [B, C, max_L]
-> time_mask [B, max_L]

time branch:
  time_x/time_mask -> ContinuousTimeTokenizer

frequency branch:
  time_x/time_mask -> PatchFFTTokenizer 或 FFTPatchConvTokenizer
```

## 3. 时域分支

时域分支由两部分组成：

```text
ContinuousTimeTokenizer
-> time_encoder
-> mean pooling
-> time_feature [B, D]
```

### 3.1 物理时间 patch 数

`ContinuousTimeTokenizer` 不直接用固定采样点数作为 patch 大小，而是用物理时间长度：

```text
T = num_time_tokens = ceil(window_seconds / time_patch_seconds)
```

例如默认参数：

```text
window_seconds = 0.1
time_patch_seconds = 0.005
T = ceil(0.1 / 0.005) = 20
```

对每个样本，先从 `time_mask` 得到真实有效长度：

```text
valid_len = time_mask.sum()
dt = window_seconds / valid_len
```

`dt` 表示相邻采样点在物理时间上的间隔。然后 tokenizer 按 `T` 个窗口把有效时序均匀切开：

```text
patch i:
  start = floor(i * valid_len / T)
  end   = floor((i + 1) * valid_len / T)
```

因此同一个 batch 内即使样本原始采样点数不同，只要 `window_seconds` 一致，都会被映射成相同数量的物理时间 patch token。

### 3.2 patch 内点聚合

每个 patch 内部先整理为点序列：

```text
patch samples [C, segment_len]
-> transpose
-> segment_tensor [segment_len, C]
```

在当前 `time_only/timefreq` backbone 中，模型会先把多通道展开为单通道，因此
`ContinuousTimeTokenizer` 通常处理的是：

```text
segment_tensor [segment_len, 1]
```

patch 内点聚合由 `--time_patch_attention` 控制，默认是 `lipm_mhsa`。
`lipm_mhsa` 更接近 LiPM 的 intra-patch operation：

```text
[emb_token, raw points]
-> Q/K/V projection from raw scalar values
-> IrregularRoPE(Q, K, normalized patch-local time)
-> masked full self-attention
-> emb_token output as patch token
```

其中 `emb_token` 是 patch 内的聚合 token。`time_values` 先由真实物理时间得到：

```text
local_time = [0, dt, 2*dt, ...]
time_values = local_time / max(local_time)
```

这个时间只通过 IrregularRoPE 作用到 Q/K，不拼接到 raw value，也不作用到 V。
padding 位置的时间值可以为 0，但由 `segment_valid` 屏蔽。归一化只改变 RoPE/MHA
看到的时间尺度，不改变 physical-time patch 的划分。

如果设置 `--time_patch_attention mha`，patch 内改用手写 learnable-query MHA：

```text
segment_tensor + sincos(normalized time_values)
-> learnable query attends to valid points
-> patch token
```

这一路用于和标准 MHA 聚合做消融；后续 patch-level 位置编码和时域
`TransformerEncoder` 不变。

### 3.3 `lipm_mhsa` 聚合细节

`lipm_mhsa` 模式下，时域 patch 内使用 full self-attention，而不是
cross-attention pooling：

```text
x_all     [num_segments, max_segment_len + 1, C]
t_all     [num_segments, max_segment_len + 1]
valid_all [num_segments, max_segment_len + 1]

Q = q_proj(x_all)
K = k_proj(x_all)
V = v_proj(x_all)
Q, K = IrregularRoPE(Q, t_all), IrregularRoPE(K, t_all)
self_attention(Q, K, V, valid_all)
patch_token = output[:, 0]
```

`valid_all[:, 0]` 对应 `emb_token`，永远为 `True`；真实点继续使用
`segment_valid`。padding key 会在 softmax 前屏蔽，padding query 的输出也会被清零。

### 3.4 patch 序列位置编码与 Transformer

patch 内聚合后得到：

```text
time_tokens [B*C, T, D]
```

随后再加一次序列级位置编码：

```text
position = [0, 1, ..., T-1]
time_tokens = time_tokens + sincos(position)
```

注意这里和 patch 内相对时间编码不同：

- patch 内相对时间编码描述一个 patch 内采样点的位置。
- 序列级位置编码描述第几个 patch token。

之后进入 `time_encoder`：

```text
time_tokens [B*C, T, D]
-> TransformerEncoder
-> encoded [B*C, T, D]
-> mean over fixed T
-> channel mean
-> time_feature [B, D]
```

## 4. 频域分支

频域分支默认使用已有的 global FFT tokenizer；启用 `--freq_tokenizer patch_fft` 后，会改用实验性的 Patch-by-Time FFT tokenizer。两种模式后面复用同一个 `freq_encoder` 和 masked mean pooling。

默认 global FFT 路径由两部分组成：

```text
FrequencyBinTokenizer
-> freq_encoder
-> masked mean pooling
-> freq_feature [B, D]
```

### 4.1 global FFT：一频点一 token

global FFT tokenizer 不做额外 patch 划分，而是把整段样本的每个非 DC FFT bin 当成一个 token：

```text
freq_x [B*C, 1, F]
-> transpose
-> [B*C, F, 1]
-> Linear(1 -> D)
-> freq_tokens [B*C, F, D]
```

其中 `F` 由 `freq_max_bins` 控制。`F` 越大，Transformer attention 的计算和显存越高，因为 self-attention 复杂度随 `F^2` 增长。

### 4.2 log-frequency 位置编码

默认 `global_fft` 频域 token 使用 log-frequency sin/cos 位置编码。代码中第 `k` 个保留 bin 的频率坐标近似为：

```text
freq_k = k / window_seconds
```

因为 DC bin 已经删除，所以这里 `k` 从 1 开始。随后做对数压缩和归一化：

```text
value_k = (log(freq_k) - log(freq_1)) / (log(max_freq) - log(freq_1))
value_k = value_k * max(1, F - 1)
```

最后送入通用 sin/cos 编码函数：

```text
freq_tokens = freq_tokens + sincos(value_k)
```

使用 log-frequency 坐标的目的，是让低频段的位置变化被表示得更细，高频段被相对压缩；这通常更符合振动频谱中低频结构较重要、频率跨度较大的情况。

设置 `--freq_position_encoding harmonic_pope` 后，`FrequencyBinTokenizer` 不再加上述
sin/cos 位置编码，而是只输出幅值 token。频率坐标进入专用频域 encoder：

```text
Q, K = RoPE(Q, log-frequency), RoPE(K, log-frequency)
score_ij = Q_i K_j / sqrt(d) + PoPE(freq_i, freq_j)
```

其中 `PoPE(freq_i, freq_j)` 包含两个部分：

```text
- learnable distance penalty over |normalized_log_freq_i - normalized_log_freq_j|
- learnable harmonic bias over |log(freq_i / freq_j)| near log(2), log(3), log(4), ...
```

候选倍频由 `--freq_pope_harmonics` 控制，默认 `2,3,4,5`；匹配宽度由
`--freq_pope_sigma` 控制。

### 4.3 mask 与 Transformer

`freq_mask` 会在两个位置生效：

```text
tokenizer:
  padding bin 的 token 被置零

Transformer:
  src_key_padding_mask = ~freq_mask
```

编码后再次把 padding token 清零，然后只对有效 bin 做 masked mean：

```text
freq_tokens [B*C, F, D]
-> TransformerEncoder
-> encoded [B*C, F, D]
-> masked mean over F
-> channel mean
-> freq_feature [B, D]
```

### 4.4 patch FFT：按时域 patch 做局部 FFT

实验模式使用：

```text
--freq_tokenizer patch_fft
```

此时 `freq_only/timefreq` 的频域分支不依赖 dataloader 预计算的 `freq_x/freq_mask`，而是直接使用 `time_x/time_mask`：

```text
time_x [B*C, 1, L]
time_mask [B*C, L]
-> 按 physical-time patch 切成 T 段
-> 每个有效 patch 做 abs(rFFT) / patch_len
-> drop DC
-> batch 内按最长 local FFT bin 数动态 padding
-> local frequency-bin tokens + log-frequency pos
-> learnable query attention 聚合每个 patch 内频点
-> freq_patch_tokens [B*C, T, D]
-> freq_patch_mask   [B*C, T]
-> freq_encoder
-> masked mean over T
-> channel mean
-> freq_feature [B, D]
```

local FFT 不配置固定 bin 数，也不截断。每个 patch 删除 DC 后的 bin 数为：

```text
F_i = floor(segment_len / 2)
F_max = max(F_i) over 当前 batch 的有效 patch
```

每个 local bin 的位置编码使用真实物理频率：

```text
fs = valid_len / window_seconds
f_k = k * fs / segment_len
u_k = log1p(f_k) / log1p(fs / 2)
pos = sincos(u_k)
```

patch 内多个 frequency-bin token 由 learnable query attention 聚合，不做 mean pooling。`key_padding_mask = ~local_mask`，padding frequency bin 不参与 attention。`segment_len < 2` 的 patch 标为无效，输出 token 置零，并且不会进入 `freq_encoder` 的有效 token pooling。

## 5. 时频双分支

`timefreq` 同时包含：

```text
time_tokenizer + time_encoder
freq_tokenizer + freq_encoder
```

两条分支的参数互不共享。前向过程为：

```text
time_x/time_mask
-> time_feature [B, D]

freq_x/freq_mask
-> freq_feature [B, D]
```

微调或分类时，双分支特征会拼接：

```text
[time_feature, freq_feature] -> [B, 2D]
-> dual classifier
-> logits [B, num_classes]
```

预训练时，`timefreq` 不拼接分类特征，而是分别投影：

```text
time_feature -> time_projector -> z_time [B*C, P]
freq_feature -> freq_projector -> z_freq [B*C, P]
```

`z_time` 和 `z_freq` 表示同一通道样本的两个模态视图，后续用跨模态对比学习对齐。

## 6. 对比学习

当前 `contrastive` 预训练使用 `NTXentLoss`。不同模型路径的正样本构造不同。

### 6.1 time_only

`time_only` 从同一个时序样本构造两个增强视图：

```text
view 1:
  masked time shift
  在有效长度内随机平移时序

view 2:
  scale + jitter
  乘随机幅值系数，并加入高斯噪声
```

两路增强都经过同一个时域 encoder 和同一个 `time_projector`：

```text
view1 -> time_feature1 -> time_projector -> z1 [B*C, P]
view2 -> time_feature2 -> time_projector -> z2 [B*C, P]
```

### 6.2 freq_only

`freq_only` 从同一个频谱构造两个增强视图：

```text
view 1:
  spectrum scale + bin dropout

view 2:
  spectrum scale + bin dropout
```

其中 `bin_dropout` 会随机把部分频率 bin 置零，但 padding bin 仍由 `freq_mask` 控制。两路增强共享同一个频域 encoder 和 `freq_projector`：

```text
view1 -> freq_feature1 -> freq_projector -> z1 [B*C, P]
view2 -> freq_feature2 -> freq_projector -> z2 [B*C, P]
```

### 6.3 timefreq

`timefreq` 的正样本不是两路随机增强，而是同一样本的时域表示和频域表示：

```text
time_x -> time_feature -> time_projector -> z_time [B*C, P]
freq_x -> freq_feature -> freq_projector -> z_freq [B*C, P]
```

第 `i` 个展开后的通道样本的 `z_time[i]` 与 `z_freq[i]` 是正样本对，batch 中其他展开样本的表示是负样本。

### 6.4 projector

三个路径中的 projector 结构一致：

```text
Linear(D -> D)
-> GELU
-> Linear(D -> P)
```

进入 loss 前，输出会做 L2 normalize：

```text
z = normalize(z, dim=1)
```

因此 `z_i dot z_j` 等价于 cosine similarity。

### 6.5 NT-Xent loss

`NTXentLoss(z1, z2)` 要求：

```text
z1 [N, P]
z2 [N, P]
N >= 2
```

在多通道 contrastive 预训练中，`N = B*C`。

loss 内部先拼接两个 view：

```text
z = concat([z1, z2], dim=0)  # [2N, P]
```

然后计算相似度矩阵：

```text
logits = z @ z.T / temperature  # [2N, 2N]
```

对角线表示样本和自身的相似度，会被屏蔽掉：

```text
logits[i, i] = -inf
```

正样本标签按如下规则生成：

```text
label[i] = (i + N) % (2N)
```

也就是说：

```text
z1[0] 的正样本是 z2[0]
z1[1] 的正样本是 z2[1]
...
z2[0] 的正样本是 z1[0]
z2[1] 的正样本是 z1[1]
```

除自身和对应正样本外，默认 `2N - 2` 个向量都作为负样本。最终对 `2N` 行 logits 做 cross entropy：

```text
loss = CrossEntropy(logits, labels)
```

`temperature` 越小，模型越强调相似度差异；默认由 `--contrastive_temperature` 控制。

### 6.6 Different-sample-rate negatives

`--contrastive_diff_sr_negatives` 打开后，`trainer/pretraining_trainer.py`
会从 batch metadata 中读取 `raw_len`，并用：

```text
sample_rate = raw_len / window_seconds
```

推断每个样本的采样率。`NTXentLoss` 随后只允许采样率不同的非配对样本进入
负样本分母；同采样率的非配对样本会被 mask 掉。正样本对不受这个过滤影响。

在多通道 contrastive 预训练中，`cl_pretrain()` 返回的是通道级 embedding：

```text
z1 [B*C, P]
z2 [B*C, P]
```

因此 `sample_rate` 也会按通道重复：

```text
raw_len [B] -> sample_rate [B*C]
```

这样 loss 的样本数 `N` 与通道级 embedding 对齐。该功能依赖 batch 中存在
`raw_len` metadata；如果打开参数但没有 `raw_len`，训练会直接报错。

### 6.7 DDP 下的对比 batch

分布式训练时，每张卡先计算本地的 `z1/z2`。在计算 loss 前，代码会：

```text
pad local z to max local N across ranks
all_gather(z1)
all_gather(z2)
slice back to each rank's true local N
```

然后在所有卡拼接后的全局 batch 上计算 `NTXentLoss`。因此 DDP 下的负样本来自所有 GPU 的 batch，而不是单卡局部 batch。

这里不能直接 gather 原始 `z`，因为预训练 DataLoader 会把多通道样本拆成单通道样本。
如果不同 rank 拿到的原始样本通道数不同，本地通道级 batch 可能分别是 `[N0, P]`、
`[N1, P]`。NCCL collective 要求同一次 gather 的 tensor shape 一致，所以实现中先按
第一维 padding 到各 rank 最大 `N`，gather 后再裁掉 padding。

### 6.8 预训练 loss 记录

启用 `save_logs` 后，`trainer/pretraining_trainer.py` 会在
`<run_dir>/pretrain/` 自动写入：

```text
batch_loss.csv
  global_step, epoch, batch, loss, learning_rate

epoch_loss.csv
  epoch, end_global_step, train_loss, val_loss

pretrain_loss_curve.png
  每个训练 step 的原始 loss
  训练 loss 的滚动均值
  每个 epoch 结束位置的 train/validation loss
```

`batch_loss.csv` 在 optimizer step 完成后立即追加。`epoch_loss.csv` 和 PNG
在每次 validation 完成后刷新。DDP 下所有 rank 都参与 batch loss 的均值归约，
只有 rank 0 写文件，避免多进程重复记录。

## 7. 微调输出

`time_only` 和 `freq_only` 是单分支分类头：

```text
feature [B, D]
-> LayerNorm
-> Linear(D -> D)
-> GELU
-> Dropout
-> Linear(D -> num_classes)
```

`timefreq` 是双分支分类头：

```text
concat feature [B, 2D]
-> LayerNorm
-> Linear(2D -> D)
-> GELU
-> Dropout
-> Linear(D -> num_classes)
```

通过 `--timefreq_fusion learned_gate` 可以改为显式的样本级 learned
fusion：

```text
time_feature [B, D] -> identity-initialized time adapter
freq_feature [B, D] -> identity-initialized frequency adapter

concat(raw time_feature, raw freq_feature)
-> LayerNorm(2D)
-> Linear(2D -> D)
-> GELU
-> Dropout
-> Linear(D -> 2)
-> softmax
-> [w_time, w_freq]

fused = w_time * adapted_time + w_freq * adapted_freq
-> single-branch classifier
-> logits [B, num_classes]
```

门控最后一层初始化为 0，因此微调开始时每个样本都是
`w_time=w_freq=0.5`。fusion 模块和分类头使用 `finetune_lr`；两路
tokenizer/Transformer 使用
`finetune_lr * finetune_backbone_lr_scale`。该门控必须通过目标标签学习，
所以 `learned_gate` 只支持 `finetune_method=train`，KNN 应继续使用
`timefreq_fusion=concat` 并通过 `knn_feature_space` 选择 backbone 或
projector feature。

如果 `num_classes <= 0`，分类头为空，`predict()` 会直接返回 feature。这通常用于预训练或特征提取路径。

## 8. 参数影响总结

```text
--window_seconds
  定义一个样本代表的物理时间长度。
  时域 patch 划分和频域位置编码都会用到它。

--time_patch_seconds
  控制时域 token 数 T。
  T = ceil(window_seconds / time_patch_seconds)。

--time_patch_attention {lipm_mhsa,mha}
  控制时域 patch 内点聚合。lipm_mhsa 使用 emb_token 自注意力和
  IrregularRoPE；mha 使用手写 learnable-query multi-head attention。

--timefreq_fusion {concat,learned_gate}
  只影响 timefreq 下游监督微调。concat 保持原有 [time,freq] 拼接；
  learned_gate 学习样本级两分支权重。

--freq_max_bins
  控制保留的非 DC FFT bin 数 F。
  只影响 global_fft 模式；patch_fft 不使用该参数截断 local FFT bins。
  global_fft 频域 Transformer 的主要计算和显存随 F^2 增长。

--freq_bin_dropout
  只影响 freq_only 对比学习增强。

--freq_position_encoding {additive_log_sincos,none,harmonic_pope}
  global_fft only。控制频率坐标如何进入频域分支。
  additive_log_sincos 是默认旧行为；harmonic_pope 使用 Q/K RoPE 和 harmonic-aware
  pairwise attention bias。

--freq_pope_harmonics
  harmonic_pope only。逗号分隔的倍频比例，默认 2,3,4,5。

--freq_pope_sigma
  harmonic_pope only。log-ratio 倍频匹配宽度。

--freq_tokenizer {global_fft,patch_fft}
  控制频域 tokenizer。默认 global_fft，保持旧行为不变。

--patch_fft_window {rect,hann}
  patch_fft only，控制每个 local FFT 前是否加 Hann window。

--patch_fft_log_magnitude / --no-patch_fft_log_magnitude
  deprecated compatibility flag。当前 FFT magnitude 固定先除以 FFT length，
  不再做 log1p。

--patch_fft_num_queries
  patch_fft only，控制每个 local spectrum 用几个 learnable query 聚合。

--contrastive_projection_dim
  控制 projector 输出维度 P。

--contrastive_temperature
  控制 NT-Xent logits 的缩放温度。

--contrastive_diff_sr_negatives
  默认关闭。打开后，对比学习 loss 会用 raw_len / window_seconds 推断每个样本采样率，
  只把 batch 内采样率不同的样本作为负样本；同采样率的非配对样本不进 NT-Xent 分母。

--time_fft_recon_bins
  time_fft_recon only。控制从 time encoder pooled feature 重建的
  abs(rFFT) / length magnitude bin 数，包含 DC bin。默认 0 表示按训练集最大原始窗口长度推断完整
  rFFT 长度，短样本右侧 padding；设为正数时使用该固定长度对齐。loss 只在真实 bin 上计算。
```
