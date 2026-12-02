# FreqFault Inference

这是 FreqFault 的纯推理分支，用于从 Hugging Face Hub 加载已发布的 TimeFreq、UniFault 和 TF-ProFM
权重并提取 backbone 特征。

本分支不包含预训练、微调、优化器、损失函数、训练数据管线或实验 sweep
代码，也不提供任何参数更新入口。权重请在私有训练分支完成导出后上传到
Hugging Face。

## 安装

需要 Python 3.9 或更高版本：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Hugging Face 仓库格式

模型仓库至少需要两个文件：

```text
your-name/your-model
├── config.json
└── model.safetensors
```

`config.json` 描述推理结构和输入预处理。仓库中的
[`config.example.json`](config.example.json) 是当前默认 TimeFreq 模型的模板；
上传前请确认参数与导出权重完全一致。

`model.safetensors` 应使用模型的原始 state-dict 键名。加载器会兼容 DDP
导出的 `module.` 前缀，并忽略旧 checkpoint 中仅供训练使用的两个 projector；
其余键仍会严格校验缺失、额外项和张量形状。
这里有意只接受 `safetensors`，避免对 Hub 上的 pickle checkpoint 执行反序列化。

私有 Hugging Face 仓库可先设置：

```bash
export HF_TOKEN=hf_xxx
```

## 命令行推理

输入支持 `.npy` 和 `.npz`。下面的例子将 `[N, L]` 单通道时序转换为特征：

```bash
python inference.py \
  --model-id your-name/your-model \
  --input samples.npy \
  --input-layout NL \
  --output features.npz
```

如需固定 Hub revision：

```bash
python inference.py \
  --model-id your-name/your-model \
  --revision COMMIT_SHA \
  --input samples.npy \
  --input-layout NCL \
  --batch-size 32 \
  --device cuda \
  --output features.npz
```

`--model-id` 也可以是本地模型目录，便于上传前离线验证。

输入布局：

| 参数 | 输入形状 |
| --- | --- |
| `L` | 单个单通道样本 `[L]` |
| `NL` | 一批单通道样本 `[N, L]` |
| `CL` | 单个多通道样本 `[C, L]` |
| `LC` | 单个多通道样本 `[L, C]` |
| `NCL` | 一批多通道样本 `[N, C, L]` |
| `NLC` | 一批多通道样本 `[N, L, C]` |

输出 `.npz` 包含：

- `features`：backbone 特征（UniFault 为 token 均值，TF-ProFM 为通道均值）；
- `time_features`：仅 TimeFreq 输出时域分支特征；
- `frequency_features`：仅 TimeFreq 输出频域分支特征；
- `logits`：仅当 Hub 权重包含分类头时写出。

## Python API

```python
import numpy as np
import torch

from model import PHMFDProcessor, load_model

model, config = load_model("your-name/your-model")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device).eval()

signals = [np.random.randn(2048), np.random.randn(1600)]
batch = PHMFDProcessor(config)(signals)
batch = {name: value.to(device) for name, value in batch.items()}

with torch.inference_mode():
    features = model(batch)
```

TimeFreq 同一 batch 内样本可以变长，但通道数必须一致。处理器会按 `config.json`
完成归一化、FFT、非 DC 频点截取、tail statistics 和 padding，确保预处理与
发布权重一致。

## 本地验证

```bash
python -m py_compile inference.py model/*.py tests/*.py
python -m pytest -q
```

纯前向 smoke test 不需要下载数据集或访问 Hugging Face。

## UniFault / TF-ProFM 预训练权重

| 仓库 | 特征维度 | 输入处理 |
| --- | --- | --- |
| [bojian1/UniFault-Lite](https://huggingface.co/bojian1/UniFault-Lite) | 128 | 重采样到 1024 点，逐通道 min-max |
| [bojian1/UniFault-Base](https://huggingface.co/bojian1/UniFault-Base) | 256 | 重采样到 1024 点，逐通道 min-max |
| [bojian1/TF-ProFM](https://huggingface.co/bojian1/TF-ProFM) | 4096 | 短输入重采样、长输入截取前 2048 点，逐通道 z-score |

UniFault-Lite 对应原 tiny 权重（128 维、4 个注意力头、4 层），
UniFault-Base 对应原 small 权重（256 维、8 个注意力头、8 层）。
每个仓库默认使用 seed 42，另提供
`seed-42`、`seed-43`、`seed-44` revision。来源为 `main` 的 `log` 目录中的
`best_pretrain.pt`（排除 UniFault 的 `old` 历史实验）。配置来自 checkpoint 内的
原始参数，不使用后续微调可能覆盖的运行目录配置。
来源路径、SHA256、训练代码 commit 及验证结果见仓库 `provenance.json`，
本地发布清单见 [published_checkpoints.json](docs/published_checkpoints.json)。

```bash
python inference.py --model-id bojian1/UniFault-Base \
  --input samples.npy --output unifault_features.npz
python inference.py --model-id bojian1/TF-ProFM --revision seed-43 \
  --input samples.npy --output tf_profm_features.npz --seed 42
```

加载器通过 `config.json` 的 `model_arch` 自动选择模型。所有模型的 `forward`
统一返回 `[B, D]` 特征；发布的预训练权重不含故障分类头，因此不输出 `logits`。
UniFault 的对比投影 `head` 已在导出时移除；TF-ProFM 的 `instance_head` 和
`cluster_head` 已移除，加载器也兼容忽略这两个预训练专用头。
推理分支仍仅接受 `config.json` + `model.safetensors`，不加载 `.pt` 文件。

UniFault 输入通道数必须与配置一致（以上权重为单通道）。处理器先逐样本统一
长度，再归一化，避免对 padding 做特征提取。TF-ProFM 保留原实现的随机 patch
采样，CLI `--seed` 默认 42；复现需保持设备、batch size、输入顺序和 seed 一致。
训练权重的 revision seed 与推理随机 seed 是两个独立参数。Python API 可在
前向前调用 `torch.manual_seed(42)`。
