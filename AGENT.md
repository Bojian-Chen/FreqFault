# AGENT.md

This branch is inference-only.

## Scope

- `inference.py`: command-line feature extraction.
- `model/config.py`: portable Hub configuration.
- `model/preprocessing.py`: deterministic inference preprocessing.
- `model/hub.py`: local directory and Hugging Face Hub loading.
- `model/timefreq.py`: forward-only TimeFreq model.
- `model/unifault.py` and `model/unifault_attention.py`: forward-only UniFault.
- `model/tf_profm.py`: forward-only TF-ProFM, preserving random patch sampling.
- `model/time_frequency_common.py` and `model/time_frequency_tokenizers.py`:
  inference components required by published checkpoints.

Do not add optimization, parameter updates, losses, data augmentation, dataset
splits, experiment sweeps, or training entry points to this branch.

Hub artifacts must use `config.json` plus `model.safetensors`. Do not add
pickle checkpoint loading.

## Validation

```bash
python -m py_compile inference.py model/*.py tests/*.py
python -m flake8 inference.py model tests --select=E9,F
python -m pytest -q
```

## Additional architecture contracts

- Dispatch by `config.model_arch`: `timefreq`, `unifault`, or `TF-ProFM`.
- All backbones return pooled `[B, D]` features, freeze parameters and stay in eval mode.
- Only TimeFreq emits branch features. Optional classifier heads emit logits.
- UniFault requires its configured channel count and sequence length.
- TF-ProFM retains random patch sampling; CLI `--seed` defaults to 42.
- Export checkpoint parameters from the original embedded args, not mutable run YAML.
- UniFault contrastive projection heads are excluded during export. Never silently
  drop inference classifier heads. TF-ProFM instance/cluster heads are training-only.
- Keep pickle conversion outside this branch. Publish safetensors with provenance.
- Test strict loading, preprocessing, CLI output and seeded TF-ProFM reproducibility.
