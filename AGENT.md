# AGENT.md

This file is the local runbook for agents working in `PHMFD`. It documents the
current CLI organization and the checks that should be run after edits.

## Project Entry Points

- Main training entry: `main.py`
- Training orchestration: `trainer/trainer.py`
- Pretraining loop: `trainer/pretraining_trainer.py`
- Fine-tuning loop: `trainer/fine_tuning_trainer.py`
- Model factory: `model/factory.py`
- CLI argument modules: `cli_args/`

## Documentation Map

- `README.md`: user-facing usage, supported architectures, key arguments, and
  links to deeper docs.
- `docs/code_summary.md`: broad codebase structure and data-to-training flow.
- `docs/time_frequency_branches.md`: implementation details for
  `time_only`, `freq_only`, and `timefreq`.
- `docs/timefreq_strategy_notes.md`: strategy notes for reviewing the
  time/frequency method evolution and drafting paper sections.
- `docs/short_window_adapted_fisher.md`: adapted-FISHER STFT tokenization,
  masked-MSE pretraining, checkpoint transfer, and KNN evaluation.
- `notebooks/visualize_timefreq.md`: feature and frequency-attribution
  visualization examples.
- `notebooks/visualize_pu_1p_raw_tsne.py`: model-free PU train_1p t-SNE
  comparison across three length treatments and three representations.

## CLI Argument Layout

Keep `main.py` focused on run-level choices that users usually need to see
immediately:

- `--config`
- `--sweep_config`
- `--stage`
- `--model_arch`
- `--pretrain_data_dir`
- `--finetune_data_dir`
- `--pretrain_data_ids`
- `--finetune_data_ids`

Put the rest of the arguments in `cli_args/`:

- `cli_args/data.py`: data preprocessing and augmentation only.
- `cli_args/model_arch.py`: shared model parameters such as `model_size`,
  `dropout`, and `window_seconds`; it also registers model-specific argument
  modules.
- `cli_args/unifault.py`: UniFault-only arguments.
- `cli_args/time_frequency.py`: `time_only`, `freq_only`, and `timefreq`
  branch arguments, including optional branch-local model dimension overrides.
- `cli_args/stft_vit.py`: STFT-ViT-only arguments.
- `cli_args/tf_profm.py`: TF-ProFM-only arguments.
- `cli_args/cnn_baselines.py`: WDCNN/QCNN/SimpleCNN input and feature dimensions.
- `cli_args/lstm_baseline.py`: random-patch LSTM arguments.
- `cli_args/c_transformer.py`: CNN tokenizer and Transformer arguments.
- `cli_args/simple_transformer.py`: patch size and lightweight Transformer
  dimensions for input-processing ablations.
- `cli_args/hse.py`: HSE random physical-time patch arguments.
- `cli_args/fisher.py`: short-window adapted-FISHER STFT, patch, and
  Transformer arguments.
- `cli_args/pretraining.py`: pretraining objective arguments, including
  contrastive, MAE, and `time_fft_recon`.
- `cli_args/optimization.py`: batch sizes, epochs, optimizer, scheduler,
  gradient clipping, early stopping, and KNN evaluation.
- `cli_args/runtime.py`: checkpoint/output paths, device/DDP settings,
  precision, and debug batch limits.

When adding a new CLI argument, put it in the narrowest relevant module. Only
add it to `main.py` if it is a top-level run selection or a dataset/path choice
that should be obvious at launch time.

## Model Architecture Rules

`--model_arch` is intentionally defined in `main.py` for visibility.

When adding a new architecture:

1. Add the new choice to `--model_arch` in `main.py`.
2. Add architecture-specific CLI arguments in a new or existing file under
   `cli_args/`.
3. Register that argument function from `cli_args/model_arch.py`.
4. Update `trainer/trainer.py::configure_model_arch`.
5. Update `model/factory.py`.
6. Add or update model implementation files under `model/`.
7. Run the validation commands below.

Do not rename existing CLI flags unless all saved `args.yaml`, README examples,
and scripts are updated together.

Current architecture-specific training contracts:

- `WDCNN`, `QCNN`, `SimpleCNN`, `SimpleTransformer`, `LSTM`, and
  `C-Transformer` are supervised-only baselines.
- `HSE` supports contrastive pretraining followed by neural fine-tuning.
- `short_window_adapted_fisher` uses single-channel masked spectrogram-patch
  MSE pretraining. Its default config freezes the pretrained encoder and
  evaluates backbone features with KNN.
- `timefreq_fusion: learned_gate` is supervised target-label fusion. Keep it
  out of KNN configs; `fusion.*` and `head.*` must use the task learning rate,
  while branch parameters follow `finetune_backbone_lr_scale`.
- Explicit `input_length_mode` preprocessing must happen before FFT/STFT.
  When truncation changes physical duration, configs must update
  `window_seconds`; do not silently interpret a shorter raw segment as the
  original duration.
- The PU 1% input-processing ablation uses SimpleTransformer and compares full 6400-point
  input, full-window resampling to 1024 points, and the first 1024 raw points,
  with time, global FFT, patch-FFT, and Conv2d-tokenized STFT representations.
  Dynamic sinusoidal positions keep parameter count fixed across token counts.
- For `stage: all`, the fine-tuning/KNN phase must consume the
  `best_pretrain.pt` produced by the same run when no external checkpoint is
  configured.

## Config Loading Contract

`parse_args()` first builds the full parser, reads `--config`, loads YAML
defaults, recursively resolves optional `base_config` entries relative to the
current config file, filters unknown keys, and then sets parser defaults before
the final parse.

`--config` is for one run. `--sweep_config` is for multiple sequential runs.
Sweep files may contain:

- `base_config`: shared config file, resolved relative to the sweep file.
- `base`: shared overrides for every run in the sweep.
- `experiments` or `runs`: manually named run overrides.
- `matrix`: Cartesian product of parameter choices.

If both `experiments` and `matrix` are present, manually listed experiments run
first, followed by matrix-expanded experiments.

Because of this, every CLI argument must be registered before `parse_args()`
loads config defaults. Avoid late argument registration outside `build_parser()`.

## Config Directory Layout

Keep reusable configs under `configs/`:

```text
configs/base_configs/              shared full base configs
configs/experiments/single_runs/   one-run configs using base_config
configs/experiments/sweeps/        multi-run sweep configs
configs/experiments/ablations/     ablation sweep configs
```

Single-run experiment configs should usually contain only:

```yaml
base_config: ../../base_configs/base_timefreq.yaml
run_name: timefreq_default
```

Server-specific paths and device lists belong in `*_server.yaml` base configs.
For multi-GPU YAML configs, keep `devices` as a comma-separated string such as
`"0,1,2,3"`.

`finetune_method: knn` still runs through the framework's `finetune` stage
directory, but it performs no gradient updates. `knn_reference_split: train`
with `finetune_shot: 0` follows the legacy data lookup and uses `train_1p` when
available.

## Logging Layout

The default output root is now `log`, not `log/TPFFT`. Runs are grouped by
architecture:

```text
log/timefreq/<run_name>/
  args.yaml
  run_info.txt
  pretrain/
  finetune/
```

`--run_name` is a short human-readable prefix. In sweeps, the experiment
`name` is used as the prefix when `run_name` is empty. Full data IDs and detailed
arguments should live in `args.yaml` and `run_info.txt`, not in the directory
name. The shared configs currently set `fixed_run_name: true`; when it is
disabled, the directory becomes `<run_name>-<hash>`. `output_run_dir` overrides
both layouts.

## Validation Commands

After CLI or import changes, run:

```bash
python -m py_compile main.py cli_args/*.py
python main.py --help
```

To confirm a refactor did not change defaults or choices compared with the
current Git `HEAD` version of `main.py`, run:

```bash
python - <<'PY'
import subprocess
from main import build_parser as current_build_parser

source = subprocess.check_output(["git", "show", "HEAD:main.py"], text=True)
namespace = {"__name__": "original_main"}
exec(compile(source, "HEAD:main.py", "exec"), namespace)

original_parser = namespace["build_parser"]()
current_parser = current_build_parser()

def defaults(parser):
    result = {}
    choices = {}
    for action in parser._actions:
        if action.dest == "help":
            continue
        result[action.dest] = action.default
        choices[action.dest] = (
            list(action.choices) if action.choices is not None else None
        )
    return result, choices

old_defaults, old_choices = defaults(original_parser)
new_defaults, new_choices = defaults(current_parser)

problems = []
for key in sorted(set(old_defaults) | set(new_defaults)):
    if old_defaults.get(key) != new_defaults.get(key):
        problems.append((key, old_defaults.get(key), new_defaults.get(key)))
    if old_choices.get(key) != new_choices.get(key):
        problems.append((key + ".choices", old_choices.get(key), new_choices.get(key)))

print("default/choice differences:", len(problems))
for item in problems:
    print(item)
PY
```

For training smoke tests, prefer tiny debug runs by setting batch limits, for
example:

```bash
python main.py \
  --stage finetune \
  --model_arch timefreq \
  --limit_train_batches 1 \
  --limit_val_batches 1 \
  --limit_test_batches 1 \
  --no_save_logs
```

Only run full training when explicitly needed.

For a pretrain-to-KNN architecture, cover both phases in one smoke test:

```bash
python main.py \
  --config configs/experiments/single_runs/fisher_default.yaml \
  --device cpu \
  --pretrain_data_ids CWRU \
  --finetune_data_ids PU \
  --pretrain_epochs 1 \
  --pretrain_batch_size 2 \
  --finetune_batch_size 2 \
  --eval_batch_size 2 \
  --limit_train_batches 1 \
  --limit_val_batches 1 \
  --limit_test_batches 1 \
  --num_workers 0 \
  --parquet_num_workers 0 \
  --no_save_logs
```

Check that the MSE checkpoint loads into the KNN extractor without missing
encoder tensors and that both reference and test features have shape `[B, D]`.

For input-processing sweeps, verify the transformed sample shape from each
length mode and confirm the selected training file (`train_1p`, K-shot, or
full train) in the dataset summary. A one-batch forward check is insufficient
when a new representation is added; run train, validation, and test once.

## Parquet DataLoader Notes

This project is expected to use parquet data frequently. Parquet input has two
dedicated knobs:

- `--parquet_num_workers`: DataLoader workers for parquet splits. Default `0`
  is memory-safe; use `2` or `4` when parquet reading is the bottleneck and RAM
  is sufficient.
- `--parquet_cache_row_groups`: row groups cached per dataset worker. Higher
  values improve shuffled parquet access but increase per-worker memory.

Do not route these options to h5-only datasets; `build_dataset()` intentionally
strips parquet-only kwargs before constructing `H5Dataset`.

## Distributed Runtime Notes

`--devices` controls single-node GPU selection. With multiple device IDs,
`main.py` uses `torch.multiprocessing.spawn` and sets:

- `LOCAL_RANK`
- `RANK`
- `WORLD_SIZE`
- `MASTER_ADDR`
- `MASTER_PORT`

For normal single-GPU or CPU runs, `--master_addr` and `--master_port` usually
do not matter. Change `--master_port` when the default port is occupied.

## Editing Guidelines

- Preserve existing CLI names and defaults unless the user explicitly asks for
  behavior changes.
- Keep refactors behavior-preserving and verify with parser default/choice
  comparison when possible.
- Whenever CLI layout, launch behavior, validation commands, or project workflow
  conventions change, update both `README.md` and this `AGENT.md` in the same
  change.
- Whenever model/training behavior changes, update the relevant files under
  `docs/` and add or adjust the corresponding README links when useful.
- Use `rg` for search.
- Keep comments short and useful.
- Do not revert unrelated user changes in the working tree.
