import argparse
import itertools
import os
import sys

import torch.multiprocessing as mp

from cli_args.data import add_data_arguments
from cli_args.model_arch import add_model_arguments
from cli_args.optimization import add_optimization_arguments
from cli_args.pretraining import add_pretraining_arguments
from cli_args.runtime import add_runtime_arguments
from trainer.trainer import run
from utils.config import load_yaml_config


def build_parser():
    parser = argparse.ArgumentParser(
        description="PHMFD pretraining and fine-tuning framework."
    )

    # Run mode and reusable config.
    parser.add_argument(
        "--config",
        type=str,
        default="",
        help="Load defaults from a saved args.yaml file.",
    )
    parser.add_argument(
        "--sweep_config",
        type=str,
        default="",
        help=(
            "Run multiple experiments from one YAML file. The file may contain "
            "base/base_config plus experiments or runs."
        ),
    )
    parser.add_argument(
        "--stage",
        choices=["pretrain", "finetune", "all"],
        default="all",
    )
    parser.add_argument(
        "--model_arch",
        choices=[
            "unifault",
            "time_only",
            "freq_only",
            "timefreq",
            "stft_vit",
            "TF-ProFM",
            "WDCNN",
            "QCNN",
            "SimpleCNN",
            "SimpleTransformer",
            "LSTM",
            "MOMENT",
            "GPT4TS",
            "C-Transformer",
            "HSE",
            "FISHER",
            "short_window_adapted_fisher",
        ],
        default="timefreq",
        help=(
            "Backbone architecture: unifault, time_only, freq_only, "
            "timefreq, stft_vit, TF-ProFM, WDCNN, QCNN, SimpleCNN, "
            "SimpleTransformer, LSTM, MOMENT, GPT4TS, or "
            "C-Transformer, HSE, FISHER, or short_window_adapted_fisher."
        ),
    )
    parser.add_argument(
        "--pretrain_data_dir",
        type=str,
        # default="/data1/Unifault_release_v2/Unifault_release_v2/Unifault_release/dataset",
        # default='data/Pretraining/',
        default="/home/xyc3090/data1/PHMFD-data-prepocessing/Process_data/",
        help="Directory containing pretraining dataset folders or direct split files.",
    )
    parser.add_argument(
        "--finetune_data_dir",
        type=str,
        # default="data/Finetuning",
        # default="/data1/Unifault_release_v2/Unifault_release_v2/Unifault_release/dataset",
        default="/home/xyc3090/data1/PHMFD-data-prepocessing/Process_data/",
        help="Directory containing fine-tuning dataset folders or direct split files.",
    )
    parser.add_argument(
        "--pretrain_data_ids",
        nargs="*",
        default=[
            "CWRU",
            "FEMTO",
            # "XJTUSY",
            # "KAIST1",
            # "KAIST2",
            # "KAIST3",
            # "MFPT",
            "HITSM_SpectraQuest",
            "HITSM_self_built",
            # "TORINO",
            # "HUST_Bearing",
            # "HUST_Motor",
            # "MCC5-THU-Gearbox",
            
            # "HUST_Gearbox",
            # "MCC5-THU-Motor",
            # "UO",
            # "IMS_FD",
            # "WT",
        ],
        help="Dataset folders under pretrain_data_dir. Empty means auto-detect all.",
    )
    parser.add_argument(
        "--finetune_data_ids",
        nargs="*",
        default=["PU", "SEU_Bearing", "SEU_Gear", "HUST_Gearbox", "MCC5-THU-Motor", "M01", "M02", "M03"],
        help="Dataset folders under finetune_data_dir. Empty means auto-detect all.",
    )
    parser.add_argument(
        "--finetune_shot",
        type=int,
        default=0,
        help=(
            "Use train_<K>shot.h5/parquet for fine-tuning when K > 0. "
            "The default 0 keeps the legacy train_1p, then train fallback."
        ),
    )

    add_data_arguments(parser)
    add_model_arguments(parser)
    add_pretraining_arguments(parser)
    add_optimization_arguments(parser)
    add_runtime_arguments(parser)

    return parser


def _valid_config_dests(parser):
    return {
        action.dest
        for action in parser._actions
        if action.dest != argparse.SUPPRESS
    }


def _filtered_config(config, parser):
    valid_dests = _valid_config_dests(parser)
    return {
        key: value
        for key, value in dict(config or {}).items()
        if key in valid_dests
    }


def _apply_config_defaults(parser, config):
    config = _filtered_config(config, parser)
    if config:
        parser.set_defaults(**config)


def _relative_config_path(config_path, path):
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(os.path.abspath(config_path)), path)


def _load_config_with_base(path, seen=None):
    if not path:
        return {}
    path = os.path.abspath(str(path))
    seen = set(seen or [])
    if path in seen:
        raise ValueError("Recursive base_config reference: %s" % path)
    seen.add(path)

    config = load_yaml_config(path)
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping: %s" % path)

    merged = {}
    base_config = config.get("base_config")
    if base_config:
        merged.update(
            _load_config_with_base(
                _relative_config_path(path, base_config),
                seen=seen,
            )
        )

    local_config = {
        key: value
        for key, value in config.items()
        if key != "base_config"
    }
    merged.update(local_config)
    return merged


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = build_parser()
    config_args, _ = parser.parse_known_args(argv)
    config = _load_config_with_base(config_args.config)
    _apply_config_defaults(parser, config)
    return parser.parse_args(argv)


def _sweep_experiments(sweep):
    experiments = sweep.get("experiments", sweep.get("runs", None))
    matrix = sweep.get("matrix", None)
    if matrix is not None:
        matrix_experiments = _matrix_experiments(matrix)
        if experiments is None:
            experiments = matrix_experiments
        else:
            experiments = list(experiments) + matrix_experiments
    if experiments is None:
        raise ValueError("sweep_config must contain 'experiments', 'runs', or 'matrix'")
    if not isinstance(experiments, list) or len(experiments) == 0:
        raise ValueError("sweep experiments must be a non-empty list")
    return experiments


def _matrix_experiments(matrix):
    if not isinstance(matrix, dict) or not matrix:
        raise ValueError("sweep matrix must be a non-empty mapping")
    keys = []
    values = []
    for key, choices in matrix.items():
        if not isinstance(choices, list) or len(choices) == 0:
            raise ValueError("sweep matrix values must be non-empty lists")
        keys.append(str(key))
        values.append(choices)

    experiments = []
    for combo in itertools.product(*values):
        overrides = dict(zip(keys, combo))
        name_parts = [
            "%s_%s" % (key, str(value))
            for key, value in overrides.items()
        ]
        experiments.append(
            {
                "name": "__".join(name_parts),
                "overrides": overrides,
            }
        )
    return experiments


def _experiment_overrides(experiment):
    if not isinstance(experiment, dict):
        raise ValueError("Each sweep experiment must be a mapping")
    if "overrides" in experiment:
        overrides = experiment["overrides"]
        if not isinstance(overrides, dict):
            raise ValueError("Sweep experiment 'overrides' must be a mapping")
        return str(experiment.get("name", "")), dict(overrides)
    name = str(experiment.get("name", ""))
    overrides = {
        key: value
        for key, value in experiment.items()
        if key != "name"
    }
    return name, overrides


def _sweep_relative_path(sweep_path, path):
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.join(os.path.dirname(os.path.abspath(sweep_path)), path)


def parse_run_args(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    base_parser = build_parser()
    sweep_args, _ = base_parser.parse_known_args(argv)
    if not sweep_args.sweep_config:
        return [parse_args(argv)]

    sweep = load_yaml_config(sweep_args.sweep_config)
    if not isinstance(sweep, dict):
        raise ValueError("sweep_config must be a YAML mapping")

    experiments = _sweep_experiments(sweep)
    base_defaults = {}
    if sweep_args.config:
        base_defaults.update(_load_config_with_base(sweep_args.config))
    if sweep.get("base_config"):
        base_defaults.update(
            _load_config_with_base(
                _sweep_relative_path(sweep_args.sweep_config, sweep["base_config"])
            )
        )
    if sweep.get("base"):
        if not isinstance(sweep["base"], dict):
            raise ValueError("sweep base must be a mapping")
        base_defaults.update(sweep["base"])

    parsed_runs = []
    total = len(experiments)
    for index, experiment in enumerate(experiments, start=1):
        name, overrides = _experiment_overrides(experiment)
        defaults = dict(base_defaults)
        experiment_config = str(overrides.get("config", "") or "").strip()
        if experiment_config:
            experiment_config = _sweep_relative_path(
                sweep_args.sweep_config,
                experiment_config,
            )
            defaults.update(_load_config_with_base(experiment_config))
            overrides["config"] = experiment_config
        defaults.update(overrides)

        parser = build_parser()
        _apply_config_defaults(parser, defaults)
        args = parser.parse_args(argv)
        args._sweep_index = index
        args._sweep_total = total
        args._sweep_name = name
        parsed_runs.append(args)
    return parsed_runs


def _parse_devices(devices):
    if not devices:
        return []
    return [device.strip() for device in devices.split(",") if device.strip()]


def _ddp_worker(local_rank, args):
    world_size = len(args._device_ids)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ.setdefault("MASTER_ADDR", args.master_addr)
    os.environ.setdefault("MASTER_PORT", str(args.master_port))
    run(args)
 

def launch_or_run(args):
    device_ids = _parse_devices(args.devices)

    if "WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        run(args)
        return

    if len(device_ids) == 0:
        run(args)
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(device_ids)
    if len(device_ids) == 1:
        args.device = "cuda:0"
        run(args)
        return

    args._device_ids = device_ids
    mp.spawn(
        _ddp_worker,
        args=(args,),
        nprocs=len(device_ids),
        join=True,
    )


if __name__ == "__main__":
    runs = parse_run_args()
    for args in runs:
        if len(runs) > 1:
            label = getattr(args, "_sweep_name", "") or "experiment_%d" % args._sweep_index
            print(
                "Sweep %d/%d: %s"
                % (args._sweep_index, args._sweep_total, label)
            )
        launch_or_run(args)
