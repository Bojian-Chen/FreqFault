import argparse
import os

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
        ],
        default="timefreq",
        help=(
            "Backbone architecture: unifault, time_only, freq_only, "
            "timefreq, stft_vit, or TF-ProFM."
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
            "XJTUSY",
            "KAIST1",
            "KAIST2",
            "KAIST3",
            "MFPT",
            "HITSM_SpectraQuest",
            "HITSM_self_built",
            "TORINO",
            "HUST_Bearing",
            "HUST_Motor",
            "MCC5-THU-Gearbox",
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
        default=["PU", "SEU_Bearing", "SEU_Gearbox", "HUST_Gearbox", "MCC5-THU-Motor", "M01", "M02", "M03"],
        help="Dataset folders under finetune_data_dir. Empty means auto-detect all.",
    )

    add_data_arguments(parser)
    add_model_arguments(parser)
    add_pretraining_arguments(parser)
    add_optimization_arguments(parser)
    add_runtime_arguments(parser)

    return parser


def parse_args():
    parser = build_parser()
    config_args, _ = parser.parse_known_args()
    config = load_yaml_config(config_args.config)
    if config:
        valid_dests = {
            action.dest
            for action in parser._actions
            if action.dest != argparse.SUPPRESS
        }
        config = {
            key: value
            for key, value in config.items()
            if key in valid_dests
        }
        parser.set_defaults(**config)
    return parser.parse_args()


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
    launch_or_run(parse_args())
