import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def distributed_requested():
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def init_distributed(args):
    args.distributed = distributed_requested()
    args.rank = 0
    args.local_rank = 0
    args.world_size = 1

    if not args.distributed:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA devices")

    args.rank = int(os.environ["RANK"])
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")


def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    return (not is_distributed()) or dist.get_rank() == 0


def barrier():
    if is_distributed():
        dist.barrier()


def broadcast_object(value, src=0):
    if not is_distributed():
        return value
    objects = [value]
    dist.broadcast_object_list(objects, src=src)
    return objects[0]


def get_world_size():
    if not is_distributed():
        return 1
    return dist.get_world_size()


def get_rank():
    if not is_distributed():
        return 0
    return dist.get_rank()


def select_device(args):
    if is_distributed():
        return torch.device("cuda:%d" % args.local_rank)
    if args.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(args.device)


def per_rank_batch_size(global_batch_size):
    world_size = get_world_size()
    return max(1, int(global_batch_size + world_size - 1) // world_size)


def unwrap_model(model):
    if isinstance(model, DistributedDataParallel):
        return model.module
    return model


def base_model(model):
    model = unwrap_model(model)
    if hasattr(model, "model"):
        return model.model
    return model


def wrap_model(model, device):
    if not is_distributed():
        return model
    return DistributedDataParallel(
        model,
        device_ids=[device.index],
        output_device=device.index,
        find_unused_parameters=False,
    )


def reduce_sum_tensor(tensor):
    if is_distributed():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def set_sampler_epoch(loader, epoch):
    sampler = getattr(loader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)
