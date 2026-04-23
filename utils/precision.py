from contextlib import nullcontext

import torch


class NoOpGradScaler:
    def is_enabled(self):
        return False


def precision_enabled(args, device):
    return device.type == "cuda" and args.precision in ["fp16", "bf16"]


def precision_dtype(args):
    if args.precision == "fp16":
        return torch.float16
    if args.precision == "bf16":
        return torch.bfloat16
    return torch.float32


def autocast_context(args, device):
    if not precision_enabled(args, device):
        return nullcontext()

    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=precision_dtype(args))

    return torch.cuda.amp.autocast(dtype=precision_dtype(args))


def make_grad_scaler(args, device):
    enabled = device.type == "cuda" and args.precision == "fp16"
    if not enabled:
        return NoOpGradScaler()

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)

    return torch.cuda.amp.GradScaler(enabled=True)


def optimizer_step(loss, optimizer, scaler):
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()


def precision_summary(args, device):
    if precision_enabled(args, device):
        return "%s enabled" % args.precision
    if args.precision in ["fp16", "bf16"]:
        return "%s requested, disabled on %s" % (args.precision, device.type)
    return "fp32"
