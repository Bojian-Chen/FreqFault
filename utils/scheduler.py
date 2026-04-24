import math

import torch


def build_scheduler(args, optimizer, steps_per_epoch, num_epochs):
    if args.lr_scheduler == "none":
        return None

    total_steps = max(1, int(steps_per_epoch) * int(num_epochs))
    warmup_steps = int(total_steps * float(args.warmup_ratio))

    def lr_lambda(current_step):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))

        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
