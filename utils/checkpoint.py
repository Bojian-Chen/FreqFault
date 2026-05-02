import os
from argparse import Namespace

import torch


def args_to_dict(args):
    if args is None:
        return {}
    if isinstance(args, Namespace) or hasattr(args, "__dict__"):
        return vars(args).copy()
    if isinstance(args, dict):
        return args.copy()
    return dict(args)


def save_checkpoint(path, model, optimizer=None, scheduler=None, epoch=0, metric=None,
                    args=None, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "model": model.state_dict(),
        "epoch": epoch,
        "metric": metric,
        "args": args_to_dict(args),
    }
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    if extra is not None:
        checkpoint["extra"] = extra

    torch.save(checkpoint, path)


def load_checkpoint(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError as error:
        if "weights_only" not in str(error):
            raise
        return torch.load(path, map_location=map_location)


def _get_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            return checkpoint["model"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
    return checkpoint


def _candidate_keys(key):
    prefixes = [
        "module.",
        "model.",
        "encoder.",
        "model.encoder.",
        "model.model.",
        "model.encoder.encoder.",
    ]

    keys = [key]
    for prefix in prefixes:
        if key.startswith(prefix):
            keys.append(key[len(prefix):])
    return keys


def load_matching_weights(model, checkpoint_path, map_location="cpu"):
    checkpoint = load_checkpoint(checkpoint_path, map_location=map_location)
    checkpoint_state = _get_state_dict(checkpoint)
    model_state = model.state_dict()

    matched = {}
    for old_key, value in checkpoint_state.items():
        for new_key in _candidate_keys(old_key):
            if new_key in model_state and model_state[new_key].shape == value.shape:
                matched[new_key] = value
                break

    model.load_state_dict(matched, strict=False)
    print(
        "Loaded %d/%d matching tensors from %s"
        % (len(matched), len(model_state), checkpoint_path)
    )
    return matched
