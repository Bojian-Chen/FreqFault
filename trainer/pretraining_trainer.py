import copy
import os

import torch

from model.mae import MaskedAutoencoderTimeSeries
from model.model_unifault import Transformer_bkbone
from utils.checkpoint import save_checkpoint
from utils.losses import NTXentLoss
from utils.model_summary import print_model_summary
from utils.precision import autocast_context
from utils.precision import make_grad_scaler
from utils.precision import optimizer_step
from utils.progress import iter_batches
from utils.scheduler import build_scheduler


def _batch_to_x(batch, device):
    if isinstance(batch, (list, tuple)):
        x = batch[0]
    elif isinstance(batch, dict):
        x = batch["x"]
    else:
        x = batch
    return x.float().to(device)


def _build_model(args):
    if args.pretrain_method == "mae":
        return MaskedAutoencoderTimeSeries(args)

    model_args = copy.copy(args)
    model_args.num_classes = args.projection_dim
    return Transformer_bkbone(model_args)


def _compute_loss(args, model, criterion, x):
    if args.pretrain_method == "mae":
        loss, _, _ = model(x)
        return loss

    z1, z2 = model.cl_pretrain(x)
    return criterion(z1, z2)


def _effective_steps(loader, limit):
    if limit > 0:
        return min(len(loader), limit)
    return len(loader)


def _run_epoch(args, model, loader, device, epoch, total_epochs,
               optimizer=None, scaler=None, scheduler=None,
               trainable_parameters=None):
    is_train = optimizer is not None
    model.train(is_train)
    criterion = NTXentLoss(args.temperature)
    total_loss = 0.0
    total_batches = 0
    limit = args.limit_train_batches if is_train else args.limit_val_batches
    phase = "train" if is_train else "val"
    description = "Pretrain %s %03d/%03d" % (phase, epoch, total_epochs)

    for _, batch, progress_bar in iter_batches(loader, limit, description):
        x = _batch_to_x(batch, device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args, device):
                loss = _compute_loss(args, model, criterion, x)
            optimizer_step(
                loss,
                optimizer,
                scaler,
                parameters=trainable_parameters,
                grad_clip_val=args.gradient_clip_val,
            )
            if scheduler is not None:
                scheduler.step()
        else:
            with torch.no_grad():
                with autocast_context(args, device):
                    loss = _compute_loss(args, model, criterion, x)

        total_loss += loss.detach().item()
        total_batches += 1
        progress_bar.set_postfix(loss="%.4f" % (total_loss / total_batches))

    if total_batches == 0:
        raise RuntimeError("No batches were processed during pretraining")
    return total_loss / total_batches


def train_pretraining(args, train_loader, val_loader, device):
    if args.pretrain_epochs <= 0:
        return {"best_path": "", "last_path": ""}

    model = _build_model(args).to(device)
    print_model_summary(
        model,
        name="pretraining-%s" % args.pretrain_method,
        save_path=os.path.join(args.pretrain_dir, "model_summary.txt"),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(
        args,
        optimizer,
        steps_per_epoch=_effective_steps(train_loader, args.limit_train_batches),
        num_epochs=args.pretrain_epochs,
    )
    scaler = make_grad_scaler(args, device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]

    best_loss = float("inf")
    best_path = os.path.join(args.pretrain_dir, "best_pretrain.pt")
    last_path = os.path.join(args.pretrain_dir, "last_pretrain.pt")
    for epoch in range(1, args.pretrain_epochs + 1):
        train_loss = _run_epoch(
            args,
            model,
            train_loader,
            device,
            epoch,
            args.pretrain_epochs,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            trainable_parameters=trainable_parameters,
        )
        if val_loader is not None:
            val_loss = _run_epoch(
                args,
                model,
                val_loader,
                device,
                epoch,
                args.pretrain_epochs,
            )
        else:
            val_loss = train_loss

        print(
            "Pretrain epoch %03d/%03d | train_loss %.6f | val_loss %.6f"
            % (epoch, args.pretrain_epochs, train_loss, val_loss)
        )

        epoch_path = os.path.join(args.pretrain_dir, "pretrain-epoch=%03d.pt" % epoch)
        save_checkpoint(
            epoch_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metric=val_loss,
            args=args,
            extra={"pretrain_method": args.pretrain_method},
        )
        save_checkpoint(
            last_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            metric=val_loss,
            args=args,
            extra={"pretrain_method": args.pretrain_method},
        )
        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                best_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metric=val_loss,
                args=args,
                extra={"pretrain_method": args.pretrain_method},
            )

    return {"best_path": best_path, "last_path": last_path}
