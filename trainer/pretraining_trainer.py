import os

import torch

from model.factory import build_model
from utils.checkpoint import save_checkpoint
from utils.losses import NTXentLoss
from utils.model_summary import print_model_summary
from utils.precision import autocast_context
from utils.precision import make_grad_scaler
from utils.precision import optimizer_step
from utils.progress import iter_batches
from utils.run_logging import run_core_lines
from utils.scheduler import build_scheduler


def _save_pretrain_result(path, args, best_loss, best_path):
    lines = run_core_lines(args) + [
        "result_stage: pretrain",
        "pretrain_method: %s" % args.pretrain_method,
        "best_val_loss: %.6f" % best_loss,
        "best_checkpoint: %s" % best_path,
    ]
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def _batch_to_x(batch, device):
    freq_mask = None
    if isinstance(batch, (list, tuple)):
        x = batch[0]
    elif isinstance(batch, dict):
        if "time_x" in batch or "freq_x" in batch:
            moved = {}
            for key, value in batch.items():
                if not torch.is_tensor(value):
                    moved[key] = value
                elif key in ["time_x", "freq_x"]:
                    moved[key] = value.float().to(device)
                else:
                    moved[key] = value.to(device)
            return moved, None
        x = batch["x"]
        freq_mask = batch.get("freq_mask")
    else:
        x = batch
    x = x.float().to(device)
    if freq_mask is not None:
        freq_mask = freq_mask.to(device)
    return x, freq_mask


def _compute_loss(args, model, criterion, x, freq_mask=None):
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
        x, freq_mask = _batch_to_x(batch, device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args, device):
                loss = _compute_loss(args, model, criterion, x, freq_mask=freq_mask)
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
                    loss = _compute_loss(args, model, criterion, x, freq_mask=freq_mask)

        total_loss += loss.detach().item()
        total_batches += 1
        progress_bar.set_postfix(loss="%.4f" % (total_loss / total_batches))

    if total_batches == 0:
        raise RuntimeError("No batches were processed during pretraining")
    return total_loss / total_batches


def train_pretraining(args, train_loader, val_loader, device):
    if args.pretrain_epochs <= 0:
        return {"best_path": ""}

    if (
        args.pretrain_method == "mae" and
        getattr(args, "model_arch", "unifault") in ["time_only", "freq_only", "timefreq"]
    ):
        raise ValueError("%s does not support MAE pretraining" % args.model_arch)

    if args.pretrain_method == "contrastive":
        if getattr(args, "model_arch", "unifault") in ["time_only", "freq_only", "timefreq"]:
            pretrain_num_classes = 0
        else:
            pretrain_num_classes = args.projection_dim
    else:
        pretrain_num_classes = args.num_classes
    model = build_model(
        args,
        num_classes=pretrain_num_classes,
        for_pretraining=True,
    ).to(device)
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

    _save_pretrain_result(
        os.path.join(args.pretrain_dir, "final_result.txt"),
        args,
        best_loss,
        best_path,
    )
    return {"best_path": best_path}
