import os

import numpy as np
import torch
import torch.nn as nn

from model.factory import build_model
from utils.checkpoint import load_checkpoint
from utils.checkpoint import load_matching_weights
from utils.checkpoint import save_checkpoint
from utils.data_loader import apply_gpu_fft_batch
from utils.distributed import barrier
from utils.distributed import base_model
from utils.distributed import is_distributed
from utils.distributed import is_main_process
from utils.distributed import reduce_sum_tensor
from utils.distributed import set_sampler_epoch
from utils.distributed import wrap_model
from utils.losses import classification_loss
from utils.model_summary import print_model_summary
from utils.precision import autocast_context
from utils.precision import make_grad_scaler
from utils.precision import optimizer_step
from utils.progress import iter_batches
from utils.run_logging import run_core_lines
from utils.scheduler import build_scheduler


class _FinetuneDDPAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.classify(x)


def _save_finetune_result(path, args, best_val_f1, best_path, test_metrics):
    lines = run_core_lines(args) + [
        "result_stage: finetune",
        "best_val_macro_f1: %.6f" % best_val_f1,
        "best_checkpoint: %s" % best_path,
    ]
    if test_metrics:
        lines.extend([
            "test_loss: %.6f" % test_metrics["loss"],
            "test_accuracy: %.6f" % test_metrics["accuracy"],
            "test_macro_f1: %.6f" % test_metrics["macro_f1"],
        ])

    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def _batch_to_xy(batch, device, args):
    if isinstance(batch, dict):
        if "time_x" in batch or "freq_x" in batch or "stft_x" in batch:
            moved = {}
            for key, value in batch.items():
                if not torch.is_tensor(value):
                    moved[key] = value
                elif key in ["time_x", "freq_x", "stft_x", "stft_freqs"]:
                    moved[key] = value.float().to(device)
                else:
                    moved[key] = value.to(device)
            moved = apply_gpu_fft_batch(moved, args)
            y = moved["y"]
            if y.ndim > 1:
                y = y.argmax(dim=1)
            return moved, y.long()
        x = batch["x"]
        y = batch["y"]
    else:
        x, y = batch[:2]

    x = x.float().to(device)
    y = y.to(device)
    if y.ndim > 1:
        y = y.argmax(dim=1)
    return x, y.long()


def _macro_f1_from_confusion(confusion):
    f1_scores = []
    for class_id in range(confusion.size(0)):
        tp = confusion[class_id, class_id].item()
        fp = confusion[:, class_id].sum().item() - tp
        fn = confusion[class_id, :].sum().item() - tp
        denominator = 2 * tp + fp + fn
        if denominator == 0:
            f1_scores.append(0.0)
        else:
            f1_scores.append((2 * tp) / denominator)
    return float(np.mean(f1_scores))


def _effective_steps(loader, limit):
    if limit > 0:
        return min(len(loader), limit)
    return len(loader)


def _freeze_pretraining_projectors(model):
    frozen = 0
    for module_name in ["time_projector", "freq_projector", "stft_projector", "instance_head", "cluster_head"]:
        module = getattr(model, module_name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            parameter.requires_grad = False
            frozen += parameter.numel()
    return frozen


def _run_epoch(args, model, loader, device, phase, epoch=None,
               total_epochs=None, optimizer=None, scaler=None,
               scheduler=None, trainable_parameters=None,
               return_outputs=False):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    total_correct = 0
    all_preds = []
    all_targets = []

    if phase == "train":
        limit = args.limit_train_batches
    elif phase == "test":
        limit = args.limit_test_batches
    else:
        limit = args.limit_val_batches

    if phase == "test":
        description = "Finetune test"
    else:
        description = "Finetune %s %03d/%03d" % (phase, epoch, total_epochs)

    if is_train:
        set_sampler_epoch(loader, epoch)

    confusion = torch.zeros(
        args.num_classes,
        args.num_classes,
        device=device,
        dtype=torch.float64,
    )

    for _, batch, progress_bar in iter_batches(
        loader,
        limit,
        description,
        enabled=is_main_process(),
    ):
        x, y = _batch_to_xy(batch, device, args)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args, device):
                if is_distributed():
                    logits = model(x)
                else:
                    logits = model.classify(x)
                loss = classification_loss(logits, y)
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
                    if is_distributed():
                        logits = model(x)
                    else:
                        logits = model.classify(x)
                    loss = classification_loss(logits, y)

        preds = logits.argmax(dim=1)
        batch_size = y.size(0)
        total_loss += loss.detach().item() * batch_size
        total_samples += batch_size
        total_correct += (preds == y).sum().item()
        all_preds.append(preds.detach().cpu())
        all_targets.append(y.detach().cpu())
        valid = (y >= 0) & (y < args.num_classes)
        flat_indices = y[valid] * args.num_classes + preds[valid]
        confusion += torch.bincount(
            flat_indices,
            minlength=args.num_classes * args.num_classes,
        ).view(args.num_classes, args.num_classes).to(dtype=confusion.dtype)
        progress_bar.set_postfix(
            loss="%.4f" % (total_loss / total_samples),
            acc="%.4f" % (total_correct / total_samples),
        )

    totals = torch.tensor(
        [total_loss, float(total_samples), float(total_correct)],
        device=device,
        dtype=torch.float64,
    )
    reduce_sum_tensor(totals)
    reduce_sum_tensor(confusion)
    total_loss = float(totals[0].item())
    total_samples = int(totals[1].item())
    total_correct = int(totals[2].item())

    if total_samples == 0:
        raise RuntimeError("No batches were processed during fine-tuning")

    metrics = {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "macro_f1": _macro_f1_from_confusion(confusion.detach().cpu()),
    }
    if return_outputs:
        preds_np = torch.cat(all_preds).numpy()
        targets_np = torch.cat(all_targets).numpy()
        metrics["preds"] = preds_np
        metrics["targets"] = targets_np
    return metrics


def train_finetuning(args, train_loader, val_loader, test_loader, device,
                     pretrained_path=""):
    model = build_model(args).to(device)
    if is_main_process():
        print_model_summary(
            model,
            name="fine-tuning",
            save_path=(
                os.path.join(args.finetune_dir, "model_summary.txt")
                if getattr(args, "save_logs", True)
                else None
            ),
        )

    if pretrained_path:
        load_matching_weights(model, pretrained_path, map_location=device)

    frozen_projector_params = _freeze_pretraining_projectors(model)
    if frozen_projector_params > 0 and is_main_process():
        print(
            "Frozen %d pretraining projector parameters for fine-tuning."
            % frozen_projector_params
        )
    if is_distributed():
        model = wrap_model(_FinetuneDDPAdapter(model), device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = build_scheduler(
        args,
        optimizer,
        steps_per_epoch=_effective_steps(train_loader, args.limit_train_batches),
        num_epochs=args.finetune_epochs,
    )
    scaler = make_grad_scaler(args, device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    save_artifacts = bool(getattr(args, "save_logs", True))

    best_f1 = -1.0
    best_path = os.path.join(args.finetune_dir, "best_finetune.pt") if save_artifacts else ""
    best_train_acc = -1.0
    train_acc_wait = 0
    validate_every_epoch = int(getattr(args, "train_acc_patience_before_val", 5)) <= 0
    val_checks_without_improvement = 0
    ran_validation = False

    for epoch in range(1, args.finetune_epochs + 1):
        train_metrics = _run_epoch(
            args,
            model,
            train_loader,
            device,
            phase="train",
            epoch=epoch,
            total_epochs=args.finetune_epochs,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            trainable_parameters=trainable_parameters,
        )
        if train_metrics["accuracy"] > best_train_acc:
            best_train_acc = train_metrics["accuracy"]
            train_acc_wait = 0
        else:
            train_acc_wait += 1

        if (
            not validate_every_epoch and
            train_acc_wait >= int(getattr(args, "train_acc_patience_before_val", 5))
        ):
            validate_every_epoch = True
            if is_main_process():
                print(
                    "Train accuracy has not improved for %d epochs; "
                    "running validation every epoch from now on."
                    % train_acc_wait
                )

        val_metrics = None
        if validate_every_epoch:
            val_metrics = _run_epoch(
                args,
                model,
                val_loader,
                device,
                phase="val",
                epoch=epoch,
                total_epochs=args.finetune_epochs,
            )
            ran_validation = True

        if is_main_process():
            if val_metrics is None:
                print(
                    "Finetune epoch %03d/%03d | "
                    "train_loss %.6f acc %.4f f1 %.4f | val skipped"
                    % (
                        epoch,
                        args.finetune_epochs,
                        train_metrics["loss"],
                        train_metrics["accuracy"],
                        train_metrics["macro_f1"],
                    )
                )
            else:
                print(
                    "Finetune epoch %03d/%03d | "
                    "train_loss %.6f acc %.4f f1 %.4f | "
                    "val_loss %.6f acc %.4f f1 %.4f"
                    % (
                        epoch,
                        args.finetune_epochs,
                        train_metrics["loss"],
                        train_metrics["accuracy"],
                        train_metrics["macro_f1"],
                        val_metrics["loss"],
                        val_metrics["accuracy"],
                        val_metrics["macro_f1"],
                    )
                )

        if val_metrics is not None:
            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                val_checks_without_improvement = 0
                if is_main_process() and save_artifacts:
                    save_checkpoint(
                        best_path,
                        base_model(model),
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        metric=val_metrics["macro_f1"],
                        args=args,
                    )
            else:
                val_checks_without_improvement += 1
        barrier()

        if (
            ran_validation and
            args.early_stopping_patience > 0 and
            val_checks_without_improvement >= args.early_stopping_patience
        ):
            if is_main_process():
                print(
                    "Early stopping triggered after %d validation checks without improvement."
                    % val_checks_without_improvement
                )
            break

    barrier()
    if not ran_validation:
        val_metrics = _run_epoch(
            args,
            model,
            val_loader,
            device,
            phase="val",
            epoch=args.finetune_epochs,
            total_epochs=args.finetune_epochs,
        )
        best_f1 = val_metrics["macro_f1"]
        if is_main_process() and save_artifacts:
            save_checkpoint(
                best_path,
                base_model(model),
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=args.finetune_epochs,
                metric=best_f1,
                args=args,
            )
        barrier()

    if save_artifacts:
        checkpoint = load_checkpoint(best_path, map_location=device)
        base_model(model).load_state_dict(checkpoint["model"])

    if test_loader is not None:
        test_metrics = _run_epoch(
            args,
            model,
            test_loader,
            device,
            phase="test",
            return_outputs=False,
        )
        if is_main_process():
            print(
                "Test | loss %.6f acc %.4f f1 %.4f"
                % (
                    test_metrics["loss"],
                    test_metrics["accuracy"],
                    test_metrics["macro_f1"],
                )
            )
    else:
        test_metrics = {}

    if is_main_process() and save_artifacts:
        _save_finetune_result(
            os.path.join(args.finetune_dir, "final_result.txt"),
            args,
            best_f1,
            best_path,
            test_metrics,
        )
    barrier()
    return {
        "best_path": best_path,
        "best_val_f1": best_f1,
        "test_metrics": test_metrics,
    }
