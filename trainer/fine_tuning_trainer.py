import os

import numpy as np
import torch

from model.factory import build_model
from utils.checkpoint import load_checkpoint
from utils.checkpoint import load_matching_weights
from utils.checkpoint import save_checkpoint
from utils.losses import classification_loss
from utils.model_summary import print_model_summary
from utils.precision import autocast_context
from utils.precision import make_grad_scaler
from utils.precision import optimizer_step
from utils.progress import iter_batches
from utils.scheduler import build_scheduler


def _save_finetune_result(path, best_val_f1, best_path, test_metrics):
    lines = [
        "stage: finetune",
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


def _batch_to_xy(batch, device):
    freq_mask = None
    if isinstance(batch, dict):
        if "time_x" in batch and "freq_x" in batch:
            moved = {}
            for key, value in batch.items():
                if not torch.is_tensor(value):
                    moved[key] = value
                elif key in ["time_x", "freq_x"]:
                    moved[key] = value.float().to(device)
                else:
                    moved[key] = value.to(device)
            y = moved["y"]
            if y.ndim > 1:
                y = y.argmax(dim=1)
            return moved, y.long(), None
        x = batch["x"]
        y = batch["y"]
        freq_mask = batch.get("freq_mask")
    else:
        x, y = batch[:2]

    x = x.float().to(device)
    y = y.to(device)
    if freq_mask is not None:
        freq_mask = freq_mask.to(device)
    if y.ndim > 1:
        y = y.argmax(dim=1)
    return x, y.long(), freq_mask


def macro_f1_score(targets, preds, num_classes):
    f1_scores = []
    for class_id in range(num_classes):
        pred_is_class = preds == class_id
        target_is_class = targets == class_id

        tp = np.logical_and(pred_is_class, target_is_class).sum()
        fp = np.logical_and(pred_is_class, np.logical_not(target_is_class)).sum()
        fn = np.logical_and(np.logical_not(pred_is_class), target_is_class).sum()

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

    for _, batch, progress_bar in iter_batches(loader, limit, description):
        x, y, freq_mask = _batch_to_xy(batch, device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args, device):
                if getattr(args, "model_arch", "unifault") == "timefreq_moe":
                    logits = model.classify(x)
                elif getattr(args, "model_arch", "unifault") == "freq_moe":
                    logits = model.classify(x, freq_mask=freq_mask)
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
                    if getattr(args, "model_arch", "unifault") == "timefreq_moe":
                        logits = model.classify(x)
                    elif getattr(args, "model_arch", "unifault") == "freq_moe":
                        logits = model.classify(x, freq_mask=freq_mask)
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
        progress_bar.set_postfix(
            loss="%.4f" % (total_loss / total_samples),
            acc="%.4f" % (total_correct / total_samples),
        )

    if total_samples == 0:
        raise RuntimeError("No batches were processed during fine-tuning")

    preds_np = torch.cat(all_preds).numpy()
    targets_np = torch.cat(all_targets).numpy()
    metrics = {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "macro_f1": macro_f1_score(targets_np, preds_np, args.num_classes),
    }
    if return_outputs:
        metrics["preds"] = preds_np
        metrics["targets"] = targets_np
    return metrics


def train_finetuning(args, train_loader, val_loader, test_loader, device,
                     pretrained_path=""):
    model = build_model(args).to(device)
    print_model_summary(
        model,
        name="fine-tuning",
        save_path=os.path.join(args.finetune_dir, "model_summary.txt"),
    )

    if pretrained_path:
        load_matching_weights(model, pretrained_path, map_location=device)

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

    best_f1 = -1.0
    best_path = os.path.join(args.finetune_dir, "best_finetune.pt")
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }
    epochs_without_improvement = 0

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
        val_metrics = _run_epoch(
            args,
            model,
            val_loader,
            device,
            phase="val",
            epoch=epoch,
            total_epochs=args.finetune_epochs,
        )

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_accuracy"].append(train_metrics["accuracy"])
        history["val_accuracy"].append(val_metrics["accuracy"])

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

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            save_checkpoint(
                best_path,
                model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metric=val_metrics["macro_f1"],
                args=args,
            )
        else:
            epochs_without_improvement += 1

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            print(
                "Early stopping triggered after %d epochs without improvement."
                % epochs_without_improvement
            )
            break

    checkpoint = load_checkpoint(best_path, map_location=device)
    model.load_state_dict(checkpoint["model"])

    if test_loader is not None:
        test_metrics = _run_epoch(
            args,
            model,
            test_loader,
            device,
            phase="test",
            return_outputs=False,
        )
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

    _save_finetune_result(
        os.path.join(args.finetune_dir, "final_result.txt"),
        best_f1,
        best_path,
        test_metrics,
    )
    return {
        "best_path": best_path,
        "best_val_f1": best_f1,
        "test_metrics": test_metrics,
    }
