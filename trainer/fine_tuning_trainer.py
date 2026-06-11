import csv
import os

import numpy as np
import torch
import torch.nn as nn

from model.factory import build_model
from utils.checkpoint import load_checkpoint
from utils.checkpoint import load_matching_weights
from utils.checkpoint import save_checkpoint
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


def _save_knn_result(
    path,
    args,
    pretrained_path,
    reference_samples,
    effective_neighbors,
    test_metrics,
):
    lines = run_core_lines(args) + [
        "result_stage: knn",
        "knn_reference_split: %s"
        % getattr(args, "knn_reference_split", "val"),
        "knn_reference_samples: %d" % reference_samples,
        "knn_effective_neighbors: %d" % effective_neighbors,
        "feature_checkpoint: %s" % (pretrained_path or "random initialization"),
        "test_loss: %.6f" % test_metrics["loss"],
        "test_accuracy: %.6f" % test_metrics["accuracy"],
        "test_macro_f1: %.6f" % test_metrics["macro_f1"],
    ]
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def _save_knn_predictions(path, targets, predictions):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_index", "target", "prediction", "correct"],
        )
        writer.writeheader()
        for index, (target, prediction) in enumerate(zip(targets, predictions)):
            writer.writerow(
                {
                    "sample_index": index,
                    "target": int(target),
                    "prediction": int(prediction),
                    "correct": int(target == prediction),
                }
            )


def _batch_to_xy(batch, device, args):
    if isinstance(batch, dict):
        if "time_x" in batch or "freq_x" in batch or "stft_x" in batch:
            moved = {}
            for key, value in batch.items():
                if not torch.is_tensor(value):
                    moved[key] = value
                elif key in [
                    "time_x",
                    "freq_x",
                    "freq_tail_stats",
                    "stft_x",
                    "stft_freqs",
                ]:
                    moved[key] = value.float().to(device)
                else:
                    moved[key] = value.to(device)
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


def _collect_knn_features(args, model, loader, device, phase):
    model.eval()
    features = []
    targets = []
    if phase == "test":
        limit = args.limit_test_batches
    elif phase == "train":
        limit = args.limit_train_batches
    else:
        limit = args.limit_val_batches
    description = "KNN %s features" % phase
    feature_space = str(getattr(args, "knn_feature_space", "backbone"))

    for _, batch, _ in iter_batches(
        loader,
        limit,
        description,
        enabled=is_main_process(),
    ):
        x, y = _batch_to_xy(batch, device, args)
        with torch.no_grad():
            with autocast_context(args, device):
                if feature_space == "backbone":
                    batch_features = model.classify(x)
                elif feature_space == "projector":
                    if not hasattr(model, "projector_features"):
                        raise ValueError(
                            "knn_feature_space=projector is not supported by %s"
                            % type(model).__name__
                        )
                    batch_features = model.projector_features(x)
                else:
                    raise ValueError(
                        "Unsupported knn_feature_space: %s" % feature_space
                    )
        if batch_features.ndim != 2:
            raise ValueError(
                "KNN features must have shape [B, D], got %s"
                % (tuple(batch_features.shape),)
            )
        features.append(batch_features.detach().float().cpu())
        targets.append(y.detach().cpu())

    if not features:
        raise RuntimeError("No batches were processed for KNN %s features" % phase)
    return torch.cat(features, dim=0), torch.cat(targets, dim=0)


def _knn_metrics(args, reference_features, reference_targets,
                 query_features, query_targets, device):
    neighbors = int(getattr(args, "knn_neighbors", 5))
    if neighbors <= 0:
        raise ValueError("knn_neighbors must be > 0")
    if reference_features.size(0) == 0:
        raise ValueError("KNN reference set is empty")
    if reference_targets.numel() != reference_features.size(0):
        raise ValueError("KNN reference features and targets have different lengths")
    if query_targets.numel() != query_features.size(0):
        raise ValueError("KNN query features and targets have different lengths")
    if (
        reference_targets.min().item() < 0
        or reference_targets.max().item() >= args.num_classes
    ):
        raise ValueError("KNN reference labels are outside the configured class range")
    if query_targets.min().item() < 0 or query_targets.max().item() >= args.num_classes:
        raise ValueError("KNN query labels are outside the configured class range")
    effective_neighbors = min(neighbors, int(reference_features.size(0)))
    if effective_neighbors < neighbors and is_main_process():
        print(
            "KNN neighbors reduced from %d to %d because the val reference set "
            "contains only %d samples."
            % (neighbors, effective_neighbors, reference_features.size(0))
        )

    reference_features = torch.nn.functional.normalize(
        reference_features.to(device=device, dtype=torch.float32),
        dim=1,
    )
    reference_targets = reference_targets.to(device=device, dtype=torch.long)
    query_features = query_features.to(dtype=torch.float32)
    query_targets = query_targets.to(dtype=torch.long)

    all_predictions = []
    total_nll = 0.0
    query_batch_size = max(1, int(getattr(args, "eval_batch_size", 0) or 512))
    for start in range(0, query_features.size(0), query_batch_size):
        query = torch.nn.functional.normalize(
            query_features[start:start + query_batch_size].to(device),
            dim=1,
        )
        targets = query_targets[start:start + query_batch_size].to(device)
        similarities = torch.matmul(query, reference_features.t())
        neighbor_indices = similarities.topk(
            effective_neighbors,
            dim=1,
            largest=True,
        ).indices
        neighbor_labels = reference_targets[neighbor_indices]
        votes = torch.zeros(
            query.size(0),
            args.num_classes,
            device=device,
            dtype=torch.float32,
        )
        votes.scatter_add_(
            1,
            neighbor_labels,
            torch.ones_like(neighbor_labels, dtype=votes.dtype),
        )
        predictions = votes.argmax(dim=1)
        probabilities = votes / float(effective_neighbors)
        target_probabilities = probabilities.gather(
            1,
            targets.view(-1, 1),
        ).squeeze(1)
        total_nll += (
            -target_probabilities.clamp_min(1e-12).log().sum().item()
        )
        all_predictions.append(predictions.cpu())

    predictions = torch.cat(all_predictions, dim=0)
    targets = query_targets
    confusion = torch.zeros(
        args.num_classes,
        args.num_classes,
        dtype=torch.float64,
    )
    valid = (targets >= 0) & (targets < args.num_classes)
    flat_indices = targets[valid] * args.num_classes + predictions[valid]
    confusion += torch.bincount(
        flat_indices,
        minlength=args.num_classes * args.num_classes,
    ).view(args.num_classes, args.num_classes).to(dtype=confusion.dtype)
    metrics = {
        "loss": total_nll / max(1, targets.numel()),
        "accuracy": float((predictions == targets).float().mean().item()),
        "macro_f1": _macro_f1_from_confusion(confusion),
        "preds": predictions.numpy(),
        "targets": targets.numpy(),
    }
    return metrics, effective_neighbors


def evaluate_knn(
    args,
    train_loader,
    val_loader,
    test_loader,
    device,
    pretrained_path="",
):
    reference_split = str(getattr(args, "knn_reference_split", "val"))
    reference_loader = train_loader if reference_split == "train" else val_loader
    if reference_loader is None:
        raise ValueError(
            "KNN evaluation requires a %s reference loader"
            % reference_split
        )
    if test_loader is None:
        raise ValueError("KNN evaluation requires a test query loader")

    if is_distributed() and not is_main_process():
        barrier()
        return {
            "best_path": "",
            "best_val_f1": None,
            "test_metrics": {},
        }

    model = build_model(args, num_classes=0).to(device)
    if pretrained_path:
        load_matching_weights(model, pretrained_path, map_location=device)
    elif is_main_process():
        print("KNN feature extractor uses random initialization.")
    for parameter in model.parameters():
        parameter.requires_grad = False

    if is_main_process():
        print_model_summary(
            model,
            name="knn-feature-extractor",
            save_path=(
                os.path.join(args.finetune_dir, "model_summary.txt")
                if getattr(args, "save_logs", True)
                else None
            ),
        )

    reference_features, reference_targets = _collect_knn_features(
        args,
        model,
        reference_loader,
        device,
        phase=reference_split,
    )
    query_features, query_targets = _collect_knn_features(
        args,
        model,
        test_loader,
        device,
        phase="test",
    )
    test_metrics, effective_neighbors = _knn_metrics(
        args,
        reference_features,
        reference_targets,
        query_features,
        query_targets,
        device,
    )
    print(
        "KNN test | reference=%s samples=%d k=%d | "
        "loss %.6f acc %.4f f1 %.4f"
        % (
            reference_split,
            reference_features.size(0),
            effective_neighbors,
            test_metrics["loss"],
            test_metrics["accuracy"],
            test_metrics["macro_f1"],
        )
    )

    if getattr(args, "save_logs", True):
        _save_knn_result(
            os.path.join(args.finetune_dir, "final_result.txt"),
            args,
            pretrained_path,
            reference_features.size(0),
            effective_neighbors,
            test_metrics,
        )
        _save_knn_predictions(
            os.path.join(args.finetune_dir, "knn_predictions.csv"),
            test_metrics["targets"],
            test_metrics["preds"],
        )
    barrier()
    return {
        "best_path": "",
        "best_val_f1": None,
        "test_metrics": test_metrics,
    }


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


def _finetune_parameter_groups(model, finetune_lr, backbone_lr_scale):
    backbone_lr_scale = float(backbone_lr_scale)
    if backbone_lr_scale <= 0:
        raise ValueError("finetune_backbone_lr_scale must be > 0")

    classifier_parameters = []
    backbone_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (
            name.startswith("head.")
            or ".head." in name
            or name.startswith("fusion.")
            or ".fusion." in name
        ):
            classifier_parameters.append(parameter)
        else:
            backbone_parameters.append(parameter)

    if backbone_lr_scale == 1.0 or not classifier_parameters:
        return [
            {
                "params": backbone_parameters + classifier_parameters,
                "lr": float(finetune_lr),
            }
        ]

    return [
        {
            "params": backbone_parameters,
            "lr": float(finetune_lr) * backbone_lr_scale,
        },
        {
            "params": classifier_parameters,
            "lr": float(finetune_lr),
        },
    ]


def _run_epoch(args, model, loader, device, phase, epoch=None,
               total_epochs=None, optimizer=None, scaler=None,
               trainable_parameters=None,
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
    if getattr(args, "finetune_method", "train") == "knn":
        return evaluate_knn(
            args,
            train_loader,
            val_loader,
            test_loader,
            device,
            pretrained_path=pretrained_path,
        )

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
        _finetune_parameter_groups(
            model,
            args.finetune_lr,
            getattr(args, "finetune_backbone_lr_scale", 1.0),
        ),
        weight_decay=float(args.finetune_weight_decay),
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
