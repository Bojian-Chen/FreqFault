import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.metrics import roc_auc_score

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


class _FeatureDDPAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward(x)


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


def _save_anomaly_result(path, args, val_metrics, test_metrics, threshold, checkpoint_path):
    lines = run_core_lines(args) + [
        "result_stage: finetune_anomaly_detection",
        "ad_method: %s" % getattr(args, "ad_scorer", "mahalanobis"),
        "ad_normal_label: %d" % int(args.ad_normal_label),
        "ad_threshold: %s" % args.ad_threshold,
        "ad_threshold_value: %.10g" % float(threshold),
        "feature_checkpoint: %s" % checkpoint_path,
    ]
    if val_metrics:
        lines.extend([
            "val_auroc: %.6f" % val_metrics["auroc"],
            "val_auprc: %.6f" % val_metrics["auprc"],
            "val_best_f1: %.6f" % val_metrics["best_f1"],
            "val_accuracy: %.6f" % val_metrics["accuracy"],
            "val_f1_at_threshold: %.6f" % val_metrics["f1_at_threshold"],
        ])
    if test_metrics:
        lines.extend([
            "test_auroc: %.6f" % test_metrics["auroc"],
            "test_auprc: %.6f" % test_metrics["auprc"],
            "test_best_f1: %.6f" % test_metrics["best_f1"],
            "test_accuracy: %.6f" % test_metrics["accuracy"],
            "test_f1_at_threshold: %.6f" % test_metrics["f1_at_threshold"],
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


def _gather_numpy_pair(features, labels):
    if not is_distributed():
        return features, labels
    payload = (features, labels)
    gathered = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered, payload)
    features = np.concatenate([item[0] for item in gathered], axis=0)
    labels = np.concatenate([item[1] for item in gathered], axis=0)
    return features, labels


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


def _binary_metrics_from_scores(labels, scores, threshold=None):
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)
    positives = labels == 1

    if labels.size == 0:
        raise ValueError("No labels available for anomaly metrics")
    if len(np.unique(labels)) < 2:
        auroc = float("nan")
        auprc = float("nan")
    else:
        auroc = float(roc_auc_score(labels, scores))
        auprc = float(average_precision_score(labels, scores))

    order = np.argsort(scores)
    candidate_scores = np.unique(scores[order])
    best_f1 = -1.0
    best_threshold = float(candidate_scores[-1]) if candidate_scores.size else 0.0
    for candidate in candidate_scores:
        preds = scores >= candidate
        tp = np.logical_and(preds, positives).sum()
        fp = np.logical_and(preds, ~positives).sum()
        fn = np.logical_and(~preds, positives).sum()
        denom = 2 * tp + fp + fn
        f1 = 0.0 if denom == 0 else float(2 * tp / denom)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(candidate)

    if threshold is None:
        threshold = best_threshold
    preds = scores >= float(threshold)
    accuracy = float((preds == positives).mean())
    tp = np.logical_and(preds, positives).sum()
    fp = np.logical_and(preds, ~positives).sum()
    fn = np.logical_and(~preds, positives).sum()
    denom = 2 * tp + fp + fn
    f1_at_threshold = 0.0 if denom == 0 else float(2 * tp / denom)

    return {
        "auroc": auroc,
        "auprc": auprc,
        "best_f1": float(best_f1),
        "best_threshold": float(best_threshold),
        "accuracy": accuracy,
        "f1_at_threshold": f1_at_threshold,
    }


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


def _extract_features(args, model, loader, device, phase):
    model.eval()
    limit = args.limit_train_batches if phase == "train" else (
        args.limit_test_batches if phase == "test" else args.limit_val_batches
    )
    description = "Anomaly %s features" % phase
    features = []
    labels = []

    with torch.no_grad():
        for _, batch, _ in iter_batches(
            loader,
            limit,
            description,
            enabled=is_main_process(),
        ):
            x, y = _batch_to_xy(batch, device, args)
            with autocast_context(args, device):
                feature = model.forward(x)
            features.append(feature.detach().float().cpu().numpy())
            labels.append(y.detach().cpu().numpy())

    if not features:
        raise RuntimeError("No batches were processed while extracting %s features" % phase)
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    return _gather_numpy_pair(features, labels)


def _fit_mahalanobis(features, labels, normal_label=0, covariance_reg=1e-4):
    labels = np.asarray(labels).astype(np.int64)
    normal_features = np.asarray(features)[labels == int(normal_label)]
    if normal_features.shape[0] < 2:
        raise ValueError(
            "Need at least two normal samples to fit anomaly detector; got %d"
            % normal_features.shape[0]
        )
    mean = normal_features.mean(axis=0)
    centered = normal_features - mean
    cov = centered.T @ centered / max(1, normal_features.shape[0] - 1)
    diag_scale = float(np.trace(cov) / max(1, cov.shape[0]))
    reg = float(covariance_reg) * max(diag_scale, 1e-12)
    cov = cov + np.eye(cov.shape[0], dtype=cov.dtype) * reg
    precision = np.linalg.pinv(cov)
    train_scores = _mahalanobis_scores(normal_features, mean, precision)
    return {
        "mean": mean,
        "precision": precision,
        "train_normal_scores": train_scores,
    }


def _mahalanobis_scores(features, mean, precision):
    centered = np.asarray(features) - mean
    scores = np.einsum("bi,ij,bj->b", centered, precision, centered)
    return np.maximum(scores, 0.0)


def _fit_knn(features, labels, normal_label=0, k=1):
    labels = np.asarray(labels).astype(np.int64)
    normal_features = np.asarray(features, dtype=np.float32)[labels == int(normal_label)]
    if normal_features.shape[0] < 2:
        raise ValueError(
            "Need at least two normal samples to fit KNN anomaly detector; got %d"
            % normal_features.shape[0]
        )
    requested_k = max(1, int(k))
    score_k = min(requested_k, normal_features.shape[0])
    train_k = min(requested_k, normal_features.shape[0] - 1)
    train_scores = _knn_scores(
        normal_features,
        normal_features,
        train_k,
        exclude_self=True,
    )
    return {
        "normal_features": normal_features,
        "k": score_k,
        "train_normal_scores": train_scores,
    }


def _knn_scores(features, normal_features, k=1, exclude_self=False, chunk_size=2048):
    features = np.asarray(features, dtype=np.float32)
    normal_features = np.asarray(normal_features, dtype=np.float32)
    if normal_features.shape[0] == 0:
        raise ValueError("KNN anomaly detector has no normal features")
    if exclude_self and features.shape[0] != normal_features.shape[0]:
        raise ValueError("exclude_self=True requires query and reference sizes to match")

    score_k = min(max(1, int(k)), normal_features.shape[0])
    if exclude_self:
        score_k = min(score_k, normal_features.shape[0] - 1)
    if score_k < 1:
        raise ValueError("Need at least two normal features for self-excluded KNN scores")

    reference = normal_features
    reference_norm = np.sum(reference * reference, axis=1)[None, :]
    scores = []
    for start in range(0, features.shape[0], int(chunk_size)):
        end = min(start + int(chunk_size), features.shape[0])
        query = features[start:end]
        query_norm = np.sum(query * query, axis=1)[:, None]
        distances = query_norm + reference_norm - 2.0 * (query @ reference.T)
        np.maximum(distances, 0.0, out=distances)

        if exclude_self:
            rows = np.arange(end - start)
            cols = np.arange(start, end)
            distances[rows, cols] = np.inf

        nearest = np.partition(distances, score_k - 1, axis=1)[:, :score_k]
        scores.append(np.sqrt(nearest).mean(axis=1))
    return np.concatenate(scores, axis=0).astype(np.float64)


def _build_anomaly_detector(args, train_features, train_labels):
    scorer = getattr(args, "ad_scorer", "mahalanobis")
    if scorer == "svdd":
        labels = np.asarray(train_labels).astype(np.int64)
        normal_features = np.asarray(train_features, dtype=np.float32)[
            labels == int(args.ad_normal_label)
        ]
        if normal_features.shape[0] < 1:
            raise ValueError(
                "Need at least one normal sample to fit SVDD center; got 0"
            )
        center = normal_features.mean(axis=0)
        train_scores = _svdd_scores(normal_features, center)
        return {
            "center": center,
            "train_normal_scores": train_scores,
        }
    if scorer == "knn":
        return _fit_knn(
            train_features,
            train_labels,
            normal_label=args.ad_normal_label,
            k=args.ad_knn_k,
        )
    if scorer == "mahalanobis":
        return _fit_mahalanobis(
            train_features,
            train_labels,
            normal_label=args.ad_normal_label,
            covariance_reg=args.ad_covariance_reg,
        )
    raise ValueError("Unsupported anomaly scorer: %s" % scorer)


def _anomaly_scores(args, features, detector):
    scorer = getattr(args, "ad_scorer", "mahalanobis")
    if scorer == "svdd":
        return _svdd_scores(features, detector["center"])
    if scorer == "knn":
        return _knn_scores(
            features,
            detector["normal_features"],
            k=detector["k"],
        )
    if scorer == "mahalanobis":
        return _mahalanobis_scores(
            features,
            detector["mean"],
            detector["precision"],
        )
    raise ValueError("Unsupported anomaly scorer: %s" % scorer)


def _svdd_scores(features, center):
    diff = np.asarray(features, dtype=np.float32) - np.asarray(center, dtype=np.float32)
    return np.sum(diff * diff, axis=1).astype(np.float64)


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


def _freeze_anomaly_unused_modules(model):
    frozen = 0
    for module_name in ["time_projector", "freq_projector", "stft_projector", "instance_head", "cluster_head", "classifier", "head"]:
        module = getattr(model, module_name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            if parameter.requires_grad:
                parameter.requires_grad = False
                frozen += parameter.numel()
    return frozen


def _run_svdd_epoch(args, model, loader, device, center, phase, epoch=None,
                    total_epochs=None, optimizer=None, scaler=None,
                    scheduler=None, trainable_parameters=None):
    is_train = optimizer is not None
    model.train(is_train)
    limit = args.limit_train_batches if phase == "train" else args.limit_val_batches
    description = "SVDD %s %03d/%03d" % (phase, epoch, total_epochs) if is_train else "SVDD val"
    center = center.to(device=device, dtype=torch.float32)

    if is_train:
        set_sampler_epoch(loader, epoch)

    total_loss = torch.zeros(2, device=device, dtype=torch.float64)
    for _, batch, progress_bar in iter_batches(
        loader,
        limit,
        description,
        enabled=is_main_process(),
    ):
        x, y = _batch_to_xy(batch, device, args)
        normal = y == int(args.ad_normal_label)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args, device):
                features = model(x) if is_distributed() else model.forward(x)
                normal_features = features[normal]
                if normal_features.numel() == 0:
                    loss = features.sum() * 0.0
                    batch_normal_count = 0
                else:
                    distances = (normal_features.float() - center).pow(2).sum(dim=1)
                    loss = distances.mean()
                    batch_normal_count = int(normal.sum().item())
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
                    features = model(x) if is_distributed() else model.forward(x)
                    normal_features = features[normal]
                    if normal_features.numel() == 0:
                        loss = features.sum() * 0.0
                        batch_normal_count = 0
                    else:
                        distances = (normal_features.float() - center).pow(2).sum(dim=1)
                        loss = distances.mean()
                        batch_normal_count = int(normal.sum().item())

        if batch_normal_count > 0:
            total_loss[0] += loss.detach().double() * float(batch_normal_count)
            total_loss[1] += float(batch_normal_count)
        progress_bar.set_postfix(
            loss="%.4f" % (
                (total_loss[0] / total_loss[1]).item() if total_loss[1].item() > 0 else 0.0
            ),
            normal=int(total_loss[1].item()),
        )

    reduce_sum_tensor(total_loss)
    if total_loss[1].item() <= 0:
        raise RuntimeError("No normal samples were processed during SVDD %s epoch" % phase)
    return {"loss": float((total_loss[0] / total_loss[1]).item())}


def _evaluate_svdd_detector(args, model, train_loader, val_loader, test_loader,
                            device, center_np, include_test=False):
    if args.ad_threshold == "quantile":
        train_features, train_labels = _extract_features(
            args,
            model,
            train_loader,
            device,
            phase="train",
        )
        normal_features = train_features[
            train_labels.astype(np.int64) == int(args.ad_normal_label)
        ]
        if normal_features.shape[0] < 1:
            raise ValueError("No normal train features available for SVDD threshold")
        train_normal_scores = _svdd_scores(normal_features, center_np)
        threshold = float(np.quantile(train_normal_scores, args.ad_quantile))
    else:
        threshold = None

    val_features, val_labels = _extract_features(
        args,
        model,
        val_loader,
        device,
        phase="val",
    )
    val_binary = (val_labels != int(args.ad_normal_label)).astype(np.int64)
    val_scores = _svdd_scores(val_features, center_np)
    if threshold is None:
        threshold = _binary_metrics_from_scores(val_binary, val_scores)["best_threshold"]
    val_metrics = _binary_metrics_from_scores(
        val_binary,
        val_scores,
        threshold=threshold,
    )

    if include_test and test_loader is not None:
        test_features, test_labels = _extract_features(
            args,
            model,
            test_loader,
            device,
            phase="test",
        )
        test_binary = (test_labels != int(args.ad_normal_label)).astype(np.int64)
        test_scores = _svdd_scores(test_features, center_np)
        test_metrics = _binary_metrics_from_scores(
            test_binary,
            test_scores,
            threshold=threshold,
        )
    else:
        test_metrics = {}

    return val_metrics, test_metrics, float(threshold)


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

    if getattr(args, "finetune_task", "classification") == "anomaly_detection":
        return train_anomaly_detection(
            args,
            model,
            train_loader,
            val_loader,
            test_loader,
            device,
            pretrained_path=pretrained_path,
        )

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

        if is_main_process():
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
            epochs_without_improvement += 1
        barrier()

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            if is_main_process():
                print(
                    "Early stopping triggered after %d epochs without improvement."
                    % epochs_without_improvement
                )
            break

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


def train_anomaly_detection(args, model, train_loader, val_loader, test_loader, device,
                            pretrained_path=""):
    if getattr(args, "ad_scorer", "mahalanobis") == "svdd":
        return train_svdd_anomaly_detection(
            args,
            model,
            train_loader,
            val_loader,
            test_loader,
            device,
            pretrained_path=pretrained_path,
        )

    if is_main_process():
        print("Fine-tuning task: anomaly_detection (%s normal feature scorer)" % args.ad_scorer)
        print("  Normal label: %d" % int(args.ad_normal_label))
        if args.ad_scorer == "knn":
            print("  KNN k: %d" % int(args.ad_knn_k))
        print("  Threshold mode: %s" % args.ad_threshold)

    train_features, train_labels = _extract_features(
        args,
        model,
        train_loader,
        device,
        phase="train",
    )
    detector = _build_anomaly_detector(args, train_features, train_labels)

    val_features, val_labels = _extract_features(
        args,
        model,
        val_loader,
        device,
        phase="val",
    )
    val_binary = (val_labels != int(args.ad_normal_label)).astype(np.int64)
    val_scores = _anomaly_scores(args, val_features, detector)

    if args.ad_threshold == "quantile":
        threshold = float(np.quantile(detector["train_normal_scores"], args.ad_quantile))
    else:
        threshold = _binary_metrics_from_scores(val_binary, val_scores)["best_threshold"]

    val_metrics = _binary_metrics_from_scores(
        val_binary,
        val_scores,
        threshold=threshold,
    )

    if test_loader is not None:
        test_features, test_labels = _extract_features(
            args,
            model,
            test_loader,
            device,
            phase="test",
        )
        test_binary = (test_labels != int(args.ad_normal_label)).astype(np.int64)
        test_scores = _anomaly_scores(args, test_features, detector)
        test_metrics = _binary_metrics_from_scores(
            test_binary,
            test_scores,
            threshold=threshold,
        )
    else:
        test_metrics = {}

    checkpoint_path = pretrained_path or "random initialization"
    if is_main_process():
        print(
            "Anomaly val | auroc %.4f auprc %.4f best_f1 %.4f "
            "acc@thr %.4f f1@thr %.4f threshold %.6g"
            % (
                val_metrics["auroc"],
                val_metrics["auprc"],
                val_metrics["best_f1"],
                val_metrics["accuracy"],
                val_metrics["f1_at_threshold"],
                threshold,
            )
        )
        if test_metrics:
            print(
                "Anomaly test | auroc %.4f auprc %.4f best_f1 %.4f "
                "acc@thr %.4f f1@thr %.4f"
                % (
                    test_metrics["auroc"],
                    test_metrics["auprc"],
                    test_metrics["best_f1"],
                    test_metrics["accuracy"],
                    test_metrics["f1_at_threshold"],
                )
            )
        if getattr(args, "save_logs", True):
            _save_anomaly_result(
                os.path.join(args.finetune_dir, "final_result.txt"),
                args,
                val_metrics,
                test_metrics,
                threshold,
                checkpoint_path,
            )
    barrier()
    return {
        "best_path": checkpoint_path,
        "best_val_f1": val_metrics["f1_at_threshold"],
        "test_metrics": test_metrics,
    }


def train_svdd_anomaly_detection(args, model, train_loader, val_loader, test_loader,
                                 device, pretrained_path=""):
    if is_main_process():
        print("Fine-tuning task: anomaly_detection (trainable SVDD center loss)")
        print("  Normal label: %d" % int(args.ad_normal_label))
        print("  Threshold mode: %s" % args.ad_threshold)

    initial_features, initial_labels = _extract_features(
        args,
        model,
        train_loader,
        device,
        phase="train",
    )
    normal_features = initial_features[
        initial_labels.astype(np.int64) == int(args.ad_normal_label)
    ]
    if normal_features.shape[0] < 1:
        raise ValueError("Need at least one normal sample to initialize SVDD center")
    center_np = normal_features.mean(axis=0).astype(np.float32)
    center = torch.from_numpy(center_np).to(device=device, dtype=torch.float32)

    frozen_params = _freeze_anomaly_unused_modules(model)
    if frozen_params > 0 and is_main_process():
        print("Frozen %d unused classifier/projector parameters for SVDD." % frozen_params)

    if is_distributed():
        model = wrap_model(_FeatureDDPAdapter(model), device)

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("SVDD anomaly training has no trainable encoder parameters")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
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
    save_artifacts = bool(getattr(args, "save_logs", True))

    best_f1 = -1.0
    best_path = os.path.join(args.finetune_dir, "best_svdd.pt") if save_artifacts else ""
    best_threshold = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, args.finetune_epochs + 1):
        train_metrics = _run_svdd_epoch(
            args,
            model,
            train_loader,
            device,
            center,
            phase="train",
            epoch=epoch,
            total_epochs=args.finetune_epochs,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            trainable_parameters=trainable_parameters,
        )
        val_loss = _run_svdd_epoch(
            args,
            model,
            val_loader,
            device,
            center,
            phase="val",
        )["loss"]
        val_metrics, _, threshold = _evaluate_svdd_detector(
            args,
            model,
            train_loader,
            val_loader,
            test_loader,
            device,
            center_np,
            include_test=False,
        )

        if is_main_process():
            print(
                "SVDD epoch %03d/%03d | train_loss %.6f val_normal_loss %.6f "
                "val_auroc %.4f val_auprc %.4f val_f1@thr %.4f"
                % (
                    epoch,
                    args.finetune_epochs,
                    train_metrics["loss"],
                    val_loss,
                    val_metrics["auroc"],
                    val_metrics["auprc"],
                    val_metrics["f1_at_threshold"],
                )
            )

        if val_metrics["f1_at_threshold"] > best_f1:
            best_f1 = val_metrics["f1_at_threshold"]
            best_threshold = threshold
            epochs_without_improvement = 0
            if is_main_process() and save_artifacts:
                save_checkpoint(
                    best_path,
                    base_model(model),
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metric=val_metrics["f1_at_threshold"],
                    args=args,
                )
        else:
            epochs_without_improvement += 1
        barrier()

        if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            if is_main_process():
                print(
                    "Early stopping triggered after %d epochs without improvement."
                    % epochs_without_improvement
                )
            break

    barrier()
    if save_artifacts:
        checkpoint = load_checkpoint(best_path, map_location=device)
        base_model(model).load_state_dict(checkpoint["model"])
    val_metrics, test_metrics, threshold = _evaluate_svdd_detector(
        args,
        model,
        train_loader,
        val_loader,
        test_loader,
        device,
        center_np,
        include_test=True,
    )
    if args.ad_threshold != "quantile":
        threshold = best_threshold
        val_features, val_labels = _extract_features(
            args,
            model,
            val_loader,
            device,
            phase="val",
        )
        val_binary = (val_labels != int(args.ad_normal_label)).astype(np.int64)
        val_scores = _svdd_scores(val_features, center_np)
        val_metrics = _binary_metrics_from_scores(val_binary, val_scores, threshold=threshold)
        if test_loader is not None:
            test_features, test_labels = _extract_features(
                args,
                model,
                test_loader,
                device,
                phase="test",
            )
            test_binary = (test_labels != int(args.ad_normal_label)).astype(np.int64)
            test_scores = _svdd_scores(test_features, center_np)
            test_metrics = _binary_metrics_from_scores(
                test_binary,
                test_scores,
                threshold=threshold,
            )

    if is_main_process():
        print(
            "Anomaly val | auroc %.4f auprc %.4f best_f1 %.4f "
            "acc@thr %.4f f1@thr %.4f threshold %.6g"
            % (
                val_metrics["auroc"],
                val_metrics["auprc"],
                val_metrics["best_f1"],
                val_metrics["accuracy"],
                val_metrics["f1_at_threshold"],
                threshold,
            )
        )
        if test_metrics:
            print(
                "Anomaly test | auroc %.4f auprc %.4f best_f1 %.4f "
                "acc@thr %.4f f1@thr %.4f"
                % (
                    test_metrics["auroc"],
                    test_metrics["auprc"],
                    test_metrics["best_f1"],
                    test_metrics["accuracy"],
                    test_metrics["f1_at_threshold"],
                )
            )
        if getattr(args, "save_logs", True):
            _save_anomaly_result(
                os.path.join(args.finetune_dir, "final_result.txt"),
                args,
                val_metrics,
                test_metrics,
                threshold,
                best_path,
            )
    barrier()
    return {
        "best_path": best_path,
        "best_val_f1": val_metrics["f1_at_threshold"],
        "test_metrics": test_metrics,
    }
