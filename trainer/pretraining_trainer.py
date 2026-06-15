import csv
import os

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn

from model.factory import build_model
from utils.checkpoint import save_checkpoint
from utils.distributed import barrier
from utils.distributed import base_model
from utils.distributed import is_distributed
from utils.distributed import is_main_process
from utils.distributed import reduce_sum_tensor
from utils.distributed import set_sampler_epoch
from utils.distributed import wrap_model
from utils.losses import ContrastClusterLoss
from utils.losses import NTXentLoss
from utils.model_summary import print_model_summary
from utils.precision import autocast_context
from utils.precision import make_grad_scaler
from utils.precision import optimizer_step
from utils.progress import iter_batches
from utils.run_logging import run_core_lines
from utils.scheduler import build_scheduler


class _PretrainMetricLogger:
    def __init__(self, pretrain_dir, model_arch):
        self.pretrain_dir = pretrain_dir
        self.model_arch = str(model_arch)
        self.batch_records = []
        self.epoch_records = []
        self.batch_path = os.path.join(pretrain_dir, "batch_loss.csv")
        self.epoch_path = os.path.join(pretrain_dir, "epoch_loss.csv")
        self.plot_path = os.path.join(
            pretrain_dir,
            "pretrain_loss_curve.png",
        )

        os.makedirs(pretrain_dir, exist_ok=True)
        with open(self.batch_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "global_step",
                "epoch",
                "batch",
                "loss",
                "learning_rate",
            ])
        with open(self.epoch_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "epoch",
                "end_global_step",
                "train_loss",
                "val_loss",
            ])

    def log_batch(self, global_step, epoch, batch, loss, learning_rate):
        record = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "batch": int(batch),
            "loss": float(loss),
            "learning_rate": float(learning_rate),
        }
        self.batch_records.append(record)
        with open(self.batch_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                record["global_step"],
                record["epoch"],
                record["batch"],
                "%.10g" % record["loss"],
                "%.10g" % record["learning_rate"],
            ])

    def log_epoch(self, epoch, end_global_step, train_loss, val_loss):
        record = {
            "epoch": int(epoch),
            "end_global_step": int(end_global_step),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
        }
        self.epoch_records.append(record)
        with open(self.epoch_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                record["epoch"],
                record["end_global_step"],
                "%.10g" % record["train_loss"],
                "%.10g" % record["val_loss"],
            ])
        self.plot()

    def plot(self):
        if not self.batch_records:
            return
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            print(
                "Skipping pretraining loss plot because matplotlib is "
                "unavailable: %s" % exc
            )
            return

        steps = [record["global_step"] for record in self.batch_records]
        losses = [record["loss"] for record in self.batch_records]
        smooth_window = max(1, min(50, len(losses) // 20))
        smooth_losses = []
        running_sum = 0.0
        for index, loss in enumerate(losses):
            running_sum += loss
            if index >= smooth_window:
                running_sum -= losses[index - smooth_window]
            denominator = min(index + 1, smooth_window)
            smooth_losses.append(running_sum / float(denominator))

        figure, axis = plt.subplots(figsize=(10, 5.5))
        axis.plot(
            steps,
            losses,
            color="#4C78A8",
            linewidth=0.8,
            alpha=0.35,
            label="train batch loss",
        )
        axis.plot(
            steps,
            smooth_losses,
            color="#1F4E79",
            linewidth=1.8,
            label="train rolling mean (%d steps)" % smooth_window,
        )
        if self.epoch_records:
            epoch_steps = [
                record["end_global_step"]
                for record in self.epoch_records
            ]
            train_losses = [
                record["train_loss"]
                for record in self.epoch_records
            ]
            val_losses = [
                record["val_loss"]
                for record in self.epoch_records
            ]
            axis.scatter(
                epoch_steps,
                train_losses,
                color="#F58518",
                marker="o",
                s=32,
                zorder=3,
                label="epoch train loss",
            )
            axis.plot(
                epoch_steps,
                val_losses,
                color="#E45756",
                marker="o",
                linewidth=1.5,
                zorder=3,
                label="epoch val loss",
            )

        axis.set_title("%s pretraining loss" % self.model_arch)
        axis.set_xlabel("optimizer step")
        axis.set_ylabel("loss")
        axis.grid(True, alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(self.plot_path, dpi=180)
        plt.close(figure)


def _all_gather_variable_first_dim(tensor, differentiable=True):
    if not is_distributed():
        return tensor
    if tensor.ndim == 0:
        tensor = tensor.view(1)

    local_size = torch.tensor(
        [int(tensor.shape[0])],
        device=tensor.device,
        dtype=torch.long,
    )
    size_tensors = [
        torch.zeros_like(local_size)
        for _ in range(dist.get_world_size())
    ]
    dist.all_gather(size_tensors, local_size)
    sizes = [int(size.item()) for size in size_tensors]
    max_size = max(sizes)

    if int(tensor.shape[0]) < max_size:
        pad_shape = (max_size - int(tensor.shape[0]),) + tuple(tensor.shape[1:])
        padding = tensor.new_zeros(pad_shape)
        tensor = torch.cat([tensor, padding], dim=0)

    if differentiable:
        gathered = dist_nn.all_gather(tensor)
    else:
        gathered = [
            torch.zeros_like(tensor)
            for _ in range(dist.get_world_size())
        ]
        dist.all_gather(gathered, tensor)

    return torch.cat(
        [
            gathered[rank][:size]
            for rank, size in enumerate(sizes)
            if size > 0
        ],
        dim=0,
    )


class _PretrainDDPAdapter(nn.Module):
    def __init__(self, model, pretrain_method):
        super().__init__()
        self.model = model
        self.pretrain_method = pretrain_method

    def forward(self, x):
        if self.pretrain_method == "mae":
            return self.model(x)
        if self.pretrain_method == "contrastcluster":
            return self.model.contrastcluster_pretrain(x)
        if self.pretrain_method == "time_fft_recon":
            return self.model.fft_recon_pretrain(x)
        return self.model.cl_pretrain(x)


def _save_pretrain_result(path, args, best_loss, best_path):
    lines = run_core_lines(args) + [
        "result_stage: pretrain",
        "pretrain_method: %s" % args.pretrain_method,
        "best_val_loss: %.6f" % best_loss,
        "best_checkpoint: %s" % best_path,
        "batch_loss_log: %s"
        % os.path.join(args.pretrain_dir, "batch_loss.csv"),
        "epoch_loss_log: %s"
        % os.path.join(args.pretrain_dir, "epoch_loss.csv"),
        "loss_curve: %s"
        % os.path.join(args.pretrain_dir, "pretrain_loss_curve.png"),
    ]
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))
        file.write("\n")


def _batch_to_x(batch, device, args):
    if isinstance(batch, (list, tuple)):
        x = batch[0]
    elif isinstance(batch, dict):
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
            if getattr(args, "model_arch", "") == "HSE":
                return moved
            if getattr(args, "model_arch", "") in ["unifault", "TF-ProFM"]:
                return moved["time_x"]
            return moved
        x = batch["x"]
    else:
        x = batch
    return x.float().to(device)


def _batch_sample_rate(batch, x, device, args):
    if not bool(getattr(args, "contrastive_diff_sr_negatives", False)):
        return None
    if getattr(args, "pretrain_method", "") != "contrastive":
        return None

    raw_len = None
    if isinstance(x, dict):
        raw_len = x.get("raw_len")
    if raw_len is None and isinstance(batch, dict):
        raw_len = batch.get("raw_len")
    if raw_len is None and isinstance(batch, (list, tuple)) and len(batch) >= 3:
        metadata = batch[2]
        if isinstance(metadata, dict):
            raw_len = metadata.get("raw_len")

    if raw_len is None:
        raise ValueError(
            "--contrastive_diff_sr_negatives requires raw_len metadata in each batch"
        )

    raw_len = torch.as_tensor(raw_len, device=device, dtype=torch.float32).view(-1)
    if getattr(args, "model_arch", "") in ["time_only", "freq_only", "timefreq"]:
        channel_source = x if isinstance(x, dict) else batch
        num_channels = None
        if isinstance(channel_source, dict):
            for key in ["time_x", "freq_x"]:
                value = channel_source.get(key)
                if torch.is_tensor(value) and value.ndim >= 3:
                    batch_size = int(value.shape[0])
                    num_channels = int(value.shape[1])
                    break
        if (
            num_channels is not None and
            num_channels > 1 and
            raw_len.numel() == batch_size
        ):
            raw_len = raw_len.repeat_interleave(num_channels)
    return raw_len / float(args.window_seconds)


def _compute_loss(args, model, criterion, x, sample_rate=None):
    if args.pretrain_method == "mae":
        if is_distributed():
            loss, _, _ = model(x)
        else:
            loss, _, _ = model(x)
        return loss

    if args.pretrain_method == "time_fft_recon":
        if is_distributed():
            output = model(x)
        else:
            output = model.fft_recon_pretrain(x)
        if isinstance(output, dict):
            return output["loss"]
        return output

    if args.pretrain_method == "contrastcluster":
        if is_distributed():
            cluster1, instance1, cluster2, instance2 = model(x)
        else:
            cluster1, instance1, cluster2, instance2 = model.contrastcluster_pretrain(x)
        if is_distributed():
            cluster1 = torch.cat(dist_nn.all_gather(cluster1), dim=0)
            instance1 = torch.cat(dist_nn.all_gather(instance1), dim=0)
            cluster2 = torch.cat(dist_nn.all_gather(cluster2), dim=0)
            instance2 = torch.cat(dist_nn.all_gather(instance2), dim=0)
        return criterion(cluster1, instance1, cluster2, instance2)

    output = model(x) if is_distributed() else model.cl_pretrain(x)

    if is_distributed() and sample_rate is not None:
        sample_rate = _all_gather_variable_first_dim(
            sample_rate.view(-1, 1),
            differentiable=False,
        ).view(-1)

    def contrastive_pair_loss(pair):
        z1, z2 = pair
        if is_distributed():
            z1 = _all_gather_variable_first_dim(z1, differentiable=True)
            z2 = _all_gather_variable_first_dim(z2, differentiable=True)
        return criterion(z1, z2, sample_rate=sample_rate)

    if not isinstance(output, dict):
        return contrastive_pair_loss(output)

    loss = contrastive_pair_loss(output["cross"])
    time_weight = float(getattr(args, "time_self_contrast_weight", 0.0))
    freq_weight = float(getattr(args, "freq_self_contrast_weight", 0.0))
    if time_weight > 0 and "time_self" in output:
        loss = loss + time_weight * contrastive_pair_loss(output["time_self"])
    if freq_weight > 0 and "freq_self" in output:
        loss = loss + freq_weight * contrastive_pair_loss(output["freq_self"])
    return loss


def _effective_steps(loader, limit):
    if limit > 0:
        return min(len(loader), limit)
    return len(loader)


def _mean_loss_for_logging(loss):
    value = loss.detach().to(dtype=torch.float64)
    if is_distributed():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value = value / float(dist.get_world_size())
    return float(value.item())


def _run_epoch(args, model, loader, device, epoch, total_epochs,
               optimizer=None, scaler=None, scheduler=None,
               trainable_parameters=None, metric_logger=None,
               global_step=0):
    is_train = optimizer is not None
    model.train(is_train)
    if args.pretrain_method == "contrastcluster":
        criterion = ContrastClusterLoss(args.tf_profm_temperature)
    else:
        criterion = NTXentLoss(args.contrastive_temperature)
    total_loss = 0.0
    total_batches = 0
    limit = args.limit_train_batches if is_train else args.limit_val_batches
    phase = "train" if is_train else "val"
    description = "Pretrain %s %03d/%03d" % (phase, epoch, total_epochs)

    if is_train:
        set_sampler_epoch(loader, epoch)

    for batch_idx, batch, progress_bar in iter_batches(
        loader,
        limit,
        description,
        enabled=is_main_process(),
    ):
        x = _batch_to_x(batch, device, args)
        sample_rate = _batch_sample_rate(batch, x, device, args)

        if is_train:
            learning_rate = float(optimizer.param_groups[0]["lr"])
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(args, device):
                loss = _compute_loss(args, model, criterion, x, sample_rate=sample_rate)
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
                    loss = _compute_loss(args, model, criterion, x, sample_rate=sample_rate)

        total_loss += loss.detach().item()
        total_batches += 1
        if is_train and bool(getattr(args, "save_logs", True)):
            global_step += 1
            logged_loss = _mean_loss_for_logging(loss)
            if metric_logger is not None:
                metric_logger.log_batch(
                    global_step=global_step,
                    epoch=epoch,
                    batch=batch_idx + 1,
                    loss=logged_loss,
                    learning_rate=learning_rate,
                )
        elif is_train:
            global_step += 1
        progress_bar.set_postfix(loss="%.4f" % (total_loss / total_batches))

    totals = torch.tensor(
        [total_loss, float(total_batches)],
        device=device,
        dtype=torch.float64,
    )
    reduce_sum_tensor(totals)
    total_loss = float(totals[0].item())
    total_batches = int(totals[1].item())

    if total_batches == 0:
        raise RuntimeError("No batches were processed during pretraining")
    return total_loss / total_batches, global_step


def train_pretraining(args, train_loader, val_loader, device):
    if args.pretrain_epochs <= 0:
        return {"best_path": ""}

    if args.pretrain_method == "mae" and getattr(args, "model_arch", "unifault") == "timefreq":
        raise ValueError(
            "timefreq uses cross-modal contrastive pretraining; "
            "use time_only/freq_only for MAE ablations."
        )
    if args.pretrain_method == "contrastcluster" and getattr(args, "model_arch", "unifault") != "TF-ProFM":
        raise ValueError("contrastcluster pretraining is only supported for TF-ProFM")

    if args.pretrain_method == "contrastive":
        if getattr(args, "model_arch", "unifault") in ["time_only", "freq_only", "timefreq", "stft_vit"]:
            pretrain_num_classes = 0
        else:
            pretrain_num_classes = args.contrastive_projection_dim
    elif args.pretrain_method in ["contrastcluster", "time_fft_recon"]:
        pretrain_num_classes = 0
    else:
        pretrain_num_classes = args.num_classes
    model = build_model(
        args,
        num_classes=pretrain_num_classes,
        for_pretraining=True,
    ).to(device)
    if is_main_process():
        print_model_summary(
            model,
            name="pretraining-%s" % args.pretrain_method,
            save_path=(
                os.path.join(args.pretrain_dir, "model_summary.txt")
                if getattr(args, "save_logs", True)
                else None
            ),
        )
    if is_distributed():
        model = wrap_model(_PretrainDDPAdapter(model, args.pretrain_method), device)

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
    latest_path = os.path.join(args.pretrain_dir, "latest_pretrain.pt")
    epoch_checkpoint_dir = os.path.join(args.pretrain_dir, "checkpoints")
    save_artifacts = bool(getattr(args, "save_logs", True))
    metric_logger = None
    if is_main_process() and save_artifacts:
        metric_logger = _PretrainMetricLogger(
            args.pretrain_dir,
            args.model_arch,
        )
    global_step = 0
    for epoch in range(1, args.pretrain_epochs + 1):
        train_loss, global_step = _run_epoch(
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
            metric_logger=metric_logger,
            global_step=global_step,
        )
        if val_loader is not None:
            val_loss, _ = _run_epoch(
                args,
                model,
                val_loader,
                device,
                epoch,
                args.pretrain_epochs,
                global_step=global_step,
            )
        else:
            val_loss = train_loss

        if is_main_process():
            print(
                "Pretrain epoch %03d/%03d | train_loss %.6f | val_loss %.6f"
                % (epoch, args.pretrain_epochs, train_loss, val_loss)
            )
            if metric_logger is not None:
                metric_logger.log_epoch(
                    epoch=epoch,
                    end_global_step=global_step,
                    train_loss=train_loss,
                    val_loss=val_loss,
                )

        if is_main_process() and save_artifacts:
            checkpoint_extra = {
                "pretrain_method": args.pretrain_method,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
            epoch_path = os.path.join(
                epoch_checkpoint_dir,
                "epoch_%03d.pt" % epoch,
            )
            save_checkpoint(
                epoch_path,
                base_model(model),
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metric=val_loss,
                args=args,
                extra=checkpoint_extra,
            )
            save_checkpoint(
                latest_path,
                base_model(model),
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metric=val_loss,
                args=args,
                extra=checkpoint_extra,
            )
            if val_loss < best_loss:
                best_loss = val_loss
                save_checkpoint(
                    best_path,
                    base_model(model),
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metric=val_loss,
                    args=args,
                    extra=checkpoint_extra,
                )
        elif val_loss < best_loss:
            best_loss = val_loss
        barrier()

    if is_main_process() and getattr(args, "save_logs", True):
        _save_pretrain_result(
            os.path.join(args.pretrain_dir, "final_result.txt"),
            args,
            best_loss,
            best_path,
        )
    barrier()
    return {"best_path": best_path if save_artifacts else ""}
