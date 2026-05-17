import torch
import torch.nn as nn
import torch.nn.functional as F


def classification_loss(logits, targets):
    if targets.ndim > 1:
        targets = targets.argmax(dim=1)
    return F.cross_entropy(logits, targets.long())


def masked_mse_loss(pred, target, mask):
    pred = pred.float()
    target = target.float()
    loss = (pred - target) ** 2
    loss = loss.mean(dim=-1)
    mask = mask.float()
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


class NTXentLoss(nn.Module):
    """Dynamic-batch NT-Xent loss for two augmented views."""

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2, sample_rate=None):
        if z1.size(0) != z2.size(0):
            raise ValueError("z1 and z2 must have the same batch size")
        if z1.size(0) < 2:
            raise ValueError("contrastive pretraining needs batch_size >= 2")

        batch_size = z1.size(0)
        z1 = F.normalize(z1.float(), dim=1)
        z2 = F.normalize(z2.float(), dim=1)
        z = torch.cat([z1, z2], dim=0)

        logits = torch.matmul(z, z.t()) / self.temperature
        eye = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)

        labels = torch.arange(2 * batch_size, device=z.device)
        labels = (labels + batch_size) % (2 * batch_size)
        if sample_rate is None:
            logits = logits.masked_fill(eye, torch.finfo(logits.dtype).min)
            return F.cross_entropy(logits, labels)

        sample_rate = sample_rate.to(device=z.device, dtype=torch.float32).view(-1)
        if sample_rate.numel() != batch_size:
            raise ValueError(
                "sample_rate must have batch_size values, got %d for batch_size %d"
                % (sample_rate.numel(), batch_size)
            )

        sample_rate = sample_rate.repeat(2)
        same_rate = torch.isclose(
            sample_rate.unsqueeze(0),
            sample_rate.unsqueeze(1),
            rtol=1e-6,
            atol=1e-6,
        )
        allowed = ~same_rate
        allowed[torch.arange(2 * batch_size, device=z.device), labels] = True
        allowed = allowed & ~eye
        logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
        return F.cross_entropy(logits, labels)


class ContrastClusterLoss(nn.Module):
    """Instance- and cluster-level contrastive loss used by TF-ProFM."""

    def __init__(self, temperature=0.1, eps=1e-5):
        super().__init__()
        self.temperature = float(temperature)
        self.eps = float(eps)

    def _contrastive_loss(self, x_a, x_b):
        if x_a.size(0) != x_b.size(0):
            raise ValueError("contrastive pairs must have the same first dimension")
        if x_a.size(0) < 1:
            raise ValueError("contrastive pairs cannot be empty")

        batch_size = x_a.size(0)
        x_a = F.normalize(x_a.float(), p=2, dim=1, eps=self.eps)
        x_b = F.normalize(x_b.float(), p=2, dim=1, eps=self.eps)
        z = torch.cat([x_a, x_b], dim=0)
        logits = torch.matmul(z, z.t()) / self.temperature
        eye = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
        logits = logits.masked_fill(eye, torch.finfo(logits.dtype).min)
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(batch_size, device=z.device),
        ], dim=0)
        return F.cross_entropy(logits, labels, reduction="mean")

    def _cluster_loss(self, cluster_a, cluster_b):
        contrast_loss = self._contrastive_loss(cluster_a.t(), cluster_b.t())

        p_a = cluster_a.float().sum(dim=0).view(-1)
        p_a = p_a / p_a.sum().clamp_min(self.eps)
        p_b = cluster_b.float().sum(dim=0).view(-1)
        p_b = p_b / p_b.sum().clamp_min(self.eps)
        negative_entropy = (p_a * torch.log(p_a + self.eps)).sum()
        negative_entropy = negative_entropy + (p_b * torch.log(p_b + self.eps)).sum()
        return contrast_loss + negative_entropy

    def forward(self, cluster1, instance1, cluster2, instance2):
        instance_loss = self._contrastive_loss(instance1, instance2)
        cluster_loss = self._cluster_loss(cluster1, cluster2)
        return instance_loss + cluster_loss
