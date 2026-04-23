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

    def forward(self, z1, z2):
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
        logits = logits.masked_fill(eye, torch.finfo(logits.dtype).min)

        labels = torch.arange(2 * batch_size, device=z.device)
        labels = (labels + batch_size) % (2 * batch_size)

        return F.cross_entropy(logits, labels)
