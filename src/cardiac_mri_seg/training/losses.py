"""Multiclass cross-entropy plus foreground soft Dice loss."""

import torch
from torch import nn
from torch.nn import functional as F


class DiceCrossEntropyLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0, cross_entropy_weight: float = 1.0, smooth: float = 1e-5):
        super().__init__()
        if dice_weight < 0 or cross_entropy_weight < 0 or dice_weight + cross_entropy_weight == 0:
            raise ValueError("Loss weights must be nonnegative and not both zero")
        self.dice_weight = dice_weight
        self.cross_entropy_weight = cross_entropy_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or target.ndim != 3 or logits.shape[0] != target.shape[0] or logits.shape[-2:] != target.shape[-2:]:
            raise ValueError(f"Expected logits BCHW and target BHW, got {logits.shape} and {target.shape}")
        ce = F.cross_entropy(logits, target.long())
        probabilities = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target.long(), num_classes=logits.shape[1]).permute(0, 3, 1, 2).to(probabilities.dtype)
        probabilities = probabilities[:, 1:]
        one_hot = one_hot[:, 1:]
        dims = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dims)
        denominator = probabilities.sum(dims) + one_hot.sum(dims)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (denominator + self.smooth)).mean()
        return self.cross_entropy_weight * ce + self.dice_weight * dice_loss
