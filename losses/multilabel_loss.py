"""Configurable multi-label classification losses.

Supports weighted BCE, focal loss, asymmetric loss, and arbitrary
combinations of the three. Designed for heavily imbalanced multi-label
problems such as ECG-based thoracic disease classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .asymmetric_loss import AsymmetricLoss


class WeightedBCELoss(nn.Module):
    """Binary cross-entropy with optional per-class positive weights.

    Args:
        pos_weight: Tensor of shape [num_classes] giving the weight for
            positive samples of each class. If None, no weighting is applied.
    """

    def __init__(self, pos_weight=None):
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight
        )


class FocalLoss(nn.Module):
    """Binary focal loss for multi-label classification.

    Down-weights easy examples and focuses training on hard negatives and
    positives. Compared with plain BCE, this can improve recall on rare
    positive classes.

    Args:
        gamma: Focusing parameter. Higher values down-weight easy examples
            more aggressively.
        alpha: Balance parameter. Values > 0.5 up-weight positive samples.
    """

    def __init__(self, gamma=2.0, alpha=0.5):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = targets * probs + (1 - targets) * (1 - probs)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()


class CombinedLoss(nn.Module):
    """Weighted combination of BCE, focal and asymmetric losses.

    The three constituent losses can be toggled independently via their
    weights. This makes it easy to ablate loss designs without changing
    training code.

    Args:
        bce_weight: Weight for weighted BCE. If 0, BCE is disabled.
        focal_weight: Weight for focal loss. If 0, focal is disabled.
        asl_weight: Weight for asymmetric loss. If 0, ASL is disabled.
        pos_weight: Positive weights passed to BCE.
        focal_gamma, focal_alpha: Focal loss hyperparameters.
        asl_gamma_neg, asl_gamma_pos, asl_clip: ASL hyperparameters.
    """

    def __init__(
        self,
        bce_weight=1.0,
        focal_weight=0.0,
        asl_weight=0.0,
        pos_weight=None,
        focal_gamma=2.0,
        focal_alpha=0.5,
        asl_gamma_neg=3,
        asl_gamma_pos=1,
        asl_clip=0.05,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.focal_weight = focal_weight
        self.asl_weight = asl_weight

        self.bce = (
            WeightedBCELoss(pos_weight)
            if bce_weight > 0
            else None
        )
        self.focal = (
            FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
            if focal_weight > 0
            else None
        )
        self.asl = (
            AsymmetricLoss(
                gamma_neg=asl_gamma_neg,
                gamma_pos=asl_gamma_pos,
                clip=asl_clip,
            )
            if asl_weight > 0
            else None
        )

    def forward(self, logits, targets):
        loss = 0.0
        if self.bce is not None:
            loss = loss + self.bce_weight * self.bce(logits, targets)
        if self.focal is not None:
            loss = loss + self.focal_weight * self.focal(logits, targets)
        if self.asl is not None:
            loss = loss + self.asl_weight * self.asl(logits, targets)
        return loss
