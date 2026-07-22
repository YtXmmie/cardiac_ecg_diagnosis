"""Asymmetric Loss for multi-label classification."""
import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss (ASL) for multi-label classification.

    Reduces the weight of easy negative samples while preserving
    positive sample signals.

    Args:
        gamma_neg: Focusing parameter for negative samples (default: 4)
        gamma_pos: Focusing parameter for positive samples (default: 1)
        clip: Probability clipping value for negative samples (default: 0.05)
        eps: Small value for numerical stability
        disable_torch_grad_focal_loss: Whether to disable gradient for focal loss
    """
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8,
                 disable_torch_grad_focal_loss=False):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss

    def forward(self, logits, targets):
        """
        Args:
            logits: [B, num_classes] raw logits
            targets: [B, num_classes] binary labels (0 or 1)
        Returns:
            loss: scalar
        """
        probs = torch.sigmoid(logits)

        # Positive samples
        log_pred_pos = torch.log(probs.clamp(min=self.eps))
        los_pos = targets * log_pred_pos
        los_pos = los_pos * (1 - probs) ** self.gamma_pos

        # Negative samples with clipping
        if self.clip > 0:
            neg_probs = probs.clamp(max=1-self.clip)
        else:
            neg_probs = probs
        log_pred_neg = torch.log((1 - neg_probs).clamp(min=self.eps))
        los_neg = (1 - targets) * log_pred_neg
        los_neg = los_neg * neg_probs ** self.gamma_neg

        loss = -(los_pos + los_neg).sum() / targets.size(0)
        return loss
