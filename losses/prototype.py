"""Prototype contrastive loss (AimTS-style)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeContrastiveLoss(nn.Module):
    """Prototype-based contrastive loss for better class separability."""

    def __init__(self, num_classes: int, feature_dim: int, temperature: float = 0.07):
        super().__init__()
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_classes, feature_dim), dim=1))
        self.temperature = temperature
        self.register_buffer("counts", torch.zeros(num_classes))

    @torch.no_grad()
    def update_prototypes(self, features: torch.Tensor, labels: torch.Tensor):
        features = F.normalize(features, dim=1)
        for c in range(self.prototypes.shape[0]):
            mask = labels == c
            if mask.sum() == 0:
                continue
            class_mean = features[mask].mean(0)
            momentum = 0.9 if self.counts[c] > 100 else 0.5
            self.prototypes[c] = F.normalize(
                momentum * self.prototypes[c] + (1 - momentum) * class_mean,
                dim=0,
            )
            self.counts[c] += mask.sum()

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.update_prototypes(features.detach(), labels)
        features = F.normalize(features, dim=1)
        prototypes = F.normalize(self.prototypes, dim=1)
        similarity = torch.mm(features, prototypes.t()) / self.temperature

        positive_mask = F.one_hot(labels, num_classes=self.prototypes.shape[0]).float()
        pos_sim = (similarity * positive_mask).sum(1)
        exp_sim = torch.exp(similarity)
        neg_mask = 1 - positive_mask
        denominator = (exp_sim * positive_mask).sum(1) + (exp_sim * neg_mask).sum(1)

        loss = -torch.log(torch.exp(pos_sim) / (denominator + 1e-8))
        return loss.mean()
