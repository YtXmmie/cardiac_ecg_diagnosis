"""Diffusion loss utilities for ECG latent diffusion.

Includes:
  - LatentMSELoss: simple MSE on predicted noise in latent space
  - LatentDiffusionLoss: standard diffusion objective with optional signal-space MSE
  - Noise schedule utilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentDiffusionLoss(nn.Module):
    """Standard diffusion training loss: MSE between predicted and true noise.

    Optionally adds an auxiliary signal-space reconstruction loss to help the
    VAE decoder stay aligned with the encoder.
    """

    def __init__(self, signal_aux_weight: float = 0.0):
        super().__init__()
        self.signal_aux_weight = signal_aux_weight

    def forward(
        self,
        pred_noise: torch.Tensor,
        true_noise: torch.Tensor,
        pred_x: torch.Tensor = None,
        target_x: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            pred_noise: [B, L, D] predicted noise in latent space
            true_noise: [B, L, D] ground-truth noise
            pred_x:     [B, C, T] optional reconstructed signal
            target_x:   [B, C, T] optional original signal
        Returns:
            scalar loss
        """
        loss = F.mse_loss(pred_noise, true_noise)
        if self.signal_aux_weight > 0 and pred_x is not None and target_x is not None:
            loss_aux = F.mse_loss(pred_x, target_x)
            loss = loss + self.signal_aux_weight * loss_aux
        return loss
