"""Reconstruction loss for MAE."""

import torch
import torch.nn as nn


class MAEReconstructionLoss(nn.Module):
    """MSE computed only on masked patches."""

    def __init__(self, norm_pix_loss: bool = False):
        super().__init__()
        self.norm_pix_loss = norm_pix_loss

    def patchify(self, x: torch.Tensor, patch_size: tuple) -> torch.Tensor:
        B, C, T = x.shape
        pC, pT = patch_size
        nC = C // pC
        nT = T // pT
        x = x.reshape(B, nC, pC, nT, pT)
        x = x.permute(0, 1, 3, 2, 4).contiguous()
        x = x.reshape(B, nC * nT, pC * pT)
        return x

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, patch_size: tuple):
        """
        pred:   [B, C, T]
        target: [B, C, T]
        mask:   [B, L]  (1 = masked positions)
        """
        pred_patches = self.patchify(pred, patch_size)
        target_patches = self.patchify(target, patch_size)

        if self.norm_pix_loss:
            mean = target_patches.mean(dim=-1, keepdim=True)
            var = target_patches.var(dim=-1, keepdim=True, unbiased=False)
            target_patches = (target_patches - mean) / (var + 1e-6) ** 0.5

        loss = (pred_patches - target_patches) ** 2
        loss = loss.mean(dim=-1)  # [B, L]
        loss = (loss * mask).sum() / (mask.sum() + 1e-8)
        return loss
