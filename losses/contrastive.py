"""Contrastive losses: InfoNCE and AHNP supervised cross-modal alignment."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """Symmetric InfoNCE loss for paired views."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        batch_size = z_i.shape[0]
        sim_matrix = torch.mm(z_i, z_j.t()) / self.temperature
        labels = torch.arange(batch_size, device=z_i.device)
        loss_i = F.cross_entropy(sim_matrix, labels)
        loss_j = F.cross_entropy(sim_matrix.t(), labels)
        return (loss_i + loss_j) / 2


class AHNPSupervisedCMA(nn.Module):
    """
    Adaptive Hard Negative Penalty (AHNP) for supervised cross-modal alignment.

    Inspired by CroMoTEX. For each anchor ECG, positives are CXR samples with the
    same label; negatives are CXR samples with different labels. Hard negatives
    (similarity above an EMA threshold) receive higher weights.
    """

    def __init__(self, temperature: float = 0.07, beta: float = 1.0, stat_decay: float = 0.9):
        super().__init__()
        self.temperature = temperature
        self.beta = beta
        self.stat_decay = stat_decay
        self.register_buffer("neg_mean", torch.tensor(0.0))
        self.register_buffer("neg_var", torch.tensor(1.0))

    @torch.no_grad()
    def update_statistics(self, neg_similarities: torch.Tensor):
        if neg_similarities.numel() == 0:
            return
        batch_mean = neg_similarities.mean()
        batch_var = (
            neg_similarities.var(unbiased=False)
            if neg_similarities.numel() > 1
            else torch.tensor(0.0, device=neg_similarities.device)
        )
        self.neg_mean = self.stat_decay * self.neg_mean + (1 - self.stat_decay) * batch_mean
        self.neg_var = self.stat_decay * self.neg_var + (1 - self.stat_decay) * batch_var

    def compute_weights(self, neg_similarities: torch.Tensor) -> torch.Tensor:
        threshold = self.neg_mean + torch.sqrt(torch.clamp(self.neg_var, min=1e-8))
        weights = torch.ones_like(neg_similarities)
        hard_mask = neg_similarities > threshold
        if hard_mask.any():
            hardness = (neg_similarities[hard_mask] - threshold) / self.temperature
            weights[hard_mask] = 1.0 + self.beta * hardness
        return weights

    def forward(self, z_ecg: torch.Tensor, z_cxr: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        z_ecg: [B, D]
        z_cxr: [B, D]
        labels: [B] or [B, num_classes]
        """
        if labels.dim() == 2:
            # multi-label: treat each unique label vector as a class
            labels = labels.argmax(dim=1)

        sim_matrix = torch.mm(z_ecg, z_cxr.t()) / self.temperature
        label_match = labels.unsqueeze(0) == labels.unsqueeze(1)

        losses = []
        for i in range(z_ecg.shape[0]):
            pos_sims = sim_matrix[i][label_match[i]]
            neg_sims = sim_matrix[i][~label_match[i]]

            if pos_sims.numel() > 0 and neg_sims.numel() > 0:
                self.update_statistics(neg_sims.detach())
                neg_weights = self.compute_weights(neg_sims)
                pos_exp = torch.exp(pos_sims).sum()
                neg_exp = (neg_weights * torch.exp(neg_sims)).sum()
                loss_i = -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8))
            elif pos_sims.numel() > 0:
                loss_i = -torch.log(torch.exp(pos_sims).sum() / (torch.exp(pos_sims).sum() + 1e-8))
            else:
                loss_i = torch.tensor(0.0, device=z_ecg.device)
            losses.append(loss_i)

        return torch.stack(losses).mean()
