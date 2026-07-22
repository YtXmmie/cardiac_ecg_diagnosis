"""Common utilities."""

import os
import random
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def set_seed(seed: int, deterministic: bool = True):
    """Set all random seeds and (optionally) force deterministic CuDNN behavior."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def worker_init_fn(worker_id: int):
    """Initialize each DataLoader worker with a reproducible seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class EarlyStopping:
    """Early stopping with optional saving of the best model state."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 1e-4,
        mode: str = "min",
        save_best_state: bool = True,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.save_best_state = save_best_state
        self.counter = 0
        self.best_value = float("inf") if mode == "min" else float("-inf")
        self.early_stop = False
        self.best_state: Optional[Dict] = None

    def _is_better(self, value: float) -> bool:
        if self.mode == "min":
            return value < self.best_value - self.min_delta
        return value > self.best_value + self.min_delta

    def __call__(self, value: float, model: Optional[nn.Module] = None) -> bool:
        """Return True if a new best was found; set early_stop when patience exceeded."""
        if self._is_better(value):
            self.best_value = value
            self.counter = 0
            if self.save_best_state and model is not None:
                self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False

    def restore_best(self, model: nn.Module):
        """Restore the best saved state to the model."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def get_linear_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    eta_min: float = 1e-6,
):
    """Linear warmup followed by cosine annealing."""
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_epochs
        )
    else:
        warmup = None

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=eta_min
    )

    if warmup is None:
        return cosine
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


@torch.no_grad()
def evaluate_classification_loss(
    model: nn.Module,
    classifier: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Compute average BCE-with-logits loss over a dataloader."""
    model.eval()
    classifier.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in dataloader:
        if len(batch) == 3:
            ecg, _, labels = batch
        else:
            ecg, labels = batch
        ecg = ecg.to(device)
        labels = labels.to(device)
        logits = classifier(model(ecg))
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
        total_loss += loss.item()
        total_samples += labels.size(0)
    model.train()
    classifier.train()
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_contrastive_loss(
    encoder: nn.Module,
    proj: nn.Module,
    dataloader: DataLoader,
    loss_fn,
    device: torch.device,
) -> float:
    """Compute average contrastive loss over a dataloader."""
    encoder.eval()
    proj.eval()
    total_loss = 0.0
    total_samples = 0
    for v1, v2 in dataloader:
        v1, v2 = v1.to(device), v2.to(device)
        z1 = proj(encoder(v1))
        z2 = proj(encoder(v2))
        loss = loss_fn(z1, z2)
        total_loss += loss.item() * v1.size(0)
        total_samples += v1.size(0)
    encoder.train()
    proj.train()
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_mae_loss(
    mae: nn.Module,
    dataloader: DataLoader,
    loss_fn,
    patch_size: tuple,
    device: torch.device,
) -> float:
    """Compute average MAE reconstruction loss over a dataloader."""
    mae.eval()
    total_loss = 0.0
    total_samples = 0
    for v1, _ in dataloader:
        v1 = v1.to(device)
        pred, mask, _ = mae(v1)
        loss = loss_fn(pred, v1, mask, patch_size)
        total_loss += loss.item() * v1.size(0)
        total_samples += v1.size(0)
    mae.train()
    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_diffusion_loss(
    diffusion: nn.Module,
    dataloader: DataLoader,
    loss_fn,
    device: torch.device,
) -> float:
    """Compute average diffusion noise-prediction MSE over a dataloader."""
    diffusion.eval()
    total_loss = 0.0
    total_samples = 0
    for v1, _ in dataloader:
        v1 = v1.to(device)
        pred_noise, true_noise, _, _, _ = diffusion(v1, return_pred_x=False)
        loss = loss_fn(pred_noise, true_noise)
        total_loss += loss.item() * v1.size(0)
        total_samples += v1.size(0)
    diffusion.train()
    return total_loss / max(total_samples, 1)


def setup_reproducibility(seed: int = 42, deterministic: bool = True):
    """One-call setup for reproducible training."""
    set_seed(seed, deterministic=deterministic)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
