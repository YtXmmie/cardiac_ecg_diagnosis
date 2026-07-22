"""GPU-accelerated batch-level ECG augmentations.

These transforms operate on a batch of ECG signals already on the GPU.
They are designed to be used inside the training loop when the dataset is
small enough to be loaded entirely into RAM, removing CPU augmentation as a
bottleneck.

All methods accept input of shape [B, C, T] and return the same shape.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ECGAugmentationGPU(nn.Module):
    """Batch-level GPU augmentations for ECG signals.

    Args:
        fs: Sampling frequency (Hz).
        signal_length: Number of time samples.
        mode: "weak" skips jitter and temporal crop; "strong" enables all.
        apply: List of augmentation names to apply. If None, a strong default
            set is used.
        p: Probability of applying each augmentation.
    """

    def __init__(
        self,
        fs: int = 500,
        signal_length: int = 1000,
        mode: str = "strong",
        apply: Optional[list] = None,
        p: float = 0.5,
    ):
        super().__init__()
        self.fs = fs
        self.signal_length = signal_length
        self.mode = mode
        self.p = p
        if apply is None:
            self.apply = ["scale_amp", "baseline", "noise", "jitter", "lead_mask", "freq_noise", "temp_crop"]
        else:
            self.apply = apply

    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        """Random lead masking: zero out 1-2 leads per sample."""
        b, c, t = x.shape
        mask = torch.ones_like(x)
        num_mask = torch.randint(1, max(2, c // 6) + 1, (b,))
        for i in range(b):
            if torch.rand(1).item() < self.p:
                idx = torch.randperm(c)[: num_mask[i].item()]
                mask[i, idx] = 0
        return x * mask

    def _scale_amplitude(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.8, 1.2)
        return x * scale

    def _baseline_wander(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        freq = torch.empty(b, 1, 1, device=x.device).uniform_(0.1, 0.5)
        amplitude = torch.empty(b, 1, 1, device=x.device).uniform_(0.1, 0.5)
        t_grid = torch.arange(t, device=x.device, dtype=torch.float32).view(1, 1, -1) / self.fs
        std = x.std(dim=-1, keepdim=True).clamp(min=1e-8)
        baseline = amplitude * std * torch.sin(2 * math.pi * freq * t_grid)
        return x + baseline

    def _noise(self, x: torch.Tensor, snr_db: float = 20.0) -> torch.Tensor:
        signal_power = x.var(dim=-1, keepdim=True).clamp(min=1e-8)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(x) * torch.sqrt(noise_power)
        return x + noise

    def _jitter(self, x: torch.Tensor, jitter_ratio: float = 0.01) -> torch.Tensor:
        """Time jitter: randomly swap adjacent time samples."""
        b, c, t = x.shape
        num_jitter = max(1, int(t * jitter_ratio))
        out = x.clone()
        for _ in range(num_jitter):
            idx = torch.randint(0, t - 1, (b, c), device=x.device)
            # Gather idx and idx+1, then swap via scatter is tricky; do loop per batch.
            # Vectorized version:
            arange_c = torch.arange(c, device=x.device).view(1, -1)
            idx_b = idx.unsqueeze(-1)  # [B, C, 1]
            val_next = out.gather(-1, (idx_b + 1).expand(-1, -1, t))
            val_cur = out.gather(-1, idx_b.expand(-1, -1, t))
            # Simpler: create index grid and swap two columns
            tmp = out[torch.arange(b, device=x.device).unsqueeze(-1), arange_c, idx]
            out[torch.arange(b, device=x.device).unsqueeze(-1), arange_c, idx] = out[
                torch.arange(b, device=x.device).unsqueeze(-1), arange_c, idx + 1
            ]
            out[torch.arange(b, device=x.device).unsqueeze(-1), arange_c, idx + 1] = tmp
        return out

    def _freq_noise(self, x: torch.Tensor, scale: float = 0.05) -> torch.Tensor:
        """Add small perturbation in frequency domain."""
        fft = torch.fft.rfft(x, dim=-1)
        noise = torch.randn_like(fft) * scale * fft.abs().mean(dim=(-2, -1), keepdim=True)
        return torch.fft.irfft(fft + noise, n=x.shape[-1], dim=-1)

    def _temporal_crop(self, x: torch.Tensor, crop_ratio: Tuple[float, float] = (0.8, 1.0)) -> torch.Tensor:
        """Random temporal crop and linear interpolation back to original length."""
        b, c, t = x.shape
        ratio = torch.empty(b, device=x.device).uniform_(*crop_ratio)
        new_len = (t * ratio).long().clamp(min=1)
        start = (torch.rand(b, device=x.device) * (t - new_len + 1).clamp(min=0)).long()

        # Crop each sample and pad to the max crop length so we can batch-interpolate.
        max_new_len = int(new_len.max().item())
        cropped_padded = torch.zeros(b, c, max_new_len, device=x.device, dtype=x.dtype)
        for i in range(b):
            ln = new_len[i].item()
            cropped_padded[i, :, :ln] = x[i, :, start[i]: start[i] + ln]

        out = F.interpolate(cropped_padded, size=t, mode="linear", align_corners=False)
        return out

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply enabled augmentations to a GPU batch.

        Args:
            x: [B, C, T] tensor on GPU.
        Returns:
            Augmented [B, C, T] tensor.
        """
        for aug in self.apply:
            if torch.rand(1).item() > self.p:
                continue
            if self.mode == "weak" and aug in ("jitter", "temp_crop"):
                continue
            if aug == "scale_amp":
                x = self._scale_amplitude(x)
            elif aug == "baseline":
                x = self._baseline_wander(x)
            elif aug == "noise":
                x = self._noise(x)
            elif aug == "jitter":
                x = self._jitter(x)
            elif aug == "lead_mask":
                x = self._mask(x)
            elif aug == "freq_noise":
                x = self._freq_noise(x)
            elif aug == "temp_crop":
                x = self._temporal_crop(x)
        return x
