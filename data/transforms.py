"""ECG and CXR transforms / augmentations."""

import random
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T


class ECGAugmentation:
    """
    Semantic-safe ECG augmentations (AimTS insight).

    Safe: time scaling, amplitude scaling, baseline wander, low-level noise.
    Caution: time jitter may change waveform semantics.
    """

    def __init__(
        self,
        fs: int = 500,
        signal_length: int = 1000,
        mode: str = "weak",
        apply: Optional[list] = None,
    ):
        self.fs = fs
        self.signal_length = signal_length
        self.mode = mode
        if apply is None:
            # Default fast augmentations. time_scale is expensive (interp) and excluded by default.
            self.apply = ["scale_amp", "baseline", "noise"]
        else:
            self.apply = apply

    def _interpolate_1d(self, arr, target_len: int):
        """Interpolate 1D array (np.ndarray or torch.Tensor, CPU/CUDA)."""
        old_len = arr.shape[-1] if hasattr(arr, 'shape') else len(arr)
        if old_len == target_len:
            return arr
        if isinstance(arr, np.ndarray):
            x_old = np.linspace(0, 1, old_len)
            x_new = np.linspace(0, 1, target_len)
            return np.interp(x_new, x_old, arr)
        # torch.Tensor
        in_tensor = arr
        if in_tensor.dim() == 1:
            in_tensor = in_tensor.unsqueeze(0).unsqueeze(0)
        elif in_tensor.dim() == 2:
            in_tensor = in_tensor.unsqueeze(0)
        out = F.interpolate(in_tensor, size=target_len, mode='linear', align_corners=False)
        if arr.dim() == 1:
            out = out.squeeze(0).squeeze(0)
        elif arr.dim() == 2:
            out = out.squeeze(0)
        return out

    def scale_time(self, signal: torch.Tensor, scale_range=(0.9, 1.1)) -> torch.Tensor:
        scale = random.uniform(*scale_range)
        orig_len = signal.shape[-1]
        new_len = max(1, int(orig_len * scale))
        if signal.dim() == 2:  # [C, T]
            # F.interpolate on [1, C, T] -> [1, C, new_len]
            out = F.interpolate(signal.unsqueeze(0), size=new_len, mode='linear', align_corners=False).squeeze(0)
        else:
            out = F.interpolate(signal.unsqueeze(0).unsqueeze(0), size=new_len, mode='linear', align_corners=False).squeeze(0).squeeze(0)
        return self._pad_or_crop_torch(out, orig_len)

    def _pad_or_crop_torch(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        cur_len = x.shape[-1]
        if cur_len > target_len:
            start = (cur_len - target_len) // 2
            return x[..., start:start + target_len]
        elif cur_len < target_len:
            pad_left = (target_len - cur_len) // 2
            pad_right = target_len - cur_len - pad_left
            return F.pad(x, (pad_left, pad_right), mode='constant')
        return x

    def scale_amplitude(self, signal: torch.Tensor, scale_range=(0.8, 1.2)) -> torch.Tensor:
        scale = random.uniform(*scale_range)
        return signal * scale

    def baseline_wander(self, signal: torch.Tensor, freq_range=(0.1, 0.5)) -> torch.Tensor:
        freq = random.uniform(*freq_range)
        amplitude = random.uniform(0.1, 0.5) * float(signal.std())
        t = torch.arange(signal.shape[-1], dtype=torch.float32) / self.fs
        baseline = amplitude * torch.sin(2 * np.pi * freq * t)
        if signal.dim() == 2:
            baseline = baseline.unsqueeze(0).expand(signal.shape[0], -1)
        return signal + baseline.to(signal.device)

    def add_noise(self, signal: torch.Tensor, snr_db: float = 20.0) -> torch.Tensor:
        signal_power = signal.var()
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(signal) * torch.sqrt(noise_power.clamp(min=1e-8))
        return signal + noise

    def time_jitter(self, signal: torch.Tensor, jitter_ratio: float = 0.01) -> torch.Tensor:
        jittered = signal.clone()
        num_jitter = max(1, int(signal.shape[-1] * jitter_ratio))
        for _ in range(num_jitter):
            idx = random.randint(0, signal.shape[-1] - 2)
            jittered[..., idx] = jittered[..., idx + 1]
        return jittered

    def lead_masking(self, signal, mask_prob=0.1):
        """随机将 1-2 个导联置零，模拟导联脱落。"""
        if random.random() < mask_prob:
            num_leads = signal.shape[0]
            num_mask = random.randint(1, max(1, num_leads // 6))
            mask_indices = random.sample(range(num_leads), num_mask)
            signal = signal.clone()
            signal[mask_indices, :] = 0
        return signal

    def frequency_noise(self, signal, scale=0.05):
        """在频域添加小扰动。"""
        fft = torch.fft.rfft(signal, dim=-1)
        noise = torch.randn_like(fft) * scale * fft.abs().mean()
        return torch.fft.irfft(fft + noise, n=signal.shape[-1], dim=-1)

    def temporal_crop(self, signal, crop_ratio=(0.8, 1.0)):
        """随机裁剪时间窗口后插值回原长度。"""
        ratio = random.uniform(*crop_ratio)
        orig_len = signal.shape[-1]
        new_len = int(orig_len * ratio)
        if new_len >= orig_len:
            return signal
        start = random.randint(0, orig_len - new_len)
        cropped = signal[..., start:start+new_len]
        return F.interpolate(cropped.unsqueeze(0), size=orig_len, mode='linear', align_corners=False).squeeze(0)

    def _pad_or_crop(self, arr: np.ndarray, target_len: int) -> np.ndarray:
        if len(arr) > target_len:
            start = (len(arr) - target_len) // 2
            return arr[start : start + target_len]
        elif len(arr) < target_len:
            pad_left = (target_len - len(arr)) // 2
            pad_right = target_len - len(arr) - pad_left
            return np.pad(arr, (pad_left, pad_right), mode="constant")
        return arr

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        """signal: [C, T] torch.Tensor"""
        signal = signal.clone()
        # 随机打乱增强顺序
        all_augs = self.apply + ["lead_mask", "freq_noise", "temp_crop"]
        random.shuffle(all_augs)
        for aug in all_augs:
            if self.mode == "weak" and aug in ("jitter", "temp_crop"):
                continue
            if aug == "scale_time":
                signal = self.scale_time(signal)
            elif aug == "scale_amp":
                signal = self.scale_amplitude(signal)
            elif aug == "baseline":
                signal = self.baseline_wander(signal)
            elif aug == "noise":
                signal = self.add_noise(signal)
            elif aug == "jitter":
                signal = self.time_jitter(signal)
            elif aug == "lead_mask":
                signal = self.lead_masking(signal)
            elif aug == "freq_noise":
                signal = self.frequency_noise(signal)
            elif aug == "temp_crop":
                signal = self.temporal_crop(signal)
        return signal


class CXRTransform:
    """Standard CXR preprocessing for torch.Tensor [C, H, W] images."""

    def __init__(self, img_size: int = 224, mode: str = "train"):
        self.img_size = img_size
        self.mode = mode
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        # image: [C, H, W] torch.Tensor in [0, 1]
        if image.dim() == 3 and image.shape[0] not in (1, 3):
            image = image.permute(2, 0, 1)
        image = F.interpolate(
            image.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        if self.mode == "train":
            if torch.rand(1).item() < 0.5:
                image = torch.flip(image, dims=[-1])
        image = self.normalize(image)
        return image
