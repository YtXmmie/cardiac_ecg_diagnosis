"""
Reusable inference module for the ECG-only cardiac diagnosis model.

This module loads a trained ECG encoder + classification head and runs
single-sample inference from an H5 file.
"""

import os
from typing import Optional, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn

from data import ECGAugmentation
from models import ClassificationHead, ECGEncoder
from utils.config import load_config


# ---------------------------------------------------------------------------
# Class names
# ---------------------------------------------------------------------------

# MIMIC-CXR 5-label ordering used in this project.  Override via config['class_names'].
DEFAULT_CLASS_NAMES = [
    "Cardiomegaly",
    "Effusion",
    "Edema",
    "Atelectasis",
    "Consolidation",
]

# Convenience module-level export (same as DEFAULT_CLASS_NAMES unless config overrides).
class_names = DEFAULT_CLASS_NAMES.copy()


def get_class_names(config: Optional[dict] = None, num_classes: int = 5) -> list:
    """Return class names from config, or a sensible default list."""
    if config is not None and "class_names" in config and config["class_names"]:
        return list(config["class_names"])
    if num_classes == len(DEFAULT_CLASS_NAMES):
        return DEFAULT_CLASS_NAMES.copy()
    return [f"Class {i}" for i in range(num_classes)]


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class ECGDiagnosisModel(nn.Module):
    """End-to-end ECG diagnosis model: encoder -> classifier."""

    def __init__(self, encoder: nn.Module, classifier: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------

class ECGTransform:
    """
    Minimal ECG preprocessing transform.

    * Resamples/crops the signal to the target length.
    * In 'train' mode applies the weak ECGAugmentation pipeline.
    * In 'test' mode applies only deterministic per-lead z-score normalization.

    Args:
        fs: sampling frequency (Hz), only used by the train-time augmenter.
        signal_length: expected number of time steps.
        mode: 'train' or 'test'.
    """

    def __init__(self, fs: int = 500, signal_length: int = 1000, mode: str = "test"):
        self.fs = fs
        self.signal_length = signal_length
        self.mode = mode
        if mode == "train":
            self.aug = ECGAugmentation(fs=fs, signal_length=signal_length, mode="weak")
        else:
            self.aug = None

    @staticmethod
    def _resample(x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Nearest-index resample along the time axis."""
        old_len = x.shape[-1]
        if old_len == target_len:
            return x
        indices = torch.linspace(0, old_len - 1, target_len).long()
        return x[..., indices]

    def __call__(self, signal: torch.Tensor) -> torch.Tensor:
        """signal: [C, T] torch.Tensor"""
        if signal.shape[-1] != self.signal_length:
            signal = self._resample(signal, self.signal_length)

        if self.mode == "train" and self.aug is not None:
            signal = self.aug(signal)

        # Deterministic per-lead normalization for test-time stability.
        mean = signal.mean(dim=-1, keepdim=True)
        std = signal.std(dim=-1, keepdim=True)
        signal = (signal - mean) / (std.clamp(min=1e-8))
        return signal


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

def _resolve_state_dict_keys(checkpoint: dict) -> Tuple[str, str]:
    """Infer the encoder and classifier state-dict keys from a checkpoint."""
    enc_key = None
    for key in ("encoder", "encoder_state_dict", "ecg_encoder", "model"):
        if key in checkpoint:
            enc_key = key
            break

    cls_key = None
    for key in ("classifier", "classifier_state_dict", "classifier_head"):
        if key in checkpoint:
            cls_key = key
            break

    if enc_key is None or cls_key is None:
        raise KeyError(
            f"Checkpoint keys {list(checkpoint.keys())} do not contain a recognised "
            "encoder/classifier state dict."
        )
    return enc_key, cls_key


def load_model(checkpoint_dir: str, strategy: str, device: str = "cuda") -> ECGDiagnosisModel:
    """
    Load the final ECG-only diagnosis model for a given strategy.

    Args:
        checkpoint_dir: directory containing `final_ecg_model_{strategy}.pt`.
        strategy: 'contrastive' or 'mae'.
        device: target device ('cuda' or 'cpu').

    Returns:
        An ECGDiagnosisModel (nn.Module) in eval mode, with ``model.config``
        set to the configuration used to build the architecture.
    """
    checkpoint_path = os.path.join(checkpoint_dir, f"final_ecg_model_{strategy}.pt")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the model first, e.g.:\n"
            f"  python train.py --config configs/default.yaml --ecg_strategy {strategy} --stage all"
        )

    # Use map_location so checkpoints saved on CUDA can load on CPU.
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 1. Prefer the config stored inside the checkpoint.
    # 2. Fall back to checkpoint_dir/config.yaml.
    # 3. Fall back to an empty dict (model defaults will be used).
    saved_config = checkpoint.get("config")
    if saved_config is None:
        config_path = os.path.join(checkpoint_dir, "config.yaml")
        if os.path.exists(config_path):
            saved_config = load_config(config_path)
        else:
            saved_config = {}

    # Build the encoder using the strategy-specific config block.
    if strategy == "contrastive":
        enc_cfg = dict(saved_config.get("ecg_encoder", {}))
    else:  # mae
        enc_cfg = dict(saved_config.get("ecg_encoder_mae", {}))
    enc_cfg.setdefault("strategy", strategy)

    cls_cfg = dict(saved_config.get("classifier", {}))
    cls_cfg.setdefault("num_classes", saved_config.get("num_classes", 5))

    encoder = ECGEncoder(**enc_cfg).to(device)
    classifier = ClassificationHead(**cls_cfg).to(device)

    enc_key, cls_key = _resolve_state_dict_keys(checkpoint)
    encoder.load_state_dict(checkpoint[enc_key])
    classifier.load_state_dict(checkpoint[cls_key])

    model = ECGDiagnosisModel(encoder, classifier).to(device)
    model.eval()

    # Attach metadata so callers (e.g. the Streamlit app) can use the same config.
    model.config = saved_config
    model.strategy = strategy
    return model


# ---------------------------------------------------------------------------
# Predict from H5
# ---------------------------------------------------------------------------

def predict_from_h5(
    model: nn.Module,
    h5_path: str,
    index: int,
    device: str,
    ecg_key: str = "ecg",
    signal_length: int = 1000,
    n_leads: int = 12,
    transform: Optional[callable] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a single ECG sample from an H5 file and run inference.

    Args:
        model: loaded ECG diagnosis model.
        h5_path: path to H5 file containing the ECG dataset.
        index: sample index in the dataset.
        device: device to run inference on.
        ecg_key: H5 key for the ECG array.
        signal_length: expected signal length.
        n_leads: expected number of leads.
        transform: optional transform callable. If None, deterministic z-score
            normalization is applied.

    Returns:
        probs: 1-D numpy array of sigmoid probabilities.
        signal: original ECG signal before normalization, shape [C, T].
    """
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        if ecg_key not in f:
            raise KeyError(
                f"Key '{ecg_key}' not found in {h5_path}. Available keys: {list(f.keys())}"
            )
        if index < 0 or index >= f[ecg_key].shape[0]:
            raise IndexError(
                f"Sample index {index} out of range [0, {f[ecg_key].shape[0]})."
            )
        ecg = f[ecg_key][index]

    ecg = torch.from_numpy(np.asarray(ecg)).float()

    # Ensure shape [C, T].
    if ecg.dim() == 1:
        ecg = ecg.unsqueeze(0)
    if ecg.shape[0] != n_leads and ecg.shape[-1] == n_leads:
        ecg = ecg.transpose(0, 1)

    # Resample if needed.
    if ecg.shape[-1] != signal_length:
        indices = torch.linspace(0, ecg.shape[-1] - 1, signal_length).long()
        ecg = ecg[..., indices]

    original_signal = ecg.numpy().copy()

    if transform is None:
        mean = ecg.mean(dim=-1, keepdim=True)
        std = ecg.std(dim=-1, keepdim=True)
        ecg = (ecg - mean) / (std.clamp(min=1e-8))
    else:
        ecg = transform(ecg)

    x = ecg.unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    return probs, original_signal
