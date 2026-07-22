"""In-memory dataset loaders for fast training."""

from typing import Callable, List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class InMemoryECGDataset(Dataset):
    """Loads all ECG signals and labels into RAM for fast indexing.

    This avoids repeated H5 I/O and is ideal when the dataset fits in memory
    (e.g. ~2 GB for the current MIMIC-matched ECG split).

    Args:
        h5_path: Path to the H5 file.
        ecg_key: Key for the ECG dataset.
        label_key: Key for the label dataset.
        signal_length: Expected signal length.
        n_leads: Expected number of leads.
        transform: Optional callable applied to the ECG tensor after loading.
            If None, the raw [C, T] tensor is returned.
        num_samples: Optional subset size for quick experiments.
        class_indices: Optional list of label column indices to keep. Allows
            training/evaluating on a subset of classes (e.g. 4-class by
            dropping Edema).
    """

    def __init__(
        self,
        h5_path: str,
        ecg_key: str = "ecg",
        label_key: Optional[str] = "labels",
        signal_length: int = 1000,
        n_leads: int = 12,
        transform: Optional[Callable] = None,
        num_samples: Optional[int] = None,
        class_indices: Optional[List[int]] = None,
    ):
        super().__init__()
        self.signal_length = signal_length
        self.n_leads = n_leads
        self.transform = transform
        self.class_indices = class_indices
        self.has_labels = label_key is not None

        with h5py.File(h5_path, "r") as f:
            ecg = np.asarray(f[ecg_key][:])
            labels = np.asarray(f[label_key][:]) if self.has_labels else None

        # Ensure shape [N, C, T]
        if ecg.ndim == 1:
            ecg = ecg[np.newaxis, np.newaxis, :]
        elif ecg.ndim == 2:
            ecg = ecg[:, np.newaxis, :]

        if ecg.shape[1] != n_leads and ecg.shape[-1] == n_leads:
            ecg = np.transpose(ecg, (0, 2, 1))

        if ecg.shape[-1] != signal_length:
            old_len = ecg.shape[-1]
            indices = np.linspace(0, old_len - 1, signal_length).astype(np.int64)
            ecg = ecg[..., indices]

        self.ecg = torch.from_numpy(ecg).float()

        if self.has_labels:
            self.labels = torch.from_numpy(np.asarray(labels)).float()
            if self.labels.ndim == 1:
                self.labels = self.labels.unsqueeze(1)

            if self.class_indices is not None:
                self.labels = self.labels[:, self.class_indices]
                expected_n_classes = len(self.class_indices)
            else:
                expected_n_classes = self.labels.shape[1]

            if self.labels.shape[1] != expected_n_classes:
                raise ValueError(
                    f"Label shape {self.labels.shape} does not match expected num_classes={expected_n_classes}"
                )
        else:
            self.labels = None

        self.total_len = len(self.ecg)
        self.num_samples = min(num_samples, self.total_len) if num_samples else self.total_len

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        ecg = self.ecg[idx]
        if self.transform is not None:
            ecg = self.transform(ecg)
        if self.has_labels:
            labels = self.labels[idx]
            return ecg, labels
        return ecg, ecg
