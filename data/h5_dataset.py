"""
H5 dataset loaders for MIMIC ECG and paired ECG-CXR data.

Keys are configurable because H5 file schemas may vary. Default keys are set to
common names; inspect_data.py will print the actual keys so the user can update
the config if needed.

Worker-local file handles are used to avoid reopening the H5 file for every
sample when num_workers > 0.
"""

from typing import Callable, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class _H5DatasetBase(Dataset):
    """Base class managing a worker-local read-only H5 file handle."""

    def __init__(self, h5_path: str):
        self.h5_path = h5_path
        self._worker_file = None
        self._local_pid = None

    def _get_file(self):
        import os

        pid = os.getpid()
        if self._worker_file is None or self._local_pid != pid:
            self._worker_file = h5py.File(self.h5_path, "r", libver="latest", swmr=True)
            self._local_pid = pid
        return self._worker_file

    def __del__(self):
        if self._worker_file is not None:
            try:
                self._worker_file.close()
            except Exception:
                pass

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_worker_file"] = None
        state["_local_pid"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._worker_file = None
        self._local_pid = None


class CXROnlyDataset(_H5DatasetBase):
    """Dataset that loads only CXR and labels for supervised CXR pretraining."""

    def __init__(
        self,
        h5_path: str,
        cxr_key: str = "images",
        label_key: str = "labels",
        cxr_transform: Optional[Callable] = None,
        num_samples: Optional[int] = None,
    ):
        super().__init__(h5_path)
        self.cxr_key = cxr_key
        self.label_key = label_key
        self.cxr_transform = cxr_transform

        with h5py.File(h5_path, "r") as f:
            self.total_len = f[cxr_key].shape[0]
            for key in [cxr_key, label_key]:
                if key not in f:
                    raise KeyError(f"Key '{key}' not found in {h5_path}. Available keys: {list(f.keys())}")
        self.num_samples = min(num_samples, self.total_len) if num_samples else self.total_len

    def __len__(self) -> int:
        return self.num_samples

    def _load_cxr(self, idx: int) -> torch.Tensor:
        cxr = self._get_file()[self.cxr_key][idx]
        cxr = torch.from_numpy(np.asarray(cxr)).float()
        if cxr.dim() == 3 and cxr.shape[-1] == 3:
            cxr = cxr.permute(2, 0, 1)
        return cxr

    def _load_label(self, idx: int) -> torch.Tensor:
        label = self._get_file()[self.label_key][idx]
        label = torch.from_numpy(np.asarray(label)).float()
        if label.dim() == 0:
            label = label.unsqueeze(0)
        return label

    def __getitem__(self, idx: int):
        cxr = self._load_cxr(idx)
        labels = self._load_label(idx)
        if self.cxr_transform is not None:
            cxr = self.cxr_transform(cxr)
        return cxr, labels


class H5ECGDataset(_H5DatasetBase):
    """Dataset for unpaired ECG signals used in self-supervised pretraining."""

    def __init__(
        self,
        h5_path: str,
        ecg_key: str = "ecg",
        signal_length: int = 1000,
        n_leads: int = 12,
        transform: Optional[Callable] = None,
        num_samples: Optional[int] = None,
    ):
        super().__init__(h5_path)
        self.ecg_key = ecg_key
        self.signal_length = signal_length
        self.n_leads = n_leads
        self.transform = transform

        with h5py.File(h5_path, "r") as f:
            ds = f[ecg_key]
            self.total_len = ds.shape[0]
            self.shape = ds.shape
        self.num_samples = min(num_samples, self.total_len) if num_samples else self.total_len

    def __len__(self) -> int:
        return self.num_samples

    def _load_ecg(self, idx: int) -> torch.Tensor:
        ecg = self._get_file()[self.ecg_key][idx]
        ecg = torch.from_numpy(np.asarray(ecg)).float()
        # Ensure shape [C, T]
        if ecg.dim() == 1:
            ecg = ecg.unsqueeze(0)
        if ecg.shape[0] != self.n_leads and ecg.shape[-1] == self.n_leads:
            ecg = ecg.transpose(0, 1)
        if ecg.shape[-1] != self.signal_length:
            ecg = self._resample(ecg, self.signal_length)
        return ecg

    def _resample(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        old_len = x.shape[-1]
        if old_len == target_len:
            return x
        indices = torch.linspace(0, old_len - 1, target_len)
        indices = indices.long()
        return x[..., indices]

    def __getitem__(self, idx: int):
        ecg = self._load_ecg(idx)
        if self.transform is not None:
            v1 = self.transform(ecg)
            v2 = self.transform(ecg)
            return v1, v2
        return ecg, ecg


class H5PairedDataset(_H5DatasetBase):
    """Dataset for paired ECG-CXR with multi-label annotations."""

    def __init__(
        self,
        h5_path: str,
        ecg_key: str = "ecg",
        cxr_key: str = "images",
        label_key: str = "labels",
        signal_length: int = 1000,
        n_leads: int = 12,
        img_size: Tuple[int, int] = (224, 224),
        ecg_transform: Optional[Callable] = None,
        cxr_transform: Optional[Callable] = None,
        stage: str = "alignment",
        num_samples: Optional[int] = None,
    ):
        super().__init__(h5_path)
        self.ecg_key = ecg_key
        self.cxr_key = cxr_key
        self.label_key = label_key
        self.signal_length = signal_length
        self.n_leads = n_leads
        self.img_size = img_size
        self.ecg_transform = ecg_transform
        self.cxr_transform = cxr_transform
        self.stage = stage

        with h5py.File(h5_path, "r") as f:
            self.total_len = f[ecg_key].shape[0]
            for key in [ecg_key, cxr_key, label_key]:
                if key not in f:
                    raise KeyError(
                        f"Key '{key}' not found in {h5_path}. Available keys: {list(f.keys())}"
                    )
        self.num_samples = min(num_samples, self.total_len) if num_samples else self.total_len

    def __len__(self) -> int:
        return self.num_samples

    def _load_ecg(self, idx: int) -> torch.Tensor:
        ecg = self._get_file()[self.ecg_key][idx]
        ecg = torch.from_numpy(np.asarray(ecg)).float()
        if ecg.dim() == 1:
            ecg = ecg.unsqueeze(0)
        if ecg.shape[0] != self.n_leads and ecg.shape[-1] == self.n_leads:
            ecg = ecg.transpose(0, 1)
        if ecg.shape[-1] != self.signal_length:
            ecg = self._resample(ecg, self.signal_length)
        return ecg

    def _load_cxr(self, idx: int) -> torch.Tensor:
        cxr = self._get_file()[self.cxr_key][idx]
        cxr = torch.from_numpy(np.asarray(cxr)).float()
        # Common H5 schemas store CXR as [H, W, 3] uint8 or [3, H, W] float
        if cxr.dim() == 3 and cxr.shape[-1] == 3:
            cxr = cxr.permute(2, 0, 1)  # -> [3, H, W]
        # CXR in the provided H5 is already float32 in [0, 1].
        return cxr

    def _load_label(self, idx: int) -> torch.Tensor:
        label = self._get_file()[self.label_key][idx]
        label = torch.from_numpy(np.asarray(label)).float()
        if label.dim() == 0:
            label = label.unsqueeze(0)
        return label

    def _resample(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        old_len = x.shape[-1]
        if old_len == target_len:
            return x
        indices = torch.linspace(0, old_len - 1, target_len).long()
        return x[..., indices]

    def __getitem__(self, idx: int):
        ecg = self._load_ecg(idx)
        if self.stage == "pretrain_ecg":
            if self.ecg_transform is not None:
                return self.ecg_transform(ecg), self.ecg_transform(ecg)
            return ecg, ecg

        labels = self._load_label(idx)
        if self.stage == "finetune":
            if self.ecg_transform is not None:
                ecg = self.ecg_transform(ecg)
            return ecg, labels

        cxr = self._load_cxr(idx)
        if self.cxr_transform is not None:
            cxr = self.cxr_transform(cxr)

        if self.stage == "pretrain_cxr":
            return cxr, labels

        if self.stage == "alignment":
            if self.ecg_transform is not None:
                ecg = self.ecg_transform(ecg)
            return ecg, cxr, labels

        raise ValueError(f"Unknown stage: {self.stage}")


def worker_init_fn(worker_id: int):
    """Initialize worker-local H5 file handles."""
    pass  # worker-local handles are opened lazily in _get_file()
