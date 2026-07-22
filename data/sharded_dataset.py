"""
Sharded H5 dataset for faster multi-worker loading.

Large single H5 files suffer from random-access seek overhead when multiple
workers read concurrently. This module splits the pretraining H5 into N smaller
shards. Each worker owns a local file handle per shard and reads sequentially
within the shard.
"""

import os
from glob import glob
from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class ShardedECGDataset(Dataset):
    """ECG dataset backed by multiple small H5 shards."""

    def __init__(
        self,
        shard_dir: str,
        ecg_key: str = "ecg",
        signal_length: int = 1000,
        n_leads: int = 12,
        transform=None,
        num_samples: Optional[int] = None,
    ):
        self.shard_dir = shard_dir
        self.ecg_key = ecg_key
        self.signal_length = signal_length
        self.n_leads = n_leads
        self.transform = transform

        self.shard_files = sorted(glob(os.path.join(shard_dir, "shard_*.h5")))
        if len(self.shard_files) == 0:
            raise ValueError(f"No shards found in {shard_dir}")

        self.shard_sizes = []
        self.shard_cumsum = [0]
        for f in self.shard_files:
            with h5py.File(f, "r") as h:
                size = h[ecg_key].shape[0]
            self.shard_sizes.append(size)
            self.shard_cumsum.append(self.shard_cumsum[-1] + size)

        self.total_len = self.shard_cumsum[-1]
        self.num_samples = min(num_samples, self.total_len) if num_samples else self.total_len

        # Worker-local handles
        self._handles = {}
        self._local_pid = None

    def _get_handle(self, shard_idx: int):
        import os

        pid = os.getpid()
        if self._local_pid != pid:
            for h in self._handles.values():
                try:
                    h.close()
                except Exception:
                    pass
            self._handles = {}
            self._local_pid = pid

        if shard_idx not in self._handles:
            self._handles[shard_idx] = h5py.File(self.shard_files[shard_idx], "r", libver="latest", swmr=True)
        return self._handles[shard_idx]

    def __len__(self):
        return self.num_samples

    def _shard_and_offset(self, idx: int):
        for i in range(len(self.shard_files)):
            if idx < self.shard_cumsum[i + 1]:
                return i, idx - self.shard_cumsum[i]
        raise IndexError(f"Index {idx} out of range")

    def _load_ecg(self, idx: int) -> torch.Tensor:
        shard_idx, offset = self._shard_and_offset(idx)
        ecg = self._get_handle(shard_idx)[self.ecg_key][offset]
        ecg = torch.from_numpy(np.asarray(ecg)).float()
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
        indices = torch.linspace(0, old_len - 1, target_len).long()
        return x[..., indices]

    def __getitem__(self, idx: int):
        ecg = self._load_ecg(idx)
        if self.transform is not None:
            return self.transform(ecg), self.transform(ecg)
        return ecg, ecg


def create_ecg_shards(src_h5: str, dst_dir: str, shard_size: int = 5000, ecg_key: str = "ecg"):
    """Split a large ECG H5 into smaller shards."""
    os.makedirs(dst_dir, exist_ok=True)
    with h5py.File(src_h5, "r") as f:
        total = f[ecg_key].shape[0]
        num_shards = (total + shard_size - 1) // shard_size
        print(f"Splitting {total} samples into {num_shards} shards of ~{shard_size} each...")

        for i in range(num_shards):
            start = i * shard_size
            end = min((i + 1) * shard_size, total)
            out_path = os.path.join(dst_dir, f"shard_{i:05d}.h5")
            if os.path.exists(out_path):
                print(f"  Shard {i} already exists, skipping.")
                continue
            data = f[ecg_key][start:end]
            with h5py.File(out_path, "w") as out:
                out.create_dataset(ecg_key, data=data, compression=None)
            print(f"  Shard {i}: {start} -> {end} saved to {out_path}")
    print("Done.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="D:/MIMIC/pretrain_ecg_train.h5")
    parser.add_argument("--dst", default="D:/MIMIC/pretrain_ecg_train_shards")
    parser.add_argument("--shard_size", type=int, default=5000)
    parser.add_argument("--ecg_key", default="ecg")
    args = parser.parse_args()

    create_ecg_shards(args.src, args.dst, args.shard_size, args.ecg_key)
