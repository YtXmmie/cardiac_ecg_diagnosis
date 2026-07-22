"""Test sharded dataset functionality."""

import sys
sys.path.insert(0, r'D:\project\cardiac_ecg_diagnosis')

import os
import tempfile

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import ECGAugmentation
from data.sharded_dataset import ShardedECGDataset, create_ecg_shards


def main():
    tmpdir = tempfile.mkdtemp()
    src = os.path.join(tmpdir, 'test.h5')
    dst = os.path.join(tmpdir, 'shards')

    # Create small H5
    data = np.random.randn(100, 12, 1000).astype(np.float32)
    with h5py.File(src, 'w') as f:
        f.create_dataset('ecg', data=data)

    # Shard
    create_ecg_shards(src, dst, shard_size=20, ecg_key='ecg')

    # Load
    transform = ECGAugmentation(fs=500, signal_length=1000, mode='weak')
    ds = ShardedECGDataset(dst, signal_length=1000, n_leads=12, transform=transform)
    print('Dataset length:', len(ds))
    print('Shards:', len(ds.shard_files))

    loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=2, persistent_workers=True, prefetch_factor=2)
    for i, (v1, v2) in enumerate(loader):
        print('Batch', i, v1.shape, v2.shape)
        if i >= 2:
            break

    print('Sharded dataset test passed!')


if __name__ == '__main__':
    main()
