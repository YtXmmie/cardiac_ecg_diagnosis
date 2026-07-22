"""Test CXR-only dataset."""

import sys
sys.path.insert(0, r'D:\project\cardiac_ecg_diagnosis')

import torch
from torch.utils.data import DataLoader
from data import CXROnlyDataset, CXRTransform


def main():
    transform = CXRTransform(img_size=224, mode='train')
    ds = CXROnlyDataset(
        'D:/MIMIC/train_matched.h5',
        cxr_key='images',
        label_key='labels',
        cxr_transform=transform,
        num_samples=16,
    )
    print('Dataset length:', len(ds))
    cxr, labels = ds[0]
    print('Sample:', cxr.shape, labels.shape, labels)

    loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, persistent_workers=True)
    for cxr, labels in loader:
        print('Batch:', cxr.shape, labels.shape)
        break

    print('CXR-only dataset test passed!')


if __name__ == '__main__':
    main()
