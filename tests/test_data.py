"""Quick test of H5 data loading."""

import sys
sys.path.insert(0, r'D:\project\cardiac_ecg_diagnosis')

import torch
from torch.utils.data import DataLoader
from data import ECGAugmentation, CXRTransform, H5ECGDataset, H5PairedDataset


def main():
    ecg_aug = ECGAugmentation(fs=500, signal_length=1000, mode='weak')
    cxr_transform = CXRTransform(img_size=224, mode='train')

    # Test unpaired ECG dataset
    ds_ecg = H5ECGDataset(
        'D:/MIMIC/pretrain_ecg_train.h5',
        signal_length=1000,
        n_leads=12,
        transform=ecg_aug,
        num_samples=10,
    )
    v1, v2 = ds_ecg[0]
    print('ECG pretrain sample:', v1.shape, v2.shape)

    # Test paired dataset
    ds_pair = H5PairedDataset(
        'D:/MIMIC/train_matched.h5',
        cxr_key='images',
        signal_length=1000,
        n_leads=12,
        img_size=(224, 224),
        ecg_transform=ecg_aug,
        cxr_transform=cxr_transform,
        stage='alignment',
        num_samples=10,
    )
    ecg, cxr, labels = ds_pair[0]
    print('Paired sample:', ecg.shape, cxr.shape, labels.shape, labels)

    loader = DataLoader(ds_pair, batch_size=4, shuffle=False, num_workers=0)
    for batch in loader:
        ecg, cxr, labels = batch
        print('Batch:', ecg.shape, cxr.shape, labels.shape)
        break

    print('Data loading tests passed!')


if __name__ == '__main__':
    main()
