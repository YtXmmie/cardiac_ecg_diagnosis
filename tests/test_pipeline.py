"""End-to-end pipeline sanity check with tiny synthetic data and small models."""

import sys
sys.path.insert(0, r'D:\project\cardiac_ecg_diagnosis')

import os
import tempfile

import h5py
import numpy as np
import torch

from trainers import train_alignment, train_cxr_teacher, train_ecg_contrastive, train_ecg_mae, train_finetune


def make_tiny_h5(path, n, mode='paired'):
    with h5py.File(path, 'w') as f:
        f.create_dataset('ecg', data=np.random.randn(n, 12, 1000).astype(np.float32))
        if mode == 'paired':
            f.create_dataset('images', data=np.random.rand(n, 3, 224, 224).astype(np.float32))
            labels = np.zeros((n, 5), dtype=np.float32)
            labels[np.arange(n), np.random.randint(0, 5, n)] = 1
            f.create_dataset('labels', data=labels)


def main():
    tmpdir = tempfile.mkdtemp()
    config = {
        'data_dir': tmpdir,
        'pretrain_ecg_train': os.path.join(tmpdir, 'pretrain.h5'),
        'pretrain_ecg_val': os.path.join(tmpdir, 'pretrain.h5'),
        'train_matched': os.path.join(tmpdir, 'train.h5'),
        'val_matched': os.path.join(tmpdir, 'val.h5'),
        'test_matched': os.path.join(tmpdir, 'test.h5'),
        'ecg_key': 'ecg',
        'cxr_key': 'images',
        'label_key': 'labels',
        'fs': 500,
        'signal_length': 1000,
        'ecg_input_channels': 12,
        'cxr_input_size': 224,
        'num_classes': 5,
        'ecg_encoder': {
            'strategy': 'contrastive',
            'input_channels': 12,
            'signal_length': 1000,
            'patch_size': 20,
            'embed_dim': 64,
            'depth': 2,
            'num_heads': 4,
            'feature_dim': 64,
        },
        'ecg_encoder_mae': {
            'strategy': 'mae',
            'input_channels': 12,
            'signal_length': 1000,
            'patch_size': 20,
            'embed_dim': 64,
            'depth': 2,
            'num_heads': 4,
            'feature_dim': 64,
        },
        'cxr_encoder': {'backbone': 'resnet50', 'pretrained': False, 'feature_dim': 64},
        'ecg_proj': {'input_dim': 64, 'hidden_dim': 32, 'output_dim': 16},
        'cxr_proj': {'input_dim': 64, 'hidden_dim': 32, 'output_dim': 16},
        'classifier': {'input_dim': 64, 'num_classes': 5, 'dropout': 0.3},
        'mae': {
            'img_size': [12, 1000],
            'patch_size': [1, 20],
            'embed_dim': 64,
            'encoder_depth': 2,
            'encoder_num_heads': 4,
            'decoder_embed_dim': 32,
            'decoder_depth': 2,
            'decoder_num_heads': 4,
            'mask_ratio': 0.75,
        },
        'prototype_loss': {'num_classes': 5, 'feature_dim': 16, 'temperature': 0.07},
        'temperature': 0.07,
        'ahnp_beta': 1.0,
        'ecg_contrastive_epochs': 1,
        'mae_epochs': 1,
        'cxr_pretrain_epochs': 1,
        'alignment_epochs': 1,
        'finetune_epochs': 1,
        'ecg_pretrain_lr': 1e-3,
        'mae_lr': 1e-4,
        'cxr_pretrain_lr': 1e-4,
        'alignment_lr': 1e-4,
        'finetune_lr': 1e-4,
        'batch_size': 4,
        'num_workers': 0,
        'num_samples': 16,
        'seed': 42,
        'checkpoint_dir': os.path.join(tmpdir, 'ckpt'),
        'output_dir': os.path.join(tmpdir, 'out'),
    }
    os.makedirs(config['checkpoint_dir'], exist_ok=True)

    make_tiny_h5(config['pretrain_ecg_train'], 32, 'ecg')
    make_tiny_h5(config['train_matched'], 32, 'paired')
    make_tiny_h5(config['val_matched'], 16, 'paired')
    make_tiny_h5(config['test_matched'], 16, 'paired')

    device = 'cpu'

    print('=== Strategy 1 pipeline ===')
    train_ecg_contrastive(config, device)
    train_cxr_teacher(config, device)
    train_alignment(config, 'contrastive', device)
    train_finetune(config, 'contrastive', device)

    print('=== Strategy 2 pipeline ===')
    train_ecg_mae(config, device)
    train_alignment(config, 'mae', device)
    train_finetune(config, 'mae', device)

    print('Pipeline sanity check passed!')


if __name__ == '__main__':
    main()
