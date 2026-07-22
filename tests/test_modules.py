"""Quick functional test of core modules."""

import sys
sys.path.insert(0, r'D:\project\cardiac_ecg_diagnosis')

import torch
from models import ECGEncoder, CXREncoder, ProjectionHead, ClassificationHead, ECGMAE
from losses import InfoNCELoss, AHNPSupervisedCMA, MAEReconstructionLoss, PrototypeContrastiveLoss


def main():
    device = 'cpu'

    # Test ECG contrastive encoder
    ecg = torch.randn(2, 12, 1000)
    enc_c = ECGEncoder(strategy='contrastive', input_channels=12, signal_length=1000, feature_dim=512)
    proj = ProjectionHead(512, 256, 128)
    f = proj(enc_c(ecg))
    print('ECG contrastive features:', f.shape)

    # Test ECG MAE encoder
    enc_m = ECGEncoder(strategy='mae', input_channels=12, signal_length=1000, patch_size=20,
                       embed_dim=128, depth=2, num_heads=4, feature_dim=512)
    print('ECG MAE features:', enc_m(ecg).shape)

    # Test ECGMAE
    mae = ECGMAE(img_size=(12, 1000), patch_size=(1, 20), embed_dim=128, encoder_depth=2,
                 encoder_num_heads=4, decoder_embed_dim=64, decoder_depth=2,
                 decoder_num_heads=4, mask_ratio=0.75)
    pred, mask, latent = mae(ecg)
    print('MAE pred/mask:', pred.shape, mask.shape)
    loss = MAEReconstructionLoss()(pred, ecg, mask, (1, 20))
    print('MAE loss:', loss.item())

    # Test CXR encoder
    cxr = torch.randn(2, 3, 224, 224)
    cxr_enc = CXREncoder(backbone='resnet50', pretrained=False, feature_dim=512)
    print('CXR features:', cxr_enc(cxr).shape)

    # Test losses (use normalized features)
    z1 = torch.randn(4, 128)
    z2 = torch.randn(4, 128)
    z1 = torch.nn.functional.normalize(z1, dim=1)
    z2 = torch.nn.functional.normalize(z2, dim=1)
    labels = torch.tensor([0, 1, 0, 1])
    print('InfoNCE:', InfoNCELoss()(z1, z2).item())
    print('AHNP:', AHNPSupervisedCMA()(z1, z2, labels).item())
    print('Proto:', PrototypeContrastiveLoss(2, 128)(z1, labels).item())

    # Test classifier
    cls = ClassificationHead(512, 5)
    print('Classifier output:', cls(enc_c(ecg)).shape)

    print('All module tests passed!')


if __name__ == '__main__':
    main()
