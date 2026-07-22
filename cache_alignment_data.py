"""Pre-cache ECG, CXR features and labels for fast alignment training.

Reads H5 files in large contiguous slices to avoid slow per-index access caused
by large chunk shapes in the stored images dataset.
"""

import argparse
import os

import h5py
import torch
import torch.nn.functional as F
from tqdm import tqdm

from data import CXRTransform
from models import CXREncoder
from utils.config import load_config


@torch.no_grad()
def cache_alignment_data(config: dict, split: str, device: str = "cuda"):
    h5_path = config[f"{split}_matched"]
    num_samples = config.get("num_samples") if split == "train" else config.get("num_samples_val")

    cxr_transform = CXRTransform(img_size=config["cxr_input_size"], mode="val")
    cxr_encoder = CXREncoder(**config["cxr_encoder"]).to(device)
    cxr_ckpt = os.path.join(config["checkpoint_dir"], "cxr_teacher_pretrained.pt")
    cxr_encoder.load_state_dict(torch.load(cxr_ckpt, map_location=device)["encoder"])
    cxr_encoder.eval()

    with h5py.File(h5_path, "r") as f:
        total = f[config["ecg_key"]].shape[0]
        n = min(num_samples, total) if num_samples else total
        ecg_dset = f[config["ecg_key"]]
        cxr_dset = f[config["cxr_key"]]
        label_dset = f[config["label_key"]]

        all_ecg = []
        all_cxr_feat = []
        all_labels = []

        batch_size = 512
        for start in tqdm(range(0, n, batch_size), desc=f"Caching {split}"):
            end = min(start + batch_size, n)
            ecg = torch.from_numpy(ecg_dset[start:end]).float()
            labels = torch.from_numpy(label_dset[start:end]).float()

            # Ensure ECG shape [B, C, T]
            if ecg.dim() == 2:
                ecg = ecg.unsqueeze(0)
            if ecg.shape[1] != config["ecg_input_channels"] and ecg.shape[-1] == config["ecg_input_channels"]:
                ecg = ecg.transpose(1, 2)
            if ecg.shape[-1] != config["signal_length"]:
                indices = torch.linspace(0, ecg.shape[-1] - 1, config["signal_length"]).long()
                ecg = ecg[..., indices]

            # CXR images: read contiguous slice, normalize, encode
            cxr = torch.from_numpy(cxr_dset[start:end]).float()
            if cxr.dim() == 4 and cxr.shape[-1] == 3:
                cxr = cxr.permute(0, 3, 1, 2)
            # If already target size, skip interpolation.
            if cxr.shape[-2:] != (config["cxr_input_size"], config["cxr_input_size"]):
                cxr = F.interpolate(
                    cxr,
                    size=(config["cxr_input_size"], config["cxr_input_size"]),
                    mode="bilinear",
                    align_corners=False,
                )
            # Normalize (ImageNet stats)
            mean = torch.tensor([0.485, 0.456, 0.406], device=cxr.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=cxr.device).view(1, 3, 1, 1)
            cxr = (cxr - mean) / std
            cxr = cxr.to(device)
            cxr_feat = cxr_encoder(cxr)

            all_ecg.append(ecg.cpu())
            all_cxr_feat.append(cxr_feat.cpu())
            all_labels.append(labels)

    ecg_tensor = torch.cat(all_ecg, dim=0)
    cxr_feat_tensor = torch.cat(all_cxr_feat, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)

    cache_path = os.path.join(config["checkpoint_dir"], f"alignment_cache_{split}.pt")
    torch.save(
        {"ecg": ecg_tensor, "cxr_feat": cxr_feat_tensor, "labels": labels_tensor},
        cache_path,
    )
    print(f"Saved {split} cache to {cache_path} ({len(ecg_tensor)} samples)")
    return cache_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/diffusion_run.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(args.config)
    os.makedirs(config["checkpoint_dir"], exist_ok=True)

    cache_train = os.path.join(config["checkpoint_dir"], "alignment_cache_train.pt")
    cache_val = os.path.join(config["checkpoint_dir"], "alignment_cache_val.pt")

    if not os.path.exists(cache_train):
        cache_alignment_data(config, "train", args.device)
    else:
        print(f"Train cache already exists: {cache_train}")

    if not os.path.exists(cache_val):
        cache_alignment_data(config, "val", args.device)
    else:
        print(f"Val cache already exists: {cache_val}")


if __name__ == "__main__":
    main()
