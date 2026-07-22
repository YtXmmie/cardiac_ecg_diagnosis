"""Save per-sample predictions on the test set for error analysis.

Loads a 3-class ECG checkpoint, runs inference on `test_matched` (which currently
points to `val_matched.h5`), and writes a CSV with one row per sample:
  - sample_idx
  - true label for each class
  - predicted probability for each class
  - predicted binary label for each class using provided thresholds
  - any additional H5 metadata keys available in the file (e.g. age, sex, subject_id)
"""

import argparse
import os

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import InMemoryECGDataset
from models import ClassificationHead, DeeperClassificationHead, ECGEncoder
from utils.config import load_config


def infer_and_save(
    config_path: str,
    checkpoint_path: str,
    output_csv: str,
    thresholds: list,
    class_names: list,
    split: str = "test",
    device: str = "cuda",
):
    config = load_config(config_path)
    device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

    class_indices = config.get("class_indices", [0, 1, 3])

    dataset = InMemoryECGDataset(
        h5_path=config[f"{split}_matched"],
        ecg_key=config["ecg_key"],
        label_key=config["label_key"],
        signal_length=config["signal_length"],
        n_leads=config["ecg_input_channels"],
        transform=None,
        class_indices=class_indices,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 512),
        shuffle=False,
        num_workers=0,
        pin_memory=config.get("pin_memory", True),
    )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config", config)

    strategy = saved_config.get("ecg_encoder", {}).get("strategy", "contrastive")
    if strategy == "contrastive":
        encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
    elif strategy == "diffusion":
        encoder = ECGEncoder(**config["ecg_encoder_diffusion"]).to(device)
    else:
        encoder = ECGEncoder(**config["ecg_encoder_mae"]).to(device)

    classifier_cfg = saved_config.get("classifier", config["classifier"]).copy()
    classifier_cls_name = classifier_cfg.pop("class", "ClassificationHead")
    classifier_cls = {
        "ClassificationHead": ClassificationHead,
        "DeeperClassificationHead": DeeperClassificationHead,
    }.get(classifier_cls_name, ClassificationHead)
    classifier_cfg["num_classes"] = len(class_names)
    classifier = classifier_cls(**classifier_cfg).to(device)

    encoder.load_state_dict(checkpoint["encoder"])
    classifier.load_state_dict(checkpoint["classifier"])
    encoder.eval()
    classifier.eval()

    all_probs = []
    all_labels = []
    with torch.no_grad():
        for ecg, labels in loader:
            ecg = ecg.to(device, non_blocking=True)
            logits = classifier(encoder(ecg))
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= np.array(thresholds)).astype(int)

    rows = []
    for i in range(len(probs)):
        row = {"sample_idx": i}
        for j, name in enumerate(class_names):
            row[f"true_{name}"] = int(labels[i, j])
            row[f"prob_{name}"] = float(probs[i, j])
            row[f"pred_{name}"] = int(preds[i, j])
        rows.append(row)

    df = pd.DataFrame(rows)

    # Attempt to attach any scalar/sample-level metadata keys from the H5 file.
    h5_path = config[f"{split}_matched"]
    extra_keys = []
    try:
        with h5py.File(h5_path, "r") as f:
            for key in f.keys():
                if key in (config["ecg_key"], config["cxr_key"], config["label_key"]):
                    continue
                d = f[key]
                if hasattr(d, "shape") and len(d.shape) == 1 and d.shape[0] == len(probs):
                    df[key] = np.asarray(d[:])
                    extra_keys.append(key)
                elif hasattr(d, "shape") and len(d.shape) == 2 and d.shape[0] == len(probs):
                    # Multi-column metadata (unlikely); skip for now.
                    pass
    except Exception as e:
        print(f"Could not read extra H5 metadata: {e}")

    os.makedirs(os.path.dirname(os.path.abspath(output_csv)) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved predictions for {len(df)} samples to {output_csv}")
    if extra_keys:
        print(f"Attached metadata columns: {extra_keys}")
    else:
        print("No scalar sample-level metadata keys found in H5 file.")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML")
    parser.add_argument("--checkpoint", default="checkpoints/3class_best_auroc.pt", help="Checkpoint path")
    parser.add_argument("--output", default="outputs/error_analysis/test_predictions_3class.csv", help="Output CSV path")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default=None, help="Override device")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.64, 0.65, 0.62],
        help="Per-class thresholds (Cardiomegaly, Effusion, Atelectasis)",
    )
    parser.add_argument(
        "--class_names",
        type=str,
        nargs="+",
        default=["Cardiomegaly", "Effusion", "Atelectasis"],
    )
    args = parser.parse_args()

    infer_and_save(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_csv=args.output,
        thresholds=args.thresholds,
        class_names=args.class_names,
        split=args.split,
        device=args.device,
    )


if __name__ == "__main__":
    main()
