#!/usr/bin/env python3
"""
Standalone evaluation script with optimal per-class thresholds.

Usage:
    python scripts/eval_standalone.py \
        --checkpoint checkpoints/final_ecg_model_contrastive.pt \
        --data_dir /path/to/mimic_data

Requirements (same as the main project):
    - Python 3.10+, PyTorch 2.x, h5py, numpy, scikit-learn
    - Project root must be in PYTHONPATH (or run from project root)
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

# Add project root so data/ and models/ modules are importable
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data import ECGAugmentation, H5PairedDataset
from models import ClassificationHead, ECGEncoder
from utils.common import worker_init_fn


# Optimal thresholds found from Experiment 1 (validation-set search)
OPTIMAL_THRESHOLDS = {
    "Cardiomegaly": 0.15,
    "Effusion": 0.15,
    "Edema": 0.50,
    "Atelectasis": 0.16,
    "Consolidation": 0.07,
}

CLASS_NAMES = ["Cardiomegaly", "Effusion", "Edema", "Atelectasis", "Consolidation"]


def load_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    # ECG encoder — always contrastive strategy for this checkpoint
    encoder = ECGEncoder(**cfg["ecg_encoder"]).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    encoder.eval()

    # Classification head
    classifier = ClassificationHead(**cfg["classifier"]).to(device)
    classifier.load_state_dict(ckpt["classifier"])
    classifier.eval()

    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Encoder: strategy={cfg['ecg_encoder']['strategy']}, "
          f"feature_dim={cfg['ecg_encoder']['feature_dim']}")
    print(f"  Classifier: input_dim={cfg['classifier']['input_dim']}, "
          f"num_classes={cfg['classifier']['num_classes']}")
    return encoder, classifier, cfg


def create_dataloader(cfg: dict, data_dir: str, split: str = "test",
                      batch_size: int = 64, num_workers: int = 2):
    h5_path = cfg.get(f"{split}_matched", "")
    # Allow overriding data_dir
    if data_dir:
        basename = os.path.basename(h5_path)
        h5_path = os.path.join(data_dir, basename)

    if not os.path.exists(h5_path):
        raise FileNotFoundError(
            f"Data file not found: {h5_path}\n"
            f"  Make sure the path is correct. You can override with --data_dir."
        )

    print(f"  Data: {h5_path}")

    ecg_transform = ECGAugmentation(
        fs=cfg["fs"],
        signal_length=cfg["signal_length"],
        mode="weak",  # minimal augmentation for evaluation
    )

    dataset = H5PairedDataset(
        h5_path,
        ecg_key=cfg["ecg_key"],
        cxr_key=cfg["cxr_key"],
        label_key=cfg["label_key"],
        signal_length=cfg["signal_length"],
        n_leads=cfg["ecg_input_channels"],
        ecg_transform=ecg_transform,
        stage="finetune",
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
        worker_init_fn=worker_init_fn,
    )

    print(f"  Samples: {len(dataset)} | Batch size: {batch_size} | Workers: {num_workers}")
    return loader


@torch.no_grad()
def evaluate(encoder, classifier, loader, device):
    """Run inference over the full dataset."""
    all_probs = []
    all_labels = []

    for ecg, labels in loader:
        ecg = ecg.to(device)
        logits = classifier(encoder(ecg))
        probs = torch.sigmoid(logits)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    probs = np.concatenate(all_probs)      # [N, 5]
    labels = np.concatenate(all_labels)    # [N, 5]
    return probs, labels


def compute_metrics(probs, labels, thresholds, class_names):
    """Compute AUROC and F1 at given per-class thresholds."""
    num_classes = len(class_names)
    preds = np.zeros_like(probs)
    for i in range(num_classes):
        preds[:, i] = (probs[:, i] >= thresholds[class_names[i]]).astype(np.float32)

    metrics = {}
    all_f1 = []
    for i, name in enumerate(class_names):
        auroc = roc_auc_score(labels[:, i], probs[:, i])
        f1 = f1_score(labels[:, i], preds[:, i], zero_division=0)
        metrics[name] = {"AUROC": round(auroc, 4), "F1": round(f1, 4)}
        all_f1.append(f1)

    macro_auroc = np.mean([m["AUROC"] for m in metrics.values()])
    macro_f1 = np.mean(all_f1)
    metrics["macro"] = {"AUROC": round(macro_auroc, 4), "F1": round(macro_f1, 4)}
    return metrics


def print_metrics(metrics, label="Results"):
    print(f"\n{'=' * 55}")
    print(f"  {label}")
    print(f"{'=' * 55}")
    for name in CLASS_NAMES:
        m = metrics[name]
        print(f"  {name:15s}  AUROC={m['AUROC']:.4f}  F1={m['F1']:.4f}")
    print(f"  {'─' * 40}")
    m = metrics["macro"]
    print(f"  {'Macro Average':15s}  AUROC={m['AUROC']:.4f}  F1={m['F1']:.4f}")
    print(f"{'=' * 55}")


def main():
    parser = argparse.ArgumentParser(description="Standalone ECG evaluation with optimal thresholds")
    parser.add_argument("--checkpoint", default="checkpoints/final_ecg_model_contrastive.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--data_dir", default="",
                        help="Directory containing test_matched.h5 (overrides path in checkpoint config)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"],
                        help="Which split to evaluate")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="Data loading workers")
    parser.add_argument("--device", default=None,
                        help="Device override (e.g. 'cuda:0' or 'cpu')")
    parser.add_argument("--save_report", action="store_true",
                        help="Save JSON report to outputs_production/")
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
    print(f"  Device: {device}")

    # Load model
    print()
    print("── Model ──")
    encoder, classifier, cfg = load_model(args.checkpoint, device)

    # Load data
    print()
    print("── Data ──")
    loader = create_dataloader(cfg, args.data_dir, args.split,
                               batch_size=args.batch_size,
                               num_workers=args.num_workers)

    # Run inference
    print()
    print("── Running inference ──")
    print("  This may take a few minutes (12712 test samples)...")
    probs, labels = evaluate(encoder, classifier, loader, device)

    # ──────────────────────────────────────────────
    # 1) Default threshold = 0.5 (all classes)
    # ──────────────────────────────────────────────
    default_thresholds = {name: 0.5 for name in CLASS_NAMES}
    metrics_default = compute_metrics(probs, labels, default_thresholds, CLASS_NAMES)
    print_metrics(metrics_default, "With DEFAULT threshold = 0.5")

    # ──────────────────────────────────────────────
    # 2) Optimized thresholds from Experiment 1
    # ──────────────────────────────────────────────
    metrics_optimized = compute_metrics(probs, labels, OPTIMAL_THRESHOLDS, CLASS_NAMES)
    print_metrics(metrics_optimized, "With OPTIMIZED per-class thresholds")

    # ──────────────────────────────────────────────
    # 3) Summary comparison
    # ──────────────────────────────────────────────
    print()
    print("── Threshold Summary ──")
    for name in CLASS_NAMES:
        print(f"  {name:15s}  default=0.50  →  optimal={OPTIMAL_THRESHOLDS[name]:.2f}  "
              f"(F1: {metrics_default[name]['F1']:.4f} → {metrics_optimized[name]['F1']:.4f})")
    print(f"  {'─' * 50}")
    print(f"  {'Macro':15s}  default=0.50  →  optimal=per-class  "
          f"(F1: {metrics_default['macro']['F1']:.4f} → {metrics_optimized['macro']['F1']:.4f})")
    print(f"  {'─' * 50}")
    print(f"  Macro AUROC (threshold independent): {metrics_default['macro']['AUROC']:.4f}")

    # Save report
    if args.save_report:
        report = {
            "checkpoint": os.path.abspath(args.checkpoint),
            "split": args.split,
            "data_path": os.path.abspath(loader.dataset._get_file().filename) if hasattr(loader.dataset, '_get_file') else "unknown",
            "default_threshold_0.5": {
                "per_class_f1": {n: metrics_default[n]["F1"] for n in CLASS_NAMES},
                "macro_f1": metrics_default["macro"]["F1"],
                "per_class_auroc": {n: metrics_default[n]["AUROC"] for n in CLASS_NAMES},
                "macro_auroc": metrics_default["macro"]["AUROC"],
            },
            "optimized_thresholds": {
                "thresholds": OPTIMAL_THRESHOLDS,
                "per_class_f1": {n: metrics_optimized[n]["F1"] for n in CLASS_NAMES},
                "macro_f1": metrics_optimized["macro"]["F1"],
                "per_class_auroc": {n: metrics_optimized[n]["AUROC"] for n in CLASS_NAMES},
                "macro_auroc": metrics_optimized["macro"]["AUROC"],
            },
        }
        os.makedirs("outputs_production", exist_ok=True)
        report_path = "outputs_production/eval_with_optimal_thresholds.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n  Report saved to {report_path}")


if __name__ == "__main__":
    main()
