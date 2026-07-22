"""
Find optimal per-class decision thresholds for the contrastive model.
Searches thresholds 0.05-0.95 on validation set, then evaluates on test set.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, precision_recall_curve, auc

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import H5PairedDataset
from data.transforms import ECGAugmentation
from models import ECGEncoder, ClassificationHead
from utils.config import load_config
from torch.utils.data import DataLoader
from utils.common import worker_init_fn


@torch.no_grad()
def collect_predictions(config, checkpoint_path, split="val"):
    """Run model on a split and return probabilities + labels."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load model
    ckpt = torch.load(checkpoint_path, map_location=device)
    encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
    classifier = ClassificationHead(**config["classifier"]).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    classifier.load_state_dict(ckpt["classifier"])
    encoder.eval()
    classifier.eval()
    print(f"Model loaded from {checkpoint_path}")

    # Load data — use the key pattern from evaluate.py: config["{split}_matched"]
    data_path = config[f"{split}_matched"]
    transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
    dataset = H5PairedDataset(
        data_path,
        ecg_key=config["ecg_key"],
        cxr_key=config["cxr_key"],
        label_key=config["label_key"],
        signal_length=config["signal_length"],
        n_leads=config["ecg_input_channels"],
        ecg_transform=transform,
        stage="finetune",
    )
    loader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=False,
        num_workers=config.get("num_workers", 2),
        worker_init_fn=worker_init_fn,
    )
    print(f"Data loaded: {len(dataset)} samples from {split} split")

    # Collect all predictions
    all_probs = []
    all_labels = []
    for ecg, labels in loader:
        ecg = ecg.to(device)
        feats = encoder(ecg)
        logits = classifier(feats)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    print(f"Collected {len(all_probs)} predictions, {all_probs.shape[1]} classes")
    return all_probs, all_labels


def search_thresholds(probs, labels, class_names, step=0.01):
    """For each class, find threshold that maximizes F1."""
    print(f"\n=== Threshold Search ({class_names}) ===")
    thresholds = np.arange(0.05, 0.95 + step, step)
    results = {}

    for i, name in enumerate(class_names):
        y_true = labels[:, i]
        y_score = probs[:, i]

        best_f1 = 0.0
        best_th = 0.5
        for th in thresholds:
            y_pred = (y_score >= th).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = th

        results[name] = {"best_threshold": float(best_th), "best_f1": float(best_f1)}
        print(f"  {name:15s}: best_th={best_th:.2f}, F1={best_f1:.4f}")

    return results


def evaluate_with_thresholds(probs, labels, thresholds_dict, class_names):
    """Apply per-class thresholds and compute macro metrics."""
    y_pred = np.zeros_like(probs)
    for i, name in enumerate(class_names):
        th = thresholds_dict[name]
        y_pred[:, i] = (probs[:, i] >= th).astype(int)

    macro_f1 = f1_score(labels, y_pred, average="macro", zero_division=0)
    per_class_f1 = [
        f1_score(labels[:, i], y_pred[:, i], zero_division=0) for i in range(len(class_names))
    ]

    # Also compute AUROC/AUPRC (same regardless of threshold)
    auroc_list = []
    auprc_list = []
    for i in range(len(class_names)):
        y_true = labels[:, i]
        y_score = probs[:, i]
        try:
            auroc_list.append(roc_auc_score(y_true, y_score))
        except ValueError:
            auroc_list.append(float("nan"))
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_score)
            auprc_list.append(auc(recall, precision))
        except ValueError:
            auprc_list.append(float("nan"))

    result = {
        "per_class_f1": {name: float(per_class_f1[i]) for i, name in enumerate(class_names)},
        "macro_f1": float(macro_f1),
        "per_class_auroc": {name: float(auroc_list[i]) for i, name in enumerate(class_names)},
        "macro_auroc": float(np.nanmean(auroc_list)),
        "per_class_auprc": {name: float(auprc_list[i]) for i, name in enumerate(class_names)},
        "macro_auprc": float(np.nanmean(auprc_list)),
    }
    return result


def print_comparison(baseline, optimized, class_names, thresholds_dict, baseline_macro, optimized_macro):
    """Print before/after comparison."""
    print("\n" + "=" * 70)
    print("F1 Comparison: Default (0.5) vs Optimized Thresholds")
    print("=" * 70)
    print(f"{'Class':15s} {'Default F1':>10s} {'Opt F1':>8s} {'Gain':>8s} {'Threshold':>10s}")
    print("-" * 70)
    for name in class_names:
        d = baseline.get(name, 0)
        o = optimized.get(name, 0)
        gain = o - d
        th = thresholds_dict[name]
        print(f"{name:15s} {d:10.4f} {o:8.4f} {gain:>+8.4f} {th:>8.2f}")
    print("-" * 70)
    print(f"{'MACRO':15s} {baseline_macro:10.4f} {optimized_macro:8.4f} {optimized_macro - baseline_macro:>+8.4f}")
    print("=" * 70)


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml"
    checkpoint_path = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/final_ecg_model_contrastive.pt"

    config = load_config(config_path)
    class_names = config["class_names"]
    output_dir = Path(config.get("output_dir", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Get predictions on validation set
    print("=" * 60)
    print("Experiment 1: Threshold Optimization")
    print("=" * 60)
    val_probs, val_labels = collect_predictions(config, checkpoint_path, split="val")

    # Step 2: Search best thresholds on val
    print("\n--- Searching thresholds on VALIDATION set ---")
    thresholds_result = search_thresholds(val_probs, val_labels, class_names)
    best_thresholds = {name: v["best_threshold"] for name, v in thresholds_result.items()}

    # Step 3: Get predictions on test set
    print("\n--- Evaluating on TEST set ---")
    test_probs, test_labels = collect_predictions(config, checkpoint_path, split="test")

    # Step 4: Evaluate with default (0.5) threshold
    default_preds = (test_probs >= 0.5).astype(int)
    baseline_f1_per_class = {
        name: float(f1_score(test_labels[:, i], default_preds[:, i], zero_division=0))
        for i, name in enumerate(class_names)
    }
    baseline_macro_f1 = f1_score(test_labels, default_preds, average="macro", zero_division=0)

    # Step 5: Evaluate with optimized thresholds
    optimized = evaluate_with_thresholds(test_probs, test_labels, best_thresholds, class_names)

    # Print comparison
    print_comparison(
        baseline_f1_per_class, optimized["per_class_f1"],
        class_names, best_thresholds, baseline_macro_f1, optimized["macro_f1"]
    )

    # Step 6: Full results with AUROC/AUPRC
    print("\n\n=== Full Optimized Test Metrics ===")
    print(f"{'Class':15s} {'AUROC':>7s} {'AUPRC':>7s} {'F1(opt)':>8s} {'Threshold':>9s}")
    print("-" * 55)
    for name in class_names:
        print(f"{name:15s} {optimized['per_class_auroc'][name]:>7.4f} "
              f"{optimized['per_class_auprc'][name]:>7.4f} "
              f"{optimized['per_class_f1'][name]:>8.4f} "
              f"{best_thresholds[name]:>8.2f}")
    print("-" * 55)
    print(f"{'MACRO':15s} {optimized['macro_auroc']:>7.4f} {optimized['macro_auprc']:>7.4f} {optimized['macro_f1']:>8.4f}")

    # Save results
    report = {
        "experiment": "threshold_optimization",
        "checkpoint": checkpoint_path,
        "val_search_summary": thresholds_result,
        "test_optimized": optimized,
        "test_baseline_f1_per_class": baseline_f1_per_class,
        "test_baseline_macro_f1": baseline_macro_f1,
    }
    report_path = output_dir / "threshold_optimization_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to {report_path}")
