"""Evaluation script for the final ECG-only diagnosis model."""

import argparse
import datetime
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, auc, f1_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

from data import ECGAugmentation, ECGAugmentationGPU, H5PairedDataset, InMemoryECGDataset
from explainability.analyzer import compute_class_separation_metrics, extract_features, plot_tsne_comparison
from models import ClassificationHead, DeeperClassificationHead, ECGEncoder
from utils.config import load_config


def evaluate_model(encoder, classifier, dataloader, device, class_names=None, gpu_aug=None):
    encoder.eval()
    classifier.eval()
    if gpu_aug is not None:
        gpu_aug.eval()

    all_probs = []
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for ecg, labels in dataloader:
            ecg = ecg.to(device, non_blocking=True)
            if gpu_aug is not None:
                ecg = gpu_aug(ecg)
            logits = classifier(encoder(ecg))
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())
            all_preds.append(preds.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = np.concatenate(all_preds)

    num_classes = labels.shape[1]
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    metrics = {}
    for i in range(num_classes):
        y_true = labels[:, i]
        y_prob = probs[:, i]
        y_pred = preds[:, i]
        try:
            auroc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auroc = float("nan")
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            auprc = auc(recall, precision)
        except ValueError:
            auprc = float("nan")
        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        metrics[class_names[i]] = {"AUROC": auroc, "AUPRC": auprc, "F1": f1, "Accuracy": acc}

    # Macro averages
    metrics["macro"] = {
        "AUROC": float(np.nanmean([metrics[c]["AUROC"] for c in class_names])),
        "AUPRC": float(np.nanmean([metrics[c]["AUPRC"] for c in class_names])),
        "F1": float(np.nanmean([metrics[c]["F1"] for c in class_names])),
        "Accuracy": float(np.nanmean([metrics[c]["Accuracy"] for c in class_names])),
    }

    return metrics, probs, labels, preds


def print_metrics(metrics):
    print("\n" + "=" * 60)
    print("Evaluation Metrics")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"{k:15s}: AUROC={v['AUROC']:.4f}  AUPRC={v['AUPRC']:.4f}  F1={v['F1']:.4f}  Acc={v['Accuracy']:.4f}")


def _check_pass(metrics: dict, criteria: dict) -> dict:
    """Compare macro metrics against pass criteria."""
    result = {}
    macro = metrics.get("macro", {})
    for key, threshold in criteria.items():
        metric_name = key.replace("min_macro_", "").upper()
        value = macro.get(metric_name, float("nan"))
        result[key] = {
            "value": float(value),
            "threshold": float(threshold),
            "passed": bool(value >= threshold) if not np.isnan(value) else False,
        }
    result["overall_pass"] = all(r["passed"] for r in result.values())
    return result


def save_report(
    output_dir: str,
    metrics: dict,
    separation: dict,
    pass_result: dict,
    config: dict,
    checkpoint_path: str,
    strategy: str,
    split: str,
):
    """Save a structured JSON evaluation report."""
    os.makedirs(output_dir, exist_ok=True)
    report = {
        "generated_at": datetime.datetime.now().isoformat(),
        "checkpoint": os.path.abspath(checkpoint_path),
        "strategy": strategy,
        "split": split,
        "metrics": metrics,
        "class_separation": separation,
        "pass_result": pass_result,
        "config_snapshot": {
            "seed": config.get("seed"),
            "batch_size": config.get("batch_size"),
            "signal_length": config.get("signal_length"),
            "num_classes": config.get("num_classes"),
            "class_names": config.get("class_names"),
            "pass_criteria": config.get("pass_criteria"),
        },
    }
    path = os.path.join(output_dir, f"eval_report_{split}_{strategy}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved evaluation report to {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml", help="Path to config")
    parser.add_argument("--checkpoint", required=True, help="Path to final ECG model checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default=None, help="Override device")
    parser.add_argument("--class_names", default=None, nargs="+", help="Names of disease classes")
    parser.add_argument("--tsne", action="store_true", help="Generate t-SNE plot")
    parser.add_argument(
        "--report", action="store_true", help="Save structured JSON evaluation report"
    )
    parser.add_argument("--ecg_strategy", default=None, choices=["contrastive", "mae", "diffusion"],
                        help="ECG encoder strategy. Inferred from checkpoint filename if omitted.")
    args = parser.parse_args()

    config = load_config(args.config)

    device = args.device if args.device else (config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    h5_path = config[f"{args.split}_matched"]
    class_indices = config.get("class_indices")
    use_gpu_aug = config.get("use_gpu_augmentation", False)
    if use_gpu_aug:
        # In-memory dataset for fast evaluation; no augmentation at eval time.
        dataset = InMemoryECGDataset(
            h5_path,
            ecg_key=config["ecg_key"],
            label_key=config["label_key"],
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            transform=None,
            num_samples=config.get("num_samples"),
            class_indices=class_indices,
        )
        gpu_aug = None
    else:
        ecg_transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
        dataset = H5PairedDataset(
            h5_path,
            ecg_key=config["ecg_key"],
            cxr_key=config["cxr_key"],
            label_key=config["label_key"],
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            ecg_transform=ecg_transform,
            stage="finetune",
            num_samples=config.get("num_samples"),
        )
        gpu_aug = None
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=config.get("pin_memory", True),
    )

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config", config)

    # Resolve strategy: explicit arg -> filename heuristic -> config fallback
    strategy = args.ecg_strategy
    if strategy is None:
        ckpt_name = os.path.basename(args.checkpoint).lower()
        if "_diffusion" in ckpt_name or "ecg_encoder_diffusion" in ckpt_name:
            strategy = "diffusion"
        elif "_mae" in ckpt_name:
            strategy = "mae"
        else:
            strategy = saved_config.get("ecg_encoder", {}).get("strategy", "contrastive")

    if strategy == "contrastive":
        encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
    elif strategy == "diffusion":
        encoder = ECGEncoder(**config["ecg_encoder_diffusion"]).to(device)
    else:
        encoder = ECGEncoder(**config["ecg_encoder_mae"]).to(device)

    # Use the checkpoint's saved classifier config when available so that
    # old checkpoints (ClassificationHead) and new ones (DeeperClassificationHead)
    # can both be loaded transparently.
    classifier_cfg = saved_config.get("classifier", config["classifier"]).copy()
    classifier_cls_name = classifier_cfg.pop("class", "ClassificationHead")
    classifier_cls = {"ClassificationHead": ClassificationHead, "DeeperClassificationHead": DeeperClassificationHead}.get(
        classifier_cls_name, ClassificationHead
    )
    classifier_cfg["num_classes"] = config["num_classes"]
    classifier = classifier_cls(**classifier_cfg).to(device)

    encoder.load_state_dict(checkpoint["encoder"])
    classifier.load_state_dict(checkpoint["classifier"])

    class_names = args.class_names or config.get("class_names") or [f"Class {i}" for i in range(config["num_classes"])]
    if class_indices is not None:
        # Some configs list class_indices to drop a class (e.g. Edema), meaning
        # class_names already contains only the kept classes. Guard against OOB.
        if len(class_names) == config["num_classes"] and max(class_indices) < len(class_names):
            class_names = [class_names[i] for i in class_indices]
        # else: leave class_names as-is, it already matches the selected columns
    metrics, probs, labels, preds = evaluate_model(encoder, classifier, loader, device, class_names, gpu_aug=gpu_aug)
    print_metrics(metrics)

    # Class separation metrics on features
    feats_dict = extract_features(encoder, classifier, loader, device, max_batches=None)
    sep = compute_class_separation_metrics(feats_dict["features"], feats_dict["labels"])
    print("\nClass Separation Metrics:")
    for k, v in sep.items():
        print(f"  {k}: {v:.4f}")

    pass_result = _check_pass(metrics, config.get("pass_criteria", {}))
    print("\nPass/Fail Check:")
    for key, res in pass_result.items():
        if key == "overall_pass":
            continue
        metric_name = key.replace("min_macro_", "").upper()
        status = "PASS" if res["passed"] else "FAIL"
        print(f"  {metric_name}: {res['value']:.4f} >= {res['threshold']:.4f}  -> {status}")
    print(f"  Overall: {'PASS' if pass_result['overall_pass'] else 'FAIL'}")

    if args.report:
        save_report(
            config.get("output_dir", "./outputs"),
            metrics,
            sep,
            pass_result,
            config,
            args.checkpoint,
            strategy,
            args.split,
        )

    if args.tsne:
        os.makedirs(config.get("output_dir", "./outputs"), exist_ok=True)
        # Random baseline features for "before transfer" comparison
        baseline_encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
        baseline_feats = extract_features(baseline_encoder, classifier, loader, device, max_batches=None)
        plot_tsne_comparison(
            baseline_feats["features"],
            feats_dict["features"],
            feats_dict["labels"],
            class_names=class_names,
            save_path=os.path.join(config.get("output_dir", "./outputs"), f"tsne_{args.split}_{strategy}.png"),
        )


if __name__ == "__main__":
    main()
