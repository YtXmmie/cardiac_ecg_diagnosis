"""Stage 3: ECG-only fine-tuning (student network), optimized for speed.

This version uses an in-memory dataset + GPU augmentations to eliminate the
CPU data-loading bottleneck that limited GPU utilization on RTX-class hardware.
"""

import h5py
import json
import os
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from data import ECGAugmentationGPU, InMemoryECGDataset
from losses import CombinedLoss
from models import ClassificationHead, DeeperClassificationHead, ECGEncoder
from utils.common import get_linear_warmup_cosine_scheduler


def _evaluate(model, classifier, loader, device, find_thresholds=False, loss_fn=None, gpu_aug=None):
    """Return loss, macro AUROC, macro F1, per-class metrics."""
    model.eval()
    classifier.eval()
    if gpu_aug is not None:
        gpu_aug.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for ecg, labels in loader:
            ecg, labels = ecg.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            if gpu_aug is not None:
                ecg = gpu_aug(ecg)
            logits = classifier(model(ecg))
            probs = torch.sigmoid(logits)
            if loss_fn is not None:
                loss = loss_fn(logits, labels)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, labels)
            total_loss += loss.item()
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    num_classes = labels.shape[1]

    # Per-class AUROC
    per_class_auroc = []
    for i in range(num_classes):
        try:
            auroc = roc_auc_score(labels[:, i], probs[:, i])
        except ValueError:
            auroc = 0.0
        per_class_auroc.append(auroc)
    macro_auroc = float(np.nanmean(per_class_auroc))

    # Threshold search and F1
    thresholds = np.ones(num_classes) * 0.5
    per_class_f1 = []
    if find_thresholds:
        for i in range(num_classes):
            best_f1 = 0
            best_th = 0.5
            for th in np.arange(0.01, 0.99, 0.01):
                preds = (probs[:, i] >= th).astype(int)
                f1 = f1_score(labels[:, i], preds, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_th = th
            thresholds[i] = best_th
            per_class_f1.append(best_f1)
    else:
        for i in range(num_classes):
            preds = (probs[:, i] >= thresholds[i]).astype(int)
            f1 = f1_score(labels[:, i], preds, zero_division=0)
            per_class_f1.append(f1)

    macro_f1 = float(np.mean(per_class_f1))

    return total_loss / len(loader), macro_auroc, macro_f1, per_class_auroc, per_class_f1, thresholds, probs, labels


def _build_loss_fn(config: Dict, pos_weight, device):
    """Build the Stage 3 loss function from config."""
    loss_cfg = config.get("finetune_loss", {"type": "combined"})
    loss_type = loss_cfg.get("type", "combined")

    kwargs = {
        "pos_weight": pos_weight,
        "focal_gamma": loss_cfg.get("focal_gamma", 2.0),
        "focal_alpha": loss_cfg.get("focal_alpha", 0.5),
        "asl_gamma_neg": loss_cfg.get("asl_gamma_neg", 3),
        "asl_gamma_pos": loss_cfg.get("asl_gamma_pos", 1),
        "asl_clip": loss_cfg.get("asl_clip", 0.05),
    }

    if loss_type == "bce":
        return CombinedLoss(bce_weight=1.0, **kwargs).to(device)
    if loss_type == "focal":
        return CombinedLoss(focal_weight=1.0, **kwargs).to(device)
    if loss_type == "asl":
        return CombinedLoss(asl_weight=1.0, **kwargs).to(device)

    # combined
    return CombinedLoss(
        bce_weight=loss_cfg.get("bce_weight", 1.0),
        focal_weight=loss_cfg.get("focal_weight", 1.0),
        asl_weight=loss_cfg.get("asl_weight", 0.0),
        **kwargs,
    ).to(device)


def train_finetune(config: Dict, ecg_strategy: str = "contrastive", device: str = "cuda"):
    """Fine-tune ECG student network using only ECG data with validation tracking."""
    print(f"\n=== Stage 3: ECG Fine-tuning (strategy: {ecg_strategy}) ===")

    # Speed-related PyTorch global settings.
    torch.backends.cudnn.benchmark = config.get("cudnn_benchmark", True)
    torch.backends.cuda.matmul.allow_tf32 = config.get("allow_tf32", True)
    torch.backends.cudnn.allow_tf32 = config.get("allow_tf32", True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    use_gpu_aug = config.get("use_gpu_augmentation", True)
    if use_gpu_aug:
        gpu_aug = ECGAugmentationGPU(
            fs=config["fs"],
            signal_length=config["signal_length"],
            mode=config.get("augmentation_mode", "strong"),
            apply=config.get("augmentation_apply", ["scale_amp", "baseline", "noise", "jitter", "lead_mask", "freq_noise", "temp_crop"]),
            p=config.get("augmentation_prob", 0.5),
        ).to(device)
    else:
        gpu_aug = None

    # In-memory datasets eliminate H5 I/O bottleneck.
    print("Loading training dataset into memory...")
    train_dataset = InMemoryECGDataset(
        config["train_matched"],
        ecg_key=config["ecg_key"],
        label_key=config["label_key"],
        signal_length=config["signal_length"],
        n_leads=config["ecg_input_channels"],
        transform=None,
        num_samples=config.get("num_samples"),
    )
    print("Loading validation dataset into memory...")
    val_dataset = InMemoryECGDataset(
        config["val_matched"],
        ecg_key=config["ecg_key"],
        label_key=config["label_key"],
        signal_length=config["signal_length"],
        n_leads=config["ecg_input_channels"],
        transform=None,
        num_samples=config.get("num_samples_val"),
    )

    # Compute class weights from the in-memory labels.
    print("Computing class weights from training set...")
    all_labels = train_dataset.labels.numpy()
    pos_counts = all_labels.sum(axis=0)
    neg_counts = len(all_labels) - pos_counts
    pos_weight = torch.tensor(neg_counts / (pos_counts + 1e-8), dtype=torch.float32).clamp(max=10.0).to(device)
    print(f"Class positive counts: {pos_counts}")
    print(f"Class weights: {pos_weight.cpu().numpy()}")

    # Optional per-sample positive oversampling.
    positive_sample_weight = config.get("positive_sample_weight", 1.0)
    if positive_sample_weight > 1.0:
        sample_weights = np.where(all_labels.sum(axis=1) > 0, positive_sample_weight, 1.0).astype(np.float32)
        train_sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_shuffle = False
    else:
        train_sampler = None
        train_shuffle = True

    # With in-memory data, num_workers=0 is fastest on Windows and avoids spawn overhead.
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    if ecg_strategy == "contrastive":
        encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
    elif ecg_strategy == "diffusion":
        encoder = ECGEncoder(**config["ecg_encoder_diffusion"]).to(device)
    else:
        encoder = ECGEncoder(**config["ecg_encoder_mae"]).to(device)

    ckpt = os.path.join(config["checkpoint_dir"], f"alignment_weights_{ecg_strategy}.pt")
    encoder.load_state_dict(torch.load(ckpt, map_location=device)["ecg_encoder"])

    classifier_cfg = config["classifier"].copy()
    classifier_cls_name = classifier_cfg.pop("class", "ClassificationHead")
    classifier_cls = {
        "ClassificationHead": ClassificationHead,
        "DeeperClassificationHead": DeeperClassificationHead,
    }.get(classifier_cls_name, ClassificationHead)
    classifier = classifier_cls(**classifier_cfg).to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(classifier.parameters()),
        lr=config["finetune_lr"],
        weight_decay=1e-4,
    )
    scheduler = get_linear_warmup_cosine_scheduler(
        optimizer,
        warmup_epochs=config.get("warmup_epochs", 5),
        total_epochs=config["finetune_epochs"],
        eta_min=1e-6,
    )

    loss_fn = _build_loss_fn(config, pos_weight, device)
    print(f"Using loss: {loss_fn}")

    label_smoothing = config.get("label_smoothing", 0.0)
    use_amp = config.get("use_amp", False)
    grad_clip = config.get("gradient_clip", 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Optional torch.compile for PyTorch 2.x.
    use_compile = config.get("use_compile", False)
    if use_compile:
        try:
            encoder = torch.compile(encoder, mode="reduce-overhead")
            classifier = torch.compile(classifier, mode="reduce-overhead")
            if gpu_aug is not None:
                gpu_aug = torch.compile(gpu_aug, mode="reduce-overhead")
            print("torch.compile enabled")
        except Exception as e:
            print(f"torch.compile not available: {e}")

    best_loss = float("inf")
    best_auroc = -float("inf")
    best_f1 = -float("inf")
    best_combined = -float("inf")
    best_loss_epoch = 0
    best_auroc_epoch = 0
    best_f1_epoch = 0
    best_combined_epoch = 0
    history = []

    save_dir = config.get("checkpoint_dir", "./checkpoints")
    best_loss_path = os.path.join(save_dir, f"best_loss_{ecg_strategy}.pt")
    best_auroc_path = os.path.join(save_dir, f"best_auroc_{ecg_strategy}.pt")
    best_f1_path = os.path.join(save_dir, f"best_f1_{ecg_strategy}.pt")
    best_combined_path = os.path.join(save_dir, f"best_combined_{ecg_strategy}.pt")
    final_path = os.path.join(save_dir, f"final_ecg_model_{ecg_strategy}.pt")

    # Early stopping config.
    early_stopping = config.get("early_stopping", {})
    patience = early_stopping.get("patience", 10)
    min_delta = early_stopping.get("min_delta", 1.0e-4)
    patience_counter = 0

    # Phase 1: freeze encoder, train classifier only.
    for param in encoder.parameters():
        param.requires_grad = False
    for param in classifier.parameters():
        param.requires_grad = True
    phase = 1
    print("Phase 1: Training classifier only (encoder frozen)")

    total_epochs = config["finetune_epochs"]
    phase2_start = max(1, int(total_epochs * 0.20))  # ~epoch 10 for 50 epochs
    phase3_start = max(phase2_start + 5, int(total_epochs * 0.50))  # ~epoch 25

    for epoch in range(total_epochs):
        # Phase transitions.
        if epoch == phase2_start and phase == 1:
            phase = 2
            for name, param in encoder.named_parameters():
                if "residual_layers" in name:
                    parts = name.split(".")
                    if len(parts) >= 3 and parts[2].isdigit():
                        block_idx = int(parts[2])
                        if block_idx >= 6:  # last 2 blocks of 8
                            param.requires_grad = True
            print("Phase 2: Unfrozen last 2 encoder blocks")

        if epoch == phase3_start and phase == 2:
            phase = 3
            for param in encoder.parameters():
                param.requires_grad = True
            print("Phase 3: All layers unfrozen")

        encoder.train()
        classifier.train()
        if gpu_aug is not None:
            gpu_aug.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Fine-tune Epoch {epoch+1}/{config['finetune_epochs']}")
        for ecg, labels in pbar:
            ecg = ecg.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if gpu_aug is not None:
                ecg = gpu_aug(ecg)

            if label_smoothing > 0:
                labels_smooth = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
            else:
                labels_smooth = labels

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = classifier(encoder(ecg))
                loss = loss_fn(logits, labels_smooth)

            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) + list(classifier.parameters()), grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) + list(classifier.parameters()), grad_clip
                    )
                optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item(), phase=phase)

        val_loss, val_auroc, val_f1, per_auroc, per_f1, thresholds, _, _ = _evaluate(
            encoder, classifier, val_loader, device, find_thresholds=True, loss_fn=loss_fn, gpu_aug=gpu_aug
        )
        scheduler.step()
        avg_train_loss = total_loss / len(train_loader)

        # Combined score: prioritize AUROC, then F1.
        combined_score = val_auroc + 0.5 * val_f1

        print(
            f"Epoch {epoch+1}: train loss={avg_train_loss:.4f}, "
            f"val loss={val_loss:.4f}, val macro AUROC={val_auroc:.4f}, "
            f"val macro F1={val_f1:.4f}, combined={combined_score:.4f}, phase={phase}"
        )
        print(f"  Per-class AUROC: {[f'{x:.3f}' for x in per_auroc]}")
        print(f"  Per-class F1: {[f'{x:.3f}' for x in per_f1]}")
        print(f"  Thresholds: {[f'{x:.2f}' for x in thresholds]}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_macro_auroc": val_auroc,
            "val_macro_f1": val_f1,
            "val_combined_score": combined_score,
            "val_per_class_auroc": per_auroc,
            "val_per_class_f1": per_f1,
            "val_thresholds": thresholds.tolist(),
            "phase": phase,
        })

        # Save best models for multiple metrics.
        def _save_checkpoint(path, **extra):
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "classifier": classifier.state_dict(),
                    "config": config,
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    "val_macro_auroc": val_auroc,
                    "val_macro_f1": val_f1,
                    "val_combined_score": combined_score,
                    "val_thresholds": thresholds,
                    **extra,
                },
                path,
            )
            print(f"  -> Saved model to {path}")

        if val_loss < best_loss:
            best_loss = val_loss
            best_loss_epoch = epoch
            _save_checkpoint(best_loss_path, metric="loss")

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_auroc_epoch = epoch
            _save_checkpoint(best_auroc_path, metric="auroc")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_f1_epoch = epoch
            _save_checkpoint(best_f1_path, metric="f1")

        if combined_score > best_combined:
            best_combined = combined_score
            best_combined_epoch = epoch
            _save_checkpoint(best_combined_path, metric="combined")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1} (no combined improvement for {patience} epochs)")
            break

    print(
        f"Best val loss {best_loss:.4f} at epoch {best_loss_epoch + 1}; "
        f"best val AUROC {best_auroc:.4f} at epoch {best_auroc_epoch + 1}; "
        f"best val F1 {best_f1:.4f} at epoch {best_f1_epoch + 1}; "
        f"best combined {best_combined:.4f} at epoch {best_combined_epoch + 1}"
    )

    # Save final model for compatibility.
    torch.save(
        {
            "encoder": encoder.state_dict(),
            "classifier": classifier.state_dict(),
            "config": config,
            "epoch": epoch + 1,
            "val_loss": val_loss,
            "val_macro_auroc": val_auroc,
            "val_macro_f1": val_f1,
            "val_combined_score": combined_score,
            "val_thresholds": thresholds,
        },
        final_path,
    )
    print(f"Saved final model to {final_path}")

    _save_history(config, f"stage3_finetune_{ecg_strategy}_history.json", history)


def _save_history(config: Dict, filename: str, history: list):
    """Persist per-stage training history as JSON."""
    out_dir = config.get("output_dir", "./outputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved fine-tune history to {path}")
