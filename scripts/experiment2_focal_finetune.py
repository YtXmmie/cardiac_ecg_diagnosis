"""
Experiment 2: Fine-tune with Focal Loss instead of BCE.
Loads the best contrastive checkpoint, replaces loss function,
fine-tunes for 15 epochs, evaluates with optimized thresholds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from data import ECGAugmentation, H5PairedDataset
from models import ECGEncoder, ClassificationHead
from utils.config import load_config
from utils.common import worker_init_fn


class FocalLoss(torch.nn.Module):
    """Binary Focal Loss for multi-label classification."""
    def __init__(self, gamma=2.0, alpha=0.25, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = targets * probs + (1 - targets) * (1 - probs)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce
        return loss.mean() if self.reduction == "mean" else loss.sum()


def evaluate(model, classifier, loader, device):
    """Return avg loss and macro AUROC."""
    model.eval()
    classifier.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    loss_fn = FocalLoss(gamma=2.0, alpha=0.25)
    with torch.no_grad():
        for ecg, labels in loader:
            ecg, labels = ecg.to(device), labels.to(device)
            logits = classifier(model(ecg))
            loss = loss_fn(logits, labels)
            total_loss += loss.item()
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    try:
        auroc = float(np.nanmean([roc_auc_score(labels[:, i], probs[:, i]) for i in range(labels.shape[1])]))
    except ValueError:
        auroc = float("nan")
    return total_loss / len(loader), auroc


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/production_mae_rerun_safe.yaml"
    resume_ckpt = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/final_ecg_model_contrastive.pt"
    focal_gamma = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    focal_alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
    num_epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 15

    config = load_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path("outputs_production")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Experiment 2: Focal Loss Fine-tuning (γ={focal_gamma}, α={focal_alpha})")
    print(f"Resuming from: {resume_ckpt}")
    print(f"Training: {num_epochs} epochs")
    print("=" * 60)

    # Data
    transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
    train_ds = H5PairedDataset(
        config["train_matched"], ecg_key=config["ecg_key"], cxr_key=config["cxr_key"],
        label_key=config["label_key"], signal_length=config["signal_length"],
        n_leads=config["ecg_input_channels"], ecg_transform=transform,
        stage="finetune")
    val_ds = H5PairedDataset(
        config["val_matched"], ecg_key=config["ecg_key"], cxr_key=config["cxr_key"],
        label_key=config["label_key"], signal_length=config["signal_length"],
        n_leads=config["ecg_input_channels"], ecg_transform=transform,
        stage="finetune")
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config.get("num_workers", 2), worker_init_fn=worker_init_fn,
                              persistent_workers=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False,
                            num_workers=config.get("num_workers", 2), worker_init_fn=worker_init_fn,
                            persistent_workers=True)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    # Model
    ckpt = torch.load(resume_ckpt, map_location=device)
    encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
    classifier = ClassificationHead(**config["classifier"]).to(device)
    if "encoder" in ckpt and "classifier" in ckpt:
        encoder.load_state_dict(ckpt["encoder"])
        classifier.load_state_dict(ckpt["classifier"])
        start_epoch = ckpt.get("epoch", 0)
        print(f"Loaded from checkpoint (epoch {start_epoch})")
    else:
        # alignment checkpoint
        encoder.load_state_dict(ckpt["ecg_encoder"])
        start_epoch = 0
        print("Loaded alignment checkpoint, classifier randomly initialized")

    loss_fn = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(classifier.parameters()),
        lr=config["finetune_lr"] * 0.5,  # lower LR for continued finetuning
        weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.get("use_amp", True))
    grad_clip = config.get("gradient_clip", 1.0)

    best_auroc = -float("inf")
    history = []
    save_path = output_dir / "final_ecg_model_focal.pt"

    for epoch in range(num_epochs):
        encoder.train()
        classifier.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Focal Epoch {epoch+1}/{num_epochs}")
        for ecg, labels in pbar:
            ecg, labels = ecg.to(device), labels.to(device)
            with torch.amp.autocast("cuda", enabled=config.get("use_amp", True)):
                logits = classifier(encoder(ecg))
                loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(classifier.parameters()), grad_clip
                )
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        val_loss, val_auroc = evaluate(encoder, classifier, val_loader, device)
        avg_train = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}: train={avg_train:.4f}, val_loss={val_loss:.4f}, val_AUROC={val_auroc:.4f}")
        history.append({
            "epoch": epoch + 1, "train_loss": avg_train,
            "val_loss": val_loss, "val_macro_auroc": val_auroc,
        })

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            torch.save({
                "encoder": encoder.state_dict(),
                "classifier": classifier.state_dict(),
                "epoch": epoch + 1, "val_macro_auroc": val_auroc,
                "config": config, "focal_gamma": focal_gamma, "focal_alpha": focal_alpha,
            }, save_path)
            print(f"  -> Saved best (AUROC={val_auroc:.4f})")

    # Save history
    with open(output_dir / "focal_finetune_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nBest val AUROC: {best_auroc:.4f}")
    print(f"Best model: {save_path}")

    # Evaluate on test set
    print("\n--- Evaluating best focal model on TEST ---")
    test_ds = H5PairedDataset(
        config["test_matched"], ecg_key=config["ecg_key"], cxr_key=config["cxr_key"],
        label_key=config["label_key"], signal_length=config["signal_length"],
        n_leads=config["ecg_input_channels"], ecg_transform=transform,
        stage="finetune")
    test_loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False,
                             num_workers=2, worker_init_fn=worker_init_fn)
    ckpt = torch.load(save_path, map_location=device)
    encoder.load_state_dict(ckpt["encoder"])
    classifier.load_state_dict(ckpt["classifier"])
    encoder.eval()
    classifier.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for ecg, labels in test_loader:
            ecg = ecg.to(device)
            logits = classifier(encoder(ecg))
            all_probs.append(torch.sigmoid(logits).cpu().numpy())
            all_labels.append(labels.numpy())
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)

    for th in [0.5, 0.3, 0.2, 0.15, 0.1, 0.07]:
        preds = (probs >= th).astype(int)
        macro_f1 = float(np.nanmean([
            __import__("sklearn").metrics.f1_score(labels[:, i], preds[:, i], zero_division=0)
            for i in range(labels.shape[1])
        ]))
        if th == 0.5:
            baseline_f1 = macro_f1
        print(f"  threshold={th:.2f} -> macro F1={macro_f1:.4f}")

    # Per-class with best threshold from experiment 1
    opt_thresholds = {"Cardiomegaly": 0.15, "Effusion": 0.15,
                      "Edema": 0.50, "Atelectasis": 0.16, "Consolidation": 0.07}
    names = config["class_names"]
    opt_preds = np.zeros_like(probs)
    for i, name in enumerate(names):
        opt_preds[:, i] = (probs[:, i] >= opt_thresholds[name]).astype(int)
    opt_f1 = float(np.nanmean([
        __import__("sklearn").metrics.f1_score(labels[:, i], opt_preds[:, i], zero_division=0)
        for i in range(labels.shape[1])
    ]))

    auroc_list = [roc_auc_score(labels[:, i], probs[:, i]) for i in range(labels.shape[1])]
    macro_auroc = float(np.nanmean(auroc_list))

    report = {
        "experiment": "focal_loss_finetune", "focal_gamma": focal_gamma, "focal_alpha": focal_alpha,
        "num_epochs": num_epochs, "resume_from": resume_ckpt,
        "test_macro_auroc": macro_auroc,
        "test_per_class_auroc": {names[i]: float(auroc_list[i]) for i in range(len(names))},
        "test_macro_f1_default_th_0.5": baseline_f1,
        "test_macro_f1_optimized_thresholds": opt_f1,
        "test_per_class_f1_optimized": {
            names[i]: float(__import__("sklearn").metrics.f1_score(labels[:, i], opt_preds[:, i], zero_division=0))
            for i in range(len(names))
        },
    }
    with open(output_dir / "focal_finetune_report.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport: {output_dir / 'focal_finetune_report.json'}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
