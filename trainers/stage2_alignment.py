"""Stage 2: cross-modal alignment (teacher network construction)."""

import json
import os
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import (
    CXRTransform,
    CachedAlignmentDataset,
    ECGAugmentation,
    H5PairedDataset,
    InMemoryPairedBatchSampler,
    PairedBatchSampler,
)
from losses import AHNPSupervisedCMA, PrototypeContrastiveLoss
from models import CXREncoder, ECGEncoder, ProjectionHead
from utils.common import EarlyStopping, get_linear_warmup_cosine_scheduler, worker_init_fn


def _evaluate_alignment(
    ecg_encoder,
    cxr_encoder,
    ecg_proj,
    cxr_proj,
    ahnp,
    proto,
    loader,
    device,
    use_cached_cxr: bool = False,
):
    """Compute average alignment losses on a validation set."""
    ecg_encoder.eval()
    ecg_proj.eval()
    if not use_cached_cxr:
        cxr_encoder.eval()
        cxr_proj.eval()

    total_ahnp = 0.0
    total_proto = 0.0
    total = 0
    with torch.no_grad():
        for batch in loader:
            if use_cached_cxr:
                ecg, cxr_feat, labels = batch
                ecg, cxr_feat = ecg.to(device), cxr_feat.to(device)
                labels = labels.to(device)
                z_ecg = ecg_proj(ecg_encoder(ecg))
                z_cxr = cxr_proj(cxr_feat)
            else:
                ecg, cxr, labels = batch
                ecg, cxr = ecg.to(device), cxr.to(device)
                labels = labels.to(device)
                z_ecg = ecg_proj(ecg_encoder(ecg))
                z_cxr = cxr_proj(cxr_encoder(cxr))
            loss_ahnp = ahnp(z_ecg, z_cxr, labels)
            cls = labels.argmax(dim=1) if labels.dim() == 2 else labels
            loss_proto = proto(z_ecg, cls)
            total_ahnp += loss_ahnp.item() * ecg.size(0)
            total_proto += loss_proto.item() * ecg.size(0)
            total += ecg.size(0)

    ecg_encoder.train()
    ecg_proj.train()
    if not use_cached_cxr:
        cxr_proj.train()
    return total_ahnp / max(total, 1), total_proto / max(total, 1)


def train_alignment(config: Dict, ecg_strategy: str = "contrastive", device: str = "cuda"):
    """
    Cross-modal alignment between ECG and CXR with validation & early stopping.

    Args:
        config: full configuration dict.
        ecg_strategy: 'contrastive' or 'mae' - which ECG pretrained weights to load.
        device: torch device.
    """
    print(f"\n=== Stage 2: Cross-Modal Alignment (ECG strategy: {ecg_strategy}) ===")

    cache_train = os.path.join(config["checkpoint_dir"], "alignment_cache_train.pt")
    cache_val = os.path.join(config["checkpoint_dir"], "alignment_cache_val.pt")
    use_cached_cxr = os.path.exists(cache_train) and os.path.exists(cache_val)

    ecg_transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")

    if use_cached_cxr:
        print(f"Using cached alignment data:\n  train={cache_train}\n  val={cache_val}")
        train_cache = torch.load(cache_train, map_location="cpu")
        val_cache = torch.load(cache_val, map_location="cpu")
        train_dataset = CachedAlignmentDataset(
            train_cache["ecg"], train_cache["cxr_feat"], train_cache["labels"], ecg_transform=ecg_transform
        )
        val_dataset = CachedAlignmentDataset(
            val_cache["ecg"], val_cache["cxr_feat"], val_cache["labels"], ecg_transform=None
        )

        batch_sampler = InMemoryPairedBatchSampler(
            train_dataset.labels, batch_size=config["batch_size"], num_pos_pairs=4
        )
        loader = DataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=0,
            pin_memory=config.get("pin_memory", True),
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=0,
            pin_memory=config.get("pin_memory", True),
            drop_last=False,
        )
    else:
        print("Cached alignment data not found; falling back to H5PairedDataset.")
        cxr_transform = CXRTransform(img_size=config["cxr_input_size"], mode="train")
        train_dataset = H5PairedDataset(
            config["train_matched"],
            ecg_key=config["ecg_key"],
            cxr_key=config["cxr_key"],
            label_key=config["label_key"],
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            img_size=(config["cxr_input_size"], config["cxr_input_size"]),
            ecg_transform=ecg_transform,
            cxr_transform=cxr_transform,
            stage="alignment",
            num_samples=config.get("num_samples"),
        )

        # Build a deterministic validation set from val_matched using shuffle=False.
        val_dataset = H5PairedDataset(
            config["val_matched"],
            ecg_key=config["ecg_key"],
            cxr_key=config["cxr_key"],
            label_key=config["label_key"],
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            img_size=(config["cxr_input_size"], config["cxr_input_size"]),
            ecg_transform=ecg_transform,
            cxr_transform=cxr_transform,
            stage="alignment",
            num_samples=config.get("num_samples_val"),
        )

        try:
            batch_sampler = PairedBatchSampler(train_dataset, batch_size=config["batch_size"], num_pos_pairs=4)
            loader = DataLoader(
                train_dataset,
                batch_sampler=batch_sampler,
                num_workers=config["num_workers"],
                pin_memory=config.get("pin_memory", True),
                persistent_workers=config["num_workers"] > 0,
                prefetch_factor=(config.get("prefetch_factor", 2) if config.get("num_workers", 0) > 0 else None),
                worker_init_fn=worker_init_fn,
            )
        except ValueError as e:
            print(f"PairedBatchSampler failed ({e}), falling back to shuffle=True DataLoader.")
            loader = DataLoader(
                train_dataset,
                batch_size=config["batch_size"],
                shuffle=True,
                num_workers=config["num_workers"],
                pin_memory=config.get("pin_memory", True),
                drop_last=True,
                persistent_workers=config["num_workers"] > 0,
                prefetch_factor=(config.get("prefetch_factor", 2) if config.get("num_workers", 0) > 0 else None),
                worker_init_fn=worker_init_fn,
            )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=config.get("pin_memory", True),
            drop_last=False,
            persistent_workers=config["num_workers"] > 0,
            prefetch_factor=(config.get("prefetch_factor", 2) if config.get("num_workers", 0) > 0 else None),
            worker_init_fn=worker_init_fn,
        )

    # Load pretrained encoders
    if ecg_strategy == "contrastive":
        ecg_encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
    elif ecg_strategy == "diffusion":
        ecg_encoder = ECGEncoder(**config["ecg_encoder_diffusion"]).to(device)
    else:
        ecg_encoder = ECGEncoder(**config["ecg_encoder_mae"]).to(device)
    
    # Load checkpoint
    ckpt_path = os.path.join(config["checkpoint_dir"], f"ecg_encoder_{ecg_strategy}.pt")
    if os.path.exists(ckpt_path):
        print(f"Loading ECG encoder checkpoint: {ckpt_path}")
        ecg_encoder.load_state_dict(torch.load(ckpt_path, map_location=device))
    else:
        print(f"Warning: ECG encoder checkpoint not found at {ckpt_path}")

    if not use_cached_cxr:
        cxr_encoder = CXREncoder(**config["cxr_encoder"]).to(device)
        cxr_ckpt = os.path.join(config["checkpoint_dir"], "cxr_teacher_pretrained.pt")
        cxr_encoder.load_state_dict(torch.load(cxr_ckpt, map_location=device)["encoder"])

        # Freeze CXR encoder (ECCL strategy)
        for param in cxr_encoder.parameters():
            param.requires_grad = False
        cxr_encoder.eval()
    else:
        cxr_encoder = None

    ecg_proj = ProjectionHead(**config["ecg_proj"]).to(device)
    cxr_proj = ProjectionHead(**config["cxr_proj"]).to(device)

    ahnp = AHNPSupervisedCMA(temperature=config["temperature"], beta=config["ahnp_beta"]).to(device)
    proto = PrototypeContrastiveLoss(**config["prototype_loss"]).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": ecg_proj.parameters(), "lr": config["alignment_lr"] * 3},
            {"params": cxr_proj.parameters(), "lr": config["alignment_lr"] * 3},
            {"params": ecg_encoder.parameters(), "lr": config["alignment_lr"] / 10},
        ]
    )
    scheduler = get_linear_warmup_cosine_scheduler(
        optimizer,
        warmup_epochs=config.get("warmup_epochs", 5),
        total_epochs=config["alignment_epochs"],
        eta_min=1e-6,
    )

    es_cfg = config.get("early_stopping", {}) or {}
    early_stopping = EarlyStopping(
        patience=es_cfg.get("patience", 5),
        min_delta=es_cfg.get("min_delta", 1e-4),
        mode="min",
        save_best_state=True,
    )
    grad_clip = config.get("gradient_clip", 1.0)

    ecg_encoder.train()
    ecg_proj.train()
    cxr_proj.train()

    history = []
    best_combined = None
    for epoch in range(config["alignment_epochs"]):
        total_loss = 0.0
        total_ahnp = 0.0
        total_proto = 0.0
        pbar = tqdm(loader, desc=f"Alignment Epoch {epoch+1}/{config['alignment_epochs']}")
        for batch in pbar:
            if use_cached_cxr:
                ecg, cxr_feat, labels = batch
                ecg, cxr_feat = ecg.to(device), cxr_feat.to(device)
                labels = labels.to(device)

                z_ecg = ecg_proj(ecg_encoder(ecg))
                z_cxr = cxr_proj(cxr_feat)
            else:
                ecg, cxr, labels = batch
                ecg, cxr = ecg.to(device), cxr.to(device)
                labels = labels.to(device)

                z_ecg = ecg_proj(ecg_encoder(ecg))
                with torch.no_grad():
                    z_cxr = cxr_proj(cxr_encoder(cxr))

            loss_ahnp = ahnp(z_ecg, z_cxr, labels)
            cls = labels.argmax(dim=1) if labels.dim() == 2 else labels
            loss_proto = proto(z_ecg, cls)
            loss = loss_ahnp + 0.2 * loss_proto

            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    list(ecg_encoder.parameters()) + list(ecg_proj.parameters()) + list(cxr_proj.parameters()),
                    grad_clip,
                )
            optimizer.step()

            total_loss += loss.item()
            total_ahnp += loss_ahnp.item()
            total_proto += loss_proto.item()
            pbar.set_postfix(loss=loss.item(), ahnp=loss_ahnp.item(), proto=loss_proto.item())

        scheduler.step()
        n = len(loader)
        train_loss = total_loss / n
        train_ahnp = total_ahnp / n
        train_proto = total_proto / n

        val_ahnp, val_proto = _evaluate_alignment(
            ecg_encoder, cxr_encoder, ecg_proj, cxr_proj, ahnp, proto, val_loader, device,
            use_cached_cxr=use_cached_cxr,
        )
        val_combined = val_ahnp + 0.2 * val_proto
        is_best = early_stopping(val_combined, ecg_encoder)
        status = " (best)" if is_best else ""

        print(
            f"Epoch {epoch+1}: train loss={train_loss:.4f} "
            f"(ahnp={train_ahnp:.4f}, proto={train_proto:.4f}), "
            f"val combined={val_combined:.4f} (ahnp={val_ahnp:.4f}, proto={val_proto:.4f}){status}"
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_ahnp": train_ahnp,
                "train_proto": train_proto,
                "val_combined": val_combined,
                "val_ahnp": val_ahnp,
                "val_proto": val_proto,
            }
        )

        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    if early_stopping.best_state is not None:
        early_stopping.restore_best(ecg_encoder)
        print(f"Restored best alignment ECG encoder (val combined={early_stopping.best_value:.4f})")

    save_path = os.path.join(config["checkpoint_dir"], f"alignment_weights_{ecg_strategy}.pt")
    if config.get("alignment_epochs", 0) > 0:
        torch.save(
            {
                "ecg_encoder": ecg_encoder.state_dict(),
                "ecg_proj": ecg_proj.state_dict(),
                "cxr_proj": cxr_proj.state_dict(),
            },
            save_path,
        )
        print(f"Saved alignment weights to {save_path}")
    else:
        print(f"Skipping save for alignment weights (epochs=0)")

    _save_history(config, f"stage2_alignment_{ecg_strategy}_history.json", history)
    return ecg_encoder, ecg_proj


def _save_history(config: Dict, filename: str, history: list):
    """Persist per-stage training history as JSON."""
    out_dir = config.get("output_dir", "./outputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved alignment history to {path}")
