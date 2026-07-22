"""Stage 1: modality-specific pretraining.

- ECG contrastive pretraining (CroMoTEX strategy 1).
- ECG MAE pretraining (ECCL strategy 2).
- CXR supervised pretraining (teacher network).
"""

import json
import os
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import CXRTransform, ECGAugmentation, H5ECGDataset, H5PairedDataset, InMemoryECGDataset
from data.h5_dataset import CXROnlyDataset
from data.sharded_dataset import ShardedECGDataset, create_ecg_shards
from losses import InfoNCELoss, LatentDiffusionLoss, MAEReconstructionLoss
from models import CXREncoder, ClassificationHead, ECGEncoder, ECGDiffusion, ECGMAE, ProjectionHead
from utils.common import (
    EarlyStopping,
    evaluate_classification_loss,
    evaluate_contrastive_loss,
    evaluate_diffusion_loss,
    evaluate_mae_loss,
    get_linear_warmup_cosine_scheduler,
    worker_init_fn,
)


def _build_ecg_pretrain_loader(config: Dict, transform, shuffle: bool = True, drop_last: bool = True):
    """Build a DataLoader for unpaired ECG pretraining."""
    in_memory = config.get("use_in_memory_pretrain", False)
    if in_memory:
        print("Using in-memory ECG dataset for pretraining...")
        dataset = InMemoryECGDataset(
            config["pretrain_ecg_train"],
            ecg_key=config["ecg_key"],
            label_key=None,
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            transform=transform,
            num_samples=config.get("num_samples"),
        )
    elif config.get("use_shards", False):
        shard_dir = config.get("pretrain_ecg_train_shards")
        if not shard_dir or not os.path.exists(shard_dir):
            shard_dir = config["pretrain_ecg_train"].replace(".h5", "_shards")
            os.makedirs(shard_dir, exist_ok=True)
            print(f"Creating shards at {shard_dir}...")
            create_ecg_shards(config["pretrain_ecg_train"], shard_dir, config.get("shard_size", 5000), config["ecg_key"])
        dataset = ShardedECGDataset(
            shard_dir,
            ecg_key=config["ecg_key"],
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            transform=transform,
            num_samples=config.get("num_samples"),
        )
        print(f"Using sharded dataset: {len(dataset)} samples from {len(dataset.shard_files)} shards")
    else:
        dataset = H5ECGDataset(
            config["pretrain_ecg_train"],
            ecg_key=config["ecg_key"],
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            transform=transform,
            num_samples=config.get("num_samples"),
        )
    # In-memory datasets on Windows cannot be shared across multiprocessing workers.
    num_workers = 0 if in_memory else config["num_workers"]
    prefetch_factor = config.get("prefetch_factor", 2) if num_workers > 0 else None
    persistent_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=config.get("pretrain_batch_size", config["batch_size"]),
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=config.get("pin_memory", True),
        drop_last=drop_last,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
    )


def _build_ecg_val_loader(config: Dict, transform):
    """Build a validation loader from the unpaired ECG validation H5."""
    if not os.path.exists(config.get("pretrain_ecg_val", "")):
        return None
    in_memory = config.get("use_in_memory_pretrain", False)
    if in_memory:
        print("Using in-memory ECG validation dataset...")
        dataset = InMemoryECGDataset(
            config["pretrain_ecg_val"],
            ecg_key=config["ecg_key"],
            label_key=None,
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            transform=transform,
            num_samples=config.get("num_samples_val"),
        )
    else:
        dataset = H5ECGDataset(
            config["pretrain_ecg_val"],
            ecg_key=config["ecg_key"],
            signal_length=config["signal_length"],
            n_leads=config["ecg_input_channels"],
            transform=transform,
            num_samples=config.get("num_samples_val"),
        )
    num_workers = 0 if in_memory else config["num_workers"]
    prefetch_factor = config.get("prefetch_factor", 2) if num_workers > 0 else None
    persistent_workers = num_workers > 0
    return DataLoader(
        dataset,
        batch_size=config.get("pretrain_batch_size", config["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.get("pin_memory", True),
        drop_last=False,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
    )


def train_ecg_contrastive(config: Dict, device: str = "cuda") -> ECGEncoder:
    """Strategy 1: self-supervised contrastive pretraining on ECG with validation & early stopping."""
    print("\n=== Stage 1a: ECG Contrastive Pretraining (CroMoTEX) ===")

    gpu_aug = config.get("gpu_augmentation", False)

    if gpu_aug:
        # Loader returns raw ECG (no CPU augmentation) — apply on GPU
        loader = _build_ecg_pretrain_loader(config, transform=None, shuffle=True, drop_last=True)
        val_loader = _build_ecg_val_loader(config, transform=None)
        gpu_transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="strong")
        print("GPU augmentation enabled")
    else:
        transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="strong")
        loader = _build_ecg_pretrain_loader(config, transform, shuffle=True, drop_last=True)
        # Validation should use weak or no augmentation
        val_transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
        val_loader = _build_ecg_val_loader(config, val_transform)

    encoder = ECGEncoder(**config["ecg_encoder"]).to(device)
    proj = ProjectionHead(**config["ecg_proj"]).to(device)
    loss_fn = InfoNCELoss(temperature=config["temperature"])
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(proj.parameters()), lr=config["ecg_pretrain_lr"]
    )
    scheduler = get_linear_warmup_cosine_scheduler(
        optimizer,
        warmup_epochs=config.get("warmup_epochs", 5),
        total_epochs=config["ecg_contrastive_epochs"],
        eta_min=1e-6,
    )

    es_cfg = config.get("early_stopping", {}) or {}
    early_stopping = EarlyStopping(
        patience=es_cfg.get("patience", 5),
        min_delta=es_cfg.get("min_delta", 1e-4),
        mode="min",
        save_best_state=True,
    )

    use_amp = config.get("use_amp", False)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    grad_clip = config.get("gradient_clip", 1.0)

    history = []
    encoder.train()
    proj.train()
    for epoch in range(config["ecg_contrastive_epochs"]):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"ECG Contrastive Epoch {epoch+1}/{config['ecg_contrastive_epochs']}")
        for batch in pbar:
            v1, v2 = batch
            v1, v2 = v1.to(device), v2.to(device)
            if gpu_aug:
                v1, v2 = gpu_transform(v1), gpu_transform(v2)
            with torch.amp.autocast("cuda", enabled=use_amp):
                z1 = proj(encoder(v1))
                z2 = proj(encoder(v2))
                loss = loss_fn(z1, z2)
            optimizer.zero_grad()
            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) + list(proj.parameters()), grad_clip
                    )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(encoder.parameters()) + list(proj.parameters()), grad_clip
                    )
                optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        scheduler.step()
        avg_loss = total_loss / len(loader)

        val_loss = (
            evaluate_contrastive_loss(encoder, proj, val_loader, loss_fn, device)
            if val_loader is not None
            else avg_loss
        )

        is_best = early_stopping(val_loss, encoder)
        status = " (best)" if is_best else ""
        print(f"Epoch {epoch+1}: train loss = {avg_loss:.4f}, val loss = {val_loss:.4f}{status}")
        history.append({"epoch": epoch + 1, "train_loss": avg_loss, "val_loss": val_loss})

        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    if early_stopping.best_state is not None:
        early_stopping.restore_best(encoder)
        print(f"Restored best ECG contrastive encoder (val loss={early_stopping.best_value:.4f})")

    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    path = os.path.join(config["checkpoint_dir"], "ecg_encoder_contrastive.pt")
    if config.get("ecg_contrastive_epochs", 0) > 0:
        torch.save(encoder.state_dict(), path)
        print(f"Saved ECG contrastive encoder to {path}")
    else:
        print("Skipping save for ECG contrastive encoder (epochs=0)")

    _save_history(config, "stage1a_contrastive_history.json", history)
    return encoder


def train_ecg_mae(config: Dict, device: str = "cuda") -> ECGEncoder:
    """Strategy 2: self-supervised MAE pretraining on ECG with validation & early stopping."""
    print("\n=== Stage 1b: ECG MAE Pretraining (ECCL) ===")

    transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
    loader = _build_ecg_pretrain_loader(config, transform, shuffle=True, drop_last=True)
    # Validation uses weak augmentation like training for MAE
    val_transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
    val_loader = _build_ecg_val_loader(config, val_transform)

    mae = ECGMAE(**config["mae"]).to(device)
    loss_fn = MAEReconstructionLoss(norm_pix_loss=False)
    optimizer = torch.optim.AdamW(mae.parameters(), lr=config["mae_lr"])
    scheduler = get_linear_warmup_cosine_scheduler(
        optimizer,
        warmup_epochs=config.get("warmup_epochs", 5),
        total_epochs=config["mae_epochs"],
        eta_min=1e-6,
    )

    es_cfg = config.get("early_stopping", {}) or {}
    early_stopping = EarlyStopping(
        patience=es_cfg.get("patience", 5),
        min_delta=es_cfg.get("min_delta", 1e-4),
        mode="min",
        save_best_state=True,
    )

    patch_size = tuple(config["mae"]["patch_size"])
    grad_clip = config.get("gradient_clip", 1.0)

    history = []
    mae.train()
    for epoch in range(config["mae_epochs"]):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"ECG MAE Epoch {epoch+1}/{config['mae_epochs']}")
        for v1, _ in pbar:
            v1 = v1.to(device)
            pred, mask, _ = mae(v1)
            loss = loss_fn(pred, v1, mask, patch_size)
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(mae.parameters(), grad_clip)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        scheduler.step()
        avg_loss = total_loss / len(loader)

        val_loss = (
            evaluate_mae_loss(mae, val_loader, loss_fn, patch_size, device)
            if val_loader is not None
            else avg_loss
        )

        is_best = early_stopping(val_loss, mae)
        status = " (best)" if is_best else ""
        print(f"Epoch {epoch+1}: train loss = {avg_loss:.4f}, val loss = {val_loss:.4f}{status}")
        history.append({"epoch": epoch + 1, "train_loss": avg_loss, "val_loss": val_loss})

        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    if early_stopping.best_state is not None:
        early_stopping.restore_best(mae)
        print(f"Restored best MAE model (val loss={early_stopping.best_value:.4f})")

    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    mae_path = os.path.join(config["checkpoint_dir"], "ecg_mae.pt")
    enc_path = os.path.join(config["checkpoint_dir"], "ecg_encoder_mae.pt")

    if config.get("mae_epochs", 0) > 0:
        torch.save(mae.state_dict(), mae_path)

        # Extract encoder weights into an ECGEncoder(strategy='mae')
        encoder = ECGEncoder(**config["ecg_encoder_mae"]).to(device)
        state = mae.encoder_state_dict()
        renamed = {}
        for k, v in state.items():
            if k.startswith("encoder_blocks"):
                k = k.replace("encoder_blocks", "blocks")
            elif k.startswith("encoder_norm"):
                k = k.replace("encoder_norm", "norm")
            renamed[k] = v
        encoder.load_state_dict(renamed, strict=False)
        torch.save(encoder.state_dict(), enc_path)
        print(f"Saved MAE model to {mae_path}, encoder to {enc_path}")
        del mae
        torch.cuda.empty_cache()
    else:
        print("Skipping save for MAE encoder (epochs=0)")
        encoder = ECGEncoder(**config["ecg_encoder_mae"]).to(device)

    _save_history(config, "stage1b_mae_history.json", history)
    return encoder


def train_ecg_diffusion(config: Dict, device: str = "cuda") -> ECGEncoder:
    """Strategy 3: latent diffusion pretraining on ECG (independent option).

    Route 1 variant: freeze the diffusion transformer and decoder, train only
    the encoder (VAE backbone) so it is forced to learn a representation that
    captures signal structure well enough for the frozen diffusion head to
    denoise. This should produce more classification-relevant encoder features.
    """
    print("\n=== Stage 1d: ECG Latent Diffusion Pretraining (encoder-only route) ===")

    transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
    loader = _build_ecg_pretrain_loader(config, transform, shuffle=True, drop_last=True)
    val_transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
    val_loader = _build_ecg_val_loader(config, val_transform)

    diffusion = ECGDiffusion(**config["diffusion"]).to(device)
    loss_fn = LatentDiffusionLoss(signal_aux_weight=config.get("diffusion_signal_aux_weight", 0.0))

    # Freeze everything except the encoder-related parameters.
    # NOTE: named_parameters() reports the VAE submodule parameters under the
    # "mae." prefix because ECGDiffusion aliases them (e.g. self.patch_embed =
    # self.mae.patch_embed).  We therefore collect trainable parameters by
    # object identity from the source modules, not by name prefix.
    for param in diffusion.parameters():
        param.requires_grad = False

    encoder_param_ids = set()
    for p in diffusion.mae.patch_embed.parameters():
        encoder_param_ids.add(id(p))
    encoder_param_ids.add(id(diffusion.mae.pos_embed))
    for block in diffusion.mae.encoder_blocks:
        for p in block.parameters():
            encoder_param_ids.add(id(p))
    for p in diffusion.mae.encoder_norm.parameters():
        encoder_param_ids.add(id(p))

    trainable_count = 0
    for param in diffusion.parameters():
        if id(param) in encoder_param_ids:
            param.requires_grad = True
            trainable_count += 1
    print(f"Trainable encoder parameters: {trainable_count} tensors")

    trainable_params = [p for p in diffusion.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config["diffusion_lr"])
    scheduler = get_linear_warmup_cosine_scheduler(
        optimizer,
        warmup_epochs=config.get("warmup_epochs", 5),
        total_epochs=config["diffusion_epochs"],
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
    use_amp = config.get("use_amp", False)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    history = []

    # Optional resume from a previous stage1 diffusion run so epochs can be
    # extended without restarting from scratch.
    resume_path = config.get("diffusion_resume_checkpoint")
    fallback_path = os.path.join(config["checkpoint_dir"], "ecg_diffusion.pt")
    start_epoch = 0
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming diffusion pretraining from {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            # Full training-state checkpoint produced by the new resume logic.
            diffusion.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            history = ckpt.get("history", [])
            start_epoch = ckpt.get("epoch", 0)
            if "best_state" in ckpt:
                early_stopping.best_state = ckpt["best_state"]
                early_stopping.best_value = ckpt.get("best_value", early_stopping.best_value)
            print(f"Resumed full state from epoch {start_epoch}; will train up to epoch {config['diffusion_epochs']}")
        else:
            # Plain state-dict checkpoint (e.g. ecg_diffusion.pt from older runs).
            print("Checkpoint contains model weights only; continuing with fresh optimizer state")
            diffusion.load_state_dict(ckpt, strict=False)
            start_epoch = 0
            print(f"Loaded model weights; will train up to epoch {config['diffusion_epochs']}")
    elif os.path.exists(fallback_path):
        # Older runs (or interrupted runs) may only have the model weights.
        # Load them and continue with a fresh optimizer so training can be extended.
        print(f"No full resume checkpoint found; loading model weights from {fallback_path}")
        diffusion.load_state_dict(torch.load(fallback_path, map_location=device, weights_only=False), strict=False)
        start_epoch = 0
        print(f"Loaded model weights; continuing training up to epoch {config['diffusion_epochs']} with fresh optimizer state")

    diffusion.train()
    for epoch in range(start_epoch, config["diffusion_epochs"]):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"ECG Diffusion Epoch {epoch+1}/{config['diffusion_epochs']}")
        for v1, _ in pbar:
            v1 = v1.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_noise, true_noise, _, pred_x, _ = diffusion(v1, return_pred_x=loss_fn.signal_aux_weight > 0)
                loss = loss_fn(pred_noise, true_noise, pred_x, v1)
            if use_amp:
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(diffusion.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(diffusion.parameters(), grad_clip)
                optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        scheduler.step()
        avg_loss = total_loss / len(loader)

        val_loss = (
            evaluate_diffusion_loss(diffusion, val_loader, loss_fn, device)
            if val_loader is not None
            else avg_loss
        )

        is_best = early_stopping(val_loss, diffusion)
        status = " (best)" if is_best else ""
        print(f"Epoch {epoch+1}: train loss = {avg_loss:.4f}, val loss = {val_loss:.4f}{status}")
        history.append({"epoch": epoch + 1, "train_loss": avg_loss, "val_loss": val_loss})

        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    if early_stopping.best_state is not None:
        early_stopping.restore_best(diffusion)
        print(f"Restored best diffusion model (val loss={early_stopping.best_value:.4f})")

    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    diffusion_path = os.path.join(config["checkpoint_dir"], "ecg_diffusion.pt")
    enc_path = os.path.join(config["checkpoint_dir"], "ecg_encoder_diffusion.pt")

    if config.get("diffusion_epochs", 0) > 0:
        torch.save(diffusion.state_dict(), diffusion_path)

        # Save a resumable checkpoint with full training state so epochs can be
        # extended without restarting from scratch.
        resume_path = os.path.join(config["checkpoint_dir"], "ecg_diffusion_resume.pt")
        torch.save(
            {
                "model": diffusion.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "epoch": epoch + 1,
                "best_state": early_stopping.best_state,
                "best_value": early_stopping.best_value,
                "config": config,
            },
            resume_path,
        )
        print(f"Saved resumable diffusion checkpoint to {resume_path}")

        # Extract encoder weights into an ECGEncoder(strategy='mae')
        encoder = ECGEncoder(**config["ecg_encoder_diffusion"]).to(device)
        state = diffusion.encoder_state_dict()
        renamed = {}
        for k, v in state.items():
            if k.startswith("encoder_blocks"):
                k = k.replace("encoder_blocks", "blocks")
            elif k.startswith("encoder_norm"):
                k = k.replace("encoder_norm", "norm")
            renamed[k] = v
        encoder.load_state_dict(renamed, strict=False)
        torch.save(encoder.state_dict(), enc_path)
        print(f"Saved diffusion model to {diffusion_path}, encoder to {enc_path}")
        del diffusion
        torch.cuda.empty_cache()
    else:
        print("Skipping save for diffusion encoder (epochs=0)")
        encoder = ECGEncoder(**config["ecg_encoder_diffusion"]).to(device)

    _save_history(config, "stage1d_diffusion_history.json", history)
    return encoder


def train_cxr_teacher(config: Dict, device: str = "cuda") -> CXREncoder:
    """Supervised pretraining of CXR teacher network with validation & early stopping."""
    print("\n=== Stage 1c: CXR Supervised Pretraining (Teacher) ===")

    cxr_transform = CXRTransform(img_size=config["cxr_input_size"], mode="train")
    dataset = CXROnlyDataset(
        config["train_matched"],
        cxr_key=config["cxr_key"],
        label_key=config["label_key"],
        cxr_transform=cxr_transform,
        num_samples=config.get("num_samples"),
    )
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=config.get("pin_memory", True),
        drop_last=True,
        persistent_workers=config["num_workers"] > 0,
        prefetch_factor=(config.get("prefetch_factor", 2) if config.get("num_workers", 0) > 0 else None),
        worker_init_fn=worker_init_fn,
    )

    # Use a small held-out validation split from the same file for monitoring.
    val_loader = None
    val_size = min(1024, len(dataset) // 10)
    if val_size > 0:
        val_indices = list(range(len(dataset) - val_size, len(dataset)))
        val_subset = torch.utils.data.Subset(dataset, val_indices)
        val_loader = DataLoader(
            val_subset,
            batch_size=config["batch_size"],
            shuffle=False,
            num_workers=config["num_workers"],
            pin_memory=config.get("pin_memory", True),
            drop_last=False,
            persistent_workers=config["num_workers"] > 0,
            prefetch_factor=(config.get("prefetch_factor", 2) if config.get("num_workers", 0) > 0 else None),
            worker_init_fn=worker_init_fn,
        )

    encoder = CXREncoder(**config["cxr_encoder"]).to(device)
    classifier_cfg = config["classifier"].copy()
    classifier_cfg.pop("class", None)
    classifier = ClassificationHead(**classifier_cfg).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(classifier.parameters()), lr=config["cxr_pretrain_lr"]
    )
    scheduler = get_linear_warmup_cosine_scheduler(
        optimizer,
        warmup_epochs=config.get("warmup_epochs", 5),
        total_epochs=config["cxr_pretrain_epochs"],
        eta_min=1e-6,
    )

    es_cfg = config.get("early_stopping", {}) or {}
    # Early stop on the combined encoder+classifier validation loss.
    early_stopping = EarlyStopping(
        patience=es_cfg.get("patience", 5),
        min_delta=es_cfg.get("min_delta", 1e-4),
        mode="min",
        save_best_state=True,
    )
    grad_clip = config.get("gradient_clip", 1.0)

    history = []
    encoder.train()
    classifier.train()
    for epoch in range(config["cxr_pretrain_epochs"]):
        total_loss = 0.0
        pbar = tqdm(loader, desc=f"CXR Teacher Epoch {epoch+1}/{config['cxr_pretrain_epochs']}")
        for cxr, labels in pbar:
            cxr, labels = cxr.to(device), labels.to(device)
            feats = encoder(cxr)
            logits = classifier(feats)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(classifier.parameters()), grad_clip
                )
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        scheduler.step()
        avg_loss = total_loss / len(loader)

        val_loss = (
            evaluate_classification_loss(encoder, classifier, val_loader, device)
            if val_loader is not None
            else avg_loss
        )

        is_best = early_stopping(val_loss, encoder)
        status = " (best)" if is_best else ""
        print(f"Epoch {epoch+1}: train loss = {avg_loss:.4f}, val loss = {val_loss:.4f}{status}")
        history.append({"epoch": epoch + 1, "train_loss": avg_loss, "val_loss": val_loss})

        if early_stopping.early_stop:
            print(f"Early stopping triggered at epoch {epoch+1}")
            break

    if early_stopping.best_state is not None:
        early_stopping.restore_best(encoder)
        print(f"Restored best CXR teacher encoder (val loss={early_stopping.best_value:.4f})")

    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    path = os.path.join(config["checkpoint_dir"], "cxr_teacher_pretrained.pt")
    if config.get("cxr_pretrain_epochs", 0) > 0:
        torch.save(
            {"encoder": encoder.state_dict(), "classifier": classifier.state_dict()},
            path,
        )
        print(f"Saved CXR teacher to {path}")
    else:
        print("Skipping save for CXR teacher (epochs=0)")

    _save_history(config, "stage1c_cxr_history.json", history)
    return encoder


def _save_history(config: Dict, filename: str, history: list):
    """Persist per-stage training history as JSON."""
    out_dir = config.get("output_dir", "./outputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {path}")
