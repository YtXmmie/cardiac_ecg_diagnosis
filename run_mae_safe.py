#!/usr/bin/env python3
"""
Safe MAE training script — ultra-conservative memory settings.
Changes from default:
  - patch_size: (1,20) → (1,50). Result: 600→240 tokens (2.5× fewer)
  - embed_dim: 768 → 384 (half)
  - encoder_depth: 12 → 6
  - encoder_num_heads: 12 → 6
  - decoder_embed_dim: 512 → 256
  - decoder_depth: 8 → 4
  - decoder_num_heads: 16 → 8
  - batch_size: 32 → 8 with grad_accum_steps=4 (effective batch=32)
  - gradient_clip: on
  - amp: enabled (from config)
"""
import os, sys, gc, json
from typing import Dict
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = False

import numpy as np
from tqdm import tqdm

PROJECT = "/mnt/d/AI_Project/cardiac_ecg_diagnosis"
sys.path.insert(0, PROJECT)

from utils.config import load_config
from utils.common import (
    setup_reproducibility,
    EarlyStopping,
    evaluate_mae_loss,
    worker_init_fn,
)
from data import ECGAugmentation
from models import ECGMAE, ECGEncoder
from losses import MAEReconstructionLoss

# ─── Safe overrides ───────────────────────────────────────────────────
MODEL_OVERRIDES = {
    "patch_size": (1, 50),            # (lead, time) → 12×20=240 tokens (was 600)
    "embed_dim": 384,                 # half of 768
    "encoder_depth": 6,              # half of 12
    "encoder_num_heads": 6,          # half of 12
    "decoder_embed_dim": 256,        # half of 512
    "decoder_depth": 4,              # half of 8
    "decoder_num_heads": 8,          # half of 16
}

BATCH_SIZE = 128
GRAD_ACCUM = 1     # no accumulation needed
DEVICE = "cuda"
SEED = 42
NUM_WORKERS = 0

# ─── Load config & apply overrides ────────────────────────────────────
config = load_config(os.path.join(PROJECT, "configs/production.yaml"))
config["_config_path"] = os.path.join(PROJECT, "configs/production.yaml")
setup_reproducibility(seed=SEED)

config["batch_size"] = BATCH_SIZE
config["num_workers"] = NUM_WORKERS
config["pin_memory"] = False
# Override MAE model config
for k, v in MODEL_OVERRIDES.items():
    config["mae"][k] = v
# Also update the encoder config for final save
config["ecg_encoder_mae"]["patch_size"] = MODEL_OVERRIDES["patch_size"][1]  # single int (temporal dim)
config["ecg_encoder_mae"]["embed_dim"] = MODEL_OVERRIDES["embed_dim"]
config["ecg_encoder_mae"]["depth"] = MODEL_OVERRIDES["encoder_depth"]
config["ecg_encoder_mae"]["num_heads"] = MODEL_OVERRIDES["encoder_num_heads"]
config["ecg_encoder_mae"]["feature_dim"] = MODEL_OVERRIDES["decoder_embed_dim"]

print(f"batch_size={BATCH_SIZE}, grad_accum={GRAD_ACCUM} (effective={BATCH_SIZE*GRAD_ACCUM})")
print(f"MAE model params: {json.dumps(config['mae'], indent=2)}", flush=True)

# ─── Data ─────────────────────────────────────────────────────────────
def _build_pretrain_loader(cfg, transform, shuffle=True, drop_last=True):
    from data.sharded_dataset import ShardedECGDataset
    shard_dir = cfg["pretrain_ecg_train_shards"]
    dataset = ShardedECGDataset(
        shard_dir,
        ecg_key=cfg["ecg_key"],
        signal_length=cfg["signal_length"],
        n_leads=cfg["ecg_input_channels"],
        transform=transform,
        num_samples=cfg.get("num_samples"),
    )
    print(f"Dataset: {len(dataset)} samples from {len(dataset.shard_files)} shards", flush=True)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        drop_last=drop_last,
        worker_init_fn=worker_init_fn,
    )

def _build_val_loader(cfg, transform):
    from data.h5_dataset import H5ECGDataset
    val_path = cfg.get("pretrain_ecg_val")
    if not val_path or not os.path.exists(val_path):
        return None
    dataset = H5ECGDataset(
        val_path,
        ecg_key=cfg["ecg_key"],
        signal_length=cfg["signal_length"],
        n_leads=cfg["ecg_input_channels"],
        transform=transform,
        num_samples=cfg.get("num_samples_val"),
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        drop_last=False,
        worker_init_fn=worker_init_fn,
    )

transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
val_transform = ECGAugmentation(fs=config["fs"], signal_length=config["signal_length"], mode="weak")
loader = _build_pretrain_loader(config, transform, shuffle=True, drop_last=True)
val_loader = _build_val_loader(config, val_transform)

# ─── Model ────────────────────────────────────────────────────────────
gc.collect()
torch.cuda.empty_cache()
mem_before = torch.cuda.memory_allocated() / 1024**3
print(f"GPU before model: {torch.cuda.memory_allocated()/1024**3:.2f}GB allocated, "
      f"{torch.cuda.memory_reserved()/1024**3:.2f}GB reserved", flush=True)

mae = ECGMAE(**config["mae"]).to(DEVICE)
total_params = sum(p.numel() for p in mae.parameters())
trainable_params = sum(p.numel() for p in mae.parameters() if p.requires_grad)
print(f"Model: {total_params/1e6:.1f}M params ({trainable_params/1e6:.1f}M trainable)", flush=True)
mem_after_model = torch.cuda.memory_allocated() / 1024**3
print(f"GPU after model: {mem_after_model:.2f}GB allocated (+{mem_after_model-mem_before:.2f}GB)", flush=True)

# ─── Loss, optimizer, scheduler ──────────────────────────────────────
loss_fn = MAEReconstructionLoss(norm_pix_loss=False)
optimizer = torch.optim.AdamW(mae.parameters(), lr=config["mae_lr"])

from utils.common import get_linear_warmup_cosine_scheduler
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

grad_clip = config.get("gradient_clip", 1.0)
patch_size = tuple(config["mae"]["patch_size"])
use_amp = config.get("use_amp", False)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# ─── Test forward pass (safety check) ─────────────────────────────────
print("Testing forward pass...", flush=True)
try:
    test_batch = next(iter(loader))
    test_x = test_batch[0][:2].to(DEVICE)
    with torch.amp.autocast("cuda", enabled=use_amp):
        pred, mask, _ = mae(test_x)
        test_loss = loss_fn(pred, test_x, mask, patch_size)
    test_loss.backward()
    optimizer.zero_grad()
    del test_batch, test_x, pred, mask, test_loss
    gc.collect()
    torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Forward test OK, GPU peak: {peak:.2f}GB", flush=True)
except Exception as e:
    print(f"Forward test FAILED: {e}", flush=True)
    print("This machine cannot run even batch_size=2. Exiting.", flush=True)
    sys.exit(1)

# ─── Training loop ────────────────────────────────────────────────────
print(f"\n{'='*60}", flush=True)
print(f"Starting MAE training: {config['mae_epochs']} epochs, "
      f"effective batch={BATCH_SIZE*GRAD_ACCUM}", flush=True)
print(f"{'='*60}", flush=True)

history = []
mae.train()
for epoch in range(config["mae_epochs"]):
    total_loss = 0.0
    optimizer.zero_grad()
    pbar = tqdm(loader, desc=f"ECG MAE Epoch {epoch+1}/{config['mae_epochs']}")

    for batch_idx, (v1, _) in enumerate(pbar):
        v1 = v1.to(DEVICE, non_blocking=False)

        with torch.amp.autocast("cuda", enabled=use_amp):
            pred, mask, _ = mae(v1)
            loss = loss_fn(pred, v1, mask, patch_size)

        # Scale loss for gradient accumulation
        loss = loss / GRAD_ACCUM
        scaler.scale(loss).backward()

        if (batch_idx + 1) % GRAD_ACCUM == 0:
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(mae.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * GRAD_ACCUM  # rescale for logging
        pbar.set_postfix(loss=loss.item() * GRAD_ACCUM)

        # Monitor memory every 500 batches
        if batch_idx > 0 and batch_idx % 500 == 0:
            curr_alloc = torch.cuda.memory_allocated() / 1024**3
            curr_resv = torch.cuda.memory_reserved() / 1024**3
            pbar.set_postfix(loss=loss.item() * GRAD_ACCUM, gpu=f"{curr_alloc:.1f}G/{curr_resv:.1f}G")

    # Flush any remaining gradient steps
    if (len(loader)) % GRAD_ACCUM != 0:
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(mae.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

    scheduler.step()
    avg_loss = total_loss / len(loader)

    # Validation
    if val_loader is not None:
        val_loss = evaluate_mae_loss(mae, val_loader, loss_fn, patch_size, DEVICE)
    else:
        val_loss = avg_loss

    is_best = early_stopping(val_loss, mae)
    status = " ★ BEST" if is_best else ""
    gpu_peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"Epoch {epoch+1}: train={avg_loss:.4f}, val={val_loss:.4f}, "
          f"GPU peak={gpu_peak:.2f}GB{status}", flush=True)
    history.append({"epoch": epoch + 1, "train_loss": avg_loss, "val_loss": val_loss})

    if early_stopping.early_stop:
        print(f"Early stopping triggered at epoch {epoch+1}", flush=True)
        break

    # Save epoch checkpoint every 5 epochs (just in case of crash)
    out_dir = config["checkpoint_dir"]
    os.makedirs(out_dir, exist_ok=True)
    if (epoch + 1) % 5 == 0:
        safe_path = os.path.join(out_dir, f"ecg_mae_epoch{epoch+1}_safe.pt")
        torch.save(mae.state_dict(), safe_path)
        print(f"  → Saved safe checkpoint: {safe_path}", flush=True)

# ─── Final save ───────────────────────────────────────────────────────
if early_stopping.best_state is not None:
    early_stopping.restore_best(mae)
    print(f"Restored best MAE (val loss={early_stopping.best_value:.4f})", flush=True)

ckpt_dir = config["checkpoint_dir"]
os.makedirs(ckpt_dir, exist_ok=True)

# Save full MAE
mae_path = os.path.join(ckpt_dir, "ecg_mae.pt")
torch.save(mae.state_dict(), mae_path)
print(f"Saved MAE: {mae_path}", flush=True)

# Extract and save encoder-only
encoder = ECGEncoder(**config["ecg_encoder_mae"]).to(DEVICE)
state = mae.encoder_state_dict()
renamed = {}
for k, v in state.items():
    renamed[k] = v
    if "encoder_blocks" in k:
        renamed[k.replace("encoder_blocks", "encoder_layers")] = v
encoder.load_state_dict(renamed, strict=False)

enc_path = os.path.join(ckpt_dir, "ecg_encoder_mae.pt")
torch.save(encoder.state_dict(), enc_path)
print(f"Saved encoder: {enc_path}", flush=True)

# Save history
from trainers.stage1_pretrain import _save_history
_save_history(config, "stage1b_mae_history.json", history)
print(f"Saved history ({len(history)} epochs)", flush=True)

print("\n✅ MAE Pretraining complete!", flush=True)
print(f"Best val loss: {early_stopping.best_value:.4f}", flush=True)
print(f"Config: {json.dumps(config['mae'], indent=2)}", flush=True)
