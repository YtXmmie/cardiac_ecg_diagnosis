"""Quick benchmark for data loading + contrastive training speed."""
import sys
sys.path.insert(0, '/mnt/d/AI_Project/cardiac_ecg_diagnosis')

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()

import time, torch, os
from data.sharded_dataset import ShardedECGDataset
from data.transforms import ECGAugmentation
from torch.utils.data import DataLoader
from models import ECGEncoder, ProjectionHead
from losses import InfoNCELoss

def run_benchmark():
    device = torch.device("cuda")
    transform = ECGAugmentation(fs=500, signal_length=1000, mode="strong")

    # Test NEW uncompressed shards
    dataset = ShardedECGDataset(
        "/home/test/mimic_data/pretrain_ecg_train_shards_nocomp",
        ecg_key="ecg", signal_length=1000, n_leads=12,
        transform=transform, num_samples=2048
    )

    loader = DataLoader(
        dataset, batch_size=64, shuffle=True, num_workers=2,
        pin_memory=True, drop_last=True, persistent_workers=True,
        prefetch_factor=8
    )

    encoder = ECGEncoder(strategy="contrastive", input_channels=12, signal_length=1000,
                          patch_size=20, embed_dim=256, depth=4, num_heads=4, feature_dim=128).to(device)
    proj = ProjectionHead(input_dim=128, hidden_dim=64, output_dim=32).to(device)
    loss_fn = InfoNCELoss(temperature=0.07)
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(proj.parameters()), lr=1e-3)

    print(f"Batches avail: {len(loader)}, GPU: {torch.cuda.get_device_name()}")

    # Warmup
    t0 = time.time()
    for i, (v1, v2) in enumerate(loader):
        v1, v2 = v1.to(device), v2.to(device)
        with torch.amp.autocast('cuda'):
            z1 = proj(encoder(v1))
            z2 = proj(encoder(v2))
            loss = loss_fn(z1, z2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i == 0:
            warmup = time.time() - t0
            print(f"Warmup batch: {warmup:.1f}s")
        if i >= 0:
            break

    # Benchmark remaining batches
    torch.cuda.synchronize()
    t0 = time.time()
    n = 0
    for v1, v2 in loader:
        v1, v2 = v1.to(device), v2.to(device)
        with torch.amp.autocast('cuda'):
            z1 = proj(encoder(v1))
            z2 = proj(encoder(v2))
            loss = loss_fn(z1, z2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        n += 1

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    total_samples = n * 64

    print(f"\n{'='*50}")
    print(f"NEW SHARDS (uncompressed, batch_size=64, workers=2, AMP)")
    print(f"{'='*50}")
    print(f"Steady batches: {n}, Warmup: {warmup:.1f}s")
    print(f"Time: {elapsed:.2f}s for {n} batches")
    print(f"Speed:  {n/elapsed:.1f} it/s  ({elapsed/n*1000:.0f}ms/it)")
    print(f"Throughput: {total_samples/elapsed:.0f} samples/s")
    print(f"GPU mem: {torch.cuda.max_memory_allocated()/1024/1024:.0f}MB alloc / {torch.cuda.memory_reserved()/1024/1024:.0f}MB reserved")
    print()

    # Compare: test OLD compressed shards
    print(f"{'='*50}")
    print(f"OLD SHARDS (LZF compressed, batch_size=32, workers=4)")
    print(f"{'='*50}")
    dataset_old = ShardedECGDataset(
        "/home/test/mimic_data/pretrain_ecg_train_shards",
        ecg_key="ecg", signal_length=1000, n_leads=12,
        transform=transform, num_samples=2048
    )
    loader_old = DataLoader(
        dataset_old, batch_size=32, shuffle=True, num_workers=4,
        pin_memory=True, drop_last=True, persistent_workers=True,
        prefetch_factor=2
    )

    for v1, v2 in loader_old:
        v1, v2 = v1.to(device), v2.to(device)
        with torch.amp.autocast('cuda'):
            z1 = proj(encoder(v1))
            z2 = proj(encoder(v2))
            loss = loss_fn(z1, z2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        break

    torch.cuda.synchronize()
    t0 = time.time()
    n = 0
    for v1, v2 in loader_old:
        v1, v2 = v1.to(device), v2.to(device)
        with torch.amp.autocast('cuda'):
            z1 = proj(encoder(v1))
            z2 = proj(encoder(v2))
            loss = loss_fn(z1, z2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        n += 1

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    total_samples = n * 32
    print(f"Steady batches: {n}")
    print(f"Time: {elapsed:.2f}s for {n} batches")
    print(f"Speed:  {n/elapsed:.1f} it/s  ({elapsed/n*1000:.0f}ms/it)")
    print(f"Throughput: {total_samples/elapsed:.0f} samples/s")

if __name__ == '__main__':
    run_benchmark()
