# Run Stage 1a (ECG contrastive pretraining) with automatic backup after completion.
# Run this in PowerShell and watch the tqdm progress bar.

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

# Unbuffered output so logs update in real time
$env:PYTHONUNBUFFERED = "1"

# Limit OpenBLAS/OMP threads per worker to reduce CPU contention
# (the main training loop runs on GPU; workers should not oversubscribe cores)
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"

Write-Host "Starting Stage 1a ECG contrastive pretraining..."
.venv\Scripts\python.exe train.py --config configs/stage1a_only.yaml --stage pretrain

$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$src = "checkpoints\ecg_encoder_contrastive.pt"
$dst = "checkpoints\ecg_encoder_contrastive_backup_$ts.pt"

if (Test-Path $src) {
    Copy-Item $src $dst
    Write-Host "Training finished. Backup saved to: $dst"
} else {
    Write-Warning "Checkpoint not found at $src"
}
