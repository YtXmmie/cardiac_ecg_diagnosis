# Run evaluation on both strategies, generate reports, and compare.
# This script is part of the locked reproducible pipeline. Do not modify.
$venv = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"

Write-Host "=== Step 1/3: Environment verification ==="
& $venv ..\scripts\verify_environment.py --config configs/production.yaml --output environment_check.json

Write-Host "`n=== Step 2/3: Evaluating Strategy 1 (Contrastive) ==="
& $venv ..\evaluate.py --config configs/production.yaml --checkpoint checkpoints/final_ecg_model_contrastive.pt --split test --report --tsne

Write-Host "`n=== Step 3/3: Evaluating Strategy 2 (MAE) ==="
& $venv ..\evaluate.py --config configs/production.yaml --checkpoint checkpoints/final_ecg_model_mae.pt --split test --report --tsne

Write-Host "`n=== Comparison summary ==="
& $venv ..\scripts\compare_and_report.py --output_dir outputs --split test
