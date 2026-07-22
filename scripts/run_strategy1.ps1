# Strategy 1: CroMoTEX-style contrastive pretraining
# This script is part of the locked reproducible pipeline. Do not modify.
$venv = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
& $venv ..\scripts\verify_environment.py --config configs/production.yaml --output environment_check.json
& $venv ..\train.py --config configs/production.yaml --ecg_strategy contrastive --stage all --seed 42
