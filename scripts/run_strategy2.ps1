# Strategy 2: ECCL-style MAE pretraining
# This script is part of the locked reproducible pipeline. Do not modify.
$venv = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
& $venv ..\scripts\verify_environment.py --config configs/production.yaml --output environment_check.json
& $venv ..\train.py --config configs/production.yaml --ecg_strategy mae --stage all --seed 42
