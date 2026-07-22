# Setup script for Windows
# Run this in PowerShell from the project root directory

Write-Host "=== Setting up environment for cardiac_ecg_diagnosis ==="

# Check Python
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    Write-Error "python not found in PATH. Please install Python 3.10+ first."
    exit 1
}

& python --version

# Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    & python -m venv .venv
} else {
    Write-Host "Virtual environment already exists."
}

# Install dependencies
Write-Host "Installing dependencies..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\pip.exe install -r requirements.txt

# Install GPU version of PyTorch (CUDA 12.6) with pinned versions for reproducibility.
Write-Host "Installing GPU-enabled PyTorch (CUDA 12.6)..."
& .\.venv\Scripts\pip.exe install torch==2.12.1+cu126 torchvision==0.27.1+cu126 --index-url https://download.pytorch.org/whl/cu126

Write-Host "=== Setup complete ==="
Write-Host "Activate with: .venv\Scripts\activate"
