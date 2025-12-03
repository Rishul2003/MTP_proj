# Setup Script for Semantic Communication Framework
# Run this after activating virtual environment

Write-Host "=" * 80
Write-Host "SEMANTIC COMMUNICATION FRAMEWORK - SETUP SCRIPT"
Write-Host "=" * 80
Write-Host ""

# Check Python version
Write-Host "Checking Python version..."
$pythonVersion = python --version 2>&1
Write-Host "  $pythonVersion"

if ($pythonVersion -match "Python 3\.([8-9]|1[0-9])") {
    Write-Host "  ✅ Python version OK" -ForegroundColor Green
} else {
    Write-Host "  ❌ Python 3.8+ required" -ForegroundColor Red
    exit 1
}

# Check if virtual environment is activated
Write-Host ""
Write-Host "Checking virtual environment..."
if ($env:VIRTUAL_ENV) {
    Write-Host "  ✅ Virtual environment active: $env:VIRTUAL_ENV" -ForegroundColor Green
} else {
    Write-Host "  ⚠️  Virtual environment not detected" -ForegroundColor Yellow
    Write-Host "  Activating virtual environment..."
    .\venv\Scripts\Activate.ps1
}

# Install dependencies
Write-Host ""
Write-Host "Installing dependencies..."
Write-Host "This may take 5-10 minutes..."
pip install -r requirements.txt

if ($LASTEXITCODE -eq 0) {
    Write-Host "  ✅ Dependencies installed successfully" -ForegroundColor Green
} else {
    Write-Host "  ❌ Dependency installation failed" -ForegroundColor Red
    exit 1
}

# Check CUDA availability
Write-Host ""
Write-Host "Checking CUDA availability..."
$cudaCheck = python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Devices: {torch.cuda.device_count()}')" 2>&1
Write-Host "  $cudaCheck"

if ($cudaCheck -match "CUDA: True") {
    Write-Host "  ✅ CUDA available - GPU training enabled" -ForegroundColor Green
} else {
    Write-Host "  ⚠️  CUDA not available - will use CPU (slower)" -ForegroundColor Yellow
}

# Create necessary directories
Write-Host ""
Write-Host "Creating directories..."
$dirs = @("runs", "eval_results", "data", "logs")
foreach ($dir in $dirs) {
    if (!(Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
        Write-Host "  ✅ Created: $dir" -ForegroundColor Green
    } else {
        Write-Host "  ✓ Exists: $dir"
    }
}

# Run smoke test
Write-Host ""
Write-Host "Running smoke test..."
Write-Host "This will verify all components work correctly..."
Write-Host ""
python smoke_test.py

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "=" * 80 -ForegroundColor Green
    Write-Host "✅ SETUP COMPLETE!" -ForegroundColor Green
    Write-Host "=" * 80 -ForegroundColor Green
    Write-Host ""
    Write-Host "Next steps:"
    Write-Host "  1. Quick test:    python train.py --mode rlhlf_jscc --quick"
    Write-Host "  2. Full training: python train.py --mode rlhlf_jscc --epochs 20"
    Write-Host "  3. Evaluation:    python eval.py --checkpoint runs/rlhlf_jscc/best_model.pt --mode rlhlf_jscc"
    Write-Host ""
    Write-Host "Documentation:"
    Write-Host "  - QUICKSTART.md           - Quick start guide"
    Write-Host "  - EXPERIMENTAL_PROTOCOL.md - Detailed commands"
    Write-Host "  - COMPLETION_SUMMARY.md    - Implementation summary"
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "=" * 80 -ForegroundColor Red
    Write-Host "❌ SETUP FAILED" -ForegroundColor Red
    Write-Host "=" * 80 -ForegroundColor Red
    Write-Host ""
    Write-Host "Please check the error messages above and:"
    Write-Host "  1. Ensure all dependencies installed correctly"
    Write-Host "  2. Check Python version (3.8+ required)"
    Write-Host "  3. Verify virtual environment is activated"
    Write-Host ""
    Write-Host "For help, see README.md or QUICKSTART.md"
    Write-Host ""
    exit 1
}
