# INDRA-IIoT Full Pipeline Launcher (PowerShell)
# Double-click or run: .\run_indra.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  INDRA-IIoT - Full Pipeline Launcher" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# Step 1: Activate virtual environment
Write-Host "[1/4] Activating virtual environment..." -ForegroundColor Yellow
$venvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
if (-not (Test-Path $venvActivate)) {
    Write-Host "ERROR: Virtual environment not found at .venv" -ForegroundColor Red
    Write-Host "       Run: python -m venv .venv && .venv\Scripts\pip install -r requirements.txt" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}
& $venvActivate
Write-Host "    OK - Virtual environment active." -ForegroundColor Green
Write-Host ""

# Step 2: Check/generate synthetic dataset
Write-Host "[2/4] Checking for synthetic dataset..." -ForegroundColor Yellow
$dataPath = Join-Path $ProjectRoot "data\raw\synthetic\synthetic_dataset.parquet"
if (Test-Path $dataPath) {
    $size = (Get-Item $dataPath).Length / 1MB
    Write-Host "    OK - Dataset found ($([math]::Round($size, 1)) MB). Skipping generation." -ForegroundColor Green
} else {
    Write-Host "    Dataset not found. Generating synthetic data (this takes ~2-5 minutes)..." -ForegroundColor Yellow
    python -m src.data.generator.generate `
        --config configs/default.yaml configs/synthetic.yaml `
        --out data/raw/synthetic/
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Data generation failed!" -ForegroundColor Red
        Read-Host "Press Enter to exit"
        exit 1
    }
    Write-Host "    OK - Synthetic dataset generated." -ForegroundColor Green
}
Write-Host ""

# Step 3: Run EDA report
Write-Host "[3/4] Generating EDA report..." -ForegroundColor Yellow
$reportDir = Join-Path $ProjectRoot "reports\eda_synthetic"
New-Item -ItemType Directory -Force -Path $reportDir | Out-Null
python -m scripts.eda_report `
    --data data/raw/synthetic/synthetic_dataset.parquet `
    --events data/raw/synthetic/anomaly_events.csv `
    --out reports/eda_synthetic/
if ($LASTEXITCODE -eq 0) {
    Write-Host "    OK - EDA report saved to reports/eda_synthetic/" -ForegroundColor Green
} else {
    Write-Host "    WARNING: EDA report had issues. Continuing anyway..." -ForegroundColor DarkYellow
}
Write-Host ""

# Step 4: Launch Streamlit dashboard
Write-Host "[4/4] Launching Streamlit dashboard..." -ForegroundColor Yellow
Write-Host "    Dashboard URL: http://localhost:8501" -ForegroundColor Cyan
Write-Host "    Press Ctrl+C to stop the server." -ForegroundColor DarkGray
Write-Host ""

# Open browser automatically
Start-Process "http://localhost:8501"

# Launch streamlit
python -m streamlit run dashboard/app.py --server.port 8501 --server.address localhost
