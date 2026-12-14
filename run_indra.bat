@echo off
echo ============================================================
echo   INDRA-IIoT - Full Pipeline Launcher
echo ============================================================
echo.

:: Set working directory to project root
cd /d "%~dp0"

:: Activate virtual environment
echo [1/4] Activating virtual environment...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment.
    echo Make sure .venv exists. Run: python -m venv .venv
    pause
    exit /b 1
)
echo     OK - Virtual environment active.
echo.

:: Check if synthetic dataset exists
echo [2/4] Checking for synthetic dataset...
if exist "data\raw\synthetic\synthetic_dataset.parquet" (
    echo     OK - Synthetic dataset found. Skipping generation.
) else (
    echo     Dataset not found. Generating synthetic data...
    python -m src.data.generator.generate ^
        --config configs/default.yaml configs/synthetic.yaml ^
        --out data/raw/synthetic/
    if errorlevel 1 (
        echo ERROR: Data generation failed!
        pause
        exit /b 1
    )
    echo     OK - Synthetic dataset generated.
)
echo.

:: Run EDA report
echo [3/4] Generating EDA report...
if not exist "reports\eda_synthetic" mkdir "reports\eda_synthetic"
python -m scripts.eda_report ^
    --data data/raw/synthetic/synthetic_dataset.parquet ^
    --events data/raw/synthetic/anomaly_events.csv ^
    --out reports/eda_synthetic/
if errorlevel 1 (
    echo WARNING: EDA report generation had issues, continuing...
) else (
    echo     OK - EDA report saved to reports/eda_synthetic/
)
echo.

:: Launch Streamlit dashboard
echo [4/4] Launching Streamlit dashboard...
echo     Opening at http://localhost:8501
echo     Press Ctrl+C in this window to stop the server.
echo.
start "" http://localhost:8501
python -m streamlit run dashboard/app.py --server.port 8501 --server.address localhost

pause
