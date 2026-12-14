<#
.SYNOPSIS
    One-command setup, verification, training, testing, and dashboard launcher for ToolWearAI (Windows).
.PARAMETER SkipTests
    Skip running pytest (also skips installing dev-only requirements).
.PARAMETER SkipTrain
    Skip feature extraction and LOCO model training.
#>
param(
    [switch]$SkipTests,
    [switch]$SkipTrain
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvDir = Join-Path $RepoRoot "venv"
$VenvPy  = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "[1/6] Creating Python virtual environment in venv\..." -ForegroundColor Cyan
    python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[1/6] Using existing virtual environment in venv\" -ForegroundColor Green
}

Write-Host "[2/6] Installing runtime dependencies from requirements.txt..." -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $VenvPy -m pip install -r (Join-Path $RepoRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$SitePackages = Join-Path $VenvDir "Lib\site-packages"
if (Test-Path $SitePackages) {
    (Join-Path $RepoRoot "src") | Set-Content -Path (Join-Path $SitePackages "toolwear_src.pth") -Encoding ASCII
}

if (-not $SkipTests) {
    $DevReq = Join-Path $RepoRoot "requirements-dev.txt"
    if (Test-Path $DevReq) {
        Write-Host "      Installing dev dependencies from requirements-dev.txt..." -ForegroundColor Cyan
        & $VenvPy -m pip install -r $DevReq
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

$RawDir = Join-Path $RepoRoot "data\raw"
$HasRawData = Test-Path $RawDir

Write-Host "[3/6] Checking PHM2010 raw dataset layout..." -ForegroundColor Cyan
if ($HasRawData) {
    & $VenvPy (Join-Path $RepoRoot "scripts\check_data.py")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Warning "data\raw\ not found; training (if enabled) will use clearly tagged synthetic fallback (Rule R2)."
}

if (-not $SkipTrain) {
    Write-Host "[4/6] Building features and running LOCO training..." -ForegroundColor Cyan
    if ($HasRawData) {
        & $VenvPy (Join-Path $RepoRoot "scripts\build_features.py")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPy (Join-Path $RepoRoot "scripts\run_training.py")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        & $VenvPy (Join-Path $RepoRoot "scripts\build_features.py") --synthetic
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPy (Join-Path $RepoRoot "scripts\run_training.py") --synthetic
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} else {
    Write-Host "[4/6] Skipping feature build and model training (-SkipTrain)." -ForegroundColor Yellow
}

if (-not $SkipTests) {
    Write-Host "[5/6] Running full pytest verification suite..." -ForegroundColor Cyan
    & $VenvPy -m pytest -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "[5/6] Skipping pytest suite (-SkipTests)." -ForegroundColor Yellow
}

Write-Host "[6/6] Launching ToolWearAI Streamlit Dashboard..." -ForegroundColor Cyan
& $VenvPy -m streamlit run (Join-Path $RepoRoot "app\main.py")
exit $LASTEXITCODE
