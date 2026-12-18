# Train and evaluate all models using the dataset in data\raw\
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Test-Path "venv\Scripts\python.exe")) { throw "Virtual environment not found. Run scripts\setup.ps1 first." }
& "venv\Scripts\python.exe" backend\train.py
if ($LASTEXITCODE -ne 0) { throw "Training failed (exit code $LASTEXITCODE). See the message above." }
