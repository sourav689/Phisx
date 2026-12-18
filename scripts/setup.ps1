# One-time setup: Python venv + backend deps + frontend deps.  Run from anywhere.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw "Python was not found. Install Python 3.11+ and tick 'Add to PATH'." }
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw "Node.js/npm was not found. Install Node.js 18+ (LTS)." }

if (-not (Test-Path "venv\Scripts\python.exe")) { Write-Host "Creating virtual environment..."; python -m venv venv }
& "venv\Scripts\python.exe" -m pip install --upgrade pip
& "venv\Scripts\python.exe" -m pip install -r backend\requirements.txt

Push-Location frontend
npm install
Pop-Location

$ds = Join-Path $Root "data\raw\Training Dataset.arff"
if (Test-Path $ds -PathType Leaf) { Write-Host "Dataset found: $ds" -ForegroundColor Green }
else { Write-Host "`nNEXT STEP: copy 'Training Dataset.arff' (a FILE) to:`n  $ds" -ForegroundColor Yellow }
Write-Host "`nSetup complete. Next: scripts\train.ps1, then scripts\run.ps1"
