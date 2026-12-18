# Start backend and frontend in two new windows.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Virtual environment not found. Run scripts\setup.ps1 first." }
if (-not (Test-Path (Join-Path $Root "frontend\node_modules"))) { throw "Frontend dependencies missing. Run scripts\setup.ps1 first." }

Start-Process powershell -ArgumentList "-NoExit","-Command","Set-Location '$Root\backend'; & '$Py' -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit","-Command","Set-Location '$Root\frontend'; npm run dev"
Write-Host "Backend:  http://127.0.0.1:8000  (API docs: /docs)"
Write-Host "Frontend: http://localhost:5173" -ForegroundColor Green
