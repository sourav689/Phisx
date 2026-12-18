@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
  echo [ERROR] Python virtual environment not found.
  echo Run:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
  pause & exit /b 1
)
"venv\Scripts\python.exe" -c "import fastapi, uvicorn, sklearn, pandas, scipy, joblib, multipart" 2>nul
if errorlevel 1 (
  echo [ERROR] Backend dependencies are not installed in venv.
  echo Run:  venv\Scripts\python.exe -m pip install -r backend\requirements.txt
  pause & exit /b 1
)
if not exist "frontend\node_modules" (
  echo [ERROR] Frontend dependencies are not installed.
  echo Run:  cd frontend ^&^& npm install
  pause & exit /b 1
)
if not exist "data\raw\Training Dataset.arff" (
  echo [WARNING] Dataset missing. Copy "Training Dataset.arff" to data\raw\
)
if not exist "backend\models\hard_voting_ensemble.joblib" (
  echo [WARNING] Models not trained yet. Run: venv\Scripts\python.exe backend\train.py  ^(or use the Model Training page^)
)

start "PHISH-X Backend" cmd /k "cd /d %~dp0backend && ..\venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000"
start "PHISH-X Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo Backend : http://127.0.0.1:8000
echo Frontend: http://localhost:5173   ^(open this in your browser^)
timeout /t 5 >nul
start http://localhost:5173
