# PHISH-X — Ensemble Machine Learning Based Phishing Detection System

An end-to-end academic project: **Decision Tree + Random Forest + KNN → Hard Voting Ensemble**, with
Mutual-Information feature selection (30 → 20 features), a **FastAPI** backend and a **React + TypeScript +
Vite + Tailwind** frontend.

> **What the model accepts:** the 30 *pre-extracted* features of the UCI Phishing Websites dataset — **not a raw URL**.
> Raw-URL feature extraction is **not implemented** (several features need DNS/WHOIS/traffic/reputation data, and no
> values are guessed). The UI offers *Feature-Based Prediction* and *CSV Batch Prediction* only.

## Requirements (Windows)
* Python 3.11+ (tick "Add Python to PATH")
* Node.js 18+ (LTS)
* The UCI file `Training Dataset.arff`

## 1. Place the dataset
Copy the **file** (not a folder) to:

```
PHISH-X/data/raw/Training Dataset.arff
```

## 2. First-time setup (PowerShell, inside the PHISH-X folder)
```powershell
cd PHISH-X
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
cd frontend
npm install
cd ..
```
(or run `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`)

## 3. Train the models (separate step; never done automatically at startup)
```powershell
python backend/train.py
```
This validates the dataset, splits 80/20 (stratified, `random_state=42`), selects 20 features, trains all four
models, evaluates them, saves artifacts to `backend/models/` and results/plots to `backend/results/`, and prints a
summary. You can also click **Train Models** on the *Model Training* page.

> The ZIP may contain artifacts/results produced in the author's environment. They are only loaded if your installed
> scikit-learn version is identical to the one that trained them; otherwise the app tells you to retrain. Always
> run step 3 to get results from *your* machine.

## 4. Start the backend
```powershell
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
## 5. Start the frontend (second terminal)
```powershell
cd frontend
npm run dev
```
Open **http://localhost:5173**. (Shortcut: `run_project.bat` checks the environment and starts both.)
If the backend URL differs, copy `frontend/.env.example` to `frontend/.env` and edit `VITE_API_BASE_URL`.

## 6. Run the automated tests
```powershell
cd backend
pytest -v
```
Unit tests use a synthetic 30-feature ARFF in a temp folder. Tests marked for the real dataset run only if
`data/raw/Training Dataset.arff` exists, otherwise they are skipped.

## Methodology (as implemented)
| Step | Implementation |
|---|---|
| Target mapping | −1 → 0 (Phishing), +1 → 1 (Legitimate); evaluation uses `pos_label=0` |
| Split | 80/20, stratified, `random_state=42` |
| Feature selection | `SelectKBest(mutual_info_classif, k=20)` fitted on the training split only |
| Decision Tree | `max_depth=5, random_state=42` |
| Random Forest | `n_estimators=100, max_depth=5, random_state=42` |
| KNN | `Pipeline(StandardScaler → KNeighborsClassifier(n_neighbors=5, metric="minkowski"))` |
| Ensemble | `VotingClassifier(voting="hard")` over all three |
| Metrics | accuracy, precision, recall, F1 (Phishing positive), confusion matrix, training & prediction time |

**Documented technical choices (parameters beyond those you specified):**
* `mutual_info_classif` is called with `discrete_features=True` (all UCI features are categorical) and
  `random_state=42` so the selection is reproducible.
* Duplicate rows (the UCI file contains many) are **reported but not removed**, per the specified workflow. Because
  identical rows can fall in both train and test splits, measured performance may be optimistic.
* Prediction time is the time to predict the whole test set once.

## API
`GET /api/health` · `GET /api/dataset/info` · `GET /api/features` · `POST /api/train` · `GET /api/train/status` ·
`GET /api/evaluation` · `POST /api/predict` · `POST /api/predict/batch` (`?download=true` returns CSV) ·
`GET /api/batch/template`. Interactive docs: http://127.0.0.1:8000/docs

## Project layout
```
PHISH-X/
├── data/raw/                 <- put Training Dataset.arff here
├── backend/
│   ├── app/{main,config}.py, api/routes.py, schemas/
│   ├── app/ml/               dataset_loader, preprocessing, feature_selection, training,
│   │                         evaluation, prediction, model_persistence
│   ├── models/  results/  tests/  train.py  requirements.txt
├── frontend/                 React + TS + Vite + Tailwind (src/pages, components, services, hooks, types)
├── scripts/                  setup.ps1  train.ps1  run.ps1
└── run_project.bat
```

## Limitations
* Feature-based classification only; no raw-URL analysis. The system does not detect every phishing site.
* The ARFF file has no feature descriptions, so none are displayed (nothing is invented).
* Hard voting yields labels only — no confidence scores.
* Results describe this dataset and split only.
