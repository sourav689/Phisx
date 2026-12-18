"""HTTP layer only. All ML logic lives in app.ml.*"""
from __future__ import annotations

import io
import logging

import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from app.config import MAX_BATCH_ROWS, MAX_UPLOAD_MB, settings
from app.ml import dataset_loader, evaluation, model_persistence, training
from app.ml.evaluation import MODEL_DISPLAY
from app.ml.preprocessing import InputValidationError
from app.ml.prediction import ModelsNotTrainedError, get_service
from app.schemas.prediction_schema import PredictionRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def _err(status: int, message: str, errors: list[str] | None = None) -> HTTPException:
    return HTTPException(status_code=status, detail={"message": message, "errors": errors or []})


def _metadata() -> dict | None:
    return model_persistence.read_json(settings.models_dir / model_persistence.METADATA_FILE)


# ---------------------------------------------------------------- health
@router.get("/health")
def health():
    ready = get_service().is_ready
    return {
        "status": "success",
        "message": "PHISH-X backend is running",
        "models_loaded": ready,
        "dataset_available": dataset_loader.dataset_exists(),
        "missing_artifacts": [] if ready else model_persistence.missing_artifacts(),
        "load_error": None if ready else get_service().load_error,
    }


# ---------------------------------------------------------------- dataset info
@router.get("/dataset/info")
def dataset_info():
    meta = _metadata() if model_persistence.artifacts_exist() else None
    base = {
        "status": "success",
        "filename": settings.dataset_path.name,
        "expected_location": settings.expected_dataset_location,
        "models_trained": meta is not None,
        "selected_features": meta["selected_features"] if meta else [],
        "training_status": training.get_status(),
    }
    if not dataset_loader.dataset_exists():
        return {**base, "dataset_available": False,
                "message": f"Dataset not found. Place 'Training Dataset.arff' at {settings.expected_dataset_location}"}
    try:
        ds = dataset_loader.load_dataset()
        report = dataset_loader.validate_dataset(ds)
    except dataset_loader.DatasetError as exc:
        return {**base, "dataset_available": True, "valid": False, "message": str(exc),
                "validation_errors": [str(exc)]}
    return {**base, "dataset_available": True, "valid": report["valid"],
            "validation_errors": report["errors"], "n_records": report["n_records"],
            "n_features": report["n_features"], "target_column": report["target_column"],
            "class_distribution": report["class_distribution"],
            "missing_values": report["missing_values"],
            "duplicate_records": report["duplicate_records"],
            "invalid_values": report["invalid_values"], "feature_names": ds.feature_names}


# ---------------------------------------------------------------- features
@router.get("/features")
def features():
    """Feature schema: from the trained schema if available, else from the ARFF header."""
    schema = model_persistence.read_json(settings.models_dir / model_persistence.SCHEMA_FILE)
    if schema is None:
        try:
            ds = dataset_loader.load_dataset()
        except dataset_loader.DatasetNotFoundError as exc:
            raise _err(404, str(exc))
        except dataset_loader.DatasetError as exc:
            raise _err(422, str(exc))
        feats = [{"name": n, "allowed_values": ds.allowed_values.get(n), "selected": None,
                  "mutual_info_score": None, "description": None} for n in ds.feature_names]
    else:
        feats = schema["features"]
    selected = [f["name"] for f in feats if f["selected"]]
    return {"status": "success", "n_original": len(feats), "n_selected": len(selected),
            "models_trained": schema is not None, "original_features": feats,
            "selected_features": selected,
            "note": "The ARFF dataset file does not include feature descriptions, so none are shown."}


# ---------------------------------------------------------------- training
@router.post("/train")
def train():
    try:
        out = training.run_training()
    except training.TrainingBusyError as exc:
        raise _err(409, str(exc))
    except dataset_loader.DatasetNotFoundError as exc:
        raise _err(404, str(exc))
    except dataset_loader.DatasetError as exc:
        raise _err(422, str(exc))
    except Exception:
        logger.exception("Unexpected training error")
        raise _err(500, "Training failed due to an internal error. See the backend log.")
    get_service().reload()
    m = out["metadata"]
    return {
        "status": "success", "message": "All four models were trained and evaluated.",
        "n_records": m["n_records"], "n_train": m["n_train"], "n_test": m["n_test"],
        "n_original_features": m["n_original_features"],
        "n_selected_features": m["n_selected_features"],
        "selected_features": m["selected_features"],
        "models": [{"key": r["key"], "name": r["model"]} for r in out["results"]],
        "results": [{k: v for k, v in r.items() if k != "classification_report"} for r in out["results"]],
        "total_seconds": out["total_seconds"], "trained_at": m["trained_at"],
    }


@router.get("/train/status")
def train_status():
    return {"status": "success", **training.get_status()}


# ---------------------------------------------------------------- evaluation
@router.get("/evaluation")
def evaluation_results():
    meta = _metadata()
    results = evaluation.load_results()
    if meta is None or results is None:
        raise _err(404, "Models not trained yet. Please train the models first.")
    return {"status": "success", "trained_at": meta["trained_at"], "n_train": meta["n_train"],
            "n_test": meta["n_test"], "positive_class": meta["positive_class"],
            "n_selected_features": meta["n_selected_features"], "models": results}


# ---------------------------------------------------------------- prediction
@router.post("/predict")
def predict(req: PredictionRequest):
    try:
        out = get_service().predict_single(req.features)
    except ModelsNotTrainedError as exc:
        raise _err(409, str(exc))
    except InputValidationError as exc:
        raise _err(422, "Invalid feature input.", exc.errors)
    except Exception:
        logger.exception("Prediction failed")
        raise _err(500, "Prediction failed due to an internal error.")
    return {"status": "success", **out}


def _read_csv(content: bytes) -> pd.DataFrame:
    if not content:
        raise _err(400, "The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise _err(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    try:
        df = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        raise _err(400, "The CSV file has no data.")
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise _err(400, "The file could not be parsed as a UTF-8 CSV.")
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) > MAX_BATCH_ROWS:
        raise _err(413, f"CSV has more than {MAX_BATCH_ROWS} rows.")
    return df


@router.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...), download: bool = False):
    if not (file.filename or "").lower().endswith(".csv"):
        raise _err(400, "Please upload a .csv file.")
    df = _read_csv(await file.read())
    try:
        preds = await run_in_threadpool(get_service().predict_frame, df)
    except ModelsNotTrainedError as exc:
        raise _err(409, str(exc))
    except InputValidationError as exc:
        raise _err(422, "The CSV is invalid.", exc.errors)
    except Exception:
        logger.exception("Batch prediction failed")
        raise _err(500, "Batch prediction failed due to an internal error.")

    id_col = next((c for c in df.columns if c.lower() in ("record_id", "id")), None)
    ids = df[id_col].tolist() if id_col else list(range(1, len(df) + 1))
    preds.insert(0, "record_id", ids)

    if download:
        pretty = preds.rename(columns={"record_id": "Record ID",
                                       "decision_tree": "Decision Tree Prediction",
                                       "random_forest": "Random Forest Prediction",
                                       "knn": "KNN Prediction",
                                       "hard_voting_ensemble": "Hard Voting Prediction"})
        return Response(pretty.to_csv(index=False), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="phishx_predictions.csv"'})

    n_phish = int((preds["hard_voting_ensemble"] == "Phishing").sum())
    return {"status": "success", "count": len(preds),
            "phishing_count": n_phish, "legitimate_count": len(preds) - n_phish,
            "ignored_columns": [c for c in df.columns if c not in get_service().feature_names()],
            "results": preds.to_dict(orient="records")}


@router.get("/batch/template")
def batch_template():
    try:
        names = get_service().feature_names()
    except ModelsNotTrainedError:
        schema = features()
        names = [f["name"] for f in schema["original_features"]]
    return Response(",".join(names) + "\n", media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="phishx_template.csv"'})
