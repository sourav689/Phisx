"""Training workflow: validate -> preprocess -> split -> select -> train -> evaluate -> save."""
from __future__ import annotations

import logging
import platform
import threading
import time
from datetime import datetime, timezone

import sklearn
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from app.config import (EXPECTED_N_FEATURES, N_SELECTED_FEATURES, RANDOM_STATE, TEST_SIZE,
                        settings)
from app.ml import dataset_loader, evaluation, feature_selection, model_persistence, preprocessing

logger = logging.getLogger(__name__)

_train_lock = threading.Lock()
_status_lock = threading.Lock()
_status: dict = {"state": "idle", "stage": None, "message": "No training run yet.",
                 "started_at": None, "finished_at": None, "error": None}


class TrainingBusyError(RuntimeError):
    """A training run is already in progress."""


def get_status() -> dict:
    with _status_lock:
        return dict(_status)


def _set_status(**kw) -> None:
    with _status_lock:
        _status.update(kw)


def build_models() -> dict:
    """The three classifiers + hard-voting ensemble with the dissertation parameters."""
    dt = DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE)
    knn = Pipeline([
        ("scaler", StandardScaler()),  # fitted on training data only (inside the pipeline)
        ("knn", KNeighborsClassifier(n_neighbors=5, metric="minkowski")),
    ])
    ensemble = VotingClassifier(
        estimators=[("decision_tree", dt), ("random_forest", rf), ("knn", knn)], voting="hard"
    )
    return {"decision_tree": dt, "random_forest": rf, "knn": knn, "hard_voting_ensemble": ensemble}


def fit_models(models: dict, X_train, y_train) -> dict[str, float]:
    """Fit every model, returning real wall-clock training times (seconds)."""
    times: dict[str, float] = {}
    for key, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        times[key] = time.perf_counter() - start
    return times


def build_schema(ds, selected: list[str], selection_df) -> dict:
    scores = dict(zip(selection_df["feature"], selection_df["mutual_info_score"]))
    return {
        "target_column": ds.target_column,
        "features": [
            {
                "name": n,
                "allowed_values": ds.allowed_values.get(n),
                "selected": n in selected,
                "mutual_info_score": float(scores[n]),
                # The ARFF file contains no feature descriptions; none are invented.
                "description": None,
            }
            for n in ds.feature_names
        ],
    }


def run_training() -> dict:
    """Run the full workflow. Raises TrainingBusyError if one is already running."""
    if not _train_lock.acquire(blocking=False):
        raise TrainingBusyError("A training run is already in progress. Please wait.")
    started = datetime.now(timezone.utc).isoformat()
    _set_status(state="running", stage="Loading dataset", message="Training started.",
                started_at=started, finished_at=None, error=None)
    try:
        t0 = time.perf_counter()
        ds = dataset_loader.load_dataset()
        _set_status(stage="Validating dataset")
        report = dataset_loader.validate_dataset(ds)
        if not report["valid"]:
            raise dataset_loader.DatasetError("Dataset validation failed: " + " ".join(report["errors"]))

        _set_status(stage="Preprocessing and splitting (80/20, stratified)")
        X, y = preprocessing.prepare_xy(ds)
        X_train, X_test, y_train, y_test = preprocessing.split_data(X, y)

        _set_status(stage=f"Selecting {N_SELECTED_FEATURES} features (Mutual Information)")
        selector = feature_selection.fit_selector(X_train, y_train)
        selected = feature_selection.selected_names(selector, ds.feature_names)
        selection_df = feature_selection.selection_table(selector, ds.feature_names)
        Xtr = feature_selection.apply_selector(selector, X_train, ds.feature_names)
        Xte = feature_selection.apply_selector(selector, X_test, ds.feature_names)

        _set_status(stage="Training Decision Tree, Random Forest, KNN and Hard Voting Ensemble")
        models = build_models()
        times = fit_models(models, Xtr, y_train)

        _set_status(stage="Evaluating models on the test set")
        results = evaluation.evaluate_all(models, times, Xte, y_test)

        _set_status(stage="Saving artifacts and results")
        schema = build_schema(ds, selected, selection_df)
        metadata = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset_file": settings.dataset_path.name,
            "n_records": int(len(X)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_original_features": len(ds.feature_names),
            "n_selected_features": len(selected),
            "selected_features": selected,
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "positive_class": "Phishing",
            "target_mapping": {"-1": "Phishing (0)", "1": "Legitimate (1)"},
            "model_keys": list(models),
            "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
        }
        model_persistence.save_artifacts(models, selector, schema, metadata)
        evaluation.save_results(results, selection_df)

        total = time.perf_counter() - t0
        _set_status(state="completed", stage="Done", message="Training completed.",
                    finished_at=datetime.now(timezone.utc).isoformat())
        assert EXPECTED_N_FEATURES == len(ds.feature_names)
        return {
            "validation": report,
            "metadata": metadata,
            "results": results,
            "total_seconds": total,
        }
    except Exception as exc:
        if isinstance(exc, dataset_loader.DatasetError):
            logger.warning("Training stopped: %s", exc)  # expected condition, no traceback
        else:
            logger.exception("Training failed")
        _set_status(state="failed", message="Training failed.", error=str(exc),
                    finished_at=datetime.now(timezone.utc).isoformat())
        raise
    finally:
        _train_lock.release()
