"""Prediction service. Loads saved artifacts; never trains and never fabricates output."""
from __future__ import annotations

import logging
import threading

import pandas as pd
import sklearn

from app.ml import feature_selection, model_persistence
from app.ml.evaluation import MODEL_DISPLAY
from app.ml.preprocessing import LABEL_NAMES, validate_feature_frame

logger = logging.getLogger(__name__)


class ModelsNotTrainedError(RuntimeError):
    """Model artifacts are missing."""


class PredictionService:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._artifacts: model_persistence.Artifacts | None = None
        self.load_error: str | None = None

    def reload(self) -> bool:
        """(Re)load artifacts from disk. Returns True if models are usable."""
        with self._lock:
            self.load_error = None
            try:
                art = model_persistence.load_artifacts()
            except FileNotFoundError:
                self._artifacts = None
                return False
            except Exception:
                logger.exception("Failed to load model artifacts")
                self._artifacts = None
                self.load_error = "Saved models could not be loaded. Please retrain the models."
                return False
            trained_with = art.metadata.get("sklearn_version")
            if trained_with and trained_with != sklearn.__version__:
                # Pickles are not portable across scikit-learn versions: refuse rather than guess.
                self._artifacts = None
                self.load_error = (
                    f"Saved models were trained with scikit-learn {trained_with} but "
                    f"{sklearn.__version__} is installed. Please retrain the models "
                    "(python backend/train.py)."
                )
                logger.warning(self.load_error)
                return False
            self._artifacts = art
            return True

    @property
    def is_ready(self) -> bool:
        return self._get(raise_error=False) is not None

    def _get(self, raise_error: bool = True):
        with self._lock:
            if self._artifacts is None:
                self.reload()
            if self._artifacts is None and raise_error:
                missing = model_persistence.missing_artifacts()
                detail = f" Missing: {', '.join(missing)}." if missing else ""
                if self.load_error:
                    detail = " " + self.load_error
                raise ModelsNotTrainedError(
                    "Models are not trained yet. Train them first "
                    "(python backend/train.py or the Model Training page)." + detail
                )
            return self._artifacts

    def feature_names(self) -> list[str]:
        return [f["name"] for f in self._get().schema["features"]]

    def allowed_values(self) -> dict[str, list[int]]:
        return {f["name"]: f["allowed_values"] for f in self._get().schema["features"]
                if f["allowed_values"] is not None}

    def predict_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Predict a frame of the 30 original features -> labels from all four models."""
        art = self._get()
        names = self.feature_names()
        X = validate_feature_frame(raw, names, self.allowed_values())
        Xsel = feature_selection.apply_selector(art.selector, X, names)  # same fitted selector
        out = pd.DataFrame(index=range(len(Xsel)))
        for key in MODEL_DISPLAY:
            preds = art.models[key].predict(Xsel)
            out[key] = [LABEL_NAMES[int(p)] for p in preds]
        return out

    def predict_single(self, features: dict) -> dict:
        row = pd.DataFrame([features])
        preds = self.predict_frame(row).iloc[0].to_dict()
        return {"predictions": preds, "final_prediction": preds["hard_voting_ensemble"]}


_service = PredictionService()


def get_service() -> PredictionService:
    return _service
