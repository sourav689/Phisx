"""Atomic saving / loading of model artifacts."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from app.config import settings

MODEL_FILES = {
    "decision_tree": "decision_tree.joblib",
    "random_forest": "random_forest.joblib",
    "knn": "knn_pipeline.joblib",
    "hard_voting_ensemble": "hard_voting_ensemble.joblib",
}
SELECTOR_FILE = "feature_selector.joblib"
SCHEMA_FILE = "feature_schema.json"
METADATA_FILE = "model_metadata.json"

REQUIRED_FILES = [*MODEL_FILES.values(), SELECTOR_FILE, SCHEMA_FILE, METADATA_FILE]


@dataclass
class Artifacts:
    models: dict[str, Any]
    selector: Any
    schema: dict
    metadata: dict


def missing_artifacts() -> list[str]:
    return [f for f in REQUIRED_FILES if not (settings.models_dir / f).is_file()]


def artifacts_exist() -> bool:
    return not missing_artifacts()


def save_artifacts(models: dict[str, Any], selector: Any, schema: dict, metadata: dict) -> None:
    """Write everything to a temp folder first, then move files into place."""
    models_dir = Path(settings.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp_", dir=models_dir))
    try:
        for key, filename in MODEL_FILES.items():
            joblib.dump(models[key], tmp / filename)
        joblib.dump(selector, tmp / SELECTOR_FILE)
        (tmp / SCHEMA_FILE).write_text(json.dumps(schema, indent=2), encoding="utf-8")
        (tmp / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for f in REQUIRED_FILES:
            os.replace(tmp / f, models_dir / f)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def load_artifacts() -> Artifacts:
    missing = missing_artifacts()
    if missing:
        raise FileNotFoundError(f"Missing model artifact(s): {', '.join(missing)}")
    d = Path(settings.models_dir)
    return Artifacts(
        models={k: joblib.load(d / f) for k, f in MODEL_FILES.items()},
        selector=joblib.load(d / SELECTOR_FILE),
        schema=json.loads((d / SCHEMA_FILE).read_text(encoding="utf-8")),
        metadata=json.loads((d / METADATA_FILE).read_text(encoding="utf-8")),
    )


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
