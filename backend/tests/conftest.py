"""Shared fixtures. Unit tests use a SYNTHETIC 30-feature ARFF in a temp dir; the real
UCI dataset (if present in data/raw) is used only by tests marked `real_dataset`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import DATASET_FILENAME, PROJECT_ROOT, settings  # noqa: E402
from app.ml import training  # noqa: E402
from app.ml.prediction import get_service  # noqa: E402

REAL_DATASET = PROJECT_ROOT / "data" / "raw" / DATASET_FILENAME
requires_real_dataset = pytest.mark.skipif(
    not REAL_DATASET.is_file(), reason=f"Real dataset not found at {REAL_DATASET}"
)


def write_synthetic_arff(path: Path, n: int = 600, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    ternary = set(range(0, 30, 3))
    cols, names = [], [f"feat_{i:02d}" for i in range(30)]
    for i in range(30):
        cols.append(rng.choice([-1, 0, 1] if i in ternary else [-1, 1], size=n))
    X = np.column_stack(cols)
    y = np.where(X[:, :8].sum(axis=1) + rng.normal(0, 1, n) > 0, 1, -1)
    lines = ["@relation synthetic", ""]
    for i, name in enumerate(names):
        lines.append(f"@attribute {name}  {{ -1,0,1 }}" if i in ternary else f"@attribute {name} {{ -1,1 }}")
    lines += ["@attribute Result  { -1,1 }", "", "@data"]
    lines += [",".join(map(str, [*row, t])) for row, t in zip(X, y)]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")


@pytest.fixture(scope="session")
def synthetic_arff(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("data") / "Training Dataset.arff"
    write_synthetic_arff(p)
    return p


@pytest.fixture(scope="session")
def trained_workspace(tmp_path_factory, synthetic_arff):
    """Train once on synthetic data inside temp dirs; patch settings for the session."""
    root = tmp_path_factory.mktemp("workspace")
    mp = pytest.MonkeyPatch()
    mp.setattr(settings, "dataset_path", synthetic_arff)
    mp.setattr(settings, "models_dir", root / "models")
    mp.setattr(settings, "results_dir", root / "results")
    out = training.run_training()
    get_service().reload()
    yield {"root": root, "output": out}
    mp.undo()
    get_service().reload()


@pytest.fixture()
def empty_workspace(tmp_path, monkeypatch):
    """No dataset, no models."""
    monkeypatch.setattr(settings, "dataset_path", tmp_path / "missing" / "Training Dataset.arff")
    monkeypatch.setattr(settings, "models_dir", tmp_path / "models")
    monkeypatch.setattr(settings, "results_dir", tmp_path / "results")
    get_service()._artifacts = None
    yield tmp_path
    get_service()._artifacts = None


@pytest.fixture()
def valid_features(trained_workspace) -> dict:
    import json
    schema = json.loads((settings.models_dir / "feature_schema.json").read_text())
    return {f["name"]: f["allowed_values"][-1] for f in schema["features"]}
