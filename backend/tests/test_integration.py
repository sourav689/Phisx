"""End-to-end: train through the API, then predict, evaluate and reload."""
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.ml.prediction import get_service
from conftest import REAL_DATASET, requires_real_dataset


def test_end_to_end_synthetic(tmp_path, monkeypatch, synthetic_arff):
    monkeypatch.setattr(settings, "dataset_path", synthetic_arff)
    monkeypatch.setattr(settings, "models_dir", tmp_path / "m")
    monkeypatch.setattr(settings, "results_dir", tmp_path / "r")
    get_service()._artifacts = None
    c = TestClient(app)
    r = c.post("/api/train")
    assert r.status_code == 200 and len(r.json()["models"]) == 4 and r.json()["n_selected_features"] == 20
    feats = {f["name"]: f["allowed_values"][0] for f in c.get("/api/features").json()["original_features"]}
    before = c.post("/api/predict", json={"features": feats}).json()
    assert get_service().reload()  # reload from disk
    after = c.post("/api/predict", json={"features": feats}).json()
    assert before == after  # predictions identical after model reload
    assert c.get("/api/evaluation").status_code == 200
    get_service()._artifacts = None


@requires_real_dataset
def test_end_to_end_real_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "dataset_path", REAL_DATASET)
    monkeypatch.setattr(settings, "models_dir", tmp_path / "m")
    monkeypatch.setattr(settings, "results_dir", tmp_path / "r")
    get_service()._artifacts = None
    c = TestClient(app)
    r = c.post("/api/train").json()
    assert r["n_records"] == 11055 and r["n_train"] == 8844 and r["n_test"] == 2211
    assert r["n_original_features"] == 30 and len(r["selected_features"]) == 20
    for m in r["results"]:  # sanity floor only; metrics themselves are never hardcoded
        assert m["accuracy"] > 0.85
    get_service()._artifacts = None
