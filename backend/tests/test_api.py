import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml import training

client = TestClient(app)


def csv_bytes(rows: list[dict]) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode()


def test_health_before_training(empty_workspace):
    r = client.get("/api/health").json()
    assert r["status"] == "success" and r["models_loaded"] is False and r["dataset_available"] is False


def test_dataset_info_missing(empty_workspace):
    r = client.get("/api/dataset/info").json()
    assert r["dataset_available"] is False and "data/raw" in r["expected_location"]


def test_endpoints_before_training(empty_workspace):
    assert client.get("/api/evaluation").status_code == 404
    assert client.post("/api/predict", json={"features": {"a": 1}}).status_code == 409
    assert client.post("/api/train").status_code == 404  # dataset missing -> meaningful error


def test_health_after_training(trained_workspace):
    r = client.get("/api/health").json()
    assert r["models_loaded"] is True and r["missing_artifacts"] == []


def test_dataset_info(trained_workspace):
    r = client.get("/api/dataset/info").json()
    assert r["dataset_available"] and r["n_records"] == 600 and r["n_features"] == 30
    assert len(r["selected_features"]) == 20 and r["models_trained"]
    assert sum(r["class_distribution"].values()) == 600


def test_features_endpoint(trained_workspace):
    r = client.get("/api/features").json()
    assert r["n_original"] == 30 and r["n_selected"] == 20
    assert all(f["description"] is None for f in r["original_features"])  # nothing invented
    assert all(f["allowed_values"] for f in r["original_features"])


def test_evaluation_endpoint(trained_workspace):
    r = client.get("/api/evaluation").json()
    assert [m["key"] for m in r["models"]] == ["decision_tree", "random_forest", "knn", "hard_voting_ensemble"]
    assert r["positive_class"] == "Phishing" and r["n_train"] + r["n_test"] == 600


def test_predict_endpoint(valid_features):
    r = client.post("/api/predict", json={"features": valid_features})
    body = r.json()
    assert r.status_code == 200 and body["final_prediction"] in ("Phishing", "Legitimate")


def test_predict_invalid(valid_features):
    bad = dict(valid_features); bad[next(iter(bad))] = 99
    r = client.post("/api/predict", json={"features": bad})
    assert r.status_code == 422 and r.json()["detail"]["errors"]
    assert client.post("/api/predict", json={}).status_code == 422
    assert client.post("/api/predict", json={"features": {"x": 1}}).status_code == 422


def test_batch_prediction_and_download(valid_features):
    data = csv_bytes([valid_features, {k: -1 for k in valid_features}])
    files = {"file": ("t.csv", data, "text/csv")}
    r = client.post("/api/predict/batch", files=files).json()
    assert r["count"] == 2 and set(r["results"][0]) >= {"record_id", "decision_tree", "knn"}
    d = client.post("/api/predict/batch?download=true", files={"file": ("t.csv", data, "text/csv")})
    assert d.status_code == 200 and "Hard Voting Prediction" in d.text and "Record ID" in d.text


def test_batch_invalid_files(valid_features):
    post = lambda name, content: client.post("/api/predict/batch", files={"file": (name, content, "text/csv")})
    assert post("x.txt", b"a,b").status_code == 400
    assert post("x.csv", b"").status_code == 400
    r = post("x.csv", b"a,b\n1,2\n")
    assert r.status_code == 422 and "Missing required" in r.json()["detail"]["errors"][0]
    bad = dict(valid_features); bad[next(iter(bad))] = 7
    assert post("x.csv", csv_bytes([bad])).status_code == 422


def test_template_download(trained_workspace):
    assert client.get("/api/batch/template").text.startswith("feat_00,")


def test_training_conflict_when_busy(trained_workspace):
    assert training._train_lock.acquire(blocking=False)
    try:
        assert client.post("/api/train").status_code == 409
    finally:
        training._train_lock.release()
    assert client.get("/api/train/status").json()["state"] in ("completed", "idle", "failed")
