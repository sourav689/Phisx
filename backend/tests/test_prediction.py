import pandas as pd
import pytest

from app.ml.prediction import ModelsNotTrainedError, get_service
from app.ml.preprocessing import InputValidationError


def test_single_prediction(valid_features):
    out = get_service().predict_single(valid_features)
    assert set(out["predictions"]) == {"decision_tree", "random_forest", "knn", "hard_voting_ensemble"}
    assert all(v in ("Phishing", "Legitimate") for v in out["predictions"].values())
    assert out["final_prediction"] == out["predictions"]["hard_voting_ensemble"]


def test_invalid_single_inputs(valid_features):
    svc = get_service()
    bad = dict(valid_features); first = next(iter(bad)); bad[first] = 42
    with pytest.raises(InputValidationError):
        svc.predict_single(bad)
    missing = dict(valid_features); missing.pop(first)
    with pytest.raises(InputValidationError):
        svc.predict_single(missing)


def test_batch_column_order_does_not_matter(valid_features):
    svc = get_service()
    df = pd.DataFrame([valid_features, {k: -1 for k in valid_features}])
    a = svc.predict_frame(df)
    b = svc.predict_frame(df[list(reversed(df.columns))])
    assert a.equals(b) and len(a) == 2


def test_batch_with_invalid_value_rejected(valid_features):
    df = pd.DataFrame([valid_features]); df.iloc[0, 0] = 5
    with pytest.raises(InputValidationError):
        get_service().predict_frame(df)


def test_prediction_without_models(empty_workspace):
    with pytest.raises(ModelsNotTrainedError):
        get_service().predict_single({"a": 1})


def test_version_mismatch_is_reported(trained_workspace, monkeypatch):
    import sklearn
    svc = get_service()
    monkeypatch.setattr(sklearn, "__version__", "0.0.1")
    try:
        assert svc.reload() is False
        assert "retrain" in svc.load_error.lower()
        with pytest.raises(ModelsNotTrainedError):
            svc.predict_single({"a": 1})
    finally:
        monkeypatch.undo()
        assert svc.reload() is True
