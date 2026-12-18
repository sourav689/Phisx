import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from app.config import settings
from app.ml import dataset_loader as dl, evaluation, feature_selection as fs
from app.ml import model_persistence as mp, preprocessing as pp, training


@pytest.fixture(scope="module")
def prepared(synthetic_arff):
    ds = dl.load_dataset(synthetic_arff)
    X, y = pp.prepare_xy(ds)
    Xtr, Xte, ytr, yte = pp.split_data(X, y)
    sel = fs.fit_selector(Xtr, ytr)
    return (fs.apply_selector(sel, Xtr, ds.feature_names), fs.apply_selector(sel, Xte, ds.feature_names), ytr, yte)


@pytest.fixture(scope="module")
def fitted(prepared):
    Xtr, _, ytr, _ = prepared
    models = training.build_models()
    times = training.fit_models(models, Xtr, ytr)
    return models, times


def test_decision_tree_params_and_training(fitted):
    dt = fitted[0]["decision_tree"]
    assert isinstance(dt, DecisionTreeClassifier) and dt.max_depth == 5 and dt.random_state == 42
    assert hasattr(dt, "tree_")


def test_random_forest_params_and_training(fitted):
    rf = fitted[0]["random_forest"]
    assert isinstance(rf, RandomForestClassifier) and rf.n_estimators == 100 and rf.max_depth == 5
    assert len(rf.estimators_) == 100


def test_knn_pipeline_scaling_and_params(fitted):
    knn = fitted[0]["knn"]
    assert isinstance(knn, Pipeline) and isinstance(knn.named_steps["scaler"], StandardScaler)
    k = knn.named_steps["knn"]
    assert isinstance(k, KNeighborsClassifier) and k.n_neighbors == 5 and k.metric == "minkowski"
    assert hasattr(knn.named_steps["scaler"], "mean_")  # fitted


def test_hard_voting_uses_all_three(fitted, prepared):
    ens = fitted[0]["hard_voting_ensemble"]
    assert isinstance(ens, VotingClassifier) and ens.voting == "hard"
    assert [n for n, _ in ens.estimators] == ["decision_tree", "random_forest", "knn"]
    assert len(ens.estimators_) == 3
    _, Xte, _, _ = prepared
    votes = np.column_stack([e.predict(Xte) for e in ens.estimators_])
    # With 3 binary voters the hard vote is exactly the majority label.
    majority = (votes.sum(axis=1) >= 2).astype(int)
    assert (ens.predict(Xte) == majority).all()


def test_evaluation_uses_actual_predictions_phishing_positive(fitted, prepared):
    _, Xte, _, yte = prepared
    models, times = fitted
    res = evaluation.evaluate_all(models, times, Xte, yte)
    assert [r["key"] for r in res] == list(evaluation.MODEL_DISPLAY)
    for r in res:
        pred = models[r["key"]].predict(Xte)
        assert r["precision"] == pytest.approx(precision_score(yte, pred, pos_label=0))
        assert r["recall"] == pytest.approx(recall_score(yte, pred, pos_label=0))
        assert r["f1_score"] == pytest.approx(f1_score(yte, pred, pos_label=0))
        cm = r["confusion_matrix"]
        assert sum(map(sum, cm["matrix"])) == len(yte)
        assert r["training_time_s"] > 0 and r["prediction_time_s"] >= 0


def test_persistence_roundtrip_identical_predictions(trained_workspace, prepared):
    art = mp.load_artifacts()
    _, Xte, _, _ = prepared
    assert mp.artifacts_exist()
    for key in art.models:
        assert hasattr(art.models[key], "predict")
    # reload twice -> identical predictions
    art2 = mp.load_artifacts()
    for key in art.models:
        assert (art.models[key].predict(Xte) == art2.models[key].predict(Xte)).all()


def test_missing_artifacts_reported(empty_workspace):
    assert not mp.artifacts_exist() and len(mp.missing_artifacts()) == 7
    with pytest.raises(FileNotFoundError):
        mp.load_artifacts()


def test_results_files_written(trained_workspace):
    for f in ("model_comparison.csv", "feature_selection.csv", "confusion_matrices.json",
              "classification_reports.json"):
        assert (settings.results_dir / f).is_file()
    assert (settings.plots_dir / "accuracy_comparison.png").is_file()
    assert (settings.plots_dir / "confusion_matrices.png").is_file()
    assert evaluation.load_results() is not None
