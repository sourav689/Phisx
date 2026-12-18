import numpy as np
import pandas as pd
import pytest

from app.ml import dataset_loader as dl
from app.ml import feature_selection as fs
from app.ml import preprocessing as pp


@pytest.fixture()
def xy(synthetic_arff):
    ds = dl.load_dataset(synthetic_arff)
    X, y = pp.prepare_xy(ds)
    return ds, X, y


def test_target_mapping(xy):
    ds, X, y = xy
    assert set(y.unique()) == {0, 1}
    raw = ds.df[ds.target_column]
    assert (y[raw == -1] == 0).all() and (y[raw == 1] == 1).all()  # -1 -> Phishing(0)
    assert pp.LABEL_NAMES == {0: "Phishing", 1: "Legitimate"}


def test_invalid_target_rejected():
    with pytest.raises(dl.DatasetError):
        pp.map_target(pd.Series([-1, 1, 5]))


def test_split_is_stratified_reproducible(xy):
    _, X, y = xy
    a = pp.split_data(X, y)
    b = pp.split_data(X, y)
    assert len(a[0]) == 480 and len(a[1]) == 120
    assert a[0].index.equals(b[0].index)
    assert abs(a[2].mean() - a[3].mean()) < 0.02
    assert set(a[0].index).isdisjoint(a[1].index)


def test_missing_values_rejected(xy):
    ds, X, _ = xy
    bad = X.astype(float).copy()
    bad.iloc[2, 3] = np.nan
    with pytest.raises(pp.InputValidationError) as e:
        pp.validate_feature_frame(bad, ds.feature_names, ds.allowed_values)
    assert "Row 3" in e.value.errors[0]


def test_invalid_value_and_missing_column(xy):
    ds, X, _ = xy
    bad = X.copy(); bad.iloc[0, 0] = 9
    with pytest.raises(pp.InputValidationError):
        pp.validate_feature_frame(bad, ds.feature_names, ds.allowed_values)
    with pytest.raises(pp.InputValidationError) as e:
        pp.validate_feature_frame(X.drop(columns=[ds.feature_names[0]]), ds.feature_names, ds.allowed_values)
    assert "Missing required" in e.value.errors[0]


def test_column_order_is_normalised(xy):
    ds, X, _ = xy
    shuffled = X[list(reversed(ds.feature_names))]
    out = pp.validate_feature_frame(shuffled, ds.feature_names, ds.allowed_values)
    assert list(out.columns) == ds.feature_names


def test_feature_selection_exactly_20(xy):
    ds, X, y = xy
    Xtr, Xte, ytr, _ = pp.split_data(X, y)
    sel = fs.fit_selector(Xtr, ytr)
    names = fs.selected_names(sel, ds.feature_names)
    assert len(names) == 20 and set(names) <= set(ds.feature_names)
    out = fs.apply_selector(sel, Xte, ds.feature_names)
    assert out.shape == (len(Xte), 20) and list(out.columns) == names
    table = fs.selection_table(sel, ds.feature_names)
    assert len(table) == 30 and table["selected"].sum() == 20
    # reproducible
    sel2 = fs.fit_selector(Xtr, ytr)
    assert fs.selected_names(sel2, ds.feature_names) == names
