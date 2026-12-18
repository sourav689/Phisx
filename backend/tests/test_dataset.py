import pytest

from app.config import settings
from app.ml import dataset_loader as dl
from conftest import REAL_DATASET, requires_real_dataset


def test_dataset_loading_discovers_schema(synthetic_arff):
    ds = dl.load_dataset(synthetic_arff)
    assert len(ds.feature_names) == 30
    assert ds.target_column == "Result"
    assert ds.df.shape == (600, 31)
    assert ds.feature_names[0] == "feat_00"  # discovered, whitespace stripped
    assert str(ds.df.dtypes.iloc[0]) != "object"  # byte strings converted


def test_schema_validation_passes(synthetic_arff):
    report = dl.validate_dataset(dl.load_dataset(synthetic_arff))
    assert report["valid"] and report["missing_values"] == 0 and report["invalid_values"] == 0


def test_validation_detects_problems(synthetic_arff):
    ds = dl.load_dataset(synthetic_arff)
    ds.df.iloc[0, 0] = 7          # outside allowed values
    ds.df.iloc[1, 1] = float("nan")  # missing
    report = dl.validate_dataset(ds)
    assert not report["valid"]
    assert report["invalid_values"] >= 1 and report["missing_values"] >= 1


def test_wrong_feature_count_is_invalid(synthetic_arff):
    ds = dl.load_dataset(synthetic_arff)
    ds.feature_names = ds.feature_names[:-1]
    assert not dl.validate_dataset(ds)["valid"]


def test_missing_dataset_message(empty_workspace):
    with pytest.raises(dl.DatasetNotFoundError) as e:
        dl.load_dataset()
    assert "data/raw/Training Dataset.arff" in str(e.value)


def test_corrupt_arff(tmp_path):
    bad = tmp_path / "bad.arff"
    bad.write_text("this is not arff")
    with pytest.raises(dl.DatasetError):
        dl.load_dataset(bad)


@requires_real_dataset
def test_real_dataset_schema():
    ds = dl.load_dataset(REAL_DATASET)
    report = dl.validate_dataset(ds)
    assert report["valid"], report["errors"]
    assert report["n_features"] == 30 and report["target_column"] == "Result"
    assert report["n_records"] == 11055
