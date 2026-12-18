"""Target mapping, train/test split and input validation."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from app.config import RANDOM_STATE, TEST_SIZE
from app.ml.dataset_loader import DatasetError, LoadedDataset

# Original -> internal. Phishing is ALWAYS 0 (positive class, pos_label=0).
TARGET_MAPPING = {-1: 0, 1: 1}
LABEL_NAMES = {0: "Phishing", 1: "Legitimate"}
PHISHING, LEGITIMATE = 0, 1


class InputValidationError(ValueError):
    """User-supplied feature data is invalid. `errors` holds readable messages."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def map_target(y: pd.Series) -> pd.Series:
    mapped = y.map(TARGET_MAPPING)
    if mapped.isna().any():
        raise DatasetError("Target contains values other than -1 / +1.")
    return mapped.astype(int)


def prepare_xy(ds: LoadedDataset) -> tuple[pd.DataFrame, pd.Series]:
    X = ds.df[ds.feature_names].astype(int)
    y = map_target(ds.df[ds.target_column])
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    """80/20 stratified split, random_state=42."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def validate_feature_frame(
    df: pd.DataFrame,
    feature_names: list[str],
    allowed_values: dict[str, list[int]],
    max_errors: int = 10,
) -> pd.DataFrame:
    """Check columns/values, reorder to the training order and return integers."""
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise InputValidationError([f"Missing required column(s): {', '.join(missing)}"])
    if df.empty:
        raise InputValidationError(["No records supplied."])

    X = df[feature_names].copy()
    numeric = X.apply(pd.to_numeric, errors="coerce")
    errors: list[str] = []

    bad = numeric.isna()
    for pos, col in zip(*bad.to_numpy().nonzero()):
        errors.append(f"Row {pos + 1}, '{feature_names[col]}': missing or non-numeric value.")
        if len(errors) >= max_errors:
            break
    if not errors:
        for name in feature_names:
            allowed = allowed_values.get(name)
            if allowed is None:
                continue
            invalid = ~numeric[name].isin(allowed)
            for pos in invalid.to_numpy().nonzero()[0][:max_errors]:
                errors.append(
                    f"Row {pos + 1}, '{name}': value {numeric[name].iloc[pos]} "
                    f"not in allowed values {allowed}."
                )
            if len(errors) >= max_errors:
                break
    if errors:
        raise InputValidationError(errors[:max_errors])
    return numeric.astype(int)
