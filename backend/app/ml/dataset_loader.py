"""ARFF dataset loading and validation. Feature names are DISCOVERED from the file."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from scipy.io import arff

from app.config import EXPECTED_N_FEATURES, TARGET_COLUMN, settings

logger = logging.getLogger(__name__)


class DatasetError(Exception):
    """Dataset is unreadable or invalid."""


class DatasetNotFoundError(DatasetError):
    """Dataset file is not at the expected location."""


@dataclass
class LoadedDataset:
    df: pd.DataFrame  # all columns, numeric, original labels (-1/+1 target)
    feature_names: list[str]
    target_column: str
    allowed_values: dict[str, list[int]]  # discovered from the ARFF header


def dataset_exists(path: Path | None = None) -> bool:
    return Path(path or settings.dataset_path).is_file()


def _decode(value):
    return value.decode("utf-8").strip() if isinstance(value, bytes) else value


def load_dataset(path: Path | str | None = None) -> LoadedDataset:
    """Read the ARFF file, decode byte strings and convert values to integers."""
    path = Path(path or settings.dataset_path)
    if not path.is_file():
        raise DatasetNotFoundError(
            f"Dataset not found. Place the file at: {settings.expected_dataset_location} "
            f"(resolved path: {path}). It must be a FILE, not a folder."
        )
    try:
        data, meta = arff.loadarff(str(path))
    except Exception as exc:  # scipy raises several different error types
        logger.exception("Failed to parse ARFF file %s", path)
        raise DatasetError(f"The ARFF file could not be parsed: {exc}") from exc

    raw_names = list(meta.names())
    df = pd.DataFrame(data)
    allowed: dict[str, list[int]] = {}
    for raw in raw_names:
        name = raw.strip()
        df[raw] = pd.to_numeric(df[raw].map(_decode), errors="coerce")
        kind, values = meta[raw]
        if kind == "nominal" and values:
            try:
                allowed[name] = sorted(int(v) for v in values)
            except ValueError:
                pass
    df.columns = [c.strip() for c in df.columns]

    target = df.columns[-1]
    return LoadedDataset(
        df=df,
        feature_names=[c for c in df.columns if c != target],
        target_column=target,
        allowed_values=allowed,
    )


def validate_dataset(ds: LoadedDataset) -> dict:
    """Return a validation report. `valid` is False if training must not proceed."""
    df, errors = ds.df, []
    features = df[ds.feature_names]

    if ds.target_column != TARGET_COLUMN:
        errors.append(f"Last column is '{ds.target_column}', expected '{TARGET_COLUMN}'.")
    if len(ds.feature_names) != EXPECTED_N_FEATURES:
        errors.append(f"Found {len(ds.feature_names)} features, expected {EXPECTED_N_FEATURES}.")

    missing = int(df.isna().sum().sum())
    if missing:
        errors.append(f"{missing} missing/non-numeric value(s) found.")

    invalid = 0
    for name, allowed in ds.allowed_values.items():
        if name in df.columns:
            invalid += int((~df[name].isin(allowed) & df[name].notna()).sum())
    if invalid:
        errors.append(f"{invalid} value(s) outside the ARFF-declared allowed values.")

    target_values = set(df[ds.target_column].dropna().unique().tolist())
    if not target_values <= {-1, 1}:
        errors.append(f"Target contains unexpected values: {sorted(target_values)}.")

    counts = df[ds.target_column].value_counts().to_dict()
    return {
        "valid": not errors,
        "errors": errors,
        "n_records": int(len(df)),
        "n_features": len(ds.feature_names),
        "target_column": ds.target_column,
        "missing_values": missing,
        "duplicate_records": int(df.duplicated().sum()),  # reported, NOT removed
        "feature_duplicate_rows": int(features.duplicated().sum()),
        "invalid_values": invalid,
        "class_distribution": {
            "phishing": int(counts.get(-1, 0)),
            "legitimate": int(counts.get(1, 0)),
        },
    }
