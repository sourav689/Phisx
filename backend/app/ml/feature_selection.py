"""Mutual-Information feature selection (SelectKBest, k=20). Fit on TRAIN data only."""
from __future__ import annotations

from functools import partial

import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from app.config import N_SELECTED_FEATURES, RANDOM_STATE


def build_selector(k: int = N_SELECTED_FEATURES) -> SelectKBest:
    # discrete_features=True: every UCI feature is categorical (-1/0/1).
    # random_state fixes the estimator so results are reproducible.
    score_func = partial(mutual_info_classif, discrete_features=True, random_state=RANDOM_STATE)
    return SelectKBest(score_func=score_func, k=k)


def fit_selector(X_train: pd.DataFrame, y_train: pd.Series) -> SelectKBest:
    selector = build_selector()
    selector.fit(X_train, y_train)  # training data only -> no leakage
    return selector


def selected_names(selector: SelectKBest, feature_names: list[str]) -> list[str]:
    mask = selector.get_support()
    return [n for n, keep in zip(feature_names, mask) if keep]


def apply_selector(selector: SelectKBest, X: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Transform with the fitted selector, keeping feature names."""
    names = selected_names(selector, feature_names)
    return pd.DataFrame(selector.transform(X[feature_names]), columns=names, index=X.index)


def selection_table(selector: SelectKBest, feature_names: list[str]) -> pd.DataFrame:
    scores = selector.scores_
    df = pd.DataFrame(
        {"feature": feature_names, "mutual_info_score": scores, "selected": selector.get_support()}
    )
    df["rank"] = df["mutual_info_score"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("rank").reset_index(drop=True)
