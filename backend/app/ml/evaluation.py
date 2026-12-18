"""Model evaluation (Phishing = positive class, pos_label=0), result files and plots."""
from __future__ import annotations

import json
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from app.config import settings  # noqa: E402
from app.ml.preprocessing import LABEL_NAMES, PHISHING  # noqa: E402

MODEL_DISPLAY = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "hard_voting_ensemble": "Hard Voting Ensemble",
}
CLASS_NAMES = [LABEL_NAMES[0], LABEL_NAMES[1]]


def evaluate_model(key: str, model: Any, X_test, y_test, training_time_s: float) -> dict:
    """Evaluate on the held-out test set using real predictions."""
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    prediction_time = time.perf_counter() - start

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    # rows = actual [Phishing, Legitimate], columns = predicted
    tp, fn, fp, tn = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    report = classification_report(
        y_test, y_pred, labels=[0, 1], target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    return {
        "key": key,
        "model": MODEL_DISPLAY[key],
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=PHISHING, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=PHISHING, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, pos_label=PHISHING, zero_division=0)),
        "training_time_s": float(training_time_s),
        "prediction_time_s": float(prediction_time),
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "matrix": cm.tolist(),
            "true_positive_phishing": tp,
            "false_negative_phishing": fn,
            "false_positive_phishing": fp,
            "true_negative_legitimate": tn,
        },
        "classification_report": report,
    }


def evaluate_all(models: dict, times: dict, X_test, y_test) -> list[dict]:
    return [evaluate_model(k, models[k], X_test, y_test, times[k]) for k in MODEL_DISPLAY]


def save_results(results: list[dict], selection_df: pd.DataFrame) -> None:
    out = settings.results_dir
    out.mkdir(parents=True, exist_ok=True)
    cols = ["key", "model", "accuracy", "precision", "recall", "f1_score",
            "training_time_s", "prediction_time_s"]
    pd.DataFrame(results)[cols].to_csv(out / "model_comparison.csv", index=False)
    selection_df.to_csv(out / "feature_selection.csv", index=False)
    (out / "confusion_matrices.json").write_text(
        json.dumps({r["key"]: r["confusion_matrix"] for r in results}, indent=2), encoding="utf-8")
    (out / "classification_reports.json").write_text(
        json.dumps({r["key"]: r["classification_report"] for r in results}, indent=2), encoding="utf-8")
    make_plots(results, selection_df)


def load_results() -> list[dict] | None:
    """Rebuild the per-model result list from the saved files (None if absent)."""
    out = settings.results_dir
    paths = [out / n for n in ("model_comparison.csv", "confusion_matrices.json",
                               "classification_reports.json")]
    if not all(p.is_file() for p in paths):
        return None
    comparison = pd.read_csv(paths[0]).to_dict(orient="records")
    cms = json.loads(paths[1].read_text(encoding="utf-8"))
    reports = json.loads(paths[2].read_text(encoding="utf-8"))
    for row in comparison:
        row["confusion_matrix"] = cms[row["key"]]
        row["classification_report"] = reports[row["key"]]
    return comparison


def make_plots(results: list[dict], selection_df: pd.DataFrame) -> None:
    plots = settings.plots_dir
    plots.mkdir(parents=True, exist_ok=True)
    names = [r["model"] for r in results]
    specs = [("accuracy", "Accuracy"), ("precision", "Precision (Phishing)"),
             ("recall", "Recall (Phishing)"), ("f1_score", "F1-score (Phishing)"),
             ("training_time_s", "Training time (s)"), ("prediction_time_s", "Prediction time (s)")]
    for field, title in specs:
        fig, ax = plt.subplots(figsize=(7, 4))
        values = [r[field] for r in results]
        bars = ax.bar(names, values, color=["#1e3a8a", "#2563eb", "#60a5fa", "#0f172a"])
        ax.set_title(f"{title} comparison")
        ax.set_ylabel(title)
        if field in ("accuracy", "precision", "recall", "f1_score"):
            ax.set_ylim(max(0.0, min(values) - 0.05), 1.0)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        plt.xticks(rotation=15)
        fig.tight_layout()
        fig.savefig(plots / f"{field}_comparison.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.6))
    for ax, r in zip(np.atleast_1d(axes), results):
        sns.heatmap(np.array(r["confusion_matrix"]["matrix"]), annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False, ax=ax)
        ax.set_title(r["model"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(plots / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    sel = selection_df.sort_values("mutual_info_score")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(sel["feature"], sel["mutual_info_score"],
            ["#2563eb" if s else "#cbd5e1" for s in sel["selected"]])
    ax.set_title("Mutual Information scores (blue = selected, top 20)")
    ax.set_xlabel("Mutual information")
    fig.tight_layout()
    fig.savefig(plots / "feature_selection.png", dpi=150)
    plt.close(fig)
