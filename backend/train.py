"""Train and evaluate all models:   python backend/train.py"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import settings  # noqa: E402
from app.ml import dataset_loader, training  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        out = training.run_training()
    except dataset_loader.DatasetNotFoundError as exc:
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        return 2
    except dataset_loader.DatasetError as exc:
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        return 3
    v, m = out["validation"], out["metadata"]
    print("\n=== DATASET VALIDATION ===")
    print(f"Records: {v['n_records']}  Features: {v['n_features']}  Target: {v['target_column']}")
    print(f"Phishing: {v['class_distribution']['phishing']}  Legitimate: {v['class_distribution']['legitimate']}")
    print(f"Missing: {v['missing_values']}  Duplicates (kept): {v['duplicate_records']}  Invalid: {v['invalid_values']}")
    print(f"\nTrain records: {m['n_train']}  Test records: {m['n_test']}")
    print(f"\nSelected {m['n_selected_features']} features:")
    for i, f in enumerate(m["selected_features"], 1):
        print(f"  {i:2d}. {f}")
    print("\n=== EVALUATION (Phishing = positive class) ===")
    print(f"{'Model':<22}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'Train s':>10}{'Pred s':>10}")
    for r in out["results"]:
        print(f"{r['model']:<22}{r['accuracy']:>8.4f}{r['precision']:>8.4f}{r['recall']:>8.4f}"
              f"{r['f1_score']:>8.4f}{r['training_time_s']:>10.3f}{r['prediction_time_s']:>10.4f}")
    print("\nConfusion matrices (rows=actual, cols=predicted; order: Phishing, Legitimate):")
    for r in out["results"]:
        print(f"  {r['model']}: {r['confusion_matrix']['matrix']}")
    print(f"\nArtifacts: {settings.models_dir}\nResults:   {settings.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
