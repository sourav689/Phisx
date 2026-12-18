"""Central configuration. All paths are project-relative (no absolute paths)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

# ---- Methodology constants (fixed by the dissertation design) ----
TARGET_COLUMN = "Result"
EXPECTED_N_FEATURES = 30
N_SELECTED_FEATURES = 20
TEST_SIZE = 0.2
RANDOM_STATE = 42
DATASET_FILENAME = "Training Dataset.arff"

# ---- Upload limits ----
MAX_UPLOAD_MB = 10
MAX_BATCH_ROWS = 50_000


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


@dataclass
class Settings:
    """Mutable settings object (tests override fields via monkeypatch)."""

    dataset_path: Path = field(
        default_factory=lambda: _env_path(
            "PHISHX_DATASET_PATH", PROJECT_ROOT / "data" / "raw" / DATASET_FILENAME
        )
    )
    models_dir: Path = field(
        default_factory=lambda: _env_path("PHISHX_MODELS_DIR", BACKEND_DIR / "models")
    )
    results_dir: Path = field(
        default_factory=lambda: _env_path("PHISHX_RESULTS_DIR", BACKEND_DIR / "results")
    )
    cors_origins: list[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.environ.get(
                "PHISHX_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            ).split(",")
            if o.strip()
        ]
    )

    @property
    def plots_dir(self) -> Path:
        return self.results_dir / "plots"

    @property
    def expected_dataset_location(self) -> str:
        """Human-readable, project-relative location for error messages."""
        return f"PHISH-X/data/raw/{DATASET_FILENAME}"


settings = Settings()
