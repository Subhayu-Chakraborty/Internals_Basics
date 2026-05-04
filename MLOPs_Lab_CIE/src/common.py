from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "training_data.csv"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MLRUNS_DIR = PROJECT_DIR / "mlruns"
EXPERIMENT_NAME = "pipewatch-corrosion-risk-score"
TARGET = "corrosion_risk_score"
FEATURES = [
    "pipe_age_years",
    "flow_rate_lph",
    "moisture_pct",
    "wall_thickness_mm",
]


def configure_mlflow() -> None:
    mlflow.set_tracking_uri(MLRUNS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)


def load_split():
    df = pd.read_csv(DATA_PATH)
    x = df[FEATURES]
    y = df[TARGET]
    return train_test_split(x, y, test_size=0.2, random_state=42)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=4), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
