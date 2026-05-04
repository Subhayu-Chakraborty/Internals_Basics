from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "best_model.joblib"

app = FastAPI(title="PipeWatch Corrosion Risk API", version="1.0")
model = joblib.load(MODEL_PATH)


class PipeFeatures(BaseModel):
    pipe_age_years: int = Field(..., ge=1, le=40)
    flow_rate_lph: float = Field(..., ge=100, le=5000)
    moisture_pct: float = Field(..., ge=10, le=90)
    wall_thickness_mm: float = Field(..., ge=2, le=15)


@app.get("/ping")
def ping() -> dict:
    return {"status": "running", "model": "RandomForest", "version": "1.0"}


@app.post("/infer")
def infer(features: PipeFeatures) -> dict:
    row = pd.DataFrame([features.model_dump()])
    prediction = float(model.predict(row)[0])
    return {"prediction": prediction}
