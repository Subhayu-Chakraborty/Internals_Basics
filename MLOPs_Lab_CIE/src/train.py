from __future__ import annotations

import math

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score

from common import EXPERIMENT_NAME, MODELS_DIR, RESULTS_DIR, configure_mlflow, load_split, write_json


def metrics_for(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    configure_mlflow()
    x_train, x_test, y_train, y_test = load_split()

    candidates = [
        ("Lasso", Lasso(alpha=1.0, random_state=42, max_iter=10000)),
        ("RandomForest", RandomForestRegressor(n_estimators=100, random_state=42)),
    ]

    results = []
    best = None
    for name, model in candidates:
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        model_metrics = metrics_for(y_test, predictions)
        params = model.get_params()

        with mlflow.start_run(run_name=f"baseline-{name}"):
            mlflow.set_tag("experiment_type", "baseline_comparison")
            mlflow.log_params(params)
            mlflow.log_metrics(model_metrics)
            mlflow.sklearn.log_model(model, artifact_path="model")

        model_result = {"name": name, **model_metrics}
        results.append(model_result)
        if best is None or model_metrics["mae"] < best["mae"]:
            best = {"name": name, "mae": model_metrics["mae"], "model": model}

    joblib.dump(best["model"], MODELS_DIR / "baseline_best_model.joblib")
    output = {
        "experiment_name": EXPERIMENT_NAME,
        "models": results,
        "best_model": best["name"],
        "best_metric_name": "mae",
        "best_metric_value": float(best["mae"]),
    }
    write_json(RESULTS_DIR / "step1_s1.json", output)
    print(output)


if __name__ == "__main__":
    np.random.seed(42)
    main()
