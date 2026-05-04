from __future__ import annotations

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from common import MODELS_DIR, RESULTS_DIR, configure_mlflow, read_json, write_json


REGISTERED_MODEL_NAME = "pipewatch-corrosion-risk-score-predictor"


def main() -> None:
    configure_mlflow()
    metadata = read_json(MODELS_DIR / "best_model_metadata.json")
    client = MlflowClient()

    run_id = metadata["run_id"]
    model_uri = f"runs:/{run_id}/model"
    model_version = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)

    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=model_version.version,
        key="source_run_id",
        value=run_id,
    )
    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=model_version.version,
        key="source_metric",
        value="mae",
    )
    client.set_model_version_tag(
        name=REGISTERED_MODEL_NAME,
        version=model_version.version,
        key="source_metric_value",
        value=str(metadata["mae"]),
    )

    output = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "version": int(model_version.version),
        "run_id": run_id,
        "source_metric": "mae",
        "source_metric_value": float(metadata["mae"]),
    }
    write_json(RESULTS_DIR / "step4_s6.json", output)
    print(output)


if __name__ == "__main__":
    main()
