from __future__ import annotations

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import KFold, ParameterGrid, RandomizedSearchCV

from common import MODELS_DIR, RESULTS_DIR, configure_mlflow, load_split, read_json, write_json


PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    configure_mlflow()
    x_train, x_test, y_train, y_test = load_split()

    baseline = read_json(RESULTS_DIR / "step1_s1.json")
    total_trials = len(list(ParameterGrid(PARAM_GRID)))
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)
    search = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_distributions=PARAM_GRID,
        n_iter=total_trials,
        scoring=scorer,
        cv=cv,
        random_state=42,
        n_jobs=-1,
        return_train_score=False,
    )

    with mlflow.start_run(run_name="tuning-pipewatch") as parent_run:
        mlflow.set_tag("experiment_type", "hyperparameter_tuning")
        mlflow.set_tag("baseline_best_model", baseline["best_model"])
        search.fit(x_train, y_train)

        for index, params in enumerate(search.cv_results_["params"]):
            cv_mae = float(-search.cv_results_["mean_test_score"][index])
            with mlflow.start_run(run_name=f"trial-{index + 1}", nested=True):
                mlflow.log_params(params)
                mlflow.log_metric("cv_mae", cv_mae)

        best_model = search.best_estimator_
        test_predictions = best_model.predict(x_test)
        best_mae = float(mean_absolute_error(y_test, test_predictions))
        best_cv_mae = float(-search.best_score_)
        mlflow.log_params(search.best_params_)
        mlflow.log_metric("mae", best_mae)
        mlflow.log_metric("best_cv_mae", best_cv_mae)
        mlflow.sklearn.log_model(best_model, artifact_path="model")

        joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
        write_json(
            MODELS_DIR / "best_model_metadata.json",
            {
                "model": "RandomForest",
                "version": "1.0",
                "run_id": parent_run.info.run_id,
                "mae": best_mae,
            },
        )

    output = {
        "search_type": "random",
        "n_folds": 5,
        "total_trials": total_trials,
        "best_params": search.best_params_,
        "best_mae": best_mae,
        "best_cv_mae": best_cv_mae,
        "parent_run_name": "tuning-pipewatch",
    }
    write_json(RESULTS_DIR / "step2_s2.json", output)
    print(output)


if __name__ == "__main__":
    main()
