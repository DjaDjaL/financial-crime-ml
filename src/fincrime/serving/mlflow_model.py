"""Project 2A, step 8: package the scorer as an MLflow model, log the run, register a version.

What MLflow brings here (and what it does not)
----------------------------------------------
MLflow is an open-source tool to keep track of models. Three of its parts are used:
- Tracking: a "run" records what produced a model: parameters (LightGBM settings, costs, floor), metrics (test
  PR-AUC, cost), files (reports, config). Answer to the auditor's question "which data and settings produced the
  model in production?".
- Models ("pyfunc" flavour): a standard folder (MLmodel file + artifacts + Python environment) that any MLflow tool
  can load with mlflow.pyfunc.load_model(uri).predict(df), whatever the library inside. Our model is not just a
  LightGBM booster but booster + calibration + decision rule + reasons, so it is wrapped in a custom PythonModel.
- Model Registry: named models with numbered versions and aliases ("fraud-scorer", version 3, alias "champion"). The
  API loads "models:/fraud-scorer@champion"; promoting a new model = moving the alias, no code change.
It does not deploy anything by itself: serving is our FastAPI app (api.py), in a Docker image.

Storage: a local SQLite database (mlflow.db) for runs and registry, model files under mlruns/; both are git-ignored.
MLflow 3.7 made SQLite the default backend (Official, MLflow docs); the URI is set explicitly anyway.
MLflow 3 renamed log_model's `artifact_path` argument to `name` (the old one still works, deprecated); the code
tries `name` first so it runs on MLflow 2 and 3.
"""

from __future__ import annotations

import mlflow

from fincrime.serving.scorer import BOOSTER_FILE, CONFIG_FILE, FraudScorer

MODEL_NAME = "fraud-scorer"
TRACKING_URI = "sqlite:///mlflow.db"


class FraudScorerModel(mlflow.pyfunc.PythonModel):
    """MLflow wrapper: rebuilds FraudScorer from the two packaged files; predict() returns one row per payment."""

    def load_context(self, context):
        import json

        import lightgbm as lgb

        from fincrime.serving.scorer import ScorerConfig

        config = ScorerConfig(**json.loads(open(context.artifacts["config"], encoding="utf-8").read()))
        self.scorer = FraudScorer(lgb.Booster(model_file=context.artifacts["booster"]), config)

    def predict(self, context, model_input, params=None):  # no type hints: MLflow would turn them into checks
        return self.scorer.score(model_input, with_reasons=True)


def log_and_register(folder: str, params: dict, metrics: dict, extra_files: list[str],
                     experiment: str = "fraud-2a") -> tuple[str, str]:
    """Log one run with the packaged scorer, register it as a new version of MODEL_NAME, set alias 'champion'.

    `folder` holds booster.txt and scorer_config.json (FraudScorer.save). Returns (run_id, version).
    """
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)
    artifacts = {"booster": f"{folder}/{BOOSTER_FILE}", "config": f"{folder}/{CONFIG_FILE}"}
    with mlflow.start_run(run_name="lightgbm-A-platt-cost-policy") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for path in extra_files:
            mlflow.log_artifact(path)
        kwargs = {"python_model": FraudScorerModel(), "artifacts": artifacts, "registered_model_name": MODEL_NAME,
                  "pip_requirements": ["lightgbm", "pandas", "numpy", "scikit-learn", "pyyaml"]}
        try:
            info = mlflow.pyfunc.log_model(name="scorer", **kwargs)  # MLflow 3
        except TypeError:
            info = mlflow.pyfunc.log_model(artifact_path="scorer", **kwargs)  # MLflow 2
    version = str(info.registered_model_version)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
    return run.info.run_id, version


def save_local_copy(folder: str, target: str) -> None:
    """Same MLflow model, saved as a plain folder (for the Docker image, which has no access to mlflow.db)."""
    import shutil

    shutil.rmtree(target, ignore_errors=True)
    mlflow.pyfunc.save_model(path=target, python_model=FraudScorerModel(),
                             artifacts={"booster": f"{folder}/{BOOSTER_FILE}", "config": f"{folder}/{CONFIG_FILE}"},
                             pip_requirements=["lightgbm", "pandas", "numpy", "scikit-learn", "pyyaml"])
    from fincrime.serving.integrity import write_manifest

    write_manifest(target)  # step 20: the API refuses an MLflow folder whose files do not match these hashes


def load(uri: str):
    """MLflow model from a registry URI ('models:/fraud-scorer@champion') or a local folder."""
    if uri.startswith("models:/"):
        mlflow.set_tracking_uri(TRACKING_URI)
    return mlflow.pyfunc.load_model(uri)
