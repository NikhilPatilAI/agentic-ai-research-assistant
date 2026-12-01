"""MLflow experiment tracking for evaluations and reproducible benchmarks."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any


SENSITIVE_MARKERS = ("key", "secret", "token", "password", "credential")


def _safe_mapping(values: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in values.items()
        if not any(marker in key.casefold() for marker in SENSITIVE_MARKERS)
    }


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=2
        ).strip()
    except Exception:
        return "unknown"


class MLflowTracker:
    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        enabled: bool | None = None,
        artifact_location: str | None = None,
    ):
        # MLflow 3 retired the plain file store; SQLite is its recommended local backend.
        self.tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
        self.artifact_location = artifact_location or os.getenv("MLFLOW_ARTIFACT_LOCATION") or None
        self.experiment_name = experiment_name or os.getenv(
            "MLFLOW_EXPERIMENT_NAME", "agentic-research-assistant"
        )
        self.enabled = (
            enabled
            if enabled is not None
            else os.getenv("MLFLOW_ENABLED", "false").casefold() in {"1", "true", "yes", "on"}
        )
        self.client = None

    def _setup(self):
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(tracking_uri=self.tracking_uri)
        experiment = self.client.get_experiment_by_name(self.experiment_name)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else self.client.create_experiment(
                self.experiment_name, artifact_location=self.artifact_location
            )
        )
        return mlflow, experiment_id

    def log_run(
        self,
        *,
        run_name: str,
        params: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
        artifacts: dict[str, str | bytes | Path] | None = None,
        tags: dict[str, str] | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
        mlflow, experiment_id = self._setup()
        safe_params = _safe_mapping({**(params or {}), "git_commit": git_commit()})
        with mlflow.start_run(experiment_id=experiment_id, run_name=run_name, tags=tags) as run:
            if safe_params:
                mlflow.log_params({key: str(value)[:500] for key, value in safe_params.items()})
            if metrics:
                mlflow.log_metrics(
                    {key: float(value) for key, value in metrics.items() if value is not None}
                )
            if artifacts:
                with tempfile.TemporaryDirectory(prefix="research-mlflow-") as temp_dir:
                    root = Path(temp_dir)
                    for name, value in artifacts.items():
                        target = root / Path(name).name
                        if isinstance(value, Path):
                            target.write_bytes(value.read_bytes())
                        elif isinstance(value, bytes):
                            target.write_bytes(value)
                        else:
                            target.write_text(str(value), encoding="utf-8")
                        mlflow.log_artifact(str(target))
            return run.info.run_id

    def get_run(self, run_id: str):
        if self.client is None:
            self._setup()
        return self.client.get_run(run_id)

    def health(self) -> dict:
        if not self.enabled:
            return {"status": "disabled", "criticality": "optional"}
        try:
            self._setup()
            self.client.search_experiments(max_results=1)
            return {"status": "reachable", "criticality": "optional"}
        except Exception as exc:
            return {"status": "unreachable", "criticality": "optional", "detail": str(exc)}


tracker = MLflowTracker()
