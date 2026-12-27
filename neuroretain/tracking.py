"""Optional MLflow export for a completed NeuroRetain run."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time


def _task_metrics(row):
    """Expose scalars as series. Preserve full arrays in the history artifact."""
    metrics = {k: float(v) for k, v in row.items() if k != "task" and type(v) in (int, float)}
    memory = row.get("memory", {})
    for key in ("items", "bytes"):
        if key in memory:
            metrics[f"memory_{key}"] = float(memory[key])
    for key, value in memory.get("breakdown", {}).items():
        metrics[f"memory_{key}_bytes"] = float(value)
    if row.get("losses"):
        metrics["last_epoch_loss"] = float(row["losses"][-1])
    if row.get("max_grad_norms"):
        metrics["max_grad_norm"] = float(max(row["max_grad_norms"]))
    return metrics


def track(path: Path, cfg: dict, history: list) -> str:
    """Log exactly one MLflow run without changing the global tracking URI or active run."""
    if not history or [r["task"] for r in history] != list(range(1, cfg["tasks"] + 1)):
        raise ValueError("MLflow export requires one record per completed task")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    try:
        from mlflow.entities import Metric, Param
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise ImportError("Install tracking dependencies with pip install -r requirements-mlflow.txt") from exc

    path = Path(path).resolve()
    uri = cfg.get("mlflow_uri") or "sqlite:///" + (path.parent / "mlflow.db").as_posix()
    client = MlflowClient(tracking_uri=uri)
    name = "NeuroRetain AI"
    experiment = client.get_experiment_by_name(name)
    if experiment is not None:
        experiment_id = experiment.experiment_id
    else:
        artifacts = (path.parent / "mlflow-artifacts").as_uri() if uri.startswith("sqlite:") else None
        try:
            experiment_id = client.create_experiment(name, artifact_location=artifacts)
        except MlflowException:
            # Two concurrently finishing runs may attempt to create the same experiment.
            experiment = client.get_experiment_by_name(name)
            if experiment is None:
                raise
            experiment_id = experiment.experiment_id

    run_id = client.create_run(experiment_id, run_name=path.name).info.run_id
    try:
        # Connection strings can contain credentials. Never upload the original config.
        config = {k: v for k, v in cfg.items() if k != "mlflow_uri"}
        parameters = [
            Param(k, v if isinstance(v, str) else json.dumps(v)) for k, v in config.items()
        ]
        client.log_batch(run_id, params=parameters, synchronous=True)
        for row in history:
            timestamp = time.time_ns() // 1_000_000
            values = [Metric(key, value, timestamp, row["task"])
                      for key, value in _task_metrics(row).items()]
            client.log_batch(run_id, metrics=values, synchronous=True)
        client.log_dict(run_id, config, "config.json")
        for pattern in ("history.json", "metadata.json", "matrix_*.json",
                        "figures/*.png", "figures/*.svg"):
            for file in sorted(path.glob(pattern)):
                if file.is_file() and file.resolve().is_relative_to(path):
                    directory = "figures" if file.parent != path else None
                    client.log_artifact(run_id, str(file), artifact_path=directory)
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id
