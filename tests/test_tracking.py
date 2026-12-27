import json
from pathlib import Path

import pytest

from neuroretain.tracking import _task_metrics, track


def test_only_scalars_become_task_series():
    row = {"task": 1, "train_count": 10, "scores": [], "memory": {
        "bytes": 48, "items": 2, "breakdown": {"images": 32, "labels": 16}
    }}
    assert _task_metrics(row) == {"train_count": 10, "memory_bytes": 48, "memory_items": 2,
                                  "memory_images_bytes": 32, "memory_labels_bytes": 16}


def test_reject_incomplete_tracking_before_opening_store(tmp_path):
    with pytest.raises(ValueError, match="completed task"):
        track(tmp_path / "partial", {"tasks": 2}, [{"task": 1}])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("override", [False, True])
def test_real_sqlite_tracking(tmp_path, monkeypatch, override):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    original = mlflow.get_tracking_uri()
    path = tmp_path / "runs" / "tracking-test"
    path.mkdir(parents=True)
    db = tmp_path / "other.db" if override else path.parent / "mlflow.db"
    uri = "sqlite:///" + db.as_posix()
    cfg = {"tasks": 2, "mlflow": True, "mlflow_uri": uri if override else None}
    history = [{"task": i, "train_count": n} for i, n in enumerate([20, 30], start=1)]
    (path / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    (path / "history.json").write_text(json.dumps(history), encoding="utf8")
    (path / "checkpoint.pt").touch()
    key = track(path, cfg, history)
    assert db.is_file() and mlflow.get_tracking_uri() == original
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(key)
    assert run.info.status == "FINISHED"
    assert run.data.params["tasks"] == "2"
    assert "mlflow_uri" not in run.data.params
    assert {m.step: m.value for m in client.get_metric_history(key, "train_count")} == {1: 20, 2: 30}
    assert {f.path for f in client.list_artifacts(key)} == {"history.json", "config.json"}
    config_file = Path(client.download_artifacts(key, "config.json"))
    assert "mlflow_uri" not in json.loads(config_file.read_text(encoding="utf8"))
