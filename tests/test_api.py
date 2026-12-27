import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from neuroretain.api import create_app
from neuroretain.engine import run
from test_engine import RestrictedStream, tiny_config


def test_read_predict_export(tmp_path):
    app = TestClient(create_app(tmp_path))
    assert app.get("/models").json() == []
    run(tiny_config("er"), tmp_path, "demo", stream=RestrictedStream())
    assert app.get("/models").json()[0]["id"] == "demo"
    assert app.get("/experiments").json()[0]["status"] == "complete"
    assert app.get("/experiments/demo").json()["metadata"]["order"] == [2, 1, 0, 3]
    rows = app.get("/metrics/demo").json()
    assert len(rows) == 2
    assert app.get("/comparisons?ids=demo").json()[0]["accuracy"] == rows[-1]["accuracy"]
    assert app.get("/metrics/unknown").status_code == 404
    assert app.get("/checkpoints/demo").json()[0]["bytes"] > 0
    assert app.get("/checkpoints/demo/checkpoint.pt").status_code == 200
    assert app.get("/checkpoints/demo/config.json").status_code == 404
    PNG = io.BytesIO()
    Image.new("L", (8, 8), 70).save(PNG, format="PNG")
    result = app.post("/predictions/demo", files={"file": ("image.png", PNG.getvalue())})
    assert result.status_code == 200
    assert sum(p["probability"] for p in result.json()) == pytest.approx(1)
    assert all(p["label"] == "abcd"[p["class_id"]] for p in result.json())
    assert app.post("/predictions/demo", files={"file": ("bad.png", b"bad")}).status_code == 422
    download = app.get("/exports/demo")
    with zipfile.ZipFile(io.BytesIO(download.content)) as z:
        assert "history.json" in z.namelist()
        assert "checkpoint.pt" not in z.namelist()
