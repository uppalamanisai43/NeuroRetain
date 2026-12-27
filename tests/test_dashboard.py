"""Exercise the real Streamlit script against isolated experiment stores."""
from pathlib import Path

import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from neuroretain.data import Stream
from neuroretain.engine import run
from neuroretain.store import metrics


APP = Path(__file__).resolve().parents[1] / "dashboard.py"


def open_app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NEURORETAIN_RUNS", str(tmp_path / "catalog"))
    return AppTest.from_file(str(APP), default_timeout=90).run()


def test_empty_dashboard(tmp_path, monkeypatch):
    app = open_app(tmp_path, monkeypatch)
    assert not app.exception and not app.metric
    assert "Train a model" in app.info[0].value


def test_all_dashboard_views(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    generator = torch.Generator().manual_seed(123)
    for method in ("finetune", "afamr"):
        cfg = dict(tasks=2, epochs=1, capacity=8, seed=42, algorithm=method,
                   hidden=8, batch_size=4, device="cpu", figures=False)
        train, test = [
            (torch.randint(256, (20, 1, 28, 28), dtype=torch.uint8, generator=generator),
             np.repeat(np.arange(4), 5)) for _ in range(2)
        ]
        stream = Stream(cfg, list("0123"), (1, 28, 28), train, test)
        run(cfg, root, method, stream=stream)
    app = open_app(tmp_path, monkeypatch)
    assert not app.exception
    app.selectbox(key="run_Workspace").select("afamr").run()
    assert app.metric[0].value == f"{metrics(root, 'afamr')[-1]['accuracy']:.2%}"
    views = app.radio(key="view").options
    assert len(views) == 8
    for view in views:
        app.radio(key="view").set_value(view).run()
        assert not app.exception and app.title[0].value == view
        if view == "Dataset explorer":
            app.toggle[0].set_value(True).run()
            assert not app.exception
        if view == "Algorithm comparison":
            assert len(app.multiselect[0].value) == 2
        if view == "Image prediction":
            app.segmented_control[0].set_value("Stored example").run()
            next(b for b in app.button if b.label == "Run prediction").click().run()
            assert not app.exception and not app.error
            assert len(app.dataframe[0].value) == 4
            assert abs(app.dataframe[0].value["Probability"].sum() - 1.0) < 1e-5
        if view == "Results export":
            assert len(app.get("download_button")) >= 3
