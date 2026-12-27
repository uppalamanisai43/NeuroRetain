"""Small synthetic fixtures with known answers. No external data required."""

import json

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from neuroretain.metrics import evaluate, summarize
from neuroretain.plots import interval, plot_comparison, plot_run


def test_forgetting_and_backward_transfer_have_different_references():
    matrix = [[0.6], [0.8, 0.9], [0.7, 0.5, 0.95]]
    result = summarize(matrix)
    assert result == pytest.approx(dict(accuracy=2.15 / 3, forgetting=0.25,
                                       bwt=-0.15, current_accuracy=0.95))
    assert summarize([[0.4]])["bwt"] == summarize([[0.4]])["forgetting"] == 0
    assert summarize([[0.4], [0.6, 0.8]])["forgetting"] == pytest.approx(-0.2)


@pytest.mark.parametrize("matrix", [[], [[1, 1]], [[0], [1]], [[-0.1]], [[np.nan]], [[2]]])
def test_reject_invalid_accuracy_matrices(matrix):
    with pytest.raises(ValueError):
        summarize(matrix)


class _TwoTasks:
    tasks = [[0, 1], [2, 3]]

    def test(self, i):
        # First class has a higher score for a class from the other task.
        scores = torch.tensor([[8, 1, 9, 0], [0, 6, 1, 0], [0, 0, 8, 0], [0, 0, 1, 7]],
                              dtype=torch.uint8)
        y = torch.tensor(self.tasks[i])
        return TensorDataset(scores[y], y)

    def transform(self, x, train=False):
        assert not train
        return x.float()


def test_global_head_evaluation_and_rng_isolation():
    model = torch.nn.Module()
    model.features, model.head = torch.nn.Identity(), torch.nn.Identity()
    cfg = dict(batch_size=1, seed=8, embedding_limit=3)
    rng = torch.get_rng_state()
    scores, detail, z, y = evaluate(model, _TwoTasks(), 1, "cpu", cfg)
    assert scores == [0.5, 1]
    assert detail["confusion"][0][2] == 1
    assert detail["macro_f1"] == pytest.approx(2 / 3)
    assert detail["class_accuracy"] == {"0": 0, "1": 1, "2": 1, "3": 1}
    assert detail["latency_ms"] >= 0
    assert model.training and torch.equal(torch.get_rng_state(), rng)
    assert z.shape == (3, 4) and len(np.unique(y)) == 3
    assert np.array_equal(evaluate(model, _TwoTasks(), 1, "cpu", cfg)[3], y)


def test_student_interval():
    singleton = interval([1])
    assert singleton["mean"] == 1 and np.isnan(singleton["sd"]) and np.isnan(singleton["low"])
    stat = interval([1, 2, 3])
    assert stat["sd"] == pytest.approx(1)
    assert stat["high"] == pytest.approx(2 + 4.30265273 / np.sqrt(3))


def _fixture(root, name, algorithm="afamr", noise=0.0, seed=2, ablation="full"):
    path = root / name
    path.mkdir()
    cfg = dict(dataset="unit_fixture", model="identity", algorithm=algorithm, seed=seed,
               capacity=2, byte_budget=None, tasks=1, noise=noise, ablation=ablation)
    row = dict(task=1, losses=[0.8, 0.7], scores=[0.5], confusion=[[1, 0], [1, 0]],
               memory=dict(counts={"0": 1, "1": 1}, priorities=[0.9, 0.7], bytes=4, items=2),
               train_seconds=1.5, replay_seconds=0.1, macro_f1=1/3, latency_ms=0.2,
               total_bytes=8 if algorithm == "afamr" else 4, **summarize([[0.5]]))
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "history.json").write_text(json.dumps([row]))
    np.savez(path / "embeddings.npz", features=np.eye(2), labels=[0, 1])
    return path


def test_plot_formats_and_matched_comparisons(tmp_path):
    a = _fixture(tmp_path, "a")
    out = tmp_path / "compare"
    single = plot_run(a)
    paths = [a, _fixture(tmp_path, "b", algorithm="er"), _fixture(tmp_path, "c", noise=0.1),
             _fixture(tmp_path, "d", ablation="no_stability"), _fixture(tmp_path, "e", seed=3),
             _fixture(tmp_path, "f", seed=3)]
    summary = plot_comparison(paths, out)
    assert summary.accuracy_n.max() == 2  # Repeating seed 3 supplies no extra evidence.
    assert summary.noise_drop_n.sum() == 1
    for ext in ["png", "svg"]:
        for key in ["accuracy", "forgetting", "accuracy_matrix", "confusion", "loss",
                    "priorities", "memory_classes", "embeddings"]:
            assert (single / f"{key}.{ext}").stat().st_size > 100
        for key in ["algorithm_comparison", "training_time", "memory_accuracy",
                    "noise_robustness", "ablation"]:
            assert (out / f"{key}.{ext}").stat().st_size > 100
