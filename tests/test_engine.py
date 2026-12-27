"""Small deterministic fixtures exercise the complete training loop without downloads."""
import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from neuroretain.config import resolve
from neuroretain.engine import run, make_optimizer
from neuroretain.models import Network
from neuroretain.store import experiments, metrics


class RestrictedStream:
    def __init__(self):
        self.shape, self.order = (1, 8, 8), [2, 1, 0, 3]
        self.classes = list("abcd")
        self.tasks = [[0, 1], [2, 3]]
        self.opened = []

    def _data(self, task, offset):
        g = torch.Generator().manual_seed(task + offset)
        return TensorDataset(torch.randint(0, 256, (12, *self.shape), generator=g,
                                           dtype=torch.uint8), torch.tensor(self.tasks[task] * 6))

    def train(self, task):
        assert task not in self.opened, "Old training data requested twice"
        self.opened.append(task)
        return self._data(task, 20)

    def test(self, task):
        assert task in self.opened
        return self._data(task, 99)

    def val(self, task):
        raise AssertionError("Validation data used by training")

    def transform(self, x, train=False):
        return x.float() / 255


@pytest.mark.parametrize("optimizer", ["sgd", "adamw"])
def test_head_growth_preserves_optimizer(optimizer):
    cfg = resolve(dict(optimizer=optimizer))
    model = Network(cfg, (1, 8, 8), 2)
    opt = make_optimizer(model, cfg)
    x = torch.rand(4, 1, 8, 8)
    F.cross_entropy(model(x), torch.tensor([0, 1, 1, 1])).backward()
    opt.step()
    original = model(x).detach()
    old = model.head.weight
    key = "momentum_buffer" if optimizer == "sgd" else "exp_avg"
    moments = opt.state[old][key].clone()
    model.expand(5, opt)
    torch.testing.assert_close(original, model(x)[:, :2])
    new = model.head.weight
    assert old not in opt.state
    assert any(p is new for p in opt.param_groups[0]["params"])
    assert torch.equal(moments, opt.state[new][key][:2])
    assert torch.count_nonzero(opt.state[new][key][2:]) == 0
    opt.zero_grad()
    F.cross_entropy(model(x), torch.tensor([4, 1, 3, 0])).backward()
    opt.step()


def tiny_config(algorithm):
    return dict(algorithm=algorithm, batch_size=4, hidden=12, threads=1,
                capacity=8, replay_batch=3, device="cpu", epochs=2, tasks=2,
                figures=False, seed=101)


@pytest.mark.parametrize("method", ["afamr", "finetune", "er", "derpp", "lwf", "ewc", "agem", "icarl"])
def test_restore_reproducible(tmp_path, method):
    cfg = tiny_config(method)
    cfg["kd_weight"] = 0.4 if method == "afamr" else 0
    full = run(cfg, tmp_path, "full", stream=RestrictedStream())
    stream = RestrictedStream()
    paused = run(cfg, tmp_path, "split", stop_after=1, stream=stream)
    assert stream.opened == [0] and experiments(tmp_path)[0]["status"] == "paused"
    run(resume=paused / "checkpoint.pt", stream=stream)
    assert stream.opened == [0, 1]
    a, b = (torch.load(p / "checkpoint.pt", weights_only=True) for p in (full, paused))
    assert a["scheduler"] == b["scheduler"]
    assert a["task"] == b["task"] == 1
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k])
    for k, v in a["learner"]["memory"].items():
        assert torch.equal(v, b["learner"]["memory"][k])
    assert torch.equal(a["rng"]["cpu"], b["rng"]["cpu"])
    assert a["rng"]["numpy"] == b["rng"]["numpy"]
    assert a["rng"]["python"] == b["rng"]["python"]
    assert a["history"][-1]["losses"] == b["history"][-1]["losses"]
    assert metrics(tmp_path, "split")[-1]["scores"] == a["history"][-1]["scores"]
    assert np.array_equal(json.loads((full / "matrix_002.json").read_text())[1],
                          a["history"][-1]["scores"])
    if method in ("er", "afamr", "derpp", "agem", "icarl"):
        assert a["history"][-1]["replayed"] == 18
    if method in ("afamr", "lwf"):
        assert a["history"][-1]["teacher_bytes"] > 0
    if method == "ewc":
        assert a["history"][-1]["regularizer_bytes"] > 0
        assert any(t.sum() > 0 for t in a["learner"]["fisher"].values())
    if method == "icarl":
        assert a["history"][-1]["prototype_bytes"] == 4 * 12 * 4
        assert torch.equal(a["learner"]["prototypes"], b["learner"]["prototypes"])


def test_offline_joint_retrains_on_seen_data(tmp_path):
    stream = RestrictedStream()
    stream.opened = [0, 1]
    stream.train = lambda i: stream._data(i, 20)
    run(tiny_config("joint"), tmp_path, "joint", stream=stream)
    assert [row["train_count"] for row in metrics(tmp_path, "joint")] == [12, 24]


@pytest.mark.parametrize("name", ["mlp", "cnn", "resnet18", "resnet34", "mobilenet_v3"])
def test_rgb_architectures(name):
    torch.set_num_threads(1)
    model = Network(resolve(dict(model=name)), (3, 32, 32), 10).eval()
    with torch.no_grad():
        assert model(torch.rand(2, 3, 32, 32)).shape == (2, 10)
