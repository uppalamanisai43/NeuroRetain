import io

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from neuroretain.memory import Replay, afamr_scores


class PixelModel(nn.Module):
    """Exact logits make temporal drops and mislabeled points observable."""

    def __init__(self, width):
        super().__init__()
        self.features = nn.Flatten()
        self.head = nn.Linear(2, width, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(8 * torch.eye(width, 2))

    def forward(self, x):
        return self.head(self.features(x))


def convert(x, train=False):
    assert not train and x.dtype == torch.uint8
    return x.float() / 255


def task(labels):
    x = torch.arange(len(labels) * 2, dtype=torch.uint8).reshape(-1, 1, 1, 2)
    return TensorDataset(x, torch.tensor(labels))


@pytest.mark.parametrize("algorithm", ["er", "agem", "afamr"])
def test_capacity_balance_fixed_budget_no_dataset_references(algorithm):
    memory = Replay(dict(algorithm=algorithm, capacity=7, replay_batch=19))
    assert memory.sample() is None
    first = task([0] * 12 + [1] * 10)
    memory.update(PixelModel(2), first, convert, "cpu", 2)
    assert sorted(memory.stats()["counts"].values()) == [3, 4]
    first.tensors[0].fill_(255)
    assert not (memory.data["x"] == 255).any()
    memory.update(PixelModel(4), task([2] * 10 + [3] * 10), convert, "cpu", 4)
    stats = memory.stats()
    assert sorted(stats["counts"].values()) == [1, 2, 2, 2]
    assert stats["items"] == 7 and stats["breakdown"]["images"] == 14
    assert stats["bytes"] == sum(t.numel() * t.element_size() for t in memory.data.values())
    batch = memory.sample()
    assert batch["x"].dtype == torch.uint8 and batch["y"].shape == (19,)


@pytest.mark.parametrize("algorithm", ["er", "agem", "afamr"])
def test_byte_ceiling_counts_every_field(algorithm):
    memory = Replay(dict(algorithm=algorithm, capacity=30, byte_budget=80))
    memory.update(PixelModel(2), task([0, 1] * 10), convert, "cpu", 2)
    assert memory.stats()["bytes"] <= 80
    assert len(memory) == (2 if algorithm == "afamr" else 8)
    memory.update(PixelModel(4), task([2, 3] * 10), convert, "cpu", 4)
    assert memory.stats()["bytes"] <= 80
    assert len(memory) == (1 if algorithm == "afamr" else 8)
    empty = Replay(dict(algorithm=algorithm, capacity=30, byte_budget=1))
    empty.update(PixelModel(2), task([0, 1] * 10), convert, "cpu", 2)
    assert empty.sample() is None and empty.stats()["bytes"] == 0


def test_scoring_and_exploration():
    utility, priority = afamr_scores(0.5, 0.75, 0.5, 0.25, {})
    assert utility == pytest.approx(0.6 * 1.25 * 1.75)
    assert priority == pytest.approx(0.6 * 1.25 * 2 * 1.25)
    disabled = dict.fromkeys(
        ("reliability_weight", "stability_weight", "diversity_weight", "forgetting_weight"), 0
    )
    assert afamr_scores(0.3, 0.8, 0.9, 0.5, disabled) == (1, 1)
    memory = Replay(dict(algorithm="afamr", exploration=0.2))
    memory.data = {"priority": torch.tensor([0.0, 1.0]), "y": torch.tensor([0, 1])}
    assert memory._probability().tolist() == pytest.approx([0.1, 0.9])
    memory.data["priority"].zero_()
    assert memory._probability().tolist() == pytest.approx([0.5, 0.5])


def test_noise_selection_then_forgetting_from_retained_examples():
    # Both labels occur once on each pattern. The model agrees only with rows 0 and 3.
    x = torch.tensor([[255, 0], [0, 255], [255, 0], [0, 255]], dtype=torch.uint8)
    first = TensorDataset(x[:, None, None], torch.tensor([0, 0, 1, 1]))
    memory = Replay(dict(algorithm="afamr", capacity=2, view_shift=0, diversity_weight=0))
    memory.update(PixelModel(2), first, convert, "cpu", 2)
    assert torch.all(memory.data["reliability"] > 0.99)
    assert torch.all(memory.data["forgetting"] == 0)
    weaker = PixelModel(3)
    with torch.no_grad():
        weaker.head.weight.zero_()
    memory.capacity = 3
    memory.update(weaker, task([2]), convert, "cpu", 3)
    scores = memory.stats()["class_scores"]
    assert scores["0"]["forgetting"] > 0.65 and scores["2"]["forgetting"] == 0
    assert scores["1"]["stability"] < scores["2"]["stability"]
    assert 0.65 < scores["0"]["reliability"] < 0.68


def test_checkpoint_preserves_next_sample_exactly():
    cfg = dict(algorithm="afamr", capacity=10)
    initial = Replay(cfg)
    initial.update(PixelModel(2), task([0, 1] * 12), convert, "cpu", 2)
    file = io.BytesIO()
    torch.save((initial.state_dict(), torch.get_rng_state()), file)
    expected = initial.sample()
    file.seek(0)
    restored = Replay(cfg)
    state, rng = torch.load(file, weights_only=True)
    restored.load_state_dict(state)
    torch.set_rng_state(rng)
    actual = restored.sample()
    assert restored.stats() == initial.stats()
    for key in expected:
        assert torch.equal(expected[key], actual[key])


def test_derpp_saved_logits_are_immutable_across_expansions():
    memory = Replay(dict(algorithm="derpp", capacity=8, score_batch=1, replay_batch=12))
    first = PixelModel(2)
    memory.update(first, task([0, 1]), convert, "cpu", 2)
    for width in (3, 4):
        later = PixelModel(width)
        with torch.no_grad():
            later.head.weight.fill_(-1)
        memory.update(later, task([width - 1]), convert, "cpu", width)
        old = memory.data["y"] < 2
        assert torch.equal(memory.data["logits"][old, :2], first(convert(memory.data["x"][old])))
        assert not memory.data["mask"][old, 2:].any()
        assert memory.data["mask"][old, :2].all()
        assert memory.data["mask"][memory.data["y"] == width - 1].all()
    batch = memory.sample()
    assert batch["logits"].shape == batch["mask"].shape == (12, 4)
    assert batch["mask"].dtype == torch.bool
    assert memory.stats()["breakdown"]["logits"] == 4 * 4 * 4
    assert memory.stats()["breakdown"]["metadata"] == 4 * 4


def test_derpp_byte_cap_includes_logits_and_mask():
    memory = Replay(dict(algorithm="derpp", capacity=8, byte_budget=60))
    memory.update(PixelModel(2), task([0, 1] * 3), convert, "cpu", 2)
    assert len(memory) == 3 and memory.stats()["bytes"] == 60
    memory.update(PixelModel(4), task([2, 3] * 3), convert, "cpu", 4)
    assert len(memory) == 2 and memory.stats()["bytes"] == 60


def test_icarl_herds_then_keeps_ordered_prefixes():
    x = torch.tensor([[255, 0], [0, 255], [255, 255]] * 2, dtype=torch.uint8)
    first = TensorDataset(x[:, None, None], torch.tensor([0, 0, 0, 1, 1, 1]))
    memory = Replay(dict(algorithm="icarl", capacity=5, byte_budget=40))
    memory.update(PixelModel(2), first, convert, "cpu", 2)
    assert memory.stats()["bytes"] == 40
    for c in (0, 1):
        chosen = memory.data["x"][memory.data["y"] == c].flatten(1)
        # The central direction is closest to the class mean.
        assert torch.equal(chosen[0], x[2])
        assert not torch.equal(chosen[1], chosen[0])
    memory.update(PixelModel(4), task([2, 3] * 2), convert, "cpu", 4)
    assert memory.stats()["counts"] == {"0": 1, "1": 1, "2": 1, "3": 1}
    assert torch.all(memory.data["x"][memory.data["y"] < 2] == 255)
    assert memory.stats()["bytes"] == 40


@pytest.mark.parametrize("budget", [0, 19])
def test_icarl_refuses_missing_prototypes(budget):
    memory = Replay(dict(algorithm="icarl", byte_budget=budget))
    with pytest.raises(ValueError, match="one exemplar"):
        memory.update(PixelModel(2), task([0, 1]), convert, "cpu", 2)
