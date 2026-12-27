from pathlib import Path

import pytest

from neuroretain.config import resolve
from neuroretain.learner import Learner
from neuroretain.study import grid

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.mark.parametrize("name,count", [
    ("pilot", 12), ("bytes", 27), ("capacity", 54), ("noise", 45),
    ("ablations", 27), ("protocols", 108), ("smoke_methods", 9),
    ("smoke_ablation", 5), ("smoke_cifar10", 1), ("smoke_cifar100", 1),
])
def test_studies(name, count):
    jobs = grid(CONFIGS / (name + ".yaml"))
    assert len(set(job for job, _ in jobs)) == count


def test_ablation_does_not_mutate_base():
    cfg = resolve({"ablation": "no_reliability"})
    learner = Learner(None, cfg, None, None)
    assert learner.memory.cfg["reliability_weight"] == 0
    assert cfg["reliability_weight"] == 0.8


@pytest.mark.parametrize("case", [{"typo": False}, {"tasks": 0}, {"noise": -1},
                                  {"mlflow": "true"}, {"algorithm": "typo"},
                                  {"ablation": "no_diversity", "algorithm": "er"}])
def test_invalid_config(case):
    with pytest.raises(ValueError):
        resolve(case)
