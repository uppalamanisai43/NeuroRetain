"""Flat, serializable configurations. Reject spelling errors before training."""
from pathlib import Path
import yaml

DEFAULTS = dict(
    dataset="mnist", data_dir="data", download=True, tasks=5, seed=17,
    order_seed=None, class_order=None, train_per_class=None, test_per_class=None,
    val_fraction=0.1, noise=0.0, augment=False, crop_padding=2,
    model="mlp", hidden=128, algorithm="afamr", epochs=3, batch_size=64,
    eval_batch_size=256, embedding_limit=2000, device="auto", amp=True,
    threads=2, deterministic=True, lr=0.001, optimizer="adamw", momentum=0.9,
    weight_decay=0.0001, clip_grad=5.0, scheduler="cosine", min_lr=0.0001,
    capacity=200, byte_budget=None, replay_batch=32, replay_weight=1.0,
    forgetting_weight=2.0, stability_weight=1.0, diversity_weight=1.0,
    reliability_weight=0.8, exploration=0.1, reliability_decay=0.5,
    score_batch=256, class_balance=True, view_shift=1, kd_weight=0.0,
    temperature=2.0, ablation="full", mlflow=False, mlflow_uri=None,
    keep_all=False, figures=True, flip_probability=0.5,
    ewc_lambda=20.0, fisher_samples=128, fisher_decay=1.0,
    lwf_weight=1.0, der_alpha=0.5, der_beta=0.5,
)

ABLATIONS = {
    "full": {}, "no_forgetting": {"forgetting_weight": 0.},
    "no_diversity": {"diversity_weight": 0.},
    "no_stability": {"stability_weight": 0.},
    "no_reliability": {"reliability_weight": 0.},
    "no_exploration": {"exploration": 0.},
    "no_balance": {"class_balance": False},
    "uniform_replay": {"exploration": 1.},
    "no_distillation": {"kd_weight": 0.},
}


def resolve(values=None):
    values = values or {}
    unknown = set(values) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    c = DEFAULTS | values
    for k in ("tasks", "epochs", "batch_size", "eval_batch_size", "hidden", "threads",
              "replay_batch", "score_batch", "embedding_limit", "fisher_samples"):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    for key in ("noise", "reliability_decay", "exploration", "reliability_weight",
                "flip_probability", "fisher_decay"):
        if not 0 <= c[key] <= 1:
            raise ValueError(f"{key} outside [0, 1]")
    for k in ("capacity", "seed", "crop_padding", "view_shift", "byte_budget", "order_seed"):
        if k in ("byte_budget", "order_seed") and c[k] is None:
            continue
        if type(c[k]) is not int or c[k] < 0:
            raise ValueError(f"{k} must be a nonnegative integer")
    for k in ("temperature", "lr", "clip_grad"):
        if c[k] <= 0:
            raise ValueError(f"{k} must be positive")
    for k in ("kd_weight", "replay_weight", "min_lr", "forgetting_weight",
              "diversity_weight", "stability_weight", "weight_decay",
              "ewc_lambda", "lwf_weight", "der_alpha", "der_beta"):
        if c[k] < 0:
            raise ValueError(f"{k} cannot be negative")
    for k, default in DEFAULTS.items():
        if type(default) is bool and type(c[k]) is not bool:
            raise ValueError(f"{k} must be true or false")
    for k, options in dict(optimizer=["adamw","sgd"], scheduler=["cosine","none"],
                           device=["auto","cpu","cuda"]).items():
        if c[k] not in options:
            raise ValueError(f"{k} must be one of {options}")
    if c["ablation"] not in ABLATIONS or (
            c["ablation"] != "full" and c["algorithm"] != "afamr"):
        raise ValueError("Choose a defined AFAMR ablation or full")
    if c["algorithm"] not in {"afamr", "finetune", "er", "derpp", "joint", "lwf", "ewc", "icarl", "agem"}:
        raise ValueError("Unknown algorithm")
    if c["model"] not in {"mlp", "cnn", "resnet18", "resnet34", "mobilenet_v3"}:
        raise ValueError("Unknown model")
    if not 0 <= c["val_fraction"] < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    if c["seed"] >= 2**63 or c["momentum"] < 0:
        raise ValueError("Choose seed below 2**63 and nonnegative momentum")
    return c


def load(path, overrides=()):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf8")) or {}
    for setting in overrides:
        key, value = setting.split("=", 1)
        raw[key] = yaml.safe_load(value)
    return resolve(raw)
