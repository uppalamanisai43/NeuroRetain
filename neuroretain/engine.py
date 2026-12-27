"""Deterministic, task-boundary checkpointing for single-head class increments."""
from __future__ import annotations

import json
import os
import platform
import random
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import store
from .config import resolve
from .data import make_stream
from .learner import Learner, clock, size_bytes
from .metrics import evaluate, summarize
from .models import Network


def setup(cfg):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(cfg["threads"])
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.backends.cudnn.benchmark = False
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Request device=cpu or install a CUDA build.")
    return torch.device(device)


def rng_state():
    name, keys, pos, has, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has, cached),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(state["cpu"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def make_optimizer(model, cfg):
    kwargs = dict(lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=cfg["momentum"], **kwargs)
    return torch.optim.AdamW(model.parameters(), **kwargs)


def log(path, event, **values):
    line = json.dumps(dict(time=store.now(), event=event, **values), allow_nan=False)
    with (path / "events.jsonl").open("a", encoding="utf8") as f:
        print(line, file=f)
    print(line, flush=True)


def train_epochs(learner, train, opt, scheduler, scaler, task, path):
    cfg, device = learner.cfg, learner.device
    # Independent shuffle stream keeps data order matched across different policies.
    generator = torch.Generator().manual_seed(cfg["seed"] + task)
    loader = DataLoader(train, batch_size=cfg["batch_size"], shuffle=True,
                        generator=generator, num_workers=0)
    losses, grads = [], []
    learner.model.train()
    for epoch in range(cfg["epochs"]):
        total, count, norm = 0., 0, 0.
        lr = opt.param_groups[0]["lr"]
        for raw, labels in loader:
            x = learner.transform(raw.to(device), train=True)
            y = labels.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                loss = learner.loss(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            learner.project_gradient()
            grad = torch.nn.utils.clip_grad_norm_(learner.model.parameters(),
                                                  cfg["clip_grad"], error_if_nonfinite=not scaler.is_enabled())
            scaler.step(opt)
            scaler.update()
            total += loss.detach().item() * len(y)
            count += len(y)
            if torch.isfinite(grad):
                norm = max(norm, grad.item())
        losses.append(total / count)
        grads.append(norm)
        scheduler.step()
        log(path, "epoch", task=task + 1, epoch=epoch + 1, loss=losses[-1],
            max_grad_norm=norm, lr=lr)
    return losses, grads


def checkpoint(path, **state):
    target = path / "checkpoint.pt"
    tmp = path / "checkpoint.pt.tmp"
    torch.save(dict(version=1, rng=rng_state(), **state), tmp)
    tmp.replace(target)
    if state["config"]["keep_all"]:
        import shutil
        shutil.copyfile(target, path / f"task_{state['task'] + 1:03d}.pt")


def run(config=None, root="runs", name=None, resume=None, stop_after=None, stream=None):
    """Resume the latest committed task in place. Never infer parameters from test scores."""
    saved = None
    if resume:
        source = Path(resume).resolve()
        if source.name != "checkpoint.pt":
            raise ValueError("Resume the run's latest checkpoint.pt")
        saved = torch.load(source, map_location="cpu", weights_only=True)
        if saved["version"] != 1:
            raise ValueError("Unsupported checkpoint version")
        cfg = resolve(saved["config"])
        path = source.parent
    else:
        cfg = resolve(config)
        name = name or f"{cfg['dataset']}-{cfg['algorithm']}-{uuid.uuid4().hex[:8]}"
        path = store.run_path(root, name)
        path.mkdir(parents=True, exist_ok=False)
        store.dump(path / "config.json", cfg)
    history = saved["history"] if saved else []
    store.record(path, cfg, history, "running")
    try:
        device = setup(cfg)
        if stream is None:
            stream = make_stream(cfg | {"data_dir": os.getenv("NEURORETAIN_DATA", cfg["data_dir"])})
        start = len(history)
        if saved and (saved["order"] != stream.order or saved["task"] + 1 != start
                      or tuple(saved["shape"]) != tuple(stream.shape)):
            raise ValueError("Checkpoint does not match the data stream")
        metadata = dict(order=stream.order, classes=stream.classes, shape=stream.shape,
                        tasks=stream.tasks, python=platform.python_version(),
                        torch=str(torch.__version__), numpy=str(np.__version__),
                        device=str(device), platform=platform.platform(),
                        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None)
        store.dump(path / "metadata.json", metadata)
        width = sum(map(len, stream.tasks[:max(1, start)]))
        model = Network(cfg, stream.shape, width).to(device)
        opt = make_optimizer(model, cfg)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, cfg["tasks"] * cfg["epochs"], eta_min=cfg["min_lr"])
            if cfg["scheduler"] == "cosine" else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.))
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and device.type == "cuda")
        learner = Learner(model, cfg, stream.transform, device)
        if saved:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            learner.load_state_dict(saved["learner"])
            restore_rng(saved["rng"])
            del saved
        log(path, "resume" if resume else "start", completed=start, device=str(device))
        for task in range(start, cfg["tasks"]):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            then = clock(device)
            if cfg["algorithm"] == "joint":
                # Explicit offline comparator. No other path opens past training splits.
                torch.manual_seed(cfg["seed"] + task)
                width = sum(map(len, stream.tasks[:task + 1]))
                model = Network(cfg, stream.shape, width).to(device)
                opt = make_optimizer(model, cfg)
                scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, cfg["epochs"], eta_min=cfg["min_lr"]) if cfg["scheduler"] == "cosine"
                    else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.))
                scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"] and device.type == "cuda")
                learner = Learner(model, cfg, stream.transform, device)
                current = torch.utils.data.ConcatDataset([stream.train(i) for i in range(task + 1)])
            elif task:
                learner.begin()
                # Pair head initializations even if methods drew different replay samples.
                with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                    torch.manual_seed(cfg["seed"] + task)
                    model.expand(sum(map(len, stream.tasks[:task + 1])), opt)
            if cfg["algorithm"] != "joint":
                current = stream.train(task)
            losses, grad = train_epochs(learner, current, opt, scheduler, scaler, task, path)
            learner.finish(current)
            elapsed = clock(device) - then
            train_count = len(current)
            del current
            stats = learner.stats()
            learner.teacher = None
            scores, details, features, labels = evaluate(model, stream, task, device, cfg)
            matrix = [h["scores"] for h in history] + [scores]
            h = dict(task=task + 1, scores=scores, losses=losses, max_grad_norms=grad,
                     train_count=train_count, train_seconds=elapsed,
                     optimizer_bytes=size_bytes(opt.state_dict()),
                     gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                     **stats, **details, **summarize(matrix))
            history.append(h)
            np.savez_compressed(path / "embeddings.npz", features=features, labels=labels)
            del features, labels
            store.dump(path / "history.json", history)
            store.dump(path / f"matrix_{task + 1:03d}.json", matrix)
            checkpoint(path, config=cfg, task=task, order=stream.order, shape=stream.shape,
                       classes=stream.classes, history=history, model=model.state_dict(),
                       optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                       scaler=scaler.state_dict(), learner=learner.state_dict())
            store.record(path, cfg, history, "running")
            log(path, "evaluated", task=task + 1, accuracy=h["accuracy"],
                forgetting=h["forgetting"], total_bytes=h["total_bytes"])
            if stop_after and task + 1 >= stop_after:
                break
        complete = len(history) == cfg["tasks"]
        if complete and cfg["figures"]:
            from .plots import plot_run
            plot_run(path)
        if complete and cfg["mlflow"] and not (path / "mlflow.json").exists():
            from .tracking import track
            run_id = track(path, cfg, history)
            store.dump(path / "mlflow.json", {"run_id": run_id})
            log(path, "mlflow", run_id=run_id)
        store.record(path, cfg, history, "complete" if complete else "paused")
        return path
    except BaseException as e:
        store.record(path, cfg, history, "failed")
        log(path, "error", message=str(e))
        raise
