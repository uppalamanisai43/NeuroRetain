"""Class-incremental evaluation. Task identity is only used to aggregate outcomes."""

from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader


def summarize(matrix):
    """Summarize a lower triangular accuracy matrix, in fractions."""
    if not len(matrix) or any(len(row) != i + 1 for i, row in enumerate(matrix)):
        raise ValueError("Expected nonempty lower triangular accuracy rows")
    rows = [np.asarray(row, dtype=float) for row in matrix]
    if any(not np.all((row >= 0) & (row <= 1)) for row in rows):
        raise ValueError("Accuracies must be finite fractions in [0, 1]")
    current = rows[-1]
    old = len(current) - 1
    forgetting = bwt = 0.0
    if old:
        best = [max(row[j] for row in rows[j:-1]) for j in range(old)]
        initial = [rows[j][j] for j in range(old)]
        forgetting = float(np.mean(best - current[:-1]))
        bwt = float(np.mean(current[:-1] - initial))
    return {
        "accuracy": float(current.mean()),
        "forgetting": forgetting,
        "bwt": bwt,
        "current_accuracy": float(current[-1]),
    }


@torch.inference_mode()
def evaluate(model, stream, task, device, cfg):
    """Evaluate each seen test split against *all* seen classes.

    The embedding sample is uniform without replacement. Its size has no effect
    on the scores. Separate generators prevent evaluation from changing the
    sampling order of later training batches.
    """
    device = torch.device(device)
    batch_size = int(cfg.get("eval_batch_size") or cfg["batch_size"])
    n_classes = sum(map(len, stream.tasks[: task + 1]))
    seed = int(cfg["seed"])
    limit = int(cfg.get("embedding_limit", 2000))
    if limit < 0:
        raise ValueError("embedding_limit must be nonnegative")
    rng = np.random.default_rng(seed)
    loader_rng = torch.Generator().manual_seed(seed)
    targets, predictions, scores = [], [], []
    priorities = np.empty(0)
    features = None
    labels = np.empty(0, dtype=np.int64)
    elapsed = 0.0
    was_training = model.training
    model.eval()
    try:
        for i in range(task + 1):
            loader = DataLoader(
                stream.test(i), batch_size=batch_size, shuffle=False, generator=loader_rng
            )
            correct, count = 0, 0
            for raw, y in loader:
                x = stream.transform(raw.to(device), train=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter()
                z = model.features(x)
                logits = model.classify(z) if hasattr(model, "classify") else model.head(z)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed += perf_counter() - start
                if logits.shape != (len(y), n_classes):
                    raise ValueError("Classifier width must equal the number of seen classes")
                pred = logits.argmax(1).cpu().numpy()
                target = y.numpy()
                if target.min() < 0 or target.max() >= n_classes:
                    raise ValueError("Test label outside the seen classes")
                correct += int(np.sum(pred == target))
                count += len(target)
                targets.append(target)
                predictions.append(pred)
                if limit:
                    # Keep the k smallest independent random keys over all batches.
                    keys = rng.random(len(y))
                    data = z.detach().float().cpu().numpy()
                    features = data if features is None else np.concatenate((features, data))
                    labels = np.concatenate((labels, target))
                    priorities = np.concatenate((priorities, keys))
                    if len(priorities) > limit:
                        keep = np.argpartition(priorities, limit - 1)[:limit]
                        features, labels, priorities = features[keep], labels[keep], priorities[keep]
            if not count:
                raise ValueError(f"Empty test split for task {i + 1}")
            scores.append(correct / count)
    finally:
        model.train(was_training)
    truth = np.concatenate(targets)
    predicted = np.concatenate(predictions)
    seen = np.arange(n_classes)
    cm = confusion_matrix(truth, predicted, labels=seen)
    support = cm.sum(axis=1)
    if np.any(support == 0):
        raise ValueError("Every seen class needs test examples for class-wise accuracy")
    detail = {
        "class_accuracy": {str(c): float(cm[c, c] / support[c]) for c in seen},
        "macro_f1": float(f1_score(truth, predicted, labels=seen, average="macro", zero_division=0)),
        "latency_ms": elapsed * 1000 / len(truth),
        "confusion": cm.tolist(),
    }
    if features is None:
        features = np.empty((0, 0), dtype=np.float32)
    return scores, detail, features, labels
