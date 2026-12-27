"""Task-boundary replay with a hard limit on persistent CPU tensor storage."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset


_LOGIT_DTYPE = torch.float32
_MASK_DTYPE = torch.bool
_BYTES_PER_OUTPUT = sum(torch.empty((), dtype=t).element_size() for t in (_LOGIT_DTYPE, _MASK_DTYPE))


def _ranked_indices(labels, utility, limit, balanced):
    """Round robin over per-class queues, randomly resolving ties and remainders."""
    order = torch.randperm(len(labels))
    if utility is not None:
        order = order[utility[order].argsort(descending=True, stable=True)]
    if not balanced:
        return order[:limit]
    classes = labels.unique()
    ranked = labels[order]
    queues = [order[ranked == c][:limit] for c in classes[torch.randperm(len(classes))]]
    rounds = pad_sequence(queues, padding_value=-1).flatten()
    return rounds[rounds >= 0][:limit]


def _herd(features, count):
    """Greedy class mean approximation with O(N*D) workspace, no N-by-N matrix."""
    # Each step minimizes ||k*mean - running_sum - candidate||^2.
    mean = features.mean(0)
    residual = mean.clone()
    squared = features.square().sum(1)
    selected = torch.empty(count, dtype=torch.long)
    for step in range(count):
        scores = torch.addmv(squared, features, residual, alpha=-2.0)
        index = int(scores.argmin())
        selected[step] = index
        squared[index] = torch.inf
        residual.add_(mean).sub_(features[index])
    return selected


def afamr_scores(forgetting, stability, reliability, diversity, cfg):
    """Return separate retention utilities and unnormalized replay priorities."""
    w = cfg.get("reliability_weight", 0.8)
    gate = 1 - w + w * reliability
    coverage = 1 + cfg.get("diversity_weight", 1.0) * diversity
    scarcity = 1 + cfg.get("forgetting_weight", 2.0) * forgetting
    ws = cfg.get("stability_weight", 1.0)
    utility = gate * coverage * (1 + ws * stability)
    priority = gate * coverage * scarcity * (1 + ws * (1 - stability))
    return utility, priority


def _class_mean(values, labels):
    # Compute on CPU to avoid CUDA atomic reductions under deterministic mode.
    classes, inverse, counts = labels.unique(return_inverse=True, return_counts=True)
    sums = values.new_zeros((len(classes), *values.shape[1:]))
    sums.index_add_(0, inverse, values)
    means = sums / counts.reshape(-1, *([1] * (values.ndim - 1)))
    return means[inverse]


def _shift(x, pixels):
    """Deterministic second view with replicated borders."""
    if not pixels:
        return x
    pixels = min(pixels, x.size(-1))
    return torch.cat((x[..., :1].expand(*x.shape[:-1], pixels), x), dim=-1)[..., :x.size(-1)]


class Replay:
    """Use only current training examples and the previous retained tensors."""

    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.algorithm = cfg["algorithm"]
        self.capacity = cfg.get("capacity", 500)
        self.budget = cfg.get("byte_budget")
        self.batch = cfg.get("replay_batch", 32)
        self.score_batch = cfg.get("score_batch", 256)
        self.exploration = cfg.get("exploration", 0.1)
        self.decay = cfg.get("reliability_decay", 0.5)
        self.shift = cfg.get("view_shift", 1)
        self.balanced = cfg.get("class_balance", True)
        if self.capacity < 0 or (self.budget is not None and self.budget < 0):
            raise ValueError("Replay limits must be nonnegative")
        if self.batch < 1 or self.score_batch < 1 or self.shift < 0:
            raise ValueError("Batch sizes must be positive and view_shift nonnegative")
        for key in ("exploration", "reliability_decay", "reliability_weight"):
            if not 0 <= cfg.get(key, 0) <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
        for key in ("stability_weight", "forgetting_weight", "diversity_weight"):
            if not 0 <= cfg.get(key, 0) < math.inf:
                raise ValueError(f"{key} must be finite and nonnegative")
        self.data = {}

    def __len__(self):
        return len(self.data.get("y", ()))

    def state_dict(self):
        return dict(self.data)

    def load_state_dict(self, state):
        self.data = {k: v.detach().cpu().contiguous() for k, v in state.items()}
        if len(self) > self.capacity or (self.budget is not None and self.stats()["bytes"] > self.budget):
            self.data = {}
            raise ValueError("Checkpoint exceeds configured replay limits")

    def _probability(self):
        priority = self.data["priority"]
        total = priority.sum()
        if total == 0:
            return torch.full_like(priority, 1 / len(priority))
        return (1 - self.exploration) * priority / total + self.exploration / len(priority)

    def sample(self):
        if not self.data:
            return None
        if self.algorithm == "afamr":
            indices = torch.multinomial(self._probability(), self.batch, replacement=True)
        else:
            indices = torch.randint(len(self), (self.batch,))
        keys = ("x", "y", "logits", "mask") if self.algorithm == "derpp" else ("x", "y")
        return {k: self.data[k][indices] for k in keys}

    def _record_logits(self, model, transform, device, n_classes, keep, images):
        """Only newly admitted items get fresh targets. Preserve older logits and masks."""
        logits = torch.zeros(len(keep), n_classes, dtype=_LOGIT_DTYPE)
        mask = torch.zeros_like(logits, dtype=_MASK_DTYPE)
        old = keep < len(self)
        if old.any():
            width = self.data["logits"].size(1)
            logits[old, :width] = self.data["logits"][keep[old]]
            mask[old, :width] = self.data["mask"][keep[old]]
        new = torch.where(~old)[0]
        for offset in range(0, len(new), self.score_batch):
            rows = new[offset:offset + self.score_batch]
            x = transform(images[rows].to(device), train=False)
            logits[rows] = model(x).float().cpu()
            mask[rows] = True
        return {"logits": logits, "mask": mask}

    def _icarl_indices(self, model, dataset, transform, device, labels, n_classes, limit):
        """Only herd current classes. Old classes retain their original ordered prefixes."""
        if not self.balanced:
            raise ValueError("iCaRL requires class_balance=true")
        if limit < n_classes or len(labels.unique()) != n_classes:
            raise ValueError("iCaRL needs at least one exemplar per seen class")
        n = len(self)
        if n and torch.isin(labels[n:], labels[:n]).any():
            raise ValueError("iCaRL requires disjoint class increments")
        # Use the same quota policy as other replay methods, without randomizing
        # the herding order within each class.
        quota_rows = _ranked_indices(labels, None, limit, balanced=True)
        quotas = torch.bincount(labels[quota_rows], minlength=n_classes)
        batches = DataLoader(dataset, batch_size=self.score_batch, generator=torch.Generator())
        features = []
        for x, _ in batches:
            z = model.features(transform(x.to(device), train=False))
            features.append(F.normalize(z.float(), dim=1).cpu())
        current = torch.cat(features)
        del features
        keep = []
        for c, k in enumerate(quotas.tolist()):
            rows = torch.where(labels == c)[0]
            if rows[0] < n:
                keep.append(rows[:k])
            else:
                keep.append(rows[_herd(current[rows - n], k)])
        return torch.cat(keep)

    def _adaptive_fields(self, model, dataset, transform, device, labels):
        # Workspace for this update only. Never retain the dataset or full feature matrix.
        sources = [dataset]
        if self.data:
            sources.insert(0, TensorDataset(self.data["x"], self.data["y"]))
        features, base, shifted = [], [], []
        for source in sources:
            batches = DataLoader(source, batch_size=self.score_batch, generator=torch.Generator())
            for x, _ in batches:
                x = transform(x.to(device), train=False)
                z = model.features(x)
                p = model.head(z).float().softmax(1)
                q = model(_shift(x, self.shift)).float().softmax(1) if self.shift else p
                features.append(F.normalize(z.float(), dim=1).cpu())
                base.append(p.cpu())
                shifted.append(q.cpu())
        embeddings, p, q = map(torch.cat, (features, base, shifted))
        centroid = _class_mean(embeddings, labels)
        diversity = (1 - F.cosine_similarity(embeddings, centroid)).clamp(0, 2) / 2
        stability = 1 - 0.5 * (p - q).abs().sum(1)
        target = torch.arange(len(labels)), labels
        confidence = p[target]
        peak = confidence.clone()
        reliability = 0.5 * (confidence + q[target])
        if n := len(self):
            old = self.data
            pad = p.size(1) - old["posterior"].size(1)
            previous = F.pad(old["posterior"].float(), (0, pad))
            temporal = 1 - 0.5 * (p[:n] - previous).abs().sum(1)
            stability[:n] = 0.5 * (stability[:n] + temporal)
            reliability[:n].lerp_(old["reliability"], self.decay)
            peak[:n] = torch.maximum(old["peak"], confidence[:n])
        forgetting = _class_mean(peak - confidence, labels)
        stability.clamp_(0, 1)
        utility, priority = afamr_scores(forgetting, stability, reliability, diversity, self.cfg)
        if not torch.isfinite(priority).all():
            raise FloatingPointError("Nonfinite AFAMR priorities")
        return utility, {
            "peak": peak, "posterior": p.half(), "priority": priority,
            "forgetting": forgetting, "reliability": reliability,
            "stability": stability, "diversity": diversity,
        }

    @torch.no_grad()
    def update(self, model, dataset, transform, device, n_classes):
        """Commit a fresh, compact snapshot. The caller supplies the current train split."""
        if not len(dataset):
            return
        if self.algorithm != "icarl" and (self.capacity == 0 or self.budget == 0):
            return
        image = dataset[0][0]
        if image.dtype != torch.uint8 or image.ndim != 3:
            raise ValueError("Replay requires raw CHW byte images")
        y = getattr(dataset, "targets", None)
        if y is None:
            y = [int(dataset[i][1]) for i in range(len(dataset))]
        labels = torch.as_tensor(y, dtype=torch.long, device="cpu")
        if self.data:
            labels = torch.cat((self.data["y"], labels))
        if labels.min() < 0 or labels.max() >= n_classes:
            raise ValueError("Replay label outside the observed classifier")
        fields = {"y": labels}
        utility = None
        if self.algorithm == "afamr":
            utility, extra = self._adaptive_fields(model, dataset, transform, device, labels)
            fields.update(extra)
        limit = self.capacity
        if self.budget is not None:
            stride = image.numel() + sum(t[0].numel() * t.element_size() for t in fields.values())
            if self.algorithm == "derpp":
                stride += n_classes * _BYTES_PER_OUTPUT
            limit = min(limit, self.budget // stride)
        if self.algorithm == "icarl":
            keep = self._icarl_indices(model, dataset, transform, device, labels, n_classes, limit)
        elif not limit:
            self.data = {}
            return
        else:
            keep = _ranked_indices(labels, utility, limit, self.balanced)
        rows = {key: value[keep] for key, value in fields.items()}
        n = len(self)
        # stack copies pixels into dedicated storage, even when inputs are dataset views.
        rows["x"] = torch.stack([
            self.data["x"][i] if i < n else dataset[i - n][0] for i in keep.tolist()
        ])
        if self.algorithm == "derpp":
            rows.update(self._record_logits(model, transform, device, n_classes, keep, rows["x"]))
        self.data = rows

    def stats(self):
        """Account for backing storage, including every persistent auxiliary field."""
        split = dict(images=0, labels=0, metadata=0, logits=0, embeddings=0)
        categories = {"x": "images", "y": "labels", "logits": "logits",
                      "embeddings": "embeddings"}
        for key, tensor in self.data.items():
            split[categories.get(key, "metadata")] += tensor.untyped_storage().nbytes()
        counts = {}
        if self.data:
            classes, n = self.data["y"].unique(return_counts=True)
            counts = dict(zip(map(str, classes.tolist()), n.tolist()))
        result = {"items": len(self), "counts": counts, "bytes": sum(split.values()),
                  "breakdown": split, "priorities": []}
        if "priority" in self.data:
            result["priorities"] = self.data["priority"].tolist()
            result["sampling_probabilities"] = self._probability().tolist()
            result["class_scores"] = {
                c: {k: float(self.data[k][self.data["y"] == int(c)].mean())
                    for k in ("forgetting", "stability", "diversity", "reliability")}
                for c in counts
            }
        return result
