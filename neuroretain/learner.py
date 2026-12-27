"""Training policy. No access to stream history or evaluation loaders."""
from copy import deepcopy
from time import perf_counter

import torch
from torch.nn import functional as F
from .memory import Replay
from .config import ABLATIONS


def size_bytes(state):
    """Count unique allocations within a tensor state, including storage padding."""
    seen = {}
    def visit(v):
        if torch.is_tensor(v):
            s = v.untyped_storage()
            seen[(v.device, s.data_ptr())] = s.nbytes()
        elif isinstance(v, dict):
            for item in v.values():
                visit(item)
        elif isinstance(v, (list, tuple)):
            for item in v:
                visit(item)
    visit(state)
    return sum(seen.values())


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def distill(student, teacher, temperature):
    a = student[:, :teacher.shape[1]].float() / temperature
    b = teacher.float() / temperature
    return F.kl_div(a.log_softmax(1), b.softmax(1), reduction="batchmean") * temperature**2


class Learner:
    def __init__(self, model, cfg, transform, device):
        self.model, self.cfg, self.transform, self.device = model, cfg, transform, device
        self.name = cfg["algorithm"]
        self.cfg = cfg | ABLATIONS[cfg["ablation"]]
        if self.name not in ("finetune", "er", "afamr", "derpp", "ewc", "lwf", "joint", "agem", "icarl"):
            raise ValueError(f"Unknown algorithm {self.name}")
        self.memory = Replay(self.cfg) if self.name in ("er", "afamr", "derpp", "agem", "icarl") else None
        self.fisher, self.anchor = {}, {}
        self.teacher = None
        self.reference = None
        self.replay_seconds, self.replayed = 0., 0

    def begin(self):
        """Called before expanding. A teacher can be recreated from a boundary checkpoint."""
        self.replay_seconds = 0.
        self.replayed = 0
        self.model.prototypes = None
        if self.name in ("lwf", "icarl") or (self.name == "afamr" and self.cfg["kd_weight"]):
            self.teacher = deepcopy(self.model).eval().requires_grad_(False)

    def binary_distillation(self, images, labels, pred):
        target = F.one_hot(labels, pred.shape[1]).float()
        if self.teacher is not None:
            old = self.teacher(images).sigmoid()
            target[:, :old.shape[1]] = old.float()
        return F.binary_cross_entropy_with_logits(pred.float(), target, reduction="sum") / len(labels)

    @torch.no_grad()
    def project_gradient(self):
        """A-GEM projection in FP32 after unscaling, before gradient clipping."""
        if self.reference is None:
            return
        start = clock(self.device)
        grad = [p.grad for p in self.model.parameters()]
        dot = sum((g * r).sum() for g, r in zip(grad, self.reference))
        sq = sum(r.square().sum() for r in self.reference)
        if dot < 0 and sq > 0:
            factor = (dot / sq).item()
            for g, r in zip(grad, self.reference):
                g.add_(r, alpha=-factor)
        self.reference = None
        self.replay_seconds += clock(self.device) - start

    @torch.no_grad()
    def build_prototypes(self):
        x, y = self.memory.data["x"], self.memory.data["y"]
        parts = []
        for block in x.split(self.cfg["score_batch"]):
            z = self.model.features(self.transform(block.to(self.device), train=False))
            parts.append(F.normalize(z, dim=1).cpu())
        z = torch.cat(parts)
        means = [z[y == c].mean(0) for c in range(self.model.head.out_features)]
        self.model.prototypes = F.normalize(torch.stack(means), dim=1).to(self.device)

    def consolidate(self, dataset):
        """Empirical Fisher via per-example gradients on a seeded current-task subset."""
        m = min(len(dataset), self.cfg["fisher_samples"])
        rng = torch.Generator().manual_seed(self.cfg["seed"] + self.model.head.out_features)
        indices = torch.randperm(len(dataset), generator=rng)[:m]
        params = dict(self.model.named_parameters())
        updated = {k: torch.zeros_like(p) for k, p in params.items()}
        for idx in indices.tolist():
            image, label = dataset[idx]
            x = self.transform(image.unsqueeze(0).to(self.device), train=False)
            logp = self.model(x).log_softmax(1)[0, int(label)]
            gradients = torch.autograd.grad(logp, list(params.values()))
            for k, g in zip(params, gradients):
                updated[k].addcmul_(g, g, value=1 / m)
        for k, old in self.fisher.items():
            updated[k][:len(old)].add_(old, alpha=self.cfg["fisher_decay"])
        self.fisher = updated
        self.anchor = {k: p.detach().clone() for k, p in params.items()}

    def loss(self, x, y):
        cfg = self.cfg
        z = self.model(x)
        objective = (self.binary_distillation(x, y, z) if self.name == "icarl"
                     else F.cross_entropy(z, y))
        if self.teacher is not None and self.name != "icarl":
            weight = cfg["lwf_weight"] if self.name == "lwf" else cfg["kd_weight"]
            objective = objective + weight * distill(z, self.teacher(x), cfg["temperature"])
        if self.fisher:
            penalty = sum((self.fisher[k] * (p[:len(self.anchor[k])] - self.anchor[k]).square()).sum()
                          for k, p in self.model.named_parameters())
            objective = objective + 0.5 * cfg["ewc_lambda"] * penalty
        if self.memory is not None and len(self.memory):
            start = clock(self.device)
            batch = self.memory.sample()
            images = self.transform(batch["x"].to(self.device), train=self.name != "derpp")
            labels = batch["y"].to(self.device)
            if self.name == "agem":
                with torch.autocast(self.device.type, enabled=False):
                    ref_loss = F.cross_entropy(self.model(images.float()), labels)
                    self.reference = torch.autograd.grad(ref_loss, tuple(self.model.parameters()))
            else:
                pred = self.model(images)
            if self.name == "icarl":
                objective = objective + cfg["replay_weight"] * self.binary_distillation(images, labels, pred)
            elif self.name == "derpp":
                saved = batch["logits"].to(self.device)
                mask = batch["mask"].to(self.device)
                errors = (pred[:, :saved.size(1)].float() - saved).square()
                mse = ((errors * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()
                objective = objective + cfg["der_alpha"] * mse + cfg["der_beta"] * F.cross_entropy(pred, labels)
            elif self.name != "agem":
                objective = objective + cfg["replay_weight"] * F.cross_entropy(pred, labels)
            self.replayed += len(labels)
            self.replay_seconds += clock(self.device) - start
        return objective

    def finish(self, dataset):
        self.model.eval()
        if self.name == "ewc":
            self.consolidate(dataset)
        if self.memory is not None:
            start = clock(self.device)
            self.memory.update(self.model, dataset, self.transform, self.device,
                               self.model.head.out_features)
            if self.name == "icarl":
                if len(self.memory) < self.model.head.out_features:
                    raise ValueError("iCaRL requires at least one retained item per class")
                self.build_prototypes()
            self.replay_seconds += clock(self.device) - start

    def stats(self):
        memory = (self.memory.stats() if self.memory is not None else
                  dict(counts={}, priorities=[], items=0, bytes=0, breakdown={}))
        copies = size_bytes(self.teacher.state_dict()) if self.teacher is not None else 0
        regularizer = size_bytes((self.fisher, self.anchor))
        embeddings = size_bytes(self.model.prototypes)
        return dict(memory=memory, teacher_bytes=copies, regularizer_bytes=regularizer,
                    prototype_bytes=embeddings,
                    total_bytes=memory["bytes"] + copies + regularizer + embeddings,
                    model_bytes=size_bytes(self.model.state_dict()),
                    replay_seconds=self.replay_seconds, replayed=self.replayed)

    def state_dict(self):
        return {"memory": self.memory.state_dict() if self.memory is not None else {},
                "fisher": self.fisher, "anchor": self.anchor, "prototypes": self.model.prototypes}

    def load_state_dict(self, state):
        if state.get("prototypes") is not None:
            self.model.prototypes = state["prototypes"].to(self.device)
        for field in ("fisher", "anchor"):
            setattr(self, field, {k: v.to(self.device) for k, v in state.get(field, {}).items()})
        if self.memory is not None:
            self.memory.load_state_dict(state["memory"])
