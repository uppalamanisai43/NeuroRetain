"""One active classifier. Column i always corresponds to class order[i]."""
import math
import torch
from torch import nn


class Network(nn.Module):
    def __init__(self, cfg, shape, classes):
        super().__init__()
        name, width = cfg["model"], cfg["hidden"]
        if name == "mlp":
            self.encoder = nn.Sequential(
                nn.Flatten(), nn.Linear(math.prod(shape), width), nn.ReLU(),
                nn.Linear(width, width), nn.ReLU())
        elif name == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv2d(shape[0], 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, width, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
            width *= 4
        elif name in ("resnet18", "resnet34"):
            from torchvision import models
            net = getattr(models, name)(weights=None)
            net.conv1 = nn.Conv2d(shape[0], 64, 3, stride=1, padding=1, bias=False)
            net.maxpool = nn.Identity()
            width = net.fc.in_features
            net.fc = nn.Identity()
            self.encoder = net
        elif name == "mobilenet_v3":
            from torchvision.models import mobilenet_v3_small
            net = mobilenet_v3_small(weights=None)
            net.features[0][0] = nn.Conv2d(shape[0], 16, 3, stride=1, padding=1, bias=False)
            width = net.classifier[0].in_features
            net.classifier = nn.Identity()
            self.encoder = net
        else:
            raise ValueError(f"Unknown model {name}")
        self.head = nn.Linear(width, classes)
        self.register_buffer("prototypes", None, persistent=False)

    def features(self, x):
        return self.encoder(x)

    def classify(self, features):
        if not self.training and self.prototypes is not None:
            return -torch.cdist(nn.functional.normalize(features, dim=1), self.prototypes).square()
        return self.head(features)

    def forward(self, x):
        return self.classify(self.features(x))

    @torch.no_grad()
    def expand(self, classes, optimizer):
        """Preserve old rows, optimizer moments, parameter groups and LR schedule."""
        old = self.head
        if classes < old.out_features:
            raise ValueError("Cannot shrink the active class set")
        if classes == old.out_features:
            return
        head = nn.Linear(old.in_features, classes, device=old.weight.device,
                         dtype=old.weight.dtype)
        for before, after in zip(old.parameters(), head.parameters()):
            after[:len(before)].copy_(before)
            found = False
            for group in optimizer.param_groups:
                for i, parameter in enumerate(group["params"]):
                    if parameter is before:
                        group["params"][i] = after
                        found = True
            if not found:
                raise ValueError("Optimizer does not own the head")
            if before in optimizer.state:
                state = optimizer.state.pop(before)
                for k, v in state.items():
                    if torch.is_tensor(v) and v.shape == before.shape:
                        expanded = torch.zeros_like(after)
                        expanded[:len(before)].copy_(v)
                        state[k] = expanded
                optimizer.state[after] = state
        self.head = head
