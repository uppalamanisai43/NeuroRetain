"""Task-local byte images, immutable split assignments and separate evaluation data."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def class_order(n: int, seed: int, order: Sequence[int] | None = None) -> list[int]:
    """Map a classifier column to an original dataset class."""
    if order is None:
        return np.random.default_rng(seed).permutation(n).tolist()
    if any(type(i) is not int for i in order) or sorted(order) != list(range(n)):
        raise ValueError(f"class_order must be a permutation of 0 through {n - 1}")
    return list(order)


def corrupt_labels(labels, columns, noise, rng):
    """Uniform symmetric corruption to *other* labels in the current task."""
    if not 0 <= noise <= 1:
        raise ValueError("noise must be between 0 and 1")
    result = np.asarray(labels, dtype=np.int64).copy()
    if noise == 0:
        return result
    if len(columns) < 2:
        raise ValueError("Within-task noise requires at least two classes per task")
    count = round(noise * len(result))
    indices = rng.choice(len(result), count, replace=False)
    # Nonzero cyclic shifts are in one-to-one correspondence with alternatives.
    shifts = rng.integers(1, len(columns), size=count)
    result[indices] = (result[indices] - columns[0] + shifts) % len(columns) + columns[0]
    return result


def transform_batch(x: torch.Tensor, cfg: dict, train: bool = False) -> torch.Tensor:
    """Convert raw BCHW bytes on the target device without modifying replay data."""
    if x.ndim != 4 or x.dtype != torch.uint8:
        raise ValueError("Expected raw uint8 images in BCHW format")
    if train and cfg.get("augment", False):
        batch, _, h, w = x.shape
        pad = cfg.get("crop_padding", 2)
        if pad:
            padded = F.pad(x, (pad, pad, pad, pad))
            offsets = torch.randint(2 * pad + 1, (2, batch, 1, 1), device=x.device)
            rows = offsets[0] + torch.arange(h, device=x.device)[:, None]
            cols = offsets[1] + torch.arange(w, device=x.device)
            index = torch.arange(batch, device=x.device)[:, None, None]
            x = padded.permute(0, 2, 3, 1)[index, rows, cols].permute(0, 3, 1, 2)
        probability = cfg.get("flip_probability", 0.5)
        if x.size(1) == 3 and probability:
            flip = torch.rand(batch, 1, 1, 1, device=x.device) < probability
            x = torch.where(flip, x.flip(-1), x)
    # Fixed bounds avoid fitting statistics on unseen classes or held-out images.
    return x.float().div_(255.0)


class TaskView(Dataset):
    """Index only the specified split and emit one label per image."""

    def __init__(self, images, indices, targets):
        self._images = images
        self.indices = indices
        self.targets = targets

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self._images[int(self.indices[index])], int(self.targets[index])


def _cap(cfg, key):
    value = cfg.get(key)
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError(f"{key} must be null or a positive integer")
    return value


def _rng(seed, purpose, index):
    return np.random.default_rng(np.random.SeedSequence([seed, purpose, index]))


class Stream:
    def __init__(self, cfg, classes, shape, train_data, test_data):
        self.cfg = dict(cfg)
        self.classes = list(classes)
        self.shape = tuple(shape)
        n = len(classes)
        seed = cfg.get("seed", 0)
        order_seed = cfg.get("order_seed")
        self.order = class_order(n, seed if order_seed is None else order_seed,
                                 cfg.get("class_order"))
        tasks = cfg.get("tasks", 5)
        if type(tasks) is not int or not 1 <= tasks <= n:
            raise ValueError(f"tasks must be between 1 and {n}")
        self.tasks = [a.tolist() for a in np.array_split(np.arange(n), tasks)]
        fraction = cfg.get("val_fraction", 0.1)
        if not 0 <= fraction < 1:
            raise ValueError("val_fraction must be in [0, 1)")
        n_train = _cap(cfg, "train_per_class")
        n_test = _cap(cfg, "test_per_class")
        train_x, train_y = train_data
        test_x, test_y = test_data
        train_y, test_y = np.asarray(train_y), np.asarray(test_y)
        self._views = {"train": [], "val": [], "test": []}
        for task, columns in enumerate(self.tasks):
            parts = {key: [] for key in self._views}
            for column in columns:
                original = self.order[column]
                indices = np.flatnonzero(train_y == original)
                held_out = np.flatnonzero(test_y == original)
                if len(indices) < 1 + int(fraction > 0) or not len(held_out):
                    raise ValueError(f"Insufficient images for class {original}")
                _rng(seed, 0, original).shuffle(indices)
                _rng(seed, 1, original).shuffle(held_out)
                val_size = 0
                if fraction > 0:
                    val_size = min(len(indices) - 1, max(1, round(len(indices) * fraction)))
                parts["val"].append(indices[:val_size])
                parts["train"].append(indices[val_size:][:n_train])
                parts["test"].append(held_out[:n_test])
            for split, groups in parts.items():
                targets = np.repeat(columns, [len(g) for g in groups])
                if split == "train":
                    targets = corrupt_labels(targets, columns, cfg.get("noise", 0),
                                             _rng(seed, 2, task))
                images = test_x if split == "test" else train_x
                self._views[split].append(TaskView(images, np.concatenate(groups), targets))

    def train(self, task):
        return self._views["train"][task]

    def val(self, task):
        return self._views["val"][task]

    def test(self, task):
        return self._views["test"][task]

    def transform(self, x, train=False):
        return transform_batch(x, self.cfg, train)


class _Jpegs:
    """Decode only requested Tiny ImageNet samples. Some are grayscale."""

    def __init__(self, files):
        self.files = files

    def __getitem__(self, index):
        from PIL import Image
        from torchvision.transforms.functional import pil_to_tensor

        with Image.open(self.files[index]) as image:
            if image.size != (64, 64):
                raise ValueError(f"Expected a 64×64 image at {self.files[index]}")
            return pil_to_tensor(image.convert("RGB"))


_TINY_COUNTS = (200, 500, 50)  # classes, training and evaluation images per class


def _tiny_stream(cfg, root, download):
    from torchvision.datasets.utils import download_and_extract_archive

    folder = root / "tiny-imagenet-200"
    manifest = folder / "wnids.txt"
    if not manifest.is_file() and download:
        filename = "tiny-imagenet-200.zip"
        checksum = "90528d7ca1a48142e341f4ef8d21d0de"
        try:
            download_and_extract_archive("https://cs231n.stanford.edu/" + filename,
                                         root, filename=filename, md5=checksum)
        except (OSError, RuntimeError):
            download_and_extract_archive("https://zenodo.org/records/10720917/files/" + filename,
                                         root, filename=filename, md5=checksum)
    if not manifest.is_file():
        raise FileNotFoundError(f"Expected {manifest}. Extract the archive or set download=true")
    n, n_train, n_eval = _TINY_COUNTS
    wnids = sorted(manifest.read_text(encoding="utf8").split())
    if (len(wnids) != n or len(set(wnids)) != n or
            any(not re.fullmatch(r"n[0-9]{8}", w) for w in wnids)):
        raise ValueError(f"Expected {n} unique WordNet IDs in {manifest}")
    words = folder / "words.txt"
    names = {}
    if words.is_file():
        for line in words.read_text(encoding="utf8", errors="replace").splitlines():
            wnid, _, phrase = line.partition("\t")
            names[wnid] = phrase.split(",")[0].strip()
    labels = [f"{names[w]} ({w})" if names.get(w) else w for w in wnids]
    train, test = [], []
    by_class = {w: [] for w in wnids}
    annotated = set()
    # The challenge test directory is unlabeled. Reserve all labeled official
    # validation images for evaluation and derive model selection data from train.
    annotations = folder / "val" / "val_annotations.txt"
    for line in annotations.read_text(encoding="utf8").splitlines():
        filename, wnid, *_ = line.split()
        if (wnid not in by_class or filename in annotated or
                not re.fullmatch(r"val_[0-9]+\.JPEG", filename)):
            raise ValueError(f"Invalid or repeated validation row in {annotations}")
        annotated.add(filename)
        by_class[wnid].append(folder / "val" / "images" / filename)
    for wnid in wnids:
        images = sorted((folder / "train" / wnid / "images").glob("*.JPEG"))
        if len(images) != n_train or len(by_class[wnid]) != n_eval:
            raise ValueError(f"Incomplete Tiny ImageNet data for {wnid} in {folder}")
        train.extend(images)
        test.extend(sorted(by_class[wnid]))
    return Stream(cfg, labels, (3, 64, 64),
                  (_Jpegs(train), np.repeat(np.arange(n), n_train)),
                  (_Jpegs(test), np.repeat(np.arange(n), n_eval)))


def make_stream(cfg: dict) -> Stream:
    from torchvision import datasets

    root = Path(cfg.get("data_dir", "data")).expanduser()
    download = cfg.get("download", True)
    name = cfg.get("dataset", "mnist")
    if name == "tiny_imagenet":
        return _tiny_stream(cfg, root, download)

    class FashionMNIST(datasets.FashionMNIST):
        # Use the upstream HTTPS mirror while preserving torchvision's cache path.
        mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
                   "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"]

    sources = {"mnist": datasets.MNIST, "fashion_mnist": FashionMNIST,
               "cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}
    if name not in sources:
        raise ValueError(f"Unknown dataset {name!r}")

    def load(train):
        ds = sources[name](root, train=train, download=download)
        if name in ("mnist", "fashion_mnist"):
            x = ds.data.unsqueeze(1)
        else:
            x = torch.from_numpy(ds.data).permute(0, 3, 1, 2)
        return (x, ds.targets), ds.classes

    train, classes = load(True)
    test, _ = load(False)
    if name == "mnist":
        classes = [str(i) for i in range(10)]
    return Stream(cfg, classes, train[0].shape[1:], train, test)
