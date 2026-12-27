"""Self-contained fixtures exercise torchvision's dataset parsers offline."""
import pickle
import shutil
import struct

import numpy as np
import pytest
import torch

from neuroretain.data import class_order, make_stream, transform_batch


@pytest.fixture
def idx_config(tmp_path):
    folder = tmp_path / "MNIST" / "raw"
    folder.mkdir(parents=True)
    for split, size, offset in (("train", 100, 0), ("t10k", 40, 150)):
        pixels = np.arange(offset, offset + size, dtype=np.uint8)[:, None, None]
        pixels = np.broadcast_to(pixels, (size, 28, 28))
        labels = np.arange(size, dtype=np.uint8) % 10
        (folder / f"{split}-images-idx3-ubyte").write_bytes(
            struct.pack(">4I", 2051, size, 28, 28) + pixels.tobytes()
        )
        (folder / f"{split}-labels-idx1-ubyte").write_bytes(
            struct.pack(">2I", 2049, size) + labels.tobytes()
        )
    return dict(dataset="mnist", data_dir=str(tmp_path), seed=22, val_fraction=0.2,
                tasks=3, download=False)


def test_order_and_invalid_permutations():
    assert class_order(10, 8) == class_order(10, 8)
    assert class_order(10, 8) != class_order(10, 9)
    assert class_order(3, 8, [1, 2, 0]) == [1, 2, 0]
    for order in ([1, 0], [1, 2, 1], [1, 3, 0], [1.0, 2, 0]):
        with pytest.raises(ValueError):
            class_order(3, 8, order)


def test_parser_split_integrity_and_classifier_columns(idx_config):
    stream = make_stream(idx_config)
    assert stream.shape == (1, 28, 28)
    assert stream.tasks == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
    observed = set()
    for task, columns in enumerate(stream.tasks):
        for view, per_class, offset in ((stream.train(task), 8, 0),
                                         (stream.val(task), 2, 0),
                                         (stream.test(task), 4, 150)):
            assert len(view) == per_class * len(columns)
            for x, y in view:
                assert tuple(x.shape) == stream.shape and x.dtype == torch.uint8
                pixel = int(x[0, 0, 0])
                assert y in columns and (pixel - offset) % 10 == stream.order[y]
                assert offset <= pixel < offset + (40 if offset else 100)
                assert pixel not in observed
                observed.add(pixel)
    assert len(observed) == 140


def test_noise_is_reproducible_task_local_and_train_only(idx_config):
    clean = make_stream(idx_config)
    cfg = {**idx_config, "noise": 0.4}
    noisy, repeat = make_stream(cfg), make_stream(cfg)
    for task, columns in enumerate(clean.tasks):
        for view in ("train", "val", "test"):
            a, b, c = [getattr(obj, view)(task) for obj in (clean, noisy, repeat)]
            assert np.array_equal(a.indices, b.indices)
            assert np.array_equal(b.indices, c.indices)
            assert np.array_equal(b.targets, c.targets)
            assert set(b.targets) <= set(columns)
            assert (a.targets != b.targets).sum() == (
                round(len(a) * 0.4) if view == "train" else 0
            )
    with pytest.raises(ValueError, match="noise"):
        make_stream({**cfg, "tasks": 10})


def test_subsampling_does_not_change_validation_or_order(idx_config):
    full = make_stream(idx_config)
    small = make_stream({**idx_config, "train_per_class": 3, "test_per_class": 2})
    assert full.order == small.order
    for task, columns in enumerate(full.tasks):
        assert len(small.train(task)) == 3 * len(columns)
        assert len(small.test(task)) == 2 * len(columns)
        assert np.array_equal(full.val(task).indices, small.val(task).indices)
        assert set(small.train(task).indices) <= set(full.train(task).indices)
        assert set(small.test(task).indices) <= set(full.test(task).indices)


def test_only_train_augments_and_raw_preserved():
    raw = torch.full((12, 1, 28, 28), 255, dtype=torch.uint8)
    cfg = {"dataset": "mnist", "augment": True}
    transformed = transform_batch(raw, cfg)
    assert transformed.dtype == torch.float32 and transformed.eq(1).all()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        augmented = transform_batch(raw, cfg, train=True)
        torch.manual_seed(21)
        assert torch.equal(augmented, transform_batch(raw, cfg, train=True))
    assert augmented.shape == raw.shape and augmented.eq(0).any()
    assert raw.eq(255).all()


def test_fashion_idx_cache_uses_separate_directory(idx_config, tmp_path):
    shutil.copytree(tmp_path / "MNIST", tmp_path / "FashionMNIST")
    stream = make_stream({**idx_config, "dataset": "fashion_mnist"})
    assert len(stream.classes) == 10 and stream.classes[0] == "T-shirt/top"
    assert stream.test(0)[0][0].shape == (1, 28, 28)


@pytest.mark.parametrize("name,count,key", [
    ("cifar10", 10, "labels"), ("cifar100", 100, "fine_labels"),
])
def test_cifar_parser_and_rgb_layout(monkeypatch, tmp_path, name, count, key):
    from torchvision import datasets
    from torchvision.datasets.utils import calculate_md5

    parser = getattr(datasets, name.upper())
    folder = tmp_path / parser.base_folder
    folder.mkdir()

    def write_batch(filename, payload):
        path = folder / filename
        path.write_bytes(pickle.dumps(payload))
        return calculate_md5(path)

    for split, size, base in (("train", 4, 0), ("test", 2, 150)):
        labels = list(range(count)) * size
        pixels = np.zeros((len(labels), 3, 32, 32), dtype=np.uint8)
        pixels[:, :, :, :] = np.arange(base, base + 3, dtype=np.uint8)[None, :, None, None]
        digest = write_batch(split, {key: labels, "data": pixels.reshape(len(labels), -1)})
        monkeypatch.setattr(parser, split + "_list", [[split, digest]])
    names = [f"category_{i}" for i in range(count)]
    digest = write_batch(parser.meta["filename"], {parser.meta["key"]: names})
    monkeypatch.setattr(parser, "meta", {**parser.meta, "md5": digest})
    stream = make_stream(dict(dataset=name, data_dir=tmp_path, download=False, tasks=5))
    assert stream.classes == names
    assert stream.shape == (3, 32, 32)
    assert stream.train(1)[0][0][:, 0, 0].tolist() == [0, 1, 2]
    assert stream.test(1)[0][0][:, 0, 0].tolist() == [150, 151, 152]


def test_tiny_imagenet_annotations_and_grayscale_conversion(monkeypatch, tmp_path):
    from PIL import Image

    monkeypatch.setattr("neuroretain.data._TINY_COUNTS", (2, 3, 1))
    folder = tmp_path / "tiny-imagenet-200"
    (folder / "val" / "images").mkdir(parents=True)
    (folder / "wnids.txt").write_text("n00000002\nn00000001\n")
    (folder / "words.txt").write_text("n00000001\tshirt, top\n")
    rows = []
    for i, wnid in enumerate(["n00000002", "n00000001"]):
        images = folder / "train" / wnid / "images"
        images.mkdir(parents=True)
        for j in range(3):
            Image.new("L", (64, 64), color=i + 1).save(images / f"{wnid}_{j}.JPEG")
        filename = f"val_{i}.JPEG"
        Image.new("RGB", (64, 64), color=(i + 90,) * 3).save(folder / "val" / "images" / filename)
        rows.append(f"{filename}\t{wnid}\t0\t0\t63\t63")
    annotation = folder / "val" / "val_annotations.txt"
    annotation.write_text("\n".join(rows))
    cfg = dict(dataset="tiny_imagenet", data_dir=tmp_path, download=False,
               class_order=[0, 1], tasks=2)
    stream = make_stream(cfg)
    assert stream.classes == ["shirt (n00000001)", "n00000002"]
    assert stream.shape == (3, 64, 64)
    assert stream.train(0)[0][0][:, 0, 0].tolist() == [2, 2, 2]
    assert stream.val(1)[0][0].eq(1).all()
    assert stream.test(0)[0][0].eq(91).all()
    assert stream.test(1)[0][0].eq(90).all()
    annotation.write_text("\n".join(rows + rows))
    with pytest.raises(ValueError, match="repeated"):
        make_stream(cfg)


def test_rgb_flip_is_train_only():
    cfg = dict(crop_padding=0, augment=True, flip_probability=1)
    x = torch.arange(36, dtype=torch.uint8).reshape(1, 3, 3, 4)
    assert torch.equal(transform_batch(x, cfg), x.float() / 255)
    assert torch.equal(transform_batch(x, cfg, train=True), x.flip(-1).float() / 255)
