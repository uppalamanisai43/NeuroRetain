"""Local artifact access shared by the Streamlit and FastAPI clients."""
import io
import zipfile
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor

from .config import resolve
from .data import transform_batch
from .models import Network

MAX_UPLOAD = 8 * 1024 * 1024


def export_run(path):
    """Return a portable results archive. Keep replay pixels and weights private."""
    path = Path(path)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for pattern in ("*.json", "*.jsonl", "embeddings.npz", "figures/*.png", "figures/*.svg"):
            for item in sorted(path.glob(pattern)):
                if item.is_file() and item.resolve().is_relative_to(path.resolve()):
                    z.write(item, item.relative_to(path).as_posix())
    return out.getvalue()


def load_predictor(path):
    checkpoint = Path(path) / "checkpoint.pt"
    if checkpoint.is_symlink():
        raise ValueError("Checkpoint must be a local file")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = resolve(state["config"])
    width = state["model"]["head.weight"].shape[0]
    with torch.random.fork_rng(devices=[]):
        model = Network(cfg, state["shape"], width)
    model.load_state_dict(state["model"])
    model.prototypes = state["learner"].get("prototypes")
    return model.eval(), cfg, state["shape"], state["order"][:width], state["classes"]


@torch.inference_mode()
def predict(path, image: bytes, top_k: int = 5):
    if not image or len(image) > MAX_UPLOAD or not 1 <= top_k <= 200:
        raise ValueError("Supply an image up to 8 MiB and a top_k between 1 and 200")
    try:
        with Image.open(io.BytesIO(image), formats=["PNG", "JPEG", "WEBP", "BMP"]) as im:
            if im.width * im.height > 16_000_000:
                raise ValueError("Image exceeds 16 megapixels")
            source = ImageOps.exif_transpose(im).copy()
    except (OSError, Image.DecompressionBombError, SyntaxError) as error:
        raise ValueError("Unreadable image. Choose a PNG, JPEG, BMP or WebP file.") from error
    model, cfg, (channels, h, w), order, names = load_predictor(path)
    scaled = source.convert("L" if channels == 1 else "RGB").resize((w, h), Image.Resampling.BILINEAR)
    x = transform_batch(pil_to_tensor(scaled).unsqueeze(0), cfg)
    p = model(x).softmax(dim=1)[0]
    values, idx = torch.topk(p, min(top_k, len(order)))
    return [dict(label=names[order[i]], class_id=order[i], probability=v)
            for i, v in zip(idx.tolist(), values.tolist())]
