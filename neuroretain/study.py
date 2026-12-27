"""Sequential YAML grids with stable identifiers and task-boundary recovery."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import yaml

from . import store
from .config import load, resolve
from .engine import run


def grid(file):
    path = Path(file)
    spec = yaml.safe_load(path.read_text(encoding="utf8"))
    if set(spec) - {"base", "fixed", "grid"}:
        raise ValueError("A study accepts base, fixed, grid")
    base = load(path.parent / spec["base"]) | spec.get("fixed", {})
    axes = spec["grid"]
    if not axes or not all(isinstance(v, list) and v for v in axes.values()):
        raise ValueError("Provide at least one nonempty list of sweep values")
    configs = []
    for vals in product(*axes.values()):
        cfg = resolve(base | dict(zip(axes, vals)))
        suffix = sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
        name = f"{cfg['dataset']}-{cfg['algorithm']}-{cfg['seed']}-{suffix}"
        configs.append((name, cfg))
    if len({k for k, _ in configs}) != len(configs):
        raise ValueError("Duplicate conditions in grid")
    return configs


def sweep(path, root, dry_run=False):
    cases = grid(path)
    print(f"{len(cases)} configurations", flush=True)
    if dry_run:
        for name, cfg in cases:
            print(name, json.dumps(cfg))
        return
    from .plots import plot_comparison
    paths = []
    for name, cfg in cases:
        out = store.run_path(root, name)
        if not out.exists():
            run(cfg, root, name)
        elif store.read(out / "config.json") != cfg:
            raise RuntimeError(f"Existing configuration mismatch at {out}")
        elif (out / "checkpoint.pt").exists():
            status = {row["id"]: row["status"] for row in store.experiments(root)}
            if status.get(name) != "complete":
                run(resume=out / "checkpoint.pt")
        else:
            raise RuntimeError(f"No committed task in {out}. Move that failed run aside before retrying.")
        paths.append(out)
    plot_comparison(paths, Path(root) / "reports" / Path(path).stem)
