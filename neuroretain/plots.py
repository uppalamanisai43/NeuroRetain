"""Generate static, headless figures and statistics from recorded runs."""

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from scipy.stats import t
from sklearn.decomposition import PCA


INK = "#172B44"
TEAL = "#007D79"
PURPLE = "#5949B4"
MUTED = "#526679"
PALETTE = [TEAL, PURPLE, "#B04E26", "#1765A1", "#AE3772", "#577B2C", "#824E36", "#3086A4", "#655063"]
NAMES = {
    "finetune": "Fine-tuning", "fine_tuning": "Fine-tuning", "er": "ER",
    "afamr": "AFAMR", "ewc": "EWC", "lwf": "LwF", "derpp": "DER++",
    "joint": "Joint", "icarl": "iCaRL", "agem": "A-GEM",
}
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
    "axes.edgecolor": "#AEBCCA", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "svg.fonttype": "none", "svg.hashsalt": "neuroretain", "legend.frameon": False,
}


def _load(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    rows = json.loads((path / "history.json").read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"No evaluated tasks in {path}")
    return cfg, rows


def _algorithm(name):
    return NAMES.get(name, name.replace("_", " ").title())


def _canvas(title, subtitle, size=(7.2, 4.7)):
    fig = Figure(figsize=size, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    fig.subplots_adjust(left=0.13, right=0.95, bottom=0.16, top=1 - 1.02 / size[1])
    fig.text(0.06, 1 - 0.34 / size[1], title, size=15, weight="bold", ha="left")
    fig.text(0.06, 1 - 0.61 / size[1], subtitle, size=9, color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4EBF1", linewidth=0.8)
    return fig, ax


def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "svg"):
        fig.savefig(out / f"{name}.{fmt}", format=fmt, dpi=300, bbox_inches="tight",
                    pad_inches=0.19, metadata={"Date": None})
    fig.clear()


def _percent(ax):
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def _heatmap(data, out, name, title, subtitle, xlabel, ylabel, first):
    n = len(data)
    size = min(10.5, max(6.4, n * 0.47))
    fig, ax = _canvas(title, subtitle, (size + 0.6, size))
    ax.grid(False)
    ax.set_facecolor("#F1F5F8")
    sns.heatmap(data, ax=ax, cmap=sns.light_palette(TEAL, as_cmap=True),
                vmin=0, vmax=1, annot=n <= 12, fmt=".1%", square=True,
                linewidths=0.5 if n <= 20 else 0,
                cbar_kws={"format": PercentFormatter(1), "shrink": 0.85})
    indices = np.arange(0, n, max(1, int(np.ceil(n / 18))))
    ax.set_xticks(indices + 0.5, indices + first, rotation=0)
    ax.set_yticks(indices + 0.5, indices + first, rotation=0)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    _save(fig, out, name)


def _plot_embeddings(path, out, subtitle, seed):
    if not (path / "embeddings.npz").is_file():
        return
    with np.load(path / "embeddings.npz", allow_pickle=False) as data:
        features, labels = data["features"], data["labels"]
    if min(features.shape) < 2 or not np.any(np.ptp(features, axis=0)):
        return
    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(features)
    fig, ax = _canvas(f"Test features in two dimensions  ·  n = {len(labels):,}", subtitle)
    classes = np.unique(labels)
    colors = sns.color_palette("colorblind" if len(classes) <= 10 else "husl", len(classes))
    for c, color in zip(classes, colors):
        points = coords[labels == c]
        ax.scatter(*points.T, s=13, color=color, alpha=0.7, edgecolors="none", label=str(c))
    if len(classes) <= 20:
        ax.legend(title="Class", loc="upper left", bbox_to_anchor=(1.01, 1), ncol=1 + (len(classes) > 10))
    else:
        ax.text(1, 1.02, "Color indicates class", transform=ax.transAxes, ha="right", color=MUTED)
    v1, v2 = pca.explained_variance_ratio_
    ax.set(xlabel=f"PC 1 ({v1:.1%} of variance)", ylabel=f"PC 2 ({v2:.1%} of variance)")
    _save(fig, out, "embeddings")


@mpl.rc_context(STYLE)
def plot_run(path):
    """Regenerate only the figures supported by this run's observed data."""
    path = Path(path)
    cfg, rows = _load(path)
    out = path / "figures"
    title = (f"{cfg['dataset'].upper()}   /   {_algorithm(cfg['algorithm'])}   /   "
             f"{cfg['model']}   /   seed {cfg['seed']}   /   {cfg.get('noise', 0):.0%} training noise")
    steps = [row["task"] for row in rows]
    for field, heading, ylabel, color in (
        ("accuracy", "Average accuracy on seen tasks", "Mean accuracy", TEAL),
        ("forgetting", "Forgetting on previous tasks", "Mean forgetting", PURPLE),
    ):
        fig, ax = _canvas(heading, title)
        values = [row[field] for row in rows]
        ax.plot(steps, values, color=color, marker="o", lw=2, ms=5)
        ax.set_xticks(steps[::max(1, int(np.ceil(len(rows) / 15)))])
        ax.set(xlabel="Tasks learned", ylabel=ylabel)
        if field == "accuracy":
            ax.set_ylim(0, 1.03)
        else:
            ax.axhline(0, color=MUTED, lw=0.9)
            ax.set_ylim(min(-0.02, min(values) - 0.04), max(0.05, max(values) + 0.04))
        _percent(ax)
        _save(fig, out, field)
    matrix = np.full((len(rows), len(rows)), np.nan)
    for i, row in enumerate(rows):
        matrix[i, : i + 1] = row["scores"]
    _heatmap(matrix, out, "accuracy_matrix", "Task accuracy after each training stage",
             title, "Test task", "Tasks learned", 1)
    cm = np.asarray(rows[-1]["confusion"])
    _heatmap(cm / cm.sum(axis=1, keepdims=True), out, "confusion",
             "Confusion matrix by true class", title, "Predicted class index", "True class index", 0)
    losses = [v for row in rows for v in row["losses"]]
    if losses:
        fig, ax = _canvas("Training loss across tasks", title)
        for end in np.cumsum([len(row["losses"]) for row in rows])[:-1]:
            ax.axvline(end + 0.5, color="#BAC6CF", lw=0.7, ls="--")
        ax.plot(range(1, len(losses) + 1), losses, color=TEAL, lw=2, marker="o", ms=4)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlabel="Epoch across tasks", ylabel="Mean training loss")
        _save(fig, out, "loss")
    memory = rows[-1]["memory"]
    scores = memory.get("priorities", [])
    if len(scores):
        fig, ax = _canvas("Distribution of replay priorities", title)
        ax.hist(scores, bins=min(32, max(5, int(np.sqrt(len(scores))))),
                color=PURPLE, edgecolor="white")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlabel="Priority", ylabel="Stored examples")
        _save(fig, out, "priorities")
    counts = memory.get("counts", {})
    if counts:
        fig, ax = _canvas("Memory allocation by class", title)
        idx = np.arange(len(cm))
        ax.bar(idx, [counts.get(str(c), 0) for c in idx], color=TEAL, width=0.8)
        ax.set_xticks(idx[::max(1, int(np.ceil(len(cm) / 18)))])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlabel="Class index", ylabel="Stored examples")
        _save(fig, out, "memory_classes")
    _plot_embeddings(path, out, title, cfg["seed"])
    return out


_GROUP = ["protocol", "dataset", "model", "tasks", "algorithm", "noise",
          "capacity", "byte_budget", "ablation"]
_METRICS = ["accuracy", "current_accuracy", "forgetting", "bwt", "macro_f1",
            "latency_ms", "train_seconds", "replay_seconds", "replay_bytes",
            "total_bytes", "model_bytes", "gpu_peak_bytes", "items"]
_IGNORE = set(_GROUP[4:]) | {"data_dir", "download", "seed", "mlflow", "mlflow_uri",
                            "figures", "keep_all"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def _record(path):
    cfg, rows = _load(path)
    if len(rows) != cfg["tasks"] or rows[-1]["task"] != cfg["tasks"]:
        raise ValueError(f"Comparison requires a completed run: {path}")
    # Fill historical defaults for newly introduced, unused method settings.
    from .config import DEFAULTS
    protocol_data = {k: v for k, v in (DEFAULTS | cfg).items() if k not in _IGNORE}
    meta_file = Path(path) / "metadata.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        protocol_data["runtime"] = {k: meta.get(k) for k in
                                    ("device", "gpu", "platform", "python", "torch", "numpy")}
    protocol = _digest(protocol_data)
    last, memory = rows[-1], rows[-1]["memory"]
    return {
        "run": Path(path).name, "protocol": protocol, "seed": cfg["seed"],
        **{key: cfg[key] for key in ("dataset", "model", "tasks", "algorithm", "capacity")},
        "ablation": cfg.get("ablation", "full"), "noise": cfg.get("noise", 0.0),
        "byte_budget": cfg.get("byte_budget"),
        **{key: last[key] for key in _METRICS[:6]},
        "train_seconds": sum(row["train_seconds"] for row in rows),
        "replay_seconds": sum(row["replay_seconds"] for row in rows),
        "items": memory["items"], "replay_bytes": memory["bytes"],
        "total_bytes": last.get("total_bytes", memory["bytes"]),
        "model_bytes": last.get("model_bytes"),
        "gpu_peak_bytes": max((row["gpu_peak_bytes"] for row in rows
                               if row.get("gpu_peak_bytes") is not None), default=None),
    }


def interval(values):
    """Independent-seed mean, sample SD and two-sided 95% Student t interval."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    mean = float(a.mean()) if n else np.nan
    sd = float(a.std(ddof=1)) if n > 1 else np.nan
    half = float(t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
    return dict(n=n, mean=mean, sd=sd, low=mean - half, high=mean + half)


def _by_seed(raw):
    # Repeating a command cannot turn one seed into multiple independent seeds.
    keys = _GROUP + ["seed"]
    points = raw.groupby(keys, dropna=False, as_index=False)[_METRICS].mean()
    pairs = [k for k in keys if k != "noise"]
    clean = points.loc[points.noise == 0, pairs + ["accuracy"]]
    joined = points.merge(clean, on=pairs, how="left", suffixes=("", "_clean"),
                          validate="many_to_one")
    joined["noise_drop"] = (joined.accuracy_clean - joined.accuracy).where(joined.noise > 0)
    return joined


def _summary(points):
    records = []
    for fields, g in points.groupby(_GROUP, dropna=False):
        row = dict(zip(_GROUP, fields))
        row["seeds"] = ",".join(map(str, sorted(g.seed)))
        for metric in _METRICS + ["noise_drop"]:
            row.update({f"{metric}_{key}": value for key, value in interval(g[metric]).items()})
        records.append(row)
    return pd.DataFrame(records)


def _matched(points, vary):
    stable = [k for k in _GROUP if k not in vary]
    for _, group in points.groupby(stable, dropna=False):
        cells = group.groupby(vary, dropna=False)
        if cells.ngroups < 2:
            continue
        seeds = set.intersection(*(set(cell.seed) for _, cell in cells))
        if seeds:
            yield group[group.seed.isin(seeds)]


def _caption(frame, exclude=()):
    first = frame.iloc[0]
    parts = [first.dataset.upper(), first.model, f"{first.tasks} tasks"]
    if "budget" not in exclude:
        if pd.isna(first.byte_budget):
            parts.append(f"cap {first.capacity}")
        else:
            parts.append(f"{int(first.byte_budget):,} B")
    if "noise" not in exclude:
        parts.append(f"{first.noise:.0%} noise")
    if first.ablation != "full" and "ablation" not in exclude:
        parts.append(first.ablation)
    n = frame.seed.nunique()
    parts.append("1 seed" if n == 1 else f"{n} seeds, 95% CI")
    return "   /   ".join(parts)


def _errors(ax, x, stat, color):
    if stat["n"] >= 2:
        ax.errorbar(x, stat["mean"], yerr=stat["high"] - stat["mean"], fmt="none",
                    ecolor=color, capsize=4, lw=1.2)


def _bars(frame, category, metric, heading, ylabel):
    fig, ax = _canvas(heading, _caption(frame, (category,)), (8, 5))
    names = []
    for i, (key, cell) in enumerate(frame.groupby(category)):
        stat = interval(cell[metric])
        names.append(_algorithm(key) if category == "algorithm" else key.replace("_", " "))
        ax.bar(i, stat["mean"], width=0.65, color=PALETTE[i % len(PALETTE)])
        _errors(ax, i, stat, INK)
    rotate = len(names) > 6 or max(map(len, names)) > 12
    ax.set_xticks(range(len(names)), names, rotation=28 if rotate else 0, ha="right" if rotate else "center")
    ax.set_ylabel(ylabel)
    if metric == "accuracy":
        _percent(ax)
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(0, lo), max(1, hi))
    return fig


def _curves(frame, noise):
    title = "Robustness to noisy training labels" if noise else "Retained memory and accuracy"
    fig, ax = _canvas(title, _caption(frame, ("noise" if noise else "budget",)), (8, 5))
    for i, (name, data) in enumerate(frame.groupby("algorithm")):
        color = PALETTE[i % len(PALETTE)]
        xy = []
        for _, cell in data.groupby(["noise"] if noise else ["capacity", "byte_budget"], dropna=False):
            x = cell.noise.iloc[0] if noise else cell.total_bytes.mean() / 1024
            stat = interval(cell.accuracy)
            xy.append((x, stat["mean"]))
            _errors(ax, x, stat, color)
        ax.plot(*zip(*sorted(xy)), color=color, marker="o", ms=5, lw=2, label=_algorithm(name))
    if noise:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(sorted(frame.noise.unique()))
    ax.set(xlabel="Training label noise" if noise else "Mean retained algorithm state (KiB)",
           ylabel="Final average accuracy")
    _percent(ax)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(0, lo), max(1, hi))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1.01))
    return fig


@mpl.rc_context(STYLE)
def plot_comparison(paths, out):
    """Export summaries over seeds and matched-seed comparisons over conditions."""
    raw = pd.DataFrame([_record(path) for path in paths])
    if raw.empty:
        raise ValueError("Supply at least one completed experiment")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    points = _by_seed(raw)
    summary = _summary(points)
    raw.to_csv(out / "raw.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    manifest = {}

    def emit(name, group, fig):
        members = sorted(run for cell in group.run for run in cell)
        if name in manifest:
            name += "_" + _digest(members)
        manifest[name] = members
        _save(fig, out, name)

    # Add provenance to plotted points after averaging duplicate seeds.
    provenance = raw.groupby(_GROUP + ["seed"], dropna=False).run.agg(tuple).reset_index()
    points = points.merge(provenance, on=_GROUP + ["seed"], validate="one_to_one")
    for g in _matched(points, ["algorithm"]):
        emit("algorithm_comparison", g, _bars(g, "algorithm", "accuracy",
             "Final accuracy by algorithm", "Final average accuracy"))
        emit("training_time", g, _bars(g, "algorithm", "train_seconds",
             "Training time by algorithm", "Total training time (s)"))
    for g in _matched(points, ["algorithm", "capacity", "byte_budget"]):
        if g.total_bytes.nunique() > 1:
            emit("memory_accuracy", g, _curves(g, False))
    for g in _matched(points, ["algorithm", "noise"]):
        if g.noise.nunique() > 1:
            emit("noise_robustness", g, _curves(g, True))
    for g in _matched(points, ["ablation"]):
        emit("ablation", g, _bars(g, "ablation", "accuracy",
             f"{_algorithm(g.algorithm.iloc[0])} component ablations", "Final average accuracy"))
    (out / "figures.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary
