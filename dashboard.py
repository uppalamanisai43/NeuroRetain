"""Read-only Streamlit workbench for local NeuroRetain experiment catalogs."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from neuroretain import store


st.set_page_config(page_title="NeuroRetain AI", page_icon=":material/neurology:", layout="wide")

VIEWS = (
    "Research overview", "Dataset explorer", "Training monitor", "Knowledge retention",
    "Algorithm comparison", "Adaptive memory", "Image prediction", "Results export",
)
COLORS = ["#007D79", "#5949B4", "#B04E26", "#1765A1", "#AE3772", "#577B2C", "#824E36"]
ALGORITHMS = {
    "finetune": "Fine-tuning", "er": "Experience replay", "afamr": "AFAMR",
    "ewc": "EWC", "lwf": "LwF", "derpp": "DER++", "joint": "Joint reference",
    "agem": "A-GEM", "icarl": "iCaRL",
}


def show_chart(fig, height=315):
    fig.update_layout(
        template="plotly_white", colorway=COLORS, height=height, font_color="#334C62",
        margin=dict(l=4, r=8, t=10, b=6), hoverlabel=dict(bgcolor="white"),
        legend=dict(orientation="h", y=-0.25, x=0, title_text=""),
    )
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(gridcolor="#E7EDF1", automargin=True)
    st.plotly_chart(fig, theme=None, config={"displaylogo": False, "scrollZoom": False})


def curves(series, xlabel="Tasks learned", ylabel="Accuracy", percent=True):
    fig = go.Figure()
    for label, values in series.items():
        fig.add_scatter(x=list(range(1, len(values) + 1)), y=values,
                        mode="lines+markers", name=label, line_width=3, marker_size=7)
    fig.update_layout(hovermode="x unified", showlegend=len(series) > 1)
    fig.update_xaxes(title=xlabel, tickmode="linear", dtick=max(1, max(map(len, series.values())) // 12))
    fig.update_yaxes(title=ylabel, rangemode="tozero", tickformat=".0%" if percent else ".3g")
    if ylabel == "Accuracy":
        fig.update_yaxes(range=[0, 1.04])
    show_chart(fig)


def heatmap(matrix, labels, xlabel, ylabel):
    n = len(matrix)
    fig = go.Figure(go.Heatmap(
        x=labels, y=labels, z=matrix, zmin=0, zmax=1, hoverongaps=False,
        colorscale=[[0, "#E8F3F3"], [0.5, "#65B8AD"], [1, "#00645F"]],
        texttemplate="%{z:.1%}" if n <= 10 else None, colorbar_tickformat=".0%",
        hovertemplate=ylabel + " %{y}<br>" + xlabel + " %{x}<br>%{z:.2%}<extra></extra>",
        xgap=1 if n < 30 else 0, ygap=1 if n < 30 else 0,
    ))
    fig.update_yaxes(title=ylabel, autorange="reversed", type="category")
    fig.update_xaxes(title=xlabel, type="category")
    show_chart(fig, min(680, max(340, 48 * n)))


def size(b):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if b < 1024 or unit == "GiB":
            return f"{b:,.1f} {unit}" if unit != "B" else f"{b:,} B"
        b /= 1024


def metric_row(items):
    with st.container(horizontal=True):
        for label, value in items:
            st.metric(label, value, border=True)


def task_picker(history):
    options = [h["task"] for h in history]
    return history[st.selectbox("After task", options, index=len(options) - 1, width=190) - 1]


@st.cache_data(max_entries=5, ttl=300, show_spinner="Reading stored replay examples…")
def preview(checkpoint, revision):
    """Only read images from permitted replay storage. Never open the dataset."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    memory = state["learner"]["memory"]
    if not memory:
        return []
    indices = np.linspace(0, len(memory["y"]) - 1, min(12, len(memory["y"])), dtype=int)
    results = []
    for i in indices:
        pixels = memory["x"][i].permute(1, 2, 0).numpy()
        if pixels.shape[-1] == 1:
            pixels = pixels[..., 0]
        output = io.BytesIO()
        Image.fromarray(pixels).save(output, format="PNG")
        results.append((int(memory["y"][i]), output.getvalue()))
    return results


def package(path):
    from neuroretain.serving import export_run
    return export_run(path)


def read_log(path):
    if not path.is_file():
        return []
    events = []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # The training process may be writing the last line right now.
                continue
    return events


@st.fragment(run_every="5s")
def monitor(root, name, path):
    run = next((r for r in store.experiments(root) if r["id"] == name), None)
    if not run:
        st.warning("This experiment is no longer in the catalog.")
        return
    records = store.metrics(root, name)
    events = read_log(path / "events.jsonl")
    with st.container(border=True):
        st.subheader("Task progress")
        st.progress(len(records) / run["config"]["tasks"],
                    text=f"{len(records)} of {run['config']['tasks']} tasks evaluated · {run['status']}")
        st.caption("Refreshes every 5 seconds. Resource totals cover evaluated tasks.")
        if events and events[-1]["event"] == "error":
            st.error(events[-1]["message"])
    if records:
        metric_row([("Training time", f"{sum(r['train_seconds'] for r in records):.2f} s"),
                    ("Timed replay work", f"{sum(r['replay_seconds'] for r in records):.2f} s"),
                    ("Peak GPU allocation", size(max(r["gpu_peak_bytes"] for r in records))),
                    ("Forward time per image", f"{records[-1]['latency_ms']:.4f} ms")])
    epochs = {}
    for event in events:
        if event["event"] == "epoch":
            epochs[event["task"], event["epoch"]] = event
        elif event["event"] == "resume":
            epochs = {k: v for k, v in epochs.items() if k[0] <= event["completed"]}
    if epochs:
        left, right = st.columns(2, border=True)
        for col, key, title in [(left, "loss", "Mean training loss"), (right, "max_grad_norm", "Peak gradient norm")]:
            with col:
                st.subheader(title)
                curves({title: [e[key] for e in epochs.values()]}, "Epoch across tasks", title, False)
        st.subheader("Epoch log")
        st.dataframe(pd.DataFrame(list(epochs.values())[::-1]).drop(columns="event").rename(columns={
            "time": "UTC", "task": "Task", "epoch": "Epoch", "lr": "Learning rate",
            "max_grad_norm": "Peak gradient norm", "loss": "Loss",
        }), hide_index=True)
    else:
        st.caption("The first completed epoch will appear here.")


workspace = Path(os.getenv("NEURORETAIN_RUNS", "runs"))
sources = {"Workspace": workspace}
examples = Path("examples")
if (examples / "experiments.sqlite").is_file() and examples.resolve() != workspace.resolve():
    sources["Bundled runs"] = examples
has_runs = (workspace / "experiments.sqlite").is_file() and bool(store.experiments(workspace))
with st.sidebar:
    st.header(":material/neurology: NeuroRetain AI")
    view = st.radio("Analysis view", VIEWS, key="view", label_visibility="collapsed")
    source = st.selectbox("Experiment source", list(sources), index=int(not has_runs and len(sources) > 1))
    root = sources[source]
    entries = store.experiments(root) if (root / "experiments.sqlite").is_file() else []
    by_id = {r["id"]: r for r in entries}
    if entries:
        name = st.selectbox("Experiment", list(by_id), key=f"run_{source}")
    st.button("Refresh catalog", icon=":material/refresh:", width="stretch")

st.title(view)
if not entries:
    st.info("Train a model to populate this catalog, then refresh the dashboard.")
    st.code("python -m neuroretain train configs/mnist.yaml", language="bash")
    if len(sources) > 1:
        st.caption("Choose Bundled runs in the sidebar to explore the included experiments.")
    st.stop()

entry = by_id[name]
cfg = entry["config"]
path = store.run_path(root, name)
checkpoint = path / "checkpoint.pt"
metadata = store.read(path / "metadata.json") if (path / "metadata.json").exists() else None
history = store.metrics(root, name)
algorithm = ALGORITHMS.get(cfg["algorithm"], cfg["algorithm"])
with st.container(horizontal=True, vertical_alignment="center"):
    if view != "Training monitor":
        status = entry["status"]
        st.badge(status.title(), color={"complete": "green", "failed": "red", "paused": "orange"}.get(status, "blue"))
    st.markdown(f"**{algorithm}**  ·  {cfg['dataset'].upper()}  ·  {cfg['model'].upper()}  ·  "
                f"Seed {cfg['seed']}  ·  {cfg['noise']:.0%} label noise")
if source == "Bundled runs":
    st.caption("Viewing recorded examples included with this project.")

if view == "Training monitor":
    monitor(root, name, path)
    st.stop()

if not metadata or not history:
    st.info("No task evaluations are available yet. Check Training monitor for progress and errors.")
    st.stop()

latest = history[-1]
labels = [metadata["classes"][i] for i in metadata["order"]]

if view == "Research overview":
    metric_row([("Average accuracy", f"{latest['accuracy']:.2%}"),
                ("Forgetting", f"{latest['forgetting']:.2%}"),
                ("Backward transfer", f"{latest['bwt']:+.2%}"),
                ("Extra algorithm state", size(latest["total_bytes"]))])
    graph, setup = st.columns([1.9, 1], border=True)
    with graph:
        st.subheader("Performance as classes arrive")
        curves({"Seen tasks": [r["accuracy"] for r in history],
                "Newest task": [r["current_accuracy"] for r in history]})
    with setup:
        st.subheader("Run design")
        st.progress(len(history) / cfg["tasks"], text=f"{len(history)} of {cfg['tasks']} tasks evaluated")
        st.dataframe(pd.DataFrame({
            "Setting": ["Observed classes", "Epochs per task", "Optimizer", "Batch size", "Device", "Macro F1"],
            "Value": [str(len(latest["class_accuracy"])), str(cfg["epochs"]), cfg["optimizer"],
                      str(cfg["batch_size"]), metadata["device"].upper(), f"{latest['macro_f1']:.2%}"],
        }), hide_index=True)
    st.subheader("Research question")
    st.write("Can forgetting, prediction stability, label reliability and feature diversity guide replay "
             "when both memory and computation are limited? AFAMR is an experimental policy. "
             "All predictions compete across the classes observed so far.")
    st.caption("Each accuracy point averages test tasks equally. Use matched seeds and budgets for comparisons.")

elif view == "Dataset explorer":
    channels, height, width = metadata["shape"]
    metric_row([("Dataset classes", len(labels)), ("Input size", f"{width} × {height} × {channels}"),
                ("Validation fraction", f"{cfg['val_fraction']:.0%}"),
                ("Evaluated images", f"{int(np.sum(latest['confusion'])):,}")])
    st.subheader("Class arrival order")
    table = []
    support = np.sum(latest["confusion"], axis=1)
    for number, group in enumerate(metadata["tasks"], start=1):
        row = history[number - 1] if number <= len(history) else None
        table.append({"Task": number, "Incoming classes": ", ".join(labels[j] for j in group),
                      "Training set size": row["train_count"] if row else None,
                      "Test images in task": int(sum(support[j] for j in group)) if row else None})
    st.dataframe(pd.DataFrame(table), hide_index=True)
    st.caption("Counts come from the recorded training stages and clean test splits. "
               "Joint training uses a cumulative training set.")
    if latest["memory"]["items"] and checkpoint.exists():
        if st.toggle("Show images retained for replay"):
            samples = preview(checkpoint, checkpoint.stat().st_mtime_ns)
            if samples:
                st.image([img for _, img in samples], caption=[labels[i] for i, _ in samples], width=96)
                st.caption("Stored training labels can be noisy. These examples come from the latest checkpoint.")

elif view == "Knowledge retention":
    with st.container(border=True):
        st.subheader("Accuracy on each test task")
        matrix = np.full((len(history), len(history)), np.nan)
        for i, record in enumerate(history):
            matrix[i, :i + 1] = record["scores"]
        heatmap(matrix, list(range(1, len(history) + 1)), "Test task", "Tasks learned")
        st.caption("Blank cells are future tasks. Every prediction uses the full set of observed classes.")
    with st.container(border=True):
        st.subheader("Forgetting and backward transfer")
        curves({"Forgetting": [r["forgetting"] for r in history],
                "Backward transfer": [r["bwt"] for r in history]}, ylabel="Change in accuracy")
        st.caption("Forgetting uses earlier peaks. Backward transfer uses accuracy at first learning.")
    stage = task_picker(history)
    cm = np.asarray(stage["confusion"])
    st.subheader("Where predictions went")
    heatmap(cm / cm.sum(1, keepdims=True), labels[:len(cm)], "Predicted class", "True class")
    st.dataframe(pd.DataFrame({"Class": labels[:len(cm)], "Support": cm.sum(1),
                               "Accuracy": np.diag(cm) / cm.sum(1)}), hide_index=True,
                 column_config={"Accuracy": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    embedding = path / "figures" / "embeddings.png"
    if embedding.exists() and st.toggle("Show final PCA projection"):
        st.image(str(embedding), width="stretch")

elif view == "Algorithm comparison":
    compatible = {n: r["config"] for n, r in by_id.items() if r["status"] == "complete"
                  and all(r["config"][k] == cfg[k] for k in ("dataset", "model", "tasks"))}
    if len(compatible) < 2:
        st.info("Complete at least two runs with this dataset, model and task count.")
        st.stop()
    same = [n for n, c in compatible.items() if all(c[k] == cfg[k] for k in
            ("seed", "noise", "capacity", "byte_budget", "order_seed", "class_order", "ablation"))]
    names = st.multiselect("Completed experiments", list(compatible),
                           default=(same if len(same) >= 2 else list(compatible))[:6])
    if len(names) < 2:
        st.caption("Select two or more runs to compare.")
        st.stop()
    check = ("seed", "noise", "capacity", "byte_budget", "order_seed", "class_order", "ablation",
             "epochs", "lr", "optimizer", "batch_size", "replay_batch", "train_per_class",
             "test_per_class", "augment", "val_fraction", "device")
    varying = [k for k in check if len({str(compatible[n][k]) for n in names}) > 1]
    if varying:
        st.warning("Settings differ across selected runs, including " + ", ".join(varying) + ".")
    records = {n: store.metrics(root, n) for n in names}
    with st.container(border=True):
        st.subheader("Average accuracy across tasks")
        curves({n: [row["accuracy"] for row in rows] for n, rows in records.items() if rows})
    results = []
    for n, rows in records.items():
        if not rows:
            continue
        final = rows[-1]
        c = compatible[n]
        results.append({"Run": n, "Algorithm": ALGORITHMS.get(c["algorithm"], c["algorithm"]),
                        "Seed": c["seed"], "Noise": c["noise"], "Accuracy": final["accuracy"],
                        "Forgetting": final["forgetting"], "BWT": final["bwt"], "Macro F1": final["macro_f1"],
                        "Extra bytes": final["total_bytes"], "Training (s)": sum(r["train_seconds"] for r in rows)})
    frame = pd.DataFrame(results)
    st.dataframe(frame, hide_index=True, column_config={k: st.column_config.NumberColumn(format="percent")
                 for k in ("Noise", "Accuracy", "Forgetting", "BWT", "Macro F1")})
    st.caption("Each line is one recorded run. Use the compare command for matched-seed intervals.")
    st.download_button("Comparison CSV", frame.to_csv(index=False), "comparison.csv", "text/csv",
                       icon=":material/download:", on_click="ignore")

elif view == "Adaptive memory":
    stage = task_picker(history)
    memory = stage["memory"]
    metric_row([("Stored images", f"{memory['items']:,}"), ("Replay storage", size(memory["bytes"])),
                ("Total extra state", size(stage["total_bytes"])), ("Replayed this task", f"{stage['replayed']:,}")])
    if not memory["items"]:
        st.info("This checkpoint has no replay examples.")
    else:
        st.caption(f"Configured capacity of {cfg['capacity']:,} examples" +
                   (f" with a byte budget of {cfg['byte_budget']:,}." if cfg["byte_budget"] is not None else "."))
        left, right = st.columns(2, border=True)
        with left:
            st.subheader("Allocation by class")
            classes = labels[:len(stage["confusion"])]
            fig = go.Figure(go.Bar(x=classes, y=[memory["counts"].get(str(i), 0) for i in range(len(classes))]))
            fig.update_xaxes(type="category", title="Observed training label")
            fig.update_yaxes(title="Examples")
            show_chart(fig)
        with right:
            st.subheader("Replay priorities")
            if memory["priorities"]:
                fig = go.Figure(go.Histogram(x=memory["priorities"], marker_color=COLORS[1]))
                fig.update_layout(bargap=0.04)
                fig.update_xaxes(title="Raw priority")
                fig.update_yaxes(title="Examples")
                show_chart(fig)
            else:
                st.caption("This policy did not record priority scores.")
        if memory.get("class_scores"):
            st.subheader("Class estimates from replay data")
            frame = pd.DataFrame([{"Class": labels[int(i)], **{k.title(): v for k, v in fields.items()}}
                                  for i, fields in memory["class_scores"].items()])
            st.dataframe(frame, hide_index=True)
            st.caption("These estimates use training data and memory. Test forgetting appears under Knowledge retention.")
    sizes = memory["breakdown"] | {"teacher": stage["teacher_bytes"],
                                   "regularizer": stage.get("regularizer_bytes", 0),
                                   "class prototypes": stage.get("prototype_bytes", 0)}
    st.subheader("Tensor storage")
    st.dataframe(pd.DataFrame([{"Allocation": key.replace("_", " ").title(), "Bytes": n}
                               for key, n in sizes.items()]), hide_index=True)
    st.caption(f"Primary model {size(stage['model_bytes'])} · Optimizer {size(stage['optimizer_bytes'])}. "
               "These two allocations are separate from the algorithm state.")

elif view == "Image prediction":
    if not checkpoint.exists():
        st.info("No saved checkpoint is available for this run.")
        st.stop()
    st.write(f"Predict across {len(latest['class_accuracy'])} observed classes using the latest checkpoint.")
    if cfg["dataset"] == "mnist":
        st.caption("For MNIST, use a centered light digit on a black background.")
    modes = ["Upload image"]
    if latest["memory"]["items"]:
        modes.append("Stored example")
    mode = st.segmented_control("Image source", modes, default=modes[0]) if len(modes) > 1 else modes[0]
    data = None
    if mode == "Stored example":
        samples = preview(checkpoint, checkpoint.stat().st_mtime_ns)
        if samples:
            index = st.selectbox("Stored example", list(range(len(samples))),
                                 format_func=lambda i: f"Image {i + 1} · Label {labels[samples[i][0]]}")
            data = samples[index][1]
            st.caption("This training example is for inspection only. It cannot measure test performance.")
    else:
        upload = st.file_uploader("Choose a PNG or JPEG image", type=["png", "jpg", "jpeg"], max_upload_size=5)
        if upload:
            data = upload.getvalue()
    if data and st.button("Run prediction", icon=":material/auto_awesome:", type="primary"):
        from neuroretain.serving import predict
        try:
            with st.spinner("Evaluating the checkpoint…"):
                predictions = predict(path, data)
            left, right = st.columns([1, 2], border=True)
            with left:
                st.image(data, width=180)
            with right:
                st.subheader(f"Predicted class · {predictions[0]['label']}")
                st.dataframe(pd.DataFrame(predictions).rename(columns={
                    "label": "Label", "class_id": "Class ID", "probability": "Probability",
                }), hide_index=True, column_config={"Probability": st.column_config.ProgressColumn(
                    format="percent", min_value=0, max_value=1)})
        except (ValueError, RuntimeError, OSError, Image.DecompressionBombError) as err:
            st.error(f"Could not evaluate this image. {err}")

elif view == "Results export":
    st.subheader("Experiment files")
    st.caption("Task metrics use fractions. The archive includes the recorded research artifacts.")
    table = pd.DataFrame([{k: v for k, v in r.items() if isinstance(v, (int, float, str))}
                          for r in history])
    with st.container(horizontal=True):
        st.download_button("Metrics CSV", table.to_csv(index=False), f"{name}-metrics.csv",
                           "text/csv", icon=":material/table_chart:", on_click="ignore")
        st.download_button("History JSON", json.dumps(history, indent=2), f"{name}-history.json",
                           "application/json", icon=":material/data_object:", on_click="ignore")
        if path.exists():
            st.download_button("Results ZIP", lambda: package(path), f"{name}.zip", "application/zip",
                               type="primary", icon=":material/download:", on_click="ignore")
    st.dataframe(table, hide_index=True)
    figures = sorted(f.stem for f in (path / "figures").glob("*.png") if f.is_file() and not f.is_symlink())
    if figures:
        st.subheader("Publication figures")
        key = st.selectbox("Figure", figures, format_func=lambda s: s.replace("_", " ").capitalize())
        with st.container(horizontal=True):
            for fmt, mime in (("png", "image/png"), ("svg", "image/svg+xml")):
                file = path / "figures" / f"{key}.{fmt}"
                if file.is_file() and not file.is_symlink():
                    st.download_button(fmt.upper(), file.read_bytes(), f"{name}-{file.name}", mime, on_click="ignore")
        st.image(str(path / "figures" / f"{key}.png"), width=760)
    else:
        st.caption("There are no exported figures yet. Generate them with the plot command.")
