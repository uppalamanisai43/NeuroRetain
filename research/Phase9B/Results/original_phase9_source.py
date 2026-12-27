# ============================================================
# NEURORETAIN AI - PHASE 9
# AFAMR V3 PILOT EXPERIMENT
# ============================================================

import os
import gc
import copy
import time
import random
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torchvision import datasets, models
from sklearn.model_selection import train_test_split
from google.colab import drive, files

drive.mount("/content/drive")

if not torch.cuda.is_available():
    raise RuntimeError("Enable GPU runtime first.")

device = torch.device("cuda")

print("=" * 60)
print("NEURORETAIN AI - PHASE 9")
print("=" * 60)
print("GPU:", torch.cuda.get_device_name(0))

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

ROOT = "/content/drive/MyDrive/NeuroRetain_AI/Phase_9_Pilot_v1"

for folder in ["Results", "Checkpoints", "Graphs", "Matrices"]:
    os.makedirs(f"{ROOT}/{folder}", exist_ok=True)

SEED = 42
EPOCHS = 5
BATCH = 128
REPLAY = 64
CAPACITY = 500
LR = 0.03
TEMPERATURE = 2.0

METHODS = ["ER", "AFAMR_V2_Pilot", "AFAMR_V3"]

config = {
    "seed": SEED,
    "epochs": EPOCHS,
    "batch": BATCH,
    "replay": REPLAY,
    "capacity": CAPACITY,
    "lr": LR,
    "temperature": TEMPERATURE,
    "methods": METHODS,
    "kd_weight": 1.0,
    "feature_weight": 0.5,
    "replay_weight": 0.5,
    "version": 1
}

config_path = f"{ROOT}/Results/config.json"

if os.path.exists(config_path):
    with open(config_path) as f:
        if json.load(f) != config:
            raise RuntimeError("Configuration changed. Use a new folder.")
else:
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# ------------------------------------------------------------
# DATASET
# ------------------------------------------------------------

dataset = datasets.CIFAR10(
    root="/content/data",
    train=True,
    download=True
)

X = torch.from_numpy(dataset.data).permute(0, 3, 1, 2)
Y = torch.tensor(dataset.targets, dtype=torch.long)

train_ids, val_ids = train_test_split(
    np.arange(len(Y)),
    test_size=0.1,
    random_state=42,
    stratify=Y.numpy()
)

train_tasks = []
val_tasks = []

for task in range(5):
    classes = [task * 2, task * 2 + 1]

    tr = train_ids[np.isin(Y[train_ids].numpy(), classes)]
    va = val_ids[np.isin(Y[val_ids].numpy(), classes)]

    train_tasks.append(torch.tensor(tr))
    val_tasks.append(torch.tensor(va))

    print("Task", task + 1,
          [dataset.classes[c] for c in classes])

mean = torch.tensor(
    [0.4914, 0.4822, 0.4465],
    device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.2470, 0.2435, 0.2616],
    device=device
).view(1, 3, 1, 1)

def preprocess(ids, augment=False):
    x = X[ids].to(device).float() / 255.0

    if augment:
        flip = torch.rand(len(x), device=device) < 0.5
        x[flip] = x[flip].flip(3)

        x = F.pad(x, (4, 4, 4, 4), mode="reflect")

        h = torch.randint(0, 9, (len(x), 1, 1), device=device)
        w = torch.randint(0, 9, (len(x), 1, 1), device=device)

        rows = torch.arange(32, device=device)[None, :, None] + h
        cols = torch.arange(32, device=device)[None, None, :] + w

        batch = torch.arange(len(x), device=device)[:, None, None]

        x = x.permute(0, 2, 3, 1)[batch, rows, cols]
        x = x.permute(0, 3, 1, 2)

    return ((x - mean) / std).contiguous(
        memory_format=torch.channels_last
    )

# ------------------------------------------------------------
# RESNET-18
# ------------------------------------------------------------

class NeuroNet(nn.Module):

    def __init__(self):
        super().__init__()

        net = models.resnet18(weights=None)

        net.conv1 = nn.Conv2d(
            3, 64, 3, stride=1, padding=1, bias=False
        )

        net.maxpool = nn.Identity()
        net.fc = nn.Identity()

        self.backbone = net
        self.classifier = nn.Linear(512, 10)

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits, features

# ------------------------------------------------------------
# CLASS-BALANCED MEMORY
# ------------------------------------------------------------

def update_memory(old_ids, task):
    generator = torch.Generator().manual_seed(SEED + task)

    available = torch.cat([old_ids, train_tasks[task]])

    classes = 2 * (task + 1)

    selected = []

    for c in range(classes):

        candidates = available[Y[available] == c]

        amount = CAPACITY // classes + int(c < CAPACITY % classes)

        order = torch.randperm(
            len(candidates),
            generator=generator
        )

        selected.append(candidates[order[:amount]])

    return torch.cat(selected)

# ------------------------------------------------------------
# ADAPTIVE PRIORITY SCORING
# ------------------------------------------------------------

@torch.no_grad()
def priority_scores(model, memory, seen, best, confidence, history):

    model.eval()

    output = []

    for ids in memory.split(128):
        logits, _ = model(preprocess(ids))
        output.append(logits[:, :seen].float().softmax(1))

    probs = torch.cat(output).cpu()
    labels = Y[memory]

    current = probs.gather(1, labels[:, None]).squeeze(1)
    predictions = probs.argmax(1)

    if confidence is None:
        confidence = current.clone()
    else:
        confidence = 0.8 * confidence + 0.2 * current

    history.append(predictions)
    history = history[-5:]

    stability = (
        torch.stack(history) == predictions
    ).float().mean(0)

    forgetting = torch.zeros(len(memory))

    for c in labels.unique():

        mask = labels == c

        accuracy = (
            predictions[mask] == labels[mask]
        ).float().mean().item()

        class_id = int(c)
        best[class_id] = max(best.get(class_id, 0), accuracy)

        forgetting[mask] = best[class_id] - accuracy

    difficulty = 1 - confidence

    score = (
        0.40 * forgetting
        + 0.25 * difficulty
        + 0.20 * confidence
        + 0.15 * stability
    ) * (0.5 + 0.5 * confidence)

    score = score.clamp_min(1e-6)

    global_prob = score / score.sum()
    balanced = torch.zeros_like(score)

    for c in labels.unique():
        mask = labels == c
        balanced[mask] = (
            score[mask] / score[mask].sum()
            / len(labels.unique())
        )

    weights = 0.85 * (
        0.5 * global_prob + 0.5 * balanced
    ) + 0.15 / len(memory)

    model.train()

    return weights, confidence, history

# ------------------------------------------------------------
# EVALUATION
# ------------------------------------------------------------

@torch.no_grad()
def evaluate(model, ids, seen):

    model.eval()
    correct = 0

    for batch in ids.split(256):

        logits, _ = model(preprocess(batch))

        predictions = logits[:, :seen].argmax(1).cpu()

        correct += (predictions == Y[batch]).sum().item()

    return 100 * correct / len(ids)

# ------------------------------------------------------------
# TRAINING
# ------------------------------------------------------------

def train(method):

    set_seed(SEED)

    checkpoint = f"{ROOT}/Checkpoints/{method}_seed42.pth"

    model = NeuroNet().to(
        device, memory_format=torch.channels_last
    )

    memory = torch.empty(0, dtype=torch.long)

    matrix = np.full((5, 5), np.nan)

    best = {}
    history_log = []
    start_task = 0
    elapsed = 0

    if os.path.exists(checkpoint):

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state["model"])
        memory = state["memory"]
        matrix = state["matrix"].numpy()
        start_task = state["next_task"]
        best = state["best"]
        history_log = state["history"]
        elapsed = state["elapsed"]

        del state

        print("Restored completed tasks:", start_task)

    for task in range(start_task, 5):

        set_seed(SEED + task)

        start = time.time()
        seen = 2 * (task + 1)
        old = 2 * task

        print("\n" + "=" * 50)
        print(method, "| TASK", task + 1, "/ 5")
        print("=" * 50)

        teacher = None

        if method == "AFAMR_V3" and task > 0:

            teacher = copy.deepcopy(model).eval()

            for parameter in teacher.parameters():
                parameter.requires_grad_(False)

        optimizer = optim.SGD(
            model.parameters(),
            lr=LR,
            momentum=0.9,
            weight_decay=5e-4
        )

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS
        )

        scaler = torch.amp.GradScaler("cuda")

        confidence = None
        history = []
        weights = None
        step = 0

        replay_generator = torch.Generator().manual_seed(
            9000 + task
        )

        for epoch in range(EPOCHS):

            model.train()

            ids = train_tasks[task]

            order = torch.randperm(
                len(ids),
                generator=torch.Generator().manual_seed(
                    SEED + task * 100 + epoch
                )
            )

            losses = []

            for batch_ids in ids[order].split(BATCH):

                x = preprocess(batch_ids, augment=True)
                y = Y[batch_ids].to(device)

                n = len(batch_ids)
                has_memory = len(memory) > 0

                if has_memory:

                    if method == "ER":

                        positions = torch.randint(
                            len(memory),
                            (REPLAY,),
                            generator=replay_generator
                        )

                    else:

                        if step % 50 == 0:

                            weights, confidence, history = priority_scores(
                                model, memory, seen,
                                best, confidence, history
                            )

                        positions = torch.multinomial(
                            weights,
                            REPLAY,
                            replacement=True,
                            generator=replay_generator
                        )

                    replay_ids = memory[positions]

                    replay_x = preprocess(replay_ids)
                    replay_y = Y[replay_ids].to(device)

                    x = torch.cat([x, replay_x])

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast("cuda", dtype=torch.float16):

                    logits, features = model(x)

                    loss = F.cross_entropy(
                        logits[:n, :seen], y
                    )

                    if has_memory:

                        replay_loss = F.cross_entropy(
                            logits[n:, :seen],
                            replay_y
                        )

                        loss = loss + 0.5 * replay_loss

                    if teacher is not None:

                        with torch.no_grad():

                            teacher_logits, teacher_features = teacher(
                                replay_x
                            )

                        T = TEMPERATURE

                        student_logits = logits[n:, :old].float()
                        teacher_old = teacher_logits[:, :old].float()

                        kd_loss = F.kl_div(
                            F.log_softmax(student_logits / T, dim=1),
                            F.softmax(teacher_old / T, dim=1),
                            reduction="batchmean"
                        ) * T * T

                        feature_loss = (
                            1 - F.cosine_similarity(
                                features[n:].float(),
                                teacher_features.float(),
                                dim=1
                            )
                        ).mean()

                        loss = loss + kd_loss + 0.5 * feature_loss

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite loss: {method}, task {task+1}"
                    )

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=5.0
                )

                scaler.step(optimizer)
                scaler.update()

                losses.append(loss.item())
                step += 1

            scheduler.step()

            average_loss = float(np.mean(losses))

            history_log.append({
                "Task": task + 1,
                "Epoch": epoch + 1,
                "Loss": average_loss
            })

            print(
                f"Epoch {epoch+1}/{EPOCHS}"
                f" | Loss {average_loss:.4f}"
            )

        memory = update_memory(memory, task)

        for previous in range(task + 1):

            accuracy = evaluate(
                model,
                val_tasks[previous],
                seen
            )

            matrix[task, previous] = accuracy

            print(
                f"Task {previous+1} accuracy: {accuracy:.2f}%"
            )

        elapsed += time.time() - start

        state = {
            "model": model.state_dict(),
            "memory": memory,
            "matrix": torch.tensor(matrix),
            "next_task": task + 1,
            "best": best,
            "elapsed": elapsed,
            "history": history_log
        }

        torch.save(state, checkpoint + ".tmp")
        os.replace(checkpoint + ".tmp", checkpoint)

        pd.DataFrame(history_log).to_csv(
            f"{ROOT}/Results/{method}_history.csv",
            index=False
        )

        print("Checkpoint saved successfully.")

        del teacher, state
        gc.collect()
        torch.cuda.empty_cache()

    np.save(f"{ROOT}/Matrices/{method}.npy", matrix)

    accuracy = matrix[-1].mean()

    forgetting = (
        np.nanmax(matrix[:-1, :-1], axis=0)
        - matrix[-1, :-1]
    ).mean()

    bwt = (
        matrix[-1, :-1]
        - matrix.diagonal()[:-1]
    ).mean()

    return {
        "Algorithm": method,
        "Seed": SEED,
        "Accuracy": accuracy,
        "Forgetting": forgetting,
        "BWT": bwt,
        "Old_Task_Accuracy": matrix[-1, :-1].mean(),
        "Latest_Task_Accuracy": matrix[-1, -1],
        "Time_Minutes": elapsed / 60
    }

# ------------------------------------------------------------
# AUTOMATIC EXPERIMENT EXECUTION
# ------------------------------------------------------------

results_path = f"{ROOT}/Results/phase9_results.csv"

if os.path.exists(results_path):
    results = pd.read_csv(results_path).to_dict("records")
else:
    results = []

for method in METHODS:

    if any(r["Algorithm"] == method for r in results):
        print("Already completed:", method)
        continue

    print("\nStarting:", method)

    metrics = train(method)

    results.append(metrics)

    pd.DataFrame(results).to_csv(
        results_path + ".tmp",
        index=False
    )

    os.replace(results_path + ".tmp", results_path)

    gc.collect()
    torch.cuda.empty_cache()

# ------------------------------------------------------------
# RESULTS
# ------------------------------------------------------------

df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("PHASE 9 PILOT RESULTS")
print("=" * 60)

display(df.round(3))

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

metrics = [
    "Accuracy",
    "Forgetting",
    "Old_Task_Accuracy",
    "Time_Minutes"
]

colors = ["#64748B", "#F59E0B", "#10B981"]

for ax, metric in zip(axes.flat, metrics):

    bars = ax.bar(
        df["Algorithm"],
        df[metric],
        color=colors
    )

    ax.set_title(metric.replace("_", " "))
    ax.bar_label(bars, fmt="%.2f")
    ax.margins(y=0.15)

plt.tight_layout()

plt.savefig(
    f"{ROOT}/Graphs/phase9_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ------------------------------------------------------------
# AUTOMATIC ZIP DOWNLOAD
# ------------------------------------------------------------

import zipfile

zip_path = "/content/NeuroRetain_Phase9_Pilot.zip"

with zipfile.ZipFile(
    zip_path, "w", zipfile.ZIP_DEFLATED
) as archive:

    for folder in ["Results", "Graphs", "Matrices"]:

        for current, _, filenames in os.walk(
            f"{ROOT}/{folder}"
        ):

            for filename in filenames:

                path = os.path.join(current, filename)

                archive.write(
                    path,
                    os.path.relpath(path, ROOT)
                )

print("\nPHASE 9 PILOT COMPLETED")
print("Results saved in Google Drive.")
print("Downloading ZIP...")

files.download(zip_path)