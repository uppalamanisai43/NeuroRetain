import os
import gc
import json
import time
import random
import zipfile
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets
from torchvision.models import resnet18
from sklearn.model_selection import train_test_split
from scipy.stats import ttest_rel, t
from collections import deque
from google.colab import drive, files
PILOT_ONLY = False
ALL_SEEDS = [42, 123, 456, 789, 1024]
SEEDS = ALL_SEEDS[:1] if PILOT_ONLY else ALL_SEEDS
METHODS = ['ER', 'DER++', 'AFAMR_V2']
BATCH_SIZE = 128
REPLAY_SIZE = 64
MEMORY_SIZE = 500
EPOCHS = 10
NUM_TASKS = 5
LEARNING_RATE = 0.05
DER_ALPHA = 0.5
DER_BETA = 0.5
UPDATE_FREQUENCY = 50
TOTAL_RUNS = len(SEEDS) * len(METHODS)
device = torch.device('cuda')
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU runtime before starting Phase 8.')
print('=' * 65)
print('NEURORETAIN AI - PHASE 8')
print('CIFAR-10 WITH RESNET-18')
print('=' * 65)
print('GPU:', torch.cuda.get_device_name(0))
print('GPU Memory:', round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2), 'GB')
print('Total experiments:', TOTAL_RUNS)
drive.mount('/content/drive')
P8_PATH = '/content/drive/MyDrive/NeuroRetain_AI/Phase_8_CIFAR10'
for folder in ['Results', 'Models', 'Graphs', 'Checkpoints', 'Matrices', 'Research_Tables']:
    os.makedirs(os.path.join(P8_PATH, folder), exist_ok=True)
RESULT_FILE = os.path.join(P8_PATH, 'Results', 'cifar10_experiments.csv')
CONFIG_FILE = os.path.join(P8_PATH, 'Results', 'configuration.json')
config = {'dataset': 'CIFAR10', 'model': 'CIFAR_ResNet18', 'methods': METHODS, 'seeds': ALL_SEEDS, 'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'replay_size': REPLAY_SIZE, 'memory': MEMORY_SIZE, 'lr': LEARNING_RATE, 'der_alpha': DER_ALPHA, 'der_beta': DER_BETA, 'update_frequency': UPDATE_FREQUENCY, 'protocol_version': 1, 'split_seed': 42}
if os.path.exists(CONFIG_FILE):
    with open(CONFIG_FILE) as f:
        old_config = json.load(f)
    if old_config != config:
        raise RuntimeError('Configuration changed. Use a new Phase 8 directory for new settings.')
else:
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f, indent=4)
print('Google Drive ready')

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(42)
print('\nDownloading CIFAR-10...')
dataset = datasets.CIFAR10(root='/content/cifar10_data', train=True, download=True)
class_names = dataset.classes
images_cpu = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()
labels_cpu = torch.tensor(dataset.targets, dtype=torch.long)
print('Dataset loaded successfully')
print('Images:', len(images_cpu))
print('Image dimensions:', images_cpu.shape)
print('Classes:', class_names)
train_idx, val_idx = train_test_split(np.arange(len(labels_cpu)), test_size=0.1, random_state=42, stratify=labels_cpu.numpy())
assert len(set(train_idx) & set(val_idx)) == 0
TASK_CLASSES = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
train_tasks = []
val_tasks = []
for task_id, classes in enumerate(TASK_CLASSES):
    tr = train_idx[np.isin(labels_cpu[train_idx].numpy(), classes)]
    va = val_idx[np.isin(labels_cpu[val_idx].numpy(), classes)]
    train_tasks.append(torch.tensor(tr, dtype=torch.long))
    val_tasks.append(torch.tensor(va, dtype=torch.long))
    print(f'Task {task_id + 1}: {class_names[classes[0]]}, {class_names[classes[1]]} | Train={len(tr)} | Validation={len(va)}')
print('\nTraining images:', len(train_idx))
print('Validation images:', len(val_idx))
print('Official test set reserved for final evaluation')
fig, axes = plt.subplots(5, 6, figsize=(12, 10))
for task_id, classes in enumerate(TASK_CLASSES):
    for j in range(6):
        c = classes[j // 3]
        indices = train_tasks[task_id]
        matching = indices[labels_cpu[indices] == c]
        idx = matching[j % 3].item()
        axes[task_id, j].imshow(dataset.data[idx])
        axes[task_id, j].set_title(class_names[c])
        axes[task_id, j].axis('off')
plt.suptitle('CIFAR-10 Sequential Learning Tasks', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{P8_PATH}/Graphs/dataset_samples.png', dpi=300, bbox_inches='tight')
plt.show()
X = images_cpu.to(device)
Y = labels_cpu.to(device)
MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.247, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

def preprocess(images, augment=False):
    x = images.float() / 255.0
    if augment:
        flip = torch.rand(len(x), device=device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        x = F.pad(x, (4, 4, 4, 4), mode='reflect')
        n = len(x)
        rows = torch.randint(0, 9, (n, 1, 1), device=device)
        cols = torch.randint(0, 9, (n, 1, 1), device=device)
        r = torch.arange(32, device=device).view(1, 32, 1)
        c = torch.arange(32, device=device).view(1, 1, 32)
        ids = torch.arange(n, device=device).view(n, 1, 1)
        x = x.permute(0, 2, 3, 1)[ids, rows + r, cols + c].permute(0, 3, 1, 2)
    return (x - MEAN) / STD
print('GPU preprocessing ready')

def create_model():
    model = resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model = model.to(device, memory_format=torch.channels_last)
    return model
check_model = create_model()
check_model.eval()
with torch.no_grad():
    output = check_model(preprocess(X[train_tasks[0][:8].to(device)]))
assert output.shape == (8, 10)
parameters = sum((p.numel() for p in check_model.parameters()))
print('ResNet-18 verification successful')
print('Total model parameters:', f'{parameters:,}')
del check_model
torch.cuda.empty_cache()

class CIFARMemory:

    def __init__(self, method):
        self.method = method
        self.images = None
        self.labels = None
        self.logits = None
        self.masks = None

    def __len__(self):
        return 0 if self.labels is None else len(self.labels)

    @torch.no_grad()
    def update(self, model, task_id, seed):
        model.eval()
        seen = 2 * (task_id + 1)
        per_class = MEMORY_SIZE // seen
        generator = torch.Generator()
        generator.manual_seed(seed + 1000 + task_id)
        image_list = []
        label_list = []
        logit_list = []
        mask_list = []
        current_ids = train_tasks[task_id]
        for c in range(seen):
            if c in TASK_CLASSES[task_id]:
                ids = current_ids[labels_cpu[current_ids] == c]
                selected = torch.randperm(len(ids), generator=generator)[:per_class]
                chosen = ids[selected]
                imgs = X[chosen.to(device)].clone()
                if self.method == 'DER++':
                    saved = model(preprocess(imgs)).float()
                    masks = torch.zeros_like(saved, dtype=torch.bool)
                    masks[:, :seen] = True
            else:
                old_ids = torch.where(self.labels == c)[0]
                selected = torch.randperm(len(old_ids), generator=generator)[:per_class].to(device)
                chosen = old_ids[selected]
                imgs = self.images[chosen].clone()
                if self.method == 'DER++':
                    saved = self.logits[chosen].clone()
                    masks = self.masks[chosen].clone()
            image_list.append(imgs)
            label_list.append(torch.full((len(imgs),), c, dtype=torch.long, device=device))
            if self.method == 'DER++':
                logit_list.append(saved)
                mask_list.append(masks)
        self.images = torch.cat(image_list)
        self.labels = torch.cat(label_list)
        if self.method == 'DER++':
            self.logits = torch.cat(logit_list)
            self.masks = torch.cat(mask_list)
        assert len(self) <= MEMORY_SIZE
        model.train()

    def sample(self, weights=None):
        n = min(REPLAY_SIZE, len(self))
        if weights is None:
            ids = torch.randperm(len(self), device=device)[:n]
        else:
            ids = torch.multinomial(weights, n, replacement=False)
        return ids

    def state_dict(self):
        return {'images': self.images, 'labels': self.labels, 'logits': self.logits, 'masks': self.masks}

    def load_state_dict(self, state):
        for key, value in state.items():
            setattr(self, key, value.to(device) if value is not None else None)

    def memory_kib(self):
        return sum((x.numel() * x.element_size() for x in self.state_dict().values() if x is not None)) / 1024
print('CIFAR replay memory ready')

class CIFARScorer:

    def __init__(self):
        self.best_accuracy = {}
        self.history = deque(maxlen=5)
        self.reliability = None

    def reset_samples(self):
        self.history.clear()
        self.reliability = None

    @torch.no_grad()
    def weights(self, model, memory, seen):
        was_training = model.training
        model.eval()
        outputs = []
        for start in range(0, len(memory), 128):
            x = preprocess(memory.images[start:start + 128])
            outputs.append(model(x)[:, :seen].float())
        logits = torch.cat(outputs)
        y = memory.labels
        probabilities = logits.softmax(dim=1)
        predictions = probabilities.argmax(dim=1)
        confidence = probabilities.gather(1, y.unsqueeze(1)).squeeze(1)
        forgetting = torch.zeros_like(confidence)
        classes = y.unique()
        for c in classes:
            mask = y == c
            accuracy = (predictions[mask] == y[mask]).float().mean().item()
            class_id = int(c.item())
            best = self.best_accuracy.get(class_id, accuracy)
            forgetting[mask] = max(0.0, best - accuracy)
            self.best_accuracy[class_id] = max(best, accuracy)
        difficulty = 1.0 - confidence
        self.history.append(predictions.clone())
        if len(self.history) < 2:
            stability = torch.full_like(confidence, 0.5)
        else:
            history = torch.stack(list(self.history))
            stability = 1.0 - (history[1:] != history[:-1]).float().mean(dim=0)
        if self.reliability is None:
            self.reliability = confidence.clone()
        else:
            self.reliability = 0.8 * self.reliability + 0.2 * confidence
        priority = 0.4 * forgetting + 0.25 * difficulty + 0.2 * self.reliability + 0.15 * stability
        priority *= 0.5 + 0.5 * self.reliability
        priority = priority.clamp(min=1e-08)
        global_weights = priority / priority.sum()
        balanced_weights = torch.zeros_like(priority)
        for c in classes:
            mask = y == c
            balanced_weights[mask] = priority[mask] / priority[mask].sum() / len(classes)
        weights = 0.5 * global_weights + 0.5 * balanced_weights
        weights = 0.85 * weights + 0.15 / len(weights)
        model.train(was_training)
        return weights / weights.sum()
print('AFAMR V2 ready')

@torch.no_grad()
def evaluate_cifar(model, indices, seen):
    model.eval()
    correct = 0
    total = 0
    for start in range(0, len(indices), 256):
        ids = indices[start:start + 256].to(device)
        x = preprocess(X[ids])
        y = Y[ids]
        outputs = model(x)[:, :seen]
        predicted = outputs.argmax(dim=1)
        correct += (predicted == y).sum().item()
        total += len(y)
    return 100 * correct / total

def save_atomic(state, path):
    temp_path = path + '.tmp'
    torch.save(state, temp_path)
    os.replace(temp_path, path)

def train_phase8(method, seed):
    set_seed(seed)
    gc.collect()
    torch.cuda.empty_cache()
    model = create_model()
    memory = CIFARMemory(method)
    scorer = CIFARScorer()
    scaler = torch.amp.GradScaler('cuda', enabled=method != 'DER++')
    matrix = np.full((NUM_TASKS, NUM_TASKS), np.nan)
    history = []
    start_task = 0
    runtime = 0.0
    peak_gpu_mb = 0.0
    safe_method = method.replace('++', '_PlusPlus')
    run_id = f'{safe_method}_seed{seed}'
    checkpoint_path = f'{P8_PATH}/Checkpoints/{run_id}.pth'
    if method == 'DER++':
        checkpoint_path = f'{P8_PATH}/Checkpoints/{run_id}_stable_v2.pth'
    if os.path.exists(checkpoint_path):
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        assert state['method'] == method
        assert state['seed'] == seed
        model.load_state_dict(state['model'])
        memory.load_state_dict(state['memory'])
        scorer.best_accuracy = state['best_accuracy']
        scaler.load_state_dict(state['scaler'])
        matrix = state['matrix'].numpy()
        history = state['history']
        start_task = state['next_task']
        runtime = state['runtime']
        peak_gpu_mb = state['peak_gpu_mb']
        del state
        print(f'Restored {run_id} after {start_task} completed tasks')
    print('\n' + '=' * 65)
    print('Algorithm:', method)
    print('Seed:', seed)
    print('=' * 65)
    for task_id in range(start_task, NUM_TASKS):
        set_seed(seed + task_id * 10000)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        task_start = time.time()
        seen = 2 * (task_id + 1)
        task_indices = train_tasks[task_id]
        optimizer = optim.SGD(model.parameters(), lr=0.005 if method == 'DER++' else LEARNING_RATE, momentum=0.9, weight_decay=0.0005)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        if method == 'AFAMR_V2':
            scorer.reset_samples()
        print('\nTASK', task_id + 1)
        print('Classes:', [class_names[c] for c in TASK_CLASSES[task_id]])
        for epoch in range(EPOCHS):
            model.train()
            epoch_loss = 0.0
            correct = 0
            total = 0
            batches = 0
            weights = None
            generator = torch.Generator()
            generator.manual_seed(seed + task_id * 1000 + epoch)
            order = torch.randperm(len(task_indices), generator=generator)
            shuffled = task_indices[order]
            for batch_id, start in enumerate(range(0, len(shuffled), BATCH_SIZE)):
                ids = shuffled[start:start + BATCH_SIZE].to(device)
                x = preprocess(X[ids], augment=True)
                y = Y[ids]
                current_size = len(y)
                replay_ids = None
                if len(memory) > 0:
                    if method == 'AFAMR_V2' and batch_id % UPDATE_FREQUENCY == 0:
                        weights = scorer.weights(model, memory, seen)
                    replay_ids = memory.sample(weights)
                    replay_x = preprocess(memory.images[replay_ids])
                    replay_y = memory.labels[replay_ids]
                    x = torch.cat([x, replay_x])
                x = x.contiguous(memory_format=torch.channels_last)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=method != 'DER++'):
                    all_outputs = model(x)
                    current_outputs = all_outputs[:current_size, :seen]
                    current_loss = F.cross_entropy(current_outputs, y)
                    loss = current_loss
                    if replay_ids is not None:
                        replay_outputs = all_outputs[current_size:]
                        replay_loss = F.cross_entropy(replay_outputs[:, :seen], replay_y)
                        if method == 'DER++':
                            old_logits = memory.logits[replay_ids]
                            masks = memory.masks[replay_ids]
                            squared_error = (replay_outputs.float() - old_logits).square()
                            distill_loss = ((squared_error * masks).sum(1) / masks.sum(1).clamp(min=1)).mean()
                            loss = current_loss + DER_ALPHA * distill_loss + DER_BETA * replay_loss
                        else:
                            loss = current_loss + 0.5 * replay_loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite loss in {run_id}, task {task_id + 1}')
                scaler.scale(loss).backward()
                if method == 'DER++':
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                predicted = current_outputs.argmax(dim=1)
                correct += (predicted == y).sum().item()
                total += current_size
                epoch_loss += loss.item()
                batches += 1
            scheduler.step()
            average_loss = epoch_loss / batches
            training_accuracy = 100 * correct / total
            history.append({'Algorithm': method, 'Seed': seed, 'Task': task_id + 1, 'Epoch': epoch + 1, 'Loss': average_loss, 'Training_Accuracy': training_accuracy})
            print(f'Epoch {epoch + 1:02d}/{EPOCHS} | Loss: {average_loss:.4f} | Accuracy: {training_accuracy:.2f}%')
        memory.update(model, task_id, seed)
        if method == 'AFAMR_V2':
            scorer.reset_samples()
            scorer.weights(model, memory, seen)
        print('\nValidation Results')
        for test_id in range(task_id + 1):
            accuracy = evaluate_cifar(model, val_tasks[test_id], seen)
            matrix[task_id, test_id] = accuracy
            print(f'Task {test_id + 1}: {accuracy:.2f}%')
        torch.cuda.synchronize()
        runtime += time.time() - task_start
        peak_gpu_mb = max(peak_gpu_mb, torch.cuda.max_memory_allocated() / 1024 ** 2)
        print('Stored memory images:', len(memory))
        print('Average accuracy:', round(np.nanmean(matrix[task_id]), 3))
        save_atomic({'method': method, 'seed': seed, 'model': model.state_dict(), 'memory': memory.state_dict(), 'scaler': scaler.state_dict(), 'best_accuracy': scorer.best_accuracy, 'next_task': task_id + 1, 'matrix': torch.tensor(matrix), 'history': history, 'runtime': runtime, 'peak_gpu_mb': peak_gpu_mb}, checkpoint_path)
        print(f'Checkpoint saved after Task {task_id + 1}')
        pd.DataFrame(history).to_csv(f'{P8_PATH}/Results/{run_id}_history.csv', index=False)
    final_accuracy = float(matrix[-1].mean())
    forgetting = float(np.mean(np.nanmax(matrix[:-1, :-1], axis=0) - matrix[-1, :-1]))
    bwt = float(np.mean(matrix[-1, :-1] - np.diag(matrix)[:-1]))
    results = {'Algorithm': method, 'Seed': seed, 'Accuracy': final_accuracy, 'Forgetting': forgetting, 'BWT': bwt, 'Time_seconds': runtime, 'Buffer_KiB': memory.memory_kib(), 'Peak_GPU_MB': peak_gpu_mb}
    np.save(f'{P8_PATH}/Matrices/{run_id}.npy', matrix)
    save_atomic(model.state_dict(), f'{P8_PATH}/Models/{run_id}.pth')
    print('\nFINAL EXPERIMENT RESULTS')
    print(results)
    del model, memory, scorer
    gc.collect()
    torch.cuda.empty_cache()
    return results
print('Training engine ready')
if os.path.exists(RESULT_FILE):
    results = pd.read_csv(RESULT_FILE).to_dict(orient='records')
else:
    results = []
completed = {(row['Algorithm'], int(row['Seed'])) for row in results}
assert len(completed) == len(results)
expected = {(method, seed) for method in METHODS for seed in SEEDS}
print('\nPreviously completed:', len(completed & expected))
print('Remaining runs:', len(expected - completed))
overall_start = time.time()
new_runs = 0
for seed in SEEDS:
    for method in METHODS:
        key = (method, seed)
        if key in completed:
            print('Skipping completed:', key)
            continue
        metrics = train_phase8(method, seed)
        results.append(metrics)
        completed.add(key)
        new_runs += 1
        result_df = pd.DataFrame(results)
        temporary = RESULT_FILE + '.tmp'
        result_df.to_csv(temporary, index=False)
        os.replace(temporary, RESULT_FILE)
        elapsed = time.time() - overall_start
        remaining = len(expected - completed)
        eta_minutes = elapsed / new_runs * remaining / 60
        print('\n' + '=' * 65)
        print(f'Completed: {len(completed & expected)}/{TOTAL_RUNS}')
        print(f'Progress: {len(completed & expected) / TOTAL_RUNS * 100:.2f}%')
        print(f'Estimated remaining time: {eta_minutes:.2f} minutes')
        print('=' * 65)
print('ALL REQUESTED TRAINING RUNS COMPLETED')
df = pd.read_csv(RESULT_FILE)
df = df[df['Seed'].isin(SEEDS)].copy()
assert len(df) == TOTAL_RUNS
assert expected.issubset(completed)
assert df['Accuracy'].between(0, 100).all()
assert not df.duplicated(['Algorithm', 'Seed']).any()
summary = df.groupby('Algorithm').agg(Accuracy_Mean=('Accuracy', 'mean'), Accuracy_SD=('Accuracy', 'std'), Forgetting_Mean=('Forgetting', 'mean'), Forgetting_SD=('Forgetting', 'std'), BWT_Mean=('BWT', 'mean'), Runtime_Mean=('Time_seconds', 'mean'), Buffer_KiB=('Buffer_KiB', 'mean'), Peak_GPU_MB=('Peak_GPU_MB', 'mean')).sort_values('Accuracy_Mean', ascending=False)
print('\nCIFAR-10 EXPERIMENT SUMMARY')
display(summary.round(4))
summary.to_csv(f'{P8_PATH}/Results/cifar10_summary.csv')
paired = df.pivot(index='Seed', columns='Algorithm', values='Accuracy')
display(paired.round(4))
paired.to_csv(f'{P8_PATH}/Research_Tables/seed_accuracy.csv')
colors = {'ER': '#2874A6', 'DER++': '#C0392B', 'AFAMR_V2': '#148F77'}
for metric, error, title, ylabel, filename in [('Accuracy_Mean', 'Accuracy_SD', 'CIFAR-10 Classification Accuracy', 'Validation Accuracy (%)', 'accuracy'), ('Forgetting_Mean', 'Forgetting_SD', 'CIFAR-10 Catastrophic Forgetting', 'Forgetting (Percentage Points)', 'forgetting'), ('BWT_Mean', None, 'CIFAR-10 Backward Transfer', 'Backward Transfer (Percentage Points)', 'backward_transfer')]:
    plt.figure(figsize=(10, 6))
    chart = summary.reindex(METHODS)
    bars = plt.bar(chart.index, chart[metric], yerr=chart[error].fillna(0) if error else None, color=[colors[m] for m in chart.index], capsize=6, edgecolor='black')
    plt.bar_label(bars, fmt='%.3f', padding=7)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.ylabel(ylabel)
    plt.grid(axis='y', alpha=0.3)
    plt.margins(y=0.2)
    plt.tight_layout()
    for extension in ['png', 'svg']:
        plt.savefig(f'{P8_PATH}/Graphs/{filename}.{extension}', dpi=300, bbox_inches='tight')
    plt.show()
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for i, method in enumerate(METHODS):
    matrices = []
    safe_method = method.replace('++', '_PlusPlus')
    for seed in SEEDS:
        matrix = np.load(f'{P8_PATH}/Matrices/{safe_method}_seed{seed}.npy')
        matrices.append(matrix)
    mean_matrix = np.mean(np.stack(matrices), axis=0)
    sns.heatmap(mean_matrix, annot=True, fmt='.2f', vmin=0, vmax=100, cmap='YlGnBu', mask=np.isnan(mean_matrix), xticklabels=['T1', 'T2', 'T3', 'T4', 'T5'], yticklabels=['T1', 'T2', 'T3', 'T4', 'T5'], ax=axes[i])
    axes[i].set_title(method)
    axes[i].set_xlabel('Evaluated Task')
    axes[i].set_ylabel('After Learning Task')
plt.suptitle('CIFAR-10 Knowledge Retention', fontsize=17, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{P8_PATH}/Graphs/retention_heatmaps.png', dpi=300, bbox_inches='tight')
plt.show()
plt.figure(figsize=(11, 6))
for method in METHODS:
    task_curves = []
    safe_method = method.replace('++', '_PlusPlus')
    for seed in SEEDS:
        matrix = np.load(f'{P8_PATH}/Matrices/{safe_method}_seed{seed}.npy')
        task_curves.append(np.nanmean(matrix, axis=1))
    curves = np.array(task_curves)
    mean_curve = curves.mean(axis=0)
    sd_curve = curves.std(axis=0, ddof=1) if len(SEEDS) > 1 else np.zeros(5)
    x_axis = np.arange(1, 6)
    plt.plot(x_axis, mean_curve, marker='o', linewidth=2.5, color=colors[method], label=method)
    plt.fill_between(x_axis, mean_curve - sd_curve, mean_curve + sd_curve, color=colors[method], alpha=0.15)
plt.title('Continual Learning Performance on CIFAR-10', fontsize=16)
plt.xticks(range(1, 6))
plt.xlabel('Number of Tasks Learned')
plt.ylabel('Average Validation Accuracy (%)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{P8_PATH}/Graphs/task_accuracy_curve.png', dpi=300)
plt.show()
if len(SEEDS) >= 2:
    statistical_results = []
    for baseline in ['ER', 'DER++']:
        differences = paired['AFAMR_V2'] - paired[baseline]
        mean_difference = differences.mean()
        std_difference = differences.std()
        n = len(differences)
        if np.allclose(differences, 0):
            t_stat = 0.0
            p_value = 1.0
        else:
            t_stat, p_value = ttest_rel(paired['AFAMR_V2'], paired[baseline])
        margin = t.ppf(0.975, n - 1) * std_difference / np.sqrt(n)
        adjusted_p = min(1.0, p_value * 2)
        statistical_results.append({'Comparison': f'AFAMR vs {baseline}', 'Mean_Difference': mean_difference, 'T_Statistic': t_stat, 'P_Value': p_value, 'Adjusted_P': adjusted_p, 'CI_Lower': mean_difference - margin, 'CI_Upper': mean_difference + margin, 'Significant': adjusted_p < 0.05})
    stats_df = pd.DataFrame(statistical_results)
    print('\nSTATISTICAL ANALYSIS')
    display(stats_df.round(5))
    stats_df.to_csv(f'{P8_PATH}/Results/cifar10_statistical_tests.csv', index=False)
else:
    print('Pilot completed. Statistical tests require more seeds.')
print('=' * 65)
print('NEURORETAIN AI - PHASE 8 RESULTS')
print('=' * 65)
print('Dataset: CIFAR-10')
print('Backbone: ResNet-18')
print('Algorithms:', len(METHODS))
print('Random seeds:', len(SEEDS))
print('Completed runs:', len(df))
print('Highest observed accuracy:', summary['Accuracy_Mean'].idxmax())
print('Lowest observed forgetting:', summary['Forgetting_Mean'].idxmin())
display(summary.round(4))
zip_path = '/content/NeuroRetain_Phase8_CIFAR10.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as archive:
    for folder in ['Results', 'Graphs', 'Matrices', 'Research_Tables']:
        folder_path = os.path.join(P8_PATH, folder)
        for root, dirs, filenames in os.walk(folder_path):
            for filename in filenames:
                full_path = os.path.join(root, filename)
                archive.write(full_path, os.path.relpath(full_path, P8_PATH))
print('Results ZIP created successfully')
files.download(zip_path)