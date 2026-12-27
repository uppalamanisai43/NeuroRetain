# NeuroRetain AI

Class-incremental learning with a limited replay buffer. This repository contains the original PyTorch workbench and selected experiment records through V4.

## CIFAR-100 results

Ten tasks of ten classes each, 500 stored examples, five matched training seed and class-order pairs. Accuracy is measured on the reused CIFAR-100 test set.

| Retrieval | Original | Balanced head + fixed offset |
|---|---:|---:|
| Uniform | 20.600% | 28.298% |
| Adaptive | 20.644% | 28.512% |

Final correction improved adaptive accuracy by 7.868 percentage points, with a 13.9-point drop on the latest task. The corrected adaptive advantage over uniform was 0.214 points (paired 95% CI −0.024 to 0.452). These experiments leave the advantage of adaptive retrieval uncertain.

![CIFAR-100 comparison](research/Phase11H/Graphs/generalization.png)

## Verify the results without training

Run these commands from the repository root with Python 3.12.

~~~sh
python -m pip install numpy
python research/verify.py
~~~

The script checks 20 prediction files against six metrics and their confusion matrices. These evaluations reuse 10,000 images. See the [per-run results](research/Phase11H/Results/final_results.csv) and [paired tests](research/Phase11H/Results/statistical_tests.csv).

## What can be reproduced

The original dashboard, CLI, and notebooks below implement the early workbench. The [research archive](research/) contains selected summaries, configuration files and Colab source fragments from phases 4 through 11H. Some scripts expect an existing Colab namespace and mounted Drive. The full V4 evaluation driver is absent. The workbench commands below do not reproduce the V4 training pipeline from scratch. Raw datasets and trained checkpoints are excluded, so checkpoint-dependent features require a new local run.

## Original workbench

A PyTorch research workbench for measuring retention, resource use and sensitivity to noisy training labels. AFAMR is experimental. The [scoring equations](docs/afamr.md) are provisional because the design brief supplied components without equations. No novelty or superiority claim is made.

## Start here

From this directory use Python 3.12. On Windows PowerShell run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run dashboard.py
```

On Linux replace the first two commands with `python3.12 -m venv .venv` and `source .venv/bin/activate`. If activation is unavailable invoke the environment's Python directly. In VS Code open this directory, select the .venv interpreter and choose a launch profile. For NVIDIA hardware install the equivalent compatible CUDA pair instead of the CPU wheel pair. Use device=auto and amp=true. See [Colab](docs/colab.md) for the two upload-ready notebooks.

The dashboard reads the bundled examples when the workspace catalog is empty. Training runs in a separate terminal. For a new experiment use

```sh
python -m neuroretain train configs/mnist.yaml --name first
python -m uvicorn neuroretain.api:app --host 127.0.0.1 --port 8000
```

Open http://localhost:8501 and http://127.0.0.1:8000/docs. The API exposes experiments, models, metrics, comparisons, checkpoints, predictions and ZIP exports. Set NEURORETAIN_RUNS to examples or pilot to inspect the bundled SQLite catalogs via the API. Use only trusted local runs. The unauthenticated checkpoint endpoint exposes stored training images. Keep services local.

## Recorded experiments

The five-task CPU MNIST check used 500 training and 200 test images per class, seed 17, three epochs per task and up to 200 replay items. AFAMR was paused after task two and resumed.

| Method | Final average accuracy | Average forgetting | Final replay bytes |
|---|---:|---:|---:|
| Fine-tuning | 27.05% | 75.69 pp | 0 |
| ER | 66.20% | 29.38 pp | 158,400 |
| AFAMR | 62.15% | 33.69 pp | 167,200 |

The separate [three-seed pilot](pilot/reports/pilot/summary.csv) used 150 training and 100 test images per class, two epochs and 100 items. ER averaged 38.37% on clean training and 39.93% under 20% training noise. AFAMR averaged 38.97% and 35.77%. The intervals are wide. These small runs establish pipeline behavior only. See the [noise plot](pilot/reports/pilot/noise_robustness.png), [method checks](pilot/reports/smoke_methods/raw.csv) and [component checks](pilot/reports/smoke_ablation/raw.csv). CIFAR checks use a deliberately short one-epoch protocol.

## Research guide

- [Exact reproduction commands](docs/reproduce.md) and [configuration](docs/configuration.md)
- [Data preparation](docs/datasets.md) and [methodology](docs/methodology.md)
- [AFAMR and memory accounting](docs/afamr.md) and [metrics and intervals](docs/metrics.md)

For containers run `docker compose build`, then `docker compose run --rm dashboard python -m neuroretain train configs/mnist.yaml` and `docker compose up`. The CPU image mounts runs and data. For optional tracking install `python -m pip install -r requirements-mlflow.txt` and add `--set mlflow=true` to a train command. Completed task metrics and plots are logged locally. Inspect them with `mlflow ui --backend-store-uri sqlite:///runs/mlflow.db`. Keep credentials out of YAML and exported configs.
