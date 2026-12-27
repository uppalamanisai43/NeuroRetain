# NeuroRetain AI

**How much can an image classifier remember when it learns new classes in stages?** NeuroRetain is a PyTorch project for studying this question when only a small number of past images can be kept for training.

Imagine a model that learns to recognize cars and birds, then learns cats and dogs. When shown a bird again, it must choose among all four classes without being told which lesson the image came from. If learning the new classes damages its earlier performance, the model has experienced **catastrophic forgetting**.

NeuroRetain compares ways to revisit earlier images and measures what happens when the classifier favors the most recently introduced classes.

| I want to… | Start here | What I need |
|---|---|---|
| See what the experiments found | [CIFAR-100 results](#cifar-100-results) | Browser only |
| Check the saved predictions | [Verify the results](#verify-the-results) | Python and NumPy |
| Explore completed runs visually | [Dashboard walkthrough](#dashboard-walkthrough) | Local workbench |
| Train and compare models | [First MNIST experiment](#first-mnist-experiment) | CPU and a dataset download |
| Work in a hosted notebook | [Google Colab](#google-colab) | A Colab runtime |

> **Two parts of this repository.** The [original workbench](neuroretain/) supports new training runs, the dashboard and the API. The [V4 archive](research/Phase11H/) contains saved predictions and experiment records. You can verify the V4 scores here. The complete training and evaluation driver for V4 is unavailable, so running the workbench's CIFAR-100 configuration will not recreate those scores.

## How it works

1. **Introduce classes in tasks.** Each task adds a group of labels. At evaluation, the model must distinguish all classes it has encountered so far.
2. **Keep a small replay buffer.** The buffer holds selected examples from earlier tasks. A training step can combine new images with a sample from memory.
3. **Choose which images to revisit.** Uniform replay gives every stored example the same chance. Adaptive Forgetting-Aware Memory Replay (AFAMR) gives examples different probabilities using signals such as confidence, prediction stability and changes in accuracy.
4. **Evaluate earlier tasks again.** After each task, the workbench records accuracy for each task seen so far. This reveals which earlier classes became harder to recognize.

The original workbench updates its adaptive scores at task boundaries. The V4 experiment refreshed priorities during training. See the [original scoring rules](docs/afamr.md) and [archived V4 training source](research/Phase11H/Results/training_source.py) for the two implementations.

## CIFAR-100 results

The V4 experiment used a ResNet-18, ten tasks of ten classes each, and a buffer of 500 images. At the end, that left five stored images for each class. Both replay methods used the same training schedule and a frozen copy of the previous model to provide predictions for old classes.

After task ten, we evaluated each model twice. **Original** uses the classifier as trained. **Corrected** freezes the feature extractor, retrains the classifier on balanced memory, and subtracts about 1.504 from the scores of the newest ten classes before selecting the winning class.

| Replay method | Original accuracy | Corrected accuracy | Change |
|---|---:|---:|---:|
| Uniform | 20.600% | 28.298% | +7.698 pp |
| Adaptive | 20.644% | 28.512% | +7.868 pp |

**The main gain came from correcting the classifier.** After correction, adaptive replay led uniform replay by 0.214 percentage points (pp). The paired 95% confidence interval ranged from −0.024 to +0.452 pp. It includes zero, so these runs do not establish a reliable advantage for adaptive sampling.

![CIFAR-100 results across five paired training seeds and class orders](research/Phase11H/Graphs/generalization.png)

### What changed for older and newer classes?

| Adaptive replay metric | Original | Corrected |
|---|---:|---:|
| Accuracy on the first 90 classes | 14.016% | 24.302% |
| Accuracy on the newest 10 classes | 80.300% | 66.400% |
| Older images assigned a newest-class label | 66.856% | 24.778% |
| Macro F1, averaged equally across classes | 18.700% | 26.561% |

Correction recovered older-class accuracy at a cost to the newest classes. Older classes account for 90% of this balanced test set, so their gains outweighed the recent losses. A workload dominated by new classes could give a different result.

Each method used the same five training seed and class-order pairs. Each seed had only one order, so their effects cannot be separated. The official 10,000-image test set had been used in earlier development. These are repeated benchmark evaluations.

[Run-level scores](research/Phase11H/Results/final_results.csv) · [Summary](research/Phase11H/Results/final_summary.csv) · [Paired tests](research/Phase11H/Results/statistical_tests.csv) · [Class orders](research/Phase11H/Results/class_orders.csv)

## Get the project

Use Git and Python 3.12. Run the commands below from the repository root after cloning.

~~~sh
git clone https://github.com/uppalamanisai43/NeuroRetain.git
cd NeuroRetain
~~~

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

**Linux or macOS**

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
~~~

In VS Code, select the Python interpreter inside the new virtual environment. Activate the same environment in each terminal you open.

## Verify the results

This is the fastest way to check the archived V4 numbers. It requires no GPU, dataset download or training.

~~~sh
python -m pip install numpy
python research/verify.py
~~~

Expected output

~~~text
AFAMR_Dynamic Combined 28.512%
AFAMR_Dynamic Original 20.644%
Uniform_Dynamic Combined 28.298%
Uniform_Dynamic Original 20.600%
Verified 20 evaluations.
~~~

The [verification script](research/verify.py) reads the stored labels and predictions, rebuilds each confusion matrix, and compares six metrics against the recorded CSV. Five pairs × two methods × two classifier versions give 20 evaluations. It checks consistency of the saved outputs. It does not rerun training or recompute the statistical tests.

## Install the workbench

For the dashboard, CLI and tests, install the [project dependencies](requirements.txt). The following example uses CPU builds on Windows or Linux.

~~~sh
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
~~~

On macOS, skip the CPU index command and install the requirements directly. For NVIDIA hardware, use compatible CUDA builds of the pinned PyTorch and torchvision versions instead of the CPU wheels. See [configuration options](docs/configuration.md) for device and mixed-precision settings.

## Dashboard walkthrough

~~~sh
python -m streamlit run dashboard.py
~~~

Open [localhost:8501](http://localhost:8501). In the sidebar, select **Bundled runs** and choose **mnist-afamr**. These examples are available before your first training run.

| Dashboard view | What to look for |
|---|---|
| Research overview | Check the selected run and its configuration. |
| Knowledge retention | Follow an early task down the accuracy matrix to see whether performance declines. |
| Algorithm comparison | Compare replay methods using the same task schedule and data budget. |
| Training monitor | Inspect progress while a local experiment trains in another terminal. |
| Adaptive memory and Image prediction | Explore stored examples and test predictions after creating a local checkpoint. |
| Results export | Save run information for further analysis. |

![Task accuracy matrix for the bundled MNIST adaptive replay run](examples/mnist-afamr/figures/accuracy_matrix.png)

Each row shows the model after another task. Each column is a test task. A blank cell means the model had not encountered that task yet. The diagonal shows how well each task was learned initially. Compare a diagonal value with the last row of the same column to see what changed.

## First MNIST experiment

The [small MNIST configuration](configs/mnist.yaml) uses five tasks, 500 training and 200 test images per class, three epochs per task, and up to 200 replay examples. It runs on CPU. The first preparation step downloads MNIST unless it is already cached.

In a second terminal, activate the same environment and run the following commands. Use fresh run names if you have already completed this example.

~~~sh
python -m neuroretain prepare configs/mnist.yaml
python -m neuroretain train configs/mnist.yaml --set algorithm=finetune --name mnist-finetune
python -m neuroretain train configs/mnist.yaml --set algorithm=er --name mnist-er
python -m neuroretain train configs/mnist.yaml --name mnist-afamr --stop-after 2
~~~

The third run stops deliberately after two tasks. Resume it and compare the three completed models.

~~~sh
python -m neuroretain resume runs/mnist-afamr/checkpoint.pt
python -m neuroretain compare runs/mnist-finetune runs/mnist-er runs/mnist-afamr --out comparison
~~~

Select **Workspace** in the dashboard and click **Refresh catalog**. The run folders appear in `runs/` and the comparison outputs in `comparison/`. Checkpoints record completed tasks. If training stops halfway through a task, that task must run again.

### Reading the bundled MNIST results

| Method | Final average accuracy | Average forgetting | Final replay bytes |
|---|---:|---:|---:|
| Fine-tuning without replay | 27.05% | 75.69 pp | 0 |
| Experience replay (ER) | 66.20% | 29.38 pp | 158,400 |
| AFAMR | 62.15% | 33.69 pp | 167,200 |

Higher accuracy and lower forgetting are preferable. Forgetting measures how far earlier tasks fell from their previous best accuracy. Replay bytes cover the stored examples and associated replay state, not total process memory. These values come from one small seed-17 run. ER performed best here.

A separate [three-seed pilot](pilot/reports/pilot/summary.csv) used 150 training and 100 test images per class, two epochs and 100 memory items. ER averaged 38.37% on clean training and 39.93% with 20% training noise. AFAMR averaged 38.97% and 35.77%, respectively. The intervals are wide. See the [noise plot](pilot/reports/pilot/noise_robustness.png), [method checks](pilot/reports/smoke_methods/raw.csv) and [component checks](pilot/reports/smoke_ablation/raw.csv).

## Google Colab

Choose [MNIST replay](notebooks/01_mnist_replay.ipynb) for a CPU demonstration or [CIFAR-10 replay](notebooks/02_cifar10_replay.ipynb) for a CNN or ResNet-18 experiment. These notebooks use the original workbench.

1. Create a small upload bundle from the repository root.

   ~~~sh
   python -m zipfile -c NeuroRetainAI-colab.zip neuroretain configs requirements.txt
   ~~~

2. In [Colab](https://colab.research.google.com/), open **File → Upload notebook** and select the notebook.
3. Run the first code cell and upload the ZIP when prompted. Continue with setup, settings and training.
4. For an interruption in the same runtime, rerun only the training cell. The settings cell creates a new study directory.

See the [Colab guide](docs/colab.md) for runtime choices and saving runs.

## Repository guide

| Path | Contents |
|---|---|
| [neuroretain/](neuroretain/) | Data loading, models, replay memory, training loop, metrics, CLI and API |
| [configs/](configs/) | YAML settings for single runs, noise levels, memory budgets and ablations |
| [dashboard.py](dashboard.py) | Streamlit interface for inspecting experiments |
| [examples/](examples/) and [pilot/](pilot/) | Recorded workbench runs, plots and comparisons |
| [research/](research/) | Selected experiment summaries, Colab source fragments and V4 verification files |
| [tests/](tests/) | Checks for training, checkpoint recovery, memory, metrics, dashboard and API |
| [docs/](docs/) | Setup, protocols and implementation notes |

Raw datasets and trained checkpoints are excluded. Some archived scripts require an existing Colab namespace and a mounted Google Drive. Read the paths and settings before running them.

## Optional tools

<details>
<summary>Local API, Docker and MLflow</summary>

Start the API and open [interactive API documentation](http://127.0.0.1:8000/docs).

~~~sh
python -m uvicorn neuroretain.api:app --host 127.0.0.1 --port 8000
~~~

Set `NEURORETAIN_RUNS` to `examples` or `pilot` to select a bundled catalog. Keep the API local. Its unauthenticated checkpoint endpoint can expose stored training images from your own runs. Load only trusted checkpoints.

For the CPU container setup, run these commands from the root.

~~~sh
docker compose build
docker compose run --rm dashboard python -m neuroretain train configs/mnist.yaml
docker compose up
~~~

For experiment tracking, install `requirements-mlflow.txt` and add `--set mlflow=true` to a training command. Inspect completed task metrics and plots with `mlflow ui --backend-store-uri sqlite:///runs/mlflow.db`. Keep credentials out of configurations and exports.

</details>

## Troubleshooting

| Problem | First check |
|---|---|
| Python cannot find a package | Confirm the current terminal uses the same virtual environment where you installed the requirements. |
| Dashboard shows only bundled results | Select **Workspace**, confirm the output directory and click **Refresh catalog**. |
| Prediction or replay images are unavailable | Train a local run to generate a checkpoint. The bundled catalogs contain recorded results only. |
| Dataset download fails | Check connectivity and the cache location. Set `NEURORETAIN_DATA` to use a different cache. |
| A run name is already in use | Choose a fresh name or resume from the saved checkpoint. |

Further reading: [Reproduction commands](docs/reproduce.md) · [Dataset preparation](docs/datasets.md) · [Methodology](docs/methodology.md) · [Metrics and intervals](docs/metrics.md)
