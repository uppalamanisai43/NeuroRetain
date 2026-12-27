# Run NeuroRetain AI in Google Colab

| Notebook | Study | Suggested runtime |
|---|---|---|
| [01_mnist_replay.ipynb](../notebooks/01_mnist_replay.ipynb) | Fine-tuning, ER and AFAMR with `configs/mnist.yaml` | CPU |
| [02_cifar10_replay.ipynb](../notebooks/02_cifar10_replay.ipynb) | ER and AFAMR with a CNN or ResNet-18, optionally paired at 0% and 20% training noise | GPU for ResNet-18 |

## Start from the project ZIP

1. Unpack the project on your computer to access the notebooks. Keep the
   original ZIP for the first code cell. If you only have the source tree,
   create a small upload bundle from the project root with the command below.
2. In [Colab](https://colab.research.google.com/), open the notebook file
   using **File → Upload notebook**. Select a runtime before starting.
3. Execute the first code cell. Upload the **project ZIP** when prompted.
   Use only trusted code. The notebook runs the CLI in a fresh temporary
   directory. Training data downloads into the runtime on first use.
4. Run setup. By default the notebook uses the runtime's PyTorch and
   torchvision pair and installs the project requirements needed for training
   and plotting. To use the project pins, enable `PIN_TORCH_PAIR` and run setup
   again. The pinned packages can require large downloads. Each training CLI
   invocation starts a fresh Python process.
5. Review the settings before launching. For CIFAR-10, select `MODEL` and
   `PAIRED_NOISE`. The short study overrides the full YAML with 250 training
   and 100 test examples per class, two epochs per task, AdamW and 200 slots.
   All overrides appear in the generated commands.

Create the minimal upload ZIP with this cross-platform command if needed.

```sh
python -m zipfile -c NeuroRetainAI-colab.zip neuroretain configs requirements.txt
```

## Keep or reproduce a run

The settings cell creates a new study directory every time it runs. To resume
an interruption in the same runtime, rerun **only the training cell**. It skips
completed runs and resumes unfinished runs from their latest task checkpoint.
If the first task never finished, rerun the settings cell for a fresh study.

The last cell downloads a results ZIP. Save it before the runtime is discarded.
The archive includes `commands.txt`, `runtime.txt`, the base YAML, the
`comparison/` CSV and figure files, and `runs/` with the SQLite catalog,
checkpoints and test matrices. To reproduce, copy the commands in
`commands.txt` into a shell at the root of the same project revision with
dependencies installed. Choose a fresh destination if those run IDs already
exist. Use the runtime inventory and per-run `metadata.json` to compare package
versions and hardware across machines.

The notebooks ship with empty output cells. They display only measurements
from the runs they launch. Both use one seed by default. Treat them as
workflow checks and use a multi-seed study for estimates of uncertainty.
